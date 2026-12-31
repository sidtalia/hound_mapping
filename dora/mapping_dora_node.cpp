// hound_mapping on dora: the mapping_node.cpp hot path without ROS.
//
// Same stages as the ROS node: latest-only inbox -> worker (integrate depth/lidar, clear, TSDF->BEV) ->
// publish thread (inpaint, slope, lethal overlay hook, LocalMap). Core classes are shared with the ROS node
// (MapperCore, ElevationCostExtractor, OdomPoseBuffer).
//
// Inputs (self-describing messages, see dora_msg.hpp; stamps are ns since epoch in "stamp_ns"):
//   static_tf         {"transforms": [{"parent", "child", "pose": f64[7] x y z qw qx qy qz}]}   like /tf_static
//   odometry          {"stamp_ns", "pose": f64[7]}                                              T_odom_base
//   depth_<camera>    camera_frame {"stamp_ns", "frame_id", "depth": f32[H,W] metres, "intrinsics": f64[3,3]}
//   lidar             lidar_scan {"stamp_ns", "frame_id", "points": f32[N,3], optional "time": f32[N] seconds}
//   map_odom          {"stamp_ns", "parent", "child", "pose": f64[7]}  T_map_odom from the mesh PF: places the prior column
//                     store and the lethal overlay. The PF's mesh must be in the store's frame (utilities/tools/store_mesh.py)
//   map_clear         any message: empty the TSDF
//   save_layer_cake   any message: save the TSDF/color LayerCake to layer_cake_path
//   soft_maps         YOLOE soft_maps {"channels": [str], "prompt_version", "cameras": [{"name", "stamp" (s),
//                     "maps": f16[C,H,W] 0..1, "K": f64[3,3] of the H x W grid}]}   (use_soft_maps: true)
//   mask_bits         YOLOE mask_bits {"channels": [str] (<= 64), "prompt_version", "cameras": [{"name", "stamp" (s),
//                     "bits": u8[H,W] (uint64, bit c = channels[c]), "K": f64[3,3] of the H x W grid}]}
//                     (use_mask_maps: true)
// Outputs:
//   local_map         {"stamp_ns", "frame_id", "resolution", "width", "height", "origin": f64[3],
//                      "elevation": f32[H,W], "costmap": f32[H,W], "observed": u1[H,W]}   + timings in the metadata
//                     observed: 255 where the floor came from the TSDF (or from the prior with prior_fill_enabled),
//                     before inpaint; 0 = filled by inpaint; 200 = floor from the prior column store
//                     elevation_std: f32[H,W], only with prior_columns_path: floor-height 1-sigma (m). Live floor:
//                     prior_live_sigma_m, or the Kalman posterior where fused with the prior; prior floor: the
//                     prior sigma (range std, transform, slope); NaN where inpainted.
//   feature_map       same grid and stamp as local_map, when soft maps were integrated: {"channels": [str],
//                      "floor": f16[C,H,W], "column_max": f16[C,H,W], "weight": f16[H,W]} (see SoftFeatureMap::toBev)
//   mask_map          same grid and stamp as local_map, when mask bits were integrated: {"channels": [str],
//                      "floor_bits": u8[H,W], "column_bits": u8[H,W] (uint64, bit c = channels[c]), "weight": f4[H,W],
//                      optional "floor_logodds": i1[C,H,W] (mask_publish_logodds)} (see MaskMap::toBev).
//                      With mask_readout_file: "outputs": [str] ("<name>@<region>") and "word": u8[H,W] (uint64,
//                      bit k = outputs[k]) in place of floor_bits / column_bits (see MaskReadout, MaskMap::toBevWord)
//   local_map sidecar with dyn.enabled (dynamic agents, DynTracker on its own thread from lidar + mask_bits instance
//                      words): "dyn_occupancy": u1[H,W] (255 = agent footprint at the map stamp, lower = predicted
//                      footprint over dyn.horizon_s), "dyn_classes": "person,bicycle,car,truck", "dyn_tracks":
//                      {"id": i4[T], "cls": i1[T], "confirmed": u1[T], "state": f4[T,5] (x y yaw v omega at the map
//                      stamp, odom), "pos_sigma": f4[T], "size": f4[T,3], "z": f4[T] (ground), "height": f4[T]};
//                      timings dyn_* in the metadata
//   health           -> twice a second: "diagnostics" with p50 and p95 of every step (timings.hpp)
//
// Config: YAML file from $HOUND_MAPPING_CONFIG (or argv[1]); flat or nested keys, same names as the ROS node's
// parameters ("ros2 param dump" output works as is). Not ported yet: color and people-mask integration, debug
// publishers. The soft-map feature layer is dora-only (the ROS node has no such input).
#include <fstream>
#include <iomanip>
#include <glog/logging.h>
#include <yaml-cpp/yaml.h>

#include <Eigen/Geometry>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <limits>
#include <map>
#include <mutex>
#include <optional>
#include <thread>
#include <unordered_map>

#include <nvblox/nvblox.h>
#include <nvblox/utils/timing.h>
#include <opencv2/core.hpp>

#include "dora_msg.hpp"
#include "timings.hpp"
#include "hound_mapping/dyn_tracker.hpp"
#include "hound_mapping/elevation_cost.hpp"
#include "hound_mapping/lethal_overlay_gpu.hpp"
#include "hound_mapping/lidar_footprint_image.hpp"
#include "hound_mapping/prior_bev_gpu.hpp"
#include "hound_mapping/mapper_core.hpp"
#include "hound_mapping/odom_pose_buffer.hpp"
#include "hound_mapping/soft_feature_map.hpp"
#include "hound_mapping/mask_map.hpp"

using namespace hound_mapping;
namespace dm = hound_mapping::dora_msg;
using Clock = std::chrono::steady_clock;

namespace {

double msSince(Clock::time_point t0) { return std::chrono::duration<double, std::milli>(Clock::now() - t0).count(); }

// ------------------------------------------------------------------------------------------------ params
/// Flattened YAML: nested maps become dotted keys ("camera.camera_front.roi.left"). A "ros__parameters" map is unwrapped.
class Params {
 public:
  explicit Params(const std::string& path) {
    YAML::Node root = YAML::LoadFile(path);
    flatten(unwrap(root), "");
  }
  double num(const std::string& k, double def) const {
    auto it = scalars_.find(k);
    const double v = it == scalars_.end() ? def : std::stod(it->second);
    used_[k] = std::to_string(v);
    return v;
  }
  float f(const std::string& k, float def) const { return static_cast<float>(num(k, def)); }
  int i(const std::string& k, int def) const { return static_cast<int>(std::lround(num(k, def))); }
  bool b(const std::string& k, bool def) const {
    auto it = scalars_.find(k);
    const bool v = it == scalars_.end() ? def : (it->second == "true" || it->second == "True" || it->second == "1");
    used_[k] = v ? "true" : "false";
    return v;
  }
  std::string s(const std::string& k, const std::string& def) const {
    auto it = scalars_.find(k);
    const std::string v = it == scalars_.end() ? def : it->second;
    used_[k] = v;
    return v;
  }
  /// Every key the node looked up, with the value it used (for diffing against `ros2 param dump`).
  void dumpUsed(const std::string& path) const {
    std::ofstream o(path);
    for (const auto& kv : used_) o << kv.first << "\t" << kv.second << "\n";
  }
  std::vector<std::string> list(const std::string& k) const {
    auto it = lists_.find(k);
    return it == lists_.end() ? std::vector<std::string>{} : it->second;
  }
  bool has(const std::string& k) const { return scalars_.count(k) > 0; }

 private:
  /// The "ros__parameters" map (at any depth of a "ros2 param dump" file), or the document itself.
  static YAML::Node unwrap(const YAML::Node& n) {
    YAML::Node found = find(n);
    return found.IsDefined() ? found : n;
  }
  static YAML::Node find(const YAML::Node& n) {
    if (!n.IsMap()) return YAML::Node(YAML::NodeType::Undefined);
    if (n["ros__parameters"]) return n["ros__parameters"];
    for (auto it = n.begin(); it != n.end(); ++it) {
      YAML::Node r = find(it->second);
      if (r.IsDefined()) return r;
    }
    return YAML::Node(YAML::NodeType::Undefined);
  }
  void flatten(const YAML::Node& n, const std::string& prefix) {
    for (auto it = n.begin(); it != n.end(); ++it) {
      const std::string key = prefix + it->first.as<std::string>();
      if (it->second.IsMap()) {
        flatten(it->second, key + ".");
      } else if (it->second.IsSequence()) {
        std::vector<std::string> v;
        for (const auto& e : it->second) v.push_back(e.as<std::string>());
        lists_[key] = v;
      } else if (it->second.IsScalar()) {
        scalars_[key] = it->second.as<std::string>();
      }
    }
  }
  std::map<std::string, std::string> scalars_;
  std::map<std::string, std::vector<std::string>> lists_;
  mutable std::map<std::string, std::string> used_;
};

// ------------------------------------------------------------------------------------------------ helpers
nvblox::Transform toNvblox(const Eigen::Isometry3d& T) {
  nvblox::Transform out;
  out.matrix() = T.matrix().cast<float>();
  return out;
}

/// pose = [x y z qw qx qy qz]
Eigen::Isometry3d isometryFromPose(const double* p) {
  Eigen::Isometry3d T = Eigen::Isometry3d::Identity();
  T.translation() = Eigen::Vector3d(p[0], p[1], p[2]);
  T.linear() = Eigen::Quaterniond(p[3], p[4], p[5], p[6]).normalized().toRotationMatrix();
  return T;
}

struct ImageRoiFrac {
  float left{0.f}, right{0.f}, top{0.f}, bottom{0.f};
  bool active() const { return left > 0.f || right > 0.f || top > 0.f || bottom > 0.f; }
};

void zeroDepthBottomFraction(nvblox::DepthImage* depth, double fraction) {
  if (!depth || fraction <= 0.0) return;
  fraction = std::clamp(fraction, 0.0, 1.0);
  const int rows = depth->rows(), cols = depth->cols();
  const int r0 = static_cast<int>(std::lround((1.0 - fraction) * rows));
  for (int r = std::max(0, r0); r < rows; ++r)
    for (int c = 0; c < cols; ++c) (*depth)(r, c) = 0.f;
}

void applyDepthRoi(nvblox::DepthImage* depth, const ImageRoiFrac& roi) {
  if (!depth || !roi.active()) return;
  const int rows = depth->rows(), cols = depth->cols();
  const int c0 = std::clamp(static_cast<int>(std::lround(roi.left * cols)), 0, cols);
  const int c1 = std::clamp(static_cast<int>(std::lround((1.f - roi.right) * cols)), 0, cols);
  const int r0 = std::clamp(static_cast<int>(std::lround(roi.top * rows)), 0, rows);
  const int r1 = std::clamp(static_cast<int>(std::lround((1.f - roi.bottom) * rows)), 0, rows);
  for (int r = 0; r < rows; ++r)
    for (int c = 0; c < cols; ++c)
      if (r < r0 || r >= r1 || c < c0 || c >= c1) (*depth)(r, c) = 0.f;
}

/// Points [N,3] (+ optional per-point time [N] seconds, or ns when |t| > 10) -> device pointcloud. Same rules as the ROS node.
bool cloudToNvblox(const dm::Nd& pts_nd, const dm::Nd* time_nd, nvblox::Pointcloud* out,
                   std::shared_ptr<nvblox::CudaStream> stream, nvblox::Time* max_time_ms,
                   int holdout_every = 0, std::vector<nvblox::Vector3f>* held = nullptr) {
  const size_t n = pts_nd.shape.empty() ? 0 : static_cast<size_t>(pts_nd.shape[0]);
  const float* p = pts_nd.as<float>();
  const bool has_time = time_nd && time_nd->count() == n;
  std::vector<nvblox::Vector3f> pts;
  std::vector<nvblox::Time> times_ms;
  pts.reserve(n);
  int64_t max_ms = 0;
  for (size_t k = 0; k < n; ++k) {
    const float x = p[3 * k], y = p[3 * k + 1], z = p[3 * k + 2];
    if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) continue;
    // evaluation only: a fixed pseudo-random 1/holdout_every of the points is not integrated
    if (holdout_every > 0 && held && ((static_cast<uint32_t>(k) * 2654435761u) >> 8) % holdout_every == 0) {
      held->emplace_back(x, y, z);
      continue;
    }
    pts.emplace_back(x, y, z);
    if (has_time) {
      const float t_s = time_nd->as<float>()[k];
      int64_t ms = 0;
      if (std::isfinite(t_s)) {
        ms = std::fabs(t_s) > 10.f ? static_cast<int64_t>(t_s * 1e-6) : static_cast<int64_t>(std::llround(t_s * 1000.0));
        if (ms < 0) ms = 0;
      }
      times_ms.emplace_back(ms);
      max_ms = std::max(max_ms, ms);
    }
  }
  if (pts.empty()) return false;
  *out = nvblox::Pointcloud(nvblox::MemoryType::kDevice);
  out->copyPointsFromAsync(pts, *stream);
  if (has_time && times_ms.size() == pts.size()) {
    out->copyTimestampsFromAsync(times_ms, *stream);
    *max_time_ms = nvblox::Time(max_ms);
  } else {
    *max_time_ms = nvblox::Time(0);
  }
  stream->synchronize();
  return true;
}

// Held-out lidar points (lidar_holdout_every) against the TSDF voxel that contains each of them, after the frame
// was integrated without them. Range bins [0.3-2.5, 2.5-5, 5-10, 10-max] m.
//   found: the voxel exists and has weight > 0;  near: found and |distance| < 1 voxel;
//   free: found and distance >= 0.9 truncation (the map says "free" at a measured surface).
struct HoldoutStats {
  static constexpr int kBins = 4;
  double n[kBins] = {}, found[kBins] = {}, near[kBins] = {}, free[kBins] = {}, abs_sum[kBins] = {}, eval_ms = 0;
};

// ------------------------------------------------------------------------------------------------ node
class MappingDoraNode {
 public:
  explicit MappingDoraNode(const Params& P) : P_(P) {
    loadParams();
    mapper_ = std::make_unique<MapperCore>(makeMapperConfig());

    ElevationCostConfig ec;
    ec.resolution_m = elevation_resolution_m_ > 0.f ? elevation_resolution_m_ : voxel_size_;
    ec.window_radius_m = local_map_size_m_ > 0.f ? local_map_size_m_ * 0.5f : map_clearing_radius_m_;
    ec.unobserved_luminance = P.f("unobserved_luminance", 128.f);
    ec.tsdf_weight_min = P.f("tsdf_weight_min", 0.001f);
    ec.color_weight_min = P.f("color_weight_min", 0.001f);
    ec.color_z_search_half_band_m = P.f("color_z_search_half_band_m", 0.f);
    ec.color_z_column_above_m = P.f("color_z_column_above_m", 0.f);
    ec.bev_occ_tsdf_max_m = P.f("bev_occ_tsdf_max_m", 0.f);
    ec.robot_height_m = P.f("robot_height_m", 0.4f);
    ec.elev_z_min_rel = P.f("elev_z_min_rel", -1.f);
    ec.elev_z_max_rel = P.f("elev_z_max_rel", 1.5f);
    ec.lethal_slope_deg = P.f("lethal_slope_deg", 60.f);
    ec.do_inpaint = P.b("do_inpaint", true);
    ec.inpaint_resolution_m = P.f("inpaint_resolution_m", 0.25f);
    ec.inpaint_radius = P.i("inpaint_radius", 3);
    ec.elev_median_ksize = P.i("elev_median_ksize", 5);
    {
      const std::string fr = P.s("floor_rule", "hugger");  // top | hugger (terrain_hugger.cuh)
      if (fr != "top" && fr != "hugger") throw std::runtime_error("floor_rule: unknown '" + fr + "' (top | hugger)");
      ec.floor_rule = fr == "hugger" ? 1 : 0;
      // Lowest point of the robot (wheel contact) below map_clearing_frame_id (base_link on the big hound):
      // 0.42 m (Sid, 2026-12-22; same as hound_mujoco dbxle_2_0.xml) until it comes from the full robot model.
      ec.base_to_contact_m = P.f("base_to_contact_m", 0.42f);
      base_to_contact_m_ = ec.base_to_contact_m;
      log_contact_ = P.b("log_contact_check", false);  // every 10 s: the floor around the robot vs the clearing frame
      std::cerr << "[hound_mapping_dora] floor rule " << fr
                << (ec.floor_rule ? " (wheel contact " + std::to_string(ec.base_to_contact_m) + " m below the clearing frame)"
                                  : std::string())
                << "\n";
    }
    extractor_ = std::make_unique<ElevationCostExtractor>(ec);
    // Separate CUDA workspace for the finish step so it never races the BEV scatter.
    finish_extractor_ = std::make_unique<ElevationCostExtractor>(ec);
    prior_bev_ = std::make_unique<PriorBevGpu>();
    maybeLoadPriorBev(ec);
    maybeLoadPriorColumns(P);
    lethal_overlay_ = std::make_unique<LethalOverlayGpu>();
    loadLethalMask();

    lidar_ = nvblox::Lidar(lidar_w_, lidar_h_, lidar_min_range_, lidar_vfov_rad_);
    if (lidar_below_deg_ > 0.f && lidar_above_deg_ > 0.f) {
      constexpr float kDegToRad = static_cast<float>(M_PI / 180.0);
      lidar_ = nvblox::Lidar(lidar_w_, lidar_h_, lidar_min_range_, lidar_below_deg_ * kDegToRad,
                             lidar_above_deg_ * kDegToRad);
    }
    lidar_stream_ = std::make_shared<nvblox::CudaStreamOwning>();
    if (use_soft_maps_) {
      soft_ = std::make_unique<SoftFeatureMap>(voxel_size_);
      soft_z_min_rel_ = ec.elev_z_min_rel;
      soft_z_max_rel_ = ec.elev_z_max_rel;
      soft_weight_min_ = ec.color_weight_min;
    }
    if (use_mask_maps_) {
      mask_ = std::make_unique<MaskMap>(voxel_size_);
      MaskUpdateParams u;  // OctoMap defaults; distance weight as the lidar (linear_with_max)
      u.prob_hit = P.f("mask_prob_hit", u.prob_hit);
      u.prob_miss = P.f("mask_prob_miss", u.prob_miss);
      u.prob_min = P.f("mask_prob_min", u.prob_min);
      u.prob_max = P.f("mask_prob_max", u.prob_max);
      u.prob_threshold = P.f("mask_prob_threshold", u.prob_threshold);
      bool ok = true;
      const std::string wm = P.s("mask_weighting_mode", "linear_with_max");
      u.weighting = parseWeightingMode(wm, &ok);
      if (!ok) throw std::runtime_error("mask_weighting_mode: unknown '" + wm + "'");
      mask_->setUpdate(u);  // throws on bad probabilities
      mask_z_min_rel_ = ec.elev_z_min_rel;
      mask_z_max_rel_ = ec.elev_z_max_rel;
      mask_weight_min_ = P.f("mask_weight_min", 1e-3f);
      std::cerr << "[hound_mapping_dora] mask layer: hit " << u.prob_hit << " miss " << u.prob_miss << " clamp ["
                << u.prob_min << ", " << u.prob_max << "] threshold " << u.prob_threshold << " weighting " << wm
                << "\n";
    }
    odom_.set_horizon_s(P.num("pose_buffer_s", 1.0));

    for (const auto& name : camera_names_) {
      auto slot = std::make_shared<CamSlot>();
      slot->name = name;
      const std::string p = "camera." + name + ".";
      slot->use_depth = P.b(p + "use_depth", P.b("use_depth", true));
      slot->roi = {P.f(p + "roi.left", 0.f), P.f(p + "roi.right", 0.f), P.f(p + "roi.top", 0.f), P.f(p + "roi.bottom", 0.f)};
      slot->integ = loadInteg(p + "projective.", defaultCamInteg());
      slots_["depth_" + name] = slot;
      slot_order_.push_back(slot);  // drain order = camera_names order, like the ROS node's cam_slots_
      std::cerr << "[hound_mapping_dora] camera " << name << " use_depth=" << slot->use_depth << " roi=" << slot->roi.left
                << "/" << slot->roi.right << "/" << slot->roi.top << "/" << slot->roi.bottom
                << " depth_max=" << slot->integ.max_integration_distance_m << "\n";
    }
    worker_ = std::thread([this] { workerLoop(); });
    publisher_ = std::thread([this] { publishLoop(); });
    if (dyn_enabled_) {
      dyn_ = std::make_unique<DynTracker>(dyn_cfg_);
      dyn_thread_ = std::thread([this] { dynLoop(); });
      std::cerr << "[hound_mapping_dora] dynamic agents on (frames " << dyn_frame_template_ << ", horizon "
                << dyn_cfg_.horizon_s << " s, coast " << dyn_cfg_.max_coast_s << " s)\n";
    }
    std::cerr << "[hound_mapping_dora] ready: cameras=" << camera_names_.size() << " lidar=" << use_lidar_
              << " voxel=" << voxel_size_ << " local_map=" << local_map_size_m_ << "m mapper_hz=" << mapper_rate_hz_ << "\n";
  }

  ~MappingDoraNode() {
    stop();
    if (const char* d = std::getenv("HOUND_DUMP_PARAMS")) P_.dumpUsed(d);
  }

  void stop() {
    {
      std::lock_guard<std::mutex> l1(wake_mu_);
      std::lock_guard<std::mutex> l2(pub_mu_);
      running_ = false;
    }
    {
      std::lock_guard<std::mutex> l3(dyn_mu_);
      dyn_running_ = false;
    }
    wake_cv_.notify_all();
    pub_cv_.notify_all();
    dyn_cv_.notify_all();
    if (worker_.joinable()) worker_.join();
    if (publisher_.joinable()) publisher_.join();
    if (dyn_thread_.joinable()) dyn_thread_.join();
    if (dyn_) {
      std::lock_guard<std::mutex> l(dyn_stat_mu_);
      std::cerr << "[hound_mapping_dora] dyn: " << dyn_total_scans_ << " scans, " << dyn_total_dropped_ << " dropped, mean "
                << (dyn_total_scans_ ? dyn_total_ms_ / dyn_total_scans_ : 0.0) << " ms/scan, max " << dyn_total_max_ms_
                << " ms\n";
    }
  }

  void run() {
    std::string id;
    dm::Message msg;
    while (true) {
      dm::Node::Ev ev;
      try {
        ev = node_.next(&id, &msg);
      } catch (const std::exception& e) {
        std::cerr << "[hound_mapping_dora] WARN bad input: " << e.what() << "\n";
        continue;
      }
      if (ev == dm::Node::Ev::Stop) break;
      if (ev != dm::Node::Ev::Input) continue;
      try {
        onInput(id, msg);
      } catch (const std::exception& e) {
        std::cerr << "[hound_mapping_dora] WARN input '" << id << "': " << e.what() << "\n";
      }
    }
    stop();
  }

 private:
  struct CamSlot {
    std::string name;
    bool use_depth{true};
    ImageRoiFrac roi;
    IntegratorSettings integ;
    std::shared_ptr<dm::Message> pending;  // latest depth frame, not yet integrated
    int64_t last_ns{-1};
  };
  struct Job {
    LocalMaps maps;
    int64_t stamp_ns{0};
    float clearing_z{0.f};
    double integrate_ms{0}, bev_ms{0}, loop1_ms{0}, soft_bev_ms{0}, soft_integrate_ms{0};
    uint32_t prior_counts[4]{0, 0, 0, 0};  // prior columns: filled, fused, contradicted, live floor cells
    HoldoutStats holdout;
    // feature_map (soft layer on the BEV grid), empty when no soft maps were integrated
    std::vector<std::string> soft_channels;
    std::vector<uint16_t> soft_floor, soft_colmax, soft_weight;
    // mask_map (mask layer on the BEV grid), empty when no mask bits were integrated
    double mask_integrate_ms{0}, mask_decay_ms{0}, mask_bev_ms{0};
    std::vector<std::string> mask_channels;
    std::vector<uint64_t> mask_floor, mask_column, mask_word;  // word: with mask_readout_file (then no floor/column)
    std::vector<std::string> mask_outputs;
    std::vector<float> mask_weight;
    std::vector<int8_t> mask_logodds;  // [C*H*W], only with mask_publish_logodds
  };

  // ---- params
  IntegratorSettings defaultCamInteg() const {
    IntegratorSettings s;
    s.max_integration_distance_m = P_.f("max_integration_distance_m", 15.f);
    s.truncation_distance_vox = P_.f("truncation_distance_vox", 4.f);
    s.max_weight = P_.f("projective_max_weight", 5.f);
    s.weighting_function_type = parseWeightingMode(P_.s("weighting_mode", "inverse_square"));
    s.invalid_depth_decay_factor = P_.f("invalid_depth_decay_factor", -1.f);
    s.ray_subsampling_factor = P_.i("raycast_subsampling_factor", 4);
    s.measurement_weight = P_.f("color_measurement_weight", 0.8f);
    s.color_max_integration_distance_m = P_.f("color_max_integration_distance_m", 7.f);
    s.sphere_tracer_max_ray_length_m = P_.f("color_sphere_tracer_max_ray_length_m", 15.f);
    s.sphere_tracing_ray_subsampling_factor = P_.i("color_sphere_tracing_ray_subsampling_factor", 4);
    return s;
  }
  IntegratorSettings loadInteg(const std::string& prefix, IntegratorSettings s) const {
    s.max_integration_distance_m = P_.f(prefix + "max_integration_distance_m", s.max_integration_distance_m);
    s.max_integration_distance_m = P_.f(prefix + "depth_integrator_max_integration_distance_m", s.max_integration_distance_m);
    s.truncation_distance_vox = P_.f(prefix + "truncation_distance_vox", s.truncation_distance_vox);
    s.max_weight = P_.f(prefix + "max_weight", s.max_weight);
    const std::string mode = P_.s(prefix + "weighting_mode", "");
    if (!mode.empty()) s.weighting_function_type = parseWeightingMode(mode);
    s.invalid_depth_decay_factor = P_.f(prefix + "invalid_depth_decay_factor", s.invalid_depth_decay_factor);
    s.ray_subsampling_factor = P_.i(prefix + "ray_subsampling_factor", s.ray_subsampling_factor);
    s.measurement_weight = P_.f(prefix + "measurement_weight", s.measurement_weight);
    s.sphere_tracer_max_ray_length_m = P_.f(prefix + "sphere_tracer_max_ray_length_m", s.sphere_tracer_max_ray_length_m);
    s.color_max_integration_distance_m = P_.f(prefix + "color_max_integration_distance_m", s.color_max_integration_distance_m);
    s.color_max_integration_distance_m =
        P_.f(prefix + "color_integrator_max_integration_distance_m", s.color_max_integration_distance_m);
    s.sphere_tracing_ray_subsampling_factor =
        P_.i(prefix + "sphere_tracing_ray_subsampling_factor", s.sphere_tracing_ray_subsampling_factor);
    const float stw = P_.f(prefix + "sphere_tracing_measurement_weight", s.measurement_weight);
    if (stw > 0.f) s.measurement_weight = stw;
    return s;
  }
  MapperConfig makeMapperConfig() const {
    MapperConfig mc;
    mc.voxel_size_m = voxel_size_;
    mc.max_integration_distance_m = P_.f("max_integration_distance_m", 15.f);
    mc.lidar_max_integration_distance_m = P_.f("lidar_max_integration_distance_m", 15.f);
    mc.map_clearing_radius_m = map_clearing_radius_m_;
    mc.truncation_distance_vox = P_.f("truncation_distance_vox", 4.f);
    mc.max_weight = P_.f("projective_max_weight", 5.f);
    mc.weighting_function_type = parseWeightingMode(P_.s("weighting_mode", "inverse_square"));
    mc.invalid_depth_decay_factor = P_.f("invalid_depth_decay_factor", -1.f);
    mc.raycast_subsampling_factor = P_.i("raycast_subsampling_factor", 4);
    mc.color_max_integration_distance_m = P_.f("color_max_integration_distance_m", 7.f);
    mc.color_sphere_tracer_max_ray_length_m = P_.f("color_sphere_tracer_max_ray_length_m", 15.f);
    mc.color_sphere_tracing_ray_subsampling_factor = P_.i("color_sphere_tracing_ray_subsampling_factor", 4);
    mc.color_measurement_weight = P_.f("color_measurement_weight", 0.8f);
    return mc;
  }
  void loadParams() {
    global_frame_ = P_.s("global_frame", "odom");
    base_frame_ = P_.s("base_frame", "base_link");
    clearing_frame_ = P_.s("map_clearing_frame_id", "camera_link");
    voxel_size_ = P_.f("voxel_size", 0.05f);
    elevation_resolution_m_ = P_.f("elevation_resolution", 0.05f);
    map_clearing_radius_m_ = P_.f("map_clearing_radius_m", 32.f);
    local_map_size_m_ = P_.f("local_map_size_m", 0.f);
    depth_ignore_bottom_fraction_ = std::clamp(P_.num("depth_ignore_bottom_fraction", 0.0), 0.0, 1.0);
    camera_names_ = P_.list("camera_names");
    mapper_rate_hz_ = P_.num("mapper_rate_hz", 20.0);
    if (mapper_rate_hz_ <= 0.0) mapper_rate_hz_ = P_.num("publish_map_rate_hz", 20.0);
    clear_rate_hz_ = P_.num("map_clear_rate_hz", 1.0);  // each clear checks every block: 10 to 25 ms
    tf_fallback_to_latest_ = P_.b("tf_fallback_to_latest", true);
    layer_cake_path_ = P_.s("layer_cake_path", "");

    use_lidar_ = P_.b("lidar.lidar.use_lidar", P_.b("use_lidar", true));
    lidar_integ_ = defaultCamInteg();
    lidar_integ_.max_integration_distance_m = P_.f("lidar_max_integration_distance_m", 15.f);
    lidar_integ_ = loadInteg("lidar.lidar.projective.", lidar_integ_);
    lidar_w_ = P_.i("lidar.lidar.width", P_.i("lidar_width", 360));
    lidar_h_ = P_.i("lidar.lidar.height", P_.i("lidar_height", 90));
    lidar_below_deg_ = P_.f("lidar.lidar.elevation_below_deg", P_.f("lidar_elevation_below_deg", 0.f));
    lidar_above_deg_ = P_.f("lidar.lidar.elevation_above_deg", P_.f("lidar_elevation_above_deg", 0.f));
    lidar_vfov_rad_ = P_.f("lidar.lidar.vertical_fov_rad", P_.f("lidar_vertical_fov_rad", 2.094395f));
    lidar_min_range_ = P_.f("lidar.lidar.min_valid_range_m", P_.f("lidar_min_valid_range_m", 0.3f));
    lidar_mc_ = P_.b("lidar.lidar.use_lidar_motion_compensation", P_.b("use_lidar_motion_compensation", false));
    // Lidar image size from the range at which 1 px must cover at most 1 voxel (user: 12 m, 2026-12-21). > 0 overrides
    // width / height. nvblox needs an even width, and its row step is fov / (height - 1).
    lidar_image_range_m_ = P_.f("lidar_image_range_m", 12.f);
    if (lidar_image_range_m_ > 0.f) {
      const float fov = lidar_below_deg_ > 0.f && lidar_above_deg_ > 0.f
                            ? (lidar_below_deg_ + lidar_above_deg_) * static_cast<float>(M_PI / 180.0)
                            : lidar_vfov_rad_;
      lidar_w_ = 2 * static_cast<int>(std::ceil(M_PI * lidar_image_range_m_ / voxel_size_));
      lidar_h_ = static_cast<int>(std::ceil(fov * lidar_image_range_m_ / voxel_size_)) + 1;
      std::cerr << "[hound_mapping_dora] lidar image " << lidar_w_ << "x" << lidar_h_ << " (1 px <= " << voxel_size_
                << " m at " << lidar_image_range_m_ << " m)\n";
    }
    lidar_footprint_ = P_.b("lidar_footprint_fill", true);
    lidar_holdout_every_ = P_.i("lidar_holdout_every", 0);
    if (lidar_footprint_ && lidar_mc_)
      throw std::runtime_error("lidar_footprint_fill does not do motion compensation: set use_lidar_motion_compensation false");
    prior_layer_cake_path_ = P_.s("prior_layer_cake_path", "");
    prior_fill_enabled_ = P_.b("prior_fill_enabled", true);
    prior_xyz_yaw_ = {0.0, 0.0, 0.0, 0.0};
    if (const auto v = P_.list("prior_xyz_yaw"); v.size() >= 4)
      for (int i = 0; i < 4; ++i) prior_xyz_yaw_[i] = std::stod(v[i]);
    lethal_map_path_ = P_.s("lethal_map_path", "");
    map_frame_ = P_.s("map_frame", "map");
    save_map_odom_tf_ = P_.b("save_map_odom_tf", true);
    use_soft_maps_ = P_.b("use_soft_maps", false);
    soft_frame_template_ = P_.s("soft_frame_template", "{name}_color_optical_frame");
    // nvblox needs grid rows and cols divisible by this (YOLOE grid 160 x 90). 1 = the color path's ray density
    // (640 x 360 with factor 4).
    soft_ray_sub_ = P_.i("soft_sphere_tracing_ray_subsampling_factor", 1);
    use_mask_maps_ = P_.b("use_mask_maps", false);
    mask_frame_template_ = P_.s("mask_frame_template", soft_frame_template_);
    mask_ray_sub_ = P_.i("mask_sphere_tracing_ray_subsampling_factor", 1);
    mask_publish_logodds_ = P_.b("mask_publish_logodds", false);
    mask_decay_half_life_s_ = P_.f("mask_decay_half_life_s", 1.f);
    mask_decay_prompts_ = P_.list("mask_decay_prompts");
    if (mask_decay_prompts_.empty()) mask_decay_prompts_ = {"person", "bicycle", "car", "truck"};
    dyn_enabled_ = P_.b("dyn.enabled", false);
    dyn_frame_template_ = P_.s("dyn.frame_template", mask_frame_template_);
    {
      DynConfig& d = dyn_cfg_;
      auto F = [&](const char* k, float* v) { *v = P_.f(std::string("dyn.") + k, *v); };
      auto D = [&](const char* k, double* v) { *v = P_.num(std::string("dyn.") + k, *v); };
      auto I = [&](const char* k, int* v) { *v = P_.i(std::string("dyn.") + k, *v); };
      F("min_range_m", &d.min_range_m), F("max_range_m", &d.max_range_m), F("ground_clear_m", &d.ground_clear_m);
      F("max_height_m", &d.max_height_m), F("ground_window_m", &d.ground_window_m), D("ground_every_s", &d.ground_every_s);
      D("mask_window_s", &d.mask_window_s), D("max_wait_s", &d.max_wait_s), I("mask_keep", &d.mask_keep);
      F("range_gap_m", &d.range_gap_m), F("cluster_frac", &d.cluster_frac), F("merge_m", &d.merge_m);
      F("gate_margin_m", &d.gate_margin_m), F("static_margin_m", &d.static_margin_m), I("gate_min_pts", &d.gate_min_pts);
      D("gate_only_max_s", &d.gate_only_max_s), F("assoc_chi2", &d.assoc_chi2), F("assoc_max_m", &d.assoc_max_m);
      I("confirm_hits", &d.confirm_hits), I("tentative_max_miss", &d.tentative_max_miss), D("max_coast_s", &d.max_coast_s);
      F("max_sigma_m", &d.max_sigma_m), F("horizon_s", &d.horizon_s), F("horizon_step_s", &d.horizon_step_s);
      F("max_inflate_m", &d.max_inflate_m);
      dyn_max_queue_ = P_.i("dyn.max_queue", 8);
    }
    mask_readout_file_ = P_.s("mask_readout_file", "");
    mask_readout_.above_margin_m = P_.f("mask_above_margin_m", 0.25f);  // > TSDF truncation band (painted by the layer)
    if (!mask_readout_file_.empty()) loadMaskReadout(mask_readout_file_);
    if (P_.b("use_color", false) || P_.b("use_people_mask", false))
      std::cerr << "[hound_mapping_dora] WARN color / people-mask integration is not supported yet; depth + lidar only\n";
  }

  // ---- inputs (main thread)
  void onInput(const std::string& id, dm::Message& msg) {
    if (id == "odometry") {
      auto pose = msg.body["pose"].nd();
      StampedOdomPose s;
      s.stamp_ns = msg.body["stamp_ns"].i64();
      s.T_odom_base = isometryFromPose(pose.as<double>());
      last_odom_ns_ = s.stamp_ns;
      odom_.push(std::move(s));
    } else if (id == "clock") {
      clock_ns_ = msg.body["stamp_ns"].i64();  // sim time (bag replay); never connected on the robot -> system clock
    } else if (id == "static_tf") {
      auto tfs = msg.body["transforms"];
      {
        std::lock_guard<std::mutex> lock(tf_mu_);
        for (size_t i = 0; i < tfs.list_size(); ++i) {
          auto t = tfs.at(i);
          parent_of_[t["child"].str()] = {t["parent"].str(), isometryFromPose(t["pose"].nd().as<double>())};
        }
        T_base_cache_.clear();
      }
    } else if (id == "map_odom") {
      const Eigen::Isometry3d T = isometryFromPose(msg.body["pose"].nd().as<double>());
      std::lock_guard<std::mutex> lock(tf_mu_);
      parent_of_[global_frame_] = {msg.body["parent"].str(), T};   // the lethal overlay looks it up before each publish
      T_map_odom_ = T;
      map_odom_ns_ = msg.body["stamp_ns"].i64();
    } else if (id == "lidar") {
      auto sp = std::make_shared<dm::Message>(std::move(msg));  // shared by the mapper and the dyn thread (read only)
      if (dyn_) pushDyn(sp, false);
      if (!use_lidar_) return;
      std::lock_guard<std::mutex> lock(inbox_mu_);
      pending_lidar_ = std::move(sp);
      requestDrain();
    } else if (id == "soft_maps") {
      if (!soft_) return;
      std::lock_guard<std::mutex> lock(inbox_mu_);
      pending_soft_ = std::make_shared<dm::Message>(std::move(msg));
      requestDrain();
    } else if (id == "mask_bits") {
      auto sp = std::make_shared<dm::Message>(std::move(msg));
      if (dyn_) pushDyn(sp, true);
      if (!mask_) return;
      std::lock_guard<std::mutex> lock(inbox_mu_);
      pending_mask_ = std::move(sp);
      requestDrain();
    } else if (id == "map_clear") {
      std::lock_guard<std::mutex> lock(wake_mu_);
      clear_requested_ = true;
      drain_soon_ = true;
      wake_cv_.notify_one();
    } else if (id == "save_layer_cake") {
      std::lock_guard<std::mutex> lock(wake_mu_);
      save_requested_ = true;
      drain_soon_ = true;
      wake_cv_.notify_one();
    } else if (auto it = slots_.find(id); it != slots_.end()) {
      if (!it->second->use_depth) return;
      auto m = std::make_shared<dm::Message>(std::move(msg));
      {
        std::lock_guard<std::mutex> lock(inbox_mu_);
        it->second->pending = std::move(m);
      }
      requestDrain();
    }
  }

  void requestDrain() {
    {
      std::lock_guard<std::mutex> lock(wake_mu_);
      drain_soon_ = true;
    }
    wake_cv_.notify_one();
  }

  // ---- transforms
  bool T_base_of(const std::string& frame, Eigen::Isometry3d* T) {
    if (frame == base_frame_) {
      *T = Eigen::Isometry3d::Identity();
      return true;
    }
    std::lock_guard<std::mutex> lock(tf_mu_);
    if (auto c = T_base_cache_.find(frame); c != T_base_cache_.end()) {
      *T = c->second;
      return true;
    }
    Eigen::Isometry3d acc = Eigen::Isometry3d::Identity();
    std::string cur = frame;
    for (int hops = 0; hops < 16; ++hops) {
      if (cur == base_frame_) {
        T_base_cache_[frame] = acc;
        *T = acc;
        return true;
      }
      auto it = parent_of_.find(cur);
      if (it == parent_of_.end()) return false;
      acc = it->second.second * acc;
      cur = it->second.first;
    }
    return false;
  }

  /// T_odom_sensor at stamp_ns (odom pose buffer x static chain base <- sensor).
  bool lookupTf(const std::string& source, int64_t stamp_ns, nvblox::Transform* T_out) {
    if (source == global_frame_) {
      *T_out = nvblox::Transform::Identity();
      return true;
    }
    Eigen::Isometry3d T_odom_base = Eigen::Isometry3d::Identity();
    const bool ok = stamp_ns > 0 ? odom_.pose_at(stamp_ns, &T_odom_base, tf_fallback_to_latest_) : odom_.latest(&T_odom_base);
    if (!ok) {
      warnThrottled("odom pose buffer miss for " + source);
      return false;
    }
    Eigen::Isometry3d T_base_src = Eigen::Isometry3d::Identity();
    if (source != base_frame_ && !T_base_of(source, &T_base_src)) {
      warnThrottled("no static TF chain " + base_frame_ + " <- " + source);
      return false;
    }
    *T_out = toNvblox(T_odom_base * T_base_src);
    return true;
  }

  void warnThrottled(const std::string& what) {
    std::lock_guard<std::mutex> lock(warn_mu_);
    const auto now = Clock::now();
    if (now - last_warn_ < std::chrono::seconds(2)) return;
    last_warn_ = now;
    std::cerr << "[hound_mapping_dora] WARN " << what << "\n";
  }

  // ---- worker: integrate + BEV
  void workerLoop() {
    const double hz = mapper_rate_hz_ > 1e-3 ? mapper_rate_hz_ : 10.0;
    const auto period = std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(1.0 / hz));
    while (true) {
      {
        std::lock_guard<std::mutex> lock(wake_mu_);
        if (!running_) return;
      }
      const auto start = Clock::now();
      try {
        drainOnce();
      } catch (const std::exception& e) {
        std::cerr << "[hound_mapping_dora] ERROR drain: " << e.what() << "\n";
      }
      std::unique_lock<std::mutex> lock(wake_mu_);
      wake_cv_.wait_until(lock, start + period, [this] { return !running_; });
      if (!running_) return;
    }
  }

  bool rateOk(int64_t* last_ns, double hz, int64_t now_ns) {
    if (hz <= 0.0) return false;
    if (*last_ns == 0) {
      *last_ns = now_ns;
      return true;
    }
    if (static_cast<double>(now_ns - *last_ns) * 1e-9 + 1e-9 < 1.0 / hz) return false;
    *last_ns = now_ns;
    return true;
  }

  void drainOnce() {
    bool do_save = false, do_clear = false;
    {
      std::lock_guard<std::mutex> lock(wake_mu_);
      do_save = save_requested_;
      do_clear = clear_requested_;
      save_requested_ = clear_requested_ = false;
    }
    if (do_save && !layer_cake_path_.empty()) {
      std::filesystem::create_directories(std::filesystem::path(layer_cake_path_).parent_path());
      const auto t0 = Clock::now();
      const bool ok = mapper_->saveLayerCake(layer_cake_path_);
      std::cerr << "[hound_mapping_dora] saveLayerCake " << (ok ? "OK" : "FAILED") << " in " << msSince(t0) << " ms -> "
                << layer_cake_path_ << "\n";
      if (ok) maybeSaveMapOdomTf();
    }
    if (do_clear) {
      mapper_->clear();
      if (soft_) soft_->clear();
      if (mask_) mask_->clear();
      std::lock_guard<std::mutex> lock(pub_mu_);
      pending_job_.reset();
      std::cerr << "[hound_mapping_dora] map_clear: TSDF emptied\n";
    }

    const auto t_all = Clock::now();
    std::shared_ptr<dm::Message> lidar_msg, soft_msg, mask_msg;
    std::vector<std::pair<std::shared_ptr<CamSlot>, std::shared_ptr<dm::Message>>> depth_msgs;
    {
      std::lock_guard<std::mutex> lock(inbox_mu_);
      lidar_msg = pending_lidar_;
      soft_msg = std::move(pending_soft_);
      pending_soft_.reset();
      mask_msg = std::move(pending_mask_);
      pending_mask_.reset();
      for (auto& slot : slot_order_) {
        depth_msgs.push_back({slot, slot->pending});
        slot->pending.reset();
      }
    }

    double integrate_ms = 0.0;
    int64_t stamp_for_map = 0;

    // depth (coarse) -> lidar (correct geometry)
    for (auto& [slot, m] : depth_msgs) {
      if (!m) continue;
      const int64_t ns = m->body["stamp_ns"].i64();
      if (ns == slot->last_ns) continue;
      const auto t0 = Clock::now();
      nvblox::Transform T_L_C;
      if (lookupTf(m->body["frame_id"].str(), ns, &T_L_C)) {
        auto d = m->body["depth"].nd();
        auto K = m->body["intrinsics"].nd();
        const int rows = static_cast<int>(d.shape[0]), cols = static_cast<int>(d.shape[1]);
        const double* k = K.as<double>();
        nvblox::Camera cam(static_cast<float>(k[0]), static_cast<float>(k[4]), static_cast<float>(k[2]),
                           static_cast<float>(k[5]), cols, rows);
        nvblox::DepthImage depth(rows, cols, nvblox::MemoryType::kHost);
        std::memcpy(depth.dataPtr(), d.data, d.nbytes);
        zeroDepthBottomFraction(&depth, depth_ignore_bottom_fraction_);
        applyDepthRoi(&depth, slot->roi);
        mapper_->applyTsdfSettings(slot->integ, false);
        mapper_->integrateDepth(depth, T_L_C, cam, std::nullopt);
        slot->last_ns = ns;
        stamp_for_map = ns;
      }
      integrate_ms += msSince(t0);
    }

    if (lidar_msg && use_lidar_) {
      const auto t0 = Clock::now();
      const int64_t ns = lidar_msg->body["stamp_ns"].i64();
      nvblox::Transform T_L_S;
      if (lookupTf(lidar_msg->body["frame_id"].str(), ns, &T_L_S)) {
        nvblox::Pointcloud cloud(nvblox::MemoryType::kDevice);
        nvblox::Time scan_duration_ms(0);
        auto pts = lidar_msg->body["points"].nd();
        std::optional<dm::Nd> tnd;
        if (lidar_msg->body.has("time")) tnd = lidar_msg->body["time"].nd();
        std::vector<nvblox::Vector3f> held;
        if (cloudToNvblox(pts, tnd ? &*tnd : nullptr, &cloud, lidar_stream_, &scan_duration_ms, lidar_holdout_every_, &held)) {
          bool do_mc = lidar_mc_;
          std::optional<nvblox::Transform> T_end;
          std::optional<nvblox::Time> duration;
          if (do_mc) {
            if (static_cast<int64_t>(scan_duration_ms) <= 0 || !cloud.timestamps_ms().has_value()) {
              do_mc = false;
            } else {
              nvblox::Transform T_end_tf;
              if (lookupTf(lidar_msg->body["frame_id"].str(), ns + static_cast<int64_t>(scan_duration_ms) * 1000000, &T_end_tf)) {
                T_end = T_end_tf;
                duration = scan_duration_ms;
              } else {
                do_mc = false;
              }
            }
          }
          mapper_->applyTsdfSettings(lidar_integ_, true);
          if (lidar_footprint_) {
            const auto t_image = Clock::now();
            lidarFootprintDepthImage(cloud, lidar_, voxel_size_, &lidar_fp_image_, &lidar_fp_keys_, *lidar_stream_);
            Timings::get().add("loop 1: lidar image", msSince(t_image));
            mapper_->mapper().integrateDepth(lidar_fp_image_, T_L_S, lidar_);
          } else {
            mapper_->integrateLidar(cloud, T_L_S, lidar_, do_mc, T_end, duration);
          }
          lidar_held_ = std::move(held);
          lidar_held_T_L_S_ = T_L_S;
          if (stamp_for_map == 0) stamp_for_map = ns;
          Timings::get().add("loop 1: lidar into the 3D map, with its image", msSince(t0));
          std::lock_guard<std::mutex> lock(inbox_mu_);
          if (pending_lidar_ == lidar_msg) pending_lidar_.reset();
        }
      }
      integrate_ms += msSince(t0);
    }
    HoldoutStats holdout;
    if (!lidar_held_.empty()) {
      holdout = evalHoldout();
      lidar_held_.clear();
    }

    // soft maps paint the TSDF after the geometry, like the ROS node's color step
    double soft_integrate_ms = 0.0;
    if (soft_msg) {
      const auto t0 = Clock::now();
      integrateSoftMaps(*soft_msg, &stamp_for_map);
      soft_integrate_ms = msSince(t0);
      integrate_ms += soft_integrate_ms;
    }
    double mask_integrate_ms = 0.0;
    if (mask_msg) {
      const auto t0 = Clock::now();
      integrateMaskBits(*mask_msg, &stamp_for_map);
      mask_integrate_ms = msSince(t0);
      Timings::get().add("loop 1: prompts into the 3D map", mask_integrate_ms);
      integrate_ms += mask_integrate_ms;
    }

    double mask_decay_ms = 0.0;
    if (mask_ && mask_decay_half_life_s_ > 0.f && stamp_for_map != 0) {
      const auto t0 = Clock::now();
      const double dt = (stamp_for_map - last_decay_ns_) * 1e-9;  // stamps can step back a little; far back = the bag looped
      if (dt > 0.0 || dt < -1.0) last_decay_ns_ = stamp_for_map;
      if (dt > 0.0)
        mask_->decayMarked(std::exp2(-static_cast<float>(std::min(dt, 1.0)) / mask_decay_half_life_s_),
                           &mapper_->mapper().tsdf_layer());
      mask_decay_ms = msSince(t0);
      Timings::get().add("loop 1: fade people and vehicles", mask_decay_ms);
    }

    int64_t stamp_ns = stamp_for_map;
    if (stamp_ns == 0) {
      // Nothing new integrated: the map still follows the robot. Same as the ROS node's now():
      // the clock input if it is connected (bag replay), else the system clock.
      stamp_ns = clock_ns_.load();
      if (stamp_ns == 0)
        stamp_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::system_clock::now().time_since_epoch()).count();
      if (last_odom_ns_ == 0) return;  // no pose yet
    }
    nvblox::Transform T_L_clear;
    if (!lookupTf(clearing_frame_, stamp_ns, &T_L_clear)) return;
    if (rateOk(&last_clear_ns_, clear_rate_hz_, stamp_ns)) {
      const Timed timed("loop 1: clear far blocks, on the maps that clear");
      mapper_->clearOutsideRadius(T_L_clear.translation());
      if (soft_) soft_->clearOutsideRadius(T_L_clear.translation(), map_clearing_radius_m_);
      if (mask_) mask_->clearOutsideRadius(T_L_clear.translation(), map_clearing_radius_m_);
    }

    if (prior_columns_) {
      const Timed timed("loop 1: place the prior map");
      placePriorColumns(stamp_ns, T_L_clear.translation().cast<double>());
    }
    const auto t_heights = Clock::now();
    ExtractTiming bev_timing;
    Job job;
    job.maps = extractor_->extractBev(mapper_->mapper().tsdf_layer(), mapper_->mapper().color_layer(),
                                      T_L_clear.translation(), T_L_clear.translation().z(), &bev_timing);
    Timings::get().add("loop 1: heights from above", msSince(t_heights));
    job.stamp_ns = stamp_ns;
    job.clearing_z = T_L_clear.translation().z();
    if (log_contact_ && job.maps.width > 0 && rateOk(&last_contact_log_ns_, 0.1, stamp_ns)) {
      // Diagnostic for base_to_contact_m: median floor 0.4-1.0 m around the robot, relative to the clearing frame.
      std::vector<float> zs;
      const int cx = job.maps.width / 2, cy = job.maps.height / 2;
      const int r0 = static_cast<int>(0.4f / job.maps.resolution), r1 = static_cast<int>(1.0f / job.maps.resolution);
      for (int y = std::max(0, cy - r1); y < std::min(job.maps.height, cy + r1); ++y)
        for (int x = std::max(0, cx - r1); x < std::min(job.maps.width, cx + r1); ++x) {
          const int d2 = (x - cx) * (x - cx) + (y - cy) * (y - cy);
          if (d2 < r0 * r0 || d2 > r1 * r1 || job.maps.observed.at<uint8_t>(y, x) == 0) continue;
          zs.push_back(job.maps.elevation.at<float>(y, x));
        }
      if (zs.size() > 50) {
        std::nth_element(zs.begin(), zs.begin() + zs.size() / 2, zs.end());
        std::cerr << "[hound_mapping_dora] contact check: median floor 0.4-1.0 m around the robot is "
                  << (job.clearing_z - zs[zs.size() / 2]) << " m below the clearing frame (" << zs.size()
                  << " cells; base_to_contact_m " << base_to_contact_m_ << ")\n";
      }
    }
    job.integrate_ms = integrate_ms;
    job.soft_integrate_ms = soft_integrate_ms;
    job.holdout = holdout;
    job.bev_ms = bev_timing.bev_ms;
    if (prior_columns_) std::copy(prior_columns_->last, prior_columns_->last + 4, job.prior_counts);
    if (soft_ && !soft_channels_.empty() && job.maps.width > 0) {
      const auto t_s = Clock::now();
      SoftBevParams sp;
      sp.origin_x = job.maps.origin_x;
      sp.origin_y = job.maps.origin_y;
      sp.resolution = job.maps.resolution;
      sp.width = job.maps.width;
      sp.height = job.maps.height;
      sp.z_min = job.clearing_z + soft_z_min_rel_;  // same Z window as extractBev
      sp.z_max = job.clearing_z + soft_z_max_rel_;
      sp.weight_min = soft_weight_min_;
      const size_t n = static_cast<size_t>(sp.width) * sp.height;
      job.soft_floor.resize(n * kSoftChannels);
      job.soft_colmax.resize(n * kSoftChannels);
      job.soft_weight.resize(n);
      soft_->toBev(sp, reinterpret_cast<const float*>(job.maps.elevation.data), job.maps.observed.data,
                   job.soft_floor.data(), job.soft_colmax.data(), job.soft_weight.data());
      job.soft_channels = soft_channels_;
      job.soft_bev_ms = msSince(t_s);
    }
    job.mask_integrate_ms = mask_integrate_ms;
    job.mask_decay_ms = mask_decay_ms;
    if (mask_ && !mask_channels_.empty() && job.maps.width > 0) {
      const auto t_m = Clock::now();
      MaskBevParams mp;
      mp.origin_x = job.maps.origin_x;
      mp.origin_y = job.maps.origin_y;
      mp.resolution = job.maps.resolution;
      mp.width = job.maps.width;
      mp.height = job.maps.height;
      mp.z_min = job.clearing_z + mask_z_min_rel_;  // same Z window as extractBev
      mp.z_max = job.clearing_z + mask_z_max_rel_;
      mp.weight_min = mask_weight_min_;
      const size_t n = static_cast<size_t>(mp.width) * mp.height;
      const int c = static_cast<int>(mask_channels_.size());
      job.mask_weight.resize(n);
      if (!readout_names_.empty()) {
        job.mask_word.resize(n);
        mask_->toBevWord(mp, c, mask_readout_, reinterpret_cast<const float*>(job.maps.elevation.data),
                         job.maps.observed.data, job.mask_word.data(), job.mask_weight.data(),
                         prior_columns_ && prior_bits_ && prior_columns_->enabled() ? prior_columns_.get() : nullptr);
        job.mask_outputs = readout_names_;
      } else {
        job.mask_floor.resize(n);
        job.mask_column.resize(n);
        if (mask_publish_logodds_) job.mask_logodds.resize(n * c);
        mask_->toBev(mp, c, reinterpret_cast<const float*>(job.maps.elevation.data), job.maps.observed.data,
                     job.mask_floor.data(), job.mask_column.data(), job.mask_weight.data(),
                     mask_publish_logodds_ ? job.mask_logodds.data() : nullptr);
      }
      job.mask_channels = mask_channels_;
      job.mask_bev_ms = msSince(t_m);
      Timings::get().add("loop 1: prompts from above", job.mask_bev_ms);
    }
    job.loop1_ms = msSince(t_all);
    Timings::get().add("loop 1", job.loop1_ms);
    {
      std::lock_guard<std::mutex> lock(pub_mu_);
      pending_job_ = std::move(job);  // latest-only: a stale BEV is dropped if the finish step is behind
    }
    pub_cv_.notify_one();
  }

  /// One soft_maps message: each camera of camera_names (in that order) paints the soft layer once per stamp.
  void integrateSoftMaps(const dm::Message& m, int64_t* stamp_for_map) {
    std::vector<std::string> names;
    auto chans = m.body["channels"];
    for (size_t i = 0; i < chans.list_size(); ++i) names.push_back(chans.at(i).str());
    if (names.size() > static_cast<size_t>(kSoftChannels)) {
      warnThrottled("soft_maps has " + std::to_string(names.size()) + " channels; using the first " +
                    std::to_string(kSoftChannels));
      names.resize(kSoftChannels);
    }
    const int64_t version = m.body["prompt_version"].i64();
    if (version != soft_prompt_version_ || names != soft_channels_) {
      // Channels mean other prompts now: old features would be read as the new ones.
      if (!soft_channels_.empty()) std::cerr << "[hound_mapping_dora] soft_maps prompts changed: soft layer cleared\n";
      soft_->clear();
      soft_prompt_version_ = version;
      soft_channels_ = names;
    }
    auto cams = m.body["cameras"];
    for (const auto& slot : slot_order_) {
      for (size_t i = 0; i < cams.list_size(); ++i) {
        auto c = cams.at(i);
        if (c["name"].str() != slot->name) continue;
        if (blank(c)) break;
        if (!c.has("K")) {
          warnThrottled("soft_maps camera " + slot->name + " has no K");
          break;
        }
        const int64_t ns = std::llround(c["stamp"].f64() * 1e9);
        int64_t& last = soft_last_ns_[slot->name];
        if (ns == last) break;
        std::string frame = soft_frame_template_;
        if (const auto at = frame.find("{name}"); at != std::string::npos) frame.replace(at, 6, slot->name);
        nvblox::Transform T_L_C;
        if (!lookupTf(frame, ns, &T_L_C)) break;
        const dm::Nd maps = c["maps"].nd();
        if (maps.shape.size() != 3 || maps.dtype != "<f2") throw dm::Error("soft_maps maps must be <f2 [C,H,W], got " + maps.dtype);
        const int C = static_cast<int>(maps.shape[0]), H = static_cast<int>(maps.shape[1]), W = static_cast<int>(maps.shape[2]);
        const int use_c = std::min({C, kSoftChannels, static_cast<int>(names.size())});
        const size_t hw = static_cast<size_t>(H) * W;
        std::vector<uint16_t> hwc(hw * kSoftChannels, 0);  // float16 bits, channels >= use_c stay 0
        const uint16_t* src = maps.as<uint16_t>();
        for (int k = 0; k < use_c; ++k)
          for (size_t px = 0; px < hw; ++px) hwc[px * kSoftChannels + k] = src[k * hw + px];
        static_assert(sizeof(SoftArray) == kSoftChannels * sizeof(uint16_t), "SoftArray layout");
        SoftImage img(nvblox::MemoryType::kDevice);
        img.copyFrom(H, W, reinterpret_cast<const SoftArray*>(hwc.data()));
        const double* k = c["K"].nd().as<double>();
        const nvblox::Camera cam(static_cast<float>(k[0]), static_cast<float>(k[4]), static_cast<float>(k[2]),
                                 static_cast<float>(k[5]), W, H);
        IntegratorSettings s = slot->integ;  // the camera's color settings, as mapper_->applyColorSettings
        s.sphere_tracing_ray_subsampling_factor = soft_ray_sub_;
        soft_->applySettings(s);
        soft_->integrate(img, T_L_C, cam, mapper_->mapper().tsdf_layer());
        last = ns;
        if (*stamp_for_map == 0) *stamp_for_map = ns;
        break;
      }
    }
  }

  /// The camera gives no images (camera_frame "valid"): use nothing of this entry.
  static bool blank(const dm::View& camera) { return camera.has("valid") && !camera["valid"].boolean(); }

  /// One mask_bits message: each camera of camera_names (in that order) updates the mask layer once per stamp.
  void integrateMaskBits(const dm::Message& m, int64_t* stamp_for_map) {
    std::vector<std::string> names;
    auto chans = m.body["channels"];
    for (size_t i = 0; i < chans.list_size(); ++i) names.push_back(chans.at(i).str());
    if (names.size() > static_cast<size_t>(kMaskChannels)) {
      warnThrottled("mask_bits has " + std::to_string(names.size()) + " channels; using the first " +
                    std::to_string(kMaskChannels));
      names.resize(kMaskChannels);
    }
    const int64_t version = m.body["prompt_version"].i64();
    if (version != mask_prompt_version_ || names != mask_channels_) {
      // Bits mean other prompts now: old log-odds would be read as the new ones.
      if (!mask_channels_.empty()) std::cerr << "[hound_mapping_dora] mask_bits prompts changed: mask layer cleared\n";
      mask_->clear();
      mask_prompt_version_ = version;
      mask_channels_ = names;
      resolveMaskReadout();
      resolveMaskDecay();
    }
    auto cams = m.body["cameras"];
    for (const auto& slot : slot_order_) {
      for (size_t i = 0; i < cams.list_size(); ++i) {
        auto c = cams.at(i);
        if (c["name"].str() != slot->name) continue;
        if (blank(c)) break;
        if (!c.has("K")) {
          warnThrottled("mask_bits camera " + slot->name + " has no K");
          break;
        }
        const int64_t ns = std::llround(c["stamp"].f64() * 1e9);
        int64_t& last = mask_last_ns_[slot->name];
        if (ns == last) break;
        std::string frame = mask_frame_template_;
        if (const auto at = frame.find("{name}"); at != std::string::npos) frame.replace(at, 6, slot->name);
        nvblox::Transform T_L_C;
        if (!lookupTf(frame, ns, &T_L_C)) break;
        const dm::Nd bits = c["bits"].nd();
        if (bits.shape.size() != 2 || bits.dtype != "<u8") throw dm::Error("mask_bits bits must be <u8 [H,W], got " + bits.dtype);
        const int H = static_cast<int>(bits.shape[0]), W = static_cast<int>(bits.shape[1]);
        const double* k = c["K"].nd().as<double>();
        const nvblox::Camera cam(static_cast<float>(k[0]), static_cast<float>(k[4]), static_cast<float>(k[2]),
                                 static_cast<float>(k[5]), W, H);
        IntegratorSettings s = slot->integ;  // the camera's color settings, as the soft layer
        s.sphere_tracing_ray_subsampling_factor = mask_ray_sub_;
        mask_->applySettings(s);
        mask_->integrate(bits.as<uint64_t>(), H, W, static_cast<int>(names.size()), T_L_C, cam,
                         mapper_->mapper().tsdf_layer());
        last = ns;
        if (*stamp_for_map == 0) *stamp_for_map = ns;
        break;
      }
    }
  }

  // ---- publisher: inpaint + slope + send
  void publishLoop() {
    while (true) {
      Job job;
      {
        std::unique_lock<std::mutex> lock(pub_mu_);
        pub_cv_.wait(lock, [this] { return pending_job_.has_value() || !running_; });
        if (!running_ && !pending_job_) return;
        if (!pending_job_) continue;
        job = std::move(*pending_job_);
        pending_job_.reset();
      }
      try {
        publish(&job);
      } catch (const std::exception& e) {
        std::cerr << "[hound_mapping_dora] ERROR publish: " << e.what() << "\n";
      }
    }
  }

  /// map <- odom sidecar next to the LayerCake (port of mapping_node.cpp maybeSaveMapOdomTf).
  void maybeSaveMapOdomTf() {
    if (!save_map_odom_tf_ || layer_cake_path_.empty()) return;
    Eigen::Isometry3d T_map_odom = Eigen::Isometry3d::Identity();
    std::string parent;
    {
      std::lock_guard<std::mutex> lock(tf_mu_);
      const auto it = parent_of_.find(global_frame_);
      if (it == parent_of_.end()) {
        std::cerr << "[hound_mapping_dora] ERROR save_layer_cake: no static_tf parent for " << global_frame_ << " (need "
                  << map_frame_ << "<-" << global_frame_ << ")\n";
        return;
      }
      parent = it->second.first;
      T_map_odom = it->second.second;
    }
    if (parent != map_frame_) {
      std::cerr << "[hound_mapping_dora] ERROR save_layer_cake: static_tf child=" << global_frame_ << " has parent=" << parent
                << ", expected " << map_frame_ << "\n";
      return;
    }
    namespace fs = std::filesystem;
    const fs::path cake(layer_cake_path_);
    const fs::path out = cake.parent_path() / (cake.stem().string() + ".map_odom.yaml");
    const Eigen::Vector3d t = T_map_odom.translation();
    Eigen::Quaterniond q(T_map_odom.linear());
    q.normalize();
    try {
      if (out.has_parent_path()) fs::create_directories(out.parent_path());
      std::ofstream yaml(out);
      if (!yaml) {
        std::cerr << "[hound_mapping_dora] ERROR failed to write map<-odom sidecar " << out << "\n";
        return;
      }
      yaml << std::setprecision(17);
      yaml << "# map ← odom snapshot at LayerCake save (same TF as /tf_static).\n";
      yaml << "parent_frame: " << map_frame_ << "\n";
      yaml << "child_frame: " << global_frame_ << "\n";
      yaml << "xyz: [" << t.x() << ", " << t.y() << ", " << t.z() << "]\n";
      yaml << "xyzw: [" << q.x() << ", " << q.y() << ", " << q.z() << ", " << q.w() << "]\n";
      std::cerr << "[hound_mapping_dora] saved map<-odom sidecar " << out << "\n";
    } catch (const std::exception& ex) {
      std::cerr << "[hound_mapping_dora] ERROR map<-odom sidecar failed: " << ex.what() << "\n";
    }
  }

  // ---- prior column store (prior_columns_gpu.hpp; option 3, Sid 2026-12-22)
  //   prior_columns_path: store dir ('' = off). Its pose comes from the map_odom input. prior_columns_xyz_yaw: a fixed
  //   T_odom_prior [tx, ty, tz, yaw] until the first map_odom (p_odom = R(yaw) p_prior + t; prior frame x = E - E0,
  //   y = N - N0, z absolute). prior_max_age_s: without a newer map_odom for this long the prior is off.
  //   prior_sigma_xy_m / prior_sigma_z_m: transform error; prior_live_sigma_m: live floor height std;
  //   prior_gate_k: Kalman gate in sigmas.
  /// Before each BEV: the prior's pose at the robot from the newest map_odom, or the prior off while there is none.
  void placePriorColumns(int64_t stamp_ns, const Eigen::Vector3d& robot) {
    int64_t ns;
    Eigen::Isometry3d T;
    {
      std::lock_guard<std::mutex> lock(tf_mu_);
      ns = map_odom_ns_;
      T = T_map_odom_;
    }
    const bool on = ns ? static_cast<double>(stamp_ns - ns) * 1e-9 <= prior_max_age_s_ : prior_fixed_;
    if (on && ns) prior_columns_->alignAt(T.inverse(), robot);
    prior_columns_->setActive(on);
    if (on != prior_on_) std::cerr << "[hound_mapping_dora] prior columns " << (on ? "on\n" : "off: no recent map_odom\n");
    prior_on_ = on;
  }

  void maybeLoadPriorColumns(const Params& P) {
    const std::string dir = P.s("prior_columns_path", "");
    if (dir.empty()) return;
    prior_columns_ = std::make_unique<PriorColumnsGpu>();
    std::string msg;
    const auto t0 = Clock::now();
    if (!prior_columns_->load(dir, &msg)) {
      std::cerr << "[hound_mapping_dora] ERROR prior columns: " << msg << "; continuing without prior\n";
      prior_columns_.reset();
      return;
    }
    std::vector<double> t{0.0, 0.0, 0.0, 0.0};
    if (const auto v = P.list("prior_columns_xyz_yaw"); v.size() >= 4) {
      for (int i = 0; i < 4; ++i) t[i] = std::stod(v[i]);
      prior_fixed_ = true;
    }
    prior_max_age_s_ = P.num("prior_max_age_s", 2.0);
    prior_columns_->setTransform(static_cast<float>(t[0]), static_cast<float>(t[1]), static_cast<float>(t[2]),
                                 static_cast<float>(t[3]));
    prior_columns_->setSigmas(P.f("prior_sigma_xy_m", 0.3f), P.f("prior_sigma_z_m", 0.1f),
                              P.f("prior_live_sigma_m", 0.05f), P.f("prior_gate_k", 3.f));
    prior_columns_->setSemanticZTol(P.f("prior_semantic_z_tol_m", 0.3f));
    prior_bits_ = P.b("prior_bits", true);   // prior log-odds in the mask readout (needs mask_readout_file)
    extractor_->setPriorColumns(prior_columns_.get());
    std::cerr << "[hound_mapping_dora] " << msg << ", loaded in " << msSince(t0) << " ms; T_odom_prior [" << t[0]
              << ", " << t[1] << ", " << t[2] << ", " << t[3] << "]\n";
  }

  // ---- prior BEV (port of mapping_node.cpp maybeLoadPriorBev)
  void maybeLoadPriorBev(const ElevationCostConfig& ec) {
    extractor_->setPrior(nullptr);
    if (!prior_fill_enabled_ || prior_layer_cake_path_.empty()) return;
    if (!std::filesystem::exists(prior_layer_cake_path_)) {
      std::cerr << "[hound_mapping_dora] ERROR prior_layer_cake_path not found (" << prior_layer_cake_path_ << "); continuing without prior\n";
      return;
    }
    const auto t0 = Clock::now();
    try {
      MapperConfig mc;
      mc.voxel_size_m = voxel_size_;
      MapperCore temp(mc);
      if (!temp.loadLayerCake(prior_layer_cake_path_)) {
        std::cerr << "[hound_mapping_dora] ERROR prior loadLayerCake failed: " << prior_layer_cake_path_ << "\n";
        return;
      }
      const nvblox::TsdfLayer& tsdf = temp.mapper().tsdf_layer();
      const nvblox::ColorLayer& color = temp.mapper().color_layer();
      const TsdfAabb aabb = aabbFromTsdfLayer(tsdf, tsdf.block_size());
      if (!aabb.valid) {
        std::cerr << "[hound_mapping_dora] ERROR prior LayerCake has no TSDF blocks\n";
        return;
      }
      const float res = ec.resolution_m > 0.f ? ec.resolution_m : voxel_size_;
      const int width = std::max(1, static_cast<int>(std::ceil((aabb.max_x - aabb.min_x) / res)));
      const int height = std::max(1, static_cast<int>(std::ceil((aabb.max_y - aabb.min_y) / res)));
      constexpr int kMaxDim = 8192;
      if (width > kMaxDim || height > kMaxDim) {
        std::cerr << "[hound_mapping_dora] ERROR prior BEV too large (" << width << "x" << height << ")\n";
        return;
      }
      ElevationCostExtractor prior_ext(ec);
      LocalMaps maps = prior_ext.extractBevGrid(tsdf, color, aabb.min_x, aabb.min_y, width, height, aabb.min_z, aabb.max_z,
                                                0.5f * (aabb.min_z + aabb.max_z), nullptr, /*use_prior=*/false);
      if (maps.width <= 0 || maps.elevation.empty()) {
        std::cerr << "[hound_mapping_dora] ERROR prior extractBevGrid returned empty\n";
        return;
      }
      nvblox::CudaStreamOwning upload_stream;
      if (!prior_bev_->upload(maps.elevation, maps.cost, maps.observed, maps.origin_x, maps.origin_y, maps.resolution,
                              static_cast<float>(prior_xyz_yaw_[0]), static_cast<float>(prior_xyz_yaw_[1]),
                              static_cast<float>(prior_xyz_yaw_[2]), static_cast<float>(prior_xyz_yaw_[3]), upload_stream)) {
        std::cerr << "[hound_mapping_dora] ERROR prior GPU upload failed\n";
        return;
      }
      extractor_->setPrior(prior_bev_.get());
      std::cerr << "[hound_mapping_dora] prior BEV ready in " << msSince(t0) << " ms: " << maps.width << "x" << maps.height << " @ "
                << maps.resolution << " m, observed " << cv::countNonZero(maps.observed) << "/" << maps.width * maps.height << " from "
                << prior_layer_cake_path_ << "\n";
    } catch (const std::exception& ex) {
      std::cerr << "[hound_mapping_dora] ERROR prior BEV load exception: " << ex.what() << "\n";
      prior_bev_->clear();
      extractor_->setPrior(nullptr);
    }
  }

  // ---- lethal overlay (port of maybeLoadLethalOverlay / applyLethalOverlayPose)
  void loadLethalMask() {
    finish_extractor_->setLethalOverlay(nullptr);
    if (lethal_map_path_.empty()) return;
    if (!std::filesystem::exists(lethal_map_path_)) {
      std::cerr << "[hound_mapping_dora] ERROR lethal_map_path not found (" << lethal_map_path_ << "); continuing with all-free overlay\n";
      return;
    }
    nvblox::CudaStreamOwning upload_stream;
    std::string err;
    lethal_overlay_frame_ = lethalYamlFrameId(lethal_map_path_);
    auto polys = parseLethalPolygons(lethal_map_path_);
    const bool ok = !polys.empty() ? lethal_overlay_->loadYamlPolygonsInGrid(lethal_map_path_, polys, upload_stream, &err)
                                   : lethal_overlay_->loadYaml(lethal_map_path_, 0.f, 0.f, 0.f, upload_stream, &err);
    if (!ok) {
      std::cerr << "[hound_mapping_dora] ERROR lethal overlay load failed: " << err << "\n";
      lethal_overlay_->clear();
      return;
    }
    lethal_mask_loaded_ = true;
    std::cerr << "[hound_mapping_dora] lethal overlay mask on GPU: " << lethal_overlay_->width << "x" << lethal_overlay_->height << " @ "
              << lethal_overlay_->resolution << " m, frame=" << (lethal_overlay_frame_.empty() ? "(empty)" : lethal_overlay_frame_) << "\n";
  }

  /// Overlay SE2 from the static TF (on each static_tf and before each finish, as in the ROS node). False until the TF chain exists.
  bool applyLethalOverlayPose() {
    if (!lethal_mask_loaded_) return false;
    const std::string& frame = lethal_overlay_frame_;
    if (frame.empty() || frame == global_frame_) {
      lethal_overlay_->tx = static_cast<float>(prior_xyz_yaw_[0]);
      lethal_overlay_->ty = static_cast<float>(prior_xyz_yaw_[1]);
      lethal_overlay_->yaw = static_cast<float>(prior_xyz_yaw_[3]);
      lethal_overlay_->enabled = true;
      return true;
    }
    Eigen::Isometry3d T = Eigen::Isometry3d::Identity();
    if (!lookupStaticTf(global_frame_, frame, &T)) {
      lethal_overlay_->enabled = false;
      return false;
    }
    // Taken at the robot: the map's zero height can be 40 m below it, where 1 deg of tilt moves the zones 0.7 m.
    Eigen::Isometry3d T_odom_base = Eigen::Isometry3d::Identity();
    odom_.latest(&T_odom_base);
    PriorColumnsDev at;
    alignPriorAt(T, T_odom_base.translation(), &at);
    lethal_overlay_->tx = at.tx;
    lethal_overlay_->ty = at.ty;
    lethal_overlay_->yaw = at.yaw;
    lethal_overlay_->enabled = true;
    if (!lethal_pose_logged_) {
      lethal_pose_logged_ = true;
      std::cerr << "[hound_mapping_dora] lethal overlay T_" << global_frame_ << "_" << frame << " SE2 tx=" << lethal_overlay_->tx
                << " ty=" << lethal_overlay_->ty << " yaw=" << lethal_overlay_->yaw << " rad\n";
    }
    return true;
  }

  bool lookupStaticTf(const std::string& target, const std::string& source, Eigen::Isometry3d* T_target_source) {
    if (target == source) {
      *T_target_source = Eigen::Isometry3d::Identity();
      return true;
    }
    std::lock_guard<std::mutex> lock(tf_mu_);
    auto walk = [this](const std::string& from, const std::string& to, Eigen::Isometry3d* T_to_from) -> bool {
      Eigen::Isometry3d T = Eigen::Isometry3d::Identity();
      std::string cur = from;
      for (int hops = 0; hops < 16; ++hops) {
        if (cur == to) {
          *T_to_from = T;
          return true;
        }
        const auto it = parent_of_.find(cur);
        if (it == parent_of_.end()) return false;
        T = it->second.second * T;
        cur = it->second.first;
      }
      return false;
    };
    Eigen::Isometry3d T = Eigen::Isometry3d::Identity();
    if (walk(source, target, &T)) {
      *T_target_source = T;
      return true;
    }
    if (walk(target, source, &T)) {
      *T_target_source = T.inverse();
      return true;
    }
    return false;
  }

  // ---- dynamic agents (dyn thread: DynTracker; publish thread: sidecar)
  void pushDyn(const std::shared_ptr<dm::Message>& m, bool is_mask) {
    {
      std::lock_guard<std::mutex> lock(dyn_mu_);
      auto& q = is_mask ? dyn_masks_in_ : dyn_scans_in_;
      q.push_back(m);
      while (static_cast<int>(q.size()) > dyn_max_queue_) {  // the dyn thread fell behind: drop the oldest
        q.pop_front();
        std::lock_guard<std::mutex> l2(dyn_stat_mu_);
        ++dyn_dropped_, ++dyn_total_dropped_;
      }
    }
    dyn_cv_.notify_one();
  }

  /// T_odom_frame at stamp (pose buffer x static chain), double precision.
  bool poseOf(const std::string& frame, int64_t stamp_ns, Eigen::Isometry3d* T) {
    Eigen::Isometry3d T_odom_base, T_base_f;
    if (!odom_.pose_at(stamp_ns, &T_odom_base, tf_fallback_to_latest_)) return false;
    if (!T_base_of(frame, &T_base_f)) return false;
    *T = T_odom_base * T_base_f;
    return true;
  }

  void dynLoop() {
    std::vector<Eigen::Vector3f> pts;
    while (true) {
      std::deque<std::shared_ptr<dm::Message>> scans, masks;
      std::optional<DynGround> ground;
      {
        std::unique_lock<std::mutex> lock(dyn_mu_);
        dyn_cv_.wait(lock, [this] {
          return !dyn_running_ || !dyn_scans_in_.empty() || !dyn_masks_in_.empty() || dyn_ground_in_.has_value();
        });
        if (!dyn_running_) return;
        scans.swap(dyn_scans_in_);
        masks.swap(dyn_masks_in_);
        ground.swap(dyn_ground_in_);
      }
      try {
        if (ground) dyn_->setGround(ground->stamp_s, ground->ox, ground->oy, ground->res, ground->W, ground->H, ground->elev.data());
        double now = 0;
        for (const auto& m : masks) dynAddMask(*m);
        std::vector<DynTracker::Result> res;
        for (const auto& m : scans) {
          dynAddScan(*m, &pts, &now);
          auto r = dyn_->drain(now);
          res.insert(res.end(), std::make_move_iterator(r.begin()), std::make_move_iterator(r.end()));
        }
        if (scans.empty()) {
          auto r = dyn_->drain(0.0);
          res.insert(res.end(), std::make_move_iterator(r.begin()), std::make_move_iterator(r.end()));
        }
        {
          std::lock_guard<std::mutex> l(dyn_snap_mu_);
          dyn_snap_ = dyn_->tracks();
        }
        std::lock_guard<std::mutex> l(dyn_stat_mu_);
        for (const auto& r : res) {
          const double ms = r.tim.transform_ms + r.tim.ground_ms + r.tim.process_ms;
          auto& times = Timings::get();
          times.add("objects", ms);
          times.add("objects: find", r.tim.transform_ms + r.tim.ground_ms + r.tim.mask_ms);
          times.add("objects: match and track", r.tim.process_ms - r.tim.mask_ms);
          dyn_ms_ += ms, dyn_total_ms_ += ms;
          dyn_max_ms_ = std::max(dyn_max_ms_, ms), dyn_total_max_ms_ = std::max(dyn_total_max_ms_, ms);
          ++dyn_scans_, ++dyn_total_scans_;
        }
      } catch (const std::exception& e) {
        warnThrottled(std::string("dyn: ") + e.what());
      }
    }
  }

  void dynAddMask(const dm::Message& m) {
    std::array<int8_t, 64> cls_of;
    cls_of.fill(-1);
    auto chans = m.body["channels"];
    for (size_t i = 0; i < chans.list_size() && i < 64; ++i) cls_of[i] = static_cast<int8_t>(dynClassIndex(chans.at(i).str()));
    auto cams = m.body["cameras"];
    for (size_t i = 0; i < cams.list_size(); ++i) {
      auto c = cams.at(i);
      if (blank(c)) {
        dyn_->dropCamera(c["name"].str());
        continue;
      }
      if (!c.has("inst") || !c.has("K")) continue;
      DynMask d;
      d.camera = c["name"].str();
      d.stamp = c["stamp"].f64();
      std::string frame = dyn_frame_template_;
      if (const auto at = frame.find("{name}"); at != std::string::npos) frame.replace(at, 6, d.camera);
      if (!poseOf(frame, std::llround(d.stamp * 1e9), &d.T_odom_cam)) {
        warnThrottled("dyn: no pose for " + frame);
        continue;
      }
      const dm::Nd inst = c["inst"].nd();
      if (inst.shape.size() != 2 || inst.dtype != "<u8") throw dm::Error("mask_bits inst must be <u8 [H,W], got " + inst.dtype);
      d.H = static_cast<int>(inst.shape[0]), d.W = static_cast<int>(inst.shape[1]);
      d.inst.assign(inst.as<uint64_t>(), inst.as<uint64_t>() + inst.count());
      const double* k = c["K"].nd().as<double>();
      for (int r = 0; r < 3; ++r)
        for (int q = 0; q < 3; ++q) d.K(r, q) = k[r * 3 + q];
      d.cls_of_prompt = cls_of;
      dyn_->addMask(std::move(d));
    }
  }

  void dynAddScan(const dm::Message& m, std::vector<Eigen::Vector3f>* pts, double* now) {
    const auto t0 = Clock::now();
    const int64_t ns = m.body["stamp_ns"].i64();
    const std::string frame = m.body["frame_id"].str();
    const dm::Nd P = m.body["points"].nd();
    const float* p = P.as<float>();
    const size_t n = P.shape.empty() ? 0 : static_cast<size_t>(P.shape[0]);
    Eigen::Isometry3d T;  // one pose: the lidar node moved all points to the scan's end, which is its stamp
    if (!poseOf(frame, ns, &T)) {
      warnThrottled("dyn: no pose for " + frame);
      return;
    }
    const Eigen::Isometry3f Tf = T.cast<float>();
    const DynConfig& c = dyn_->config();
    pts->clear();
    pts->reserve(n);
    for (size_t i = 0; i < n; ++i) {
      const Eigen::Vector3f q(p[3 * i], p[3 * i + 1], p[3 * i + 2]);
      const float r = q.norm();
      if (!(r > c.min_range_m && r < c.max_range_m)) continue;
      pts->push_back(Tf * q);
    }
    *now = std::max(*now, static_cast<double>(ns) * 1e-9);
    dyn_->addScan(ns, *pts, T.translation(), msSince(t0), static_cast<int>(n));
  }

  struct DynGround {
    double stamp_s, ox, oy;
    float res;
    int W, H;
    std::vector<float> elev;
  };
  struct DynSidecar {
    double scan_ms{0}, scan_max_ms{0}, scans{0}, dropped{0}, raster_ms{0}, tracks{0}, confirmed{0};
  };

  /// Publish thread: hands the elevation to the dyn thread (ground) when due; adds the tracks and the dynamic layer at
  /// the map stamp to the local_map body.
  void dynSidecar(const Job& job, const cv::Mat& elev, std::vector<dm::Field>* body, DynSidecar* out) {
    const double ts = static_cast<double>(job.stamp_ns) * 1e-9;
    const int W = job.maps.width, H = job.maps.height;
    if (ts - dyn_ground_sent_ >= dyn_cfg_.ground_every_s) {
      DynGround g{ts, job.maps.origin_x, job.maps.origin_y, static_cast<float>(job.maps.resolution), W, H,
                  std::vector<float>(reinterpret_cast<const float*>(elev.data), reinterpret_cast<const float*>(elev.data) + W * H)};
      {
        std::lock_guard<std::mutex> lock(dyn_mu_);
        dyn_ground_in_ = std::move(g);
      }
      dyn_cv_.notify_one();
      dyn_ground_sent_ = ts;
    }
    const auto t0 = Clock::now();
    std::vector<DynTrack> tr;
    {
      std::lock_guard<std::mutex> l(dyn_snap_mu_);
      tr = dyn_snap_;
    }
    dyn_occ_.resize(static_cast<size_t>(W) * H);
    DynTracker::rasterize(dyn_cfg_, tr, ts, job.maps.origin_x, job.maps.origin_y, static_cast<float>(job.maps.resolution), W, H,
                          dyn_occ_.data());
    const int64_t T = static_cast<int64_t>(tr.size());
    std::vector<int32_t> id(T);
    std::vector<int8_t> cls(T);
    std::vector<uint8_t> conf(T);
    std::vector<float> state(5 * T), sig(T), size(3 * T), z(T), hgt(T);
    for (int64_t i = 0; i < T; ++i) {
      const DynTrack& k = tr[i];
      Vec5 x = k.x;
      Mat5 P = k.P;
      if (ts > k.t) DynTracker::predict(dyn_cfg_.cls[k.cls], k.x, k.P, ts - k.t, &x, &P);
      id[i] = k.id, cls[i] = static_cast<int8_t>(k.cls), conf[i] = k.confirmed;
      for (int j = 0; j < 5; ++j) state[5 * i + j] = static_cast<float>(x(j));
      sig[i] = static_cast<float>(std::sqrt(std::max(P(0, 0), P(1, 1))));
      for (int j = 0; j < 3; ++j) size[3 * i + j] = k.size(j);
      const double gx = (x(0) - job.maps.origin_x) / job.maps.resolution, gy = (x(1) - job.maps.origin_y) / job.maps.resolution;
      const int ix = static_cast<int>(gx), iy = static_cast<int>(gy);
      z[i] = (ix >= 0 && ix < W && iy >= 0 && iy < H) ? elev.at<float>(iy, ix) : std::numeric_limits<float>::quiet_NaN();
      hgt[i] = k.top;
      out->confirmed += k.confirmed;
    }
    out->tracks = static_cast<double>(T);
    auto nd = [](const void* d, size_t bytes, std::vector<int64_t> shape, const char* dt) {
      static const uint8_t kEmpty = 0;
      return dm::arr_nd(bytes ? d : &kEmpty, bytes, shape, dt);
    };
    body->push_back({"dyn_occupancy", dm::arr_nd(dyn_occ_.data(), dyn_occ_.size(), {H, W}, "|u1")});
    body->push_back({"dyn_classes", dm::arr_str("person,bicycle,car,truck")});
    body->push_back({"dyn_tracks", dm::arr_struct({{"id", nd(id.data(), 4 * T, {T}, "<i4")},
                                                   {"cls", nd(cls.data(), T, {T}, "|i1")},
                                                   {"confirmed", nd(conf.data(), T, {T}, "|u1")},
                                                   {"state", nd(state.data(), 4 * 5 * T, {T, 5}, "<f4")},
                                                   {"pos_sigma", nd(sig.data(), 4 * T, {T}, "<f4")},
                                                   {"size", nd(size.data(), 4 * 3 * T, {T, 3}, "<f4")},
                                                   {"z", nd(z.data(), 4 * T, {T}, "<f4")},
                                                   {"height", nd(hgt.data(), 4 * T, {T}, "<f4")}})});
    out->raster_ms = msSince(t0);
    std::lock_guard<std::mutex> l(dyn_stat_mu_);
    out->scan_ms = dyn_scans_ ? dyn_ms_ / dyn_scans_ : 0.0;
    out->scan_max_ms = dyn_max_ms_;
    out->scans = dyn_scans_;
    out->dropped = dyn_dropped_;
    dyn_ms_ = dyn_max_ms_ = 0.0;
    dyn_scans_ = dyn_dropped_ = 0;
  }

  /// What the operator must know: without a pose in the map the no-go zones and the prior map are not used. "" = all fine.
  std::string mapWarning(int64_t stamp_ns) {
    std::string out;
    if (!lethal_map_path_.empty() && !lethal_mask_loaded_) {
      out = "NO-GO ZONES OFF: cannot read " + lethal_map_path_;
    } else if (lethal_mask_loaded_ && !lethal_overlay_frame_.empty() && lethal_overlay_frame_ != global_frame_) {
      int64_t ns;
      {
        std::lock_guard<std::mutex> lock(tf_mu_);
        ns = map_odom_ns_;
      }
      if (!lethal_overlay_->enabled) {
        out = "NO-GO ZONES OFF: no position in the map yet (particle filter)";
      } else if (const double age = static_cast<double>(stamp_ns - ns) * 1e-9; ns && age > prior_max_age_s_) {
        out = "no-go zones placed with a map position " + std::to_string(static_cast<int>(age)) + " s old (particle filter)";
      }
    }
    if (prior_columns_ && !prior_on_) out += std::string(out.empty() ? "" : "; ") + "prior map off: no recent position in the map";
    return out;
  }

  void publish(Job* job) {
    const auto t0 = Clock::now();
    ExtractTiming fin;
    if (applyLethalOverlayPose()) finish_extractor_->setLethalOverlay(lethal_overlay_.get());
    finish_extractor_->finishLocalMap(&job->maps, &fin);
    const double finish_ms = msSince(t0);

    const auto t_ser = Clock::now();
    const cv::Mat elev = job->maps.elevation.isContinuous() ? job->maps.elevation : job->maps.elevation.clone();
    const cv::Mat cost = job->maps.cost.isContinuous() ? job->maps.cost : job->maps.cost.clone();
    const cv::Mat obs = job->maps.observed.isContinuous() ? job->maps.observed : job->maps.observed.clone();
    const int64_t h = job->maps.height, w = job->maps.width;
    const double origin[3] = {job->maps.origin_x, job->maps.origin_y, job->clearing_z};
    std::vector<dm::Field> lm_body = {
         {"stamp", dm::arr_f64(static_cast<double>(job->stamp_ns) * 1e-9)},
         {"stamp_ns", dm::arr_i64(job->stamp_ns)},
         {"frame_id", dm::arr_str(global_frame_)},
         {"resolution", dm::arr_f64(job->maps.resolution)},
         {"width", dm::arr_i64(w)},
         {"height", dm::arr_i64(h)},
         {"origin", dm::arr_nd(origin, sizeof(origin), {3}, "<f8")},
         {"elevation", dm::arr_nd(elev.data, static_cast<size_t>(h * w) * sizeof(float), {h, w}, "<f4")},
         {"costmap", dm::arr_nd(cost.data, static_cast<size_t>(h * w) * sizeof(float), {h, w}, "<f4")},
         {"observed", dm::arr_nd(obs.data, static_cast<size_t>(h * w), {h, w}, "|u1")}};
    // floor-height 1-sigma (m), NaN where no floor; only with a prior column store (pre-inpaint, like observed)
    const cv::Mat& sd = job->maps.elevation_std;
    if (!sd.empty() && sd.rows == h && sd.cols == w && sd.isContinuous())
      lm_body.push_back({"elevation_std", dm::arr_nd(sd.data, static_cast<size_t>(h * w) * sizeof(float), {h, w}, "<f4")});
    DynSidecar dyn_side;
    if (dyn_) dynSidecar(*job, elev, &lm_body, &dyn_side);
    auto msg = dm::encode("local_map", lm_body);
    const double serialize_ms = msSince(t_ser);

    auto meta = new_metadata();
    meta->set_float("integrate_ms", job->integrate_ms);
    if (soft_) meta->set_float("soft_integrate_ms", job->soft_integrate_ms);  // part of integrate_ms
    if (mask_) meta->set_float("mask_integrate_ms", job->mask_integrate_ms);  // part of integrate_ms
    if (mask_) meta->set_float("mask_decay_ms", job->mask_decay_ms);
    meta->set_float("bev_ms", job->bev_ms);
    meta->set_float("inpaint_ms", fin.inpaint_ms);
    meta->set_float("slope_ms", fin.slope_ms);
    meta->set_float("colorize_ms", fin.colorize_ms);
    meta->set_float("loop1_ms", job->loop1_ms);
    meta->set_float("loop2_ms", finish_ms);
    meta->set_float("serialize_ms", serialize_ms);
    if (prior_columns_) {
      meta->set_float("prior_filled", job->prior_counts[0]);
      meta->set_float("prior_fused", job->prior_counts[1]);
      meta->set_float("prior_contradicted", job->prior_counts[2]);
      meta->set_float("prior_live_floors", job->prior_counts[3]);
    }
    if (dyn_) {
      meta->set_float("dyn_scan_ms", dyn_side.scan_ms);      // mean per scan since the last map (dyn thread)
      meta->set_float("dyn_scan_max_ms", dyn_side.scan_max_ms);
      meta->set_float("dyn_scans", dyn_side.scans);
      meta->set_float("dyn_dropped", dyn_side.dropped);
      meta->set_float("dyn_raster_ms", dyn_side.raster_ms);  // publish thread, part of serialize_ms
      meta->set_float("dyn_tracks", dyn_side.tracks);
      meta->set_float("dyn_confirmed", dyn_side.confirmed);
    }
    if (lidar_holdout_every_ > 0) {
      const HoldoutStats& h = job->holdout;
      for (int b = 0; b < HoldoutStats::kBins; ++b) {
        const std::string k = std::to_string(b);
        meta->set_float("ho_n_" + k, h.n[b]);
        meta->set_float("ho_found_" + k, h.found[b]);
        meta->set_float("ho_near_" + k, h.near[b]);
        meta->set_float("ho_free_" + k, h.free[b]);
        meta->set_float("ho_abs_sum_" + k, h.abs_sum[b]);
      }
      meta->set_float("ho_eval_ms", h.eval_ms);
    }
    node_.send("local_map", msg, std::move(meta));
    auto& times = Timings::get();
    times.add("loop 2: fill holes", fin.inpaint_ms);
    times.add("loop 2: slope, cost and no-go zones", fin.slope_ms);
    if (dyn_) times.add("loop 2: draw and predict objects", dyn_side.raster_ms);
    if (!job->soft_channels.empty()) sendFeatureMap(*job, origin);
    if (!job->mask_channels.empty()) sendMaskMap(*job, origin);
    times.add("loop 2", msSince(t0));
    if (const auto now = Clock::now(); now - last_health_ > std::chrono::milliseconds(500)) {
      last_health_ = now;
      const std::string warning = mapWarning(job->stamp_ns);
      node_.send("health", dm::encode("diagnostics", {{"stamp_ns", dm::arr_i64(job->stamp_ns)},
                                                      {"status", dm::arr_list({dm::arr_status("mapping", warning.empty() ? 0 : 1,
                                                                                              warning.empty() ? "ok" : warning, times.values())})}}));
    }
    if (++n_published_ % 50 == 1) std::cerr << "[hound_mapping_dora] local_map #" << n_published_ << " " << w << "x" << h << "\n";
  }

  void sendFeatureMap(const Job& job, const double origin[3]) {
    const int64_t h = job.maps.height, w = job.maps.width, c = static_cast<int64_t>(job.soft_channels.size());
    const size_t n = static_cast<size_t>(h * w);
    std::vector<dm::Field> items;
    for (int64_t i = 0; i < c; ++i) items.push_back({"i" + std::to_string(i), dm::arr_str(job.soft_channels[i])});
    auto msg = dm::encode(
        "feature_map",
        {{"stamp", dm::arr_f64(static_cast<double>(job.stamp_ns) * 1e-9)},
         {"stamp_ns", dm::arr_i64(job.stamp_ns)},
         {"frame_id", dm::arr_str(global_frame_)},
         {"resolution", dm::arr_f64(job.maps.resolution)},
         {"width", dm::arr_i64(w)},
         {"height", dm::arr_i64(h)},
         {"origin", dm::arr_nd(origin, 3 * sizeof(double), {3}, "<f8")},
         {"channels", dm::arr_struct({{"__list__", dm::arr_bool(true)}, {"items", dm::arr_struct(items)}})},
         // channel-major buffers: the first c channels are the first c * n values
         {"floor", dm::arr_nd(job.soft_floor.data(), c * n * sizeof(uint16_t), {c, h, w}, "<f2")},
         {"column_max", dm::arr_nd(job.soft_colmax.data(), c * n * sizeof(uint16_t), {c, h, w}, "<f2")},
         {"weight", dm::arr_nd(job.soft_weight.data(), n * sizeof(uint16_t), {h, w}, "<f2")}});
    auto meta = new_metadata();
    meta->set_float("soft_bev_ms", job.soft_bev_ms);
    node_.send("feature_map", msg, std::move(meta));
  }

  /// Readout sidecar: one output bit per line, "name<TAB>source prompt<TAB>floor|column|above" ('#' comments),
  /// at most 64 lines. Output bit k = line k.
  void loadMaskReadout(const std::string& path) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error("mask_readout_file not found: " + path);
    std::string line;
    while (std::getline(f, line)) {
      if (line.empty() || line[0] == '#') continue;
      std::vector<std::string> col;
      size_t a = 0;
      for (size_t b; (b = line.find('\t', a)) != std::string::npos; a = b + 1) col.push_back(line.substr(a, b - a));
      col.push_back(line.substr(a));
      if (col.size() != 3) throw std::runtime_error("mask_readout_file: need 3 tab-separated columns: " + line);
      const std::string& r = col[2];
      MaskRegion reg;
      if (r == "floor") reg = MaskRegion::kFloor;
      else if (r == "column") reg = MaskRegion::kColumn;
      else if (r == "above") reg = MaskRegion::kAbove;
      else throw std::runtime_error("mask_readout_file: unknown region '" + r + "'");
      readout_names_.push_back(col[0] + "@" + r);
      readout_sources_.push_back(col[1]);
      readout_regions_.push_back(reg);
    }
    if (readout_names_.empty() || readout_names_.size() > static_cast<size_t>(kMaskChannels))
      throw std::runtime_error("mask_readout_file: need 1..64 output bits, got " + std::to_string(readout_names_.size()));
    mask_readout_.n = static_cast<int>(readout_names_.size());
    for (int k = 0; k < mask_readout_.n; ++k) {
      mask_readout_.src[k] = -1;
      mask_readout_.region[k] = static_cast<uint8_t>(readout_regions_[k]);
    }
    std::cerr << "[hound_mapping_dora] mask readout: " << mask_readout_.n << " output bits from " << path << "\n";
  }

  void resolveMaskDecay() {
    if (mask_decay_half_life_s_ <= 0.f) return;
    std::string missing;
    uint64_t bits = 0;
    for (const auto& p : mask_decay_prompts_) {
      const auto it = std::find(mask_channels_.begin(), mask_channels_.end(), p);
      if (it == mask_channels_.end()) missing += " '" + p + "'";
      else bits |= 1ull << (it - mask_channels_.begin());
    }
    mask_->setDecayPrompts(bits);
    std::cerr << "[hound_mapping_dora] " << (missing.empty() ? "" : "WARN ") << "mask decay: half-life "
              << mask_decay_half_life_s_ << " s for " << mask_decay_prompts_.size() << " prompts"
              << (missing.empty() ? "" : "; not active, no decay for:" + missing) << "\n";
  }

  /// Source prompt -> channel of the active prompt list; a prompt that is not active gives a 0 bit (warned).
  void resolveMaskReadout() {
    if (prior_columns_ && prior_bits_) {   // prior semantic bits follow the active prompt list
      std::string unmatched;
      const int m = prior_columns_->setChannels(mask_channels_, &unmatched);
      std::cerr << "[hound_mapping_dora] prior bits: " << m << " of " << mask_channels_.size()
                << " prompts have a prior concept" << (unmatched.empty() ? "" : "; none for:" + unmatched) << "\n";
    }
    if (readout_names_.empty()) return;
    std::string missing;
    for (int k = 0; k < mask_readout_.n; ++k) {
      const auto it = std::find(mask_channels_.begin(), mask_channels_.end(), readout_sources_[k]);
      mask_readout_.src[k] = it == mask_channels_.end() ? int8_t(-1) : static_cast<int8_t>(it - mask_channels_.begin());
      if (it == mask_channels_.end()) missing += " '" + readout_sources_[k] + "'";
    }
    if (!missing.empty())
      std::cerr << "[hound_mapping_dora] WARN mask readout: prompts not active, their bits stay 0:" << missing << "\n";
  }

  void sendMaskMap(const Job& job, const double origin[3]) {
    const int64_t h = job.maps.height, w = job.maps.width, c = static_cast<int64_t>(job.mask_channels.size());
    const size_t n = static_cast<size_t>(h * w);
    std::vector<dm::Field> items;
    for (int64_t i = 0; i < c; ++i) items.push_back({"i" + std::to_string(i), dm::arr_str(job.mask_channels[i])});
    std::vector<dm::Field> body = {
        {"stamp", dm::arr_f64(static_cast<double>(job.stamp_ns) * 1e-9)},
        {"stamp_ns", dm::arr_i64(job.stamp_ns)},
        {"frame_id", dm::arr_str(global_frame_)},
        {"resolution", dm::arr_f64(job.maps.resolution)},
        {"width", dm::arr_i64(w)},
        {"height", dm::arr_i64(h)},
        {"origin", dm::arr_nd(origin, 3 * sizeof(double), {3}, "<f8")},
        {"channels", dm::arr_struct({{"__list__", dm::arr_bool(true)}, {"items", dm::arr_struct(items)}})},
        {"weight", dm::arr_nd(job.mask_weight.data(), n * sizeof(float), {h, w}, "<f4")}};
    if (!job.mask_word.empty()) {
      // one word per cell, bit k = outputs[k] (the readout sidecar; names are "<name>@<region>")
      std::vector<dm::Field> outs;
      for (size_t i = 0; i < job.mask_outputs.size(); ++i)
        outs.push_back({"i" + std::to_string(i), dm::arr_str(job.mask_outputs[i])});
      body.push_back({"outputs", dm::arr_struct({{"__list__", dm::arr_bool(true)}, {"items", dm::arr_struct(outs)}})});
      body.push_back({"word", dm::arr_nd(job.mask_word.data(), n * sizeof(uint64_t), {h, w}, "<u8")});
    } else {
      body.push_back({"floor_bits", dm::arr_nd(job.mask_floor.data(), n * sizeof(uint64_t), {h, w}, "<u8")});
      body.push_back({"column_bits", dm::arr_nd(job.mask_column.data(), n * sizeof(uint64_t), {h, w}, "<u8")});
    }
    if (!job.mask_logodds.empty())
      body.push_back({"floor_logodds", dm::arr_nd(job.mask_logodds.data(), c * n, {c, h, w}, "|i1")});
    auto msg = dm::encode("mask_map", body);
    auto meta = new_metadata();
    meta->set_float("mask_bev_ms", job.mask_bev_ms);
    node_.send("mask_map", msg, std::move(meta));
  }

  const Params& P_;
  dm::Node node_;
  std::unique_ptr<MapperCore> mapper_;
  std::unique_ptr<ElevationCostExtractor> extractor_, finish_extractor_;
  std::unique_ptr<PriorBevGpu> prior_bev_;
  std::unique_ptr<PriorColumnsGpu> prior_columns_;
  bool prior_bits_{false};
  bool prior_fixed_{false};
  std::atomic<bool> prior_on_{false};  // the mapping thread writes it, the publish thread reports it
  double prior_max_age_s_{2.0};
  Eigen::Isometry3d T_map_odom_ = Eigen::Isometry3d::Identity();   // with map_odom_ns_ (0 = none yet): under tf_mu_
  int64_t map_odom_ns_{0};
  std::unique_ptr<LethalOverlayGpu> lethal_overlay_;
  std::string prior_layer_cake_path_, lethal_map_path_, lethal_overlay_frame_;
  std::vector<double> prior_xyz_yaw_{0.0, 0.0, 0.0, 0.0};
  bool prior_fill_enabled_{true}, lethal_mask_loaded_{false}, lethal_pose_logged_{false}, save_map_odom_tf_{true};
  std::string map_frame_{"map"};
  nvblox::Lidar lidar_{360, 90, 0.3f, 2.094395f};
  std::shared_ptr<nvblox::CudaStream> lidar_stream_;
  OdomPoseBuffer odom_;

  std::string global_frame_, base_frame_, clearing_frame_, layer_cake_path_;
  float voxel_size_{0.05f}, elevation_resolution_m_{0.05f}, map_clearing_radius_m_{32.f}, local_map_size_m_{0.f};
  double depth_ignore_bottom_fraction_{0.0}, mapper_rate_hz_{20.0}, clear_rate_hz_{1.0};
  bool tf_fallback_to_latest_{true}, use_lidar_{true}, lidar_mc_{false};
  int lidar_w_{360}, lidar_h_{90};
  bool lidar_footprint_{true};
  float lidar_image_range_m_{12.f};
  int lidar_holdout_every_{0};
  nvblox::DepthImage lidar_fp_image_{nvblox::MemoryType::kDevice};
  nvblox::device_vector<unsigned long long> lidar_fp_keys_;
  std::vector<nvblox::Vector3f> lidar_held_;
  nvblox::Transform lidar_held_T_L_S_;

  HoldoutStats evalHoldout() {
    const auto t0 = Clock::now();
    HoldoutStats h;
    std::vector<nvblox::Vector3f> pos;
    std::vector<int> bin;
    for (const nvblox::Vector3f& p : lidar_held_) {
      const float r = p.norm();
      if (r < lidar_min_range_ || r > lidar_integ_.max_integration_distance_m) continue;
      pos.push_back(lidar_held_T_L_S_ * p);
      bin.push_back(r < 2.5f ? 0 : r < 5.f ? 1 : r < 10.f ? 2 : 3);
    }
    if (!pos.empty()) {
      nvblox::device_vector<nvblox::Vector3f> pos_d;
      pos_d.copyFromAsync(pos, *lidar_stream_);
      nvblox::device_vector<nvblox::TsdfVoxel> vox_d;
      nvblox::device_vector<bool> ok_d;
      mapper_->mapper().tsdf_layer().getVoxelsGPU(pos_d, &vox_d, &ok_d, lidar_stream_.get());
      const std::vector<nvblox::TsdfVoxel> vox = vox_d.toVectorAsync(*lidar_stream_);
      const std::vector<bool> ok = ok_d.toVectorAsync(*lidar_stream_);
      lidar_stream_->synchronize();
      const float trunc = lidar_integ_.truncation_distance_vox * voxel_size_;
      for (size_t i = 0; i < pos.size(); ++i) {
        const int b = bin[i];
        h.n[b] += 1;
        if (!ok[i] || vox[i].weight <= 0.f) continue;
        h.found[b] += 1;
        h.abs_sum[b] += std::fabs(vox[i].distance);
        if (std::fabs(vox[i].distance) < voxel_size_) h.near[b] += 1;
        if (vox[i].distance >= 0.9f * trunc) h.free[b] += 1;
      }
    }
    h.eval_ms = msSince(t0);
    return h;
  }
  float lidar_below_deg_{0.f}, lidar_above_deg_{0.f}, lidar_vfov_rad_{2.094395f}, lidar_min_range_{0.3f};
  IntegratorSettings lidar_integ_;
  std::vector<std::string> camera_names_;
  std::map<std::string, std::shared_ptr<CamSlot>> slots_;  // input id "depth_<name>" -> slot
  std::vector<std::shared_ptr<CamSlot>> slot_order_;      // same slots, camera_names order

  std::mutex tf_mu_;
  std::unordered_map<std::string, std::pair<std::string, Eigen::Isometry3d>> parent_of_;
  std::unordered_map<std::string, Eigen::Isometry3d> T_base_cache_;

  std::mutex inbox_mu_;
  std::shared_ptr<dm::Message> pending_lidar_;
  std::shared_ptr<dm::Message> pending_soft_;
  std::shared_ptr<dm::Message> pending_mask_;

  // soft maps (worker thread only)
  bool use_soft_maps_{false};
  std::string soft_frame_template_;
  int soft_ray_sub_{1};
  float soft_z_min_rel_{-1.f}, soft_z_max_rel_{1.5f}, soft_weight_min_{1e-3f};
  std::unique_ptr<SoftFeatureMap> soft_;
  std::vector<std::string> soft_channels_;
  int64_t soft_prompt_version_{-1};
  std::map<std::string, int64_t> soft_last_ns_;

  // mask layer (worker thread only)
  bool use_mask_maps_{false}, mask_publish_logodds_{false};
  std::string mask_frame_template_;
  int mask_ray_sub_{1};
  float mask_z_min_rel_{-1.f}, mask_z_max_rel_{1.5f}, mask_weight_min_{1e-3f};
  std::unique_ptr<MaskMap> mask_;
  std::vector<std::string> mask_channels_;
  int64_t mask_prompt_version_{-1};
  float mask_decay_half_life_s_{1.f};  // 0 = off
  std::vector<std::string> mask_decay_prompts_;
  int64_t last_decay_ns_{0};
  // one-word readout sidecar (mask_readout_file): output names, source prompts, regions; resolved per prompt list
  std::string mask_readout_file_;
  bool log_contact_{false};
  float base_to_contact_m_{0.f};
  int64_t last_contact_log_ns_{0};
  std::vector<std::string> readout_names_, readout_sources_;
  std::vector<MaskRegion> readout_regions_;
  MaskReadout mask_readout_;
  std::map<std::string, int64_t> mask_last_ns_;

  std::mutex wake_mu_;
  std::condition_variable wake_cv_;
  bool running_{true}, drain_soon_{false}, clear_requested_{false}, save_requested_{false};
  std::mutex pub_mu_;
  std::condition_variable pub_cv_;
  std::optional<Job> pending_job_;
  std::thread worker_, publisher_;
  int64_t last_clear_ns_{0};
  Clock::time_point last_health_{};
  std::atomic<int64_t> last_odom_ns_{0};
  std::atomic<int64_t> clock_ns_{0};
  size_t n_published_{0};
  std::mutex warn_mu_;
  Clock::time_point last_warn_{};

  // dynamic agents (dyn.enabled)
  bool dyn_enabled_{false};
  std::string dyn_frame_template_;
  DynConfig dyn_cfg_;
  int dyn_max_queue_{8};
  std::unique_ptr<DynTracker> dyn_;  // dyn thread only
  std::thread dyn_thread_;
  std::mutex dyn_mu_;  // inbox
  std::condition_variable dyn_cv_;
  bool dyn_running_{true};
  std::deque<std::shared_ptr<dm::Message>> dyn_scans_in_, dyn_masks_in_;
  std::optional<DynGround> dyn_ground_in_;
  std::mutex dyn_snap_mu_;
  std::vector<DynTrack> dyn_snap_;  // tracks after the last processed scan
  std::mutex dyn_stat_mu_;
  double dyn_ms_{0}, dyn_max_ms_{0}, dyn_total_ms_{0}, dyn_total_max_ms_{0};
  int64_t dyn_scans_{0}, dyn_dropped_{0}, dyn_total_scans_{0}, dyn_total_dropped_{0};
  double dyn_ground_sent_{-1e18};  // publish thread
  std::vector<uint8_t> dyn_occ_;   // publish thread
};

}  // namespace

int main(int argc, char** argv) {
  FLAGS_minloglevel = google::GLOG_WARNING;
  const char* env = std::getenv("HOUND_MAPPING_CONFIG");
  const std::string path = argc > 1 ? argv[1] : (env ? env : "");
  if (path.empty()) {
    std::cerr << "usage: hound_mapping_dora CONFIG.yaml   (or set HOUND_MAPPING_CONFIG)\n";
    return 2;
  }
  try {
    Params params(path);
    MappingDoraNode node(params);
    node.run();
    std::cerr << "[hound_mapping_dora] nvblox timers (CPU wall time per step):\n" << nvblox::timing::Timing::Print();
  } catch (const std::exception& e) {
    std::cerr << "[hound_mapping_dora] fatal: " << e.what() << "\n";
    return 1;
  }
  return 0;
}
