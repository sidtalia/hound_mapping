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
//   map_clear         any message: empty the TSDF
//   save_layer_cake   any message: save the TSDF/color LayerCake to layer_cake_path
//   soft_maps         YOLOE soft_maps {"channels": [str], "prompt_version", "cameras": [{"name", "stamp" (s),
//                     "maps": f16[C,H,W] 0..1, "K": f64[3,3] of the H x W grid}]}   (use_soft_maps: true)
// Outputs:
//   local_map         {"stamp_ns", "frame_id", "resolution", "width", "height", "origin": f64[3],
//                      "elevation": f32[H,W], "costmap": f32[H,W], "observed": u1[H,W]}   + timings in the metadata
//                     observed: 255 where the floor came from the TSDF (or from the prior with prior_fill_enabled),
//                     before inpaint; 0 = filled by inpaint
//   feature_map       same grid and stamp as local_map, when soft maps were integrated: {"channels": [str],
//                      "floor": f16[C,H,W], "column_max": f16[C,H,W], "weight": f16[H,W]} (see SoftFeatureMap::toBev)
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
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <map>
#include <mutex>
#include <optional>
#include <thread>
#include <unordered_map>

#include <nvblox/nvblox.h>
#include <nvblox/utils/timing.h>
#include <opencv2/core.hpp>

#include "dora_msg.hpp"
#include "hound_mapping/elevation_cost.hpp"
#include "hound_mapping/lethal_overlay_gpu.hpp"
#include "hound_mapping/prior_bev_gpu.hpp"
#include "hound_mapping/mapper_core.hpp"
#include "hound_mapping/odom_pose_buffer.hpp"
#include "hound_mapping/soft_feature_map.hpp"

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
                   std::shared_ptr<nvblox::CudaStream> stream, nvblox::Time* max_time_ms) {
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
    extractor_ = std::make_unique<ElevationCostExtractor>(ec);
    // Separate CUDA workspace for the finish step so it never races the BEV scatter.
    finish_extractor_ = std::make_unique<ElevationCostExtractor>(ec);
    prior_bev_ = std::make_unique<PriorBevGpu>();
    maybeLoadPriorBev(ec);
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
    wake_cv_.notify_all();
    pub_cv_.notify_all();
    if (worker_.joinable()) worker_.join();
    if (publisher_.joinable()) publisher_.join();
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
    // feature_map (soft layer on the BEV grid), empty when no soft maps were integrated
    std::vector<std::string> soft_channels;
    std::vector<uint16_t> soft_floor, soft_colmax, soft_weight;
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
    clear_rate_hz_ = P_.num("map_clear_rate_hz", 20.0);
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
      if (lethal_mask_loaded_ && applyLethalOverlayPose())  // like the ROS node's onTfStatic
        finish_extractor_->setLethalOverlay(lethal_overlay_.get());
    } else if (id == "lidar") {
      if (!use_lidar_) return;
      std::lock_guard<std::mutex> lock(inbox_mu_);
      pending_lidar_ = std::make_shared<dm::Message>(std::move(msg));
      requestDrain();
    } else if (id == "soft_maps") {
      if (!soft_) return;
      std::lock_guard<std::mutex> lock(inbox_mu_);
      pending_soft_ = std::make_shared<dm::Message>(std::move(msg));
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
      std::lock_guard<std::mutex> lock(pub_mu_);
      pending_job_.reset();
      std::cerr << "[hound_mapping_dora] map_clear: TSDF emptied\n";
    }

    const auto t_all = Clock::now();
    std::shared_ptr<dm::Message> lidar_msg, soft_msg;
    std::vector<std::pair<std::shared_ptr<CamSlot>, std::shared_ptr<dm::Message>>> depth_msgs;
    {
      std::lock_guard<std::mutex> lock(inbox_mu_);
      lidar_msg = pending_lidar_;
      soft_msg = std::move(pending_soft_);
      pending_soft_.reset();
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
        if (cloudToNvblox(pts, tnd ? &*tnd : nullptr, &cloud, lidar_stream_, &scan_duration_ms)) {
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
          mapper_->integrateLidar(cloud, T_L_S, lidar_, do_mc, T_end, duration);
          if (stamp_for_map == 0) stamp_for_map = ns;
          std::lock_guard<std::mutex> lock(inbox_mu_);
          if (pending_lidar_ == lidar_msg) pending_lidar_.reset();
        }
      }
      integrate_ms += msSince(t0);
    }

    // soft maps paint the TSDF after the geometry, like the ROS node's color step
    double soft_integrate_ms = 0.0;
    if (soft_msg) {
      const auto t0 = Clock::now();
      integrateSoftMaps(*soft_msg, &stamp_for_map);
      soft_integrate_ms = msSince(t0);
      integrate_ms += soft_integrate_ms;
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
      mapper_->clearOutsideRadius(T_L_clear.translation());
      if (soft_) soft_->clearOutsideRadius(T_L_clear.translation(), map_clearing_radius_m_);
    }

    ExtractTiming bev_timing;
    Job job;
    job.maps = extractor_->extractBev(mapper_->mapper().tsdf_layer(), mapper_->mapper().color_layer(),
                                      T_L_clear.translation(), T_L_clear.translation().z(), &bev_timing);
    job.stamp_ns = stamp_ns;
    job.clearing_z = T_L_clear.translation().z();
    job.integrate_ms = integrate_ms;
    job.soft_integrate_ms = soft_integrate_ms;
    job.bev_ms = bev_timing.bev_ms;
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
    job.loop1_ms = msSince(t_all);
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
    lethal_overlay_->tx = static_cast<float>(T.translation().x());
    lethal_overlay_->ty = static_cast<float>(T.translation().y());
    lethal_overlay_->yaw = static_cast<float>(std::atan2(T.linear()(1, 0), T.linear()(0, 0)));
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
    auto msg = dm::encode(
        "local_map",
        {{"stamp", dm::arr_f64(static_cast<double>(job->stamp_ns) * 1e-9)},
         {"stamp_ns", dm::arr_i64(job->stamp_ns)},
         {"frame_id", dm::arr_str(global_frame_)},
         {"resolution", dm::arr_f64(job->maps.resolution)},
         {"width", dm::arr_i64(w)},
         {"height", dm::arr_i64(h)},
         {"origin", dm::arr_nd(origin, sizeof(origin), {3}, "<f8")},
         {"elevation", dm::arr_nd(elev.data, static_cast<size_t>(h * w) * sizeof(float), {h, w}, "<f4")},
         {"costmap", dm::arr_nd(cost.data, static_cast<size_t>(h * w) * sizeof(float), {h, w}, "<f4")},
         {"observed", dm::arr_nd(obs.data, static_cast<size_t>(h * w), {h, w}, "|u1")}});
    const double serialize_ms = msSince(t_ser);

    auto meta = new_metadata();
    meta->set_float("integrate_ms", job->integrate_ms);
    if (soft_) meta->set_float("soft_integrate_ms", job->soft_integrate_ms);  // part of integrate_ms
    meta->set_float("bev_ms", job->bev_ms);
    meta->set_float("inpaint_ms", fin.inpaint_ms);
    meta->set_float("slope_ms", fin.slope_ms);
    meta->set_float("colorize_ms", fin.colorize_ms);
    meta->set_float("loop1_ms", job->loop1_ms);
    meta->set_float("loop2_ms", finish_ms);
    meta->set_float("serialize_ms", serialize_ms);
    node_.send("local_map", msg, std::move(meta));
    if (!job->soft_channels.empty()) sendFeatureMap(*job, origin);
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

  const Params& P_;
  dm::Node node_;
  std::unique_ptr<MapperCore> mapper_;
  std::unique_ptr<ElevationCostExtractor> extractor_, finish_extractor_;
  std::unique_ptr<PriorBevGpu> prior_bev_;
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
  double depth_ignore_bottom_fraction_{0.0}, mapper_rate_hz_{20.0}, clear_rate_hz_{20.0};
  bool tf_fallback_to_latest_{true}, use_lidar_{true}, lidar_mc_{false};
  int lidar_w_{360}, lidar_h_{90};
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

  // soft maps (worker thread only)
  bool use_soft_maps_{false};
  std::string soft_frame_template_;
  int soft_ray_sub_{1};
  float soft_z_min_rel_{-1.f}, soft_z_max_rel_{1.5f}, soft_weight_min_{1e-3f};
  std::unique_ptr<SoftFeatureMap> soft_;
  std::vector<std::string> soft_channels_;
  int64_t soft_prompt_version_{-1};
  std::map<std::string, int64_t> soft_last_ns_;

  std::mutex wake_mu_;
  std::condition_variable wake_cv_;
  bool running_{true}, drain_soon_{false}, clear_requested_{false}, save_requested_{false};
  std::mutex pub_mu_;
  std::condition_variable pub_cv_;
  std::optional<Job> pending_job_;
  std::thread worker_, publisher_;
  int64_t last_clear_ns_{0};
  std::atomic<int64_t> last_odom_ns_{0};
  std::atomic<int64_t> clock_ns_{0};
  size_t n_published_{0};
  std::mutex warn_mu_;
  Clock::time_point last_warn_{};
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
