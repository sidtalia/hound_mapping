// Dynamic agents (person, bicycle, car, truck): lidar detections from the YOLOE instance word, CTRV EKF tracks and a
// dynamic layer on the local-map grid. CPU only (Eigen); no dora, no nvblox.
//
// The owner (hound_mapping_dora's dyn thread) transforms each lidar scan to odom and gives the tracker:
//   setGround  local-map elevation (row = y) -> ground grid (min filter over ground_window_m) + the elevation itself
//   addMask    one camera's instance word with K and T_odom_camera at the frame's stamp
//   addScan    scan points in odom + sensor origin; ground-filtered and queued until every camera has a mask frame at or
//              after the scan (masks arrive ~0.07 s after their frame), or max_wait_s passed
//   drain      processes the ready scans: mask detections, association (Hungarian, Mahalanobis), gate detections for
//              confirmed tracks the masks missed (points inside the predicted footprint, minus what the static map
//              explains), track lifecycle
//              Why gate detections: a track keeps updating outside the cameras' view, up to gate_only_max_s after its last
//              mask detection. Why wait for the masks: the newest one at scan time is often 0.2 s old, too stale for a
//              walking person. Why the nearest range cluster per instance: masks bleed onto the background.
//   rasterize  confirmed tracks on a grid: 255 = footprint at t, lower = predicted footprint over horizon_s
#pragma once

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <array>
#include <cstdint>
#include <deque>
#include <map>
#include <string>
#include <vector>

namespace hound_mapping {

constexpr int kDynClasses = 4;  // person, bicycle, car, truck
const char* dynClassName(int c);
int dynClassIndex(const std::string& prompt);  // -1: not a tracked class

struct DynClassParams {
  bool disk;                 // person: disk of diameter len; else an oriented rectangle len x wid
  float len, wid, hgt;       // nominal size (m)
  float depth_off;           // visible-surface centroid -> centre, along the view ray (m)
  float sig_a, sig_wd;       // process noise: acceleration (m/s^2), yaw acceleration (rad/s^2)
  float sig_z;               // detection position sigma (m)
  int min_pts;
  float max_ext, vmax, wmax;  // largest plausible extent (m), speed (m/s), turn rate (rad/s)
};

struct DynConfig {
  float min_range_m = 0.3f, max_range_m = 25.f, ground_clear_m = 0.12f, max_height_m = 3.5f, ground_window_m = 0.75f;
  double ground_every_s = 0.5;
  double mask_window_s = 0.08, max_wait_s = 0.3;
  int mask_keep = 6;
  float range_gap_m = 0.3f, cluster_frac = 0.2f, merge_m = 0.6f;
  float gate_margin_m = 0.25f, static_margin_m = 0.15f;
  int gate_min_pts = 5;
  double gate_only_max_s = 4.0;
  float assoc_chi2 = 9.21f, assoc_max_m = 2.5f;
  int confirm_hits = 3, tentative_max_miss = 3;
  double max_coast_s = 2.0;
  float max_sigma_m = 1.5f;
  float horizon_s = 1.5f, horizon_step_s = 0.25f, max_inflate_m = 0.6f;
  std::array<DynClassParams, kDynClasses> cls;
  DynConfig();
};

struct DynMask {
  std::string camera;
  double stamp{0};
  int H{0}, W{0};
  std::vector<uint64_t> inst;  // [H*W] instance word: 4 slots of 16 bits, slot = (prompt_idx << 10) | id, best first
  Eigen::Matrix3d K = Eigen::Matrix3d::Identity();
  Eigen::Isometry3d T_odom_cam = Eigen::Isometry3d::Identity();
  std::array<int8_t, 64> cls_of_prompt{};  // prompt index -> class (-1: not tracked)
};

struct DynDetection {
  int cls{0};
  Eigen::Vector2d xy = Eigen::Vector2d::Zero();
  double yaw{0};
  bool has_yaw{false};
  Eigen::Vector3f size = Eigen::Vector3f::Zero();
  float top{0};
  int n{0};
  bool gate{false};
  int track{-1};
};

using Vec5 = Eigen::Matrix<double, 5, 1>;
using Mat5 = Eigen::Matrix<double, 5, 5>;

struct DynTrack {
  int id{0}, cls{0};
  Vec5 x = Vec5::Zero();  // x, y, yaw, v, omega (odom)
  Mat5 P = Mat5::Identity();
  double t{0}, t_update{0}, t_mask{0}, first_t{0};
  int hits{0}, misses{0};
  bool confirmed{false};
  Eigen::Vector2d first_xy = Eigen::Vector2d::Zero();
  Eigen::Vector3f size = Eigen::Vector3f::Zero();
  float top{0};
  double posSigma() const;
};

struct DynTiming {
  double transform_ms{0}, ground_ms{0}, mask_ms{0}, assoc_ms{0}, gate_ms{0}, process_ms{0};
  int n_points{0}, n_candidates{0}, n_dets{0};
};

class DynTracker {
 public:
  explicit DynTracker(const DynConfig& c = DynConfig());

  /// Ground grid from a local map's elevation (float [H*W], row = y, cell centre = origin + (i + 0.5) res); throttled
  /// to ground_every_s. Returns true when updated.
  bool setGround(double stamp_s, double origin_x, double origin_y, float res, int W, int H, const float* elevation);
  bool groundDue(double stamp_s) const { return stamp_s - ground_t_ >= c_.ground_every_s; }
  bool hasGround() const { return !ground_.empty(); }
  void addMask(DynMask&& m);
  void dropCamera(const std::string& camera) { masks_.erase(camera); }  // it is dead: scans must not wait for its masks
  /// stamp_ns: the END of the 0.1 s scan. Points already in odom; transform_ms is the owner's transform time (reported in the timing).
  void addScan(int64_t stamp_ns, const std::vector<Eigen::Vector3f>& P_odom, const Eigen::Vector3d& sensor_origin,
               double transform_ms, int n_points);
  struct Result {
    int64_t stamp_ns;
    std::vector<DynDetection> dets;
    DynTiming tim;
  };
  /// now_s: newest sensor time seen (scan end). Processes the scans that are ready, oldest first.
  std::vector<Result> drain(double now_s);
  size_t queued() const { return queue_.size(); }

  const std::vector<DynTrack>& tracks() const { return tracks_; }
  float groundAt(double x, double y) const;  // NaN off the grid
  const DynConfig& config() const { return c_; }

  static void predict(const DynClassParams& cp, const Vec5& x, const Mat5& P, double dt, Vec5* xo, Mat5* Po);
  /// Confirmed tracks predicted to t, on a W x H grid (row = y): 255 footprint at t, then 200 * (1 - k/K) over the
  /// horizon; footprints inflated by 2 sigma (capped). occ must hold W*H bytes (zeroed by the call).
  static void rasterize(const DynConfig& c, const std::vector<DynTrack>& tracks, double t, double ox, double oy, float res,
                        int W, int H, uint8_t* occ);

 private:
  struct Scan {
    int64_t stamp_ns;
    double t_mid;
    std::vector<Eigen::Vector3f> P;
    std::vector<float> h, hs;  // height above ground, static map height above ground
    Eigen::Vector3d so;
    DynTiming tim;
  };
  bool ready(const Scan& s) const;
  std::vector<DynDetection> process(Scan& s);
  std::vector<DynDetection> maskDetections(const Scan& s);
  bool clusterDet(std::vector<int>& idx, const std::vector<float>& rng, const Scan& s, int cls, const Eigen::Vector3d& origin,
                  DynDetection* d) const;
  DynDetection makeDet(const std::vector<Eigen::Vector2d>& xy, float top, int cls, const Eigen::Vector3d& origin) const;
  void associate(std::vector<DynDetection>& dets, double t, std::vector<int>* matched);
  void update(DynTrack& tr, const DynDetection& d, double t, bool mask);
  void gateDetections(const Scan& s, double t, std::vector<int>* matched, std::vector<DynDetection>* out);
  void lifecycle(double t, const std::vector<int>& matched);
  float gridAt(const std::vector<float>& g, double x, double y) const;

  DynConfig c_;
  std::map<std::string, std::deque<DynMask>> masks_;
  std::deque<Scan> queue_;
  std::vector<float> ground_, elev_;
  double gox_{0}, goy_{0}, ground_t_{-1e18};
  float gres_{0.05f};
  int gW_{0}, gH_{0};
  std::vector<DynTrack> tracks_;
  int next_id_{1};
  double now_{0};
};

}  // namespace hound_mapping
