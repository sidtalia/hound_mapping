#pragma once
// Prior column store on the GPU (Sid 2026-12-22, "option 3"): the prior map as solid height ranges per 5 cm cell,
// sliced at the robot's height every BEV cycle. Built offline by hound_mujoco prior_tiles/column_store.py:
//   <dir>/store.yaml        width, height, res, E0, N0, n_ranges, n_palette (+ provenance)
//   <dir>/start.bin         uint32 [width*height + 1]  CSR: ranges of cell c are start[c] .. start[c+1]-1, top first
//   <dir>/z_lo.bin z_hi.bin float32 [n_ranges]         absolute heights (tile set datum)
//   <dir>/pal.bin           uint16 [n_ranges]          palette row
//   <dir>/z_std_cm.bin      uint8  [n_ranges]          height std of the range top, cm
//   <dir>/palette_lethal.bin uint8 [n_palette]          any class of the range lethal
//   <dir>/palette_logodds.bin int8 [n_palette, 64]     per-concept prior log-odds (mask map units); not used here yet
// Prior frame: x = E - E0, y = N - N0, z = absolute. T_odom_prior (tx, ty, tz, yaw): p_odom = R(yaw) p_prior + t,
// plus the height slope (gx, gy) about (x0, y0) for a tilt between the two frames: see alignPriorAt.
//
// Use in the BEV kernel (tsdf_color_to_bev.cu):
//   - a cell whose window column has no live voxel at all gets its occupied bits from the prior ranges, before the
//     floor rule runs, so the terrain hugger walks prior and live alike; its floor height is the range top, exact;
//     observed = kObservedPrior;
//   - a cell with a live floor: per-cell Kalman update with the nearest prior range top (gate gate_k sigma), prior
//     variance z_std^2 + sigma_tz^2 + (|grad z| sigma_xy)^2 (transform error turns into height error on slopes and
//     edges, so the prior gives way to live there); outside the gate live wins and the cell counts as contradicted.
#include <Eigen/Geometry>
#include <cmath>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace hound_mapping {

constexpr uint8_t kObservedPrior = 200;   // observed layer: 255 live floor, 200 prior floor, 0 none (inpainted)

/// Plain view passed to kernels.
struct PriorColumnsDev {
  const uint32_t* start{nullptr};
  const float* z_lo{nullptr};
  const float* z_hi{nullptr};
  const uint16_t* pal{nullptr};
  const uint8_t* z_std_cm{nullptr};
  const uint8_t* pal_lethal{nullptr};
  int width{0}, height{0};
  float res{0.05f};
  float tx{0.f}, ty{0.f}, tz{0.f}, yaw{0.f};
  float gx{0.f}, gy{0.f}, x0{0.f}, y0{0.f};   // height of the prior at (x, y): z + tz + gx (x - x0) + gy (y - y0)
  float sigma_xy{0.3f}, sigma_tz{0.1f}, live_sigma{0.05f}, gate_k{3.f};
  int enabled{0};
  uint8_t* cell_from_prior{nullptr};      // per BEV cell scratch: 1 = occupancy came from the prior
  uint32_t* counters{nullptr};            // [0] prior-filled cells, [1] fused, [2] contradicted, [3] live floors inside the store
  float* cell_sigma{nullptr};             // per BEV cell: 1-sigma of the floor height (m); NaN = no floor (inpainted)
  // semantic bits (mask map readout): palette row r, live channel c -> prior log-odds (mask map units), 0 = none
  const int8_t* pal_lo_chan{nullptr};     // [n_palette * 64], channel order of the active prompt list
  int n_palette{0};
  float semantic_z_tol{0.3f};             // floor range = nearest range top within this of the floor height
};

/// Sets the prior's pose from a full 3D T_odom_prior. The kernels only turn by yaw and shift, so the pose is taken at
/// the robot (r, odom): exact there. The prior origin can be 200 m away, where 1 deg of roll or pitch is 3.5 m.
inline void alignPriorAt(const Eigen::Isometry3d& T_odom_prior, const Eigen::Vector3d& r, PriorColumnsDev* d) {
  const Eigen::Matrix3d R = T_odom_prior.linear();
  const Eigen::Vector3d p = T_odom_prior.inverse() * r;
  const double yaw = std::atan2(R(1, 0), R(0, 0)), c = std::cos(yaw), s = std::sin(yaw);
  d->yaw = static_cast<float>(yaw);
  d->tx = static_cast<float>(r.x() - (c * p.x() - s * p.y()));
  d->ty = static_cast<float>(r.y() - (s * p.x() + c * p.y()));
  d->tz = static_cast<float>(r.z() - p.z());
  d->gx = static_cast<float>(-R(0, 2) / R(2, 2));   // slope in odom of a plane that is level in the prior
  d->gy = static_cast<float>(-R(1, 2) / R(2, 2));
  d->x0 = static_cast<float>(r.x());
  d->y0 = static_cast<float>(r.y());
}

#ifdef __CUDACC__
/// Height offset prior -> odom at odom (x, y).
__device__ inline float priorTz(const PriorColumnsDev& pc, float x, float y) {
  return pc.tz + pc.gx * (x - pc.x0) + pc.gy * (y - pc.y0);
}

/// Prior cell under odom point (x, y), or -1 outside the store.
__device__ inline int priorColumnCell(const PriorColumnsDev& pc, float x, float y) {
  const float dx = x - pc.tx;
  const float dy = y - pc.ty;
  const float c = cosf(pc.yaw);
  const float s = sinf(pc.yaw);
  const int px = static_cast<int>(floorf((c * dx + s * dy) / pc.res));
  const int py = static_cast<int>(floorf((-s * dx + c * dy) / pc.res));
  if (px < 0 || py < 0 || px >= pc.width || py >= pc.height) return -1;
  return py * pc.width + px;
}
#endif

class PriorColumnsGpu {
 public:
  PriorColumnsGpu() = default;
  PriorColumnsGpu(const PriorColumnsGpu&) = delete;
  PriorColumnsGpu& operator=(const PriorColumnsGpu&) = delete;
  ~PriorColumnsGpu();

  /// Loads <dir> to the GPU. Returns false (and stays disabled) on any error; *msg says what happened.
  bool load(const std::string& dir, std::string* msg);
  void setTransform(float tx, float ty, float tz, float yaw) { d_.tx = tx; d_.ty = ty; d_.tz = tz; d_.yaw = yaw; }
  void alignAt(const Eigen::Isometry3d& T_odom_prior, const Eigen::Vector3d& r) { alignPriorAt(T_odom_prior, r, &d_); }
  /// false: the BEV and the mask readout run as if no store were loaded.
  void setActive(bool on) {
    d_.enabled = on && d_.start ? 1 : 0;
    if (!d_.enabled) last[0] = last[1] = last[2] = last[3] = 0;
  }
  void setSigmas(float sigma_xy, float sigma_tz, float live_sigma, float gate_k) {
    d_.sigma_xy = sigma_xy; d_.sigma_tz = sigma_tz; d_.live_sigma = live_sigma; d_.gate_k = gate_k;
  }
  bool enabled() const { return d_.enabled != 0; }
  /// Makes sure the per-cell scratch holds n BEV cells.
  void ensureCells(int n);
  /// Active prompt phrases (mask channel order) -> per-channel prior table on the GPU. A phrase is matched by name
  /// (lower case) to a concept of <dir>/concepts.tsv; an unmatched phrase gets no prior. Returns the matched count.
  int setChannels(const std::vector<std::string>& phrases, std::string* unmatched);
  void setSemanticZTol(float t) { d_.semantic_z_tol = t; }
  PriorColumnsDev dev() const { return d_; }
  size_t bytes() const { return bytes_; }
  long long nRanges() const { return n_ranges_; }
  /// Counters of the last BEV call (filled by tsdf_color_to_bev), as PriorColumnsDev::counters.
  uint32_t last[4]{0, 0, 0, 0};
  /// Share of the live floors that agree with the prior (fused). A lost PF still sends a map_odom and calls it tracking;
  /// on bag 0830 the share was 0.81-0.98 with a good pose and mostly below 0.6 with a lost one. Below min_agree the prior
  /// fills nothing. shortcut: height only, a wrong x-y on flat ground passes; compare walls too if that ever matters.
  float agree() const { return last[3] ? static_cast<float>(last[1]) / static_cast<float>(last[3]) : 0.f; }
  bool usable() const { return enabled() && agree() >= min_agree; }
  float min_agree{0.75f};
  /// Floor-height 1-sigma (m) of the last BEV call, row-major H*W; NaN where no floor (filled by tsdf_color_to_bev).
  std::vector<float> last_sigma;

 private:
  void release();
  PriorColumnsDev d_;
  int cell_cap_{0};
  size_t bytes_{0};
  long long n_ranges_{0};
  int n_palette_{0};
  std::vector<int8_t> palette_concepts_;            // [n_palette * 64], concept order
  std::map<std::string, int> phrase_to_concept_;    // lower-case phrase -> concept column
};

}  // namespace hound_mapping
