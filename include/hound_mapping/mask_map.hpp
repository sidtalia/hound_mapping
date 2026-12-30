#pragma once
// Mask layer: up to 64 prompts per voxel, one clamped int8 log-odds each, fused from YOLOE instance masks
// sent as one uint64 per pixel (bit c = prompt c). Occupancy-map style update (OctoMap, Hornung et al. 2013):
// a seen voxel whose pixel has bit c set gets +hit * w for prompt c, otherwise miss * w (miss < 0), clamped.
// w = the nvblox weighting function of the measurement (default linear_with_max, the lidar's weighting).
// BEV readout: one uint64 per cell, bit c = (log-odds of prompt c > threshold).

#include <cstdint>
#include <memory>
#include <string>

#include <nvblox/integrators/weighting_function.h>
#include <nvblox/map/blox.h>
#include <nvblox/map/common_names.h>
#include <nvblox/map/layer.h>
#include <nvblox/sensors/camera.h>

#include "hound_mapping/mapper_core.hpp"
#include "hound_mapping/prior_columns_gpu.hpp"

namespace hound_mapping {

constexpr int kMaskChannels = 64;
/// Log-odds units per nat. int8 range +-127 = +-3.97 nats = p in [0.019, 0.981].
constexpr float kMaskLogOddsScale = 32.f;

struct MaskVoxel {
  int8_t logodds[kMaskChannels] = {};  // per prompt, in 1/kMaskLogOddsScale nats; 0 = p 0.5 (unknown)
  float weight = 0.f;                  // sum of measurement weights (capped at max_weight); 0 = never seen
};
using MaskBlock = nvblox::VoxelBlock<MaskVoxel>;
using MaskLayer = nvblox::VoxelBlockLayer<MaskVoxel>;

}  // namespace hound_mapping

namespace nvblox {
/// nvblox defines initializeBlocksAsync per block type inside libnvblox_lib; this one is for MaskBlock
/// (defined in mask_map.cu).
template <>
void initializeBlocksAsync<hound_mapping::MaskBlock>(
    host_vector<hound_mapping::MaskBlock*>& blocks, const CudaStream& cuda_stream, MemoryType memory_type);
}  // namespace nvblox

namespace hound_mapping {

/// Update rule. Probabilities as in OctoMap; converted to log-odds units by MaskMap.
struct MaskUpdateParams {
  float prob_hit = 0.7f;        // bit set
  float prob_miss = 0.4f;       // bit not set (voxel seen)
  float prob_min = 0.12f;       // clamp
  float prob_max = 0.97f;       // clamp
  float prob_threshold = 0.5f;  // BEV bit = log-odds > logit(prob_threshold)
  nvblox::WeightingFunctionType weighting = nvblox::WeightingFunctionType::kLinearWithMax;
  float max_weight = 1000.f;    // cap of MaskVoxel::weight (bookkeeping only, not used by the update)
};

/// BEV grid of the local map (same values as SoftBevParams).
struct MaskBevParams {
  float origin_x = 0.f;
  float origin_y = 0.f;
  float resolution = 0.05f;
  int width = 0;
  int height = 0;
  float z_min = -1.f;
  float z_max = 1.5f;
  float weight_min = 1e-3f;
};

/// One-word readout (the mask readout sidecar): output bit k = prompt channel src[k] read in region[k].
///   kFloor   the floor voxel (closest weighted voxel around (cell centre, elev)): what the cell's surface is.
///   kColumn  OR over the weighted voxels of the column in [z_min, z_max]: something of this kind is in the cell.
///   kAbove   OR over the column above elev + above_margin_m (nothing when the cell has no floor): what is
///            over the floor, e.g. a stairs underside. The planner decides what to do with it.
/// Bits k >= n, and bits whose src is -1 (prompt not active), stay 0.
enum class MaskRegion : uint8_t { kFloor = 0, kColumn = 1, kAbove = 2 };
struct MaskReadout {
  int n = 0;
  int8_t src[kMaskChannels] = {};
  uint8_t region[kMaskChannels] = {};
  float above_margin_m = 0.25f;  // must clear the TSDF truncation band, which the layer paints
};

/// Owns the mask layer and its integrator. Call every method from the thread that integrates the TSDF.
class MaskMap {
 public:
  explicit MaskMap(float voxel_size_m);
  ~MaskMap();
  MaskMap(const MaskMap&) = delete;
  MaskMap& operator=(const MaskMap&) = delete;

  /// Integrator geometry: color_max_integration_distance_m, truncation_distance_vox,
  /// sphere_tracer_max_ray_length_m, sphere_tracing_ray_subsampling_factor, ray_subsampling_factor.
  void applySettings(const IntegratorSettings& s);
  void setUpdate(const MaskUpdateParams& u);
  const MaskUpdateParams& update() const;

  /// Paint the TSDF surface seen by `camera`. bits_host: rows*cols uint64 (row-major), the grid of `camera`;
  /// bit c = prompt c. Only the first `channels` bits are integrated.
  void integrate(const uint64_t* bits_host, int rows, int cols, int channels, const nvblox::Transform& T_L_C,
                 const nvblox::Camera& camera, const nvblox::TsdfLayer& tsdf);
  /// Prompts of movable things (bit c = prompt c; 0 = none). Set it before integrate(): only blocks painted from an image
  /// that shows one of them are remembered for decayMarked().
  void setDecayPrompts(uint64_t prompts);
  /// Fade what movable things leave in the TSDF: the weight of every TSDF voxel whose mask voxel has one of the decay
  /// prompts on is multiplied by `factor`. Lidar and depth hits add the weight back, so a thing in view stays.
  /// Below kForgetWeight the TSDF voxel is emptied and its decay prompts go back to unknown.
  void decayMarked(float factor, nvblox::TsdfLayer* tsdf);
  void clearOutsideRadius(const nvblox::Vector3f& center_L, float radius_m);
  void clear();

  /// Read the layer on the BEV grid. `elev`/`observed` are the extractBev outputs (H*W).
  ///   floor_bits  [H*W]:   bits of the closest weighted voxel around (cell centre, elev)
  ///   column_bits [H*W]:   OR of the bits of the weighted voxels of the cell column in [z_min, z_max]
  ///   weight      [H*W]:   weight of the floor voxel (0 = nothing at the floor)
  ///   floor_logodds [C*H*W] (optional, may be null): log-odds of the floor voxel, channel-major
  void toBev(const MaskBevParams& p, int channels, const float* elev, const uint8_t* observed, uint64_t* floor_bits,
             uint64_t* column_bits, float* weight, int8_t* floor_logodds);

  /// The one-word form of toBev: word [H*W], bit k per `r`; weight as in toBev.
  /// prior (optional, prior_columns_gpu.hpp, after setChannels): its log-odds are added to the live ones before the
  /// threshold. Floor: the range whose top is the floor (within semantic_z_tol). Column / above: the range covering
  /// each height, so a prior-only cell or height gets the prior's bits and live evidence wins where it is strong.
  void toBevWord(const MaskBevParams& p, int channels, const MaskReadout& r, const float* elev,
                 const uint8_t* observed, uint64_t* word, float* weight, const PriorColumnsGpu* prior = nullptr);

  const MaskLayer& layer() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace hound_mapping
