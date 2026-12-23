#pragma once

#include <cstdint>

#include <nvblox/core/cuda_stream.h>
#include <nvblox/map/common_names.h>

#include "hound_mapping/lethal_overlay_gpu.hpp"
#include "hound_mapping/prior_bev_gpu.hpp"
#include "hound_mapping/prior_columns_gpu.hpp"

namespace hound_mapping {

struct TsdfColorToBevParams {
  float origin_x = 0.f;
  float origin_y = 0.f;
  float resolution = 0.05f;
  int width = 0;
  int height = 0;
  float z_min = -1.f;
  float z_max = 1.5f;
  /// Elevation written for cells with no traversable surface.
  float unknown_elev_z = 0.f;
  /// Min free height between an upper surface and a floor to count as
  /// traversable under an overhang (need not equal true robot height).
  float robot_height_m = 0.4f;
  /// Min TSDF weight to treat a voxel as observed.
  float tsdf_weight_min = 1e-3f;
  /// BEV treats distance <= this as occupied (meters). 0 = strict TSDF ≤0.
  /// Slightly positive values pull near-surface free-side voxels into the
  /// floor finder (fixes elev holes from projective lidar one-sided TSDF).
  float bev_occ_tsdf_max_m = 0.f;
  /// Luminance/cost when ColorVoxel missing or no floor (0–255, from SSoT
  /// ``unobserved_luminance``). Typical: 128 = unknown gray, 255 = treat as free.
  float unobserved_luminance = 128.f;
  float color_weight_min = 1e-3f;
  /// Vertical half-band (m) below elev floor when sampling ColorVoxel.
  /// 0 → auto (2 × TSDF voxel size).
  float color_z_search_half_band_m = 0.f;
  /// Search this far above elev for darker (lethal) color in the column.
  /// 0 → full BEV Z span (z_max - z_min). People/walls paint above the floor.
  float color_z_column_above_m = 0.f;
  /// Unused in tsdf_color_to_bev; passed through for callers that also slope.
  float lethal_slope_deg = 60.f;
  /// Floor rule. 0: top-most occupied bin of the column (robot_height_m has no effect). 1: terrain hugger
  /// (terrain_hugger.cuh): walk the straight x,y line from the robot's wheel contact (robot_x, robot_y, contact_z)
  /// to the cell, a drone robot_height_m above the floor landing column by column.
  int floor_rule = 0;
  float robot_x = 0.f;
  float robot_y = 0.f;
  float contact_z = 0.f;
  /// Prior column store (prior_columns_gpu.hpp), or null. Fills cells with no live voxel and fuses live floors.
  PriorColumnsGpu* prior_columns = nullptr;
};

/// Persistent device scratch for BEV extraction (realloc only when size grows).
class TsdfColorToBevWorkspace {
 public:
  TsdfColorToBevWorkspace() = default;
  TsdfColorToBevWorkspace(const TsdfColorToBevWorkspace&) = delete;
  TsdfColorToBevWorkspace& operator=(const TsdfColorToBevWorkspace&) = delete;
  ~TsdfColorToBevWorkspace();

  void ensureCells(int cells, int nz);

  float* elev_d = nullptr;
  float* lum_d = nullptr;
  float* cost_d = nullptr;
  /// Packed HxW×3 unit normals (nx,ny,nz).
  float* normal_d = nullptr;
  uint8_t* obs_d = nullptr;
  /// Per-cell Z occupancy / free bitsets (n_words = ceil(nz/32) each).
  uint32_t* occ_bits_d = nullptr;
  uint32_t* free_bits_d = nullptr;
  /// Per-cell, per-Z-bin min luminance (0–255). 0xFFFFFFFF = no color in bin.
  /// Indexed [cell * nz + iz]. Used when that iz is chosen as the floor.
  uint32_t* lum_iz_u_d = nullptr;

  int cell_capacity = 0;
  int bit_words = 0;
  int nz_capacity = 0;
};

/// Block-scatter TSDF → BEV: free/occ Z-bits → overhang floor → semantic cost.
/// Optional prior: no live surface → elev+cost; live surface but no color → cost.
void tsdf_color_to_bev(
    const nvblox::TsdfLayer& tsdf, const nvblox::ColorLayer& color,
    const TsdfColorToBevParams& params, TsdfColorToBevWorkspace* workspace,
    float* elev_host, float* lum_host, float* cost_host,
    uint8_t* observed_host, const nvblox::CudaStream& cuda_stream,
    const PriorBevGpu* prior = nullptr);

/// GPU normals from elev + slope forces free-ness cost to 0 when lethal.
/// Optional overlay: after slope, sample LethalOverlayGpu and AND (0=lethal).
void apply_slope_normals_cost(
    TsdfColorToBevWorkspace* workspace, int width, int height, float resolution,
    float lethal_slope_deg, float* elev_host, float* cost_host,
    const uint8_t* observed_host, float* normal_host,
    const nvblox::CudaStream& cuda_stream, float origin_x = 0.f,
    float origin_y = 0.f, const LethalOverlayGpu* overlay = nullptr);

}  // namespace hound_mapping
