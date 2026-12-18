#pragma once

#include <cstdint>
#include <memory>

#include <nvblox/core/array.h>
#include <nvblox/core/types.h>
#include <nvblox/map/blox.h>
#include <nvblox/map/common_names.h>
#include <nvblox/map/layer.h>
#include <nvblox/sensors/camera.h>
#include <nvblox/sensors/image.h>

#include "hound_mapping/mapper_core.hpp"

namespace hound_mapping {

/// Soft-map feature layer: up to kSoftChannels per-pixel prompt probabilities
/// (YOLOE soft_maps) fused onto the TSDF surface, like color. Unused channels stay 0.
constexpr int kSoftChannels = 8;
using SoftArray = nvblox::Array<__half, kSoftChannels>;

/// Same layout as nvblox::FeatureVoxel, with 8 channels instead of 128.
struct SoftVoxel {
  using ArrayType = SoftArray;
  SoftArray feature;
  SoftArray::value_type weight;
};
using SoftBlock = nvblox::VoxelBlock<SoftVoxel>;
using SoftLayer = nvblox::VoxelBlockLayer<SoftVoxel>;
using SoftImage = nvblox::Image<SoftArray>;

}  // namespace hound_mapping

namespace nvblox {
/// nvblox defines initializeBlocksAsync per block type inside libnvblox_lib (map/blox.cu);
/// this is the one for SoftBlock (defined in soft_feature_map.cu).
template <>
void initializeBlocksAsync<hound_mapping::SoftBlock>(
    host_vector<hound_mapping::SoftBlock*>& blocks, const CudaStream& cuda_stream, MemoryType memory_type);
}  // namespace nvblox

namespace hound_mapping {

/// BEV grid of the local map (same values as TsdfColorToBevParams).
struct SoftBevParams {
  float origin_x = 0.f;
  float origin_y = 0.f;
  float resolution = 0.05f;
  int width = 0;
  int height = 0;
  float z_min = -1.f;
  float z_max = 1.5f;
  float weight_min = 1e-3f;
};

/// Owns the soft layer and its integrator. Call every method from the thread that
/// integrates the TSDF (no concurrent TSDF writes).
class SoftFeatureMap {
 public:
  explicit SoftFeatureMap(float voxel_size_m);
  ~SoftFeatureMap();
  SoftFeatureMap(const SoftFeatureMap&) = delete;
  SoftFeatureMap& operator=(const SoftFeatureMap&) = delete;

  /// Same integrator fields as MapperCore::applyColorSettings.
  void applySettings(const IntegratorSettings& s);
  /// Paint the TSDF surface seen by `camera` (image rows x cols = camera grid).
  void integrate(
      const SoftImage& image, const nvblox::Transform& T_L_C,
      const nvblox::Camera& camera, const nvblox::TsdfLayer& tsdf);
  void clearOutsideRadius(const nvblox::Vector3f& center_L, float radius_m);
  void clear();

  /// Read the layer on the BEV grid. `elev`/`observed` are the extractBev outputs (H*W).
  /// Outputs are float16 bit patterns, channel-major:
  ///   floor  [C*H*W]: features of the closest weighted voxel around (cell centre, elev)
  ///   colmax [C*H*W]: per-channel max over weighted voxels of the cell column in [z_min, z_max]
  ///   weight [H*W]:   weight of the floor voxel (0 = no feature at the floor)
  void toBev(
      const SoftBevParams& p, const float* elev, const uint8_t* observed,
      uint16_t* floor, uint16_t* colmax, uint16_t* weight);

  const SoftLayer& layer() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace hound_mapping
