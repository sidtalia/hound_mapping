// Soft-map feature layer: integrate (via ProjectiveAppearanceIntegrator<SoftLayer>,
// see soft_appearance_integrator.cu), radius clear, and BEV readout.
#include "hound_mapping/soft_feature_map.hpp"

#include <cuda_fp16.h>

#include <algorithm>
#include <stdexcept>
#include <string>

#include <nvblox/geometry/bounding_spheres.h>
#include <nvblox/gpu_hash/gpu_layer_view.h>
#include <nvblox/gpu_hash/internal/cuda/impl/gpu_layer_view_impl.cuh>
#include <nvblox/integrators/projective_appearance_integrator.h>
#include <nvblox/gpu_hash/internal/cuda/gpu_indexing.cuh>

namespace nvblox {
// Kept in this file, as nvblox does per layer type (gpu_hash/*_layer_specialization.cu).
template class GPULayerView<hound_mapping::SoftBlock>;

// Copied from nvblox commit 7175c35 src/map/blox.cu (generic initializeBlocksAsync):
// every voxel set to SoftVoxel() (zero features, zero weight).
namespace {
__global__ void initializeSoftBlocksKernel(hound_mapping::SoftBlock** block_ptrs, int num_blocks) {
  const int block_idx = blockIdx.x;
  if (block_idx < num_blocks) {
    block_ptrs[block_idx]->voxels[threadIdx.z][threadIdx.y][threadIdx.x] = hound_mapping::SoftVoxel();
  }
}
}  // namespace

template <>
void initializeBlocksAsync<hound_mapping::SoftBlock>(
    host_vector<hound_mapping::SoftBlock*>& blocks, const CudaStream& cuda_stream, MemoryType /*unused*/) {
  if (blocks.empty()) {
    return;
  }
  constexpr int k = hound_mapping::SoftBlock::kVoxelsPerSide;
  const dim3 threads_per_block = {k, k, k};
  initializeSoftBlocksKernel<<<static_cast<int>(blocks.size()), threads_per_block, 0, cuda_stream>>>(
      blocks.data(), static_cast<int>(blocks.size()));
}
}  // namespace nvblox

namespace hound_mapping {
namespace {

void checkCuda(cudaError_t err, const char* what) {
  if (err != cudaSuccess) {
    throw std::runtime_error(std::string("soft_feature_map ") + what + ": " + cudaGetErrorString(err));
  }
}

/// Closest voxel with weight >= weight_min in the 3x3x3 neighbourhood of p
/// (same search as closestColorLuminance in tsdf_color_to_bev.cu).
__device__ const SoftVoxel* closestSoftVoxel(
    nvblox::Index3DDeviceHashMapType<SoftBlock> hash, float block_size, float voxel_size,
    const nvblox::Vector3f& p, float weight_min) {
  float best_d2 = 1e30f;
  const SoftVoxel* best = nullptr;
  for (int dx = -1; dx <= 1; ++dx) {
    for (int dy = -1; dy <= 1; ++dy) {
      for (int dz = -1; dz <= 1; ++dz) {
        const nvblox::Vector3f q = p + nvblox::Vector3f(dx * voxel_size, dy * voxel_size, dz * voxel_size);
        SoftVoxel* v = nullptr;
        if (!nvblox::getVoxelAtPosition<SoftVoxel>(hash, q, block_size, &v) || v == nullptr ||
            __half2float(v->weight) < weight_min) {
          continue;
        }
        const float d2 = static_cast<float>(dx * dx + dy * dy + dz * dz);
        if (d2 < best_d2) {
          best_d2 = d2;
          best = v;
        }
      }
    }
  }
  return best;
}

__global__ void softBevKernel(
    nvblox::Index3DDeviceHashMapType<SoftBlock> hash, float block_size, float voxel_size,
    SoftBevParams p, const float* elev, const uint8_t* observed, __half* floor, __half* colmax,
    __half* weight) {
  const int ix = blockIdx.x * blockDim.x + threadIdx.x;
  const int iy = blockIdx.y * blockDim.y + threadIdx.y;
  if (ix >= p.width || iy >= p.height) {
    return;
  }
  const int cell = iy * p.width + ix;
  const int n = p.width * p.height;
  const float x = p.origin_x + (ix + 0.5f) * p.resolution;
  const float y = p.origin_y + (iy + 0.5f) * p.resolution;

  float fl[kSoftChannels] = {0.f};
  float w = 0.f;
  if (observed[cell] != 0) {
    const SoftVoxel* v = closestSoftVoxel(hash, block_size, voxel_size, nvblox::Vector3f(x, y, elev[cell]), p.weight_min);
    if (v != nullptr) {
      for (int c = 0; c < kSoftChannels; ++c) fl[c] = __half2float(v->feature[c]);
      w = __half2float(v->weight);
    }
  }

  float mx[kSoftChannels] = {0.f};
  for (float z = p.z_min; z <= p.z_max; z += voxel_size) {
    SoftVoxel* v = nullptr;
    if (!nvblox::getVoxelAtPosition<SoftVoxel>(hash, nvblox::Vector3f(x, y, z), block_size, &v) || v == nullptr ||
        __half2float(v->weight) < p.weight_min) {
      continue;
    }
    for (int c = 0; c < kSoftChannels; ++c) mx[c] = fmaxf(mx[c], __half2float(v->feature[c]));
  }

  for (int c = 0; c < kSoftChannels; ++c) {
    floor[c * n + cell] = __float2half(fl[c]);
    colmax[c * n + cell] = __float2half(mx[c]);
  }
  weight[cell] = __float2half(w);
}

}  // namespace

struct SoftFeatureMap::Impl {
  explicit Impl(float voxel_size_m)
      : stream(std::make_shared<nvblox::CudaStreamOwning>()),
        layer(voxel_size_m, nvblox::MemoryType::kDevice),
        integrator(stream) {}
  std::shared_ptr<nvblox::CudaStream> stream;
  SoftLayer layer;
  nvblox::ProjectiveAppearanceIntegrator<SoftLayer> integrator;
  IntegratorSettings settings;
  // BEV scratch (device), grown on demand.
  float* elev_d = nullptr;
  uint8_t* obs_d = nullptr;
  __half* out_d = nullptr;
  int cells = 0;
};

SoftFeatureMap::SoftFeatureMap(float voxel_size_m) : impl_(std::make_unique<Impl>(voxel_size_m)) {
  applySettings(IntegratorSettings{});
}

SoftFeatureMap::~SoftFeatureMap() {
  cudaFree(impl_->elev_d);
  cudaFree(impl_->obs_d);
  cudaFree(impl_->out_d);
}

void SoftFeatureMap::applySettings(const IntegratorSettings& s) {
  auto& integ = impl_->integrator;
  integ.max_integration_distance_m(s.color_max_integration_distance_m);
  integ.truncation_distance_vox(s.truncation_distance_vox);
  integ.max_weight(s.max_weight);
  integ.weighting_function_type(s.weighting_function_type);
  integ.measurement_weight(s.measurement_weight);
  integ.sphere_tracing_ray_subsampling_factor(std::max(1, s.sphere_tracing_ray_subsampling_factor));
  integ.sphere_tracer().maximum_ray_length_m(s.sphere_tracer_max_ray_length_m);
  integ.view_calculator().raycast_subsampling_factor(static_cast<unsigned int>(std::max(1, s.ray_subsampling_factor)));
  impl_->settings = s;
}

void SoftFeatureMap::integrate(
    const SoftImage& image, const nvblox::Transform& T_L_C, const nvblox::Camera& camera,
    const nvblox::TsdfLayer& tsdf) {
  const nvblox::MaskedImageView<const SoftArray> view(image, nvblox::kMaskActiveEverywhere);
  impl_->integrator.integrateFrame(view, T_L_C, camera, tsdf, &impl_->layer);
  impl_->stream->synchronize();
}

void SoftFeatureMap::clearOutsideRadius(const nvblox::Vector3f& center_L, float radius_m) {
  if (radius_m <= 0.f) return;
  const auto idx = nvblox::getBlocksOutsideRadius(impl_->layer.getAllBlockIndices(), impl_->layer.block_size(), center_L, radius_m);
  impl_->layer.clearBlocksAsync(idx, *impl_->stream);
  impl_->stream->synchronize();
}

void SoftFeatureMap::clear() {
  impl_->layer.clear();
}

const SoftLayer& SoftFeatureMap::layer() const { return impl_->layer; }

void SoftFeatureMap::toBev(
    const SoftBevParams& p, const float* elev, const uint8_t* observed, uint16_t* floor, uint16_t* colmax,
    uint16_t* weight) {
  const int n = p.width * p.height;
  if (n <= 0) return;
  Impl& m = *impl_;
  const size_t out_halves = static_cast<size_t>(n) * (2 * kSoftChannels + 1);
  if (n > m.cells) {
    cudaFree(m.elev_d);
    cudaFree(m.obs_d);
    cudaFree(m.out_d);
    checkCuda(cudaMalloc(&m.elev_d, n * sizeof(float)), "malloc elev");
    checkCuda(cudaMalloc(&m.obs_d, n * sizeof(uint8_t)), "malloc obs");
    checkCuda(cudaMalloc(&m.out_d, out_halves * sizeof(__half)), "malloc out");
    m.cells = n;
  }
  cudaStream_t s = *m.stream;
  checkCuda(cudaMemcpyAsync(m.elev_d, elev, n * sizeof(float), cudaMemcpyHostToDevice, s), "H2D elev");
  checkCuda(cudaMemcpyAsync(m.obs_d, observed, n * sizeof(uint8_t), cudaMemcpyHostToDevice, s), "H2D obs");
  __half* floor_d = m.out_d;
  __half* colmax_d = m.out_d + static_cast<size_t>(n) * kSoftChannels;
  __half* weight_d = m.out_d + static_cast<size_t>(n) * 2 * kSoftChannels;
  const auto hash = m.layer.getGpuLayerView(*m.stream).getHash().impl_;
  const dim3 t(16, 16);
  const dim3 b((p.width + t.x - 1) / t.x, (p.height + t.y - 1) / t.y);
  softBevKernel<<<b, t, 0, s>>>(hash, m.layer.block_size(), m.layer.voxel_size(), p, m.elev_d, m.obs_d, floor_d, colmax_d, weight_d);
  checkCuda(cudaGetLastError(), "softBevKernel");
  const size_t nc = static_cast<size_t>(n) * kSoftChannels * sizeof(__half);
  checkCuda(cudaMemcpyAsync(floor, floor_d, nc, cudaMemcpyDeviceToHost, s), "D2H floor");
  checkCuda(cudaMemcpyAsync(colmax, colmax_d, nc, cudaMemcpyDeviceToHost, s), "D2H colmax");
  checkCuda(cudaMemcpyAsync(weight, weight_d, n * sizeof(__half), cudaMemcpyDeviceToHost, s), "D2H weight");
  m.stream->synchronize();
}

}  // namespace hound_mapping
