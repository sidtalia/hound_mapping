// Mask layer: integrate YOLOE instance-mask bits (uint64 per pixel) as clamped int8 log-odds per prompt,
// radius clear, and BEV readout. See mask_map.hpp.
//
// The integration follows ProjectiveAppearanceIntegrator::integrateFrame (our copy in
// soft_appearance_integrator.cu): blocks in view -> blocks with TSDF voxels in the truncation band ->
// allocate -> sphere-traced depth -> one thread per voxel. Two differences:
//  - the mask image is read at the nearest pixel, never interpolated (bits cannot be blended);
//    the YOLOE grid K puts pixel centres on integer coordinates (dora_yoloe.grid_intrinsics), so the
//    nearest pixel is floor(u + 0.5);
//  - the voxel update is the log-odds rule of MaskUpdateParams, weighted by the nvblox weighting function.
#include "hound_mapping/mask_map.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

#include <nvblox/core/unified_vector.h>
#include <nvblox/geometry/bounding_spheres.h>
#include <nvblox/gpu_hash/gpu_layer_view.h>
#include <nvblox/gpu_hash/internal/cuda/gpu_indexing.cuh>
#include <nvblox/gpu_hash/internal/cuda/impl/gpu_layer_view_impl.cuh>
#include <nvblox/integrators/internal/cuda/projective_integrators_common.cuh>
#include <nvblox/integrators/internal/integrators_common.h>
#include <nvblox/integrators/view_calculator.h>
#include <nvblox/interpolation/interpolation_2d.h>
#include <nvblox/rays/sphere_tracer.h>

namespace nvblox {
template class GPULayerView<hound_mapping::MaskBlock>;

// Same as initializeSoftBlocksKernel (soft_feature_map.cu): every voxel set to MaskVoxel().
namespace {
__global__ void initializeMaskBlocksKernel(hound_mapping::MaskBlock** block_ptrs, int num_blocks) {
  const int block_idx = blockIdx.x;
  if (block_idx < num_blocks) {
    block_ptrs[block_idx]->voxels[threadIdx.z][threadIdx.y][threadIdx.x] = hound_mapping::MaskVoxel();
  }
}
}  // namespace

template <>
void initializeBlocksAsync<hound_mapping::MaskBlock>(
    host_vector<hound_mapping::MaskBlock*>& blocks, const CudaStream& cuda_stream, MemoryType /*unused*/) {
  if (blocks.empty()) {
    return;
  }
  constexpr int k = hound_mapping::MaskBlock::kVoxelsPerSide;
  const dim3 threads_per_block = {k, k, k};
  initializeMaskBlocksKernel<<<static_cast<int>(blocks.size()), threads_per_block, 0, cuda_stream>>>(
      blocks.data(), static_cast<int>(blocks.size()));
}
}  // namespace nvblox

namespace hound_mapping {
namespace {

void checkCuda(cudaError_t err, const char* what) {
  if (err != cudaSuccess) {
    throw std::runtime_error(std::string("mask_map ") + what + ": " + cudaGetErrorString(err));
  }
}

float logitUnits(float p) { return kMaskLogOddsScale * std::log(p / (1.f - p)); }

/// The update rule in log-odds units (device copy, passed by value).
struct MaskRule {
  float hit = 0.f;   // > 0
  float miss = 0.f;  // < 0
  float lo = 0.f;    // clamp, integer valued
  float hi = 0.f;
  float truncation_distance_m = 0.2f;
  float max_weight = 1000.f;
  nvblox::WeightingFunction weighting{nvblox::WeightingFunctionType::kLinearWithMax};
};

/// Same checks as houndSoftCheckBlocksInTruncationBand (soft_appearance_integrator.cu): the block is allocated in
/// the TSDF and has at least one voxel with weight > 0 strictly inside the truncation band.
__global__ void maskBlocksInTruncationBand(const nvblox::Index3DDeviceHashMapType<nvblox::TsdfBlock> tsdf_hash,
                                           const nvblox::Index3D* block_indices, const float truncation_distance_m,
                                           bool* in_band) {
  __shared__ const nvblox::TsdfBlock* block;
  if (threadIdx.x == 0 && threadIdx.y == 0 && threadIdx.z == 0) {
    block = nvblox::getBlockPtr<nvblox::TsdfVoxel>(tsdf_hash, block_indices[blockIdx.x]);
    in_band[blockIdx.x] = false;
  }
  __syncthreads();
  if (block == nullptr) return;
  const nvblox::TsdfVoxel voxel = block->voxels[threadIdx.z][threadIdx.y][threadIdx.x];
  if (voxel.weight > 0.f && fabsf(voxel.distance) < truncation_distance_m) in_band[blockIdx.x] = true;
}

/// One thread per voxel (same geometry as nvblox's appearance integrateBlocksKernel).
__global__ void integrateMaskKernel(const nvblox::Index3D* block_indices, const nvblox::Camera camera,
                                    const uint64_t* bits, int rows, int cols, int channels,
                                    nvblox::DepthImageConstView depth_image, const nvblox::Transform T_C_L,
                                    float voxel_size, float block_size, float max_integration_distance,
                                    int depth_subsample_factor, MaskRule rule, MaskBlock** block_ptrs) {
  Eigen::Vector2f u_px;
  float voxel_depth_m;
  nvblox::Vector3f p_voxel_center_C;
  nvblox::Index3D block_idx, voxel_idx;
  nvblox::voxelAndBlockIndexFromCudaThreadIndex(block_indices, &block_idx, &voxel_idx);
  if (!nvblox::projectThreadVoxel(block_idx, voxel_idx, camera, T_C_L, block_size, max_integration_distance, &u_px,
                                  &voxel_depth_m, &p_voxel_center_C)) {
    return;
  }
  // Rendered surface depth along this pixel: occlusion test and truncation band, as nvblox.
  const Eigen::Vector2f u_px_depth = u_px / static_cast<float>(depth_subsample_factor);
  float surface_depth_m;
  if (!camera.interpolateDepthImage(depth_image, u_px_depth, p_voxel_center_C, voxel_size, &surface_depth_m)) return;
  if (!nvblox::interpolation::checkers::PixelIsValidDepth::check(surface_depth_m)) return;
  if (fabsf(surface_depth_m - voxel_depth_m) > rule.truncation_distance_m) return;

  const int col = static_cast<int>(floorf(u_px.x() + 0.5f));
  const int row = static_cast<int>(floorf(u_px.y() + 0.5f));
  if (col < 0 || row < 0 || col >= cols || row >= rows) return;
  const float w = rule.weighting(surface_depth_m, voxel_depth_m, rule.truncation_distance_m);
  if (!(w > 0.f)) return;

  const uint64_t m = bits[row * cols + col];
  MaskVoxel* v = &(block_ptrs[blockIdx.x]->voxels[threadIdx.z][threadIdx.y][threadIdx.x]);
  const float dh = rule.hit * w, dm = rule.miss * w;
  for (int c = 0; c < channels; ++c) {
    const float l = static_cast<float>(v->logodds[c]) + (((m >> c) & 1ull) ? dh : dm);
    v->logodds[c] = static_cast<int8_t>(fminf(fmaxf(rintf(l), rule.lo), rule.hi));
  }
  v->weight = fminf(v->weight + w, rule.max_weight);
}

// Under one hit at the longest range (linear_with_max: 1/12 at 12 m), or far surfaces could never build up weight.
constexpr float kForgetWeight = 0.02f;

/// One thread per voxel of a mask block; the TSDF block at the same index has the same voxels.
__global__ void decayMarkedKernel(const nvblox::Index3DDeviceHashMapType<nvblox::TsdfBlock> tsdf_hash,
                                  const nvblox::Index3D* block_indices, MaskBlock** block_ptrs, uint64_t prompts,
                                  int threshold, float factor, bool* any_marked) {
  __shared__ nvblox::TsdfBlock* block;
  if (threadIdx.x == 0 && threadIdx.y == 0 && threadIdx.z == 0) {
    block = nvblox::getBlockPtr<nvblox::TsdfVoxel>(tsdf_hash, block_indices[blockIdx.x]);
    any_marked[blockIdx.x] = false;
  }
  __syncthreads();
  MaskVoxel* v = &block_ptrs[blockIdx.x]->voxels[threadIdx.z][threadIdx.y][threadIdx.x];
  bool marked = false;
  for (uint64_t m = prompts; m != 0ull && !marked; m &= m - 1ull) marked = v->logodds[__ffsll(m) - 1] > threshold;
  if (!marked) return;
  any_marked[blockIdx.x] = true;
  if (block == nullptr) return;
  nvblox::TsdfVoxel* t = &block->voxels[threadIdx.z][threadIdx.y][threadIdx.x];
  if (!(t->weight > 0.f)) return;
  t->weight *= factor;
  if (t->weight >= kForgetWeight) return;
  *t = nvblox::TsdfVoxel();
  for (uint64_t m = prompts; m != 0ull; m &= m - 1ull) v->logodds[__ffsll(m) - 1] = 0;
}

/// Closest voxel with weight >= weight_min in the 3x3x3 neighbourhood of p (as closestSoftVoxel).
__device__ const MaskVoxel* closestMaskVoxel(nvblox::Index3DDeviceHashMapType<MaskBlock> hash, float block_size,
                                             float voxel_size, const nvblox::Vector3f& p, float weight_min) {
  // early out: no allocated block under the 3x3x3 neighbourhood (1-8 block lookups instead of 27 voxel lookups)
  const nvblox::Vector3f d(voxel_size, voxel_size, voxel_size);
  const nvblox::Index3D b0 = nvblox::getBlockIndexFromPositionInLayer(block_size, p - d);
  const nvblox::Index3D b1 = nvblox::getBlockIndexFromPositionInLayer(block_size, p + d);
  bool any = false;
  for (int bx = b0.x(); bx <= b1.x() && !any; ++bx)
    for (int by = b0.y(); by <= b1.y() && !any; ++by)
      for (int bz = b0.z(); bz <= b1.z() && !any; ++bz) any = hash.find(nvblox::Index3D(bx, by, bz)) != hash.end();
  if (!any) return nullptr;
  float best_d2 = 1e30f;
  const MaskVoxel* best = nullptr;
  for (int dx = -1; dx <= 1; ++dx) {
    for (int dy = -1; dy <= 1; ++dy) {
      for (int dz = -1; dz <= 1; ++dz) {
        const nvblox::Vector3f q = p + nvblox::Vector3f(dx * voxel_size, dy * voxel_size, dz * voxel_size);
        MaskVoxel* v = nullptr;
        if (!nvblox::getVoxelAtPosition<MaskVoxel>(hash, q, block_size, &v) || v == nullptr || v->weight < weight_min)
          continue;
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

/// Bits of (a + b) > threshold over 64 int8 channels, 4 at a time (saturating byte add and compare: exact
/// for any threshold in [-128, 127]; a or b may be null = 0). a and b must be 4-byte aligned.
__device__ __forceinline__ uint64_t packedBits(const int8_t* a, const int8_t* b, int channels, int threshold) {
  const int t = threshold < -128 ? -128 : (threshold > 127 ? 127 : threshold);
  const uint32_t thr4 = (static_cast<uint32_t>(t) & 0xffu) * 0x01010101u;
  const uint32_t* a4 = reinterpret_cast<const uint32_t*>(a);
  const uint32_t* b4 = reinterpret_cast<const uint32_t*>(b);
  uint64_t out = 0;
#pragma unroll
  for (int i = 0; i < kMaskChannels / 4; ++i) {
    const uint32_t s = __vaddss4(a4 ? a4[i] : 0u, b4 ? b4[i] : 0u);
    const uint32_t m = __vcmpgts4(s, thr4);  // 0xff per byte where s > threshold
    const uint32_t nib = ((m >> 7) & 1u) | ((m >> 14) & 2u) | ((m >> 21) & 4u) | ((m >> 28) & 8u);
    out |= static_cast<uint64_t>(nib) << (4 * i);
  }
  return channels >= 64 ? out : out & ((1ull << channels) - 1ull);
}

__device__ uint64_t voxelBits(const MaskVoxel& v, int channels, int threshold) {
  return packedBits(v.logodds, nullptr, channels, threshold);
}

__global__ void maskBevKernel(nvblox::Index3DDeviceHashMapType<MaskBlock> hash, float block_size, float voxel_size,
                              MaskBevParams p, int channels, int threshold, const float* elev,
                              const uint8_t* observed, uint64_t* floor_bits, uint64_t* column_bits, float* weight,
                              int8_t* floor_logodds) {
  const int ix = blockIdx.x * blockDim.x + threadIdx.x;
  const int iy = blockIdx.y * blockDim.y + threadIdx.y;
  if (ix >= p.width || iy >= p.height) return;
  const int cell = iy * p.width + ix;
  const int n = p.width * p.height;
  const float x = p.origin_x + (ix + 0.5f) * p.resolution;
  const float y = p.origin_y + (iy + 0.5f) * p.resolution;

  const MaskVoxel* fv = nullptr;
  if (observed[cell] != 0)
    fv = closestMaskVoxel(hash, block_size, voxel_size, nvblox::Vector3f(x, y, elev[cell]), p.weight_min);
  floor_bits[cell] = fv ? voxelBits(*fv, channels, threshold) : 0ull;
  weight[cell] = fv ? fv->weight : 0.f;
  if (floor_logodds != nullptr)
    for (int c = 0; c < channels; ++c) floor_logodds[c * n + cell] = fv ? fv->logodds[c] : int8_t(0);

  uint64_t col = 0;
  for (float z = p.z_min; z <= p.z_max; z += voxel_size) {
    MaskVoxel* v = nullptr;
    if (!nvblox::getVoxelAtPosition<MaskVoxel>(hash, nvblox::Vector3f(x, y, z), block_size, &v) || v == nullptr ||
        v->weight < p.weight_min)
      continue;
    col |= voxelBits(*v, channels, threshold);
  }
  column_bits[cell] = col;
}

/// One-word readout (see MaskReadout): floor bits, column OR and above-floor OR in one pass, then bit k of the
/// word = bit src[k] of the region region[k].
/// Bits of live log-odds (v may be null: 0) plus a prior palette row (row < 0: none): the sum, thresholded.
__device__ uint64_t fusedBits(const MaskVoxel* v, const int8_t* prior_row, int channels, int threshold) {
  return packedBits(v ? v->logodds : nullptr, prior_row, channels, threshold);
}

__global__ void maskBevWordKernel(nvblox::Index3DDeviceHashMapType<MaskBlock> hash, float block_size, float voxel_size,
                                  MaskBevParams p, int channels, int threshold, MaskReadout r, const float* elev,
                                  const uint8_t* observed, uint64_t* word, float* weight, PriorColumnsDev pc) {
  const int ix = blockIdx.x * blockDim.x + threadIdx.x;
  const int iy = blockIdx.y * blockDim.y + threadIdx.y;
  const bool inside = ix < p.width && iy < p.height;   // no early return: the block shares the palette table
  const int cell = inside ? iy * p.width + ix : 0;
  const float x = p.origin_x + (ix + 0.5f) * p.resolution;
  const float y = p.origin_y + (iy + 0.5f) * p.resolution;

  // prior column store: the cell's ranges (top first), in odom heights
  const bool use_prior = pc.enabled && pc.pal_lo_chan != nullptr;
  // prior-only bits of each palette row (heights with no live voxel), computed once per thread block
  constexpr int kMaxRows = 128;
  __shared__ uint64_t s_prior_bits[kMaxRows];
  const bool rows_cached = use_prior && pc.n_palette <= kMaxRows;
  if (rows_cached) {
    const int tid = threadIdx.y * blockDim.x + threadIdx.x;
    for (int r0 = tid; r0 < pc.n_palette; r0 += blockDim.x * blockDim.y)
      s_prior_bits[r0] = fusedBits(nullptr, pc.pal_lo_chan + static_cast<size_t>(r0) * 64, channels, threshold);
  }
  __syncthreads();
  if (!inside) return;
  const int pcell = use_prior ? priorColumnCell(pc, x, y) : -1;
  pc.tz = priorTz(pc, x, y);
  const uint32_t ks = pcell >= 0 ? pc.start[pcell] : 0u, ke = pcell >= 0 ? pc.start[pcell + 1] : 0u;
  auto row_of = [&](uint32_t k) { return pc.pal_lo_chan + static_cast<size_t>(pc.pal[k]) * 64; };

  const bool has_floor = observed[cell] != 0;
  const MaskVoxel* fv = nullptr;
  if (has_floor) fv = closestMaskVoxel(hash, block_size, voxel_size, nvblox::Vector3f(x, y, elev[cell]), p.weight_min);
  // floor: live floor voxel + the prior range whose top is the floor (nearest top within semantic_z_tol)
  int floor_k = -1;
  if (has_floor && pcell >= 0) {
    float best = pc.semantic_z_tol;
    for (uint32_t k = ks; k < ke; ++k) {
      const float d = fabsf(pc.z_hi[k] + pc.tz - elev[cell]);
      if (d <= best) {
        best = d;
        floor_k = static_cast<int>(k);
      }
    }
  }
  uint64_t fb = 0ull;
  if (floor_k >= 0 && !fv && rows_cached) fb = s_prior_bits[pc.pal[floor_k]];
  else if (fv || floor_k >= 0) fb = fusedBits(fv, floor_k >= 0 ? row_of(floor_k) : nullptr, channels, threshold);
  weight[cell] = fv ? fv->weight : 0.f;

  // no floor -> nothing is "above" (the whole column would turn every unobserved cell into an overhang)
  const float z_above = has_floor ? elev[cell] + r.above_margin_m : INFINITY;
  uint64_t col = 0, above = 0;
  int k = static_cast<int>(ke) - 1;          // prior range covering z: walk the ranges bottom-up as z rises
  float k_lo = INFINITY, k_hi = -INFINITY;    // bounds of range k (odom), kept in registers
  int k_row = -1;
  auto load_k = [&]() {
    if (k >= static_cast<int>(ks)) {
      k_lo = pc.z_lo[k] + pc.tz;
      k_hi = pc.z_hi[k] + pc.tz;
      k_row = pc.pal[k];
    } else {
      k_lo = INFINITY;
      k_hi = INFINITY;
    }
  };
  if (pcell >= 0) load_k();
  for (float z = p.z_min; z <= p.z_max; z += voxel_size) {
    const int8_t* prow = nullptr;
    int prow_i = -1;
    if (pcell >= 0) {
      while (k >= static_cast<int>(ks) && k_hi < z) {
        --k;
        load_k();
      }
      if (k_lo <= z) {
        prow_i = k_row;
        prow = pc.pal_lo_chan + static_cast<size_t>(k_row) * 64;
      }
    }
    MaskVoxel* v = nullptr;
    const bool live = nvblox::getVoxelAtPosition<MaskVoxel>(hash, nvblox::Vector3f(x, y, z), block_size, &v) &&
                      v != nullptr && v->weight >= p.weight_min;
    if (!live && !prow) continue;
    uint64_t b;
    if (!prow) b = voxelBits(*v, channels, threshold);
    else if (!live && rows_cached) b = s_prior_bits[prow_i];
    else b = fusedBits(live ? v : nullptr, prow, channels, threshold);
    col |= b;
    if (z > z_above) above |= b;
  }
  const uint64_t by_region[3] = {fb, col, above};
  uint64_t w = 0;
  for (int k = 0; k < r.n; ++k) {
    const int c = r.src[k];
    if (c >= 0 && ((by_region[r.region[k]] >> c) & 1ull)) w |= (1ull << k);
  }
  word[cell] = w;
}

}  // namespace

struct MaskMap::Impl {
  explicit Impl(float voxel_size_m)
      : stream(std::make_shared<nvblox::CudaStreamOwning>()),
        layer(voxel_size_m, nvblox::MemoryType::kDevice),
        view_calculator(stream),
        sphere_tracer(stream),
        depth(nvblox::MemoryType::kDevice) {}
  std::shared_ptr<nvblox::CudaStream> stream;
  MaskLayer layer;
  nvblox::ViewCalculator view_calculator;
  nvblox::SphereTracer sphere_tracer;
  nvblox::DepthImage depth;
  IntegratorSettings settings;
  MaskUpdateParams update;
  MaskRule rule;
  int threshold = 0;  // log-odds units
  uint64_t decay_prompts = 0;
  nvblox::Index3DSet decay_blocks;  // blocks that may hold a voxel marked with a decay prompt
  // integration buffers
  nvblox::host_vector<nvblox::Index3D> idx_host;
  nvblox::device_vector<nvblox::Index3D> idx_device;
  nvblox::host_vector<bool> band_host;
  nvblox::device_vector<bool> band_device;
  nvblox::host_vector<MaskBlock*> ptrs_host;
  nvblox::device_vector<MaskBlock*> ptrs_device;
  uint64_t* bits_d = nullptr;
  size_t bits_cap = 0;
  // BEV scratch (device), grown on demand
  float* elev_d = nullptr;
  uint8_t* obs_d = nullptr;
  uint64_t* bits_out_d = nullptr;  // floor [n], column [n]
  float* weight_d = nullptr;
  int8_t* lo_d = nullptr;          // [kMaskChannels * n]
  int cells = 0;

  std::vector<nvblox::Index3D> blocksInBand(const std::vector<nvblox::Index3D>& in, const nvblox::TsdfLayer& tsdf,
                                            float truncation_distance_m) {
    if (in.empty()) return {};
    const size_t n = in.size();
    idx_host.copyFromAsync(in, *stream);
    idx_device.copyFromAsync(idx_host, *stream);
    band_device.resizeAsync(n, *stream);
    const auto tsdf_hash = tsdf.getGpuLayerView(*stream).getHash().impl_;
    constexpr int k = nvblox::VoxelBlock<bool>::kVoxelsPerSide;
    maskBlocksInTruncationBand<<<static_cast<int>(n), dim3(k, k, k), 0, *stream>>>(tsdf_hash, idx_device.data(),
                                                                                  truncation_distance_m,
                                                                                  band_device.data());
    checkCuda(cudaPeekAtLastError(), "maskBlocksInTruncationBand");
    band_host.copyFromAsync(band_device, *stream);
    stream->synchronize();
    std::vector<nvblox::Index3D> out;
    out.reserve(n);
    for (size_t i = 0; i < n; ++i)
      if (band_host[i]) out.push_back(in[i]);
    return out;
  }
};

MaskMap::MaskMap(float voxel_size_m) : impl_(std::make_unique<Impl>(voxel_size_m)) {
  applySettings(IntegratorSettings{});
  setUpdate(MaskUpdateParams{});
}

MaskMap::~MaskMap() {
  cudaFree(impl_->bits_d);
  cudaFree(impl_->elev_d);
  cudaFree(impl_->obs_d);
  cudaFree(impl_->bits_out_d);
  cudaFree(impl_->weight_d);
  cudaFree(impl_->lo_d);
}

void MaskMap::applySettings(const IntegratorSettings& s) {
  impl_->settings = s;
  impl_->sphere_tracer.maximum_ray_length_m(s.sphere_tracer_max_ray_length_m);
  impl_->view_calculator.raycast_subsampling_factor(static_cast<unsigned int>(std::max(1, s.ray_subsampling_factor)));
}

void MaskMap::setUpdate(const MaskUpdateParams& u) {
  const auto bad = [](float p) { return !(p > 0.f && p < 1.f); };
  if (bad(u.prob_hit) || bad(u.prob_miss) || bad(u.prob_min) || bad(u.prob_max) || bad(u.prob_threshold) ||
      !(u.prob_hit > 0.5f) || !(u.prob_miss < 0.5f) || !(u.prob_min < u.prob_threshold) ||
      !(u.prob_threshold < u.prob_max))
    throw std::invalid_argument("mask update: need 0 < prob_min < prob_threshold < prob_max < 1, prob_miss < 0.5 < prob_hit");
  impl_->update = u;
  MaskRule& r = impl_->rule;
  r.hit = logitUnits(u.prob_hit);
  r.miss = logitUnits(u.prob_miss);
  r.lo = std::fmax(-127.f, std::round(logitUnits(u.prob_min)));
  r.hi = std::fmin(127.f, std::round(logitUnits(u.prob_max)));
  r.max_weight = u.max_weight;
  r.weighting = nvblox::WeightingFunction(u.weighting);
  impl_->threshold = static_cast<int>(std::floor(logitUnits(u.prob_threshold)));  // bit = logodds > threshold
}

const MaskUpdateParams& MaskMap::update() const { return impl_->update; }

void MaskMap::integrate(const uint64_t* bits_host, int rows, int cols, int channels, const nvblox::Transform& T_L_C,
                        const nvblox::Camera& camera, const nvblox::TsdfLayer& tsdf) {
  Impl& m = *impl_;
  if (rows <= 0 || cols <= 0 || channels <= 0) return;
  channels = std::min(channels, kMaskChannels);
  const IntegratorSettings& s = m.settings;
  const float truncation_distance_m = s.truncation_distance_vox * tsdf.voxel_size();
  const float max_dist = s.color_max_integration_distance_m;

  std::vector<nvblox::Index3D> blocks =
      m.view_calculator.getBlocksInImageViewProjection(T_L_C, camera, m.layer.block_size(), max_dist + truncation_distance_m);
  blocks = m.blocksInBand(blocks, tsdf, truncation_distance_m);
  if (blocks.empty()) return;
  nvblox::allocateBlocksWhereRequired(blocks, &m.layer, *m.stream);

  const int sub = std::max(1, s.sphere_tracing_ray_subsampling_factor);
  m.sphere_tracer.renderImageOnGPU(camera, T_L_C, tsdf, truncation_distance_m, &m.depth, nvblox::MemoryType::kDevice, sub);

  nvblox::transferBlockPointersToDeviceAsync<MaskBlock>(blocks, &m.layer, &m.ptrs_host, &m.ptrs_device, *m.stream);
  nvblox::transferBlockIndicesToDeviceAsync(blocks, &m.idx_host, &m.idx_device, *m.stream);

  const size_t npx = static_cast<size_t>(rows) * cols;
  if (npx > m.bits_cap) {
    cudaFree(m.bits_d);
    checkCuda(cudaMalloc(&m.bits_d, npx * sizeof(uint64_t)), "malloc bits");
    m.bits_cap = npx;
  }
  checkCuda(cudaMemcpyAsync(m.bits_d, bits_host, npx * sizeof(uint64_t), cudaMemcpyHostToDevice, *m.stream), "H2D bits");

  MaskRule rule = m.rule;
  rule.truncation_distance_m = truncation_distance_m;
  const nvblox::DepthImageConstView depth_view(m.depth);
  const int depth_subsample = rows / m.depth.rows();
  constexpr int k = MaskBlock::kVoxelsPerSide;
  integrateMaskKernel<<<static_cast<int>(blocks.size()), dim3(k, k, k), 0, *m.stream>>>(
      m.idx_device.data(), camera, m.bits_d, rows, cols, channels, depth_view, T_L_C.inverse(), m.layer.voxel_size(),
      m.layer.block_size(), max_dist, depth_subsample, rule, m.ptrs_device.data());
  checkCuda(cudaPeekAtLastError(), "integrateMaskKernel");
  m.stream->synchronize();
  if (std::any_of(bits_host, bits_host + npx, [&](uint64_t b) { return (b & m.decay_prompts) != 0; }))
    m.decay_blocks.insert(blocks.begin(), blocks.end());
}

void MaskMap::setDecayPrompts(uint64_t prompts) {
  impl_->decay_prompts = prompts;
  impl_->decay_blocks.clear();
}

void MaskMap::decayMarked(float factor, nvblox::TsdfLayer* tsdf) {
  Impl& m = *impl_;
  std::vector<nvblox::Index3D> blocks;
  for (const auto& b : m.decay_blocks)
    if (m.layer.isBlockAllocated(b)) blocks.push_back(b);  // the radius clear may have dropped it
  m.decay_blocks.clear();
  if (blocks.empty()) return;
  nvblox::transferBlockPointersToDeviceAsync<MaskBlock>(blocks, &m.layer, &m.ptrs_host, &m.ptrs_device, *m.stream);
  nvblox::transferBlockIndicesToDeviceAsync(blocks, &m.idx_host, &m.idx_device, *m.stream);
  m.band_device.resizeAsync(blocks.size(), *m.stream);
  constexpr int k = MaskBlock::kVoxelsPerSide;
  decayMarkedKernel<<<static_cast<int>(blocks.size()), dim3(k, k, k), 0, *m.stream>>>(
      tsdf->getGpuLayerView(*m.stream).getHash().impl_, m.idx_device.data(), m.ptrs_device.data(),
      m.decay_prompts, m.threshold, factor, m.band_device.data());
  checkCuda(cudaPeekAtLastError(), "decayMarkedKernel");
  m.band_host.copyFromAsync(m.band_device, *m.stream);
  m.stream->synchronize();
  for (size_t i = 0; i < blocks.size(); ++i)
    if (m.band_host[i]) m.decay_blocks.insert(blocks[i]);
}

void MaskMap::clearOutsideRadius(const nvblox::Vector3f& center_L, float radius_m) {
  if (radius_m <= 0.f) return;
  const auto idx = nvblox::getBlocksOutsideRadius(impl_->layer.getAllBlockIndices(), impl_->layer.block_size(), center_L, radius_m);
  impl_->layer.clearBlocksAsync(idx, *impl_->stream);
  impl_->stream->synchronize();
}

void MaskMap::clear() { impl_->layer.clear(); }

const MaskLayer& MaskMap::layer() const { return impl_->layer; }

void MaskMap::toBev(const MaskBevParams& p, int channels, const float* elev, const uint8_t* observed,
                    uint64_t* floor_bits, uint64_t* column_bits, float* weight, int8_t* floor_logodds) {
  const int n = p.width * p.height;
  if (n <= 0) return;
  channels = std::max(0, std::min(channels, kMaskChannels));
  Impl& m = *impl_;
  if (n > m.cells) {
    cudaFree(m.elev_d);
    cudaFree(m.obs_d);
    cudaFree(m.bits_out_d);
    cudaFree(m.weight_d);
    cudaFree(m.lo_d);
    checkCuda(cudaMalloc(&m.elev_d, n * sizeof(float)), "malloc elev");
    checkCuda(cudaMalloc(&m.obs_d, n * sizeof(uint8_t)), "malloc obs");
    checkCuda(cudaMalloc(&m.bits_out_d, 2 * static_cast<size_t>(n) * sizeof(uint64_t)), "malloc bits");
    checkCuda(cudaMalloc(&m.weight_d, n * sizeof(float)), "malloc weight");
    checkCuda(cudaMalloc(&m.lo_d, static_cast<size_t>(n) * kMaskChannels), "malloc logodds");
    m.cells = n;
  }
  cudaStream_t s = *m.stream;
  checkCuda(cudaMemcpyAsync(m.elev_d, elev, n * sizeof(float), cudaMemcpyHostToDevice, s), "H2D elev");
  checkCuda(cudaMemcpyAsync(m.obs_d, observed, n * sizeof(uint8_t), cudaMemcpyHostToDevice, s), "H2D obs");
  const auto hash = m.layer.getGpuLayerView(*m.stream).getHash().impl_;
  const dim3 t(16, 16);
  const dim3 b((p.width + t.x - 1) / t.x, (p.height + t.y - 1) / t.y);
  maskBevKernel<<<b, t, 0, s>>>(hash, m.layer.block_size(), m.layer.voxel_size(), p, channels, m.threshold, m.elev_d,
                                m.obs_d, m.bits_out_d, m.bits_out_d + n, m.weight_d,
                                floor_logodds != nullptr ? m.lo_d : nullptr);
  checkCuda(cudaGetLastError(), "maskBevKernel");
  checkCuda(cudaMemcpyAsync(floor_bits, m.bits_out_d, n * sizeof(uint64_t), cudaMemcpyDeviceToHost, s), "D2H floor");
  checkCuda(cudaMemcpyAsync(column_bits, m.bits_out_d + n, n * sizeof(uint64_t), cudaMemcpyDeviceToHost, s), "D2H column");
  checkCuda(cudaMemcpyAsync(weight, m.weight_d, n * sizeof(float), cudaMemcpyDeviceToHost, s), "D2H weight");
  if (floor_logodds != nullptr && channels > 0)
    checkCuda(cudaMemcpyAsync(floor_logodds, m.lo_d, static_cast<size_t>(channels) * n, cudaMemcpyDeviceToHost, s),
              "D2H logodds");
  m.stream->synchronize();
}

void MaskMap::toBevWord(const MaskBevParams& p, int channels, const MaskReadout& r, const float* elev,
                        const uint8_t* observed, uint64_t* word, float* weight, const PriorColumnsGpu* prior) {
  const int n = p.width * p.height;
  if (n <= 0) return;
  channels = std::max(0, std::min(channels, kMaskChannels));
  for (int k = 0; k < r.n; ++k)
    if (r.region[k] > static_cast<uint8_t>(MaskRegion::kAbove) || r.src[k] >= channels)
      throw std::invalid_argument("mask readout: bit " + std::to_string(k) + " has a bad region or source");
  Impl& m = *impl_;
  if (n > m.cells) {
    cudaFree(m.elev_d);
    cudaFree(m.obs_d);
    cudaFree(m.bits_out_d);
    cudaFree(m.weight_d);
    cudaFree(m.lo_d);
    checkCuda(cudaMalloc(&m.elev_d, n * sizeof(float)), "malloc elev");
    checkCuda(cudaMalloc(&m.obs_d, n * sizeof(uint8_t)), "malloc obs");
    checkCuda(cudaMalloc(&m.bits_out_d, 2 * static_cast<size_t>(n) * sizeof(uint64_t)), "malloc bits");
    checkCuda(cudaMalloc(&m.weight_d, n * sizeof(float)), "malloc weight");
    checkCuda(cudaMalloc(&m.lo_d, static_cast<size_t>(n) * kMaskChannels), "malloc logodds");
    m.cells = n;
  }
  cudaStream_t s = *m.stream;
  checkCuda(cudaMemcpyAsync(m.elev_d, elev, n * sizeof(float), cudaMemcpyHostToDevice, s), "H2D elev");
  checkCuda(cudaMemcpyAsync(m.obs_d, observed, n * sizeof(uint8_t), cudaMemcpyHostToDevice, s), "H2D obs");
  const auto hash = m.layer.getGpuLayerView(*m.stream).getHash().impl_;
  const dim3 t(16, 16);
  const dim3 b((p.width + t.x - 1) / t.x, (p.height + t.y - 1) / t.y);
  maskBevWordKernel<<<b, t, 0, s>>>(hash, m.layer.block_size(), m.layer.voxel_size(), p, channels, m.threshold, r,
                                    m.elev_d, m.obs_d, m.bits_out_d, m.weight_d,
                                    prior && prior->enabled() ? prior->dev() : PriorColumnsDev{});
  checkCuda(cudaGetLastError(), "maskBevWordKernel");
  checkCuda(cudaMemcpyAsync(word, m.bits_out_d, n * sizeof(uint64_t), cudaMemcpyDeviceToHost, s), "D2H word");
  checkCuda(cudaMemcpyAsync(weight, m.weight_d, n * sizeof(float), cudaMemcpyDeviceToHost, s), "D2H weight");
  m.stream->synchronize();
}

}  // namespace hound_mapping
