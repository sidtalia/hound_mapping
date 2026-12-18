// Pre-run check of the soft feature layer (no ROS, no dora, synthetic scene).
//  1. Same frames into SoftFeatureMap (8 channels, our copy of the integrator) and into
//     nvblox's own ProjectiveFeatureIntegrator (128 channels, first 8 filled): every voxel
//     must have the same weight and the same first 8 channels, bit for bit, and channels 8.. = 0.
//  2. Constant soft maps on a ground plane: the BEV floor and column max must give back the constants.
// Prints SOFT_FEATURE_CHECK_OK or exits 1.
#include <cuda_fp16.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include <nvblox/integrators/projective_appearance_integrator.h>

#include "hound_mapping/elevation_cost.hpp"
#include "hound_mapping/mapper_core.hpp"
#include "hound_mapping/soft_feature_map.hpp"

using namespace hound_mapping;

namespace {

constexpr float kVoxel = 0.05f;
// Bag camera_front color intrinsics (640x360) and the 4x smaller grid.
const nvblox::Camera kDepthCam(316.0f, 315.2f, 317.5f, 187.5f, 640, 360);
const nvblox::Camera kGridCam(316.0f / 4, 315.2f / 4, (317.5f - 1.5f) / 4, (187.5f - 1.5f) / 4, 160, 90);

/// Camera looking straight down from height h at (x, 0): ground plane z = 0 in the layer.
nvblox::Transform downCam(float x, float h) {
  nvblox::Transform T = nvblox::Transform::Identity();
  T.linear() = Eigen::Vector3f(1.f, -1.f, -1.f).asDiagonal();
  T.translation() = Eigen::Vector3f(x, 0.f, h);
  return T;
}

void integrateGround(MapperCore* core, const nvblox::Transform& T, float h) {
  nvblox::DepthImage depth(360, 640, nvblox::MemoryType::kHost);
  for (int r = 0; r < 360; ++r)
    for (int c = 0; c < 640; ++c) depth(r, c) = h;
  core->integrateDepth(depth, T, kDepthCam);
}

int fails = 0;
void expect(bool ok, const char* what) {
  if (!ok) {
    std::printf("FAIL: %s\n", what);
    ++fails;
  }
}

}  // namespace

int main(int argc, char** argv) {
  MapperConfig mc;
  mc.voxel_size_m = kVoxel;
  MapperCore core(mc);
  const nvblox::Transform T0 = downCam(0.f, 2.f), T1 = downCam(0.3f, 2.f);
  integrateGround(&core, T0, 2.f);
  integrateGround(&core, T1, 2.f);
  const nvblox::TsdfLayer& tsdf = core.mapper().tsdf_layer();

  // ---- 1. soft layer vs nvblox FeatureLayer, random features, two frames
  IntegratorSettings s;  // defaults, same for both integrators
  s.sphere_tracing_ray_subsampling_factor = 1;  // 90 rows: nvblox needs rows % factor == 0
  SoftFeatureMap soft(kVoxel);
  soft.applySettings(s);
  auto stock_stream = std::make_shared<nvblox::CudaStreamOwning>();
  nvblox::ProjectiveFeatureIntegrator stock(stock_stream);
  stock.max_integration_distance_m(s.color_max_integration_distance_m);
  stock.truncation_distance_vox(s.truncation_distance_vox);
  stock.max_weight(s.max_weight);
  stock.weighting_function_type(s.weighting_function_type);
  stock.measurement_weight(s.measurement_weight);
  stock.sphere_tracing_ray_subsampling_factor(s.sphere_tracing_ray_subsampling_factor);
  stock.sphere_tracer().maximum_ray_length_m(s.sphere_tracer_max_ray_length_m);
  stock.view_calculator().raycast_subsampling_factor(s.ray_subsampling_factor);
  nvblox::FeatureLayer stock_layer(kVoxel, nvblox::MemoryType::kDevice);

  std::mt19937 rng(7);
  std::uniform_real_distribution<float> U(0.f, 1.f);
  for (const auto& T : {T0, T1}) {
    SoftImage si(90, 160, nvblox::MemoryType::kHost);
    nvblox::FeatureImage fi(90, 160, nvblox::MemoryType::kHost);
    for (int r = 0; r < 90; ++r) {
      for (int c = 0; c < 160; ++c) {
        for (int k = 0; k < 128; ++k) fi(r, c)[k] = __float2half(0.f);
        for (int k = 0; k < kSoftChannels; ++k) {
          const __half v = __float2half(U(rng));
          si(r, c)[k] = v;
          fi(r, c)[k] = v;
        }
      }
    }
    SoftImage si_d(nvblox::MemoryType::kDevice);
    si_d.copyFrom(si);
    nvblox::FeatureImage fi_d(nvblox::MemoryType::kDevice);
    fi_d.copyFrom(fi);
    soft.integrate(si_d, T, kGridCam, tsdf);
    stock.integrateFrame(nvblox::MaskedFeatureImageConstView(fi_d, nvblox::kMaskActiveEverywhere), T, kGridCam, tsdf,
                         &stock_layer);
    stock_stream->synchronize();
  }

  SoftLayer soft_h(kVoxel, nvblox::MemoryType::kHost);
  soft_h.copyFrom(soft.layer());
  nvblox::FeatureLayer stock_h(kVoxel, nvblox::MemoryType::kHost);
  stock_h.copyFrom(stock_layer);
  size_t n_vox = 0, n_weighted = 0, n_mismatch = 0, n_tail = 0;
  expect(soft_h.numAllocatedBlocks() == stock_h.numAllocatedBlocks(), "same number of allocated blocks");
  for (const nvblox::Index3D& bi : stock_h.getAllBlockIndices()) {
    const auto* sb = soft_h.getBlockAtIndex(bi).get();
    const auto* fb = stock_h.getBlockAtIndex(bi).get();
    if (sb == nullptr) {
      ++n_mismatch;
      continue;
    }
    for (int i = 0; i < nvblox::FeatureBlock::kNumVoxels; ++i) {
      const auto& sv = (&sb->voxels[0][0][0])[i];
      const auto& fv = (&fb->voxels[0][0][0])[i];
      ++n_vox;
      if (__half2float(fv.weight) > 0.f) ++n_weighted;
      bool same = std::memcmp(&sv.weight, &fv.weight, sizeof(__half)) == 0;
      for (int k = 0; k < kSoftChannels; ++k) {
        const __half a = sv.feature[k], b = fv.feature[k];
        same = same && std::memcmp(&a, &b, sizeof(__half)) == 0;
      }
      if (!same) ++n_mismatch;
      for (int k = kSoftChannels; k < 128; ++k)
        if (__half2float(fv.feature[k]) != 0.f) ++n_tail;
    }
  }
  std::printf("compare: blocks soft %zu stock %zu, voxels %zu, weighted %zu, mismatched %zu, stock tail nonzero %zu\n",
              soft_h.numAllocatedBlocks(), stock_h.numAllocatedBlocks(), n_vox, n_weighted, n_mismatch, n_tail);
  expect(n_weighted > 1000, "integration painted voxels");
  expect(n_mismatch == 0, "soft layer equals nvblox FeatureLayer (first 8 channels and weight)");
  expect(n_tail == 0, "nvblox channels 8..127 stay zero");

  // Optional: dump toBev of the random-feature layer for windows off the voxel grid (z limits cut the
  // truncation band), to compare two builds byte for byte:  soft_feature_check DUMP_FILE
  if (argc > 1) {
    std::FILE* f = std::fopen(argv[1], "wb");
    expect(f != nullptr, "open dump file");
    const float windows[][4] = {{-1.013f, -0.987f, -0.083f, 0.061f}, {-0.975f, -1.0f, -0.25f, 0.25f},
                                {-1.0f, -1.0f, -0.5f, 0.5f}, {-0.9871f, -1.0129f, 0.012f, 0.137f}};
    for (const auto& wnd : windows) {
      SoftBevParams q;
      q.origin_x = wnd[0];
      q.origin_y = wnd[1];
      q.resolution = kVoxel;
      q.width = 44;
      q.height = 38;
      q.z_min = wnd[2];
      q.z_max = wnd[3];
      const int m = q.width * q.height;
      std::vector<float> e(m, 0.f);
      std::vector<uint8_t> o(m, 255);
      std::vector<uint16_t> fl(m * kSoftChannels), cm(m * kSoftChannels), w(m);
      soft.toBev(q, e.data(), o.data(), fl.data(), cm.data(), w.data());
      std::fwrite(fl.data(), 2, fl.size(), f);
      std::fwrite(cm.data(), 2, cm.size(), f);
      std::fwrite(w.data(), 2, w.size(), f);
    }
    // TSDF BEV of the same scene with an empty color layer (the "color off" path), windows off the grid
    hound_mapping::ElevationCostConfig ec;
    ec.window_radius_m = 1.2f;
    ec.elev_z_min_rel = -0.3f;
    ec.elev_z_max_rel = 0.4f;
    hound_mapping::ElevationCostExtractor ex(ec);
    expect(core.mapper().color_layer().numBlocks() == 0, "color layer is empty in this scene");
    for (const auto& c : {nvblox::Vector3f(0.013f, -0.021f, 0.f), nvblox::Vector3f(0.2f, 0.1f, 0.031f)}) {
      const auto bev = ex.extractBev(tsdf, core.mapper().color_layer(), c, c.z());
      for (const cv::Mat* m : {&bev.elevation, &bev.observed, &bev.cost, &bev.luminance})
        std::fwrite(m->data, 1, m->total() * m->elemSize(), f);
    }
    std::fclose(f);
    std::printf("dump: %s\n", argv[1]);
  }

  // ---- 2. constant features on the ground plane -> BEV floor and column max
  SoftFeatureMap flat(kVoxel);
  flat.applySettings(s);
  const float want[kSoftChannels] = {0.25f, 0.f, 0.f, 0.75f, 0.f, 0.f, 0.f, 1.f};
  for (const auto& T : {T0, T1}) {
    SoftImage si(90, 160, nvblox::MemoryType::kHost);
    for (int r = 0; r < 90; ++r)
      for (int c = 0; c < 160; ++c)
        for (int k = 0; k < kSoftChannels; ++k) si(r, c)[k] = __float2half(want[k]);
    SoftImage si_d(nvblox::MemoryType::kDevice);
    si_d.copyFrom(si);
    flat.integrate(si_d, T, kGridCam, tsdf);
  }
  SoftBevParams p;
  p.origin_x = -1.f;
  p.origin_y = -1.f;
  p.resolution = kVoxel;
  p.width = 40;
  p.height = 40;
  p.z_min = -0.5f;
  p.z_max = 0.5f;
  const int n = p.width * p.height;
  std::vector<float> elev(n, 0.f);
  std::vector<uint8_t> obs(n, 255);
  std::vector<uint16_t> floor(n * kSoftChannels), colmax(n * kSoftChannels), weight(n);
  flat.toBev(p, elev.data(), obs.data(), floor.data(), colmax.data(), weight.data());
  auto h2f = [](uint16_t b) {
    __half h;
    std::memcpy(&h, &b, 2);
    return __half2float(h);
  };
  int n_floor = 0, n_bad = 0;
  for (int i = 0; i < n; ++i) {
    if (h2f(weight[i]) <= 0.f) continue;
    ++n_floor;
    for (int k = 0; k < kSoftChannels; ++k) {
      if (std::fabs(h2f(floor[k * n + i]) - want[k]) > 1e-3f) ++n_bad;
      if (std::fabs(h2f(colmax[k * n + i]) - want[k]) > 1e-3f) ++n_bad;
    }
  }
  std::printf("bev: %d of %d cells with a floor feature, %d channel values off by > 1e-3\n", n_floor, n, n_bad);
  expect(n_floor > n / 2, "most cells under the cameras have a floor feature");
  expect(n_bad == 0, "floor and column max give back the constant features");

  // ---- 3. clear
  flat.clearOutsideRadius(Eigen::Vector3f(0.f, 0.f, 0.f), 0.1f);
  const size_t after_radius = flat.layer().numBlocks();
  flat.clear();
  std::printf("clear: blocks after radius clear %zu, after clear %zu\n", after_radius,
              flat.layer().numBlocks());
  expect(flat.layer().numBlocks() == 0, "clear() drops all blocks");

  if (fails) return 1;
  std::printf("SOFT_FEATURE_CHECK_OK\n");
  return 0;
}
