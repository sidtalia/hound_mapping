// Pre-run check for lidarFootprintDepthImage (cuda/lidar_footprint_image.cu).
//  1. Real-hit pixels equal nvblox's own depthImageFromPointcloudGPU (same projection, nearest depth per pixel),
//     and every pixel nvblox fills is filled here too.
//  2. Every other pixel equals a brute-force CPU version of the rule: among points whose voxel footprint covers
//     the pixel, the angularly closest ray wins, then the nearest depth; empty if none.
// Points: random directions and ranges 0.3-20 m, plus pairs in the same pixel and a near/far edge.
// usage: lidar_footprint_check [W=1258 H=206]   prints LIDAR_FOOTPRINT_CHECK_OK on success
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#include "hound_mapping/lidar_footprint_image.hpp"

#include <nvblox/sensors/pointcloud_to_depth_conversion.h>  // after pointcloud.h: it does not include it

using nvblox::Vector3f;

int main(int argc, char** argv) {
  const int W = argc > 2 ? std::atoi(argv[1]) : 1258, H = argc > 2 ? std::atoi(argv[2]) : 206;
  const float vox = 0.05f, below = 7.f * M_PI / 180.f, above = 52.f * M_PI / 180.f;
  nvblox::Lidar lidar(W, H, 0.3f, below, above);
  std::mt19937 rng(7);
  std::uniform_real_distribution<float> U(0.f, 1.f);
  std::vector<Vector3f> pts;
  auto dir = [&](float az, float el) { return Vector3f(std::cos(el) * std::cos(az), std::cos(el) * std::sin(az), std::sin(el)); };
  for (int i = 0; i < 4000; ++i) {
    const float az = (U(rng) * 2.f - 1.f) * M_PI, el = -below + U(rng) * (below + above), r = 0.3f + U(rng) * U(rng) * 20.f;
    pts.push_back(r * dir(az, el));
    if (i % 10 == 0) pts.push_back((r + 0.3f) * dir(az + 1e-5f, el));  // same pixel, farther
  }
  for (int i = 0; i < 50; ++i) {  // edge: near point next to far points
    const float az = 0.3f + 0.002f * i, el = 0.1f;
    pts.push_back(1.0f * dir(az, el));
    pts.push_back(8.0f * dir(az + 0.004f, el));
  }
  for (float az : {-3.1415f, 3.1415f}) pts.push_back(1.0f * dir(az, 0.2f));  // footprint across the azimuth wrap

  nvblox::CudaStreamOwning stream;
  nvblox::Pointcloud cloud(nvblox::MemoryType::kDevice);
  cloud.copyPointsFromAsync(pts, stream);
  nvblox::DepthImage ours(nvblox::MemoryType::kDevice), ref(nvblox::MemoryType::kDevice);
  nvblox::device_vector<unsigned long long> keys;
  hound_mapping::lidarFootprintDepthImage(cloud, lidar, vox, &ours, &keys, stream);
  nvblox::depthImageFromPointcloudGPU(cloud, nvblox::Transform::Identity(), lidar, false, std::nullopt, std::nullopt, &ref, stream);
  stream.synchronize();
  std::vector<float> o(W * H), rf(W * H);
  cudaMemcpy(o.data(), ours.dataPtr(), sizeof(float) * W * H, cudaMemcpyDeviceToHost);
  cudaMemcpy(rf.data(), ref.dataPtr(), sizeof(float) * W * H, cudaMemcpyDeviceToHost);

  // CPU brute force, same formulas as the kernel (double for angles is not used: keep float like the GPU)
  const float el_rpp = (below + above) / (H - 1), az_rpp = 2.f * M_PI / W;
  const float start_polar = lidar.start_polar_angle_rad(), start_az = -M_PI - az_rpp / 2.f;
  std::vector<int> owner(W * H, 0);  // 1 = some point's own pixel
  std::vector<unsigned long long> best(W * H, ~0ull);
  for (const Vector3f& p : pts) {
    const float r = p.norm();
    if (r < 0.3f) continue;
    const float polar = std::acos(p.z() / r), vf = (polar - start_polar) / el_rpp;
    float uf = (std::atan2(p.y(), p.x()) - start_az) / az_rpp;
    if (uf >= W) uf -= W;
    if (vf < 0.f || vf >= H) continue;
    const int iu = (int)std::floor(uf), iv = (int)std::floor(vf);
    owner[iv * W + iu] = 1;
    const float cos_el = std::max(std::sin(polar), 1e-3f), a = 0.5f * vox / r;
    const float au = std::min(a / (az_rpp * cos_el), 32.f), av = std::min(a / el_rpp, 32.f);
    const unsigned int db = *reinterpret_cast<const unsigned int*>(&r);
    for (int v = std::max((int)std::floor(vf - av), 0); v <= std::min((int)std::floor(vf + av), H - 1); ++v)
      for (int u = (int)std::floor(uf - au); u <= (int)std::floor(uf + au); ++u) {
        if (u == iu && v == iv) continue;
        const float du = (u + 0.5f - uf) * az_rpp * cos_el, dv = (v + 0.5f - vf) * el_rpp;
        const unsigned long long q = std::min((unsigned long long)(std::sqrt(du * du + dv * dv) * 1e7f), 0x7FFFFFFFull);
        unsigned long long& b = best[v * W + ((u % W) + W) % W];
        b = std::min(b, (q << 32) | db);
      }
  }
  int real_px = 0, real_bad = 0, fill_px = 0, fill_bad = 0, ref_missing = 0, fill_over_real = 0;
  for (int i = 0; i < W * H; ++i) {
    if (rf[i] > 0.f) {
      ++real_px;
      if (o[i] != rf[i] && ++real_bad <= 3) std::printf("  real mismatch px (v %d, u %d): ours %.6f nvblox %.6f cpu_owner %d\n", i / W, i % W, o[i], rf[i], owner[i]);
      if (o[i] == 0.f) ++ref_missing;
      continue;
    }
    if (owner[i]) { ++fill_over_real; continue; }  // CPU says real, nvblox says empty: projection mismatch
    const float want = best[i] == ~0ull ? 0.f : [&] { unsigned int d = best[i] & 0xFFFFFFFFull; return *reinterpret_cast<float*>(&d); }();
    if (want > 0.f) ++fill_px;
    if (o[i] != want && ++fill_bad <= 3) std::printf("  fill mismatch px (v %d, u %d): ours %.6f cpu %.6f\n", i / W, i % W, o[i], want);
  }
  std::printf("points %zu  real px %d (mismatch vs nvblox %d, missing %d)  fill px %d (mismatch vs CPU rule %d)  CPU-real/nvblox-empty %d\n",
              pts.size(), real_px, real_bad, ref_missing, fill_px, fill_bad, fill_over_real);
  // Float atan2/acos may differ by 1 ulp between host and device: allow a few boundary pixels.
  // The test's near-duplicate pairs (1e-5 rad apart) can sit on a pixel boundary: allow 1 in 1000 there too.
  const bool ok = real_bad <= real_px / 1000 + 1 && ref_missing == 0 && fill_bad <= fill_px / 1000 + 5 && fill_over_real <= 5 && fill_px > real_px;
  std::printf(ok ? "LIDAR_FOOTPRINT_CHECK_OK\n" : "LIDAR_FOOTPRINT_CHECK_FAIL\n");
  return ok ? 0 : 1;
}
