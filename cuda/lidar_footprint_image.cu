// Footprint-filled lidar depth image. See lidar_footprint_image.hpp.
// One 64-bit key per pixel, smallest wins (atomicMin):
//   bit 63     = 1 for a fill, 0 for a real hit  -> any real hit beats any fill
//   bits 32-62 = angular distance from the point's ray to the pixel centre, 0.1 urad units (0 for a real hit)
//   bits 0-31  = depth as float bits (positive floats sort like their bit patterns) -> nearest wins ties
#include "hound_mapping/lidar_footprint_image.hpp"

#include <cmath>
#include <cstdint>

namespace hound_mapping {
namespace {

constexpr unsigned long long kEmpty = ~0ull;
constexpr float kMaxHalfPx = 32.f;  // shortcut: footprint capped at 65 px per side (points < ~0.8 m at 1258 px), raise if the min range drops

struct Geom {
  int W, H;
  float az_rpp, el_rpp, start_polar, start_az, rmin2;
};

__global__ void initKeys(unsigned long long* k, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) k[i] = kEmpty;
}

__global__ void splat(const nvblox::Vector3f* pts, int n, Geom g, float half_vox, unsigned long long* keys) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const nvblox::Vector3f p = pts[i];
  const float r2 = p.squaredNorm();
  if (r2 < g.rmin2) return;  // as Lidar::isInValidRange
  const float r = sqrtf(r2);
  const float polar = acosf(p.z() / r);
  const float vf = (polar - g.start_polar) / g.el_rpp;
  float uf = (atan2f(p.y(), p.x()) - g.start_az) / g.az_rpp;
  if (uf >= g.W) uf -= g.W;
  if (vf < 0.f || vf >= g.H) return;
  const int iu = static_cast<int>(floorf(uf)), iv = static_cast<int>(floorf(vf));
  const unsigned long long dbits = __float_as_uint(r);
  atomicMin(&keys[iv * g.W + iu], dbits);

  const float cos_el = fmaxf(sinf(polar), 1e-3f);  // azimuth pixels shrink by cos(elevation)
  const float a = half_vox / r;                     // half the voxel's angular size at this range
  const float au = fminf(a / (g.az_rpp * cos_el), kMaxHalfPx), av = fminf(a / g.el_rpp, kMaxHalfPx);
  const int u0 = static_cast<int>(floorf(uf - au)), u1 = static_cast<int>(floorf(uf + au));
  const int v0 = max(static_cast<int>(floorf(vf - av)), 0), v1 = min(static_cast<int>(floorf(vf + av)), g.H - 1);
  for (int v = v0; v <= v1; ++v) {
    const float dv = (v + 0.5f - vf) * g.el_rpp;
    for (int u = u0; u <= u1; ++u) {
      if (u == iu && v == iv) continue;
      const float du = (u + 0.5f - uf) * g.az_rpp * cos_el;
      const unsigned long long q = min(static_cast<unsigned long long>(sqrtf(du * du + dv * dv) * 1e7f), 0x7FFFFFFFull);
      const int uu = ((u % g.W) + g.W) % g.W;
      atomicMin(&keys[v * g.W + uu], (1ull << 63) | (q << 32) | dbits);
    }
  }
}

__global__ void decode(const unsigned long long* k, float* depth, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) depth[i] = k[i] == kEmpty ? 0.f : __uint_as_float(static_cast<unsigned int>(k[i] & 0xFFFFFFFFull));
}

}  // namespace

void lidarFootprintDepthImage(const nvblox::Pointcloud& cloud_S, const nvblox::Lidar& lidar, float voxel_size_m,
                              nvblox::DepthImage* out, nvblox::device_vector<unsigned long long>* keys,
                              const nvblox::CudaStream& stream) {
  Geom g;
  g.W = lidar.cols();
  g.H = lidar.rows();
  // as the nvblox::Lidar constructor (rows step = fov / (H - 1); half-pixel start)
  g.el_rpp = lidar.vertical_fov_rad() / static_cast<float>(g.H - 1);
  g.az_rpp = 2.f * static_cast<float>(M_PI) / static_cast<float>(g.W);
  g.start_polar = lidar.start_polar_angle_rad();
  g.start_az = -static_cast<float>(M_PI) - g.az_rpp / 2.f;
  g.rmin2 = lidar.min_valid_range_m() * lidar.min_valid_range_m();
  const int npx = g.W * g.H, n = cloud_S.size();
  keys->resizeAsync(npx, stream);
  out->resizeAsync(g.H, g.W, stream);
  constexpr int T = 256;
  initKeys<<<(npx + T - 1) / T, T, 0, stream>>>(keys->data(), npx);
  if (n > 0) splat<<<(n + T - 1) / T, T, 0, stream>>>(cloud_S.points().data(), n, g, 0.5f * voxel_size_m, keys->data());
  decode<<<(npx + T - 1) / T, T, 0, stream>>>(keys->data(), out->dataPtr(), npx);
  stream.synchronize();
}

}  // namespace hound_mapping
