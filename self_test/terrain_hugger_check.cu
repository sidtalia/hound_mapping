// Pre-run check of the terrain hugger floor rule (include/hound_mapping/terrain_hugger.cuh), no TSDF: the scene of
// tmp/terrain_hugger_v1.png as BEV occupancy bits, 5 cm cells and bins, window [-2, +2] m around the robot (z = 0),
// robot_height_m 0.5, wheel contact at z = 0.
//   Along the robot's row (x = distance): curb up 0.15 at 1.5 m, table top 0.72-0.76 (2.5-3.7 m, no leg), pillar
//   0.15-3.0 (5.0-5.4 m), bridge deck 1.2-1.5 (6.5-9.0 m), bench seat 0.40-0.45 (10.0-10.6 m), table 0.72-0.76
//   (11.5-12.7 m) with a leg 0.15-0.72 at 11.5 m on the robot's row only, curb down at 13.0 m.
//   Solids are occupied within 0.2 m of their boundary (a TSDF band); deeper inside they are unknown.
// Checks: the floor at each landmark (the figure), GPU == CPU for every cell, and that lines which miss the leg
// reach the ground under the second table. Prints TERRAIN_HUGGER_CHECK_OK or exits 1.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

#include <cuda_runtime.h>

#include "hound_mapping/terrain_hugger.cuh"

using namespace hound_mapping;

namespace {

constexpr float kStep = 0.05f, kZMax = 2.f, kZMin = -2.f, kH = 0.5f, kBand = 0.2f;
constexpr int kW = 300, kHt = 21, kRobotX = 10, kRobotY = 10;  // robot at x = 0.525 m, middle row
const int kNz = static_cast<int>(std::floor((kZMax - kZMin) / kStep)) + 1;
const int kWords = (kNz + 31) / 32;

struct Box {
  float x0, x1, lo, hi;
  int row;  // -1: every row
};
const std::vector<Box> kBoxes = {
    {0.0f, 1.5f, -9.f, 0.00f, -1}, {1.5f, 13.0f, -9.f, 0.15f, -1}, {13.0f, 15.0f, -9.f, 0.00f, -1},
    {2.5f, 3.7f, 0.72f, 0.76f, -1},  {5.0f, 5.4f, 0.15f, 3.00f, -1}, {6.5f, 9.0f, 1.20f, 1.50f, -1},
    {10.0f, 10.6f, 0.40f, 0.45f, -1}, {11.5f, 11.55f, 0.15f, 0.72f, kRobotY}, {11.5f, 12.7f, 0.72f, 0.76f, -1}};

float zOf(int iz) { return kZMax - iz * kStep; }

/// Occupied: inside a box and within kBand of its boundary (vertical or horizontal).
bool occupied(int ix, int iy, float z) {
  const float x = (ix + 0.5f) * kStep;
  for (const Box& b : kBoxes) {
    if (b.row >= 0 && b.row != iy) continue;
    if (x < b.x0 || x >= b.x1 || z < b.lo || z > b.hi) continue;
    const float d = std::fmin(std::fmin(b.hi - z, z - b.lo), std::fmin(x - b.x0, b.x1 - x));
    if (d <= kBand) return true;
  }
  return false;
}

__global__ void hugKernel(const uint32_t* occ, int n_words, int width, int height, int nz, int rx, int ry,
                          int start_iz, int h_bins, int* out) {
  const int ix = blockIdx.x * blockDim.x + threadIdx.x, iy = blockIdx.y * blockDim.y + threadIdx.y;
  if (ix >= width || iy >= height) return;
  out[iy * width + ix] = terrainHugFloor(occ, n_words, width, height, nz, rx, ry, ix, iy, start_iz, h_bins);
}

/// The first, bin-by-bin hugColumn: the word-scan version must give the same result.
int refColumn(const uint32_t* occ, int n_words, int cell, int nz, int f, int h_bins, bool* found) {
  int s = f - h_bins;
  if (s >= nz) { *found = false; return f; }
  if (s < 0) s = 0;
  if (hugBit(occ, n_words, cell, s)) {
    int k = s;
    while (k > 0 && hugBit(occ, n_words, cell, k - 1)) --k;
    *found = true;
    return k;
  }
  for (int k = s + 1; k < nz; ++k)
    if (hugBit(occ, n_words, cell, k)) { *found = true; return k; }
  *found = false;
  return f;
}

int fails = 0;
void expect(bool ok, const char* what, double got) {
  std::printf("%s  %-62s %.3f\n", ok ? "PASS" : "FAIL", what, got);
  if (!ok) ++fails;
}

}  // namespace

int main() {
  std::vector<uint32_t> occ(static_cast<size_t>(kW) * kHt * kWords, 0u);
  for (int iy = 0; iy < kHt; ++iy)
    for (int ix = 0; ix < kW; ++ix)
      for (int iz = 0; iz < kNz; ++iz)
        if (occupied(ix, iy, zOf(iz))) occ[(iy * kW + ix) * kWords + (iz >> 5)] |= 1u << (iz & 31);
  const int start_iz = static_cast<int>(std::lround((kZMax - 0.f) / kStep));
  const int h_bins = static_cast<int>(std::lround(kH / kStep));

  uint32_t* occ_d = nullptr;
  int* out_d = nullptr;
  cudaMalloc(&occ_d, occ.size() * sizeof(uint32_t));
  cudaMalloc(&out_d, kW * kHt * sizeof(int));
  cudaMemcpy(occ_d, occ.data(), occ.size() * sizeof(uint32_t), cudaMemcpyHostToDevice);
  const dim3 t(16, 16), b((kW + 15) / 16, (kHt + 15) / 16);
  hugKernel<<<b, t>>>(occ_d, kWords, kW, kHt, kNz, kRobotX, kRobotY, start_iz, h_bins, out_d);
  std::vector<int> gpu(kW * kHt);
  cudaMemcpy(gpu.data(), out_d, gpu.size() * sizeof(int), cudaMemcpyDeviceToHost);
  if (cudaGetLastError() != cudaSuccess) {
    std::printf("FAIL  CUDA error\n");
    return 1;
  }

  int n_diff = 0;
  for (int iy = 0; iy < kHt; ++iy)
    for (int ix = 0; ix < kW; ++ix)
      n_diff += gpu[iy * kW + ix] !=
                terrainHugFloor(occ.data(), kWords, kW, kHt, kNz, kRobotX, kRobotY, ix, iy, start_iz, h_bins);
  expect(n_diff == 0, "GPU == CPU for every cell", n_diff);

  auto floorAt = [&](float x, int row) {
    const int f = gpu[row * kW + static_cast<int>(x / kStep)];
    return f < 0 ? NAN : zOf(f);
  };
  const float tol = 0.5f * kStep + 1e-4f;
  struct Case {
    float x, want;
    const char* what;
  };
  const Case cases[] = {
      {1.0f, 0.00f, "ground next to the robot: 0.00"},
      {2.0f, 0.15f, "after the curb up: 0.15"},
      {3.1f, 0.15f, "under the table without a leg on the line: ground 0.15"},
      {5.2f, kZMax, "on the pillar: flown over to the window top (blocked)"},
      {5.6f, 0.15f, "after the pillar: back down to 0.15"},
      {7.75f, 0.15f, "under the bridge deck: ground 0.15 (top-most rule: 1.50)"},
      {10.3f, 0.45f, "bench seat lower than robot_height: flown over, 0.45"},
      {10.8f, 0.15f, "after the bench: 0.15"},
      {12.1f, 0.76f, "table with the leg on the line: rides the top, 0.76"},
      {12.85f, 0.15f, "after that table: 0.15"},
      {13.6f, 0.00f, "after the curb down: 0.00"},
  };
  for (const Case& c : cases) {
    const float got = floorAt(c.x, kRobotY);
    expect(std::fabs(got - c.want) <= tol, c.what, got);
  }
  // Lines to other rows cross x = 11.5 away from the leg's row: they pass under the second table.
  const int row = kRobotY + 8;
  expect(std::fabs(floorAt(12.1f, row) - 0.15f) <= tol, "line that misses the leg: ground 0.15 under the table",
         floorAt(12.1f, row));
  // Word-scan hugColumn == bin-by-bin version on random columns (nz 81 and 64, densities 0.05-0.9).
  {
    uint32_t rng = 12345u;
    auto next = [&rng]() { rng = rng * 1664525u + 1013904223u; return rng; };
    int bad = 0, n = 0;
    for (int nzr : {81, 64, 33}) {
      const int nw = (nzr + 31) / 32;
      std::vector<uint32_t> col(nw);
      for (int t = 0; t < 20000; ++t) {
        const uint32_t dens = next() % 100;
        std::fill(col.begin(), col.end(), 0u);
        for (int iz = 0; iz < nzr; ++iz)
          if (next() % 100 < dens) col[iz >> 5] |= 1u << (iz & 31);
        const int f = static_cast<int>(next() % (nzr + 40)) - 20, h = 1 + next() % 15;
        bool fa, fb;
        const int a = hugColumn(col.data(), nw, 0, nzr, f, h, &fa), b = refColumn(col.data(), nw, 0, nzr, f, h, &fb);
        ++n;
        if (a != b || fa != fb) ++bad;
      }
    }
    expect(bad == 0, "word-scan hugColumn == bin-by-bin (60000 random columns)", bad);
  }
  cudaFree(occ_d);
  cudaFree(out_d);
  if (fails) return 1;
  std::printf("TERRAIN_HUGGER_CHECK_OK\n");
  return 0;
}
