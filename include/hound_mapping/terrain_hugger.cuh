#pragma once
// Terrain hugger floor rule (Sid, 2026-12-22). The floor of a BEV cell is where a drone, flying robot_height_m
// above the floor it is on, lands when it moves in a straight x,y line from the robot's wheel contact to the cell,
// one cell at a time:
//   - start each column at (previous floor + robot_height_m);
//   - that point is inside a solid (an occupied bin): climb to the top of the occupied run (fly over it);
//     a run that reaches the window top gives floor = window top (blocked, as walls look with the old rule);
//   - otherwise drop to the first occupied bin below: that is the floor;
//   - no occupied bin below (unobserved column): keep the previous floor and go on.
// So an overhang higher than robot_height_m above the walked floor (bridge deck, table top, stairs underside)
// is never the floor; an obstacle lower than that is flown over. The planner decides about overhangs.
//
// Bins: iz = 0 is the top of the window, iz grows downward (z = z_max - iz * step), as in tsdf_color_to_bev.cu.
// A bin is occupied when its bit is set in occ_bits (n_words uint32 per cell).
#include <cstdint>

namespace hound_mapping {

__host__ __device__ inline bool hugBit(const uint32_t* words, int n_words, int cell, int iz) {
  if (iz < 0) return false;
  const int w = iz >> 5;
  if (w >= n_words) return false;
  return (words[cell * n_words + w] >> (iz & 31)) & 1u;
}

/// Index of the lowest / highest set bit of m (m != 0).
__host__ __device__ inline int hugCtz(uint32_t m) {
#ifdef __CUDA_ARCH__
  return __ffs(m) - 1;
#else
  return __builtin_ctz(m);
#endif
}
__host__ __device__ inline int hugMsb(uint32_t m) {
#ifdef __CUDA_ARCH__
  return 31 - __clz(m);
#else
  return 31 - __builtin_clz(m);
#endif
}

/// One column of the walk. f: the floor bin so far (may be < 0 or >= nz: outside the window). h_bins: robot height in
/// bins. Returns the new floor bin; *found = the column itself gave the floor (climbed or dropped onto a bin).
__host__ __device__ inline int hugColumn(const uint32_t* occ, int n_words, int cell, int nz, int f, int h_bins,
                                         bool* found) {
  int s = f - h_bins;            // drone altitude, h above the floor
  if (s >= nz) {                 // the floor walked so far is below the window: nothing to land on here
    *found = false;
    return f;
  }
  if (s < 0) s = 0;              // above the window: start at its top
  const uint32_t* col = occ + cell * n_words;
  const int ws = s >> 5;
  if (ws >= n_words) {
    *found = false;
    return f;
  }
  if ((col[ws] >> (s & 31)) & 1u) {  // inside a solid: climb to the top of the occupied run
    // top = 1 + the highest clear bin above s (smaller iz), or 0 when the run reaches the window top.
    uint32_t m = ~col[ws] & ((1u << (s & 31)) - 1u);
    for (int w = ws;;) {
      if (m) {
        *found = true;
        return w * 32 + hugMsb(m) + 1;
      }
      if (--w < 0) break;
      m = ~col[w];
    }
    *found = true;
    return 0;
  }
  uint32_t m = col[ws] & (~0u << (s & 31));  // drop to the first occupied bin below (bin s itself is clear)
  for (int w = ws;;) {
    if (m) {
      const int k = w * 32 + hugCtz(m);
      if (k >= nz) break;
      *found = true;
      return k;
    }
    if (++w >= n_words) break;
    m = col[w];
  }
  *found = false;
  return f;
}

/// Walk from the robot's cell (rx, ry) to (ix, iy) (Bresenham, both ends included; columns outside the grid are
/// skipped with the floor kept). start_iz: the wheel-contact bin. Returns the floor bin of (ix, iy), or -1 when the
/// last column gave no floor (unobserved there).
__host__ __device__ inline int terrainHugFloor(const uint32_t* occ, int n_words, int width, int height, int nz,
                                               int rx, int ry, int ix, int iy, int start_iz, int h_bins) {
  int f = start_iz;
  int x = rx, y = ry;
  const int dx = ix > rx ? ix - rx : rx - ix, sx = rx < ix ? 1 : -1;
  const int dy = iy > ry ? iy - ry : ry - iy, sy = ry < iy ? 1 : -1;
  int err = dx - dy;
  bool found = false;
  while (true) {
    if (x >= 0 && y >= 0 && x < width && y < height) {
      f = hugColumn(occ, n_words, y * width + x, nz, f, h_bins, &found);
    } else {
      found = false;
    }
    if (x == ix && y == iy) break;
    const int e2 = 2 * err;
    if (e2 > -dy) {
      err -= dy;
      x += sx;
    }
    if (e2 < dx) {
      err += dx;
      y += sy;
    }
  }
  return found ? f : -1;
}

}  // namespace hound_mapping
