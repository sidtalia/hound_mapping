// Pre-run check of the mask layer (no ROS, no dora, synthetic scene).
//  1. Ground plane seen by a camera looking down from 2 m, two poses, 12 frames. The mask bits depend on the
//     pixel and on the frame. After every frame, every voxel is checked against a CPU reference:
//       - weight increase = linear_with_max weight (1 / voxel depth), or 0 (voxel not seen);
//       - each channel = clamp(rint(before + (bit ? hit : miss) * w)), bit read at the nearest grid pixel
//         floor(u + 0.5) of the voxel centre (voxels within 1e-3 px of a pixel border are skipped);
//       - unseen voxels keep their values.
//  2. After 12 frames: always-on channels sit at the upper clamp, never-on at the lower clamp; BEV floor and
//     column bits; bit 63.
//  3. Decay: only TSDF voxels marked with a decayed prompt lose weight; forgotten ones lose the mark too. Clear. 4. Integration time with 64 channels.
// Prints MASK_MAP_CHECK_OK or exits 1.
#include <chrono>
#include <cmath>
#include <cstdio>
#include <vector>

#include "hound_mapping/mapper_core.hpp"
#include "hound_mapping/mask_map.hpp"

using namespace hound_mapping;

namespace {

constexpr float kVoxel = 0.05f;
constexpr float kH = 2.f;
const nvblox::Camera kDepthCam(316.0f, 315.2f, 317.5f, 187.5f, 640, 360);
const nvblox::Camera kGridCam(316.0f / 4, 315.2f / 4, (317.5f - 1.5f) / 4, (187.5f - 1.5f) / 4, 160, 90);
constexpr int kRows = 90, kCols = 160;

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

/// Bits of pixel (r, c) in frame f. 0: always, 1: never, 5: left half, 20: (r + c) % 3 == 0, 10: even frames,
/// 63: always.
uint64_t pattern(int r, int c, int f) {
  uint64_t b = 1ull | (1ull << 63);
  if (c < kCols / 2) b |= 1ull << 5;
  if ((r + c) % 3 == 0) b |= 1ull << 20;
  if (f % 2 == 0) b |= 1ull << 10;
  return b;
}

int fails = 0;
void expect(bool ok, const char* what) {
  if (!ok) {
    std::printf("FAIL: %s\n", what);
    ++fails;
  }
}

float logitUnits(float p) { return kMaskLogOddsScale * std::log(p / (1.f - p)); }

}  // namespace

int main() {
  MapperConfig mc;
  mc.voxel_size_m = kVoxel;
  MapperCore core(mc);
  const nvblox::Transform Ts[2] = {downCam(0.f, kH), downCam(0.3f, kH)};
  integrateGround(&core, Ts[0], kH);
  integrateGround(&core, Ts[1], kH);
  const nvblox::TsdfLayer& tsdf = core.mapper().tsdf_layer();

  IntegratorSettings s;
  s.sphere_tracing_ray_subsampling_factor = 1;
  MaskMap mm(kVoxel);
  mm.applySettings(s);
  mm.setDecayPrompts((1ull << 5) | (1ull << 1));  // for part 3; prompt 1 is never on
  const MaskUpdateParams up = mm.update();
  const float hit = logitUnits(up.prob_hit), miss = logitUnits(up.prob_miss);
  const float lo = std::fmax(-127.f, std::round(logitUnits(up.prob_min)));
  const float hi = std::fmin(127.f, std::round(logitUnits(up.prob_max)));
  std::printf("rule: hit %.2f miss %.2f clamp [%g, %g] units (1/%g nat)\n", hit, miss, lo, hi, kMaskLogOddsScale);

  // ---- 1. frame by frame against the CPU reference
  MaskLayer prev(kVoxel, nvblox::MemoryType::kHost);
  size_t n_updated_total = 0, n_bad = 0, n_skipped = 0, n_wbad = 0, n_unseen_bad = 0;
  constexpr int kFrames = 12;
  for (int f = 0; f < kFrames; ++f) {
    const nvblox::Transform& T = Ts[f % 2];
    std::vector<uint64_t> bits(kRows * kCols);
    for (int r = 0; r < kRows; ++r)
      for (int c = 0; c < kCols; ++c) bits[r * kCols + c] = pattern(r, c, f);
    mm.integrate(bits.data(), kRows, kCols, kMaskChannels, T, kGridCam, tsdf);
    MaskLayer cur(kVoxel, nvblox::MemoryType::kHost);
    cur.copyFrom(mm.layer());
    const nvblox::Transform T_C_L = T.inverse();
    for (const nvblox::Index3D& bi : cur.getAllBlockIndices()) {
      const MaskBlock* cb = cur.getBlockAtIndex(bi).get();
      const auto pb_ptr = prev.getBlockAtIndex(bi);
      const MaskBlock* pb = pb_ptr ? pb_ptr.get() : nullptr;
      for (int x = 0; x < 8; ++x)
        for (int y = 0; y < 8; ++y)
          for (int z = 0; z < 8; ++z) {
            const MaskVoxel& v = cb->voxels[x][y][z];
            const MaskVoxel before = pb ? pb->voxels[x][y][z] : MaskVoxel();
            const float dw = v.weight - before.weight;
            if (dw == 0.f) {  // not seen: unchanged
              for (int k = 0; k < kMaskChannels; ++k)
                if (v.logodds[k] != before.logodds[k]) ++n_unseen_bad;
              continue;
            }
            ++n_updated_total;
            const nvblox::Vector3f p_L =
                nvblox::getCenterPositionFromBlockIndexAndVoxelIndex(cur.block_size(), bi, nvblox::Index3D(x, y, z));
            const nvblox::Vector3f p_C = T_C_L * p_L;
            const float depth = p_C.z();
            const float w = depth > 1.f ? 1.f / depth : 1.f;  // linear_with_max
            if (std::fabs(dw - w) > 1e-4f * std::fmax(1.f, before.weight)) ++n_wbad;
            const float u = kGridCam.fu() * p_C.x() / depth + kGridCam.cu();
            const float vv = kGridCam.fv() * p_C.y() / depth + kGridCam.cv();
            const float du = u + 0.5f - std::floor(u + 0.5f), dv = vv + 0.5f - std::floor(vv + 0.5f);
            if (du < 1e-3f || du > 1.f - 1e-3f || dv < 1e-3f || dv > 1.f - 1e-3f) {
              ++n_skipped;
              continue;
            }
            const int c = static_cast<int>(std::floor(u + 0.5f)), r = static_cast<int>(std::floor(vv + 0.5f));
            if (c < 0 || r < 0 || c >= kCols || r >= kRows) {
              ++n_bad;
              continue;
            }
            const uint64_t m = pattern(r, c, f);
            bool ok = true;
            for (int k = 0; k < kMaskChannels; ++k) {
              const float l = before.logodds[k] + (((m >> k) & 1ull) ? hit : miss) * dw;
              const int want = static_cast<int>(std::fmin(std::fmax(std::rint(l), lo), hi));
              if (v.logodds[k] != want) ok = false;
            }
            if (!ok) ++n_bad;
          }
    }
    prev.copyFrom(cur);
  }
  std::printf("reference: %zu voxel updates checked, %zu wrong, %zu wrong weight, %zu near a pixel border skipped, "
              "%zu unseen changed\n",
              n_updated_total, n_bad, n_wbad, n_skipped, n_unseen_bad);
  expect(n_updated_total > 10000, "integration updated voxels");
  expect(n_bad == 0, "every updated voxel equals the CPU reference");
  expect(n_wbad == 0, "weight increase = linear_with_max weight");
  expect(n_unseen_bad == 0, "unseen voxels unchanged");
  expect(n_skipped * 20 < n_updated_total, "few voxels skipped at pixel borders");

  // ---- 2. clamps and BEV
  size_t n_seen = 0, n_clamp_bad = 0;
  for (const nvblox::Index3D& bi : prev.getAllBlockIndices()) {
    const MaskBlock* b = prev.getBlockAtIndex(bi).get();
    for (int i = 0; i < MaskBlock::kNumVoxels; ++i) {
      const MaskVoxel& v = (&b->voxels[0][0][0])[i];
      // >= 11 updates: w is in [1/2.2, 1/1.8] here, so weight > 5.9 means >= 11 updates; 11 hits of >= 12 units
      // reach the upper clamp (111), 11 misses of <= -6 units the lower one (-64).
      if (v.weight < 5.9f) continue;
      ++n_seen;
      if (v.logodds[0] != hi || v.logodds[63] != hi || v.logodds[1] != lo) ++n_clamp_bad;
      for (int k = 0; k < kMaskChannels; ++k)
        if (v.logodds[k] < lo || v.logodds[k] > hi) ++n_clamp_bad;
    }
  }
  std::printf("clamp: %zu voxels updated >= 11 times, %zu off the clamps\n", n_seen, n_clamp_bad);
  expect(n_seen > 500, "voxels seen in many frames");
  expect(n_clamp_bad == 0, "always-on at the upper clamp, never-on at the lower clamp, all within the clamps");

  MaskBevParams p;
  p.origin_x = -1.f;
  p.origin_y = -1.f;
  p.resolution = kVoxel;
  p.width = 40;
  p.height = 40;
  p.z_min = -0.5f;
  p.z_max = 0.5f;
  const int n = p.width * p.height;
  std::vector<float> elev(n, 0.f), weight(n);
  std::vector<uint8_t> obs(n, 255);
  std::vector<uint64_t> floor_bits(n), column_bits(n);
  std::vector<int8_t> lo_floor(static_cast<size_t>(n) * kMaskChannels);
  mm.toBev(p, kMaskChannels, elev.data(), obs.data(), floor_bits.data(), column_bits.data(), weight.data(),
           lo_floor.data());
  const uint64_t on = 1ull | (1ull << 63), off = 1ull << 1;
  int n_floor = 0, n_bev_bad = 0;
  for (int i = 0; i < n; ++i) {
    if (weight[i] < 5.9f) continue;
    ++n_floor;
    if ((floor_bits[i] & (on | off)) != on) ++n_bev_bad;
    if ((column_bits[i] & on) != on) ++n_bev_bad;
    if ((floor_bits[i] & ~column_bits[i]) != 0) ++n_bev_bad;  // the floor voxel is in the column window
    if (lo_floor[0 * n + i] != hi || lo_floor[63 * n + i] != hi || lo_floor[1 * n + i] != lo) ++n_bev_bad;
    for (int k = 0; k < kMaskChannels; ++k)
      if (((floor_bits[i] >> k) & 1ull) != (lo_floor[k * n + i] > 0 ? 1ull : 0ull)) ++n_bev_bad;
  }
  std::printf("bev: %d of %d cells with a well-seen floor voxel, %d wrong\n", n_floor, n, n_bev_bad);
  expect(n_floor > n / 4, "cells under the cameras have a floor voxel");
  expect(n_bev_bad == 0, "floor/column bits match the voxel log-odds (bit 63 included)");
  // 64 channels -> only 3 channels read back: the bits above stay 0
  std::vector<uint64_t> fb3(n), cb3(n);
  mm.toBev(p, 3, elev.data(), obs.data(), fb3.data(), cb3.data(), weight.data(), nullptr);
  int n_hi = 0;
  for (int i = 0; i < n; ++i) n_hi += (fb3[i] >> 3) != 0 || (cb3[i] >> 3) != 0;
  expect(n_hi == 0, "channels >= the channel count read back as 0");

  // One-word readout: bit k = channel src[k] in region[k]. On the ground plane nothing is above the floor once the
  // margin clears the truncation band (the mask layer paints the band, ~0.2 m here).
  MaskReadout r;
  r.n = 5;
  const int8_t src[5] = {0, 1, 0, 0, -1};
  const MaskRegion reg[5] = {MaskRegion::kFloor, MaskRegion::kFloor, MaskRegion::kAbove, MaskRegion::kColumn,
                             MaskRegion::kFloor};
  for (int k = 0; k < r.n; ++k) r.src[k] = src[k], r.region[k] = static_cast<uint8_t>(reg[k]);
  r.above_margin_m = 0.25f;
  std::vector<uint64_t> word(n);
  std::vector<float> w2(n);
  mm.toBevWord(p, kMaskChannels, r, elev.data(), obs.data(), word.data(), w2.data());
  int n_word_bad = 0, n_word_set = 0;
  for (int i = 0; i < n; ++i) {
    const uint64_t want = (floor_bits[i] & 1ull) | (((floor_bits[i] >> 1) & 1ull) << 1) | ((column_bits[i] & 1ull) << 3);
    n_word_bad += word[i] != want || w2[i] != weight[i];
    n_word_set += word[i] != 0;
  }
  std::printf("word: %d cells with bits, %d differ from floor/column composed by hand\n", n_word_set, n_word_bad);
  expect(n_word_set > n / 4 && n_word_bad == 0,
         "word = floor bit 0 | floor bit 1 | 0 above the ground | column bit 0 | inactive source 0");
  r.above_margin_m = 0.f;  // margin inside the band: the floor's own bits show up as "above" (why the margin exists)
  mm.toBevWord(p, kMaskChannels, r, elev.data(), obs.data(), word.data(), w2.data());
  int n_leak = 0;
  for (int i = 0; i < n; ++i) n_leak += (word[i] >> 2) & 1ull;
  std::printf("word: margin 0 -> %d cells see the floor's own bits as above\n", n_leak);
  expect(n_leak > 0, "a zero margin leaks the floor band into above (the test can see the region)");
  r.src[0] = 64;  // bad source
  bool threw = false;
  try {
    mm.toBevWord(p, kMaskChannels, r, elev.data(), obs.data(), word.data(), w2.data());
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  expect(threw, "a source channel >= the channel count is rejected");

  // ---- 3. decay (bit 5 is on in part of the ground, off elsewhere)
  {
    nvblox::TsdfLayer& tl = core.mapper().tsdf_layer();
    nvblox::TsdfLayer t0h(kVoxel, nvblox::MemoryType::kHost), t1h(kVoxel, nvblox::MemoryType::kHost),
        t2h(kVoxel, nvblox::MemoryType::kHost);
    MaskLayer m2(kVoxel, nvblox::MemoryType::kHost);
    t0h.copyFrom(tl);
    mm.decayMarked(0.5f, &tl);
    t1h.copyFrom(tl);
    for (int i = 0; i < 12; ++i) mm.decayMarked(0.5f, &tl);
    t2h.copyFrom(tl);
    m2.copyFrom(mm.layer());
    size_t n_marked = 0, n_kept = 0, n_decay_bad = 0;
    for (const nvblox::Index3D& bi : t0h.getAllBlockIndices()) {
      const auto mb = prev.getBlockAtIndex(bi);
      for (int i = 0; i < MaskBlock::kNumVoxels; ++i) {
        const float w0 = (&t0h.getBlockAtIndex(bi)->voxels[0][0][0])[i].weight;
        const float w1 = (&t1h.getBlockAtIndex(bi)->voxels[0][0][0])[i].weight;
        const float w2 = (&t2h.getBlockAtIndex(bi)->voxels[0][0][0])[i].weight;
        if (!(w0 > 0.1f)) continue;
        if (mb && (&mb->voxels[0][0][0])[i].logodds[5] > 0) {
          ++n_marked;
          const int8_t* l = (&m2.getBlockAtIndex(bi)->voxels[0][0][0])[i].logodds;
          if (std::fabs(w1 - 0.5f * w0) > 1e-6f || w2 != 0.f || l[5] != 0 || l[0] != (&mb->voxels[0][0][0])[i].logodds[0])
            ++n_decay_bad;
        } else {
          ++n_kept;
          if (w1 != w0 || w2 != w0) ++n_decay_bad;
        }
      }
    }
    std::printf("decay: %zu marked, %zu unmarked TSDF voxels, %zu wrong\n", n_marked, n_kept, n_decay_bad);
    expect(n_marked > 100 && n_kept > 100, "decay sees marked and unmarked voxels");
    expect(n_decay_bad == 0, "marked voxels halve, then empty with the mark cleared; the others keep their weight");
  }

  // ---- 3b. clear
  mm.clearOutsideRadius(Eigen::Vector3f(0.f, 0.f, 0.f), 0.1f);
  const size_t after_radius = mm.layer().numBlocks();
  // ---- 4. timing (64 channels, 160 x 90 grid)
  std::vector<uint64_t> bits(kRows * kCols, ~0ull);
  MaskMap tm(kVoxel);
  tm.applySettings(s);
  for (int i = 0; i < 3; ++i) tm.integrate(bits.data(), kRows, kCols, kMaskChannels, Ts[i % 2], kGridCam, tsdf);
  const auto t0 = std::chrono::steady_clock::now();
  constexpr int kReps = 50;
  for (int i = 0; i < kReps; ++i) tm.integrate(bits.data(), kRows, kCols, kMaskChannels, Ts[i % 2], kGridCam, tsdf);
  const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / kReps;
  std::printf("timing: integrate 64 channels %.3f ms per frame (%zu blocks); voxel %zu bytes\n", ms,
              tm.layer().numBlocks(), sizeof(MaskVoxel));
  mm.clear();
  std::printf("clear: blocks after radius clear %zu, after clear %zu\n", after_radius, mm.layer().numBlocks());
  expect(mm.layer().numBlocks() == 0, "clear() drops all blocks");

  if (fails) return 1;
  std::printf("MASK_MAP_CHECK_OK\n");
  return 0;
}
