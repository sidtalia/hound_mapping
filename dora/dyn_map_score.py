#!/usr/bin/env python3
"""Map-side score of the dynamic-object tests: what injected agents leave in the local map.
usage: dyn_map_score.py REAL_RUN INJECTED_RUN GT_ODOM.npz [--png OUT.png] [--thr 0.3] [--pad 0.3] [--times 30,90,150]

REAL_RUN / INJECTED_RUN: run_bag_dora.sh output folders (maps/<stamp_ns>.npz), same bag and settings; the injected run has the
agents (lidar_delta + injected mask_bits). GT_ODOM.npz: hound_mujoco dyn_inject.py gt_odom.npz (agents in the odom frame).
Per saved map, injected minus real elevation (injected resampled onto the real grid: x = origin_x + (ix + 0.5) res, row = y):
  present  cells > thr higher that lie inside an agent's footprint now (+ pad): the agent is really there
  ghost    cells > thr higher anywhere else: what agents left behind (the erase should remove these)
  lowered  cells > thr lower: nothing injected lowers the map, so this is the run-to-run noise floor
  Cells count only where both maps have observed = 1 (when the maps carry it; the elevation is inpainted elsewhere).
  missing  footprint cells of agents now within 8 m of the robot that are NOT raised (the agent is not in the map)."""
import argparse
from pathlib import Path

import cv2
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("real"), ap.add_argument("inj"), ap.add_argument("gt")
ap.add_argument("--png"), ap.add_argument("--thr", type=float, default=0.3), ap.add_argument("--pad", type=float, default=0.3)
ap.add_argument("--times", default="30,90,150")
a = ap.parse_args()

G = np.load(a.gt)
gt_t, st, size, types, names = G["t"], G["state"], G["size"], G["types"], G["names"]
R_ = sorted((int(p.stem), p) for p in Path(a.real, "maps").glob("*.npz"))
I_ = sorted((int(p.stem), p) for p in Path(a.inj, "maps").glob("*.npz"))
t0 = R_[0][0]


def footprint(k, i, X, Y, pad):
    x, y, yaw = st[k, i, 0], st[k, i, 1], st[k, i, 3]
    if types[k] == "person":
        return (X - x) ** 2 + (Y - y) ** 2 <= (size[k, 0] + pad) ** 2
    c, s = np.cos(yaw), np.sin(yaw)
    lx, ly = c * (X - x) + s * (Y - y), -s * (X - x) + c * (Y - y)
    return (np.abs(lx) <= size[k, 0] / 2 + pad) & (np.abs(ly) <= size[k, 1] / 2 + pad)


rows, snaps = [], {}
want = [float(x) for x in a.times.split(",")] if a.times else []
for ns, pr in R_:
    ni, pi = min(I_, key=lambda x: abs(x[0] - ns))
    if abs(ni - ns) > 0.3e9:
        continue
    A_, B_ = np.load(pr), np.load(pi)
    res = float(A_["resolution"])
    dx, dy = (float(B_["origin"][0]) - float(A_["origin"][0])) / res, (float(B_["origin"][1]) - float(A_["origin"][1])) / res
    M = np.float32([[1, 0, dx], [0, 1, dy]])
    eb = cv2.warpAffine(B_["elevation"].astype(np.float32), M, B_["elevation"].shape[::-1], flags=cv2.INTER_NEAREST,
                        borderMode=cv2.BORDER_CONSTANT, borderValue=np.nan)
    ea = A_["elevation"]
    H, W = ea.shape
    X = float(A_["origin"][0]) + (np.arange(W) + 0.5) * res
    Y = float(A_["origin"][1]) + (np.arange(H) + 0.5) * res
    XX, YY = np.meshgrid(X, Y)
    both = np.isfinite(eb) & np.isfinite(ea)
    if "observed" in A_ and "observed" in B_:
        ob = cv2.warpAffine(B_["observed"].astype(np.uint8), M, B_["observed"].shape[::-1], flags=cv2.INTER_NEAREST)
        both &= (A_["observed"] > 0) & (ob > 0)
    raised = both & (eb - ea > a.thr)
    lowered = both & (ea - eb > a.thr)  # nothing injected lowers the map: this is the run-to-run noise floor
    i = int(np.clip(round((ns * 1e-9 - gt_t[0]) / 0.01), 0, len(gt_t) - 1))
    fp = np.zeros_like(raised)
    near_fp = np.zeros_like(raised)
    robot = np.array([float(A_["origin"][0]) + W * res / 2, float(A_["origin"][1]) + H * res / 2])
    for k in range(len(names)):
        if not np.isfinite(st[k, i, 0]):
            continue
        f = footprint(k, i, XX, YY, a.pad)
        fp |= f
        if np.linalg.norm(st[k, i, :2] - robot) < 8.0:
            near_fp |= footprint(k, i, XX, YY, 0.0)
    present, ghost = raised & fp, raised & ~fp
    missing = near_fp & ~raised
    rows.append((ns, present.sum(), ghost.sum(), missing.sum(), near_fp.sum(), lowered.sum()))
    tb = (ns - t0) * 1e-9
    for w_ in want:
        if w_ not in snaps and tb >= w_:
            snaps[w_] = (tb, ea, eb, present, ghost, fp)

r = np.array(rows, float)
cell = res * res
print(f"{len(r)} map pairs, threshold {a.thr} m, cell {res} m")
print(f"ghost area (raised cells away from every agent): mean {r[:, 2].mean() * cell:.2f} m^2, max {r[:, 2].max() * cell:.2f} m^2, "
      f"final {r[-1, 2] * cell:.2f} m^2")
print(f"noise floor (lowered cells, real above injected): mean {r[:, 5].mean() * cell:.2f} m^2, max {r[:, 5].max() * cell:.2f} m^2")
print(f"present (raised inside an agent footprint +{a.pad} m): mean {r[:, 1].mean() * cell:.2f} m^2")
nf = r[:, 4].sum()
print(f"missing (agents within 8 m whose footprint is not raised): {r[:, 3].sum() / max(nf, 1) * 100:.0f} % of footprint cells")
for q in (30, 60, 90, 120, 150, 175):
    j = np.argmin(np.abs((r[:, 0] - t0) * 1e-9 - q))
    print(f"  t {q:4d} s: ghost {r[j, 2] * cell:6.2f} m^2   present {r[j, 1] * cell:5.2f} m^2   lowered {r[j, 5] * cell:5.2f} m^2")
if a.png and snaps:
    tiles = []
    for w_, (tb, ea, eb, present, ghost, fp) in sorted(snaps.items()):
        lo, hi = np.nanpercentile(ea, 2), np.nanpercentile(ea, 98)
        g = lambda e: cv2.applyColorMap(np.nan_to_num((e - lo) / (hi - lo + 1e-6) * 255, nan=0).clip(0, 255).astype(np.uint8), cv2.COLORMAP_VIRIDIS)  # noqa: E731
        im_r, im_i = g(ea), g(eb)
        d = (im_i * 0.35).astype(np.uint8)
        d[ghost] = (0, 0, 255)
        d[present] = (0, 200, 255)
        d[fp & ~present & ~ghost] = (255, 255, 255)
        row = np.concatenate([im_r[::-1], im_i[::-1], d[::-1]], 1)
        cv2.putText(row, f"t {tb:.0f} s   real | injected | red = ghost (left behind), orange = agent now, white = footprint not raised",
                    (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        tiles.append(row)
    cv2.imwrite(a.png, np.concatenate(tiles, 0))
    print(f"wrote {a.png}")
