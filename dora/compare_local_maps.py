#!/usr/bin/env python3
"""Compare local_map recordings (maps/*.npz named by stamp_ns) of two runs: pair by nearest stamp, resample B onto A's grid by the origin offset, report differences.
usage: compare_local_maps.py RUN_A RUN_B [--max-dt-s 0.15] [--skip-s 0]
Per pair, on the overlapping cells: elevation |diff| (m) mean / p95 / fraction within 2 cm, cost |diff| mean / fraction within 1 level,
and the fraction of cells that one run marks unobserved (cost == the most common value at the border) and the other does not."""
import argparse
from pathlib import Path

import cv2
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("a"), ap.add_argument("b")
ap.add_argument("--max-dt-s", type=float, default=0.15)
ap.add_argument("--skip-s", type=float, default=0.0, help="ignore the first seconds (map still filling)")
ap.add_argument("--until-s", type=float, default=float("inf"), help="ignore maps after this many seconds")
ap.add_argument("--list", action="store_true", help="print one line per map pair")
args = ap.parse_args()


def load(run):
    fs = sorted((Path(run) / "maps").glob("*.npz"), key=lambda p: int(p.stem))
    return [(int(p.stem), p) for p in fs]


A, B = load(args.a), load(args.b)
t0 = A[0][0] if A else 0
rows = []
for ns, pa in A:
    if (ns - t0) * 1e-9 < args.skip_s or (ns - t0) * 1e-9 > args.until_s or not B:
        continue
    nb, pb = min(B, key=lambda x: abs(x[0] - ns))
    if abs(nb - ns) * 1e-9 > args.max_dt_s:
        continue
    a, b = np.load(pa), np.load(pb)
    res = float(a["resolution"])
    assert abs(res - float(b["resolution"])) < 1e-9, "resolution differs"
    # B resampled onto A's grid: origins follow the robot and differ by fractions of a cell (bilinear; NaN outside B).
    dx = (float(b["origin"][0]) - float(a["origin"][0])) / res
    dy = (float(b["origin"][1]) - float(a["origin"][1])) / res
    M = np.float32([[1, 0, dx], [0, 1, dy]])
    warp = lambda im: cv2.warpAffine(im.astype(np.float32), M, im.shape[::-1], flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=np.nan)
    ea, ca = a["elevation"], a["costmap"]
    eb, cb = warp(b["elevation"]), warp(b["costmap"])
    ok = np.isfinite(eb) & np.isfinite(cb)
    ok[:2], ok[-2:], ok[:, :2], ok[:, -2:] = False, False, False, False
    de, dc = np.abs(ea - eb)[ok], np.abs(ca - cb)[ok]
    unobs = np.bincount(np.round(ca[0]).astype(int).clip(0, 255)).argmax()  # value on the (unobserved) border row
    ua, ub = (np.round(ca) == unobs)[ok], (np.abs(cb - unobs) < 0.5)[ok]
    rows.append(dict(t=(ns - t0) * 1e-9, dt=(nb - ns) * 1e-9, shift=(round(dx, 2), round(dy, 2)), e_mean=de.mean(), e_p95=np.percentile(de, 95), e_in2=(de < 0.02).mean(),
                     c_mean=dc.mean(), c_in1=(dc < 1).mean(), unobs_a=ua.mean(), unobs_b=ub.mean(), unobs_mismatch=(ua != ub).mean()))
good = [r for r in rows if r]
if args.list:
    for r in good:
        print(f"t={r['t']:7.3f} shift={r['shift']} e_mean={r['e_mean']*1e3:7.2f}mm in2={r['e_in2']:.3f} c_mean={r['c_mean']:.3f} unobs_mm={r['unobs_mismatch']:.4f}")
print(f"{args.a}  vs  {args.b}: {len(good)} map pairs")
if good:
    for k in ("dt", "e_mean", "e_p95", "e_in2", "c_mean", "c_in1", "unobs_a", "unobs_b", "unobs_mismatch"):
        v = np.array([r[k] for r in good])
        print(f"  {k:15s} mean {v.mean():9.4f}  p50 {np.median(v):9.4f}  worst {(v.min() if k.endswith(('in2', 'in1')) else v.max()):9.4f}")
