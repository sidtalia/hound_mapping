#!/usr/bin/env python3
"""Mean YOLOE column_max per world map cell over the dora feature frames (input to structure_class.py).
usage: yoloe_colmax_world.py FRAMES_DIR MAP.npz ALIGN.json OUT.npz [--min 0.02]

Each frame's column_max (C x H x W, odom frame) is sampled at the MAP grid cells (world -> odom with ALIGN, nearest).
A frame counts for a cell when any channel exceeds --min there. Output: E, N, mean (C x grid, NaN where never seen),
count (frames per cell), channels.
"""
import argparse
import glob
import json

import numpy as np

ap = argparse.ArgumentParser()
for k in ("frames", "map", "align", "out"):
    ap.add_argument(k)
ap.add_argument("--min", type=float, default=0.02)
a = ap.parse_args()
M, A = np.load(a.map), json.load(open(a.align))
E, N = M["E"], M["N"]
GE, GN = np.meshgrid(E, N)
th = np.radians(A["yaw_deg"])
c, s = np.cos(th), np.sin(th)
o = np.array(A["origin_en"])
ox, oy = c * (GE - o[0]) + s * (GN - o[1]), -s * (GE - o[0]) + c * (GN - o[1])
S, C, chan = None, np.zeros(GE.shape, np.float32), None
for f in sorted(glob.glob(f"{a.frames}/*.npz")):
    d = np.load(f)
    org, rs = d["origin"], float(d["resolution"])
    cm = d["column_max"].astype(np.float32)
    H, W = cm.shape[1:]
    ii = np.round((oy - org[1]) / rs - 0.5).astype(int)
    jj = np.round((ox - org[0]) / rs - 0.5).astype(int)
    ok = (ii >= 0) & (ii < H) & (jj >= 0) & (jj < W)
    v = np.zeros((cm.shape[0],) + GE.shape, np.float32)
    v[:, ok] = cm[:, ii[ok], jj[ok]]
    has = v.max(0) > a.min
    S = np.zeros_like(v) if S is None else S
    S[:, has] += v[:, has]
    C[has] += 1
    chan = [str(x) for x in d["channels"]]
mean = np.where(C > 0, S / np.maximum(C, 1), np.nan)
np.savez_compressed(a.out, E=E, N=N, mean=mean.astype(np.float16), count=C, channels=np.array(chan))
print(f"{len(glob.glob(f'{a.frames}/*.npz'))} frames; cells seen {np.mean(C > 0):.2f} of the grid")
