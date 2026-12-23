#!/usr/bin/env python3
"""Floor classes the column store asserts (positive bits of each cell's ground range = bottom range), on the 10 cm raster
of osm_semantics.py, against the live majority class from that script's npz.
usage: store_semantics.py STORE_DIR OSM_SEMANTICS.npz OUT.png [--zoom-margin 15]
Class of a cell: the first positive floor concept in ORDER (same classes as osm_semantics.py); none if the prior asserts
no floor concept there. Prints a confusion table (rows store, columns live) over cells both have."""
import argparse

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from hound_prior_build.column_store import load_store

ap = argparse.ArgumentParser()
ap.add_argument("store"), ap.add_argument("sem"), ap.add_argument("out")
ap.add_argument("--zoom-margin", type=float, default=15.0)
a = ap.parse_args()

S = np.load(a.sem)
CLASSES = list(S["classes"])
live, res, (E0r, N0r, E1r, N1r) = S["live"], float(S["res"]), S["region"]
meta, d = load_store(a.store)
con = meta["concepts"]
ORDER = [("stairs", "stairs"), ("crosswalk", "crosswalk"), ("road", "road"), ("sidewalk", "sidewalk"),
         ("curb_ramp", "sidewalk"), ("ramp", "sidewalk"), ("floor", "floor"), ("carpet", "floor"), ("water", "water"),
         ("grass", "grass"), ("tall_grass", "grass"), ("mulch", "mulch"), ("dirt", "mulch"), ("gravel", "gravel")]
P = d["palette_logodds"]
row_cls = np.zeros(len(P), np.int16)
for r in range(len(P)):
    for k, c in ORDER:
        if P[r, con.index(k)] > 0:
            row_cls[r] = CLASSES.index(c)
            break
# 10 cm cell centres -> store cells (store row = north from N0)
ny, nx = live.shape
ys, xs = np.mgrid[0:ny, 0:nx]
E = E0r + (xs + 0.5) * res
N = N1r - (ys + 0.5) * res
sc = np.floor((E - meta["E0"]) / meta["res"]).astype(np.int64)
sr = np.floor((N - meta["N0"]) / meta["res"]).astype(np.int64)
ok = (sc >= 0) & (sr >= 0) & (sc < meta["width"]) & (sr < meta["height"])
cell = np.where(ok, sr * meta["width"] + sc, 0)
st = d["start"].astype(np.int64)
has = ok & (st[cell + 1] > st[cell])
bottom = np.where(has, st[cell + 1] - 1, 0)                  # ranges are top first: the last one is the ground range
store = np.where(has, row_cls[d["pal"][bottom]], 0)

both = live > 0
print(f"store asserts a floor class on {np.mean(store[has] > 0) * 100:.1f} % of covered 10 cm cells; "
      f"on {np.mean(store[both] > 0) * 100:.1f} % of live-classed cells")
used = [i for i in range(1, len(CLASSES)) if (live[both] == i).any() or (store[both] == i).any()]
print("store \\ live".ljust(12) + "".join(CLASSES[j][:9].rjust(10) for j in used) + "      n")
for i in [0] + used:
    m = both & (store == i)
    if m.any():
        print(CLASSES[i][:11].ljust(12) + "".join(f"{np.mean(live[m] == j) * 100:9.1f}%" for j in used) + f" {int(m.sum()):6d}")
agree = both & (store == live)
print(f"agreement where both assert a class: {agree.sum() / max((both & (store > 0)).sum(), 1) * 100:.1f} %")

RGB = {"none": (40, 40, 40), "road": (85, 85, 95), "sidewalk": (190, 185, 170), "crosswalk": (245, 245, 245),
       "stairs": (235, 140, 30), "grass": (80, 160, 60), "mulch": (120, 75, 45), "gravel": (165, 150, 120),
       "water": (60, 120, 210), "floor": (215, 190, 145)}
pal = np.array([RGB[c] for c in CLASSES], np.uint8)
yy, xx = np.nonzero(both)
m = int(a.zoom_margin / res)
y0, y1, x0, x1 = max(yy.min() - m, 0), yy.max() + m, max(xx.min() - m, 0), xx.max() + m
Ls = pal[store[y0:y1, x0:x1]].copy()
Ls[~has[y0:y1, x0:x1]] = (0, 0, 0)
Rl = pal[live[y0:y1, x0:x1]].copy()
Rl[~both[y0:y1, x0:x1]] = (20, 20, 20)
B = Ls.copy()
bm = both[y0:y1, x0:x1]
sm = store[y0:y1, x0:x1] > 0
B[bm & sm & (store[y0:y1, x0:x1] != live[y0:y1, x0:x1])] = (220, 40, 40)
B[bm & sm & (store[y0:y1, x0:x1] == live[y0:y1, x0:x1])] = (60, 200, 255)
B[bm & ~sm] = (255, 200, 0)
gap = np.full((y1 - y0, 10, 3), 255, np.uint8)
img = Image.fromarray(np.concatenate([Ls, gap, Rl, gap, B], 1))
img = img.resize((img.width * 3 // 2, img.height * 3 // 2), Image.NEAREST)
dr = ImageDraw.Draw(img)
f = ImageFont.truetype("DejaVuSans.ttf", 22)
w = (x1 - x0 + 10) * 3 // 2
for i, t in enumerate(["prior store (ground range)", "live YOLOE floor class (majority)",
                       "agree cyan / disagree red / prior silent yellow"]):
    dr.text((i * w + 10, 8), t, fill=(255, 255, 0), font=f)
ly = 40
for c in ["road", "sidewalk", "crosswalk", "stairs", "grass", "mulch", "gravel", "floor"]:
    dr.rectangle([10, ly, 26, ly + 16], fill=RGB[c], outline=(0, 0, 0))
    dr.text((32, ly - 2), c, fill=(255, 255, 255), font=f)
    ly += 24
dr.rectangle([10, img.height - 20, 10 + int(10 / res * 1.5), img.height - 14], fill=(255, 255, 255))
dr.text((14, img.height - 46), "10 m", fill=(255, 255, 255), font=f)
img.save(a.out)
print("wrote", a.out)
