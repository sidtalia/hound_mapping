#!/usr/bin/env python3
"""Prototype: grass / paved posterior = material prior (log-odds) + calibrated YOLOE soft-map evidence, offline.
usage: prior_sem_proto.py FRAMES_DIR MATERIAL.npz OSM.json ALIGN.json SIGNALS.npz OUT.json [--split 0.5]
       [--split-mode half|blocks] [--block-s 20] [--mask painted|observed]

Truth: the lidar-intensity material labels (material_map.py, source = lidar, paved/grass only).
Prior: OSM only (landuse=grass -> grass, within 1.5 m of a paved footway -> paved, else none), so the prior is not
built from the truth. Prior log-odds strength L = logit(OSM accuracy on the train frames).
Evidence: the live YOLOE floor features of dora's feature_map (8 channels) on cells with feature weight > 0, moved
to the world frame with the alignment. Calibration: logistic regression features -> P(grass) on the first --split of the
frames (time order), scored on the rest. Evidence log-odds = logit(P) - logit(train base rate) (base rate removed so
the prior is not counted twice). The soft layer is already fused over time, so each frame updates the prior once.
--split-mode blocks: alternate --block-s blocks of bag time between train and test (same places in both; half = time order).
--mask observed (frames with the mapper's observed layer): score every observed lidar-truth cell; where no camera painted
the cell (feature weight 0) YOLOE gives no evidence, so the methods without a prior fall back to the train base rate
and the fused one to the prior. --mask painted (default): only cells with feature weight > 0.
Scores on test frames: accuracy, balanced accuracy, and label flips between consecutive frames per cell for
  raw winner-takes-all (grass vs max of ground/pavement/asphalt), calibrated YOLOE, OSM prior, prior + calibrated YOLOE.
"""
import argparse
import glob
import json
from pathlib import Path

import numpy as np
from matplotlib.path import Path as MPath
from scipy.interpolate import RegularGridInterpolator
from scipy.optimize import minimize
from scipy.spatial import cKDTree

ap = argparse.ArgumentParser()
for k in ("frames", "material", "osm", "align", "signals", "out"):
    ap.add_argument(k)
ap.add_argument("--split", type=float, default=0.5)
ap.add_argument("--split-mode", default="half", choices=["half", "blocks"])
ap.add_argument("--block-s", type=float, default=20.0)
ap.add_argument("--mask", default="painted", choices=["painted", "observed"])
a = ap.parse_args()
MM, O, A = np.load(a.material), json.load(open(a.osm)), json.load(open(a.align))
E, N, lab, src = MM["E"], MM["N"], MM["label"], MM["source"]
truth_ok = (src == 0) & (lab <= 1)  # lidar-decided paved/grass cells
GE, GN = np.meshgrid(E, N)
th = np.radians(A["yaw_deg"])
c, s = np.cos(th), np.sin(th)
o = np.array(A["origin_en"])
ox = c * (GE - o[0]) + s * (GN - o[1])
oy = -s * (GE - o[0]) + c * (GN - o[1])

# OSM prior label: +1 grass, -1 paved, 0 none
lat0, lon0, Re = A["ref_lat"], A["ref_lon"], 6378137.0
to_en = lambda lat, lon: ((lon - lon0) * np.pi / 180 * Re * np.cos(np.radians(lat0)), (lat - lat0) * np.pi / 180 * Re)
pts = np.stack([GE.ravel(), GN.ravel()], 1)
og = np.zeros(len(pts), bool)
segs = []
for el in O["elements"]:
    tg = el.get("tags", {})
    if "geometry" not in el:
        continue
    xy = np.array([to_en(g["lat"], g["lon"]) for g in el["geometry"]])
    if tg.get("landuse") == "grass":
        og |= MPath(xy).contains_points(pts)
    if "highway" in tg and tg.get("surface") in ("asphalt", "concrete", "paving_stones", "paved"):
        segs.append(np.concatenate([np.linspace(p, q, max(2, int(np.linalg.norm(q - p) / 0.2))) for p, q in zip(xy[:-1], xy[1:])]))
dp, _ = cKDTree(np.concatenate(segs)).query(pts)
osm = np.zeros(len(pts))
osm[og] = 1.0
osm[dp < 1.5] = -1.0
osm = osm.reshape(GE.shape)

fs = sorted(glob.glob(str(Path(a.frames) / "*.npz")), key=lambda q: int(Path(q).stem))
chan = None
F, Y, K, CELL, T, PAINT = [], [], [], [], [], []
for k, fpath in enumerate(fs):
    d = np.load(fpath)
    chan = [str(x) for x in d["channels"]]
    org, rs = d["origin"], float(d["resolution"])
    H, Wd = d["weight"].shape
    gx = org[0] + (np.arange(Wd) + 0.5) * rs
    gy = org[1] + (np.arange(H) + 0.5) * rs
    q = np.stack([oy, ox], -1)
    w = RegularGridInterpolator((gy, gx), d["weight"].astype(np.float32), method="nearest", bounds_error=False, fill_value=0.0)(q)
    if a.mask == "observed":
        ob = RegularGridInterpolator((gy, gx), d["observed"].astype(np.float32), method="nearest", bounds_error=False, fill_value=0.0)(q)
        m = (ob > 0) & truth_ok
    else:
        m = (w > 0) & truth_ok
    if m.sum() < 50:
        continue
    feats = np.stack([RegularGridInterpolator((gy, gx), d["floor"][ci].astype(np.float32), method="nearest", bounds_error=False, fill_value=0.0)(q)[m]
                      for ci in range(len(chan))], 1)
    F.append(feats)
    Y.append(lab[m] == 1)
    K.append(np.full(m.sum(), k))
    CELL.append(np.flatnonzero(m.ravel()))
    T.append(np.full(m.sum(), int(d["stamp_ns"]) * 1e-9))
    PAINT.append(w[m] > 0)
F, Y, K, CELL, T, PAINT = (np.concatenate(v) for v in (F, Y, K, CELL, T, PAINT))
if a.split_mode == "half":
    kcut = np.quantile(np.unique(K), a.split)
    tr, te = K <= kcut, K > kcut
else:
    blk = ((T - T.min()) // a.block_s).astype(int)
    tr, te = blk % 2 == 0, blk % 2 == 1
print(f"cells painted by a camera: {PAINT.mean():.2f} of the scored cell-frames")
print(f"channels {chan}; {len(Y)} labelled cell-frames ({tr.sum()} train / {te.sum()} test), grass share train {Y[tr].mean():.2f} test {Y[te].mean():.2f}")

# logistic regression on log features
X = np.log(np.clip(F, 1e-4, 1.0))
X = np.c_[np.ones(len(X)), X]


def nll(wv, Xs, ys):
    z = Xs @ wv
    return np.sum(np.logaddexp(0, z) - ys * z) + 1e-3 * np.sum(wv[1:] ** 2)


fit = tr & PAINT
wfit = minimize(nll, np.zeros(X.shape[1]), args=(X[fit], Y[fit].astype(float)), method="L-BFGS-B").x
base = np.log(Y[tr].mean() / (1 - Y[tr].mean()))
logit_y = np.where(PAINT, X @ wfit, base)
evid = np.where(PAINT, X @ wfit - np.log(Y[fit].mean() / (1 - Y[fit].mean())), 0.0)
osm_c = osm.ravel()[CELL]
acc_osm_tr = np.mean((osm_c[tr] > 0) == Y[tr])[()] if (osm_c[tr] != 0).any() else 0.5
sel = osm_c[tr] != 0
acc_osm_tr = np.mean((osm_c[tr][sel] > 0) == Y[tr][sel])
L = np.log(acc_osm_tr / (1 - acc_osm_tr))
prior_logit = osm_c * L
post = prior_logit + evid
gi, pi, ai = chan.index("grass"), chan.index("pavement"), chan.index("asphalt")
gr = chan.index("ground")
raw = np.where(PAINT, F[:, gi] > np.max(F[:, [pi, ai, gr]], 1), base > 0)


def score(pred, mask):
    y = Y[mask]
    p = pred[mask]
    acc = np.mean(p == y)
    bal = 0.5 * (np.mean(p[y]) + np.mean(~p[~y]))
    # flips: same cell in consecutive test frames
    kk, cc = K[mask], CELL[mask]
    order = np.lexsort((kk, cc))
    cc_o, kk_o, p_o = cc[order], kk[order], p[order]
    same = (cc_o[1:] == cc_o[:-1]) & (kk_o[1:] - kk_o[:-1] <= 2)
    flips = np.mean(p_o[1:][same] != p_o[:-1][same]) if same.any() else np.nan
    return acc, bal, flips


res = {}
print(f"OSM prior strength L = logit({acc_osm_tr:.3f}) = {L:.2f}; calibration weights {np.round(wfit, 2).tolist()}")
for name, pred in (("raw WTA (grass vs ground/pavement/asphalt)", raw), ("calibrated YOLOE", logit_y > 0),
                   ("OSM prior (none -> base rate)", np.where(osm_c != 0, osm_c > 0, base > 0)), ("prior + calibrated YOLOE", post > 0)):
    acc, bal, fl = score(pred, te)
    res[name] = {"acc": acc, "balanced_acc": bal, "flip_rate": fl}
    print(f"  TEST {name:44s} acc {acc:.3f}  balanced {bal:.3f}  flips/cell/frame {fl:.4f}")
json.dump({"args": vars(a), "painted_share": float(PAINT.mean()), "results": res, "L": L, "weights": wfit.tolist(), "channels": chan, "n_train": int(tr.sum()), "n_test": int(te.sum())},
          open(a.out, "w"), indent=1)
