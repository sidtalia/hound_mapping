#!/usr/bin/env python3
"""Block-bootstrap 95% CIs of the wheel-truth errors saved by prior_kf_proto.py.
usage: kf_bootstrap.py KF.npz [KF_B.npz] [--block 10] [--n 1000] [--seed 0]
Resamples blocks of --block s of bag time (frames inside a block are correlated). With KF_B, also the Kalman difference
B - A on observed path cells (same frames and cells in both runs).
"""
import argparse

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("a")
ap.add_argument("b", nargs="?")
ap.add_argument("--block", type=float, default=10.0)
ap.add_argument("--n", type=int, default=1000)
ap.add_argument("--seed", type=int, default=0)
ar = ap.parse_args()
rng = np.random.default_rng(ar.seed)
Z = np.load(ar.a)
ZB = np.load(ar.b) if ar.b else None
rmse = lambda v: np.sqrt(np.mean(v ** 2))
rstd = lambda v: 1.4826 * np.median(np.abs(v - np.median(v)))
for key, names in (("ahead", ["inpaint", "prior", "kalman"]), ("observed", ["live", "prior", "kalman"])):
    t = Z[f"wheel_{key}_t"]
    blk = ((t - t.min()) // ar.block).astype(int)
    ub = np.unique(blk)
    idx = {u: np.flatnonzero(blk == u) for u in ub}
    picks = [np.concatenate([idx[u] for u in rng.choice(ub, len(ub))]) for _ in range(ar.n)]
    E = {n: Z[f"wheel_{key}_{n}"] for n in names}
    if ZB is not None:
        E["kalman B"] = ZB[f"wheel_{key}_kalman"]
    print(f"{key}: {len(ub)} blocks of {ar.block:.0f} s")
    for n, e in E.items():
        r = [rmse(e[p]) for p in picks]
        s = [rstd(e[p]) for p in picks]
        print(f"  {n:9s} rmse {rmse(e):.3f} [{np.percentile(r, 2.5):.3f}, {np.percentile(r, 97.5):.3f}]  "
              f"robust std {rstd(e):.3f} [{np.percentile(s, 2.5):.3f}, {np.percentile(s, 97.5):.3f}]  p95 {np.percentile(np.abs(e), 95):.3f}")
    if ZB is not None:
        d = [rmse(E["kalman B"][p]) - rmse(E["kalman"][p]) for p in picks]
        print(f"  kalman B - A rmse {rmse(E['kalman B']) - rmse(E['kalman']):+.3f} [{np.percentile(d, 2.5):+.3f}, {np.percentile(d, 97.5):+.3f}]")
