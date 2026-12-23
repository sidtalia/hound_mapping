#!/usr/bin/env python3
"""Fuse 3DEP ground and the bag's lidar ground into one terrain with a two-scale Gaussian process.
usage: gp_terrain.py DEP.npz GROUND.npz SIGNALS.npz ALIGN.json OUT.npz [--sources both|dep|bag] [--res 0.05] [--pad 12]

Model: z(x) = plane(x) + f1(x) + f2(x) + noise, f1 ~ GP(Matern 5/2, long scale), f2 ~ GP(Matern 5/2, short scale).
Two stages (standard approximation of the summed kernel):
  1. f1 from 3DEP ground points + the bag ground averaged to 1 m blocks, exact GP.
  2. f2 from the stage-1 residuals of the bag's 10 cm ground cells + 3DEP points, local GPs on 2 m tiles (1 m margin).
Noise per source and point: 3DEP  s_dep^2 + (sigma_h * |grad z|)^2   (vertical accuracy + registration error on slopes)
                            bag   s_bag^2 + mad^2 / n                 (floor: grass, residual drift + cell spread)
Hyperparameters (scales, length scales, s_dep, s_bag) maximise the log marginal likelihood on random subsets.
The 3DEP datum is shifted onto the bag datum by the median difference first (the bag is what the wheels touched).
Wheel-contact heights (corrected EKF z - base_link height) are not used in any fit: they score the result.
Output: grid (E, N) at --res over the path bbox + --pad m: mean z, std, and the validation numbers.
"""
import argparse
import json

import numpy as np
from scipy.interpolate import LinearNDInterpolator, RegularGridInterpolator
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

SIGMA_H = 0.5        # m, horizontal registration uncertainty of 3DEP vs the bag (alignment check: ~0.5-1 m)
BASE_HEIGHT = 0.42   # m, base_link above ground on the big hound (Sid, 2026-12-17)


def matern52(A, B, s, ell):
    r = cdist(A, B) * (np.sqrt(5.0) / ell)
    return s * s * (1.0 + r + r * r / 3.0) * np.exp(-r)


def nlml(theta, X, y, noise_fn, rng_idx):
    """Negative log marginal likelihood summed over subsets. theta = log [s, ell, s_dep, s_bag]."""
    s, ell, s_dep, s_bag = np.exp(theta)
    tot = 0.0
    for idx in rng_idx:
        K = matern52(X[idx], X[idx], s, ell) + np.diag(noise_fn(idx, s_dep, s_bag))
        try:
            c = cho_factor(K, lower=True)
        except np.linalg.LinAlgError:
            return 1e12
        al = cho_solve(c, y[idx])
        tot += 0.5 * y[idx] @ al + np.log(np.diag(c[0])).sum() + 0.5 * len(idx) * np.log(2 * np.pi)
    return tot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dep"), ap.add_argument("ground"), ap.add_argument("signals"), ap.add_argument("align"), ap.add_argument("out")
    ap.add_argument("--sources", default="both", choices=["both", "dep", "bag"])
    ap.add_argument("--res", type=float, default=0.05)
    ap.add_argument("--pad", type=float, default=12.0)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    D, G, S, A = np.load(a.dep), np.load(a.ground), np.load(a.signals), json.load(open(a.align))

    # ---- path (validation) and domain
    th = np.radians(A["yaw_deg"])
    R2 = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    te, pe = S["ekf/t"][::10], S["ekf/pos"][::10]
    path = pe[:, :2] @ R2.T + A["origin_en"]
    zc = pe[:, 2] + float(G["z0"]) + G["plane"][0] + path @ G["plane"][1:] + np.interp(te, G["scan_t"], G["b_smooth"])
    wheel_ground = zc - BASE_HEIGHT
    lo, hi = path.min(0) - a.pad, path.max(0) + a.pad
    inside = lambda P, m=3.0: np.all((P >= lo - m) & (P <= hi + m), axis=1)

    # ---- data
    g = (D["classification"] == 2)
    Pd = np.stack([D["x_e"][g], D["y_e"][g]], 1)
    zd = D["z"][g].astype(np.float64)
    keep = inside(Pd)
    Pd, zd = Pd[keep], zd[keep]
    Pb = G["cell_en"].astype(np.float64)
    zb, madb, nb = G["z_p20"].astype(np.float64), G["z_mad"].astype(np.float64), G["n"].astype(np.float64)
    keep = inside(Pb) & (nb >= 3)
    Pb, zb, madb, nb = Pb[keep], zb[keep], madb[keep], nb[keep]
    dep_lin = LinearNDInterpolator(Pd, zd)
    off = np.nanmedian(dep_lin(Pb) - zb)
    zd = zd - off
    # 3DEP slope for its registration noise term (1 m smoothed surface)
    gx = np.arange(lo[0] - 3, hi[0] + 3, 1.0); gy = np.arange(lo[1] - 3, hi[1] + 3, 1.0)
    GX, GY = np.meshgrid(gx, gy)
    Z1 = dep_lin(np.stack([GX.ravel(), GY.ravel()], 1)).reshape(GX.shape) - off
    Z1 = np.where(np.isfinite(Z1), Z1, np.nanmean(Z1))
    dzy, dzx = np.gradient(Z1, 1.0)
    slope_d = RegularGridInterpolator((gy, gx), np.hypot(dzx, dzy), bounds_error=False, fill_value=0.0)(Pd[:, ::-1])
    print(f"data: 3DEP {len(Pd)} ground points (datum shift {off:+.3f} m onto the bag), bag {len(Pb)} cells of 0.1 m; sources = {a.sources}")

    use_d, use_b = a.sources in ("both", "dep"), a.sources in ("both", "bag")

    # ---- plane mean
    Pall = np.vstack([Pd] * use_d + [Pb] * use_b)
    zall = np.r_[zd if use_d else [], zb if use_b else []]
    Xp = np.c_[np.ones(len(Pall)), Pall]
    plane = np.linalg.lstsq(Xp, zall, rcond=None)[0]
    pm = lambda P: plane[0] + P @ plane[1:]

    # ---- stage 1: long scale. Bag reduced to 1 m blocks.
    blk = np.floor(Pb / 1.0).astype(np.int64)
    kb = blk[:, 0] * 100000 + blk[:, 1]
    uk, inv = np.unique(kb, return_inverse=True)
    cntb = np.bincount(inv)
    Pb1 = np.stack([np.bincount(inv, Pb[:, 0]) / cntb, np.bincount(inv, Pb[:, 1]) / cntb], 1)
    zb1 = np.bincount(inv, zb) / cntb
    varb1 = np.maximum(np.bincount(inv, zb * zb) / cntb - zb1 ** 2, 0) / cntb  # variance of the block mean
    X1 = np.vstack([Pd] * use_d + [Pb1] * use_b)
    y1 = np.r_[zd if use_d else [], zb1 if use_b else []] - pm(X1)
    src1 = np.r_[np.zeros(len(Pd) * use_d), np.ones(len(Pb1) * use_b)]
    base1 = np.r_[(SIGMA_H * slope_d) ** 2 if use_d else [], varb1 if use_b else []]
    noise1 = lambda idx, sd, sb: np.where(src1[idx] == 0, sd * sd, sb * sb) + base1[idx]
    subsets = [rng.choice(len(X1), min(1500, len(X1)), replace=False) for _ in range(4)]
    r1 = minimize(nlml, np.log([0.5, 8.0, 0.05, 0.05]), args=(X1, y1, noise1, subsets), method="L-BFGS-B",
                  bounds=[(np.log(0.01), np.log(5)), (np.log(1.0), np.log(60)), (np.log(0.005), np.log(0.5)), (np.log(0.005), np.log(0.5))])
    s1, l1, sd1, sb1 = np.exp(r1.x)
    print(f"stage 1 (long): scale {s1:.3f} m, length {l1:.2f} m, s_dep {sd1:.3f} m, s_bag(1 m block) {sb1:.3f} m; n = {len(X1)}")
    K1 = matern52(X1, X1, s1, l1) + np.diag(noise1(np.arange(len(X1)), sd1, sb1))
    c1 = cho_factor(K1, lower=True)
    alpha1 = cho_solve(c1, y1)

    def stage1(P, want_var=False):
        Ks = matern52(P, X1, s1, l1)
        m = Ks @ alpha1
        if not want_var:
            return m
        v = s1 * s1 - np.einsum("ij,ji->i", Ks, cho_solve(c1, Ks.T))
        return m, np.maximum(v, 0)

    # stage-1 field on a 0.25 m grid, bilinear to the output grid
    cg_x = np.arange(lo[0] - 3.5, hi[0] + 3.75, 0.25); cg_y = np.arange(lo[1] - 3.5, hi[1] + 3.75, 0.25)
    CX, CY = np.meshgrid(cg_x, cg_y)
    Pc = np.stack([CX.ravel(), CY.ravel()], 1)
    m1c, v1c = np.zeros(len(Pc)), np.zeros(len(Pc))
    for i in range(0, len(Pc), 4000):
        m1c[i:i + 4000], v1c[i:i + 4000] = stage1(Pc[i:i + 4000], True)
    f1 = RegularGridInterpolator((cg_y, cg_x), m1c.reshape(CX.shape))
    v1 = RegularGridInterpolator((cg_y, cg_x), v1c.reshape(CX.shape))

    # ---- stage 2: short scale on residuals, local tiles
    X2 = np.vstack([Pd] * use_d + [Pb] * use_b)
    z2 = np.r_[zd if use_d else [], zb if use_b else []]
    y2 = z2 - pm(X2) - f1(X2[:, ::-1])
    src2 = np.r_[np.zeros(len(Pd) * use_d), np.ones(len(Pb) * use_b)]
    base2 = np.r_[(SIGMA_H * slope_d) ** 2 if use_d else [], (madb ** 2 / nb) if use_b else []]
    noise2 = lambda idx, sd, sb: np.where(src2[idx] == 0, sd * sd, sb * sb) + base2[idx]
    tree2 = cKDTree(X2)
    patches = []
    for _ in range(12):  # random 5 m patches where data exist
        cidx = tree2.query_ball_point(X2[rng.integers(len(X2))], 2.5)
        if len(cidx) > 1800:
            cidx = list(rng.choice(cidx, 1800, replace=False))
        patches.append(np.array(cidx))
    r2 = minimize(nlml, np.log([0.05, 0.5, 0.05, 0.02]), args=(X2, y2, noise2, patches), method="L-BFGS-B",
                  bounds=[(np.log(0.002), np.log(1)), (np.log(0.05), np.log(5)), (np.log(0.005), np.log(0.5)), (np.log(0.003), np.log(0.5))])
    s2, l2, sd2, sb2 = np.exp(r2.x)
    print(f"stage 2 (short): scale {s2:.3f} m, length {l2:.2f} m, s_dep {sd2:.3f} m, s_bag {sb2:.3f} m")

    ox = np.arange(lo[0], hi[0] + 1e-9, a.res); oy = np.arange(lo[1], hi[1] + 1e-9, a.res)
    OX, OY = np.meshgrid(ox, oy)
    m2 = np.zeros(OX.shape); v2 = np.full(OX.shape, s2 * s2)
    tile, margin = 2.0, 1.0
    allnoise = noise2(np.arange(len(X2)), sd2, sb2)
    for tx in np.arange(lo[0], hi[0], tile):
        for ty in np.arange(lo[1], hi[1], tile):
            cx, cy = tx + tile / 2, ty + tile / 2
            idx = np.array(tree2.query_ball_point([cx, cy], tile / 2 * np.sqrt(2) + margin))
            jx = (ox >= tx) & (ox < tx + tile); jy = (oy >= ty) & (oy < ty + tile)
            if not jx.any() or not jy.any() or len(idx) == 0:
                continue
            if len(idx) > 2500:
                idx = idx[np.argsort(np.hypot(*(X2[idx] - [cx, cy]).T))[:2500]]
            K = matern52(X2[idx], X2[idx], s2, l2) + np.diag(allnoise[idx])
            c = cho_factor(K, lower=True)
            Q = np.stack(np.meshgrid(ox[jx], oy[jy]), -1).reshape(-1, 2)
            Ks = matern52(Q, X2[idx], s2, l2)
            m2[np.ix_(jy, jx)] = (Ks @ cho_solve(c, y2[idx])).reshape(jy.sum(), jx.sum())
            v2[np.ix_(jy, jx)] = np.maximum(s2 * s2 - np.einsum("ij,ji->i", Ks, cho_solve(c, Ks.T)), 0).reshape(jy.sum(), jx.sum())

    Pg = np.stack([OY.ravel(), OX.ravel()], 1)
    mean = pm(np.stack([OX.ravel(), OY.ravel()], 1)).reshape(OX.shape) + f1(Pg).reshape(OX.shape) + m2
    std = np.sqrt(v1(Pg).reshape(OX.shape) + v2)

    # ---- validation on wheel-contact heights (never fitted)
    zmap = RegularGridInterpolator((oy, ox), mean)(path[:, ::-1])
    r = zmap - wheel_ground
    print(f"VALIDATION map - wheel ground ({len(r)} path samples): median {np.median(r):+.3f} m, "
          f"rms about median {np.sqrt(np.mean((r - np.median(r)) ** 2)):.4f} m, p5/p95 {np.percentile(r, 5):+.3f}/{np.percentile(r, 95):+.3f}")
    np.savez_compressed(a.out, E=ox, N=oy, z=mean.astype(np.float32), std=std.astype(np.float32), sources=a.sources,
                        hyper1=[s1, l1, sd1, sb1], hyper2=[s2, l2, sd2, sb2], datum_shift=off, val_resid=r, path_en=path,
                        wheel_ground=wheel_ground, align=json.dumps(A))


if __name__ == "__main__":
    main()
