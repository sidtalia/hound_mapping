#!/usr/bin/env python3
"""Prototype: per-cell Kalman measurement update of the prior elevation with the live dora local_map, offline.
usage: prior_kf_proto.py FRAMES_DIR PRIOR_GP.npz ALIGN.json GROUND.npz SIGNALS.npz BAG_DIR OUT.npz [--sigma-h 0.5] [--r auto]
                         [--gate 0]

State per prior cell: x0 = prior elevation, P0 = GP posterior std^2 + (sigma_h * |slope|)^2 (registration error on slopes).
Each live frame k gives a measurement z_k (dora elevation moved to the world frame with the alignment, the odom tilt
plane and the height drift b(t) - the stand-in for the robot's map matcher) with noise R on the cells it observed.
The live BEV is already a filtered estimate (TSDF), so every frame updates the PRIOR state once (x0, P0 -> x_k, P_k);
updates are not chained over frames, which would count the same TSDF data again and again.
Observed mask: --obs observed (default) = the mapper's own observed layer (frames from runs with the "observed" output);
--obs feature = YOLOE floor weight > 0, i.e. a TSDF floor voxel a camera painted (older dumps without the layer);
--obs lidar = lidar ground hits so far within 15 m (too generous, includes inpainted cells).
R: 'auto' = var(z - x0) - mean(P0) on observed cells of all frames (a moment estimate); 'range' = the same moment
estimate per 3 m bin of distance to the robot (a stand-in for the TSDF weight, which the dumps do not carry), linear
in between; else a number (m).
Outlier gate (--gate K, 0 = off, the default): a live measurement whose innovation |z - x0| exceeds K * sqrt(P0 + R) is
rejected and the cell keeps the prior state (x0, P0). Rejects live outliers; it also rejects real changes that are
larger than the gate, so it is a switch, not always on.

Scores (lookahead: what the map says about a cell before the robot observes it):
  cells unobserved at frame k and observed at a later frame; truth = live elevation at the last frame that observed it.
  compare dora's inpainted elevation at k, the prior, and the Kalman posterior at k.
  observed cells: live vs posterior vs prior against the truth at the last frame (later TSDF = better estimate).
Independent truth (WHEEL): the ground under the car where it later drove (EKF base_link height - 0.42 m with the drift
correction; noise ~2-3 cm, the 'wheel_ground' samples of the GP map). Scored per frame for path cells within the radius
that the car reaches >= 2 s later, split into not-yet-observed and observed.
"""
import argparse
import glob
import json
from pathlib import Path

import numpy as np
from rosbags.highlevel import AnyReader
from scipy.interpolate import RegularGridInterpolator
from scipy.spatial.transform import Rotation, Slerp

ap = argparse.ArgumentParser()
for k in ("frames", "prior", "align", "ground", "signals", "bag", "out"):
    ap.add_argument(k)
ap.add_argument("--sigma-h", type=float, default=0.5)
ap.add_argument("--r", default="auto")
ap.add_argument("--radius", type=float, default=15.0)
ap.add_argument("--gate", type=float, default=0.0, help="innovation gate in standard deviations (0 = off)")
ap.add_argument("--obs", default="observed", choices=["observed", "feature", "lidar"],
                help="observed mask: feature = YOLOE floor weight > 0 (a TSDF floor voxel painted by a camera; the dumps have "
                     "no observed mask), lidar = lidar ground hits so far within the radius (too generous: includes inpainted cells)")
ap.add_argument("--struct", default=None, help="structure map (structures.py output): score ground cells only (struct dilated 0.3 m excluded)")
a = ap.parse_args()
PR, A, G, S = np.load(a.prior), json.load(open(a.align)), np.load(a.ground), np.load(a.signals)
E, N = PR["E"], PR["N"]
x0 = PR["z"].astype(np.float64)
res = float(E[1] - E[0])
dzy, dzx = np.gradient(x0, res)
P0 = PR["std"].astype(np.float64) ** 2 + (a.sigma_h * np.hypot(dzx, dzy)) ** 2
th = np.radians(A["yaw_deg"])
c, s = np.cos(th), np.sin(th)
o = np.array(A["origin_en"])
pl, z0 = G["plane"], float(G["z0"])
GE, GN = np.meshgrid(E, N)
# world cell centres -> odom xy (inverse of xy_world = R xy_odom + o)
ox_odom = c * (GE - o[0]) + s * (GN - o[1])
oy_odom = -s * (GE - o[0]) + c * (GN - o[1])
z_corr_static = z0 + pl[0] + pl[1] * GE + pl[2] * GN  # z_world = z_odom + this + b(t)

# ---- lidar first-hit time per prior cell (ground band), for the observed mask
te, pe, qe = S["ekf/t"], S["ekf/pos"], S["ekf/quat"]
sl = Slerp(te, Rotation.from_quat(qe[:, [1, 2, 3, 0]]))
first_hit = np.full(x0.shape, np.inf)
T_bl = None
with AnyReader([Path(a.bag)]) as r:
    cons = [cc for cc in r.connections if cc.topic in ("/livox/cloud", "/tf_static")]
    for cc, _, raw in r.messages(connections=cons):
        m = r.deserialize(raw, cc.msgtype)
        if cc.topic == "/tf_static":
            for tr in m.transforms:
                if tr.header.frame_id == "base_link" and tr.child_frame_id == "livox_frame":
                    tt, rr = tr.transform.translation, tr.transform.rotation
                    T_bl = np.eye(4)
                    T_bl[:3, :3] = Rotation.from_quat([rr.x, rr.y, rr.z, rr.w]).as_matrix()
                    T_bl[:3, 3] = [tt.x, tt.y, tt.z]
            continue
        if T_bl is None:
            continue
        t = m.header.stamp.sec + 1e-9 * m.header.stamp.nanosec
        if t < te[0] or t > te[-1]:
            continue
        f = {x.name: x.offset for x in m.fields}
        buf = np.frombuffer(m.data, np.uint8).reshape(-1, m.point_step)
        p = np.stack([np.ascontiguousarray(buf[:, f[k]:f[k] + 4]).view("<f4")[:, 0] for k in "xyz"], 1).astype(np.float64)
        rng = np.linalg.norm(p, axis=1)
        pb = p @ T_bl[:3, :3].T + T_bl[:3, 3]
        ok = (rng > 0.8) & (rng < a.radius) & (pb[:, 2] < -0.25)  # near-ground returns (base_link is 0.42 m up)
        T = np.eye(4)
        T[:3, :3] = sl([t]).as_matrix()[0]
        T[:3, 3] = [np.interp(t, te, pe[:, i]) for i in range(3)]
        w = pb[ok] @ T[:3, :3].T + T[:3, 3]
        en = np.c_[c * w[:, 0] - s * w[:, 1], s * w[:, 0] + c * w[:, 1]] + o
        i = np.round((en[:, 1] - N[0]) / res).astype(int)
        j = np.round((en[:, 0] - E[0]) / res).astype(int)
        g = (i >= 0) & (i < len(N)) & (j >= 0) & (j < len(E))
        np.minimum.at(first_hit, (i[g], j[g]), t)

# ---- live frames on the prior grid
fs = sorted(glob.glob(str(Path(a.frames) / "*.npz")), key=lambda q: int(Path(q).stem))
frames = []
for fpath in fs:
    d = np.load(fpath)
    t = int(d["stamp_ns"]) * 1e-9
    org, rs = d["origin"], float(d["resolution"])
    el = d["elevation"].astype(np.float64)
    H, Wd = el.shape
    gx = org[0] + (np.arange(Wd) + 0.5) * rs
    gy = org[1] + (np.arange(H) + 0.5) * rs
    live = RegularGridInterpolator((gy, gx), el, bounds_error=False, fill_value=np.nan)(np.stack([oy_odom, ox_odom], -1))
    live = live + z_corr_static + np.interp(t, G["scan_t"], G["b_smooth"])
    robot = np.array([np.interp(t, te, pe[:, i]) for i in range(2)])
    robot_w = np.array([c * robot[0] - s * robot[1], s * robot[0] + c * robot[1]]) + o
    inside = np.isfinite(live) & (np.hypot(GE - robot_w[0], GN - robot_w[1]) < a.radius)
    if a.obs == "observed":
        ob = RegularGridInterpolator((gy, gx), d["observed"].astype(np.float32), method="nearest", bounds_error=False, fill_value=0.0)(
            np.stack([oy_odom, ox_odom], -1))
        obs = inside & (ob > 0)
    elif a.obs == "feature":
        wgt = RegularGridInterpolator((gy, gx), d["weight"].astype(np.float32), method="nearest", bounds_error=False, fill_value=0.0)(
            np.stack([oy_odom, ox_odom], -1))
        obs = inside & (wgt > 0)
    else:
        obs = inside & (first_hit <= t)
    frames.append((t, live, inside, obs, np.hypot(GE - robot_w[0], GN - robot_w[1])))
print(f"{len(frames)} live frames, {frames[-1][0] - frames[0][0]:.1f} s; observed cells per frame median {np.median([f[3].sum() for f in frames]):.0f}")

# ---- R (moment estimate) and the Kalman update
_gm = np.ones(x0.shape, bool)
if a.struct:
    from scipy.ndimage import binary_dilation
    _gm = ~binary_dilation(np.load(a.struct)["struct"] > 0.1, iterations=int(round(0.3 / res)))
d_all = np.concatenate([(f[1] - x0)[f[3] & _gm] for f in frames])
p_all = np.concatenate([P0[f[3] & _gm] for f in frames])
r_all = np.concatenate([f[4][f[3] & _gm] for f in frames])
med = np.median(d_all)
mom = lambda m: max(np.var(d_all[m & (np.abs(d_all - med) < 0.5)]) - np.mean(p_all[m]), 1e-4)
if a.r == "auto":
    R = mom(np.ones(len(d_all), bool))
    R_of = lambda rng: R
elif a.r == "range":
    edges = np.arange(0.0, a.radius + 3.0, 3.0)
    mids = 0.5 * (edges[:-1] + edges[1:])
    rb = np.array([mom((r_all >= lo) & (r_all < hi)) if np.sum((r_all >= lo) & (r_all < hi)) > 200 else np.nan
                   for lo, hi in zip(edges[:-1], edges[1:])])
    good = np.isfinite(rb)
    print("R by range: " + "  ".join(f"{m:.1f} m: {np.sqrt(v):.3f}" for m, v in zip(mids[good], rb[good])))
    R_of = lambda rng: np.interp(rng, mids[good], rb[good])
    R = float(np.mean(R_of(r_all)))
else:
    R = float(a.r) ** 2
    R_of = lambda rng: R
print(f"live - prior on observed cells: median {med:+.3f} m, robust std {1.4826 * np.median(np.abs(d_all - med)):.3f} m; "
      f"mean P0 {np.sqrt(np.mean(p_all)):.3f} m (as std); R = {np.sqrt(R):.3f} m (as std, mean)")


def update(live, obs, rng=None):
    Rk = R_of(rng) if rng is not None else R
    if a.gate > 0:
        obs = obs & (np.abs(live - x0) <= a.gate * np.sqrt(P0 + Rk))
    K = np.where(obs, P0 / (P0 + Rk), 0.0)
    x = x0 + K * np.where(obs, live - x0, 0.0)
    P = (1 - K) * P0
    return x, P


# ---- scores
ground_only = np.ones(x0.shape, bool)
if a.struct:
    from scipy.ndimage import binary_dilation
    st = np.load(a.struct)["struct"]
    ground_only = ~binary_dilation(st > 0.1, iterations=int(round(0.3 / res)))
    print(f"scoring ground cells only: {ground_only.mean():.2f} of the grid")
truth = np.full(x0.shape, np.nan)
last_obs_t = np.full(x0.shape, -np.inf)
for t, live, inside, obs, _ in frames:
    truth[obs] = live[obs]
    last_obs_t[obs] = t
rows = {"inpaint (dora)": [], "prior": [], "kalman": []}
rows_obs = {"live": [], "prior": [], "kalman": []}
# wheel truth: path samples -> cells, time the car is there
wp, wz = PR["path_en"], PR["wheel_ground"].astype(np.float64)
w_t = te[::10]  # path samples = every 10th EKF pose (gp_terrain.py)
assert len(w_t) == len(wp)
wi = np.clip(np.round((wp[:, 1] - N[0]) / res).astype(int), 0, len(N) - 1)
wj = np.clip(np.round((wp[:, 0] - E[0]) / res).astype(int), 0, len(E) - 1)
rows_w = {k: {"inpaint (dora)" if k == "ahead" else "live": [], "prior": [], "kalman": []} for k in ("ahead", "observed")}
rows_w_t = {"ahead": [], "observed": []}  # frame time of each per-frame error array (block bootstrap)
for k, (t, live, inside, obs, rng) in enumerate(frames[:-10]):
    x, P = update(live, obs, rng)
    later = (w_t > t + 2.0) & inside[wi, wj]
    for key, m in (("ahead", later & ~obs[wi, wj]), ("observed", later & obs[wi, wj])):
        if m.sum() > 5:
            ii, jj = wi[m], wj[m]
            rows_w[key]["inpaint (dora)" if key == "ahead" else "live"].append(live[ii, jj] - wz[m])
            rows_w[key]["prior"].append(x0[ii, jj] - wz[m])
            rows_w[key]["kalman"].append(x[ii, jj] - wz[m])
            rows_w_t[key].append(np.full(m.sum(), t))
    ahead = inside & ~obs & (last_obs_t > t + 2.0) & np.isfinite(truth) & ground_only  # unobserved now, observed >= 2 s later
    if ahead.sum() > 50:
        rows["inpaint (dora)"].append(live[ahead] - truth[ahead])
        rows["prior"].append(x0[ahead] - truth[ahead])
        rows["kalman"].append(x[ahead] - truth[ahead])
    seen = obs & (last_obs_t > t + 2.0) & ground_only
    if seen.sum() > 50:
        rows_obs["live"].append(live[seen] - truth[seen])
        rows_obs["prior"].append(x0[seen] - truth[seen])
        rows_obs["kalman"].append(x[seen] - truth[seen])


def stats(v):
    v = np.concatenate(v)
    md = np.median(v)
    return f"n {len(v):8d}  bias {md:+.3f}  rmse {np.sqrt(np.mean(v ** 2)):.3f}  robust std {1.4826 * np.median(np.abs(v - md)):.3f}  p95 |err| {np.percentile(np.abs(v), 95):.3f} m"


print("LOOKAHEAD (cells not yet observed, truth = their later live elevation):")
for k, v in rows.items():
    print(f"  {k:16s} {stats(v)}")
print("OBSERVED NOW (truth = the later, longer-integrated live elevation):")
for k, v in rows_obs.items():
    print(f"  {k:16s} {stats(v)}")
for key, title in (("ahead", "WHEEL TRUTH, path cells not yet observed"), ("observed", "WHEEL TRUTH, path cells observed now")):
    print(f"{title} (truth = ground under the car when it drives there later):")
    for k, v in rows_w[key].items():
        if v:
            print(f"  {k:16s} {stats(v)}")
if a.gate > 0:
    rej = [np.mean(np.abs(f[1] - x0)[f[3] & _gm] > a.gate * np.sqrt(P0 + R_of(f[4]))[f[3] & _gm]) for f in frames]
    print(f"gate {a.gate} sigma: rejected {np.mean(rej):.3f} of the observed ground cells per frame (median {np.median(rej):.3f})")
x, P = update(frames[-1][1], frames[-1][3], frames[-1][4])
wheel_err = {f"wheel_{key}_{k.split()[0]}": np.concatenate(v) for key in rows_w for k, v in rows_w[key].items() if v}
wheel_err.update({f"wheel_{key}_t": np.concatenate(v) for key, v in rows_w_t.items() if v})
np.savez_compressed(a.out, **wheel_err, E=E, N=N, x0=x0.astype(np.float32), P0=P0.astype(np.float32), x_last=x.astype(np.float32),
                    P_last=P.astype(np.float32), R=R, truth=truth.astype(np.float32))
