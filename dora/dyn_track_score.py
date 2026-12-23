#!/usr/bin/env python3
"""Score dyn_track output (dyn_track_offline.py npz) against the injected agents' ground truth.
usage: dyn_track_score.py TRACKS.npz GT_ODOM.npz LIDAR_DELTA.npz SIGNALS.npz [--match-m 1.0] [--obs-s 1.0] [--range 12]
GT agents count as observable at a scan when injected lidar points hit them within the last obs_s seconds and they are
within range m of the robot. Confirmed tracks are matched to the alive GT agents (Hungarian, same class, match_m).
Reports: recall over observable agents, position / speed / heading error of matches, ID switches, unmatched confirmed
tracks (false or real people in the bag), and dynamic-layer coverage of observable agents' footprints."""
import argparse

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.transform import Rotation, Slerp

ap = argparse.ArgumentParser()
ap.add_argument("tracks"), ap.add_argument("gt"), ap.add_argument("delta"), ap.add_argument("signals")
ap.add_argument("--match-m", type=float, default=1.0), ap.add_argument("--obs-s", type=float, default=1.0)
ap.add_argument("--range", type=float, default=12.0)
a = ap.parse_args()

R_ = np.load(a.tracks)
stamps, TR, cls_names = R_["stamps"], R_["tracks"], list(R_["classes"])
G = np.load(a.gt)
gt_t, st, size, gtypes = G["t"], G["state"], G["size"], G["types"]
D = np.load(a.delta)
S = np.load(a.signals)
te, pe = S["ekf/t"], S["ekf/pos"]
sl = Slerp(te, Rotation.from_quat(S["ekf/quat"][:, [1, 2, 3, 0]]))
R_bl = Rotation.from_euler("xyz", [179.96, -13.25, 0.94], degrees=True)  # base_link -> livox_frame (bag /tf_static)
p_bl = np.array([0.1056, 0.0225, 0.1057])
NA = len(gtypes)
gidx = lambda ts: np.clip(np.round((ts - gt_t[0]) / 0.01).astype(int), 0, len(gt_t) - 1)  # noqa: E731

# observability: injected points on each agent per scan
dindex = {int(s): i for i, s in enumerate(D["stamp_ns"])}
dstamps = D["stamp_ns"].astype(np.int64)
hits = np.zeros((len(stamps), NA))
for k, sns in enumerate(stamps):
    i = dindex.get(int(sns))
    if i is None:  # stamps of another sensor (local maps): the nearest injected scan within 60 ms
        j = int(np.clip(np.searchsorted(dstamps, sns), 1, len(dstamps) - 1))
        j = j if abs(dstamps[j] - sns) < abs(dstamps[j - 1] - sns) else j - 1
        if abs(dstamps[j] - sns) > 60_000_000:
            continue
        i = j
    pts = np.concatenate([D["rep_xyz"][D["rep_off"][i]:D["rep_off"][i + 1]], D["add_xyz"][D["add_off"][i]:D["add_off"][i + 1]]])
    if not len(pts):
        continue
    tm = sns * 1e-9 + 0.05
    Rb = sl(np.clip(tm, te[0], te[-1]))
    pb = np.array([np.interp(tm, te, pe[:, j]) for j in range(3)])
    P = (Rb * R_bl).apply(pts) + Rb.apply(p_bl) + pb
    gi = gidx(tm)
    for n in range(NA):
        if np.isfinite(st[n, gi, 0]):
            rad = size[n, 0] if gtypes[n] == "person" else 0.5 * np.hypot(size[n, 0], size[n, 1])
            hits[k, n] = np.sum(np.hypot(P[:, 0] - st[n, gi, 0], P[:, 1] - st[n, gi, 1]) < rad + 0.3)
ts_s = stamps * 1e-9
seen_recent = np.zeros_like(hits, bool)
for k in range(len(stamps)):
    j0 = np.searchsorted(ts_s, ts_s[k] - a.obs_s)
    seen_recent[k] = hits[j0:k + 1].max(0) >= 3

n_obs = n_hit = 0
err_p, err_v, err_h, id_sw = [], [], [], 0
last_id = {}
unmatched_track_scans = 0
unmatched_ids = set()
first_seen, first_track = {}, {}
for k, sns in enumerate(stamps):
    tm = ts_s[k] + 0.05
    gi = gidx(tm)
    rob = np.array([np.interp(tm, te, pe[:, j]) for j in range(2)])
    rows = TR[(TR[:, 0] == k) & (TR[:, 3] == 1)]
    alive = [n for n in range(NA) if np.isfinite(st[n, gi, 0]) and np.hypot(*(st[n, gi, :2] - rob)) < a.range]
    obs = [n for n in alive if seen_recent[k, n]]
    for n in obs:
        first_seen.setdefault(n, ts_s[k])
    C = np.full((len(rows), len(alive)), 1e6)
    for i, r in enumerate(rows):
        for j, n in enumerate(alive):
            if cls_names[int(r[2])] == gtypes[n]:
                d = np.hypot(r[4] - st[n, gi, 0], r[5] - st[n, gi, 1])
                if d < a.match_m:
                    C[i, j] = d
    match = {}
    if C.size:
        for i, j in zip(*linear_sum_assignment(C)):
            if C[i, j] < 1e5:
                match[alive[j]] = rows[i]
    matched_rows = {int(r[1]) for r in match.values()}
    for r in rows:
        if int(r[1]) not in matched_rows:
            unmatched_track_scans += 1
            unmatched_ids.add(int(r[1]))
    n_obs += len(obs)
    n_hit += sum(1 for n in obs if n in match)
    for n, r in match.items():
        first_track.setdefault(n, ts_s[k])
        err_p.append(np.hypot(r[4] - st[n, gi, 0], r[5] - st[n, gi, 1]))
        gv = st[n, gi, 4]
        err_v.append(r[7] - abs(gv))
        if abs(gv) > 0.5 and r[7] > 0.5:
            err_h.append(abs((r[6] - st[n, gi, 3] + np.pi) % (2 * np.pi) - np.pi))
        if n in last_id and last_id[n] != int(r[1]):
            id_sw += 1
        last_id[n] = int(r[1])

err_p, err_v, err_h = map(np.array, (err_p, err_v, err_h))
print(f"{len(stamps)} scans; GT agents observable (>=3 injected points in the last {a.obs_s} s, < {a.range} m): {n_obs} agent-scans")
print(f"recall (observable agent has a confirmed track within {a.match_m} m): {n_hit / max(n_obs, 1) * 100:.1f} %")
print(f"position error: RMSE {np.sqrt(np.mean(err_p ** 2)):.3f} m, median {np.median(err_p):.3f}, p95 {np.percentile(err_p, 95):.3f}  ({len(err_p)} matches)")
print(f"speed error (track - GT): mean {err_v.mean():+.3f}, RMSE {np.sqrt(np.mean(err_v ** 2)):.3f} m/s")
if len(err_h):
    print(f"heading error (moving, > 0.5 m/s): median {np.degrees(np.median(err_h)):.1f} deg, p95 {np.degrees(np.percentile(err_h, 95)):.1f} deg")
print(f"ID switches: {id_sw}   agents tracked: {len(last_id)} of {len(first_seen)} observable")
lat = [first_track[n] - first_seen[n] for n in first_track if n in first_seen]
if lat:
    print(f"time from first observable to first confirmed match: median {np.median(lat):.2f} s, max {np.max(lat):.2f} s")
print(f"unmatched confirmed tracks: {len(unmatched_ids)} tracks, {unmatched_track_scans / 10:.1f} track-s "
      "(real people / cars in the bag, or false)")

# dynamic layer: coverage of observable agents' footprints
if "occ" in R_ and len(R_["occ"]):
    cov_now, cov_any, nfp, n_ag, n_cen = 0, 0, 0, 0, 0
    res = float(R_["occ_res"])
    for occ, ons, org in zip(R_["occ"], R_["occ_stamp"], R_["occ_origin"]):
        k = min(np.searchsorted(stamps, ons), len(stamps) - 1)
        tm = ons * 1e-9
        gi = gidx(tm)
        rob = np.array([np.interp(tm, te, pe[:, j]) for j in range(2)])
        Hh, Ww = occ.shape
        X = org[0] + (np.arange(Ww) + 0.5) * res
        Y = org[1] + (np.arange(Hh) + 0.5) * res
        for n in range(NA):
            if not (np.isfinite(st[n, gi, 0]) and seen_recent[k, n]) or np.hypot(*(st[n, gi, :2] - rob)) > a.range:
                continue
            cx, cy, yaw = st[n, gi, 0], st[n, gi, 1], st[n, gi, 3]
            rr = 0.5 * np.hypot(size[n, 0], size[n, 1]) + res
            i0, i1 = np.searchsorted(X, cx - rr), np.searchsorted(X, cx + rr)
            j0, j1 = np.searchsorted(Y, cy - rr), np.searchsorted(Y, cy + rr)
            if i0 >= i1 or j0 >= j1:
                continue
            XX, YY = np.meshgrid(X[i0:i1] - cx, Y[j0:j1] - cy)
            if gtypes[n] == "person":
                fp = XX ** 2 + YY ** 2 <= size[n, 0] ** 2
            else:
                c_, s_ = np.cos(yaw), np.sin(yaw)
                fp = (np.abs(c_ * XX + s_ * YY) <= size[n, 0] / 2) & (np.abs(-s_ * XX + c_ * YY) <= size[n, 1] / 2)
            w = occ[j0:j1, i0:i1]
            nfp += fp.sum()
            cov_now += (w[fp] == 255).sum()
            cov_any += (w[fp] > 0).sum()
            n_ag += 1
            n_cen += w[fp].max(initial=0) > 0
    print(f"dynamic layer at the local maps: observable agents' footprint cells covered: now-layer {cov_now / max(nfp, 1) * 100:.0f} %, "
          f"any {cov_any / max(nfp, 1) * 100:.0f} %; agents touched by the layer {n_cen} of {n_ag}  (static map: ~4 % of cells)")
