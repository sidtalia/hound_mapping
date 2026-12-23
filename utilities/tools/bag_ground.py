#!/usr/bin/env python3
"""Bag lidar ground for the terrain GP, with the EKF height drift removed.
usage: bag_ground.py BAG_DIR SIGNALS.npz DEP.npz ALIGN.json OUT.npz [--band 0.5] [--cell 0.10] [--rmax 20]

Per scan: move the (already deskewed) cloud to the world frame (EKF pose, static TF, ALIGN yaw/origin) and keep
returns within --wide m of the 3DEP ground around that scan's median offset (drops walls, canopy, people).
Height correction of the odom frame: z_world = z + z0 + plane(E, N) + b(t), fitted by alternating robust least squares
on all kept returns: the plane is the odom-frame tilt, b(t) the slow EKF height drift (per-scan offsets smoothed
over 5 s). Returns within --band m of 3DEP after the correction are reduced per --cell cell to a low percentile
(ground under grass), the median and the spread.
ALIGN.json: {"yaw_deg", "origin_en": [E, N], "ref_lat", "ref_lon"}; world = local east/north/up metres at ref.
Output keys: cell_en [M,2], z_p20, z_p50, z_mad, n (per cell); scan_t, scan_bias, scan_n, b_smooth (per scan); plane, z0.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from rosbags.highlevel import AnyReader
from scipy.interpolate import LinearNDInterpolator
from scipy.ndimage import median_filter
from scipy.spatial.transform import Rotation, Slerp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bag"), ap.add_argument("signals"), ap.add_argument("dep"), ap.add_argument("align"), ap.add_argument("out")
    ap.add_argument("--band", type=float, default=0.3, help="final ground band around 3DEP after correction (m)")
    ap.add_argument("--wide", type=float, default=0.8, help="first selection band (m)")
    ap.add_argument("--cell", type=float, default=0.10)
    ap.add_argument("--rmax", type=float, default=20.0)
    ap.add_argument("--rmin", type=float, default=0.8)
    a = ap.parse_args()
    S, D, A = np.load(a.signals), np.load(a.dep), json.load(open(a.align))
    th = np.radians(A["yaw_deg"])
    R2 = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    o = np.array(A["origin_en"])
    g = D["classification"] == 2
    dep = LinearNDInterpolator(np.stack([D["x_e"][g], D["y_e"][g]], 1), D["z"][g])
    te, pe, qe = S["ekf/t"], S["ekf/pos"], S["ekf/quat"]
    slerp = Slerp(te, Rotation.from_quat(qe[:, [1, 2, 3, 0]]))
    # Odom z has an arbitrary origin: first find the constant offset on the first 20 scans, then the band is meaningful.
    z0 = None
    T_bl = None
    scan_t, scan_bias, scan_n, keep_cell, keep_z, keep_scan, keep_zw = [], [], [], [], [], [], []
    with AnyReader([Path(a.bag)]) as r:
        conns = [c for c in r.connections if c.topic in ("/livox/cloud", "/tf_static")]
        for c, _, raw in r.messages(connections=conns):
            m = r.deserialize(raw, c.msgtype)
            if c.topic == "/tf_static":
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
            p = p[np.isfinite(rng) & (rng > a.rmin) & (rng < a.rmax)]
            T = np.eye(4)
            T[:3, :3] = slerp([t]).as_matrix()[0]
            T[:3, 3] = [np.interp(t, te, pe[:, i]) for i in range(3)]
            w = p @ (T @ T_bl)[:3, :3].T + (T @ T_bl)[:3, 3]
            en = w[:, :2] @ R2.T + o
            zd = dep(en)
            ok = np.isfinite(zd)
            en, z, zd = en[ok], w[ok, 2], zd[ok]
            if z0 is None:
                z0_try = np.median(zd - z)
                if len(scan_t) < 20:
                    scan_t.append(t); scan_bias.append(z0_try); scan_n.append(0)
                    continue
                z0 = np.median(scan_bias)
                scan_t, scan_bias, scan_n = [], [], []
            res = zd - (z + z0)
            c0 = np.median(res[np.abs(res) < a.wide]) if (np.abs(res) < a.wide).any() else 0.0
            band = np.abs(res - c0) < a.wide
            if band.sum() < 50:
                continue
            scan_t.append(t); scan_n.append(int(band.sum()))
            keep_cell.append(en[band].astype(np.float32))
            keep_z.append((zd[band] - (z[band] + z0)).astype(np.float32))  # residual to 3DEP
            keep_scan.append(np.full(band.sum(), len(scan_t) - 1, np.int32))
            keep_zw.append((z[band] + z0).astype(np.float32))
    scan_t = np.array(scan_t)
    en = np.concatenate(keep_cell).astype(np.float64)
    res = np.concatenate(keep_z).astype(np.float64)
    sc = np.concatenate(keep_scan)
    zw = np.concatenate(keep_zw)
    ns = len(scan_t)
    X = np.c_[np.ones(len(en)), en]
    plane, b = np.zeros(3), np.zeros(ns)
    w = np.ones(len(en), bool)
    for it in range(8):  # alternate: plane | per-scan offsets, trimmed at 3 robust sigma
        r = res - b[sc]
        plane = np.linalg.lstsq(X[w], r[w], rcond=None)[0]
        r2 = res - X @ plane
        sums = np.bincount(sc[w], r2[w], minlength=ns)
        cnt = np.bincount(sc[w], minlength=ns)
        raw = np.where(cnt > 0, sums / np.maximum(cnt, 1), 0.0)
        raw -= raw.mean()  # the plane owns the constant
        b = median_filter(raw, size=51, mode="nearest")
        b = np.convolve(np.pad(b, 12, mode="edge"), np.ones(25) / 25, mode="valid")
        e = res - X @ plane - b[sc]
        s_rob = 1.4826 * np.median(np.abs(e[w]))
        w = np.abs(e) < max(3 * s_rob, 0.05)
    scan_bias = raw
    print(f"plane: offset {plane[0]:+.3f} m, slope E {np.degrees(np.arctan(plane[1])):+.3f} deg, N {np.degrees(np.arctan(plane[2])):+.3f} deg; "
          f"b(t) range {b.min():+.3f}..{b.max():+.3f} m; robust residual sigma {s_rob:.3f} m")
    e = res - X @ plane - b[sc]
    keep = np.abs(e) < a.band
    z = (zw + X @ plane + b[sc])[keep].astype(np.float32)  # corrected world height of kept returns
    cell = np.floor(en[keep] / a.cell).astype(np.int32)
    key = cell[:, 0].astype(np.int64) * 1_000_000 + cell[:, 1]
    order = np.argsort(key, kind="stable")
    key, z, cell = key[order], z[order], cell[order]
    starts = np.flatnonzero(np.r_[True, key[1:] != key[:-1]])
    ends = np.r_[starts[1:], len(key)]
    n = ends - starts
    p20 = np.array([np.percentile(z[s:e], 20) for s, e in zip(starts, ends)], np.float32)
    p50 = np.array([np.median(z[s:e]) for s, e in zip(starts, ends)], np.float32)
    mad = np.array([1.4826 * np.median(np.abs(z[s:e] - m)) for (s, e), m in zip(zip(starts, ends), p50)], np.float32)
    cen = (cell[starts] + 0.5) * a.cell
    np.savez_compressed(a.out, cell_en=cen.astype(np.float32), z_p20=p20, z_p50=p50, z_mad=mad, n=n.astype(np.int32),
                        scan_t=scan_t, scan_bias=scan_bias, scan_n=np.array(scan_n), b_smooth=b, z0=z0, plane=plane, cell=a.cell)
    print(f"z0 {z0:.3f} m; {ns} scans; kept {keep.mean():.2f} of band returns; {len(n)} ground cells of {a.cell} m, "
          f"median {np.median(n):.0f} returns/cell")


if __name__ == "__main__":
    main()
