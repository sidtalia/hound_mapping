#!/usr/bin/env python3
"""Aggregate the bag's /livox/cloud into the odom frame with the EKF pose, voxel-downsampled.
usage: aggregate_lidar.py BAG_DIR SIGNALS.npz OUT.npz [--voxel 0.05] [--rmin 0.8] [--rmax 40]

The clouds in this bag are already deskewed to the scan end (SSoT lidar.composite.deskew, reference: end) and stamped
at the scan end, so each cloud is moved with T_odom_base(stamp) * T_base_livox. Output: per voxel the mean point
(xyz, odom frame), the hit count, the index of the first scan that hit it, and the mean and std of the return intensity.
"""
import argparse
from pathlib import Path

import numpy as np
from rosbags.highlevel import AnyReader
from scipy.spatial.transform import Rotation, Slerp


def tf_matrix(t, q_wxyz):
    T = np.eye(4)
    T[:3, :3] = Rotation.from_quat([q_wxyz[1], q_wxyz[2], q_wxyz[3], q_wxyz[0]]).as_matrix()
    T[:3, 3] = t
    return T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bag"), ap.add_argument("signals"), ap.add_argument("out")
    ap.add_argument("--voxel", type=float, default=0.05)
    ap.add_argument("--rmin", type=float, default=0.8, help="drop returns closer than this (the car itself)")
    ap.add_argument("--rmax", type=float, default=40.0)
    a = ap.parse_args()
    s = np.load(a.signals)
    te, pe, qe = s["ekf/t"], s["ekf/pos"], s["ekf/quat"]
    slerp = Slerp(te, Rotation.from_quat(qe[:, [1, 2, 3, 0]]))

    acc = {}  # voxel key -> [sum xyz, count, first scan]
    T_base_livox, n_scan, n_pts = None, 0, 0
    with AnyReader([Path(a.bag)]) as r:
        conns = [c for c in r.connections if c.topic in ("/livox/cloud", "/tf_static")]
        for c, _, raw in r.messages(connections=conns):
            m = r.deserialize(raw, c.msgtype)
            if c.topic == "/tf_static":
                for tr in m.transforms:
                    if tr.header.frame_id == "base_link" and tr.child_frame_id == "livox_frame":
                        tt, rr = tr.transform.translation, tr.transform.rotation
                        T_base_livox = tf_matrix([tt.x, tt.y, tt.z], [rr.w, rr.x, rr.y, rr.z])
                continue
            if T_base_livox is None:
                continue
            t = m.header.stamp.sec + 1e-9 * m.header.stamp.nanosec
            if t < te[0] or t > te[-1]:
                continue
            f = {x.name: x.offset for x in m.fields}
            buf = np.frombuffer(m.data, np.uint8).reshape(-1, m.point_step)
            col = lambda k: np.ascontiguousarray(buf[:, f[k]:f[k] + 4]).view("<f4")[:, 0].astype(np.float64)
            p = np.stack([col(k) for k in "xyz"], 1)
            inten = col("intensity")
            rng = np.linalg.norm(p, axis=1)
            keep = np.isfinite(rng) & (rng > a.rmin) & (rng < a.rmax)
            p, inten = p[keep], inten[keep]
            T = np.eye(4)
            T[:3, :3] = slerp([t]).as_matrix()[0]
            T[:3, 3] = [np.interp(t, te, pe[:, i]) for i in range(3)]
            T = T @ T_base_livox
            w = p @ T[:3, :3].T + T[:3, 3]
            keys, inv = np.unique(np.floor(w / a.voxel).astype(np.int64), axis=0, return_inverse=True)
            sums = np.zeros((len(keys), 5))
            np.add.at(sums, inv.ravel(), np.c_[w, inten, inten ** 2])
            cnt = np.bincount(inv.ravel(), minlength=len(keys))
            for k, sm, cn in zip(map(tuple, keys), sums, cnt):
                v = acc.get(k)
                if v is None:
                    acc[k] = [sm, cn, n_scan]
                else:
                    v[0] = v[0] + sm
                    v[1] += cn
            n_scan += 1
            n_pts += len(w)
            if n_scan % 200 == 0:
                print(f"scan {n_scan}  points {n_pts}  voxels {len(acc)}", flush=True)
    vals = list(acc.values())
    cnt = np.array([v[1] for v in vals])
    mean = np.array([v[0] for v in vals]) / cnt[:, None]
    xyz, imean = mean[:, :3], mean[:, 3]
    istd = np.sqrt(np.maximum(mean[:, 4] - imean ** 2, 0.0))
    first = np.array([v[2] for v in vals])
    np.savez_compressed(a.out, xyz=xyz.astype(np.float32), count=cnt.astype(np.int32), first_scan=first.astype(np.int32),
                        intensity=imean.astype(np.float32), intensity_std=istd.astype(np.float32),
                        voxel=a.voxel, T_base_livox=T_base_livox)
    print(f"{n_scan} scans, {n_pts} points -> {len(xyz)} voxels of {a.voxel} m")


if __name__ == "__main__":
    main()
