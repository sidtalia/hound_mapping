#!/usr/bin/env python3
"""Draw the structure voxels over the bag's camera images, to check structure classes by eye.
usage: project_structures.py BAG_DIR SIGNALS.npz FEATURES.npz OUT.png --times 20,60,100 [--color intensity|sca|...]
                             [--labels CLASS.npz] [--cams camera_front,camera_left,camera_right] [--rmax 12]
                             [--zbuf BAG_LIDAR_INT.npz] [--dpi 70]

FEATURES.npz: structure_features.py output (xyz_odom). Each voxel is moved into the camera with the EKF pose at the image
stamp and the bag's /tf_static (base_link -> <cam>_link -> <cam>_color_frame -> <cam>_color_optical_frame), drawn far to
near as a 3x3 dot. --zbuf: all lidar voxels (aggregate_lidar.py output) fill a depth buffer (4x4 px blocks, min
depth, 3x3 min filter) and a structure voxel is drawn only within 0.3 m + 5% of its depth of it (hides voxels behind walls and bushes). Colour: a feature (viridis) or, with --labels, the voxel class of structure_class.py
(label per voxel, names, colors). One row per time, one column per camera.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from rosbags.highlevel import AnyReader
from scipy.spatial.transform import Rotation, Slerp


def tf(t, q):  # q = (x, y, z, w)
    T = np.eye(4)
    T[:3, :3] = Rotation.from_quat(q).as_matrix()
    T[:3, 3] = t
    return T


ap = argparse.ArgumentParser()
for k in ("bag", "signals", "features", "out"):
    ap.add_argument(k)
ap.add_argument("--times", required=True, help="bag seconds from the first EKF stamp, comma list")
ap.add_argument("--color", default="intensity")
ap.add_argument("--vmin", type=float, default=None)
ap.add_argument("--vmax", type=float, default=None)
ap.add_argument("--labels", default=None)
ap.add_argument("--cams", default="camera_front,camera_left,camera_right")
ap.add_argument("--rmax", type=float, default=12.0)
ap.add_argument("--zbuf", default=None)
ap.add_argument("--dpi", type=int, default=70)
a = ap.parse_args()
S, F = np.load(a.signals), np.load(a.features)
te, pe, qe = S["ekf/t"], S["ekf/pos"], S["ekf/quat"]
sl = Slerp(te, Rotation.from_quat(qe[:, [1, 2, 3, 0]]))
times = [te[0] + float(x) for x in a.times.split(",")]
cams = a.cams.split(",")
P = np.c_[F["xyz_odom"].astype(np.float64), np.ones(len(F["xyz_odom"]))]
if a.labels:
    L = np.load(a.labels)
    lab, names, cols = L["label"], [str(x) for x in L["names"]], L["colors"]
    rgb = cols[lab]
    keep_vox = lab >= 0
else:
    v = F[a.color].astype(np.float64)
    vmin = np.percentile(v, 2) if a.vmin is None else a.vmin
    vmax = np.percentile(v, 98) if a.vmax is None else a.vmax
    rgb = plt.get_cmap("viridis")(np.clip((v - vmin) / (vmax - vmin + 1e-12), 0, 1))[:, :3]
    keep_vox = np.ones(len(v), bool)
ZB = None
if a.zbuf:
    ZB = np.c_[np.load(a.zbuf)["xyz"].astype(np.float64), np.ones(len(np.load(a.zbuf)["xyz"]))]

parent, K, imgs = {}, {}, {}
want = {f"/{c}/color/image_raw": c for c in cams}
best = {(c, i): (np.inf, None) for c in cams for i in range(len(times))}
with AnyReader([Path(a.bag)]) as r:
    cons = [c for c in r.connections if c.topic == "/tf_static" or c.topic in want or c.topic in [f"/{x}/color/camera_info" for x in cams]]
    for c, t_rx, raw in r.messages(connections=cons):
        if c.topic in want:
            t = t_rx * 1e-9
            near = [i for i in range(len(times)) if abs(t - times[i]) < best[(want[c.topic], i)][0] and abs(t - times[i]) < 0.5]
            if not near:
                continue
        m = r.deserialize(raw, c.msgtype)
        if c.topic == "/tf_static":
            for tr in m.transforms:
                tt, rr = tr.transform.translation, tr.transform.rotation
                parent[tr.child_frame_id] = (tr.header.frame_id, tf([tt.x, tt.y, tt.z], [rr.x, rr.y, rr.z, rr.w]))
        elif c.topic.endswith("camera_info"):
            K[c.topic.split("/")[1]] = np.array(m.k).reshape(3, 3)
        else:
            cam = want[c.topic]
            ts = m.header.stamp.sec + 1e-9 * m.header.stamp.nanosec
            img = np.frombuffer(m.data, np.uint8).reshape(m.height, m.width, -1)[:, :, :3]
            if m.encoding.lower().startswith("bgr"):
                img = img[:, :, ::-1]
            for i in range(len(times)):
                if abs(ts - times[i]) < best[(cam, i)][0]:
                    best[(cam, i)] = (abs(ts - times[i]), (ts, img.copy()))


def chain(frame):  # T_base_frame
    T = np.eye(4)
    while frame != "base_link":
        p, Tp = parent[frame]
        T = Tp @ T
        frame = p
    return T


fig, axes = plt.subplots(len(times), len(cams), figsize=(6.4 * len(cams), 3.8 * len(times)), squeeze=False)
for i in range(len(times)):
    for jc, cam in enumerate(cams):
        ax = axes[i, jc]
        ax.axis("off")
        got = best[(cam, i)][1]
        if got is None:
            continue
        ts, img = got
        T_ob = tf([np.interp(ts, te, pe[:, k]) for k in range(3)], sl([ts]).as_quat()[0])
        T_oc = T_ob @ chain(f"{cam}_color_optical_frame")
        pc = (np.linalg.inv(T_oc) @ P.T).T[:, :3]
        ok = keep_vox & (pc[:, 2] > 0.3) & (np.linalg.norm(pc, axis=1) < a.rmax)
        uv = (K[cam] @ pc[ok].T).T
        uv = uv[:, :2] / uv[:, 2:]
        h, w = img.shape[:2]
        inb = (uv[:, 0] >= 1) & (uv[:, 0] < w - 1) & (uv[:, 1] >= 1) & (uv[:, 1] < h - 1)
        if ZB is not None:
            from scipy.ndimage import grey_erosion
            zc = (np.linalg.inv(T_oc) @ ZB.T).T[:, :3]
            zc = zc[(zc[:, 2] > 0.3) & (np.linalg.norm(zc, axis=1) < a.rmax + 3)]
            zuv = (K[cam] @ zc.T).T
            zuv = zuv[:, :2] / zuv[:, 2:]
            zin = (zuv[:, 0] >= 0) & (zuv[:, 0] < w) & (zuv[:, 1] >= 0) & (zuv[:, 1] < h)
            bs = 4
            buf = np.full((h // bs + 1, w // bs + 1), np.inf)
            np.minimum.at(buf, ((zuv[zin, 1] // bs).astype(int), (zuv[zin, 0] // bs).astype(int)), zc[zin, 2])
            buf = grey_erosion(buf, size=(3, 3))
            dep = pc[ok][:, 2]
            inb &= dep <= buf[(uv[:, 1] // bs).clip(0, buf.shape[0] - 1).astype(int), (uv[:, 0] // bs).clip(0, buf.shape[1] - 1).astype(int)] + 0.3 + 0.05 * dep
        order = np.argsort(-pc[ok][inb, 2])  # far first, near drawn last
        u, vv = uv[inb][order].astype(int).T
        col = rgb[ok][inb][order]
        out = img.astype(np.float64) / 255 * 0.55
        for du in (-1, 0, 1):
            for dv in (-1, 0, 1):
                out[vv + dv, u + du] = col
        ax.imshow(np.clip(out, 0, 1))
        ax.set_title(f"{cam}  t = {ts - te[0]:.1f} s", fontsize=9)
title = f"voxels coloured by {a.color}" if not a.labels else "  ".join(f"{n}" for n in names)
if a.labels:
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color=cols[k], label=names[k]) for k in range(len(names))], loc="upper center", ncol=len(names))
else:
    fig.suptitle(f"{title} ({vmin:.2f} .. {vmax:.2f})")
plt.tight_layout(rect=(0, 0, 1, 0.97))
plt.savefig(a.out, dpi=a.dpi)
print("saved", a.out)
