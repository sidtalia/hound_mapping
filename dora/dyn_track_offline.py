#!/usr/bin/env python3
"""Reference run of dyn_track.DynTracker on a desktop (no dora, no nvblox): replays the bag's lidar (+ an injected
lidar_delta), odometry and /tf_static, recorded mask_bits (as mask_bits_player.py: available at stamp + latency) and
the local maps a run_bag_dora.sh run saved (maps/<ns>.npz, ~1 Hz; available at stamp + 0.1 s) in time order.
usage: dyn_track_offline.py BAG MASK_DIR MAPS_DIR OUT.npz [--delta lidar_delta.npz] [--latency 0.07] [--duration S]
OUT.npz: per scan the tracks (rows: scan, id, cls, confirmed, x y yaw v w, pos_sigma, z, height), the detections
(rows: scan, cls, x, y, yaw, n, src 0 mask / 1 gate, track), scan stamps, per-stage timings, and the dynamic layer at
every local map (occ u8 + origin)."""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from rosbags.highlevel import AnyReader

sys.path.insert(0, str(Path(__file__).parent))
from dyn_track import CLASS_NAMES, DynTracker  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("bag"), ap.add_argument("masks"), ap.add_argument("maps"), ap.add_argument("out")
ap.add_argument("--delta"), ap.add_argument("--latency", type=float, default=0.07), ap.add_argument("--duration", type=float, default=0)
a = ap.parse_args()

D = None
if a.delta:
    z = np.load(a.delta)
    D = {k: z[k] for k in ("rep_off", "rep_idx", "rep_xyz", "add_off", "add_xyz", "add_time")}
    D["index"] = {int(s): i for i, s in enumerate(z["stamp_ns"])}

meta = json.load(open(Path(a.masks) / "meta.json"))
mfiles = sorted(Path(a.masks).glob("[0-9]*.npz"))
mstamp = np.array([float(np.load(f)["stamp"]) for f in mfiles])
mq = sorted(zip(mstamp + a.latency, mfiles))
maps = sorted((int(p.stem) * 1e-9 + 0.1, p) for p in Path(a.maps, "maps").glob("*.npz"))


def mask_body(f):
    z = np.load(f)
    cams, i = [], 0
    while f"cam{i}_name" in z:
        p = f"cam{i}_"
        c = {"name": str(z[p + "name"]), "stamp": float(z[p + "stamp"]), "K": z[p + "K"]}
        if p + "inst" in z:
            c["inst"] = z[p + "inst"]
        cams.append(c)
        i += 1
    return {"channels": meta["channels"], "cameras": cams}


trk = DynTracker()


def handle(results, call_ms):
    """results of the scans that became ready in one call; the call's time goes to its first scan"""
    for sns, dets, tim in results:
        k = len(stamps)
        stamps.append(sns)
        timing.append(dict(tim, total_ms=call_ms))
        call_ms = 0.0
        A = trk.track_arrays()
        for j in range(len(A["id"])):
            T_rows.append([k, A["id"][j], A["cls"][j], A["confirmed"][j], *A["state"][j], A["pos_sigma"][j], A["z"][j], A["height"][j]])
        for d in dets:
            D_rows.append([k, CLASS_NAMES.index(d["cls"]), d["xy"][0], d["xy"][1], d["yaw"], d["n"], d["src"] == "gate", d.get("track", -1)])
        if k % 300 == 0:
            print(f"scan {k}: {len(A['id'])} tracks ({int(A['confirmed'].sum())} confirmed), {len(dets)} dets", flush=True)


T_rows, D_rows, stamps, timing, occs = [], [], [], [], []
mi = pi = 0
t_wall = time.time()
with AnyReader([Path(a.bag)]) as r:
    want = {"/livox/cloud", "/ekf/odometry", "/tf_static"}
    conns = [c for c in r.connections if c.topic in want]
    t_end = r.start_time + int(a.duration * 1e9) if a.duration else r.end_time
    for c, t, raw in r.messages(connections=conns, stop=t_end):
        ts = t * 1e-9
        while mi < len(mq) and mq[mi][0] <= ts:
            t0 = time.perf_counter()
            handle(trk.on_mask_bits(mask_body(mq[mi][1])), (time.perf_counter() - t0) * 1e3)
            mi += 1
        while pi < len(maps) and maps[pi][0] <= ts:
            m = np.load(maps[pi][1])
            trk.on_local_map(maps[pi][0] - 0.1, m["origin"], float(m["resolution"]), m["elevation"])
            occ = trk.dynamic_layer(maps[pi][0] - 0.1, m["origin"], float(m["resolution"]), m["elevation"].shape[1], m["elevation"].shape[0])
            occs.append((int(maps[pi][1].stem), m["origin"][:2].astype(np.float64), occ))
            pi += 1
        msg = r.deserialize(raw, c.msgtype)
        if c.topic == "/tf_static":
            trk.on_static_tf([{"parent": x.header.frame_id, "child": x.child_frame_id,
                               "pose": np.array([x.transform.translation.x, x.transform.translation.y, x.transform.translation.z,
                                                 x.transform.rotation.w, x.transform.rotation.x, x.transform.rotation.y,
                                                 x.transform.rotation.z])} for x in msg.transforms])
        elif c.topic == "/ekf/odometry":
            p, q = msg.pose.pose.position, msg.pose.pose.orientation
            trk.on_odometry(msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9, [p.x, p.y, p.z, q.w, q.x, q.y, q.z])
        else:
            sns = msg.header.stamp.sec * 1_000_000_000 + msg.header.stamp.nanosec
            f = {x.name: x.offset for x in msg.fields}
            buf = np.frombuffer(msg.data, np.uint8).reshape(-1, msg.point_step)
            col = lambda k: np.ascontiguousarray(buf[:, f[k]:f[k] + 4]).view("<f4")[:, 0]  # noqa: E731
            pts = np.stack([col("x"), col("y"), col("z")], 1)
            tm = col("time") if "time" in f else None
            if D is not None and sns in D["index"]:
                i = D["index"][sns]
                pts = pts.copy()
                pts[D["rep_idx"][D["rep_off"][i]:D["rep_off"][i + 1]]] = D["rep_xyz"][D["rep_off"][i]:D["rep_off"][i + 1]]
                b0, b1 = D["add_off"][i], D["add_off"][i + 1]
                if b1 > b0:
                    pts = np.concatenate([pts, D["add_xyz"][b0:b1]])
                    tm = np.concatenate([tm, D["add_time"][b0:b1]]) if tm is not None else None
            t0 = time.perf_counter()
            handle(trk.on_lidar(sns, msg.header.frame_id, pts, tm), (time.perf_counter() - t0) * 1e3)

keys = sorted({k for t in timing for k in t})
tim = np.array([[t.get(k, np.nan) for k in keys] for t in timing], np.float64)
np.savez_compressed(a.out, stamps=np.array(stamps, np.int64), tracks=np.array(T_rows, np.float64).reshape(-1, 12),
                    dets=np.array(D_rows, np.float64).reshape(-1, 8), timing=tim, timing_keys=np.array(keys),
                    occ=np.array([o[2] for o in occs]), occ_stamp=np.array([o[0] for o in occs], np.int64),
                    occ_origin=np.array([o[1] for o in occs]), occ_res=0.05, classes=np.array(CLASS_NAMES))
print(f"done: {len(stamps)} scans in {time.time() - t_wall:.0f} s wall")
for k in keys:
    col = tim[:, keys.index(k)]
    print(f"  {k:18s} mean {np.nanmean(col):7.2f}  p95 {np.nanpercentile(col, 95):7.2f}  max {np.nanmax(col):7.2f}")
