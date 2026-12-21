#!/usr/bin/env python3
"""Rosbag -> dora: publishes the inputs hound_mapping needs, as the self-describing messages mapping_dora_node.cpp reads.

  depth_<camera>   camera_frame  depth float32 [H,W] metres (16UC1 mm -> m, like the ROS node), intrinsics f64 [3,3] from the latest camera_info
  image_<camera>   camera_frame  rgb uint8 [H,W,3], intrinsics of the color camera_info (only with "color": true; input of dora_yoloe)
  lidar            lidar_scan    points f32 [N,3], time f32 [N] (PointCloud2 fields x, y, z and time, t or timestamp, as the ROS node)
  odometry         odometry      pose f64 [7] = x y z qw qx qy qz
  vslam_odometry   odometry      cuVSLAM (only with "vslam_topic"): pose, twist f64 [6] = linear, angular in the BODY frame, pose_covariance and
                                 twist_covariance f64 [36]; covariance[0] = -1: unknown
  <imu output>     imu           accel f64 [3], gyro f64 [3] as recorded, orientation f64 [4] = qw qx qy qz (one output per "imu_topics" entry)
  gps              gps_fix       lat, lon (deg), alt (m), status, covariance f64 [9] (only with "gps_topic")
  static_tf        static_tf     all transforms seen so far, re-sent when one changes
  map_clear, save_layer_cake    trigger (empty body) when bag time reaches start + clear_at_s / save_at_s (tests only)
  clock            clock         stamp_ns = bag time reached, CLOCK_HZ times per second of wall time (like ros2 bag play --clock, 40 Hz)

composite_sensing inputs, all off by default:
  {"vslam_topic": "/visual_slam/tracking/odometry", "vslam_twist_frame": "world",
   "imu_topics": {"livox_imu": "/livox/imu", "fcu_imu": "/hound_fcu_control/imu"}, "gps_topic": "/hound_fcu_control/gps/fix"}
vslam_twist_frame: the frame the bag's cuVSLAM twist is in, "body" (default) or "world" (bags from before the camera node fix of
2026-12-29). "world" is rotated to body here and its covariance marked unknown. twist_frame_guard.py checks the flag before playing.

Stamps are the message header stamps (stamp_ns, exact). Messages leave in bag-time order at `speed` x real time
(drive it with a dora timer tick). Config: JSON file named by $HOUND_BAG_SOURCE_CONFIG:
  {"bag": dir, "cameras": ["camera_front", ...], "lidar_topic": "/livox/cloud", "odom_topic": "/ekf/odometry",
   "speed": 1.0, "start_s": 0, "duration_s": 0, "color": false, "loop": false}
loop: at the end, start the same span again. Every stamp of lap k is shifted by the length of the laps before it (+1 s), so
time never goes back for the mapper, and a map_clear is sent at each restart.
Optional input "control": an Arrow string "pause" or "play" (from mask_viewer.py). While paused nothing is sent, the clock included.
Optional "lidar_delta": npz from hound_mujoco tools/dyn_inject.py (injected dynamic agents): for each lidar scan with a
matching header stamp, points rep_idx are replaced by rep_xyz and add_xyz / add_time are appended (livox_frame).
"""
import json
import os
import time
from pathlib import Path

import numpy as np
from dora import Node
from rosbags.highlevel import AnyReader

from perception_models.dora_io import encode
from twist_frame_guard import check_bag, world_to_body

cfg = json.load(open(os.environ["HOUND_BAG_SOURCE_CONFIG"]))
CAMS = list(cfg["cameras"])
LIDAR, ODOM = cfg.get("lidar_topic", "/livox/cloud"), cfg.get("odom_topic", "/ekf/odometry")
VSLAM, GPS, IMUS = cfg.get("vslam_topic"), cfg.get("gps_topic"), cfg.get("imu_topics", {})
TWIST_FRAME = cfg.get("vslam_twist_frame", "body")
SPEED = float(cfg.get("speed", 1.0))
CLOCK_HZ = float(cfg.get("clock_hz", 40.0))
LOOP = bool(cfg.get("loop", False))
BAG_START = None  # bag start time (ns), set when the reader opens
OFFSET = 0  # ns added to every stamp sent: lap k of a looped bag continues the timeline


def stamp_ns(h):
    return int(h.stamp.sec) * 1_000_000_000 + int(h.stamp.nanosec) + OFFSET


def depth_m(m):
    if m.encoding == "16UC1":
        raw = np.frombuffer(m.data, dtype=np.uint16).reshape(m.height, m.step // 2)[:, : m.width]
        return np.ascontiguousarray(raw.astype(np.float32) * np.float32(0.001))  # 0 stays 0
    if m.encoding == "32FC1":
        return np.ascontiguousarray(np.frombuffer(m.data, dtype=np.float32).reshape(m.height, m.step // 4)[:, : m.width])
    raise ValueError(f"depth encoding {m.encoding}")


def rgb(m):
    img = np.frombuffer(m.data, dtype=np.uint8).reshape(m.height, m.step)[:, : m.width * 3].reshape(m.height, m.width, 3)
    if m.encoding == "rgb8":
        return np.ascontiguousarray(img)
    if m.encoding == "bgr8":
        return np.ascontiguousarray(img[:, :, ::-1])
    raise ValueError(f"color encoding {m.encoding}")


def cloud(m):
    f = {x.name: x.offset for x in m.fields}
    n = m.width * m.height
    buf = np.frombuffer(m.data, dtype=np.uint8).reshape(n, m.point_step)
    col = lambda name: np.ascontiguousarray(buf[:, f[name] : f[name] + 4]).view("<f4")[:, 0]
    pts = np.stack([col("x"), col("y"), col("z")], 1).astype(np.float32)
    tf = next((k for k in ("time", "t", "timestamp") if k in f), None)  # same preference as the ROS node's cloudToNvblox
    return pts, (col(tf).astype(np.float32) if tf else None)


DELTA = None
if cfg.get("lidar_delta"):
    _d = np.load(cfg["lidar_delta"])
    DELTA = {k: _d[k] for k in ("rep_off", "rep_idx", "rep_xyz", "add_off", "add_xyz", "add_time")}
    DELTA["index"] = {int(s_): i for i, s_ in enumerate(_d["stamp_ns"])}
    print(f"[bag_source] lidar_delta {cfg['lidar_delta']}: {len(DELTA['index'])} scans, "
          f"{len(DELTA['rep_idx'])} replaced, {len(DELTA['add_xyz'])} added points", flush=True)
delta_applied = 0


def apply_delta(ns, pts, tm):
    """injected agents: replace the points that hit them, append the sky-fill points"""
    global delta_applied
    i = DELTA["index"].get(ns)
    if i is None:
        return pts, tm
    a0, a1 = DELTA["rep_off"][i], DELTA["rep_off"][i + 1]
    pts = pts.copy()
    pts[DELTA["rep_idx"][a0:a1]] = DELTA["rep_xyz"][a0:a1]
    b0, b1 = DELTA["add_off"][i], DELTA["add_off"][i + 1]
    if b1 > b0:
        pts = np.concatenate([pts, DELTA["add_xyz"][b0:b1]])
        if tm is not None:
            tm = np.concatenate([tm, DELTA["add_time"][b0:b1]])
    delta_applied += 1
    return pts, tm


def covariance(c):
    c = np.array(c, np.float64)
    if not c.any():
        c[0] = -1.0  # never filled in: unknown, not perfect
    return c


def build_stream():
    topics = {LIDAR: "lidar", ODOM: "odom", "/tf_static": "tf"}
    if VSLAM:
        topics[VSLAM] = "vslam"
    if GPS:
        topics[GPS] = "gps"
    for out_id, topic in IMUS.items():
        topics[topic] = ("imu", out_id)
    for c in CAMS:
        topics[f"/{c}/depth/image_rect_raw"] = ("depth", c)
        topics[f"/{c}/depth/camera_info"] = ("info", c)
        if cfg.get("color"):
            topics[f"/{c}/color/image_raw"] = ("color", c)
            topics[f"/{c}/color/camera_info"] = ("cinfo", c)
    global BAG_START
    r = AnyReader([Path(cfg["bag"])])
    r.open()
    conns = [c for c in r.connections if c.topic in topics]
    missing = set(topics) - {c.topic for c in conns}
    if missing:
        raise RuntimeError(f"topics not in bag: {sorted(missing)}")
    BAG_START = r.start_time
    t_first = r.start_time + int(float(cfg.get("start_s", 0)) * 1e9)
    t_last = t_first + int(float(cfg["duration_s"]) * 1e9) if cfg.get("duration_s") else r.end_time
    for c, t, raw in r.messages(connections=conns, start=t_first, stop=t_last):
        yield t, topics[c.topic], r.deserialize(raw, c.msgtype)
    r.close()


node = Node()
if VSLAM:
    check_bag(cfg["bag"], VSLAM, TWIST_FRAME)  # raises when the flag does not match the bag
stream, nxt = build_stream(), None
infos, cinfos, tfs = {}, {}, {}
t_bag0, t_wall0, sent, done = None, None, {}, False
last_clock = 0.0
triggers = None  # [(bag time ns, output id)], built once the bag is open
paused, t_pause, t_lap_last, lap = False, 0.0, None, 0


def send(out_id, type_name, body):
    node.send_output(out_id, encode(type_name, body))
    sent[out_id] = sent.get(out_id, 0) + 1


def emit(kind, m):
    if kind == "odom":
        p, q = m.pose.pose.position, m.pose.pose.orientation
        send("odometry", "odometry", {"stamp": stamp_ns(m.header) * 1e-9, "stamp_ns": stamp_ns(m.header), "frame_id": m.header.frame_id,
                                      "pose": np.array([p.x, p.y, p.z, q.w, q.x, q.y, q.z], np.float64)})
    elif kind == "vslam":
        p, q, v, w = m.pose.pose.position, m.pose.pose.orientation, m.twist.twist.linear, m.twist.twist.angular
        lin, twist_cov = np.array([v.x, v.y, v.z], np.float64), covariance(m.twist.covariance)
        if TWIST_FRAME == "world":
            lin = world_to_body(np.array([[q.x, q.y, q.z, q.w]]), lin[None])[0]
            twist_cov = covariance(np.zeros(36))
        send("vslam_odometry", "odometry", {"stamp": stamp_ns(m.header) * 1e-9, "stamp_ns": stamp_ns(m.header), "frame_id": m.header.frame_id,
                                            "child_frame_id": m.child_frame_id, "pose": np.array([p.x, p.y, p.z, q.w, q.x, q.y, q.z], np.float64),
                                            "pose_covariance": covariance(m.pose.covariance), "twist": np.array([*lin, w.x, w.y, w.z], np.float64),
                                            "twist_covariance": twist_cov})
    elif kind == "gps":
        send("gps", "gps_fix", {"stamp": stamp_ns(m.header) * 1e-9, "stamp_ns": stamp_ns(m.header), "frame_id": m.header.frame_id,
                                "lat": float(m.latitude), "lon": float(m.longitude), "alt": float(m.altitude), "status": int(m.status.status),
                                "covariance": np.array(m.position_covariance, np.float64)})
    elif kind[0] == "imu":
        a, g, q = m.linear_acceleration, m.angular_velocity, m.orientation
        send(kind[1], "imu", {"stamp": stamp_ns(m.header) * 1e-9, "stamp_ns": stamp_ns(m.header), "frame_id": m.header.frame_id,
                              "accel": np.array([a.x, a.y, a.z], np.float64), "gyro": np.array([g.x, g.y, g.z], np.float64),
                              "orientation": np.array([q.w, q.x, q.y, q.z], np.float64)})
    elif kind == "lidar":
        pts, tm = cloud(m)
        if DELTA is not None:
            pts, tm = apply_delta(stamp_ns(m.header), pts, tm)
        body = {"stamp": stamp_ns(m.header) * 1e-9, "stamp_ns": stamp_ns(m.header), "frame_id": m.header.frame_id, "points": pts}
        if tm is not None:
            body["time"] = tm
        send("lidar", "lidar_scan", body)
    elif kind == "tf":
        changed = False
        for t in m.transforms:
            tr, ro = t.transform.translation, t.transform.rotation
            pose = (tr.x, tr.y, tr.z, ro.w, ro.x, ro.y, ro.z)
            if tfs.get(t.child_frame_id) != (t.header.frame_id, pose):
                tfs[t.child_frame_id] = (t.header.frame_id, pose)
                changed = True
        if changed:
            send("static_tf", "static_tf", {"transforms": [{"parent": p, "child": c, "pose": np.array(pose, np.float64)} for c, (p, pose) in tfs.items()]})
    elif kind[0] == "info":
        infos[kind[1]] = np.array(m.k, np.float64).reshape(3, 3)
    elif kind[0] == "cinfo":
        cinfos[kind[1]] = np.array(m.k, np.float64).reshape(3, 3)
    elif kind[0] == "color":
        cam = kind[1]
        if cam not in cinfos:
            return
        send(f"image_{cam}", "camera_frame", {"name": cam, "stamp": stamp_ns(m.header) * 1e-9, "stamp_ns": stamp_ns(m.header),
                                              "frame_id": m.header.frame_id, "rgb": rgb(m), "intrinsics": cinfos[cam]})
    elif kind[0] == "depth":
        cam = kind[1]
        if cam not in infos:
            return  # no camera_info yet
        send(f"depth_{cam}", "camera_frame", {"name": cam, "stamp": stamp_ns(m.header) * 1e-9, "stamp_ns": stamp_ns(m.header),
                                              "frame_id": m.header.frame_id, "depth": depth_m(m), "intrinsics": infos[cam]})


time.sleep(float(cfg.get("start_delay_s", 0)))  # let the node finish start-up (the prior BEV load takes ~40 s)
for ev in node:
    if ev is None or ev.get("type") == "STOP":
        break
    if done:
        time.sleep(1.0)  # let the last messages drain, then exit: the graph ends when the source ends
        break
    if ev["type"] != "INPUT":
        continue
    if ev["id"] == "control":
        cmd = str(ev["value"].to_pylist()[0])
        if cmd == "pause" and not paused:
            paused, t_pause = True, time.perf_counter()
        elif cmd == "play" and paused:
            paused = False
            if t_wall0 is not None:
                t_wall0 += time.perf_counter() - t_pause  # bag time stands still while paused
        print("CONTROL", cmd, flush=True)
        continue
    if paused:
        continue
    while True:
        if nxt is None:
            nxt = next(stream, None)
            if nxt is None and LOOP and t_bag0 is not None:
                send("map_clear", "trigger", {"bag_ns": t_lap_last + OFFSET})  # stamp of the lap's last message
                OFFSET += t_lap_last - t_bag0 + 1_000_000_000
                lap += 1
                print("LAP", lap, "offset_s", OFFSET * 1e-9, sent, flush=True)
                stream, t_bag0, triggers = build_stream(), None, None
                nxt = next(stream, None)
            if nxt is None:
                done = True
                print("BAG_SOURCE_DONE", sent, "lidar_delta_applied", delta_applied, flush=True)
                break
        t, kind, m = nxt
        if t_bag0 is None:
            t_bag0, t_wall0 = t, time.perf_counter()
        if (t - t_bag0) * 1e-9 / SPEED > time.perf_counter() - t_wall0:
            break
        emit(kind, m)
        t_lap_last = t
        nxt = None
    if t_bag0 is not None and not done and time.perf_counter() - last_clock >= 1.0 / CLOCK_HZ:
        last_clock = time.perf_counter()
        send("clock", "clock", {"stamp_ns": t_bag0 + OFFSET + int((last_clock - t_wall0) * 1e9 * SPEED)})
    if t_bag0 is not None and not done:
        if triggers is None:
            base = BAG_START + OFFSET + int(float(cfg.get("start_s", 0)) * 1e9)
            triggers = sorted([(base + int(float(s) * 1e9), "map_clear") for s in cfg.get("clear_at_s", [])] +
                              [(base + int(float(s) * 1e9), "save_layer_cake") for s in cfg.get("save_at_s", [])])
        now_bag = t_bag0 + OFFSET + int((time.perf_counter() - t_wall0) * 1e9 * SPEED)
        while triggers and triggers[0][0] <= now_bag:
            _, out_id = triggers.pop(0)
            send(out_id, "trigger", {"bag_ns": now_bag})
            print("TRIGGER", out_id, now_bag, flush=True)
