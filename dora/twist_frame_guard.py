#!/usr/bin/env python3
"""Pre-play guard: is the twist of an Odometry topic in the world frame or in the body frame?

Compares the recorded twist with the pose differences, in both frames, and stops reading as soon as it is sure.
  twist_frame_guard.py BAG --expect world|body [--topic /visual_slam/tracking/odometry]
Exit 0: matches, or the car never moves with a turned heading, so the frame hardly matters. Exit 1: wrong frame or no such topic.
bag_source.py runs check_bag() before it plays a bag.
Bags recorded before 2026-12-29 hold a world-frame cuVSLAM twist.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

MIN_SAMPLES = 50  # samples where the two frames differ by more than MIN_GAP
MIN_GAP = 0.3     # m/s


def world_to_body(q, v):
    """Rotate world vectors v [n,3] into the body frame of attitudes q [n,4] (xyzw)."""
    u, w = -q[:, :3], q[:, 3:]
    c = 2 * np.cross(u, v)
    return v + w * c + np.cross(u, c)


def twist_frame(t, pos, quat, twist):
    """'world', 'body', or None when the samples cannot tell. t [s], arrays [n,3|4]."""
    dt = np.diff(t)
    ok = (dt > 1e-3) & (dt < 0.2)
    world = np.diff(pos, axis=0)[ok] / dt[ok, None]
    body = world_to_body(quat[1:][ok], world)
    v = twist[1:][ok]
    use = (np.linalg.norm(world - body, axis=1) > MIN_GAP) & (np.linalg.norm(world, axis=1) < 15)  # 15: SLAM jumps
    if use.sum() < MIN_SAMPLES:
        return None
    err_w = np.median(np.linalg.norm(v - world, axis=1)[use])
    err_b = np.median(np.linalg.norm(v - body, axis=1)[use])
    if min(err_w, err_b) > 0.5 * max(err_w, err_b):
        return None
    return "world" if err_w < err_b else "body"


def check_bag(bag, topic, expect):
    """Raise RuntimeError when the twist of `topic` is not in the frame `expect`. Returns the frame found, or None."""
    from rosbags.highlevel import AnyReader

    if expect not in ("world", "body"):
        raise RuntimeError(f"twist frame must be world or body, not {expect!r}")
    rows, found = [], None

    def frame():
        d = np.array(rows)
        return twist_frame(d[:, 0], d[:, 1:4], d[:, 4:8], d[:, 8:11])

    with AnyReader([Path(bag)]) as r:
        for c, _, raw in r.messages(connections=[c for c in r.connections if c.topic == topic]):
            m = r.deserialize(raw, c.msgtype)
            p, q, v = m.pose.pose.position, m.pose.pose.orientation, m.twist.twist.linear
            rows.append((m.header.stamp.sec + m.header.stamp.nanosec * 1e-9, p.x, p.y, p.z, q.x, q.y, q.z, q.w, v.x, v.y, v.z))
            if len(rows) % 500 == 0:
                found = frame()
                if found:
                    break
    if not rows:
        raise RuntimeError(f"twist_frame_guard: no {topic} in {bag}")
    found = found or frame()
    span = rows[-1][0] - rows[0][0]
    if found is None:
        print(f"twist_frame_guard: cannot tell in {span:.0f} s, going on as '{expect}'", flush=True)
    elif found != expect:
        raise RuntimeError(f"twist_frame_guard: STOP, the twist is in the {found} frame, not '{expect}' (first {span:.0f} s)")
    else:
        print(f"twist_frame_guard: twist is in the {found} frame, as expected (first {span:.0f} s)", flush=True)
    return found


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("bag")
    a.add_argument("--expect", choices=("world", "body"), required=True)
    a.add_argument("--topic", default="/visual_slam/tracking/odometry")
    a = a.parse_args()
    try:
        check_bag(a.bag, a.topic, a.expect)
    except RuntimeError as e:
        sys.exit(str(e))
