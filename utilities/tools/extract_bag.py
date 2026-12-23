#!/usr/bin/env python3
"""Extract the low-rate signals of a hound rosbag (no images, no clouds) into one npz for calibration.
usage: extract_bag.py BAG_DIR OUT.npz

Every array key is <name>/<field>. <name>/t = header stamp (s, float64, absolute), <name>/t_rx = bag receive time.
  vesc/*        /sensors/core: every numeric field of VescStateStamped.state (speed = ERPM, duty_cycle, current_motor, ...)
  rc/ch         /hound_fcu_control/rc/in channels (PWM us), [N, nchan]   (no header: t = t_rx)
  cs/x          /hound_fcu_control/control_state 17-vector: pos(3) rpy(3) vel_body(3) acc(3) gyro(3) steer_rad wheelspeed_mps
  ekf/*, vslam/*  nav_msgs/Odometry: pos(3) quat_wxyz(4) lin(3) ang(3)
  imu_fcu/*, imu_livox/*  sensor_msgs/Imu: acc(3) gyro(3) quat_wxyz(4)
  gps/*         NavSatFix lat lon alt cov ; armed/v ; limits/speed (/control_limits)
"""
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from rosbags.highlevel import AnyReader

TOPICS = {
    "/sensors/core": "vesc", "/hound_fcu_control/rc/in": "rc", "/hound_fcu_control/control_state": "cs",
    "/ekf/odometry": "ekf", "/visual_slam/tracking/odometry": "vslam", "/hound_fcu_control/imu": "imu_fcu",
    "/livox/imu": "imu_livox", "/hound_fcu_control/gps/fix": "gps", "/hound_fcu_control/state/armed": "armed",
    "/control_limits": "limits",
}


def stamp(h):
    return h.stamp.sec + 1e-9 * h.stamp.nanosec


def main(bag, out):
    cols = defaultdict(list)
    with AnyReader([Path(bag)]) as r:
        conns = [c for c in r.connections if c.topic in TOPICS]
        for c, t_rx, raw in r.messages(connections=conns):
            name, m = TOPICS[c.topic], r.deserialize(raw, c.msgtype)
            cols[f"{name}/t_rx"].append(t_rx * 1e-9)
            if name == "vesc":
                cols["vesc/t"].append(stamp(m.header))
                for k, v in vars(m.state).items():
                    if isinstance(v, (int, float)) and not isinstance(v, bool):
                        cols[f"vesc/{k}"].append(float(v))
            elif name == "rc":
                cols["rc/t"].append(t_rx * 1e-9)
                cols["rc/ch"].append(np.asarray(m.data, np.float64))
            elif name == "cs":
                cols["cs/t"].append(t_rx * 1e-9)  # Float64MultiArray: no header
                cols["cs/x"].append(np.asarray(m.data, np.float64))
            elif name in ("ekf", "vslam"):
                p, q, tw = m.pose.pose.position, m.pose.pose.orientation, m.twist.twist
                cols[f"{name}/t"].append(stamp(m.header))
                cols[f"{name}/pos"].append((p.x, p.y, p.z))
                cols[f"{name}/quat"].append((q.w, q.x, q.y, q.z))
                cols[f"{name}/lin"].append((tw.linear.x, tw.linear.y, tw.linear.z))
                cols[f"{name}/ang"].append((tw.angular.x, tw.angular.y, tw.angular.z))
            elif name.startswith("imu"):
                a, g, q = m.linear_acceleration, m.angular_velocity, m.orientation
                cols[f"{name}/t"].append(stamp(m.header))
                cols[f"{name}/acc"].append((a.x, a.y, a.z))
                cols[f"{name}/gyro"].append((g.x, g.y, g.z))
                cols[f"{name}/quat"].append((q.w, q.x, q.y, q.z))
            elif name == "gps":
                cols["gps/t"].append(stamp(m.header))
                cols["gps/lla"].append((m.latitude, m.longitude, m.altitude))
                cols["gps/cov"].append(tuple(m.position_covariance)[::4])
            elif name == "armed":
                cols["armed/t"].append(t_rx * 1e-9)
                cols["armed/v"].append(float(m.data))
            elif name == "limits":
                cols["limits/t"].append(stamp(m.header))
                cols["limits/speed"].append(m.drive.speed)
    arrays = {k: np.asarray(v) for k, v in cols.items()}
    np.savez_compressed(out, **arrays)
    for k, v in sorted(arrays.items()):
        print(f"{k:28s} {str(v.shape):14s}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
