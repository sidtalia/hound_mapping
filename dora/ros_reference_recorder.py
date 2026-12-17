#!/usr/bin/env python3
"""Record the ROS mapping_node's local_map the same way local_map_sink.py records the dora one (timings.jsonl + first map per bucket as npz).
usage: ros_reference_recorder.py OUT_DIR [TOPIC_PREFIX=/ref/hound_mapping] [SAVE_EVERY_S=1.0]"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import rclpy
from hound_mapping.msg import LocalMap
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from std_msgs.msg import Float64MultiArray

out = Path(sys.argv[1])
prefix = sys.argv[2] if len(sys.argv) > 2 else "/ref/hound_mapping"
every = int(float(sys.argv[3] if len(sys.argv) > 3 else 1.0) * 1e9)
(out / "maps").mkdir(parents=True, exist_ok=True)


class Rec(Node):
    def __init__(self):
        super().__init__("ros_reference_recorder", parameter_overrides=[rclpy.parameter.Parameter("use_sim_time", value=True)])
        q = QoSProfile(depth=50, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.create_subscription(LocalMap, f"{prefix}/local_map", self.on_map, q)
        self.create_subscription(Float64MultiArray, f"{prefix}/extract_timing_ms", self.on_timing, 50)
        self.log = open(out / "timings.jsonl", "w")
        self.bucket, self.n, self.t0, self.timing = None, 0, None, {}

    def on_timing(self, m):
        keys = ["integrate_ms", "bev_ms", "handoff_ms", "inpaint_ms", "slope_ms", "colorize_ms", "loop1_ms", "loop2_ms", "serialize_ms"]
        self.timing = dict(zip(keys, m.data))

    def on_map(self, m):
        now = time.time()
        self.t0 = self.t0 or now
        ns = m.header.stamp.sec * 1_000_000_000 + m.header.stamp.nanosec
        self.log.write(json.dumps({"stamp_ns": ns, "wall_s": now - self.t0, **self.timing}) + "\n")
        self.log.flush()
        self.n += 1
        if ns // every != self.bucket:
            self.bucket = ns // every
            h, w = m.info.height, m.info.width
            f = lambda im: np.frombuffer(bytes(im.data), np.float32).reshape(h, w)
            o = m.info.origin.position
            np.savez_compressed(out / "maps" / f"{ns}.npz", elevation=f(m.elevation), costmap=f(m.costmap),
                     origin=np.array([o.x, o.y, o.z]), resolution=m.info.resolution)


rclpy.init()
node = Rec()
try:
    rclpy.spin(node)
except KeyboardInterrupt:
    pass
print("RECORDER_DONE maps", node.n, flush=True)
