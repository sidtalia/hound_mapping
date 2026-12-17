#!/usr/bin/env python3
"""Fire the ROS node's map_clear (topic) and save_layer_cake (service) at bag times, for the dora-vs-ROS test.

  ros_triggers.py BAG_DIR START_S CLEAR_AT_S SAVE_AT_S NODE
CLEAR_AT_S / SAVE_AT_S: comma lists of seconds after bag start + START_S (empty: none). Time is /clock (use_sim_time).
The dora side fires at the same bag times (bag_source.py clear_at_s / save_at_s).
"""
import sys
from pathlib import Path

import rclpy
import yaml
from rclpy.node import Node
from rclpy.parameter import Parameter
from std_msgs.msg import Empty
from std_srvs.srv import Trigger

bag, start_s, clear_s, save_s, node_name = sys.argv[1:6]
meta = yaml.safe_load(open(Path(bag) / "metadata.yaml"))["rosbag2_bagfile_information"]
base = int(meta["starting_time"]["nanoseconds_since_epoch"]) + int(float(start_s) * 1e9)
todo = sorted([(base + int(float(s) * 1e9), "map_clear") for s in clear_s.split(",") if s] +
              [(base + int(float(s) * 1e9), "save_layer_cake") for s in save_s.split(",") if s])

rclpy.init()
n = Node("hound_mapping_test_triggers", parameter_overrides=[Parameter("use_sim_time", Parameter.Type.BOOL, True)])
clear_pub = n.create_publisher(Empty, f"{node_name}/map_clear", 1)
save_cli = n.create_client(Trigger, f"{node_name}/save_layer_cake")


def tick():
    now = n.get_clock().now().nanoseconds
    while todo and now > 0 and todo[0][0] <= now:
        _, what = todo.pop(0)
        if what == "map_clear":
            clear_pub.publish(Empty())
        else:
            save_cli.call_async(Trigger.Request())
        print("TRIGGER", what, now, flush=True)


n.create_timer(0.005, tick)
try:
    while rclpy.ok() and todo:
        rclpy.spin_once(n, timeout_sec=0.1)
    for _ in range(20):  # let the last service call go out
        rclpy.spin_once(n, timeout_sec=0.05)
except KeyboardInterrupt:
    pass
print("TRIGGERS_DONE", flush=True)
