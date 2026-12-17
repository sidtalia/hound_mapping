# hound_mapping on dora

`hound_mapping_dora` is the mapping node without ROS. It reads and writes dora messages.
It runs the same hot path as `mapping_node.cpp`: integrate depth and lidar, clear, TSDF to BEV, inpaint, slope, publish.
It shares `MapperCore`, `ElevationCostExtractor`, `OdomPoseBuffer`, `PriorBevGpu` and `LethalOverlayGpu` with the ROS node.
The prior BEV (`prior_layer_cake_path`, `prior_fill_enabled`, `prior_xyz_yaw`) and the lethal overlay (`lethal_map_path`) work as in the ROS node.

## Messages

All messages are self-describing Arrow structs (`dora_io.py` in `perception_models`, branch `praxis`).
Stamps are integer nanoseconds in `stamp_ns`.

| Input id | Type | Body |
|---|---|---|
| `static_tf` | `static_tf` | `transforms`: list of `{parent, child, pose f64[7]}`. Pose is `x y z qw qx qy qz`. Same role as `/tf_static`. |
| `odometry` | `odometry` | `stamp_ns`, `pose f64[7]` = T_odom_base |
| `depth_<camera>` | `camera_frame` | `stamp_ns`, `frame_id`, `depth f32[H,W]` in metres, `intrinsics f64[3,3]` |
| `lidar` | `lidar_scan` | `stamp_ns`, `frame_id`, `points f32[N,3]`, optional `time f32[N]` |
| `clock` | `clock` | `stamp_ns`. Optional. Same role as `/clock` with `use_sim_time`: the stamp of a map from a drain that integrated nothing. Not connected: the system clock. |
| `map_clear` | any | Empties the TSDF. |
| `save_layer_cake` | any | Saves the LayerCake to `layer_cake_path`, and the `<stem>.map_odom.yaml` sidecar if `save_map_odom_tf`. |

| Output id | Type | Body |
|---|---|---|
| `local_map` | `local_map` | `stamp_ns`, `frame_id`, `resolution`, `width`, `height`, `origin f64[3]`, `elevation f32[H,W]`, `costmap f32[H,W]` |

The metadata of `local_map` holds the timings: `integrate_ms bev_ms inpaint_ms slope_ms colorize_ms loop1_ms loop2_ms serialize_ms`.

## Config

A YAML file in `$HOUND_MAPPING_CONFIG` (or `argv[1]`). The keys are the ROS parameter names.
A `ros2 param dump` file or the `--params-file` file of the launch works as is.
Input ids come from `camera_names`: camera `camera_front` reads `depth_camera_front`.

## Not ported yet

Color and people-mask integration, debug publishers.
The node prints a warning when a config key asks for one of them.

## Build

1. Install Rust (`rustup`, minimal profile). Build the dora C++ API from the dora v0.5.0 source:
   `cargo build -p dora-node-api-cxx --release`. The dora CLI in the container is 0.5.0.
2. Arrow C++ comes from the `pyarrow` wheel (headers and `libarrow.so.*`).
3. Build the package with the dora target:

```bash
colcon build --packages-select hound_mapping --symlink-install --cmake-args \
  -DHOUND_DORA_ROOT=<dora checkout> -DHOUND_ARROW_DIR=<pyarrow dir>
```

Without `HOUND_DORA_ROOT` the dora target is not built.

## Run on a rosbag (inside the container)

```bash
dora/compare_ros_dora.sh TAG [RATE=0.25] [DURATION_S=20] [KEEP_MAPS=1] [CLEAR_AT_S=8] [SAVE_AT_S=6,15]   # ROS, dora, ROS; statistics only
dora/run_bag_dora.sh NAME [SPEED=1.0] [START_S=0] [DURATION_S=0] [SAVE_EVERY_S=1.0]   # bag_source.py -> node -> local_map_sink.py
dora/run_bag_ros.sh  NAME [...]                                                      # ROS mapping_node on the same bag
python3 dora/compare_local_maps.py RUN_A RUN_B --max-dt-s 0.0005 --skip-s 3
```

`compare_ros_dora.sh` runs the ROS node, the dora node and the ROS node again on the same window (the second ROS run gives the ROS-vs-ROS spread).
The runs write to `hound_mapping_dora_runs/scratch`, which every call overwrites. Only the statistics stay, in `hound_mapping_dora_runs/results/TAG.txt`.

`bag_source.py` is the rosbag-to-dora converter. It sends the messages above in bag-time order at `SPEED` times real time.
`run_bag_ros.sh` switches off the prior map, the lethal overlay and map saving, and uses the depth topic of the bag.
`KEEP_MAPS=1` keeps the prior map and the lethal overlay on. The prior load takes about 20-40 s in the node constructor.
Give `WAIT_S=50` to `run_bag_ros.sh` and `DELAY_S=50` to `run_bag_dora.sh`. If not, the two sides lose different frames in the first seconds.
Use `SAVE_EVERY_S=0.001` to save every map. Then `compare_local_maps.py` can pair maps with equal stamps.

## Checking the dora node against the ROS node

- `HOUND_DUMP_PARAMS=file` makes the dora node write every parameter it read (key, value) when it stops. Diff it against `ros2 param dump` of the ROS node that ran with the same params file (use the node's namespace from the file).
- Compare against the spread of two ROS runs, not against zero. Which drain a frame lands in depends on arrival time, and the TSDF result depends on that order (front and right cameras use `max_weight: 1`).
- `node_usage_sampler.py OUT.csv STOP_FILE` samples CPU and RSS of the node process (ROS or dora) on the host.
