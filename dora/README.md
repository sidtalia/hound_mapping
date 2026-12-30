# hound_mapping on dora

`hound_mapping_dora` is the mapping node without ROS. It reads and writes dora messages.
It runs the same hot path as `mapping_node.cpp`: integrate depth and lidar, clear, TSDF to BEV, inpaint, slope, publish.
It shares `MapperCore`, `ElevationCostExtractor`, `OdomPoseBuffer`, `PriorBevGpu` and `LethalOverlayGpu` with the ROS node.
The prior BEV (`prior_layer_cake_path`, `prior_fill_enabled`, `prior_xyz_yaw`) and the lethal overlay (`lethal_map_path`) work as in the ROS node.

## Prior map

`prior_columns_path` names a store of height ranges per 5 cm cell (`hound_mujoco/prior_tiles/column_store.py` builds it). The mapper takes from it the floor of cells without a live surface (`observed` = 200), blends live floors with it, and adds its evidence to the prompt bits. Live wins.

- **Position**: input `map_odom` from the mesh PF, new for every map. `composite_sensing/dora/dataflow.py` connects it. The PF's mesh, the store and the lethal overlay must be in one frame: make the mesh with `utilities/tools/store_mesh.py`, then its `.traversable` file with composite_sensing's `make_traversable`.
- **No position, no prior**: before the first `map_odom`, and when the newest is older than `prior_max_age_s` (2 s), the map is live only. The log says `prior columns on` / `off`.
- **A lost PF**: the PF decides that itself and sends no `map_odom` until it has found its place again. The mapper does not check the position.
- `prior_columns_xyz_yaw` is a fixed position, for tests without a PF. The first `map_odom` replaces it.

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
| `soft_maps` | `soft_maps` | From `dora_yoloe`: `channels` (prompt per channel), `prompt_version`, `cameras`: list of `{name, stamp (s), maps f16[C,H,W], K f64[3,3]}`. Only with `use_soft_maps: true`. |
| `mask_bits` | `mask_bits` | From `dora_yoloe` (`outputs: [mask_bits]`): `channels` (at most 64, bit c = `channels[c]`), `prompt_version`, `cameras`: list of `{name, stamp (s), bits u64[H,W], K f64[3,3]}`. Only with `use_mask_maps: true`. |

| Output id | Type | Body |
|---|---|---|
| `local_map` | `local_map` | `stamp_ns`, `frame_id`, `resolution`, `width`, `height`, `origin f64[3]`, `elevation f32[H,W]`, `costmap f32[H,W]` |
| `feature_map` | `feature_map` | Same grid and stamp as `local_map`, after soft maps arrived: `channels`, `floor f16[C,H,W]`, `column_max f16[C,H,W]`, `weight f16[H,W]` |
| `mask_map` | `mask_map` | Same grid and stamp as `local_map`, after mask bits arrived: `channels`, `floor_bits u64[H,W]`, `column_bits u64[H,W]`, `weight f32[H,W]`, optional `floor_logodds i8[C,H,W]` (`mask_publish_logodds: true`) |

The metadata of `local_map` holds the timings: `integrate_ms bev_ms inpaint_ms slope_ms colorize_ms loop1_ms loop2_ms serialize_ms`.

## Config

A YAML file in `$HOUND_MAPPING_CONFIG` (or `argv[1]`). The keys are the ROS parameter names.
A `ros2 param dump` file or the `--params-file` file of the launch works as is.
Input ids come from `camera_names`: camera `camera_front` reads `depth_camera_front`.

## Soft-map feature layer (dora only)

With `use_soft_maps: true`, the node fuses the YOLOE soft maps (up to 8 channels) onto the TSDF surface, as nvblox fuses color.
`SoftFeatureMap` (`include/hound_mapping/soft_feature_map.hpp`) holds the layer: 8 float16 channels and a weight per voxel.
Its integrator is a copy of the nvblox appearance integrator, for this voxel type (`cuda/soft_appearance_integrator.cu`).
The ROS node and `MapperCore` do not use it.

- Order in a drain: depth, lidar, then soft maps. Each camera of `camera_names` integrates its latest soft map once per stamp.
- Frame: `soft_frame_template` (default `{name}_color_optical_frame`). The camera model is the grid `K` from YOLOE.
- Integrator settings: the camera's color settings, except `soft_sphere_tracing_ray_subsampling_factor` (default 1). nvblox needs the grid rows and columns to divide by it, and the YOLOE grid has 90 rows.
- A new prompt list (`prompt_version` or `channels` change) empties the soft layer.
- `map_clear` and the radius clear also clear the soft layer.
- `feature_map.floor`: the features of the closest weighted voxel around the BEV floor (cell centre, elevation before inpaint).
- `feature_map.column_max`: the per-channel maximum over the weighted voxels of the cell column, from `elev_z_min_rel` to `elev_z_max_rel`. The floor is the top surface of the column, so this maximum also covers wall and tree faces below it.
- `feature_map.weight`: the weight of the floor voxel. 0 means no feature at the floor.

To look at the features on the elevation map, save frames and open the viewer (inside the container):

```bash
dora/run_bag_dora.sh NAME SOFT=1 SPEED=0.25 DELAY_S=40 SAVE_EVERY_S=100000 FEATURE_SAVE_EVERY_S=0.5 OUT_ROOT=/root/colcon_ws/hound_mapping_dora_runs/viz
python3 dora/view_feature_maps.py /root/colcon_ws/hound_mapping_dora_runs/viz/NAME/frames --port 8080
```

The viewer shows one frame at a time. Use the controls to pick the frame, the layer (floor, column_max, cost, elevation) and the feature.

`self_test/soft_feature_check` checks the layer against nvblox's own 128-channel `FeatureLayer` on a synthetic scene (bit-equal first 8 channels), and checks the BEV readout.

## Mask layer (dora only)

With `use_mask_maps: true`, the node fuses YOLOE instance masks of up to 64 prompts onto the TSDF surface.
One prompt is one bit of a uint64 per pixel (`mask_bits` input), and one int8 log-odds per voxel (`MaskMap`, `include/hound_mapping/mask_map.hpp`, `cuda/mask_map.cu`).
A voxel is 64 int8 values and a float weight, 68 bytes.

- Update (occupancy-map rule, OctoMap defaults): a voxel seen by the camera gets `+logit(mask_prob_hit) * w` for every prompt whose bit is set at its pixel, and `+logit(mask_prob_miss) * w` (negative) for every other prompt; then clamped to `[logit(mask_prob_min), logit(mask_prob_max)]` and rounded. Units: 1/32 nat.
- Defaults: `mask_prob_hit 0.7`, `mask_prob_miss 0.4`, `mask_prob_min 0.12`, `mask_prob_max 0.97`, `mask_prob_threshold 0.5`.
- `w` = the nvblox weighting function `mask_weighting_mode` (default `linear_with_max`, the lidar's: 1 up to 1 m, then 1/depth).
- The mask is read at the nearest grid pixel, never interpolated. The YOLOE grid `K` puts pixel centres on integer coordinates, so the pixel is `floor(u + 0.5)`.
- Order in a drain: depth, lidar, soft maps, then mask bits. Frame: `mask_frame_template` (default: `soft_frame_template`). Integrator geometry: the camera's color settings, except `mask_sphere_tracing_ray_subsampling_factor` (default 1).
- `mask_decay_half_life_s` (default 1, 0 = off): TSDF voxels marked with one of `mask_decay_prompts` (default person, bicycle, car, truck) lose weight with this half-life, so what a movable thing leaves behind drops below `tsdf_weight_min` soon after the last lidar hit. A thing the lidar still hits stays. Surfaces no camera labelled do not fade.
- A new prompt list empties the mask layer. `map_clear` and the radius clear also clear it.
- `mask_map.floor_bits`: bit c set when the log-odds of prompt c in the closest weighted voxel around the BEV floor is above `logit(mask_prob_threshold)`. `column_bits`: the OR over the weighted voxels of the cell column (`elev_z_min_rel` to `elev_z_max_rel`). `weight`: weight of the floor voxel (0 = nothing at the floor). Voxels count as weighted from `mask_weight_min` (default 1e-3).

```bash
dora/run_bag_dora.sh NAME MASK=1 PROMPTS_FILE=prompts.txt MASK_CONF=0.1 SPEED=0.5 DELAY_S=40 FEATURE_SAVE_EVERY_S=5
```

`self_test/mask_map_check` integrates 12 frames of a synthetic scene and checks every updated voxel against a CPU reference (weight, all 64 channels, nearest pixel), the clamps, the BEV bits (bit 63 included), the decay of marked voxels, clear, and prints the integration time.
Build with `-DCMAKE_BUILD_TYPE=Release` like the main build: without a build type, an nvblox debug check in the lidar path (`Image<float>` move, `stride_bytes % sizeof`) aborts the node.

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
dora/run_bag_dora.sh NAME SOFT=1 [PROMPTS=ground,dirt,...] [SPEED=0.25] [DELAY_S=40]           # + color -> dora_yoloe -> soft_maps -> feature_map
dora/compare_ros_dora.sh TAG [RATE=0.25] [DURATION_S=20] [KEEP_MAPS=1] [CLEAR_AT_S=8] [SAVE_AT_S=6,15]   # ROS, dora, ROS; statistics only
dora/run_bag_dora.sh NAME [SPEED=1.0] [START_S=0] [DURATION_S=0] [SAVE_EVERY_S=1.0]   # bag_source.py -> node -> local_map_sink.py
dora/run_bag_ros.sh  NAME [...]                                                      # ROS mapping_node on the same bag
python3 dora/compare_local_maps.py RUN_A RUN_B --max-dt-s 0.0005 --skip-s 3
```

`compare_ros_dora.sh` runs the ROS node, the dora node and the ROS node again on the same window (the second ROS run gives the ROS-vs-ROS spread).
The runs write to `hound_mapping_dora_runs/scratch`, which every call overwrites. Only the statistics stay, in `hound_mapping_dora_runs/results/TAG.txt`.

`bag_source.py` is the rosbag-to-dora converter. It sends the messages above in bag-time order at `SPEED` times real time.
It can also send the composite_sensing inputs: cuVSLAM odometry with twist, IMUs and GPS. They are off by default. The keys are in the header of the file.
Bags recorded before the camera node fix of 2026-12-29 hold the cuVSLAM twist in the world frame. Set `"vslam_twist_frame": "world"` for them.
`twist_frame_guard.py` compares the twist with the poses before playing, and stops the run when the flag is wrong.
`/livox/cloud` in those bags is already deskewed. Do not deskew it again.
`run_bag_ros.sh` switches off the prior map, the lethal overlay and map saving, and uses the depth topic of the bag.
`KEEP_MAPS=1` keeps the prior map and the lethal overlay on. The prior load takes about 20-40 s in the node constructor.
Give `WAIT_S=50` to `run_bag_ros.sh` and `DELAY_S=50` to `run_bag_dora.sh`. If not, the two sides lose different frames in the first seconds.
Use `SAVE_EVERY_S=0.001` to save every map. Then `compare_local_maps.py` can pair maps with equal stamps.

## Checking the dora node against the ROS node

- `HOUND_DUMP_PARAMS=file` makes the dora node write every parameter it read (key, value) when it stops. Diff it against `ros2 param dump` of the ROS node that ran with the same params file (use the node's namespace from the file).
- Compare against the spread of two ROS runs, not against zero. Which drain a frame lands in depends on arrival time, and the TSDF result depends on that order (front and right cameras use `max_weight: 1`).
- `node_usage_sampler.py OUT.csv STOP_FILE` samples CPU and RSS of the node process (ROS or dora) on the host.
