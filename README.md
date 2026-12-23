# hound_mapping

nvblox **TSDF** integrate + GPU **TSDF→BEV** elevation / cost / normals for HOUND.
Publishes `LocalMap` (robot-centered, odom axes — not yaw-rotated). No ESDF layer.

## Known issue: color projection

Projective color into the TSDF often looks wrong (missing / magenta / misaligned on occupied voxels). Root cause is unclear (`camera_info`, TF timing, integrate vs LiDAR surface, QoS, …). Treat `~/tsdf_voxels` color as suspect until investigated under controlled replay. Noted in `hound_core/config/SSoT.yaml` (`nvblox`) and `hound_core/docs/context.md`.

## Hotpath

```
depth/lidar/color → MapperCore (TSDF+color)
  → layer snapshot (extract worker)
  → block-scatter TSDF→BEV
  → low-res Telea inpaint (unknowns)
  → GPU normals + slope OR into cost
  → ~/local_map  (+ ~/elev_color viz)
```

Slope lethality (`lethal_slope_deg`) is applied here; nav consumes the costmap as-is.

## Layout

```
hound_mapping/
  src/           mapping_node, mapper_core, elevation_cost, smoke_rail_mapper
  cuda/          tsdf_color_to_bev.cu  (scatter + slope/normals)
  include/       MapperCore, ElevationCostExtractor, TsdfColorToBev
  msg/           LocalMap.msg
  scripts/       generate_rail_dataset.py, viser_rail_compare.py
  sim/           heightfield camera + rail dataset I/O
  hound_prior/   Python, runtime: prior tile grid, class table, slicer, compose, 3x3 tile loader
  utilities/     offline map processing: tile builder + readers (hound_prior_build), tools/, configs/, self_test/
  data/          rail_sim datasets, prior data (built locally; gitignored)
```

Python side (`pyproject.toml`, separate from the colcon build): on the robot `pip install -e .` (numpy, pyyaml,
scipy only); on a workstation `pip install -e ".[all]"` or just the readers needed, e.g. `".[build,dxf]"`.
See `utilities/README.md`.

Config / bring-up: `hound_core` (`SSoT.yaml` → `nvblox.*`, launch `backend: hound`).

## Build

```bash
cd /root/colcon_ws && colcon build --packages-select hound_mapping --symlink-install
source install/setup.bash
```

## Smoke (rail replay)

```bash
ros2 run hound_mapping smoke_rail_mapper --ros-args \
  -p dataset:=/root/colcon_ws/src/hound_mapping/data/rail_sim/race-2
```

Multi-cam (front/left/right) offline smoke:

```bash
bash scripts/smoke_multicam_rail.sh
# or: generate_rail_dataset.py --multicam --out data/rail_sim/race-2_multicam
```

Viser compare:

```bash
python3 scripts/viser_rail_compare.py --dataset data/rail_sim/race-2 --port 8081
```

## Topics

| Topic | Type | Notes |
|-------|------|--------|
| `~/local_map` | `LocalMap` | elev + costmap free-ness `[0,255]` (128≈unobserved) |
| `~/elev_color` | `Image` bgr8 | luminance viz (debug) |
| `~/extract_timing_ms` | `Float64MultiArray` | `[bev, snapshot, inpaint, slope, colorize, total]` ms |
