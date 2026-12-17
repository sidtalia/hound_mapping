#!/usr/bin/env bash
# Replay a rosbag through bag_source.py -> hound_mapping_dora -> local_map_sink.py. Run inside the container.
#   dora/run_bag_dora.sh NAME [KEY=VALUE ...]
#   keys: LAYER_CAKE_PATH (save target; empty = saving off) CLEAR_AT_S SAVE_AT_S (comma lists, bag s after START_S) DELAY_S (wait before the first message: node start-up, prior BEV load ~40 s) BAG PARAMS SPEED (1.0) START_S (0) DURATION_S (0 = whole bag) SAVE_EVERY_S (1.0) OUT_ROOT NODE PYTHONPATH_DORA_IO  DRY_RUN=1
set -euo pipefail
NAME=${1:?usage: run_bag_dora.sh NAME [KEY=VALUE ...]}; shift
for kv in "$@"; do export "$kv"; done
HM=$(cd "$(dirname "$0")/.." && pwd)
: "${BAG:=/root/colcon_ws/bags_old/hound_2026_08_30-17_13_10}" "${PARAMS:=/root/colcon_ws/build_dora/ros_params_launch.yaml}"
: "${SPEED:=1.0}" "${START_S:=0}" "${DURATION_S:=0}" "${SAVE_EVERY_S:=1.0}" "${OUT_ROOT:=/root/colcon_ws/hound_mapping_dora_runs}"
: "${NODE:=/root/colcon_ws/install/hound_mapping/lib/hound_mapping/hound_mapping_dora}"
: "${PYTHONPATH_DORA_IO:=/root/colcon_ws/worktrees/perception_models_dora}"   # dora_io.py (praxis branch) for the message codec
OUT=$OUT_ROOT/$NAME; mkdir -p "$OUT"; [ -f "$OUT/dataflow.yml" ] && { echo "refusing to reuse $OUT (use a new NAME)"; exit 1; }
cat > "$OUT/source.json" <<JSON
{"bag": "$BAG", "cameras": ["camera_front", "camera_left", "camera_right"], "lidar_topic": "/livox/cloud", "odom_topic": "/ekf/odometry",
 "speed": $SPEED, "start_delay_s": ${DELAY_S:-0}, "start_s": $START_S, "duration_s": $DURATION_S,
 "clear_at_s": [${CLEAR_AT_S:-}], "save_at_s": [${SAVE_AT_S:-}]}
JSON
echo "{\"out_dir\": \"$OUT\", \"save_every_s\": $SAVE_EVERY_S}" > "$OUT/sink.json"
sed -e "s#__SOURCE__#$HM/dora/bag_source.py#" -e "s#__NODE__#$NODE#" -e "s#__SINK__#$HM/dora/local_map_sink.py#" "$HM/dora/mapping_bag_dataflow.yml" > "$OUT/dataflow.yml"
# Never save over the real map: layer_cake_path is LAYER_CAKE_PATH (empty by default = saving off), as in run_bag_ros.sh.
sed -E -e "s#^( *layer_cake_path:).*#\\1 '${LAYER_CAKE_PATH:-}'#" "$PARAMS" > "$OUT/params.yaml"
echo "out: $OUT"
[ "${DRY_RUN:-0}" = 1 ] && exit 0
export PYTHONPATH=$PYTHONPATH_DORA_IO HOUND_BAG_SOURCE_CONFIG=$OUT/source.json HOUND_SINK_CONFIG=$OUT/sink.json HOUND_MAPPING_CONFIG=$OUT/params.yaml
cd "$OUT"
dora run "$OUT/dataflow.yml" > "$OUT/run.log" 2>&1 || echo "dora exit $?"
echo "RUN_DONE" | tee -a "$OUT/run.log"
