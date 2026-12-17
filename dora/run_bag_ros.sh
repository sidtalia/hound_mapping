#!/usr/bin/env bash
# The ROS mapping_node on the same bag, same parameters, recorded like run_bag_dora.sh. Run inside the container.
#   dora/run_bag_ros.sh NAME [KEY=VALUE ...]     keys: BAG PARAMS RATE (1.0) START_S (0) DURATION_S (0 = whole bag) SAVE_EVERY_S OUT_ROOT KEEP_MAPS WAIT_S LAYER_CAKE_PATH CLEAR_AT_S SAVE_AT_S
# Prior map and lethal overlay are switched off unless KEEP_MAPS=1 (layer_cake_path, the save target, is always emptied).
set -euo pipefail
NAME=${1:?usage: run_bag_ros.sh NAME [KEY=VALUE ...]}; shift
for kv in "$@"; do export "$kv"; done
HM=$(cd "$(dirname "$0")/.." && pwd)
: "${BAG:=/root/colcon_ws/bags_old/hound_2026_08_30-17_13_10}" "${PARAMS:=/root/colcon_ws/build_dora/ros_params_launch.yaml}"
: "${RATE:=1.0}" "${START_S:=0}" "${DURATION_S:=0}" "${SAVE_EVERY_S:=1.0}" "${OUT_ROOT:=/root/colcon_ws/hound_mapping_dora_runs}"
OUT=$OUT_ROOT/$NAME; mkdir -p "$OUT"; [ -f "$OUT/run.log" ] && { echo "refusing to reuse $OUT (use a new NAME)"; exit 1; }
set +u; # same parameters, but no prior map, lethal overlay or map saving, and the depth topic this bag has (SSoT: image_raw, bag: image_rect_raw)
BLANK='layer_cake_path'; [ "${KEEP_MAPS:-0}" = 1 ] || BLANK='lethal_map_path|prior_layer_cake_path|layer_cake_path'
sed -E -e "s#^( *($BLANK):).*#\\1 ''#" \
  -e "s#^( *depth_topic_template:).*#\\1 /{name}/depth/image_rect_raw#" "$PARAMS" > "$OUT/params.yaml"
[ -n "${LAYER_CAKE_PATH:-}" ] && sed -i -E "s#^( *layer_cake_path:).*#\\1 '$LAYER_CAKE_PATH'#" "$OUT/params.yaml"
source /opt/ros/jazzy/setup.bash; source /root/colcon_ws/install/setup.bash; set -u
/root/colcon_ws/install/hound_mapping/lib/hound_mapping/mapping_node --ros-args -r __ns:=/ref -p use_sim_time:=true --params-file "$OUT/params.yaml" > "$OUT/node.log" 2>&1 &
NODE_PID=$!
python3 "$HM/dora/ros_reference_recorder.py" "$OUT" /ref/hound_mapping "$SAVE_EVERY_S" > "$OUT/recorder.log" 2>&1 &
REC_PID=$!
TRIG_PID=
if [ -n "${CLEAR_AT_S:-}${SAVE_AT_S:-}" ]; then
  python3 "$HM/dora/ros_triggers.py" "$BAG" "$START_S" "${CLEAR_AT_S:-}" "${SAVE_AT_S:-}" /ref/hound_mapping > "$OUT/triggers.log" 2>&1 &
  TRIG_PID=$!
fi
sleep "${WAIT_S:-6}"   # the prior BEV load takes ~40 s inside the node constructor: use WAIT_S=50 with it
PLAY_ARGS=(--clock --rate "$RATE" --start-offset "$START_S")
[ "$DURATION_S" != 0 ] && PLAY_ARGS+=(--playback-duration "$DURATION_S")
ros2 bag play "$BAG" "${PLAY_ARGS[@]}" > "$OUT/run.log" 2>&1 || echo "bag play exit $?"
sleep 3
kill -INT "$REC_PID" ${TRIG_PID} 2>/dev/null || true; sleep 2
kill -INT "$NODE_PID" 2>/dev/null || true; sleep 2
kill "$NODE_PID" "$REC_PID" 2>/dev/null || true
sleep 1; kill -0 "$NODE_PID" 2>/dev/null && { echo "node $NODE_PID still alive, killing"; kill -9 "$NODE_PID"; } || true
echo "RUN_DONE" | tee -a "$OUT/run.log"
