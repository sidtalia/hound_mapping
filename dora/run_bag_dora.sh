#!/usr/bin/env bash
# Replay a rosbag through bag_source.py -> hound_mapping_dora -> local_map_sink.py. Run inside the container.
#   dora/run_bag_dora.sh NAME [KEY=VALUE ...]
#   keys: MASK_PLAY_DIR (with MASK=1: replay recorded / injected mask_bits with mask_bits_player.py instead of running
#         dora_yoloe; no colour images; MASK_LATENCY_S, default 0.07)  LIDAR_DELTA (npz from hound_mujoco dyn_inject.py:
#         injected agents in the lidar)
#         MASK=1 (color -> dora_yoloe -> mask_bits -> mask layer -> mask_map; PROMPTS comma list or PROMPTS_FILE one per line (<= 64), MASK_CONF (instance score, 0.1), MASK_CONF_BY (TSV prompt<TAB>score: per-prompt instance score, others MASK_CONF), INST_PROMPTS (comma list: instance word for the dyn tracker, e.g. person,bicycle,car,truck), YOLOE_K (64), MASK_LOGODDS=1 also sends floor_logodds, FEATURE_SAVE_EVERY_S: frames/<ns>_mask.npz)
#         VIEW=1 (with MASK=1: live viser view, mask_viewer.py instead of the sink, nothing saved; the bag loops; VIEW_PORT (8080) VIEW_STRIDE (2) VIEW_HZ (2))
#         VIEW=1 PARAMS_B=<params> (no MASK: two mappers, PARAMS and PARAMS_B, on the same looping bag; compare_viewer.py shows both maps side by side; LABEL_A LABEL_B)
#         SOFT=1 (color -> dora_yoloe -> soft_maps -> feature_map; PROMPTS comma list, YOLOE_STEM, YOLOE_K, FEATURE_SAVE_EVERY_S: frames for view_feature_maps.py; SOFT_MAPPER=0 runs YOLOE but leaves use_soft_maps off in the mapper) LAYER_CAKE_PATH (save target; empty = saving off) CLEAR_AT_S SAVE_AT_S (comma lists, bag s after START_S) DELAY_S (wait before the first message: node start-up, prior BEV load ~40 s) BAG PARAMS SPEED (1.0) START_S (0) DURATION_S (0 = whole bag) SAVE_EVERY_S (1.0) OUT_ROOT NODE PYTHONPATH_DORA_IO  DRY_RUN=1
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
 "clear_at_s": [${CLEAR_AT_S:-}], "save_at_s": [${SAVE_AT_S:-}], "lidar_delta": "${LIDAR_DELTA:-}",
 "color": $([ "${SOFT:-0}" = 1 ] || { [ "${MASK:-0}" = 1 ] && [ -z "${MASK_PLAY_DIR:-}" ]; } && echo true || echo false),
 "loop": $([ "${VIEW:-0}" = 1 ] && echo true || echo false)}
JSON
echo "{\"out_dir\": \"$OUT\", \"save_every_s\": $SAVE_EVERY_S, \"feature_save_every_s\": ${FEATURE_SAVE_EVERY_S:-0}, \"fast_frames\": ${FAST_FRAMES:-false}}" > "$OUT/sink.json"
FLOW=$HM/dora/mapping_bag_dataflow.yml
if [ "${SOFT:-0}" = 1 ]; then
  : "${PROMPTS:=ground,dirt,grass,pavement,asphalt,tree,wall,person}" "${YOLOE_STEM:=yoloe26l_top8inst}" "${YOLOE_K:=16}"
  RLG=/root/colcon_ws/src/reverse_lexical_grounding; ENG=/root/colcon_ws/src/perception_models/data/bench26n/$YOLOE_STEM
  python3 -c "import json,sys; print(json.dumps({'prompts': sys.argv[1].split(','), 'soft_k': int(sys.argv[2]), 'yoloe_weights': sys.argv[3] + '/data/weights/yoloe-26l-seg.pt', 'yoloe_trt_encoder': sys.argv[4] + '_b3_encoder_fp16.engine', 'yoloe_soft_decoder': sys.argv[4] + '_b3_decoder_k' + sys.argv[2] + '_fp16.engine', 'inst_conf': 0.05, 'camera_inputs': ['image_camera_front', 'image_camera_left', 'image_camera_right']}))" "$PROMPTS" "$YOLOE_K" "$RLG" "$ENG" > "$OUT/yoloe.json"
  for f in mobileclip_blt.ts mobileclip2_b.ts; do ln -sf $RLG/data/weights/$f "$OUT/$f"; done  # ultralytics looks for these in the working dir
  FLOW=$HM/dora/mapping_soft_dataflow.yml
elif [ "${MASK:-0}" = 1 ] && [ -n "${MASK_PLAY_DIR:-}" ]; then
  FLOW=$HM/dora/mapping_mask_play_dataflow.yml
elif [ "${MASK:-0}" = 1 ]; then
  [ -n "${PROMPTS_FILE:-}" ] && PROMPTS=$(grep -v '^\s*$' "$PROMPTS_FILE" | paste -sd,)
  : "${PROMPTS:?MASK=1 needs PROMPTS or PROMPTS_FILE}" "${YOLOE_STEM:=yoloe26l_top8inst}" "${YOLOE_K:=64}" "${MASK_CONF:=0.1}"
  RLG=/root/colcon_ws/src/reverse_lexical_grounding; ENG=/root/colcon_ws/src/perception_models/data/bench26n/$YOLOE_STEM
  python3 -c "import json,sys; p=sys.argv[1].split(','); assert len(p) <= 64, len(p); print(json.dumps({'prompts': p, 'soft_k': int(sys.argv[2]), 'yoloe_weights': sys.argv[3] + '/data/weights/yoloe-26l-seg.pt', 'yoloe_trt_encoder': sys.argv[4] + '_b3_encoder_fp16.engine', 'yoloe_soft_decoder': sys.argv[4] + '_b3_decoder_k' + sys.argv[2] + '_fp16.engine', 'inst_conf': float(sys.argv[5]), **({'inst_conf_by_prompt': sys.argv[6]} if sys.argv[6] else {}), **({'instance_word_prompts': sys.argv[7].split(',')} if sys.argv[7] else {}), 'outputs': ['mask_bits'], 'camera_inputs': ['image_camera_front', 'image_camera_left', 'image_camera_right']}))" "$PROMPTS" "$YOLOE_K" "$RLG" "$ENG" "$MASK_CONF" "${MASK_CONF_BY:-}" "${INST_PROMPTS:-}" > "$OUT/yoloe.json"
  for f in mobileclip_blt.ts mobileclip2_b.ts; do ln -sf $RLG/data/weights/$f "$OUT/$f"; done
  FLOW=$HM/dora/mapping_mask_dataflow.yml
  if [ "${VIEW:-0}" = 1 ]; then
    FLOW=$HM/dora/mapping_mask_view_dataflow.yml
    echo "{\"port\": ${VIEW_PORT:-8080}, \"stride\": ${VIEW_STRIDE:-2}, \"max_hz\": ${VIEW_HZ:-2}}" > "$OUT/viewer.json"
  fi
fi
VIEWER=$HM/dora/mask_viewer.py
if [ "${VIEW:-0}" = 1 ] && [ "${MASK:-0}" != 1 ]; then
  [ -n "${PARAMS_B:-}" ] || { echo "VIEW=1 needs MASK=1 or PARAMS_B"; exit 1; }
  FLOW=$HM/dora/mapping_compare_view_dataflow.yml VIEWER=$HM/dora/compare_viewer.py
  python3 -c "import json,sys; print(json.dumps({'port': int(sys.argv[1]), 'stride': int(sys.argv[2]), 'max_hz': float(sys.argv[3]), 'label_a': sys.argv[4], 'label_b': sys.argv[5]}))" \
    "${VIEW_PORT:-8080}" "${VIEW_STRIDE:-1}" "${VIEW_HZ:-2}" "${LABEL_A:-$(basename "$PARAMS")}" "${LABEL_B:-$(basename "$PARAMS_B")}" > "$OUT/viewer.json"
  sed -E -e "s#^( *layer_cake_path:).*#\\1 ''#" "$PARAMS_B" > "$OUT/params_b.yaml"   # never save over the real map
fi
sed -e "s#__SOURCE__#$HM/dora/bag_source.py#" -e "s#__NODE__#$NODE#" -e "s#__SINK__#$HM/dora/local_map_sink.py#" -e "s#__VIEWER__#$VIEWER#" -e "s#__PARAMS_A__#$OUT/params.yaml#" -e "s#__PARAMS_B__#$OUT/params_b.yaml#" -e "s#__PLAYER__#$HM/dora/mask_bits_player.py#" -e "s#__YOLOE__#$PYTHONPATH_DORA_IO/scripts/dora_yoloe#" "$FLOW" > "$OUT/dataflow.yml"
# Never save over the real map: layer_cake_path is LAYER_CAKE_PATH (empty by default = saving off), as in run_bag_ros.sh.
sed -E -e "s#^( *layer_cake_path:).*#\\1 '${LAYER_CAKE_PATH:-}'#" "$PARAMS" > "$OUT/params.yaml"
[ "${SOFT:-0}" = 1 ] && [ "${SOFT_MAPPER:-1}" = 1 ] && sed -i -E "s#^( *)ros__parameters:#&\\n\\1  use_soft_maps: true#" "$OUT/params.yaml"
[ "${MASK:-0}" = 1 ] && sed -i -E "s#^( *)ros__parameters:#&\\n\\1  use_mask_maps: true#" "$OUT/params.yaml"
[ "${MASK:-0}" = 1 ] && [ "${MASK_LOGODDS:-0}" = 1 ] && sed -i -E "s#^( *)ros__parameters:#&\\n\\1  mask_publish_logodds: true#" "$OUT/params.yaml"
echo "out: $OUT"
[ "${DRY_RUN:-0}" = 1 ] && exit 0
export MASK_BITS_PLAY_DIR=${MASK_PLAY_DIR:-} MASK_BITS_LATENCY_S=${MASK_LATENCY_S:-0.07}
export PYTHONPATH=$PYTHONPATH_DORA_IO HOUND_SEG_CONFIG=$OUT/yoloe.json HF_HUB_OFFLINE=1 HOUND_BAG_SOURCE_CONFIG=$OUT/source.json HOUND_SINK_CONFIG=$OUT/sink.json HOUND_MAPPING_CONFIG=$OUT/params.yaml HOUND_VIEWER_CONFIG=$OUT/viewer.json
cd "$OUT"
dora run "$OUT/dataflow.yml" > "$OUT/run.log" 2>&1 || echo "dora exit $?"
echo "RUN_DONE" | tee -a "$OUT/run.log"
