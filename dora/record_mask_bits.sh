#!/bin/bash
# Record dora_yoloe mask_bits (with the instance word) for a whole bag, for the dynamic-object tests. Inside the container.
#   record_mask_bits.sh NAME [SPEED=1.0] [DURATION_S=0 (whole bag)] [INST_PROMPTS="person,bicycle,car,truck"]
# Writes $W/runs/mask_bits/NAME/{config, dataflow.yml, run.log, rec/NNNNNN.npz, rec/meta.json}.
# YOLOE as in the mask64 e2e runs (v5 prompts, 26l top8inst engines) with the v5 per-prompt thresholds.
set -euo pipefail
NAME=${1:?usage: record_mask_bits.sh NAME [KEY=VALUE ...]}; shift
for kv in "$@"; do export "$kv"; done
: "${SPEED:=1.0}" "${DURATION_S:=0}" "${INST_PROMPTS:=person,bicycle,car,truck}"
W=/root/colcon_ws/worktrees/remote_dynamic
M=/root/colcon_ws/worktrees/remote_mask64
OUT=$W/runs/mask_bits/$NAME
[ -e "$OUT" ] && { echo "refusing to reuse $OUT"; exit 1; }
mkdir -p "$OUT/rec"
export OUT W M SPEED DURATION_S INST_PROMPTS
python3 - <<'PY'
import json, os, pathlib
e = os.environ; out = pathlib.Path(e["OUT"])
tsv = [l.rstrip("\n").split("\t") for l in open(e["M"] + "/prompts_mask64_v5.tsv") if l.strip()]
eng = "/root/colcon_ws/src/perception_models/data/bench26n/yoloe26l_top8inst_b3_"
yc = {"prompts": [p for p, _ in tsv], "soft_k": 64,
      "yoloe_weights": "/root/colcon_ws/src/reverse_lexical_grounding/data/weights/yoloe-26l-seg.pt",
      "yoloe_trt_encoder": eng + "encoder_fp16.engine", "yoloe_soft_decoder": eng + "decoder_k64_fp16.engine",
      "inst_conf": 0.1, "inst_conf_by_prompt": {p: float(t) for p, t in tsv}, "outputs": ["mask_bits"],
      "camera_inputs": ["image_camera_front", "image_camera_left", "image_camera_right"],
      "instance_word_prompts": e["INST_PROMPTS"].split(",")}
sc = {"bag": "/root/colcon_ws/bags_old/hound_2026_08_30-17_13_10", "cameras": ["camera_front", "camera_left", "camera_right"],
      "lidar_topic": "/livox/cloud", "odom_topic": "/ekf/odometry", "speed": float(e["SPEED"]), "start_delay_s": 20,
      "start_s": 0, "duration_s": float(e["DURATION_S"]), "clear_at_s": [], "save_at_s": [], "color": True}
(out / "yoloe.json").write_text(json.dumps(yc)); (out / "source.json").write_text(json.dumps(sc))
df = f"""nodes:
  - id: bag
    path: {e['W']}/src/hound_mapping/dora/bag_source.py
    inputs:
      tick: dora/timer/millis/2
    outputs: [depth_camera_front, depth_camera_left, depth_camera_right, image_camera_front, image_camera_left, image_camera_right,
              lidar, odometry, static_tf, clock, map_clear, save_layer_cake]
  - id: yoloe
    path: {e['W']}/perception_models/scripts/dora_yoloe
    inputs:
      image_camera_front: bag/image_camera_front
      image_camera_left: bag/image_camera_left
      image_camera_right: bag/image_camera_right
    outputs: [mask_bits]
  - id: rec
    path: {e['W']}/src/hound_mapping/dora/mask_bits_recorder.py
    inputs:
      mask_bits:
        source: yoloe/mask_bits
        queue_size: 64
"""
(out / "dataflow.yml").write_text(df)
PY
for f in mobileclip_blt.ts mobileclip2_b.ts; do ln -sf /root/colcon_ws/src/reverse_lexical_grounding/data/weights/$f "$OUT/$f"; done
export HOUND_SEG_CONFIG=$OUT/yoloe.json HOUND_BAG_SOURCE_CONFIG=$OUT/source.json MASK_BITS_RECORD_DIR=$OUT/rec \
  PYTHONPATH=$W/perception_models:${PYTHONPATH:-} HF_HUB_OFFLINE=1
cd "$OUT"
dora run "$OUT/dataflow.yml" > "$OUT/run.log" 2>&1 || echo "dora exit $?"
echo "RECORD_DONE $(ls $OUT/rec | wc -l) files $(du -sh $OUT/rec | cut -f1)" | tee -a "$OUT/run.log"
