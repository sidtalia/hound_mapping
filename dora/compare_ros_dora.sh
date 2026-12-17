#!/usr/bin/env bash
# ROS node vs dora node on the same bag window: ROS, dora, ROS again (the ROS-vs-ROS floor). Run inside the container.
#   dora/compare_ros_dora.sh TAG [KEY=VALUE ...]
#   keys: RATE (0.25) DURATION_S (20) START_S (0) PARAMS KEEP_MAPS (0) WAIT_S (6) DELAY_S (0) OUT_ROOT  DRY_RUN=1
#         CLEAR_AT_S SAVE_AT_S (comma lists, bag s after START_S): map_clear / save_layer_cake on all three runs.
#         With SAVE_AT_S each run saves to its scratch folder; sizes and the map_odom sidecars go into the statistics.
# The three runs write their maps to OUT_ROOT/scratch/{ros_a,dora,ros_b}, which every call overwrites.
# Only the statistics stay: they are appended to OUT_ROOT/results/TAG.txt. The maps are deleted at the end.
set -euo pipefail
TAG=${1:?usage: compare_ros_dora.sh TAG [KEY=VALUE ...]}; shift
for kv in "$@"; do export "$kv"; done
S=$(cd "$(dirname "$0")" && pwd)
: "${RATE:=0.25}" "${DURATION_S:=20}" "${START_S:=0}" "${PARAMS:=/root/colcon_ws/build_dora/ros_params_launch.yaml}"
: "${KEEP_MAPS:=0}" "${WAIT_S:=6}" "${DELAY_S:=0}" "${CLEAR_AT_S:=}" "${SAVE_AT_S:=}" "${OUT_ROOT:=/root/colcon_ws/hound_mapping_dora_runs}"
SCR=$OUT_ROOT/scratch; RES=$OUT_ROOT/results/$TAG.txt
COMMON=(DURATION_S="$DURATION_S" START_S="$START_S" SAVE_EVERY_S=0.001 PARAMS="$PARAMS" OUT_ROOT="$SCR" CLEAR_AT_S="${CLEAR_AT_S:-}" SAVE_AT_S="${SAVE_AT_S:-}")
cake() { [ -n "${SAVE_AT_S:-}" ] && echo "LAYER_CAKE_PATH=$SCR/$1/cake/test.layercake" || echo "LAYER_CAKE_PATH="; }
echo "ros_a, dora, ros_b -> $SCR ; statistics -> $RES"
[ "${DRY_RUN:-0}" = 1 ] && exit 0
mkdir -p "$OUT_ROOT/results"
rm -rf "$SCR/ros_a" "$SCR/dora" "$SCR/ros_b"
set +u; source /opt/ros/jazzy/setup.bash; source /root/colcon_ws/install/setup.bash; set -u
"$S/run_bag_ros.sh" ros_a "${COMMON[@]}" RATE="$RATE" KEEP_MAPS="$KEEP_MAPS" WAIT_S="$WAIT_S" "$(cake ros_a)"
"$S/run_bag_dora.sh" dora "${COMMON[@]}" SPEED="$RATE" DELAY_S="$DELAY_S" "$(cake dora)"
"$S/run_bag_ros.sh" ros_b "${COMMON[@]}" RATE="$RATE" KEEP_MAPS="$KEEP_MAPS" WAIT_S="$WAIT_S" "$(cake ros_b)"
{
  echo "=== $TAG  $(date -Is)  RATE=$RATE DURATION_S=$DURATION_S START_S=$START_S KEEP_MAPS=$KEEP_MAPS PARAMS=$PARAMS"
  for r in ros_a dora ros_b; do echo "maps saved: $r $(find "$SCR/$r/maps" -name '*.npz' | wc -l)"; done
  if [ -n "${CLEAR_AT_S:-}${SAVE_AT_S:-}" ]; then
    for r in ros_a ros_b; do echo "triggers $r: $(grep -c "^TRIGGER " "$SCR/$r/triggers.log" || true) fired"; grep -h "^TRIGGER " "$SCR/$r/triggers.log" | sed "s/^/  $r: /" || true; grep -hE "map_clear|saveLayerCake|sidecar" "$SCR/$r/node.log" | sed "s/^/  $r: /" || true; done
    echo "triggers dora: $(grep -c "TRIGGER " "$SCR/dora/run.log" || true) fired"; grep -hE "map_clear|saveLayerCake|sidecar" "$SCR/dora/run.log" | sed "s/^/  dora: /" || true
  fi
  if [ -n "${SAVE_AT_S:-}" ]; then
    for r in ros_a dora ros_b; do ls -l "$SCR/$r/cake" 2>&1 | sed "s/^/  $r cake: /"; done
    for r in dora ros_b; do cmp -s "$SCR/ros_a/cake/test.map_odom.yaml" "$SCR/$r/cake/test.map_odom.yaml" && echo "sidecar ros_a == $r" || { echo "sidecar ros_a != $r"; diff "$SCR/ros_a/cake/test.map_odom.yaml" "$SCR/$r/cake/test.map_odom.yaml" || true; }; done
  fi
  cd "$SCR"
  for p in "ros_a ros_b" "ros_a dora" "ros_b dora"; do python3 "$S/compare_local_maps.py" $p --skip-s 1 --max-dt-s 0.0005; done
  for c in ${CLEAR_AT_S//,/ }; do  # split at each clear: before it, and after it (t = seconds since ros_a's first map)
    for p in "ros_a ros_b" "ros_a dora" "ros_b dora"; do
      echo "--- before clear at ${c}s:"; python3 "$S/compare_local_maps.py" $p --skip-s 1 --until-s "$(python3 -c "print($c - 0.5)")" --max-dt-s 0.0005 | sed -n "1,4p;6p;7p"
      echo "--- after clear at ${c}s:"; python3 "$S/compare_local_maps.py" $p --skip-s "$(python3 -c "print($c + 0.5)")" --max-dt-s 0.0005 | sed -n "1,4p;6p;7p"
    done
  done
} >> "$RES" 2>&1
rm -rf "$SCR/ros_a/maps" "$SCR/dora/maps" "$SCR/ros_b/maps" "$SCR/ros_a/cake" "$SCR/dora/cake" "$SCR/ros_b/cake"
echo "COMPARE_DONE $TAG"
