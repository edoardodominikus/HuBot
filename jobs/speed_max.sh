#!/bin/bash
# Speed maxing (2026-12-17): every movement at several speed levels on the simulated table, the arm following like the
# real one (demos/speed_model.py). Simulation only: no robot is touched (connected_sim refuses to start arm_server).
#   tspgpu --ram-gib 6 -L speed-max bash jobs/speed_max.sh PARALLEL CASES_FILE
# CASES_FILE: "case level [--seed N]" per line (demos/speed_max.py), '#' starts a comment.
# Overall progress: "progress N/TOTAL" when each case starts. Results: outputs/connected_sim/speed_max/*/result.json.
set -uo pipefail
cd "$(dirname "$0")/.."
: "${CUDA_VISIBLE_DEVICES:?Submit through tspgpu}"
N="$1"; FILE="$2"
[[ "$N" =~ ^[1-9][0-9]*$ ]] || { echo "PARALLEL must be a positive number"; exit 2; }
export PYTHONPATH="$PWD/src:$PWD" MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID="${CUDA_VISIBLE_DEVICES%%,*}" OMP_NUM_THREADS=2
PYTHON="${MAHJONG_PYTHON:-.venv/bin/python}"
mapfile -t CASES < <(grep -vE '^[[:space:]]*(#|$)' "$FILE")
TOTAL=${#CASES[@]}; [ "$TOTAL" -gt 0 ] || { echo "no cases in $FILE"; exit 2; }
LOGS="outputs/connected_sim/speed_max/logs_$(date +%Y%m%d-%H%M%S)"; mkdir -p "$LOGS"; echo "logs in $LOGS"
trap 'echo "stopping"; trap - TERM INT; kill $(jobs -p) 2>/dev/null; wait; exit 143' TERM INT
run() {
  local t0=$SECONDS s=0
  read -r -a args <<< "$2"
  "$PYTHON" -m demos.speed_max "${args[@]}" > "$LOGS/$1.log" 2>&1; s=$?
  echo "case $1 exit $s $((SECONDS - t0)) s: $2 | $(grep -h '^RESULT' "$LOGS/$1.log" | cut -c1-400)"
  return $s
}
fail=0; running=0
for i in "${!CASES[@]}"; do
  if [ "$running" -ge "$N" ]; then wait -n || fail=1; running=$((running - 1)); fi
  echo "progress $((i + 1))/$TOTAL"
  run "$((i + 1))" "${CASES[$i]}" & running=$((running + 1))
done
while [ "$running" -gt 0 ]; do wait -n || fail=1; running=$((running - 1)); done
echo "all $TOTAL cases finished in $SECONDS s, failed: $fail"; exit $fail
