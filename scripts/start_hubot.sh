#!/bin/bash
# Start the full HuBot demo: dashboard, detector, both arms.
# BOTH ARMS MOVE to their default position when the page opens. Ctrl+C stops it and folds the arms.
#
# Settings (environment variables, defaults are the Team 7 rig after scripts/restore_rig.sh):
#   POSE          folder with marker_pose.json, survey.json and rgb.png of the table at the survey
#   REGISTRATION  D435i factory geometry
#   ARM_CHECK     folder with left.json and right.json of a read only arm check
#   RECORD        folder for the session recording
#   GPU           GPU for the detector when no shared queue (tspgpu) is installed, default 0
#   --check       only check that every file is there, start nothing
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON="${MAHJONG_PYTHON:-.venv/bin/python}"
YOLO_PYTHON="${MAHJONG_YOLO_PYTHON:-.venv-yolo/bin/python}"
POSE="${POSE:-outputs/lack_d435i/table_20261218_181958}"
REGISTRATION="${REGISTRATION:-outputs/integration/d435i_factory_20261214.json}"
ARM_CHECK="${ARM_CHECK:-outputs/integration/arm_check_1797243647124174481}"
RECORD="${RECORD:-outputs/live/$(date +%Y%m%d_%H%M%S)}"
HW="${SO101_HARDWARE:-hardware}"

missing=0
for f in "$PYTHON" "$YOLO_PYTHON" "$HW/.venv/bin/python" "$POSE/marker_pose.json" "$POSE/survey.json" "$POSE/rgb.png" \
         "$REGISTRATION" "$ARM_CHECK/left.json" "$ARM_CHECK/right.json" configs/stand_setup.json \
         "$HW/configs/hardware.json" "$HW/configs/motion.json" \
         "$HW/configs/right/hardware.json" "$HW/configs/right/motion.json" \
         "$HW/configs/calibration/so101_left.json" "$HW/configs/calibration/so101_right.json" \
         outputs/integration/survey.json projects/vision/weights/hubot_with_real3_1280.pt; do
  [[ -e "$f" ]] || { echo "missing: $f"; missing=1; }
done
[[ -e outputs/integration/web_motion/default_pose.json ]] || echo "note: no default position saved yet (docs/reproduce.md, 4.7)"
((missing == 0)) || { echo "See docs/reproduce.md."; exit 1; }
[[ "${1:-}" != "--check" ]] || { echo "All files are there."; exit 0; }
if pgrep -f 'python[0-9.]* .*scripts/play_table\.py' >/dev/null; then
  echo "A dashboard is already running. Stop it first."; exit 1
fi

queue=()
command -v tspgpu >/dev/null || queue=(--no-yolo-job)
mkdir -p outputs/live
LOG="outputs/live/dashboard_$(date +%Y%m%d_%H%M%S).log"
echo "KEEP HANDS CLEAR. Log: $LOG"
set -m
"$PYTHON" -u scripts/play_table.py --camera-debug --camera-fps 10 --live-yolo "${queue[@]}" --web-motion \
  --two-arm-coordinator --start-at-default --twin-feedback \
  --pickup-check "$POSE/marker_pose.json" "$REGISTRATION" --arm-snapshot "$POSE/survey.json" "$ARM_CHECK" \
  --advisor --slide-layout --auto-turns --empty-grid "$POSE/rgb.png" \
  --record-session "$RECORD" --pose "$POSE/marker_pose.json" --seconds 14400 </dev/null >"$LOG" 2>&1 &
PID=$!
set +m
trap 'echo "Stopping. Wait for the arms to fold."; kill -INT "$PID" 2>/dev/null || true' INT TERM HUP
tail -n +1 -f --pid="$PID" "$LOG" &
if ((${#queue[@]})); then
  # No shared GPU queue here: start the detector directly once the dashboard has opened its socket.
  (
    socket=
    while kill -0 "$PID" 2>/dev/null && [[ -z "$socket" ]]; do
      socket=$(sed -n 's/^Live YOLO socket //p' "$LOG" | head -1); sleep 0.5
    done
    [[ -z "$socket" ]] || CUDA_VISIBLE_DEVICES="${GPU:-0}" bash jobs/live_yolo.sh "$socket" "$POSE/marker_pose.json" \
      --seconds 14400 >"${LOG%.log}_detector.log" 2>&1
  ) &
fi
status=0
while kill -0 "$PID" 2>/dev/null; do wait "$PID" && status=0 || status=$?; done
echo "HuBot has stopped (exit status $status)."
exit "$status"
