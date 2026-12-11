#!/bin/bash
# Live HuBot tile detection on the real cameras. Inference only, no arm motion.
#   tspgpu -L hubot-yolo-live bash jobs/yolo_live.sh
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src:$PWD"
export YOLO_CONFIG_DIR="${YOLO_CONFIG_DIR:-.cache/ultralytics}"
mkdir -p "$YOLO_CONFIG_DIR"
export OMP_NUM_THREADS=4
PYTHON="${MAHJONG_YOLO_PYTHON:-.venv-yolo/bin/python}"
exec "$PYTHON" scripts/yolo_live.py "$@"
