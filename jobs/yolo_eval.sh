#!/bin/bash
# Score the HuBot detectors on captured real test scenes (scripts/yolo_eval.py). Inference only.
#   tspgpu -L hubot-yolo-eval bash jobs/yolo_eval.sh outputs/yolo_eval/roomlight
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src:$PWD"
export YOLO_CONFIG_DIR="${YOLO_CONFIG_DIR:-.cache/ultralytics}"
mkdir -p "$YOLO_CONFIG_DIR"
export OMP_NUM_THREADS=4
PYTHON="${MAHJONG_YOLO_PYTHON:-.venv-yolo/bin/python}"
exec "$PYTHON" scripts/yolo_eval.py score "$@"
