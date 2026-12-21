#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
: "${CUDA_VISIBLE_DEVICES:?Submit through tspgpu}"
export PYTHONPATH="$PWD/src:$PWD" OMP_NUM_THREADS=4
export YOLO_CONFIG_DIR="${YOLO_CONFIG_DIR:-.cache/ultralytics}"
exec "${MAHJONG_YOLO_PYTHON:-.venv-yolo/bin/python}" -m scripts.rescan_session "$@"
