#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
: "${CUDA_VISIBLE_DEVICES:?Submit through tspgpu}"
export MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID="${CUDA_VISIBLE_DEVICES%%,*}"
export PYTHONPATH="$PWD/src:$PWD:$PWD/scripts" OMP_NUM_THREADS=4
export YOLO_CONFIG_DIR="${YOLO_CONFIG_DIR:-.cache/ultralytics}"
run_dir=${1:-outputs/live_table/$(date +%Y%m%d-%H%M%S)}
if (($#)); then shift; fi
exec "${MAHJONG_YOLO_PYTHON:-.venv-yolo/bin/python}" -m demos.live_table "$run_dir" "$@"
