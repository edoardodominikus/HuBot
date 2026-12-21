#!/bin/bash
# Hu reveal on the simulated connected wall table (demos/connected_hu.py), with the overhead YOLO face check.
# Simulation and YOLO inference only: no robot is touched (connected_sim refuses to start arm_server).
#   tspgpu -L connected-hu bash jobs/connected_hu.sh --yolo [--error-mm -11 0 0] [--tag NAME]
# Overall progress: "progress N/TOTAL" lines (one per hand slot, one for the YOLO check).
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src:$PWD"
export MUJOCO_GL=egl
export MUJOCO_EGL_DEVICE_ID="${CUDA_VISIBLE_DEVICES%%,*}"
export YOLO_CONFIG_DIR="${YOLO_CONFIG_DIR:-.cache/ultralytics}"
mkdir -p "$YOLO_CONFIG_DIR" outputs/connected_sim/hu
export OMP_NUM_THREADS=4
PYTHON="${MAHJONG_YOLO_PYTHON:-.venv-yolo/bin/python}"
exec "$PYTHON" -m demos.connected_hu "$@"
