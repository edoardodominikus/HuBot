#!/bin/bash
# Score the HuBot tile detectors (projects/vision/weights) on MuJoCo renders. Inference only, no training.
#   tspgpu -L hubot-yolo-sim bash jobs/hubot_yolo_sim.sh
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src:$PWD"
export MUJOCO_GL=egl
export MUJOCO_EGL_DEVICE_ID="${CUDA_VISIBLE_DEVICES%%,*}"
export YOLO_CONFIG_DIR="${YOLO_CONFIG_DIR:-.cache/ultralytics}"
mkdir -p "$YOLO_CONFIG_DIR" outputs/hubot_yolo_sim
export OMP_NUM_THREADS=4
PYTHON="${MAHJONG_YOLO_PYTHON:-.venv-yolo/bin/python}"
"$PYTHON" -m pip freeze > outputs/hubot_yolo_sim/environment.txt
exec "$PYTHON" -m demos.hubot_yolo_sim "$@"
