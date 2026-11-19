#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src:$PWD"
export MUJOCO_GL=egl
if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  export MUJOCO_EGL_DEVICE_ID="${CUDA_VISIBLE_DEVICES%%,*}"
else
  # No GPU assigned. On a desktop, use MuJoCo's default renderer through the display.
  # Headless without a GPU, use CPU rendering (needs: sudo apt install libosmesa6).
  if [[ -n "${DISPLAY:-}" ]]; then unset MUJOCO_GL; else export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa; fi
  unset MUJOCO_EGL_DEVICE_ID
fi
export YOLO_CONFIG_DIR=.cache/ultralytics
mkdir -p "$YOLO_CONFIG_DIR"
export OMP_NUM_THREADS=4
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
PYTHON="${MAHJONG_YOLO_PYTHON:-.venv-yolo/bin/python}"
"$PYTHON" -m pip freeze > outputs/yolo_environment.txt
"$PYTHON" -m pytest -q tests/test_detection_metrics.py tests/test_yolo_integration.py
exec "$PYTHON" -m demos.yolo_benchmark "$@"
