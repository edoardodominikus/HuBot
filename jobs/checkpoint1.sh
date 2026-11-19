#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
export MUJOCO_GL=egl
if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  export MUJOCO_EGL_DEVICE_ID="${CUDA_VISIBLE_DEVICES%%,*}"
else
  # No GPU assigned. On a desktop, use MuJoCo's default renderer through the display.
  # Headless without a GPU, use CPU rendering (needs: sudo apt install libosmesa6).
  if [[ -n "${DISPLAY:-}" ]]; then unset MUJOCO_GL; else export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa; fi
  unset MUJOCO_EGL_DEVICE_ID
fi
export PYTHONPATH="$PWD/src:$PWD"
PYTHON="${MAHJONG_PYTHON:-.venv/bin/python}"
"$PYTHON" -m demos.view_scene --headless
"$PYTHON" -m pytest -q tests/test_scene.py
