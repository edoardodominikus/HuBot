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
PYTHON="${MAHJONG_PYTHON:-.venv/bin/python}"
"$PYTHON" -m pytest -q tests/test_playing_turn.py --junitxml=outputs/playing_turn_tests.xml
"$PYTHON" -m demos.playing_turn --headless --video --hand-size 16 --discard 1m
"$PYTHON" -m demos.playing_turn --headless --video --hand-size 16 --discard 5p
"$PYTHON" -m demos.playing_turn --headless --video --hand-size 13 --discard 1m
"$PYTHON" -m demos.playing_turn --headless --video --hand-size 13 --discard 5p
