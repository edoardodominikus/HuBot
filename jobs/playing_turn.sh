#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src:$PWD"
export MUJOCO_GL=egl
if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  export MUJOCO_EGL_DEVICE_ID="${CUDA_VISIBLE_DEVICES%%,*}"
else
  # CPU-only Mesa rendering when no GPU was assigned. Export CUDA_VISIBLE_DEVICES=0 to use your own GPU.
  export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json
  export LIBGL_ALWAYS_SOFTWARE=1
  unset MUJOCO_EGL_DEVICE_ID
fi
PYTHON="${MAHJONG_PYTHON:-.venv/bin/python}"
"$PYTHON" -m pytest -q tests/test_playing_turn.py --junitxml=outputs/playing_turn_tests.xml
"$PYTHON" -m demos.playing_turn --headless --video --hand-size 16 --discard 1m
"$PYTHON" -m demos.playing_turn --headless --video --hand-size 16 --discard 5p
"$PYTHON" -m demos.playing_turn --headless --video --hand-size 13 --discard 1m
"$PYTHON" -m demos.playing_turn --headless --video --hand-size 13 --discard 5p
