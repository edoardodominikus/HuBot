#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src:$PWD"
export MUJOCO_GL=egl
export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json
export LIBGL_ALWAYS_SOFTWARE=1
unset MUJOCO_EGL_DEVICE_ID
exec "${MAHJONG_PYTHON:-.venv/bin/python}" -m demos.lack_wall_turn "$@"
