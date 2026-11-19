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
PYTHON=.venv/bin/python
"$PYTHON" -m pytest -q --junitxml=outputs/tests.xml
"$PYTHON" -m demos.single_arm_pick_place --headless --video
"$PYTHON" -m demos.dual_arm_sort --headless --video
"$PYTHON" -m demos.single_arm_pick_place --headless --mode vision --video
"$PYTHON" -m demos.single_arm_pick_place --headless --task row --video
"$PYTHON" -m demos.view_scene --headless --output outputs/mahjong_scene.png
