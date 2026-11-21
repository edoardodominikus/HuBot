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
PYTHON=.venv/bin/python
"$PYTHON" -m pytest -q --junitxml=outputs/tests.xml
"$PYTHON" -m demos.single_arm_pick_place --headless --video
"$PYTHON" -m demos.dual_arm_sort --headless --video
"$PYTHON" -m demos.single_arm_pick_place --headless --mode vision --video
"$PYTHON" -m demos.single_arm_pick_place --headless --task row --video
"$PYTHON" -m demos.view_scene --headless --output outputs/mahjong_scene.png
