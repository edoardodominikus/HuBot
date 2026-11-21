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
export QT_QPA_FONTDIR=/usr/share/fonts/truetype/dejavu
PYTHON="${MAHJONG_PYTHON:-.venv/bin/python}"
MODULE="${1:-view_scene}"
shift || true
case "$MODULE" in
  view_scene|single_arm_control|single_arm_pick_place|dual_arm_sort|table_layout|select_tiles|playing_turn|benchmark) ;;
  *) echo "Unknown demonstration: $MODULE" >&2; exit 2 ;;
esac
exec "$PYTHON" -m "demos.$MODULE" "$@"
