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
export QT_QPA_FONTDIR=/usr/share/fonts/truetype/dejavu
PYTHON="${MAHJONG_PYTHON:-.venv/bin/python}"
MODULE="${1:-view_scene}"
shift || true
case "$MODULE" in
  view_scene|single_arm_control|single_arm_pick_place|dual_arm_sort|table_layout|select_tiles|playing_turn|benchmark) ;;
  *) echo "Unknown demonstration: $MODULE" >&2; exit 2 ;;
esac
exec "$PYTHON" -m "demos.$MODULE" "$@"
