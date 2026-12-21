#!/bin/bash
# Contact check of the left arm's insert step (MuJoCo, no hardware). Submit it through the queue:
#   tspgpu --ram-gib 4 -L hand-insert-sim bash jobs/hand_insert_sim.sh OUTDIR [--quick --video]
# demos/hand_insert_sim.py prints "progress N/TOTAL" over all cases.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src:$PWD:$PWD/scripts"
export MUJOCO_GL=egl
export MUJOCO_EGL_DEVICE_ID="${CUDA_VISIBLE_DEVICES%%,*}"
export OMP_NUM_THREADS=1
out="$1"; shift
exec "${MAHJONG_VENV:-.venv}/bin/python" -m demos.hand_insert_sim --out "$out" "$@"
