#!/bin/bash
# One simulated HuBot turn with both arms: right arm draws from the wall to the
# buffer, left arm flips, inserts, discards and refills the rack gap.
# Usage (submit through the queue): tspgpu jobs/draw_discard_turn.sh RUN_DIR [SEED]
set -euo pipefail
cd "$(dirname "$0")/.."
: "${CUDA_VISIBLE_DEVICES:?Submit through tspgpu}"
export MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID="${CUDA_VISIBLE_DEVICES%%,*}"
export PYTHONPATH="$PWD/src:$PWD:$PWD/scripts" OMP_NUM_THREADS=4
run_dir=${1:?run directory}
seed=${2:-24}
mkdir -p "$run_dir"
echo "progress 1/1"
"${MAHJONG_PYTHON:-.venv/bin/python}" -m scripts.audit_collaboration \
    "$run_dir/turn$seed.jsonl" --seed "$seed"
