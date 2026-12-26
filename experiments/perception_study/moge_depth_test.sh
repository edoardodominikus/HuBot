#!/bin/bash
# Offline comparison of MoGe-2 against the D435i on saved frames. No hardware.
set -euo pipefail
cd "$(dirname "$0")/.."
: "${CUDA_VISIBLE_DEVICES:?Submit through tspgpu}"
S=/mnt/linux-data/edoardo/tmp/claude-1000/s/967704075265/scratchpad/moge_test
export PYTHONPATH="/mnt/linux-data/edoardo/tmp/claude-1000/s/967704075265/scratchpad/mogepkg" OMP_NUM_THREADS=4
exec /mnt/linux-data/edoardo/venvs/mahjongbot-yolo/bin/python "$S/run_moge.py" "$S"
