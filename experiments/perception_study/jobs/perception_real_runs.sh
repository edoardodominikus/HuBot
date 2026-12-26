#!/bin/bash
# Offline: MoGe-2 and SAM 3 on overhead pictures saved by earlier real runs. No hardware.
set -euo pipefail
cd "$(dirname "$0")/.."
: "${CUDA_VISIBLE_DEVICES:?Submit through tspgpu}"
export PYTHONPATH="$PWD/src:$PWD" OMP_NUM_THREADS=4 YOLO_CONFIG_DIR=/mnt/linux-data/edoardo/venvs/mahjongbot-yolo/ultralytics-config
exec /mnt/linux-data/edoardo/venvs/mahjongbot-yolo/bin/python -u /mnt/hdd/mahjongbot/calib_logs/moge_test/real_runs_gpu.py
