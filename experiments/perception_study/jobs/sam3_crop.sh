#!/bin/bash
# Offline: SAM 3 on enlarged wall crops of saved overhead frames. No hardware.
set -euo pipefail
cd "$(dirname "$0")/.."
: "${CUDA_VISIBLE_DEVICES:?Submit through tspgpu}"
OUT=/mnt/hdd/mahjongbot/calib_logs/moge_test; OUTD=$OUT/seg
Y=/mnt/linux-data/edoardo/venvs/mahjongbot-yolo/bin/python


export OMP_NUM_THREADS=4 YOLO_CONFIG_DIR=/mnt/linux-data/edoardo/venvs/mahjongbot-yolo/ultralytics-config

$Y $OUT/seg_crop.py "$OUTD"
