#!/bin/bash
# Offline: MoGe-2 on unseen layouts (fusion test), then SAM tile segmentation. Saved frames only, no hardware.
set -euo pipefail
cd "$(dirname "$0")/.."
: "${CUDA_VISIBLE_DEVICES:?Submit through tspgpu}"
S=/mnt/linux-data/edoardo/tmp/claude-1000/s/967704075265/scratchpad/moge_test
OUTD=/mnt/hdd/mahjongbot/calib_logs/moge_test/seg
Y=/mnt/linux-data/edoardo/venvs/mahjongbot-yolo/bin/python
NF=$($Y -c "import json;print(len(json.load(open('$OUTD/frames.json'))))")
NR=0; for w in sam2.1_b sam2.1_l; do [ -f /mnt/linux-data/edoardo/models/sam/$w.pt ] && NR=$((NR+2)); done; [ -f /mnt/linux-data/edoardo/models/sam/sam3.pt ] && NR=$((NR+3))
export SEG_N=$((NF*NR)) OMP_NUM_THREADS=4 YOLO_CONFIG_DIR=/mnt/linux-data/edoardo/venvs/mahjongbot-yolo/ultralytics-config
PYTHONPATH="/mnt/linux-data/edoardo/tmp/claude-1000/s/967704075265/scratchpad/mogepkg" $Y "$S/held.py" "$S"
PROG_OFF=32 PROG_TOT=$((32+SEG_N)) $Y /mnt/hdd/mahjongbot/calib_logs/moge_test/seg_run.py "$OUTD"
