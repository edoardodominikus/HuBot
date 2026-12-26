#!/bin/bash
# Offline: MoGe-2 on the 29 hand labelled overhead frames (per slot fusion check), then SAM 3 tile segmentation. No hardware.
set -euo pipefail
cd "$(dirname "$0")/.."
: "${CUDA_VISIBLE_DEVICES:?Submit through tspgpu}"
OUT=/mnt/hdd/mahjongbot/calib_logs/moge_test; OUTD=$OUT/seg
Y=/mnt/linux-data/edoardo/venvs/mahjongbot-yolo/bin/python
NM=$(wc -l < $OUT/vconf_frames.txt)
NF=$($Y -c "import json;print(len(json.load(open('$OUTD/frames.json'))))")
export OMP_NUM_THREADS=4 YOLO_CONFIG_DIR=/mnt/linux-data/edoardo/venvs/mahjongbot-yolo/ultralytics-config PROG_TOT=$((NM+NF*3))
PROG_OFF=0 PYTHONPATH=/mnt/linux-data/edoardo/models/moge/pkg $Y $OUT/moge_frames.py $OUT/vconf_frames.txt /mnt/linux-data/edoardo/models/moge/vconf_moge.npz
PROG_OFF=$NM $Y $OUT/seg_run.py "$OUTD"
