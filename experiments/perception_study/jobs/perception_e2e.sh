#!/bin/bash
# Rehearsal of the live MoGe-2 + SAM 3 + YOLO job with saved frames. No cameras, no serial ports, no motors.
set -euo pipefail
cd "$(dirname "$0")/.."
: "${CUDA_VISIBLE_DEVICES:?Submit through tspgpu}"
export PYTHONPATH="src:." OMP_NUM_THREADS=4
exec /tmp/mahjongbot-venv/bin/python -u /mnt/hdd/mahjongbot/calib_logs/moge_test/perception_e2e.py
