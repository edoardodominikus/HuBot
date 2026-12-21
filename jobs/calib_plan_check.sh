#!/bin/bash
# Calibration plan_check in the simulator (scripts/calib_plan_check.py). Simulation only: no robot is touched
# (connected_sim refuses to start arm_server; grasp_tile.ArmClient refuses inside a simulation).
#   tspgpu -L calib_plan_check-right bash jobs/calib_plan_check.sh --arm right
# Overall progress: "progress N/TOTAL" lines.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src:$PWD"
export MUJOCO_GL=egl
export MUJOCO_EGL_DEVICE_ID="${CUDA_VISIBLE_DEVICES%%,*}"
export OMP_NUM_THREADS=4
exec .venv/bin/python -u -m scripts.calib_plan_check "$@"
