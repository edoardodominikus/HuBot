#!/bin/bash
# Right arm wall picks in the simulator (demos/right_wall_batch.py). Simulation only: no robot is touched
# (connected_sim refuses to start arm_server, grasp_tile.ArmClient refuses inside a simulation).
#   tspgpu --ram-gib 5 -L right-wall bash jobs/right_wall_batch.sh --batch first --shard 0/2
# Overall progress: "progress N/TOTAL" lines (episodes of this job).
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src:$PWD:$PWD/scripts"
export MUJOCO_GL=egl
export MUJOCO_EGL_DEVICE_ID="${CUDA_VISIBLE_DEVICES%%,*}"
export OMP_NUM_THREADS=4
# Never the operator's run folder (slot_prior.json there is the real arm's memory).
export MAHJONG_RUNS_DIR=$PWD/outputs/simbatch/unused_runs
mkdir -p "$MAHJONG_RUNS_DIR"
exec .venv/bin/python -u -m demos.right_wall_batch "$@"
