#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src:$PWD"
export MUJOCO_GL=glfw
exec timeout --signal=TERM --kill-after=5s 20s .venv/bin/python -u -m demos.view_scene --seconds 2 --output outputs/viewer_glfw.png
