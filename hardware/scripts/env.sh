#!/usr/bin/env bash
# Source this file, or use scripts/run.sh. Preserve CUDA_VISIBLE_DEVICES.
SO101_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
export SO101_ROOT
unset PYTHONPATH PYTHONHOME
export PYTHONNOUSERSITE=1
export HF_LEROBOT_HOME="$SO101_ROOT/.cache/lerobot"
export PIP_CACHE_DIR="$SO101_ROOT/vendor/pip-cache"
export TMPDIR="$SO101_ROOT/.tmp"
mkdir -p "$TMPDIR"
source "$SO101_ROOT/.venv/bin/activate"
