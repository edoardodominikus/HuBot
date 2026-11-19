#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
VENV="${MAHJONG_VENV:-.venv}"
# Keep inherited ROS packages out of the isolated installation.
unset PYTHONPATH
/usr/bin/python3.12 -m venv "$VENV"
"$VENV/bin/python" -m pip install -r requirements.lock
"$VENV/bin/python" -m pip install --no-build-isolation --no-deps -e .
printf 'Ready. Python: %s/bin/python\n' "$VENV"
