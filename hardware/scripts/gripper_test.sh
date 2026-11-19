#!/usr/bin/env bash
set -euo pipefail
exec "$(dirname -- "${BASH_SOURCE[0]}")/run.sh" python scripts/manual_joint_control.py --joint gripper --gripper-test "$@"
