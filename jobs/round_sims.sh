#!/bin/bash
# Full-round MuJoCo sims (no real hardware). Renders on the GPU through EGL, so submit it through the queue:
#   tspgpu -L round-sims bash jobs/round_sims.sh STEP [STEP ...]
# Each STEP is one variant below. Every step runs even if an earlier one fails; the job exits nonzero if any failed.
#   scan45         hu reach scan per slot, right arm reviewed and flex limits, 4.5 mm balls
#   left45_arc     left round, 4.5 mm balls, old arc flip
#   left45_hang    left round, 4.5 mm balls, hang flip (video)
#   left45nt_hang  left round, 4.5 mm balls without twisting friction, hang flip (video)
#   two45_hang     two-arm round, 4.5 mm balls, hang flip, right arm reviewed limits (video)
# Extra arguments for every step can be passed in ROUND_EXTRA (for example --wall-grip-mm 23).
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src:$PWD:$PWD/scripts"
export MUJOCO_GL=egl
export MUJOCO_EGL_DEVICE_ID="${CUDA_VISIBLE_DEVICES%%,*}"
export OMP_NUM_THREADS=4
PY="${MAHJONG_PYTHON:-${MAHJONG_VENV:-.venv}/bin/python}"
EXTRA=(${ROUND_EXTRA:-})

step_cmd() {
  case "$1" in
    scan45)        echo "-m demos.hu_reach_scan --jaw ball4_4p5mm --right-limits reviewed flex" ;;
    left45_arc)    echo "-m demos.left_arm_round --jaw ball4_4p5mm --flip arc" ;;
    left45_hang)   echo "-m demos.left_arm_round --jaw ball4_4p5mm --flip hang --video" ;;
    left45nt_hang) echo "-m demos.left_arm_round --jaw ball4_4p5mm_notwist --flip hang --video" ;;
    two45_hang)    echo "-m demos.two_arm_round --jaw ball4_4p5mm --flip hang --video" ;;
    *) return 1 ;;
  esac
}

total=$#
n=0
failed=()
echo "GPU (CUDA_VISIBLE_DEVICES) ${CUDA_VISIBLE_DEVICES:-unset}, EGL device ${MUJOCO_EGL_DEVICE_ID}"
for step in "$@"; do
  n=$((n + 1))
  echo "progress $n/$total"
  if ! cmd=$(step_cmd "$step"); then
    echo "=== $step: unknown step"; failed+=("$step"); continue
  fi
  echo "=== $step: $PY $cmd ${EXTRA[*]}"
  start=$(date +%s)
  # shellcheck disable=SC2086
  "$PY" $cmd "${EXTRA[@]}"
  code=$?
  echo "=== $step: exit $code after $(( $(date +%s) - start )) s"
  [ "$code" -eq 0 ] || failed+=("$step")
done
echo "progress $total/$total done"
if [ ${#failed[@]} -gt 0 ]; then
  echo "FAILED steps: ${failed[*]}"
  exit 1
fi
echo "all steps passed"
