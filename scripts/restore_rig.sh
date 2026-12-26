#!/bin/bash
# Put the Team 7 rig files (rig/) where the programs read them. Existing files are never overwritten.
#
# These files belong to one physical setup: two arms, one D435i and one table. On another rig use them only as
# examples and follow docs/reproduce.md, because a wrong calibration can drive an arm into the table.
# Motion stays off: the motion settings are the shared copies with every "approved" flag set to false.
set -euo pipefail
cd "$(dirname "$0")/.."
HW="${SO101_HARDWARE:-hardware}"
SURVEY=outputs/lack_d435i/table_20261218_181958

put() {  # source, destination
  if [[ -e "$2" ]]; then
    if cmp -s "$1" "$2"; then echo "same     $2"; else echo "KEPT     $2 (yours differs from $1)"; fi
    return
  fi
  mkdir -p "$(dirname "$2")"
  cp "$1" "$2"
  echo "restored $2"
}

if [[ "${1:-}" != "--this-is-the-team7-rig" && "${1:-}" != "--simulation-only" ]]; then
  echo "Usage: bash scripts/restore_rig.sh --this-is-the-team7-rig   (you have the same two arms and table)"
  echo "       bash scripts/restore_rig.sh --simulation-only         (no arms connected, for tests and reading)"
  exit 2
fi

put rig/table_survey/marker_pose.json      "$SURVEY/marker_pose.json"
put rig/table_survey/survey.json           "$SURVEY/survey.json"
put rig/table_survey/rgb.png               "$SURVEY/rgb.png"
put rig/table_survey/d435i_factory.json    outputs/integration/d435i_factory_20261214.json
put rig/arm_check/left.json                outputs/integration/arm_check_1797243647124174481/left.json
put rig/arm_check/right.json               outputs/integration/arm_check_1797243647124174481/right.json
put rig/web_motion/default_pose.json       outputs/integration/web_motion/default_pose.json
# Earlier surveys, needed by the simulated table (scripts/connected_sim.py) and the tests.
while IFS= read -r f; do put "rig/recorded/$f" "outputs/$f"; done < <(cd rig/recorded && find . -type f | sed 's#^\./##' | sort)
put rig/settings/stand_setup.json          configs/stand_setup.json
put hardware/configs/motion.left-validated.json          "$HW/configs/motion.json"
put hardware/configs/right/motion.right-validated.json   "$HW/configs/right/motion.json"
put rig/settings/hardware.json             "$HW/configs/hardware.json"
put rig/settings/right/hardware.json       "$HW/configs/right/hardware.json"
if [[ "$1" == "--simulation-only" ]]; then
  echo "NOTE: delete $HW/configs/hardware.json and $HW/configs/right/hardware.json before connecting your own arms."
fi
echo "Done. No motion is approved. Read docs/reproduce.md before switching on any 'approved' flag."
