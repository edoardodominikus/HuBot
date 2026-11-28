#!/usr/bin/env bash
# Never invoked automatically. Calibration writes motor calibration and settings.
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/env.sh"
cd "$SO101_ROOT"
# Which arm: SO101_ARM=left (default) or right. The right arm uses configs/right/ and so101_right.json.
arm="${SO101_ARM:-left}"
[[ "$arm" == left || "$arm" == right ]] || { echo "STOP: SO101_ARM must be left or right" >&2; exit 1; }
export SO101_ARM="$arm"
python - <<'PY'
import sys
sys.path.insert(0, 'scripts')
from common import hardware
cfg = hardware()
if not cfg['hardware_confirmed']:
    raise SystemExit('STOP: complete and verify hardware inventory before calibration.')
if not cfg.get('servo_voltage_variant_confirmed', cfg.get('servo_voltage_variant_label_verified', False)):
    raise SystemExit('STOP: verify the actual servo electrical variant before calibration. Model 777 alone does not prove 12 V compatibility.')
PY
port="$(python - <<'PY'
import sys
sys.path.insert(0, 'scripts')
from common import hardware
print(hardware()['port'])
PY
)"
[[ -n "$port" ]] || { echo 'STOP: configure the stable serial path in configs/hardware.json.' >&2; exit 1; }
cat <<'TEXT'
Calibration needs explicit approval in the current session and the operator physically present.
Secure the arm to the bench, disconnect the second arm, clear obstacles, remove any payload.
Verify the actual motor supply matches this kit, with its disconnect immediately reachable.
Support the arm before torque is disabled. Do not force a powered or blocked joint.
The official connection configures motor registers. Calibration then disables torque,
asks for the middle-of-range pose, writes homing offsets, and records manual travel.
Follow the official prompts and diagram. Move joints gently, one at a time.
Do not force mechanical stops, wind wrist cables, collide with the table, or invent limits.
TEXT
read -r -p "Type CALIBRATE so101_${arm} only after approval and physical preparation: " answer
[[ "$answer" == "CALIBRATE so101_${arm}" ]] || exit 1
python scripts/backup_calibration.py
snapshot="calibration_backups/precalibration-registers-$(date -u +%Y%m%dT%H%M%S%N).json"
python scripts/motor_diagnostics.py --power-spec-confirmed --output "$snapshot"
python - "$snapshot" <<'PY'
import json
import sys
report = json.load(open(sys.argv[1]))
if report['status'] != 'PASS' or any(row.get('Torque_Enable') != 0 for row in report['motors']):
    raise SystemExit('STOP: inventory failed or a motor already has torque enabled. Support the arm and diagnose without automatic recovery.')
PY
mkdir -p configs/calibration
set +e
lerobot-calibrate \
  --robot.type=so101_follower \
  --robot.port="$port" \
  --robot.id="so101_${arm}" \
  --robot.calibration_dir="$SO101_ROOT/configs/calibration"
status=$?
set -e
python scripts/backup_calibration.py || { ((status != 0)) || status=1; }
exit "$status"
