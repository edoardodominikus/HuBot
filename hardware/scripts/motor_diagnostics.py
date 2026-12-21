"""Transmit model/register READ requests only, never motor writes or torque changes."""
import argparse
import json
from datetime import datetime, timezone

from common import (
    ROOT,
    add_arm_argument,
    fault_names,
    hardware,
    open_bus,
    read_status,
    select_arm,
)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    add_arm_argument(p)
    p.add_argument("--port")
    p.add_argument("--power-spec-confirmed", action="store_true", help="Operator has verified the connected kit and supply labels")
    p.add_argument("--output", type=str, default=None, help="default diagnostics/motors.json (right arm: motors-right.json)")
    args = p.parse_args()
    side = select_arm(args.arm)
    args.output = args.output or str(ROOT / ("diagnostics/motors.json" if side == "left" else f"diagnostics/motors-{side}.json"))
    if not args.power_spec_confirmed:
        p.error("Verify the actual supply and kit specifications, then explicitly pass --power-spec-confirmed. No port opened.")
    report = {"timestamp_utc": datetime.now(timezone.utc).isoformat(), "status": "FAIL", "motors": [
        {"name": name, "id": mid, "status": "NOT TESTED"} for name, mid in hardware()["motors"].items()
    ], "scope": "Expected IDs 1..6 at configured baudrate only. Duplicate IDs, extra motors and gearing cannot be ruled out by these reads."}
    bus = None
    try:
        bus = open_bus(args.port, identify_only=True)
        for row in report["motors"]:
            name = row["name"]
            motor = bus.motors[name]
            row["status"] = "FAIL"
            try:
                model = read_status(bus, name, "Model_Number")
                expected = bus._models[motor.model][0]
                row.update(model_number=model, expected_model_number=expected)
                if model != expected:
                    raise RuntimeError("Model mismatch. Stop, verify hardware, do not configure or calibrate.")
                for reg in ("ID", "Firmware_Major_Version", "Firmware_Minor_Version", "Present_Position", "Present_Voltage", "Present_Temperature", "Torque_Enable", "Operating_Mode", "Min_Position_Limit", "Max_Position_Limit", "Homing_Offset", "Status"):
                    row[reg] = read_status(bus, name, reg)
                row["voltage_v"] = row["Present_Voltage"] * 0.1
                row["temperature_c"] = row["Present_Temperature"]
                row["faults"] = fault_names(row["Status"])
                if row["Status"]:
                    raise RuntimeError(f"Servo status has faults: {row['faults']}")
                if row["ID"] != motor.id:
                    raise RuntimeError("Reported motor ID does not match its bus address")
                row["status"] = "PASS"
            except (OSError, RuntimeError, KeyError, ValueError) as e:
                row["error"] = str(e)
                print(json.dumps(row), flush=True)
                # Stop at the first unexplained communication/model/fault error.
                raise
            print(json.dumps(row), flush=True)
        report["status"] = "PASS"
    except Exception as e:
        report["error"] = str(e)
    finally:
        if bus is not None:
            bus.disconnect(disable_torque=False)
        path = __import__("pathlib").Path(args.output)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return 0 if report["status"] == "PASS" else 1

if __name__ == "__main__":
    raise SystemExit(main())
