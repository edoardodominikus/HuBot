"""Read-only motor and motion-register audit before a supervised joint test."""
import json
from datetime import datetime, timezone

from common import ROOT, hardware, open_bus, read_status, fault_names


def main():
    cfg = hardware()
    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "status": "FAIL",
        "scope": "Read-only register audit. No torque, target, speed, acceleration, limit, ID, firmware, or calibration writes.",
        "motor_write_commands_sent": False,
        "motors": [],
    }
    bus = None
    try:
        bus = open_bus()
        for name, mid in cfg["motors"].items():
            row = {"name": name, "expected_id": mid, "status": "NOT TESTED"}
            report["motors"].append(row)
            row["status"] = "FAIL"
            row["model_number"] = read_status(bus, name, "Model_Number")
            row["id"] = read_status(bus, name, "ID")
            row["firmware"] = [
                read_status(bus, name, "Firmware_Major_Version"),
                read_status(bus, name, "Firmware_Minor_Version"),
            ]
            for register in (
                "Present_Position",
                "Torque_Enable",
                "Operating_Mode",
                "Phase",
                "Acceleration",
                "Goal_Speed",
                "Maximum_Acceleration",
                "Torque_Limit",
                "Present_Speed",
                "Present_Load",
                "Present_Voltage",
                "Present_Temperature",
                "Status",
            ):
                row[register] = read_status(bus, name, register)
            row["present_voltage_v"] = row["Present_Voltage"] * 0.1
            row["faults"] = fault_names(row["Status"])
            if row["model_number"] != bus._models[bus.motors[name].model][0]:
                raise RuntimeError(f"{name}: model number mismatch")
            if row["id"] != mid:
                raise RuntimeError(f"{name}: ID does not match expected bus mapping")
            if row["Torque_Enable"] != 0:
                raise RuntimeError(f"{name}: torque is enabled. Do not start a test")
            if row["Operating_Mode"] != 0:
                raise RuntimeError(f"{name}: motor is not in position mode")
            if row["Status"] != 0:
                raise RuntimeError(f"{name}: servo status reports {row['faults']}")
            row["status"] = "PASS"
        report["status"] = "PASS"
    except Exception as exc:
        report["error"] = str(exc)
    finally:
        if bus is not None:
            bus.disconnect(disable_torque=False)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        archive = ROOT / "diagnostics" / f"motion-preflight-{stamp}.json"
        archive.write_text(json.dumps(report, indent=2) + "\n")
        (ROOT / "diagnostics/motion-preflight.json").write_text(json.dumps(report, indent=2) + "\n")
        report["archive"] = str(archive)
    print(json.dumps(report, indent=2))
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
