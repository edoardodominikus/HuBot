"""Verify saved SO101 calibration against READ-only motor register values."""
import hashlib
import json
from datetime import datetime, timezone

from common import ROOT, arm_side, calibration_path, hardware, open_bus, read_status


def main():
    cfg = hardware()
    path = calibration_path()
    report = {"timestamp_utc": datetime.now(timezone.utc).isoformat(), "status": "FAIL",
              "calibration_file": str(path), "motors": [], "motor_write_commands_sent": False,
              "scope": "File integrity and motor readback only. Does not certify collision clearance, cable travel, physical joint identity or completeness of the manually measured range."}
    bus = None
    try:
        content = path.read_bytes()
        report["sha256"] = hashlib.sha256(content).hexdigest()
        cal = json.loads(content)
        if set(cal) != set(cfg["motors"]):
            raise ValueError("Calibration must contain exactly the six configured joints")
        for name, mid in cfg["motors"].items():
            c = cal[name]
            if any(type(c.get(k)) is not int for k in ("id", "drive_mode", "homing_offset", "range_min", "range_max")):
                raise ValueError(f"{name}: calibration fields must be integers")
            if c["id"] != mid or c["drive_mode"] != 0:
                raise ValueError(f"{name}: unexpected ID or software drive mode")
            if not 0 <= c["range_min"] < c["range_max"] <= 4095:
                raise ValueError(f"{name}: invalid recorded encoder interval")
            if not -2047 <= c["homing_offset"] <= 2047:
                raise ValueError(f"{name}: invalid STS homing offset")
        report["file_validation"] = "PASS"
        bus = open_bus()
        fields = {"homing_offset": "Homing_Offset", "range_min": "Min_Position_Limit", "range_max": "Max_Position_Limit"}
        for name, mid in cfg["motors"].items():
            c = cal[name]
            row = {"name": name, "id": mid, "status": "FAIL"}
            report["motors"].append(row)
            row["model_number"] = read_status(bus, name, "Model_Number")
            if row["model_number"] != bus._models[cfg["expected_model"]][0]:
                raise RuntimeError(f"{name}: model mismatch")
            row["device_id"] = read_status(bus, name, "ID")
            if row["device_id"] != mid:
                raise RuntimeError(f"{name}: reported ID mismatch")
            row["device_calibration"] = {key: read_status(bus, name, reg) for key, reg in fields.items()}
            row["matches_file"] = all(row["device_calibration"][k] == c[k] for k in fields)
            if not row["matches_file"]:
                raise RuntimeError(f"{name}: saved calibration does not match motor registers, stop without writing")
            for key, reg in (("torque", "Torque_Enable"), ("operating_mode", "Operating_Mode"),
                             ("position_raw", "Present_Position"), ("servo_status", "Status")):
                row[key] = read_status(bus, name, reg)
            row["current_within_recorded_range"] = c["range_min"] <= row["position_raw"] <= c["range_max"]
            row["recorded_span_counts"] = c["range_max"] - c["range_min"]
            if row["torque"] != 0 or row["operating_mode"] != 0 or row["servo_status"] != 0:
                raise RuntimeError(f"{name}: unexpected torque, operating mode or fault status. No recovery command sent.")
            row["status"] = "PASS"
        report["status"] = "PASS"
        report["all_current_positions_within_recorded_ranges"] = all(r["current_within_recorded_range"] for r in report["motors"])
    except Exception as exc:
        report["error"] = str(exc)
    finally:
        if bus is not None:
            bus.disconnect(disable_torque=False)
        text = json.dumps(report, indent=2) + "\n"
        side = "" if arm_side() == "left" else f"-{arm_side()}"
        (ROOT / f"diagnostics/calibration-verification{side}.json").write_text(text)
        stamp = report["timestamp_utc"].replace(":", "").replace("+", "_")
        (ROOT / f"diagnostics/calibration-verification{side}-{stamp}.json").write_text(text)
        print(text)
    return 0 if report["status"] == "PASS" else 1

if __name__ == "__main__":
    raise SystemExit(main())
