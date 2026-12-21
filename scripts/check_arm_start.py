"""Read only preflight for both controllers. Produces snapshots, never motion permission."""

import hashlib
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WS = Path(os.environ.get("SO101_HARDWARE", ROOT / "hardware"))


def compare(motors, profile, *, passive=False):
    limits = profile["validated_ranges_raw"]
    problems = []
    if not all(
        (
            profile["approved"],
            profile["joint_tests_passed"],
            profile["multi_joint"]["approved"],
            profile["grasp"]["approved"] is (not passive),
        )
    ):
        problems.append("Profile approvals incomplete")
    if passive:
        stream = profile["streaming"]
        if (
            stream["approved"] is not True
            or stream.get("fast", {}).get("approved", False) is not False
            or not 0 < stream["max_speed_raw_per_s"] <= 20
            or not 0 < profile["multi_joint"]["max_speed_raw_per_s"] <= 20
        ):
            problems.append("Passive jaw stream settings not verified")
    if len(motors) != 6 or set(motors) != set(limits):
        problems.append("Joint inventory mismatch")
    for name, row in motors.items():
        lo, hi = limits[name]
        pos = row["Present_Position"]
        if passive:
            if not row["Min_Position_Limit"] <= lo < hi <= row["Max_Position_Limit"]:
                problems.append(f"{name} profile exceeds calibrated travel")
            if name != "gripper" and min(pos - lo, hi - pos) < 30:
                problems.append(f"{name} below 30 count planning margin")
        if not lo <= pos <= hi:
            problems.append(f"{name} {pos} outside approved [{lo}, {hi}]")
        if (
            row["Torque_Enable"]
            or row["Status"]
            or row["Operating_Mode"]
            or row["Present_Temperature"] >= 55
        ):
            problems.append(f"{name} unsafe motor state")
        if not row["matches_calibration"]:
            problems.append(f"{name} calibration mismatch")
    return problems


def audit(side):
    sys.path.insert(0, str(WS / "scripts"))
    import common

    common.select_arm(side)
    cfg = common.hardware()
    profile = common.load_profile()
    cal = common.calibration_path().read_bytes()
    expected = json.loads(cal)
    motors = {}
    bus = common.open_bus()
    try:
        for name, mid in cfg["motors"].items():
            row = {
                reg: common.read_status(bus, name, reg)
                for reg in (
                    "ID",
                    "Model_Number",
                    "Torque_Enable",
                    "Status",
                    "Operating_Mode",
                    "Present_Temperature",
                    "Present_Position",
                    "Present_Load",
                    "Present_Voltage",
                    "Homing_Offset",
                    "Min_Position_Limit",
                    "Max_Position_Limit",
                )
            }
            c = expected[name]
            row["matches_calibration"] = (
                row["ID"] == mid == c["id"]
                and c["drive_mode"] == 0
                and row["Model_Number"] == bus._models[cfg["expected_model"]][0]
                and row["Homing_Offset"] == c["homing_offset"]
                and row["Min_Position_Limit"] == c["range_min"]
                and row["Max_Position_Limit"] == c["range_max"]
            )
            motors[name] = row
    finally:
        bus.disconnect(disable_torque=False)
    return dict(
        arm=side,
        port=cfg["port"],
        time_ns=time.time_ns(),
        monotonic_ns=time.monotonic_ns(),
        calibration_sha256=hashlib.sha256(cal).hexdigest(),
        motors=motors,
        limits=profile["validated_ranges_raw"],
        blocks=compare(motors, profile),
        passive_joint_blocks=compare(motors, profile, passive=True),
        gripper_enabled_in_profile=profile["grasp"]["approved"],
        motion_allowed=False,
    )


if __name__ == "__main__":
    folder = Path("outputs/integration") / f"arm_check_{time.time_ns()}"
    folder.mkdir()
    print(folder)
    blocked = False
    for side in ("left", "right"):
        row = audit(side)
        (folder / f"{side}.json").write_text(json.dumps(row, indent=2))
        print(
            side, row["blocks"], [v["Present_Position"] for v in row["motors"].values()]
        )
        if not row["gripper_enabled_in_profile"]:
            print(
                side,
                "passive joint checks",
                row["passive_joint_blocks"],
                "grasp disabled, no motion authorization",
            )
        blocked |= bool(row["blocks"])
    sys.exit(2 if blocked else 0)
