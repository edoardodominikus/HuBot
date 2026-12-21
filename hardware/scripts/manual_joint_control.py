"""Guarded single-joint control, unavailable until calibration and profile review."""
import argparse
import json
import math
import select
import signal
import sys
import time
from dataclasses import asdict

from common import (
    ROOT,
    add_arm_argument,
    arm_side,
    hardware,
    load_profile,
    open_bus,
    read_status,
    select_arm,
)
from common import calibration_path as common_calibration_path


def validated_profile(profile, joint, gripper=False):
    if profile.get("approved") is not True or not profile.get("specification_source") or not profile.get("reviewed_by"):
        raise RuntimeError("Motion profile is not reviewed and approved. No motor connection opened.")
    for key in ("speed_raw", "acceleration_raw", "torque_limit_raw", "step_raw", "max_step_raw", "max_session_displacement_raw", "max_motion_commands", "tracking_tolerance_raw", "settle_timeout_seconds"):
        value = profile.get(key)
        if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"Missing positive documented and reviewed value: {key}")
        if key != "settle_timeout_seconds" and int(value) != value:
            raise ValueError(f"{key} must be an integer raw register value")
    if profile["step_raw"] > profile["max_step_raw"] or profile["step_raw"] > profile["max_session_displacement_raw"]:
        raise ValueError("Step exceeds a reviewed movement bound")
    if profile["torque_limit_raw"] > 1000:
        raise ValueError("Torque limit exceeds the STS register range")
    if profile["max_motion_commands"] != 2:
        raise ValueError("The prepared first-motion profile permits one nudge and one return only")
    limits = profile.get("validated_ranges_raw", {}).get(joint)
    if not isinstance(limits, list) or len(limits) != 2 or not all(type(v) is int for v in limits) or limits[0] >= limits[1]:
        raise ValueError("A physically reviewed range is required for this joint, including wrist_roll")
    if gripper and (profile.get("joint_tests_passed") is not True or profile.get("gripper_open_direction") not in (-1, 1)):
        raise ValueError("Gripper testing requires completed joint tests and a verified opening direction")
    return limits

EVENTS = []  # written to diagnostics/joint-test-<arm>-<joint>-<time>.json when the program ends


def note(event, **fields):
    EVENTS.append(dict(fields, event=event, t=round(time.monotonic(), 3)))


SETTLE_CORRECTIONS_MAX = 3   # extra goal adjustments after the joint stops short
SETTLE_CORRECTION_MAX_RAW = 40  # largest total offset of the goal from the target
STILL_SAMPLES = 5            # 0.5 s window; at most STILL_SPREAD_RAW change counts as stopped
STILL_SPREAD_RAW = 2
MIN_MOVE_SECONDS = 1.5       # never correct before the joint has had time to start (accel ramp, stiction)


def settle(bus, joint, target, lo, hi, profile, clock=time.monotonic, sleep=time.sleep):
    """Wait until the joint is within tolerance of target.

    A P-only servo loop stops short under friction or gravity. When the joint
    has stopped outside tolerance, push the goal past the target by the
    remaining error (bounded and inside [lo, hi]) and wait again. Only
    Goal_Position is written. Each attempt has its own timeout.
    """
    tolerance = profile["tracking_tolerance_raw"]
    corrections_max = int(profile.get("settle_corrections_max", SETTLE_CORRECTIONS_MAX))
    offset_max = int(profile.get("settle_correction_max_raw", SETTLE_CORRECTION_MAX_RAW))
    goal = target
    corrections = 0
    started = clock()
    deadline = started + profile["settle_timeout_seconds"]
    recent = []
    while True:
        current = read_status(bus, joint, "Present_Position")
        print(f"{joint} current={current} target={target}" + (f" goal={goal}" if goal != target else ""), flush=True)
        if abs(current - target) <= tolerance:
            return current
        recent = (recent + [current])[-STILL_SAMPLES:]
        stopped = len(recent) == STILL_SAMPLES and max(recent) - min(recent) <= STILL_SPREAD_RAW
        if stopped and clock() - started >= MIN_MOVE_SECONDS and corrections < corrections_max:
            offset = max(-offset_max, min(offset_max, (goal - target) + (target - current)))
            new_goal = max(lo, min(hi, target + offset))
            if new_goal != goal:
                corrections += 1
                goal = new_goal
                print(f"{joint} stopped {target - current:+d} counts from target; correction {corrections}/{corrections_max}: goal {goal}", flush=True)
                bus.write("Goal_Position", joint, goal, normalize=False)
                started = clock()
                deadline = started + profile["settle_timeout_seconds"]
                recent = []
        if clock() >= deadline:
            raise RuntimeError("Movement timed out. Stop and inspect, do not retry automatically.")
        sleep(0.1)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    add_arm_argument(p)
    p.add_argument("--joint", required=True, choices=list(hardware()["motors"]))
    p.add_argument("--allow-motion", action="store_true")
    p.add_argument("--gripper-test", action="store_true")
    a = p.parse_args()
    select_arm(a.arm)
    if not a.allow_motion:
        p.error("No motor connection opened. Use joint_monitor.py for monitoring. Motion requires separate explicit approval.")
    if (a.joint == "gripper") != a.gripper_test:
        p.error("Gripper requires --joint gripper --gripper-test, after successful joint tests")
    profile = load_profile()
    lo, hi = validated_profile(profile, a.joint, a.gripper_test)
    cfg = hardware()
    if not cfg.get("servo_voltage_variant_confirmed", cfg.get("servo_voltage_variant_label_verified", False)):
        raise RuntimeError("Actual servo electrical variant has not been verified. No motor connection opened.")
    calibration_path = ROOT / profile["calibration_file"]
    if calibration_path.resolve() != common_calibration_path().resolve():
        raise ValueError(f"Expected the {arm_side()} arm's calibration")
    raw = json.loads(calibration_path.read_text())
    if set(raw) != set(hardware()["motors"]):
        raise ValueError("Calibration must contain all six expected motors")
    from lerobot.motors import MotorCalibration
    calibration = {k: MotorCalibration(**v) for k, v in raw.items()}
    for name, mid in hardware()["motors"].items():
        c = calibration[name]
        if c.id != mid or c.range_min >= c.range_max:
            raise ValueError(f"Invalid calibration for {name}")
    if not calibration[a.joint].range_min <= lo < hi <= calibration[a.joint].range_max:
        raise ValueError("Reviewed range exceeds calibrated limits")
    bus = open_bus()
    torque_may_be_on = False
    torque_off_verified = False
    original_torque_limit = None
    torque_limit_changed = False
    original_acceleration = None
    original_speed = None
    acceleration_changed = False
    speed_changed = False
    def interrupted(*_):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, interrupted)
    try:
        actual = bus.read_calibration()
        if any(asdict(actual[k]) != asdict(calibration[k]) for k in calibration):
            raise RuntimeError("Device calibration does not match the saved file. Do not overwrite or continue.")
        bus.calibration = calibration
        for name in bus.motors:
            if read_status(bus, name, "Torque_Enable") != 0:
                raise RuntimeError(f"{name} already has torque enabled. Stop and establish a supported, known state.")
        if read_status(bus, a.joint, "Operating_Mode") != 0:
            raise RuntimeError("Selected motor is not in calibrated position mode. Do not reconfigure automatically.")
        torque_off_verified = True
        phase = read_status(bus, a.joint, "Phase")
        minimum_physical_speed_raw = 50 if phase & 0x04 else 1
        if int(profile["speed_raw"]) != minimum_physical_speed_raw:
            raise RuntimeError("Prepared speed does not match the motor's documented minimum physical speed")
        if not 1 <= int(profile["acceleration_raw"]) <= read_status(bus, a.joint, "Maximum_Acceleration"):
            raise RuntimeError("Requested acceleration exceeds the motor's reported ceiling")
        if not 1 <= int(profile["torque_limit_raw"]) <= 1000:
            raise RuntimeError("Temporary torque limit is outside the documented STS range")
        current = read_status(bus, a.joint, "Present_Position")
        if not lo <= current <= hi:
            raise RuntimeError("Current position is outside the reviewed range. No automatic recovery motion.")
        print(f"Read-only preflight passed. {a.joint} position={current}, Phase={phase}, torque off.")
        print(f"Prepared settings: speed={minimum_physical_speed_raw} (minimum physical speed), acceleration={profile['acceleration_raw']}, temporary torque cap={profile['torque_limit_raw']}/1000.")
        print(f"One nudge is {profile['step_raw']} counts, about {profile['step_raw'] * 360 / 4096:.2f} degrees. The return target is the initial measured position.")
        print("Support the arm and every unpowered joint. Secure the mount. Clear the gripper and workspace.")
        print("Stay physically present. Keep the motor power disconnect within immediate reach.")
        print("Ctrl+C requests torque off for the selected joint. If communication fails, disconnect 12 V motor power immediately.")
        print("Removing power releases holding torque and the arm may fall. Support it before normal shutdown.")
        if input(f"Explicit operator approval, type ARM {a.joint}: ").strip() != f"ARM {a.joint}":
            return 0
        current = read_status(bus, a.joint, "Present_Position")
        if not lo <= current <= hi:
            raise RuntimeError("Current position is outside the reviewed range. No automatic recovery motion.")
        origin = current
        note("start", arm=arm_side(), joint=a.joint, origin=origin, range=[lo, hi])
        original_torque_limit = read_status(bus, a.joint, "Torque_Limit")
        if not 0 <= original_torque_limit <= 1000:
            raise RuntimeError("Unexpected original torque limit. No motion settings changed.")
        original_acceleration = read_status(bus, a.joint, "Acceleration")
        original_speed = read_status(bus, a.joint, "Goal_Speed")
        # The vendor's first-motion workflow recommends 30 percent torque.
        # This volatile cap is restored after the selected joint is torque-off.
        torque_limit_changed = True
        bus.write("Torque_Limit", a.joint, int(profile["torque_limit_raw"]), normalize=False)
        if read_status(bus, a.joint, "Torque_Limit") != int(profile["torque_limit_raw"]):
            raise RuntimeError("Temporary torque cap readback failed")
        acceleration_changed = True
        bus.write("Acceleration", a.joint, int(profile["acceleration_raw"]), normalize=False)
        if read_status(bus, a.joint, "Acceleration") != int(profile["acceleration_raw"]):
            raise RuntimeError("Acceleration setting readback failed")
        speed_changed = True
        bus.write("Goal_Speed", a.joint, int(profile["speed_raw"]), normalize=False)
        if read_status(bus, a.joint, "Goal_Speed") != int(profile["speed_raw"]):
            raise RuntimeError("Speed setting readback failed")
        # An STS Goal_Position write may itself enable torque, even at the current position.
        torque_may_be_on = True
        torque_off_verified = False
        bus.write("Goal_Position", a.joint, current, normalize=False)
        torque_state = read_status(bus, a.joint, "Torque_Enable")
        if torque_state == 0:
            bus.enable_torque([a.joint])
        elif torque_state != 1:
            raise RuntimeError(f"Unexpected selected joint torque state {torque_state}")
        if read_status(bus, a.joint, "Torque_Enable") != 1:
            raise RuntimeError("Selected joint torque did not enable as expected")
        target = current
        accepted_motion_commands = 0
        first_direction = None
        session_limit = int(profile["max_session_displacement_raw"])
        print(f"Initial position={origin}. Test window=[{max(lo, origin - session_limit)},{min(hi, origin + session_limit)}].")
        print("Enter + or - for one small step, r to return to the initial position, or q to release torque and quit.")
        print("After the nudge, only r or q is accepted. Torque releases after the return.")
        if a.gripper_test:
            print("Enter o for a small opening step or c for a small closing step. No object in the gripper.")
        while True:
            current = read_status(bus, a.joint, "Present_Position")
            if abs(current - target) > profile["tracking_tolerance_raw"]:
                raise RuntimeError("Tracking error. Stop, inspect load and communication, do not increase force.")
            print(f"{a.joint} current={current} target={target} range=[{lo},{hi}] > ", end="", flush=True)
            while not select.select([sys.stdin], [], [], 0.2)[0]:
                current = read_status(bus, a.joint, "Present_Position")
                if abs(current - target) > profile["tracking_tolerance_raw"]:
                    raise RuntimeError("Tracking error while waiting for operator input")
            line = sys.stdin.readline()
            if not line:
                raise KeyboardInterrupt
            cmd = line.strip().lower()
            if cmd == "q":
                break
            if accepted_motion_commands == 1:
                if cmd == "r":
                    direction = -first_direction
                    new_target = origin
                else:
                    print("Only r or q is allowed after the first nudge")
                    continue
            else:
                if a.gripper_test:
                    direction = profile["gripper_open_direction"] if cmd == "o" else -profile["gripper_open_direction"] if cmd == "c" else 0
                else:
                    direction = 1 if cmd == "+" else -1 if cmd == "-" else 0
                if not direction:
                    continue
                new_target = current + direction * int(profile["step_raw"])
                if abs(new_target - origin) > session_limit:
                    print("Rejected: target exceeds the small test window around the measured start position")
                    continue
            for name in bus.motors:
                if name != a.joint and read_status(bus, name, "Torque_Enable"):
                    raise RuntimeError("Another joint has torque enabled. Stop the initial single-joint test.")
            current = read_status(bus, a.joint, "Present_Position")
            if abs(current - target) > profile["tracking_tolerance_raw"]:
                raise RuntimeError("Joint moved unexpectedly while awaiting input")
            if not lo <= new_target <= hi:
                print("Rejected: target would exceed reviewed calibrated range")
                continue
            bus.write("Goal_Position", a.joint, new_target, normalize=False)
            target = new_target
            if accepted_motion_commands == 0:
                first_direction = direction
            accepted_motion_commands += 1
            settle(bus, a.joint, target, lo, hi, profile)
            note("moved", command=cmd, target=target, position=read_status(bus, a.joint, "Present_Position"))
            if accepted_motion_commands == 2:
                print("Nudge and return completed. Releasing torque.", flush=True)
                break
    except KeyboardInterrupt:
        print("Interrupted. Requesting selected joint torque off. Support the arm.")
        return 130
    finally:
        try:
            if torque_may_be_on:
                try:
                    bus.disable_torque([a.joint], num_retry=0)
                    if read_status(bus, a.joint, "Torque_Enable"):
                        raise RuntimeError("Torque-off verification failed")
                    torque_off_verified = True
                except Exception:
                    print("STOP: torque-off could not be verified. Disconnect motor power immediately. Support the arm when possible.", flush=True)
                    raise
            if torque_off_verified:
                restore_errors = []
                for changed, register, original in (
                    (speed_changed, "Goal_Speed", original_speed),
                    (acceleration_changed, "Acceleration", original_acceleration),
                    (torque_limit_changed, "Torque_Limit", original_torque_limit),
                ):
                    if changed and original is not None:
                        try:
                            bus.write(register, a.joint, original, normalize=False)
                            if read_status(bus, a.joint, register) != original:
                                restore_errors.append(register)
                        except Exception as exc:
                            restore_errors.append(f"{register}: {exc}")
                if restore_errors:
                    raise RuntimeError("Torque is off, but these original volatile settings were not restored: " + ", ".join(restore_errors))
        finally:
            bus.disconnect(disable_torque=False)
    return 0

def run():
    rc, error = None, None
    try:
        rc = main()
        return rc
    except BaseException as exc:
        error = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        if EVENTS:
            from datetime import datetime, timezone
            start = EVENTS[0]
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            path = ROOT / "diagnostics" / f"joint-test-{start['arm']}-{start['joint']}-{stamp}.json"
            path.write_text(json.dumps({"events": EVENTS, "exit_code": rc, "error": error}, indent=1) + "\n")
            print(f"Log: {path.relative_to(ROOT)}", flush=True)


if __name__ == "__main__":
    raise SystemExit(run())
