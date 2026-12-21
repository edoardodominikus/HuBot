"""Supervised whole-arm hold and slow pose moves for the SO-101 (left).

    ./scripts/run.sh python scripts/move_pose.py --allow-motion --hold 10
    ./scripts/run.sh python scripts/move_pose.py --allow-motion --pose hover_test

The five arm joints get torque at the profile's torque cap; the gripper stays
unpowered. Moves are interpolated in raw counts no faster than
multi_joint.max_speed_raw_per_s, every goal stays inside the reviewed ranges,
and a pose move returns to the measured start pose before torque is released.

Press Enter at any time to stop. The arm then freezes where it is and waits
for you to support it; press Enter again to release torque. Ctrl+C while it
waits releases torque immediately.
"""
import argparse
import json
import math
import select
import sys
import time
from dataclasses import asdict
from datetime import datetime, timezone

from common import config_path, load_profile, ROOT, add_arm_argument, hardware, open_bus, read_status, select_arm, write_reg
from manual_joint_control import (MIN_MOVE_SECONDS, SETTLE_CORRECTION_MAX_RAW, SETTLE_CORRECTIONS_MAX,
                                  STILL_SAMPLES, STILL_SPREAD_RAW)

ARM = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
TICK = 0.1
CONFIRM = "ARM WHOLE ARM"
CONTACT_BASELINE_S = 1.0  # contact lag baseline is taken this long into a move
SMOOTHSTEP_PEAK = 1.5  # peak speed of the smoothstep profile relative to its average


class Stop(Exception):
    """Operator or safety stop: freeze in place, then release once supported."""


class Contact(Stop):
    """A joint suddenly lagged more during a slow move: something is touching."""


def check_contact(changes, delta, where=""):
    """Contact = two joints past delta, or one joint past twice delta.

    A friction jump when a joint reverses shifts one joint's lag by about 20 counts and then stops;
    jaws pressing on the table load the lift, elbow and wrist together and keep growing.
    """
    over = {j: c for j, c in changes.items() if abs(c) > delta}
    if len(over) >= 2 or any(abs(c) > 2 * delta for c in over.values()):
        detail = ", ".join(f"{j} {c:+d}" for j, c in changes.items())
        raise Contact(f"lag changed {where}({detail}; contact = 2 joints over {delta} or 1 over {2 * delta})")


class Operator:
    def confirm(self, prompt):
        return input(prompt).strip()

    def pressed(self):
        if select.select([sys.stdin], [], [], 0)[0]:
            sys.stdin.readline()  # any line, or end of input, is a stop request
            return True
        return False

    def wait(self, prompt, monitor=None):
        print(prompt, flush=True)
        while not select.select([sys.stdin], [], [], TICK)[0]:
            if monitor:
                monitor()
        sys.stdin.readline()


def check_profile(profile, calibration):
    if profile.get("approved") is not True or profile.get("joint_tests_passed") is not True:
        raise RuntimeError("Single-joint tests must be approved and passed first. No motor connection opened.")
    mj = profile.get("multi_joint") or {}
    if mj.get("approved") is not True:
        raise RuntimeError("Whole-arm motion is not approved (configs/motion.json multi_joint.approved). No motor connection opened.")
    for key in ("max_speed_raw_per_s", "torque_limit_raw", "track_limit_raw", "max_move_raw"):
        v = mj.get(key)
        if type(v) is not int or v <= 0:
            raise ValueError(f"multi_joint.{key} must be a positive integer")
    servo = mj.get("servo_speed_raw", profile["speed_raw"])
    if type(servo) is not int or not 0 < servo <= 360:
        raise ValueError("multi_joint.servo_speed_raw must be an integer in 1..360")
    if mj["max_speed_raw_per_s"] * SMOOTHSTEP_PEAK > servo:
        raise ValueError("Peak interpolation speed would exceed the servo speed limit (multi_joint.servo_speed_raw)")
    for j, v in (mj.get("track_limit_overrides_raw") or {}).items():
        if j not in ARM or type(v) is not int or not 0 < v <= 120:
            raise ValueError(f"track_limit_overrides_raw.{j} must be an integer in 1..120")
    for j, v in (mj.get("torque_limit_overrides_raw") or {}).items():
        if j not in ARM or type(v) is not int or not 0 < v <= 600:
            raise ValueError(f"torque_limit_overrides_raw.{j} must be an integer in 1..600")
    if mj["torque_limit_raw"] > 1000:
        raise ValueError("Torque limit exceeds the STS register range")
    ranges = {}
    for j in ARM:
        r = profile.get("validated_ranges_raw", {}).get(j)
        if not isinstance(r, list) or len(r) != 2 or not all(type(v) is int for v in r) or r[0] >= r[1]:
            raise ValueError(f"A reviewed range is required for {j}")
        c = calibration[j]
        if not c["range_min"] <= r[0] < r[1] <= c["range_max"]:
            raise ValueError(f"Reviewed range for {j} exceeds calibrated limits")
        ranges[j] = tuple(r)
    return mj, ranges


START_TOLERANCE_RAW = 5  # counts a resting joint may read past its reviewed range at torque on


class Arm:
    def __init__(self, bus, profile, mj, ranges, clock=time.monotonic, sleep=time.sleep):
        self.bus, self.profile, self.mj, self.ranges = bus, profile, mj, ranges
        self.clock, self.sleep = clock, sleep
        self.goal = {}
        self.original = {}
        self.torque_may_be_on = False
        self.holding = False  # True only once every arm joint has verified torque
        self.samples = []
        self.t0 = clock()
        self.recorder = None  # arm_server.StateLog while a dataset episode is being recorded

    def positions(self):
        pos = {j: read_status(self.bus, j, "Present_Position") for j in ARM}
        self.samples.append({"t": round(self.clock() - self.t0, 2), "goal": dict(self.goal), "pos": pos})
        if self.recorder is not None:
            self.recorder.add("move", pos, self.goal)
        return pos

    def command(self, goals):
        for j in ARM:
            lo, hi = self.ranges[j]
            if not lo <= goals[j] <= hi:
                raise Stop(f"{j} goal {goals[j]} outside reviewed range [{lo}, {hi}]")
        for j in ARM:
            write_reg(self.bus, j, "Goal_Position", goals[j])
        self.goal = {j: int(goals[j]) for j in ARM}

    def track(self, pos, reference, limit):
        overrides = self.mj.get("track_limit_overrides_raw", {})
        for j in ARM:
            lim = overrides.get(j, limit)
            if abs(pos[j] - reference[j]) > lim:
                raise Stop(f"{j} is {pos[j] - reference[j]:+d} counts from where it should be (limit {lim})")

    def enable(self):
        bus, p = self.bus, self.profile
        for j in ARM:
            if read_status(bus, j, "Torque_Enable") != 0:
                raise RuntimeError(f"{j} already has torque enabled. Stop and establish a supported, known state.")
            if read_status(bus, j, "Operating_Mode") != 0:
                raise RuntimeError(f"{j} is not in position mode. Do not reconfigure automatically.")
        pos = self.positions()
        hold = {}
        for j in ARM:
            lo, hi = self.ranges[j]
            # 2026-12-14 (operator: "change 831 to be safe also"): a joint resting on its mechanical stop can
            # read a few counts past the calibrated end. Hold such a joint just inside its range (it moves at most
            # START_TOLERANCE_RAW counts, away from the stop). Anything further out is refused as before.
            if not lo - START_TOLERANCE_RAW <= pos[j] <= hi + START_TOLERANCE_RAW:
                raise RuntimeError(f"{j} at {pos[j]} is outside its reviewed range [{lo}, {hi}]. No torque applied.")
            hold[j] = min(max(pos[j], lo), hi)
            if hold[j] != pos[j]:
                print(f"{j} at {pos[j]} rests {abs(pos[j] - hold[j])} counts past its range end; holding at {hold[j]}.",
                      file=sys.stderr, flush=True)  # stderr: arm_server speaks JSON on stdout
        self.original = {j: {r: read_status(bus, j, r) for r in ("Torque_Limit", "Acceleration", "Goal_Speed")} for j in ARM}
        self.torque_may_be_on = True
        caps = self.mj.get("torque_limit_overrides_raw") or {}
        for j in ARM:
            settings = (("Torque_Limit", caps.get(j, self.mj["torque_limit_raw"])), ("Acceleration", p["acceleration_raw"]),
                        ("Goal_Speed", self.mj.get("servo_speed_raw", p["speed_raw"])))
            for reg, value in settings:
                write_reg(bus, j, reg, value)
                if read_status(bus, j, reg) != int(value):
                    raise RuntimeError(f"{j} {reg} readback failed")
        self.command(hold)  # an STS Goal_Position write may itself enable torque
        for j in ARM:
            if read_status(bus, j, "Torque_Enable") == 0:
                bus.enable_torque([j])
            if read_status(bus, j, "Torque_Enable") != 1:
                raise RuntimeError(f"{j} torque did not enable as expected")
        self.holding = True
        return hold  # the in-range start pose: moves back to it stay inside the reviewed range

    def normal_servo_limits(self):
        """(Goal_Speed, Acceleration) set on the arm joints at enable."""
        return self.mj.get("servo_speed_raw", self.profile["speed_raw"]), self.profile["acceleration_raw"]

    def servo_limits(self, speed, accel):
        """Set the servo Goal_Speed ceiling and Acceleration register on the arm joints (with readback)."""
        if not self.holding:
            raise Stop("servo limits change before enable")
        for j in ARM:
            for reg, value in (("Goal_Speed", speed), ("Acceleration", accel)):
                write_reg(self.bus, j, reg, value)
                if read_status(self.bus, j, reg) != int(value):
                    raise RuntimeError(f"{j} {reg} readback failed")

    def freeze(self):
        pos = self.positions()
        self.command({j: min(max(pos[j], self.ranges[j][0]), self.ranges[j][1]) for j in ARM})
        return pos

    def release(self):
        if not self.torque_may_be_on:
            return
        failed = []
        for j in ARM:
            try:
                self.bus.disable_torque([j], num_retry=0)
            except Exception as exc:
                failed.append(f"{j}: {exc}")
        for j in ARM:
            try:
                if read_status(self.bus, j, "Torque_Enable"):
                    failed.append(f"{j}: still on")
            except Exception as exc:
                failed.append(f"{j}: {exc}")
        if failed:
            print("STOP: torque-off could not be verified (" + "; ".join(failed) + "). Disconnect motor power now.", flush=True)
            raise RuntimeError("Torque-off verification failed")
        self.torque_may_be_on = False
        self.holding = False
        errors = []
        for j, regs in self.original.items():
            for reg, value in regs.items():
                try:
                    self.bus.write(reg, j, value, normalize=False)
                    if read_status(self.bus, j, reg) != value:
                        errors.append(f"{j} {reg}")
                except Exception as exc:
                    errors.append(f"{j} {reg}: {exc}")
        if errors:
            raise RuntimeError("Torque is off, but these settings were not restored: " + ", ".join(errors))

    # Motion -----------------------------------------------------------------

    def move(self, target, operator, speed=None, contact=None, settle=True):
        """Interpolate to target. speed (counts/s) may only be slower than the profile's.

        contact = {"joints": [...], "delta": n}: stop with Contact when a listed joint's lag
        behind its goal changes by more than n counts from the lag at the start of the move
        (for slow descents near the table). settle=False skips the correction phase.
        """
        start = dict(self.goal)
        dist = max(abs(target[j] - start[j]) for j in ARM)
        if dist > self.mj["max_move_raw"]:
            raise Stop(f"Move of {dist} counts exceeds multi_joint.max_move_raw {self.mj['max_move_raw']}")
        v = self.mj["max_speed_raw_per_s"] if speed is None else min(float(speed), self.mj["max_speed_raw_per_s"])
        if v <= 0:
            raise Stop("speed must be positive")
        base = None
        settle_ticks = int(round(CONTACT_BASELINE_S / TICK))  # direction reversal shifts lag by ~20 counts
        steps = max(1, math.ceil(SMOOTHSTEP_PEAK * dist / v / TICK))
        for k in range(1, steps + 1):
            s = k / steps
            s = s * s * (3 - 2 * s)
            goals = {j: round(start[j] + (target[j] - start[j]) * s) for j in ARM}
            self.command(goals)
            self.sleep(TICK)
            pos = self.positions()
            self.track(pos, goals, self.mj["track_limit_raw"])
            if contact and base is None and k >= settle_ticks:
                base = {j: pos[j] - goals[j] for j in contact["joints"]}
            elif base is not None:
                check_contact({j: (pos[j] - goals[j]) - base[j] for j in contact["joints"]}, contact["delta"])
            if operator.pressed():
                raise Stop("operator pressed Enter")
            if k % 10 == 0:
                print(f"  {k * 100 // steps:3d}%  " + "  ".join(f"{j}={pos[j]}" for j in ARM), flush=True)
        if not settle:
            for _ in range(5):
                self.sleep(TICK)
            return self.positions()
        return self.settle(target, operator, contact=contact)

    def settle(self, target, operator, contact=None):
        # 2026-12-15 (operator approved 10 -> 4 for the right arm's settling): an optional, tighter settle
        # tolerance for whole-arm moves; the gripper wait and the single-joint tool keep tracking_tolerance_raw.
        base_tol = self.profile["tracking_tolerance_raw"]
        st = (self.profile.get("multi_joint") or {}).get("settle_tolerance_raw", base_tol)
        # an int for every joint, or {joint: tolerance} with the others at tracking_tolerance_raw
        tols = {j: int(st.get(j, base_tol)) if isinstance(st, dict) else int(st) for j in ARM}
        timeout = self.profile["settle_timeout_seconds"]
        n_max = int(self.profile.get("settle_corrections_max", SETTLE_CORRECTIONS_MAX))
        off_max = int(self.profile.get("settle_correction_max_raw", SETTLE_CORRECTION_MAX_RAW))
        goal = dict(target)
        corrections = {j: 0 for j in ARM}
        started = {j: self.clock() for j in ARM}
        recent = {j: [] for j in ARM}
        deadline = self.clock() + timeout
        base = None
        while True:
            pos = self.positions()
            if contact:
                lag = {j: pos[j] - self.goal[j] for j in contact["joints"]}
                if base is None:
                    base = lag
                check_contact({j: lag[j] - base[j] for j in contact["joints"]}, contact["delta"], "while settling ")
            if all(abs(pos[j] - target[j]) <= tols[j] for j in ARM):
                return pos
            self.track(pos, target, self.mj["track_limit_raw"])
            for j in ARM:
                recent[j] = (recent[j] + [pos[j]])[-STILL_SAMPLES:]
                if abs(pos[j] - target[j]) <= tols[j]:
                    continue
                stopped = len(recent[j]) == STILL_SAMPLES and max(recent[j]) - min(recent[j]) <= STILL_SPREAD_RAW
                if stopped and self.clock() - started[j] >= MIN_MOVE_SECONDS and corrections[j] < n_max:
                    offset = max(-off_max, min(off_max, (goal[j] - target[j]) + (target[j] - pos[j])))
                    lo, hi = self.ranges[j]
                    new = max(lo, min(hi, target[j] + offset))
                    if new != goal[j]:
                        corrections[j] += 1
                        goal[j] = new
                        print(f"  {j} stopped {target[j] - pos[j]:+d} from target; correction {corrections[j]}/{n_max}: goal {new}", flush=True)
                        self.command(goal)
                        started[j] = self.clock()
                        recent[j] = []
                        deadline = self.clock() + timeout
            if self.clock() >= deadline:
                raise Stop("did not settle within tolerance: " + ", ".join(
                    f"{j} {pos[j] - target[j]:+d}" for j in ARM if abs(pos[j] - target[j]) > tols[j]))
            if operator.pressed():
                raise Stop("operator pressed Enter")
            self.sleep(TICK)


def session(arm, operator, target=None, hold_seconds=None, waypoints=None, stay=False):
    """Run one supervised hold or pose move. Returns a result dict."""
    result = {}
    try:
        start = arm.enable()
        result["start"] = start
        print("Torque on, holding the start pose.", flush=True)
        if hold_seconds is not None:
            end = arm.clock() + hold_seconds
            worst = {j: 0 for j in ARM}
            while arm.clock() < end:
                pos = arm.positions()
                for j in ARM:
                    worst[j] = max(worst[j], abs(pos[j] - start[j]))
                arm.track(pos, start, arm.mj["track_limit_raw"])
                if operator.pressed():
                    raise Stop("operator pressed Enter")
                arm.sleep(TICK)
            result["hold_max_drift"] = worst
            print("Hold finished. Largest drift from start: " + ", ".join(f"{j} {v}" for j, v in worst.items()), flush=True)
        else:
            route = list(waypoints) if waypoints else [target]
            result["reached"] = []
            for k, wp in enumerate(route):
                print(f"Moving to waypoint {k + 1}/{len(route)}.", flush=True)
                reached = arm.move(wp, operator)
                result["reached"].append(reached)
                print("  reached: " + ", ".join(f"{j} {reached[j]} ({reached[j] - wp[j]:+d})" for j in ARM), flush=True)
            final = route[-1]
            if stay:
                operator.wait("At the final pose. Press Enter to release torque HERE (the arm must rest by itself).",
                              monitor=lambda: arm.track(arm.positions(), final, arm.mj["track_limit_raw"]))
                arm.release()
                result["status"] = "PASS"
                print("Done. Torque released at the final pose.", flush=True)
                return result
            operator.wait("At the final pose. Press Enter to return to the start pose.",
                          monitor=lambda: arm.track(arm.positions(), final, arm.mj["track_limit_raw"]))
            back = list(reversed(route[:-1])) + [start]
            for k, wp in enumerate(back):
                print(f"Returning: step {k + 1}/{len(back)}.", flush=True)
                result["returned"] = arm.move(wp, operator)
        arm.release()
        result["status"] = "PASS"
        print("Done. Torque released.", flush=True)
    except (Stop, Exception, KeyboardInterrupt) as exc:
        result["status"] = "STOPPED"
        result["reason"] = f"{type(exc).__name__}: {exc}"
        print(f"STOP: {exc}", flush=True)
        if arm.torque_may_be_on and not arm.holding:
            print("Torque setup did not complete. Releasing now; support the arm.", flush=True)
            arm.release()
        elif arm.torque_may_be_on:
            try:
                arm.freeze()
                operator.wait("The arm is holding where it stopped. Support it with your hand, then press Enter to release torque.")
            except KeyboardInterrupt:
                print("Releasing torque now.", flush=True)
            except Exception as freeze_exc:
                print(f"Could not hold position ({freeze_exc}). Releasing torque now; support the arm.", flush=True)
            arm.release()
            print("Torque released.", flush=True)
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_arm_argument(ap)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--hold", type=float, metavar="SECONDS", help="Torque on at the current pose and hold")
    mode.add_argument("--pose", help="Named pose(s) from configs/poses.json, comma-separated waypoints; returns the same way")
    ap.add_argument("--allow-motion", action="store_true")
    ap.add_argument("--stay", action="store_true",
                    help="Release torque at the final pose instead of returning (only for self-supporting poses such as rest)")
    a = ap.parse_args()
    select_arm(a.arm)
    if not a.allow_motion:
        ap.error("No motor connection opened. Motion requires --allow-motion and separate explicit approval.")
    if a.hold is not None and not 0 < a.hold <= 60:
        ap.error("--hold must be between 0 and 60 seconds")
    profile = load_profile()
    calibration = json.loads((ROOT / profile["calibration_file"]).read_text())
    mj, ranges = check_profile(profile, calibration)
    route = []
    if a.pose:
        poses = json.loads(config_path("poses.json").read_text())
        for name in a.pose.split(","):
            if name not in poses:
                raise SystemExit(f"Unknown pose {name}. Known: {', '.join(poses)}")
            wp = {j: int(poses[name]["raw"][j]) for j in ARM}
            for j in ARM:
                lo, hi = ranges[j]
                if not lo <= wp[j] <= hi:
                    raise SystemExit(f"Pose {name}: {j} {wp[j]} outside reviewed range [{lo}, {hi}]")
            route.append(wp)
    target = route[-1] if route else None
    cfg = hardware()
    if not cfg.get("servo_voltage_variant_confirmed"):
        raise RuntimeError("Servo electrical variant not confirmed. No motor connection opened.")

    bus = open_bus()
    arm = None
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    result = {"mode": "hold" if a.hold is not None else "pose", "pose": a.pose, "route": route, "hold_seconds": a.hold}
    try:
        from lerobot.motors import MotorCalibration
        saved = {k: MotorCalibration(**v) for k, v in calibration.items()}
        actual = bus.read_calibration()
        if any(asdict(actual[k]) != asdict(saved[k]) for k in saved):
            raise RuntimeError("Device calibration does not match the saved file. Do not overwrite or continue.")
        arm = Arm(bus, profile, mj, ranges)
        pos = {j: read_status(bus, j, "Present_Position") for j in ARM}
        print("Start pose: " + ", ".join(f"{j} {pos[j]}" for j in ARM))
        if route:
            prev, total = pos, 0.0
            for name, wp in zip(a.pose.split(","), route):
                dist = max(abs(wp[j] - prev[j]) for j in ARM)
                secs = SMOOTHSTEP_PEAK * dist / mj["max_speed_raw_per_s"]
                total += secs
                print(f"  -> {name}: " + ", ".join(f"{j} {wp[j]} ({wp[j] - prev[j]:+d})" for j in ARM)
                      + f"  [{dist} counts, about {secs:.0f} s]")
                if dist > mj["max_move_raw"]:
                    raise SystemExit(f"Leg to {name} is {dist} counts, over multi_joint.max_move_raw {mj['max_move_raw']}. No torque applied.")
                prev = wp
            print(f"About {total:.0f} s out and the same back, through the same waypoints in reverse.")
        print(f"All five arm joints will hold with torque cap {mj['torque_limit_raw']}/1000. The gripper stays unpowered.")
        print("Keep a hand ready to support the arm and the other on the 12 V switch.")
        print("Press Enter at any time to stop: the arm freezes, then you support it and press Enter to release.")
        op = Operator()
        if op.confirm(f"Explicit operator approval, type {CONFIRM}: ") != CONFIRM:
            print("Not confirmed. No torque applied.")
            return 0
        result.update(session(arm, op, hold_seconds=a.hold, waypoints=route or None, stay=a.stay))
    finally:
        try:
            if arm is not None and arm.torque_may_be_on:
                print("Releasing torque (cleanup). Support the arm.", flush=True)
                arm.release()
        finally:
            bus.disconnect(disable_torque=False)
            if arm is not None:
                result["samples"] = arm.samples
                path = ROOT / "diagnostics" / f"move-{stamp}.json"
                path.write_text(json.dumps(result, indent=1) + "\n")
                print(f"Log: {path}")
    return 0 if result.get("status") == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
