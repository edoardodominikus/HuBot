"""JSON-lines motor server for supervised grasping (started by MahjongBot's grasp_tile.py).

Only this process talks to the motors. It accepts one JSON command per stdin
line and answers one JSON line on stdout (human messages go to stderr):

    {"id": 1, "cmd": "enable"}                      torque on, hold the current pose
    {"id": 2, "cmd": "positions"}                   also "temps": motor temperatures in deg C
    {"id": 3, "cmd": "move", "goal": {...5 arm joints...}, "speed": 12,
     "contact": {"joints": [...], "delta": 20}, "settle": false}
    {"id": 4, "cmd": "gripper", "goal": 2500}       move the gripper; reports a stall
                                                    optional "torque_limit": lower the gripper cap
    {"id": 5, "cmd": "freeze"}                      hold where it is now
    {"id": 6, "cmd": "release"}                     torque off (support the arm first)

Any line that arrives while the arm is moving stops it (send {"cmd": "stop"}).
After a stop or contact the arm holds in place and waits for "release" or a new
command. All limits from configs/motion.json still apply: reviewed ranges,
speed, tracking, move size. Grasping also needs grasp.approved in motion.json.
If the controlling program disappears, the arm holds for 15 s, then releases.
"""
import argparse
import json
import os
import select
import sys
import time
from dataclasses import asdict
from datetime import datetime, timezone

from common import ROOT, hardware, open_bus, read_status
from move_pose import ARM, TICK, Arm, Contact, Stop, check_profile

OUT = sys.stdout
sys.stdout = sys.stderr  # progress prints from Arm go to stderr; stdout is the JSON channel


def reply(**kw):
    OUT.write(json.dumps(kw) + "\n")
    OUT.flush()


class LineReader:
    """Unbuffered line reader on a file descriptor, so select() never misses buffered lines."""

    def __init__(self, fd):
        self.fd, self.buf, self.eof = fd, b"", False

    def _fill(self, timeout):
        if self.eof or not select.select([self.fd], [], [], timeout)[0]:
            return
        chunk = os.read(self.fd, 4096)
        if chunk:
            self.buf += chunk
        else:
            self.eof = True

    def ready(self, timeout=0.0):
        if b"\n" not in self.buf:
            self._fill(timeout)
        return b"\n" in self.buf or self.eof

    def readline(self):
        while b"\n" not in self.buf and not self.eof:
            self._fill(None)
        if b"\n" in self.buf:
            line, self.buf = self.buf.split(b"\n", 1)
            return line.decode() + "\n"
        line, self.buf = self.buf, b""
        return line.decode()


class LineOperator:
    """While moving, any incoming line (or end of input) is a stop request."""

    def __init__(self, reader):
        self.reader = reader

    def pressed(self):
        if self.reader.ready(0):
            self.reader.readline()
            return True
        return False


def check_grasp(profile):
    g = profile.get("grasp") or {}
    if g.get("approved") is not True:
        raise RuntimeError("Grasping is not approved (configs/motion.json grasp.approved). No motor connection opened.")
    for key in ("gripper_torque_limit_raw", "descend_speed_raw_per_s", "contact_lag_delta_raw"):
        if type(g.get(key)) is not int or g[key] <= 0:
            raise ValueError(f"grasp.{key} must be a positive integer")
    if g["gripper_torque_limit_raw"] > 500:
        raise ValueError("Gripper torque limit above 500 (the gripper's own maximum)")
    r = profile.get("validated_ranges_raw", {}).get("gripper")
    if not isinstance(r, list) or len(r) != 2 or r[0] >= r[1]:
        raise ValueError("A reviewed gripper range is required")
    return g, tuple(r)


class Gripper:
    NAME = "gripper"

    def __init__(self, bus, profile, cap, rng, clock=time.monotonic, sleep=time.sleep):
        self.bus, self.profile, self.cap, self.range = bus, profile, cap, rng
        self.clock, self.sleep = clock, sleep
        self.original = {}
        self.torque_may_be_on = False

    def position(self):
        return read_status(self.bus, self.NAME, "Present_Position")

    def enable(self):
        b, j = self.bus, self.NAME
        if read_status(b, j, "Torque_Enable") != 0 or read_status(b, j, "Operating_Mode") != 0:
            raise RuntimeError("Gripper is not torque-off in position mode")
        pos = self.position()
        goal = min(max(pos, self.range[0]), self.range[1])
        self.original = {r: read_status(b, j, r) for r in ("Torque_Limit", "Acceleration", "Goal_Speed")}
        self.torque_may_be_on = True
        for reg, value in (("Torque_Limit", self.cap), ("Acceleration", self.profile["acceleration_raw"]),
                           ("Goal_Speed", self.profile["speed_raw"])):
            b.write(reg, j, int(value), normalize=False)
            if read_status(b, j, reg) != int(value):
                raise RuntimeError(f"gripper {reg} readback failed")
        b.write("Goal_Position", j, int(goal), normalize=False)
        if read_status(b, j, "Torque_Enable") == 0:
            b.enable_torque([j])
        if read_status(b, j, "Torque_Enable") != 1:
            raise RuntimeError("gripper torque did not enable")
        return pos

    def set_torque(self, value):
        """Lower (never raise) the gripper torque cap for this grasp."""
        value = int(min(max(value, 1), self.cap))
        self.bus.write("Torque_Limit", self.NAME, value, normalize=False)
        if read_status(self.bus, self.NAME, "Torque_Limit") != value:
            raise RuntimeError("gripper Torque_Limit readback failed")
        return value

    def move(self, goal, operator):
        lo, hi = self.range
        goal = int(min(max(goal, lo), hi))
        timeout = 3.0 + 1.5 * abs(goal - self.position()) / self.profile["speed_raw"]
        self.bus.write("Goal_Position", self.NAME, goal, normalize=False)
        t0 = self.clock()
        recent = []
        tol = self.profile["tracking_tolerance_raw"]
        while True:
            self.sleep(TICK)
            pos = self.position()
            recent = (recent + [pos])[-5:]
            if abs(pos - goal) <= tol:
                return {"pos": pos, "goal": goal, "reached": True, "stalled": False}
            if self.clock() - t0 >= 1.0 and len(recent) == 5 and max(recent) - min(recent) <= 2:
                return {"pos": pos, "goal": goal, "reached": False, "stalled": True}
            if self.clock() - t0 >= timeout:
                return {"pos": pos, "goal": goal, "reached": False, "stalled": True}
            if operator.pressed():
                self.bus.write("Goal_Position", self.NAME, pos, normalize=False)
                raise Stop("stop requested during gripper motion")

    def release(self):
        if not self.torque_may_be_on:
            return
        self.bus.disable_torque([self.NAME], num_retry=0)
        if read_status(self.bus, self.NAME, "Torque_Enable"):
            print("STOP: gripper torque-off could not be verified. Disconnect motor power now.", flush=True)
            raise RuntimeError("Gripper torque-off verification failed")
        self.torque_may_be_on = False
        for reg, value in self.original.items():
            self.bus.write(reg, self.NAME, value, normalize=False)


def all_positions(arm, grip):
    pos = arm.positions()
    pos["gripper"] = grip.position()
    return pos


def handle(msg, arm, grip, op, g):
    cmd = msg.get("cmd")
    if cmd == "enable":
        pos = arm.enable()
        pos["gripper"] = grip.enable()
        return {"pos": pos}
    if cmd == "positions":
        return {"pos": all_positions(arm, grip)}
    if cmd == "temps":
        return {"temps": {j: read_status(arm.bus, j, "Present_Temperature") for j in list(ARM) + ["gripper"]}}
    if cmd == "move":
        if not arm.holding:
            raise Stop("move before enable")
        goal = {j: int(msg["goal"][j]) for j in ARM}
        contact = msg.get("contact")
        if contact:
            contact = {"joints": [j for j in contact["joints"] if j in ARM],
                       "delta": min(int(contact.get("delta", g["contact_lag_delta_raw"])), g["contact_lag_delta_raw"])}
        speed = msg.get("speed")
        pos = arm.move(goal, op, speed=speed, contact=contact, settle=bool(msg.get("settle", True)))
        pos["gripper"] = grip.position()
        return {"pos": pos}
    if cmd == "gripper":
        if not grip.torque_may_be_on:
            raise Stop("gripper command before enable")
        out = {}
        if "torque_limit" in msg:
            out["torque_limit"] = grip.set_torque(int(msg["torque_limit"]))
        out.update(grip.move(int(msg["goal"]), op))
        return out
    if cmd in ("freeze", "stop"):
        if arm.holding:
            arm.freeze()
        return {"pos": all_positions(arm, grip)}
    if cmd == "release":
        grip.release()
        arm.release()
        return {"released": True}
    raise ValueError(f"unknown command {cmd!r}")


def serve(arm, grip, g, stream=None, log=None):
    stream = stream or LineReader(sys.stdin.fileno())
    op = LineOperator(stream)
    while True:
        line = stream.readline()
        if not line:
            return "eof"
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            reply(id=None, ok=False, error="bad JSON")
            continue
        mid = msg.get("id")
        if log is not None:
            log.append({"t": round(arm.clock() - arm.t0, 2), "msg": msg})
        try:
            out = handle(msg, arm, grip, op, g)
            reply(id=mid, ok=True, **out)
            if msg.get("cmd") == "release":
                return "released"
        except Contact as exc:
            pos = arm.freeze() if arm.holding else {}
            reply(id=mid, ok=False, contact=True, reason=str(exc), pos=pos)
        except Stop as exc:
            pos = arm.freeze() if arm.holding else {}
            reply(id=mid, ok=False, stop=True, reason=str(exc), pos=pos)
        except Exception as exc:
            try:
                pos = arm.freeze() if arm.holding else {}
            except Exception:
                pos = {}
            reply(id=mid, ok=False, error=f"{type(exc).__name__}: {exc}", pos=pos)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--allow-motion", action="store_true")
    a = ap.parse_args()
    if not a.allow_motion:
        ap.error("No motor connection opened. Motion requires --allow-motion and separate explicit approval.")
    profile = json.loads((ROOT / "configs/motion.json").read_text())
    calibration = json.loads((ROOT / profile["calibration_file"]).read_text())
    mj, ranges = check_profile(profile, calibration)
    g, grip_range = check_grasp(profile)
    if not hardware().get("servo_voltage_variant_confirmed"):
        raise RuntimeError("Servo electrical variant not confirmed. No motor connection opened.")
    bus = open_bus()
    arm = grip = None
    log = []
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    try:
        from lerobot.motors import MotorCalibration
        saved = {k: MotorCalibration(**v) for k, v in calibration.items()}
        actual = bus.read_calibration()
        if any(asdict(actual[k]) != asdict(saved[k]) for k in saved):
            raise RuntimeError("Device calibration does not match the saved file.")
        arm = Arm(bus, profile, mj, ranges)
        grip = Gripper(bus, profile, g["gripper_torque_limit_raw"], grip_range)
        reply(id=0, ok=True, ready=True, pos=all_positions(arm, grip), grasp=g,
              ranges={**{j: list(r) for j, r in ranges.items()}, "gripper": list(grip_range)})
        why = serve(arm, grip, g, log=log)
        if why == "eof" and (arm.torque_may_be_on or grip.torque_may_be_on):
            print("Controller disconnected. Holding 15 s, then releasing torque: SUPPORT THE ARM.", flush=True)
            if arm.holding:
                arm.freeze()
            time.sleep(15)
    finally:
        try:
            for part in (grip, arm):
                if part is not None and part.torque_may_be_on:
                    print("Releasing torque (cleanup). Support the arm.", flush=True)
                    part.release()
        finally:
            bus.disconnect(disable_torque=False)
            if arm is not None:
                (ROOT / "diagnostics" / f"grasp-{stamp}.json").write_text(
                    json.dumps({"commands": log, "samples": arm.samples}, indent=1) + "\n")
                print(f"Log: diagnostics/grasp-{stamp}.json", flush=True)


if __name__ == "__main__":
    main()
