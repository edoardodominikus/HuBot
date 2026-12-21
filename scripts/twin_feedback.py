"""Display only encoder history and serial ownership for the WebMotion dashboard.

The supervisor's command readiness and heartbeat never depend on these samples.
Idle ports belong to joint_stream. At handoff only the named arm stops reading.
"""

import json
import os
import subprocess
import threading
import time
from collections import deque
from contextlib import contextmanager
from pathlib import Path

from scripts.joint_feedback import check_positions
from scripts.real_arm_model import ARM, WS

JOINTS = set(ARM) | {"gripper"}
WINDOW = 80_000_000
MAX_AGE = 500_000_000


class Samples:
    def __init__(self, side, limits):
        self.side = side
        self.limits = limits
        self.lock = threading.Lock()
        self.rows = deque(maxlen=192)
        self.reset("Waiting")

    def reset(self, source):
        with self.lock:
            self.rows.clear()
            self.source = source
            self.jaw = None
            self.last_stamp = 0
            self.error = None

    def fail(self, reason):
        with self.lock:
            self.error = str(reason)
            self.rows.clear()

    def add(self, stamp, raw, goal=None):
        if (
            type(stamp) is not int
            or not 0 <= time.monotonic_ns() - stamp < MAX_AGE
            or not isinstance(raw, dict)
            or set(raw) not in (JOINTS, set(ARM), {"gripper"})
            or any(type(v) is not int or not 0 <= v < 4096 for v in raw.values())
        ):
            raise ValueError("Invalid or stale encoder data")
        with self.lock:
            if stamp <= self.last_stamp:
                raise ValueError("Out of order motor sample")
            self.last_stamp = stamp
            if "gripper" in raw:
                self.jaw = stamp, raw["gripper"]
            if len(raw) == 1:
                # A gripper command only measures the jaw. Never redate the arm.
                if self.rows and stamp - self.rows[-1]["stamp_ns"] <= WINDOW:
                    prev = self.rows[-1]
                    pos = dict(prev["positions"], **raw)
                    self.rows.append(
                        dict(
                            prev,
                            positions=pos,
                            jaw_ns=stamp,
                            blocks=check_positions(pos, self.limits),
                        )
                    )
                return
            pos = dict(raw)
            jaw_ns = None
            if self.jaw and 0 <= stamp - self.jaw[0] <= WINDOW:
                jaw_ns, pos["gripper"] = self.jaw
            blocks = (
                check_positions(pos, self.limits)
                if jaw_ns is not None
                else ["No paired jaw sample"]
            )
            self.rows.append(
                dict(
                    stamp_ns=stamp,
                    positions=pos,
                    jaw_ns=jaw_ns,
                    blocks=blocks,
                    source=self.source,
                    display_only=True,
                    goal=goal,
                )
            )

    def at(self, stamp=None):
        with self.lock:
            if self.error:
                return None
            for row in reversed(self.rows):
                if stamp is None:
                    return row
                if stamp - row["stamp_ns"] > WINDOW:
                    break
                if (
                    row["stamp_ns"] <= stamp
                    and row["jaw_ns"] is not None
                    and 0 <= stamp - row["jaw_ns"] <= WINDOW
                ):
                    return row


def require_free(port):
    probe = subprocess.run(["fuser", port], capture_output=True)
    if probe.returncode != 1 or probe.stdout.strip() or probe.stderr.strip():
        raise ValueError(f"Cannot establish exclusive use of {port}")


class ArmFeed:
    def __init__(self, side, cal, audit):
        self.side = side
        self.cal = cal
        self.port = cal.arms[side]["port"]
        if (
            audit["arm"] != side
            or audit["port"] != self.port
            or audit["calibration_sha256"] != cal.hash(side + "_servo")
            or audit["motion_allowed"] is not False
            or set(audit["motors"]) != JOINTS
            or any(
                m["Torque_Enable"] or m["Status"] or not m["matches_calibration"]
                for m in audit["motors"].values()
            )
        ):
            raise ValueError(f"Invalid {side} arm audit")
        limits = {k: j["reviewed_range"] for k, j in cal.arms[side]["joints"].items()}
        self.samples = Samples(side, limits)
        self.lock = threading.RLock()
        self.idle = self.controller = self.worker = None
        self.closed = False
        self.pausing = threading.Event()

    def _consume(self, pipe, idle):
        try:
            with pipe:
                if idle:
                    hello = json.loads(pipe.readline(2048))
                    if (
                        not isinstance(hello, dict)
                        or hello.get("ready") is not True
                        or set(hello["torque"]) != JOINTS
                        or any(hello["torque"].values())
                    ):
                        raise ValueError("Torque off not confirmed")
                for line in pipe:
                    msg = json.loads(line)
                    if not isinstance(msg, dict):
                        raise ValueError("Invalid telemetry record")
                    if idle:
                        self.samples.add(round(msg["t"] * 1e9), msg["raw"])
                    else:
                        if msg.get("error") or msg["side"] != self.side:
                            raise ValueError(msg.get("error") or "Wrong controller")
                        self.samples.add(
                            msg["stamp_ns"], msg["positions"], msg.get("goal")
                        )
                if not (idle and self.pausing.is_set()):
                    self.samples.fail("Encoder feed disconnected")
        except (OSError, TypeError, KeyError, ValueError, OverflowError) as exc:
            self.samples.fail(exc)

    def _listen(self, pipe, idle):
        self.worker = threading.Thread(
            target=self._consume,
            args=(pipe, idle),
            daemon=True,
            name="twin-" + self.side,
        )
        self.worker.start()

    def start(self):
        with self.lock:
            if self.closed:
                return
            if self.idle is not None or self.controller is not None:
                raise ValueError("Arm port already assigned")
            self.cal.verify()
            require_free(self.port)
            self.samples.reset("Torque off reader")
            self.pausing.clear()
            self.idle = subprocess.Popen(
                [
                    "./scripts/run.sh",
                    "python",
                    "scripts/joint_stream.py",
                    "--arm",
                    self.side,
                    "--port",
                    self.port,
                    "--hz",
                    "20",
                ],
                cwd=WS,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
            )
            self._listen(self.idle.stdout, True)

    def _pause(self):
        if self.closed or self.controller is not None or self.idle is None:
            raise ValueError("Arm port unavailable")
        proc = self.idle
        row = self.samples.at()
        if (
            proc.poll() is not None
            or not row
            or time.monotonic_ns() - row["stamp_ns"] >= MAX_AGE
        ):
            raise ValueError("Idle reader unavailable or stale, refusing handoff")
        self.pausing.set()
        proc.stdin.close()
        try:
            result = proc.wait(timeout=4)
        except subprocess.TimeoutExpired:
            raise ValueError("Idle reader still running, refusing handoff") from None
        self.worker.join(1)
        if result or self.worker.is_alive() or self.samples.error:
            raise ValueError("Idle reader did not exit cleanly")
        self.idle = None
        self.samples.reset("Switching controller")
        self.cal.verify()
        require_free(self.port)

    def _resume(self):
        try:
            self.start()
        except (OSError, ValueError, RuntimeError) as exc:
            self.samples.fail(exc)

    @contextmanager
    def separate_read(self):
        """Keep the original torque checks in the default pose and air sweep tools."""
        with self.lock:
            self._pause()
            try:
                yield
            finally:
                self._resume()

    def launch(self, args, options, ready):
        """Called at the existing ArmClient launch gate, never by a viewer request."""
        with self.lock:
            if options["env"]["SO101_ARM"] != self.side:
                raise ValueError("Wrong controller side")
            self._pause()
            if self.closed or not ready():
                self._resume()
                raise ValueError("Control session expired during handoff")
            read, write = os.pipe()
            try:
                command = list(args)
                command[2] = str(
                    Path(__file__).with_name("twin_arm_server.py").resolve()
                )
                options = dict(
                    options,
                    pass_fds=(write,),
                    env=dict(options["env"], HUBOT_ENCODER_FD=str(write)),
                )
                self.samples.reset("Motor controller")
                self.controller = subprocess.Popen(command, **options)
            except Exception:
                os.close(read)
                self.samples.fail("Controller did not start")
                raise
            finally:
                os.close(write)
            self._listen(os.fdopen(read, "rb"), False)
            return self.controller

    def released(self, proc):
        with self.lock:
            if proc is not self.controller or self.closed:
                return
            self.worker.join(1)
            if proc.poll() != 0 or self.worker.is_alive():
                self.samples.fail("Controller exit unverified. No automatic reconnect.")
                return
            self.controller = None
            self._resume()

    def close(self):
        with self.lock:
            self.closed = True
            if self.idle is not None:
                self.idle.stdin.close()
                self.idle.wait(timeout=5)
                self.worker.join(1)


class DualFeedback:
    def __init__(self, cal, audit_dir):
        from scripts.grasp_tile import simulator_active

        if simulator_active():
            raise ValueError("Real encoder feeds unavailable in simulation")
        self.version = cal.version
        self.arms = {
            s: ArmFeed(s, cal, json.loads((audit_dir / (s + ".json")).read_text()))
            for s in ("left", "right")
        }
        if len({os.path.realpath(f.port) for f in self.arms.values()}) != 2:
            raise ValueError("Arm ports overlap")
        try:
            for f in self.arms.values():
                f.start()
        except Exception:
            self.close()
            raise

    def busy(self, processes):
        # Ignore only our own running idle children. Other readers and all
        # motion servers retain the existing WebMotion exclusion.
        owned = set()
        for feed in self.arms.values():
            proc = feed.idle
            if proc is not None and proc.poll() is None:
                owned.add(str(proc.pid))
        return [line for line in processes if line.split(" ", 1)[0] not in owned]

    def samples(self, cal, stamp, notes):
        if cal.version != self.version:
            raise ValueError("Dual feedback calibration changed")
        rows = {}
        for side, f in self.arms.items():
            if f.samples.error:
                notes.append(f"{side}: {f.samples.error}")
            if row := f.samples.at(stamp):
                rows[side] = row
        return rows

    def stopping(self):
        for feed in self.arms.values():
            feed.closed = True

    def close(self):
        self.stopping()
        for feed in self.arms.values():
            try:
                feed.close()
            except (OSError, subprocess.TimeoutExpired) as exc:
                print(f"{feed.side} reader shutdown unverified: {exc}", flush=True)
