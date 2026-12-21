"""Exclusive torque off feedback. Never open a second connection for execution."""

import json
import select
import subprocess
import threading
import time

from scripts.check_arm_start import WS


def check_positions(raw, limits):
    if not isinstance(raw, dict) or raw.keys() != limits.keys() or len(raw) != 6:
        raise ValueError("Incomplete servo feedback")
    blocks = []
    for key, (low, high) in limits.items():
        value = raw[key]
        if type(value) is not int:
            raise ValueError("Invalid encoder value")
        if not low <= value <= high:
            blocks.append(f"{key} {value} outside [{low}, {high}]")
        elif key != "gripper" and min(value - low, high - value) < 30:
            blocks.append(
                f"{key} {value} inside limits but below 30 count planning margin"
            )
    return blocks


class JointFeedback:
    def __init__(self, supervisor, audit, folder):
        self.supervisor = supervisor
        self.stop = threading.Event()
        self.errors = {}
        self.threads = []
        self.folder = folder
        specs = []
        for arm in ("left", "right"):
            base = WS / "configs"
            if arm == "right":
                base = base / "right"
            port = json.loads((base / "hardware.json").read_text())["port"]
            limits = json.loads((base / "motion.json").read_text())[
                "validated_ranges_raw"
            ]
            a = json.loads((audit / f"{arm}.json").read_text())
            if (
                a["arm"] != arm
                or a["port"] != port
                or limits != a["limits"]
                or any(
                    m["Torque_Enable"] or m["Status"] or not m["matches_calibration"]
                    for m in a["motors"].values()
                )
            ):
                raise ValueError(f"{arm} preflight mismatch")
            if subprocess.run(["fuser", port], capture_output=True).returncode != 1:
                raise ValueError(f"{arm} serial port busy")
            specs.append((arm, port, limits))
        for spec in specs:
            t = threading.Thread(target=self.read, args=spec, daemon=True)
            self.threads.append(t)
            t.start()

    def read(self, arm, port, limits):
        try:
            cmd = [
                str(WS / "scripts/run.sh"),
                "python",
                "scripts/joint_stream.py",
                "--arm",
                arm,
                "--port",
                port,
                "--hz",
                "8",
            ]
            with (
                (self.folder / f"{arm}.jsonl").open("x") as log,
                subprocess.Popen(
                    cmd,
                    cwd=WS,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    bufsize=0,
                ) as proc,
            ):
                try:
                    ready = False
                    last = 0
                    while not self.stop.is_set():
                        if not select.select([proc.stdout], [], [], 1 if ready else 6)[
                            0
                        ]:
                            raise TimeoutError("Feedback timed out")
                        line = proc.stdout.readline(2048)
                        if not line:
                            raise ValueError("Feedback disconnected")
                        msg = json.loads(line)
                        if not ready:
                            if (
                                not msg.get("ready")
                                or set(msg["torque"]) != set(limits)
                                or any(msg["torque"].values())
                            ):
                                raise ValueError("Torque off not confirmed")
                            ready = True
                            continue
                        stamp = round(msg["t"] * 1e9)
                        if (
                            stamp <= last
                            or not 0 <= time.monotonic_ns() - stamp < 500_000_000
                        ):
                            raise ValueError("Stale joint sample")
                        last = stamp
                        blocks = check_positions(msg["raw"], limits)
                        self.supervisor.observe(arm, msg["raw"], blocks, stamp)
                        log.write(
                            json.dumps(
                                dict(
                                    arm=arm,
                                    stamp_ns=stamp,
                                    positions=msg["raw"],
                                    blocks=blocks,
                                )
                            )
                            + "\n"
                        )
                        log.flush()
                finally:
                    proc.stdin.close()
                    try:
                        proc.wait(timeout=2)
                    except subprocess.TimeoutExpired:
                        proc.kill()
        except Exception as exc:
            self.errors[arm] = str(exc)
            print(f"{arm} feedback stopped: {exc}", flush=True)

    def close(self):
        self.stop.set()
        for t in self.threads:
            t.join(9)
