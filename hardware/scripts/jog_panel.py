"""Local browser jog panel for the SO101 follower.

Torque is enabled per joint from the page, and every enabled joint starts holding its current
position. Targets are clamped inside the saved calibration range minus a margin, with wrist roll
also kept in a small window around its start position. A software ramp limits the speed. The arm
freezes (holds where it is) when the page stops polling, a motor reports an alarm, tracking error
grows or load stays high. Freezing never drops the arm. Releasing torque does, so support it first.

    python scripts/jog_panel.py --simulate          # no hardware, try the UI
    python scripts/jog_panel.py --allow-motion      # real arm, operator present
"""
import argparse
import json
import queue
import random
import signal
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from common import (
    ROOT,
    add_arm_argument,
    calibration_path,
    fault_names,
    hardware,
    select_arm,
)

COUNTS_PER_DEG = 4096 / 360
SETTINGS = ("Torque_Limit", "Acceleration", "Goal_Speed")


def decode_load(value):
    """STS load: bit 10 is the direction, bits 0..9 the magnitude in 0.1 percent."""
    value = int(value)
    if value < 0:
        return value
    return -(value & 0x3FF) if value & 0x400 else value & 0x3FF


class RealHardware:
    """Thin adapter over the LeRobot bus. Raw encoder counts everywhere, no normalisation."""

    def __init__(self, bus):
        self.bus = bus
        self.names = list(bus.motors)
        self.ids = [bus.motors[n].id for n in self.names]

    def read(self, name, register):
        from common import read_status
        return read_status(self.bus, name, register)

    def read_all(self, register):
        rows = self.bus._connected_bus.sync_read_register_with_error(self.ids, register.lower(), retries=0)
        return {n: (int(v), int(s)) for n, (v, s) in zip(self.names, rows, strict=True)}

    def write(self, name, register, value):
        self.bus.write(register, name, int(value), normalize=False)

    def close(self):
        self.bus.disconnect(disable_torque=False)


class SimHardware:
    """Simulated servos that move toward their goal. For trying the UI without an arm."""

    def __init__(self, calibration):
        self.names = list(calibration)
        self.reg = {}
        for n, c in calibration.items():
            mid = (c["range_min"] + c["range_max"]) // 2
            self.reg[n] = {"Present_Position": mid, "Goal_Position": mid, "Torque_Enable": 0, "Status": 0,
                           "Operating_Mode": 0, "Present_Load": 0, "Present_Temperature": 35,
                           "Present_Voltage": 123, "Torque_Limit": 1000, "Acceleration": 254, "Goal_Speed": 0,
                           "P_Coefficient": 32}
        self.last = time.monotonic()

    def _step(self):
        now = time.monotonic()
        dt, self.last = now - self.last, now
        for r in self.reg.values():
            if r["Torque_Enable"]:
                err = r["Goal_Position"] - r["Present_Position"]
                move = max(-int(1500 * dt) - 1, min(int(1500 * dt) + 1, err))
                r["Present_Position"] += move
                r["Present_Load"] = min(1000, abs(err) * 4)
            else:
                r["Present_Load"] = 0

    def read(self, name, register):
        self._step()
        return self.reg[name][register]

    def read_all(self, register):
        self._step()
        return {n: (self.reg[n][register] + (random.choice((-1, 0, 0, 1)) if register == "Present_Position" else 0), self.reg[n]["Status"]) for n in self.names}

    def write(self, name, register, value):
        self.reg[name][register] = int(value)
        if register == "Goal_Position":
            self.reg[name]["Torque_Enable"] = 1  # STS behaviour: a goal write enables torque

    def close(self):
        pass


class Controller:
    def __init__(self, hw, calibration, args, start_positions):
        self.hw = hw
        self.args = args
        self.cmds = queue.Queue()
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.names = list(calibration)
        self.limits = {}
        for n, c in calibration.items():
            lo, hi = c["range_min"] + args.margin, c["range_max"] - args.margin
            if n == "wrist_roll":
                w = round(args.wrist_roll_window_deg * COUNTS_PER_DEG)
                lo, hi = max(lo, start_positions[n] - w), min(hi, start_positions[n] + w)
            self.limits[n] = (lo, hi)
        self.cal = {n: (c["range_min"], c["range_max"]) for n, c in calibration.items()}
        self.torque_cap = {n: (args.gripper_torque_limit if n == "gripper" else args.torque_limit) for n in self.names}
        self.j = {n: {"present": start_positions[n], "desired": None, "commanded": None, "enabled": False,
                      "load": 0, "temp": None, "volt": None, "status": 0, "track_since": None, "load_since": None,
                      "temp_max": None, "hot_reads": 0}
                  for n in self.names}
        self.originals = {}
        self.max_speed = args.max_speed_deg * COUNTS_PER_DEG
        self.fault = None
        self.frozen_reason = None
        self.log = []
        self.last_seen = time.monotonic()
        self.comm_errors = 0
        self.tick = 0

    # ---- helpers, control thread only -------------------------------------------------
    def note(self, text):
        line = f"{time.strftime('%H:%M:%S')} {text}"
        print(line, flush=True)
        with self.lock:
            self.log = (self.log + [line])[-40:]

    def enabled(self):
        return [n for n in self.names if self.j[n]["enabled"]]

    def clamp(self, n, value):
        lo, hi = self.limits[n]
        return max(lo, min(hi, int(round(value))))

    def freeze(self, reason):
        """Hold every enabled joint where it is now. Never removes torque."""
        for n in self.enabled():
            p = self.j[n]["present"]
            self.j[n]["desired"] = self.j[n]["commanded"] = p
            self.hw.write(n, "Goal_Position", p)
        if self.enabled() and reason != self.frozen_reason:
            self.note(f"FREEZE: {reason}. Enabled joints hold their current position.")
        self.frozen_reason = reason

    def set_fault(self, reason):
        if self.fault is not None:
            return
        self.fault = reason
        self.note(f"FAULT: {reason}. Commands are blocked until you clear it.")
        try:
            self.freeze(reason)
        except Exception as exc:
            self.note(f"Freeze after fault failed ({exc}). DISCONNECT 12 V MOTOR POWER if anything is moving.")

    def enable(self, n):
        if self.fault:
            raise RuntimeError("Clear the fault first")
        if self.j[n]["enabled"]:
            return
        p = self.hw.read(n, "Present_Position")
        lo, hi = self.cal[n]
        if not lo <= p <= hi:
            raise RuntimeError(f"{n} is at {p}, outside its calibrated range [{lo},{hi}]. Move it by hand first.")
        if n not in self.originals:
            self.originals[n] = {r: self.hw.read(n, r) for r in SETTINGS}
        self.hw.write(n, "Torque_Limit", self.torque_cap[n])
        self.hw.write(n, "Acceleration", self.args.servo_acceleration)
        self.hw.write(n, "Goal_Speed", self.args.servo_speed)
        for r, v in (("Torque_Limit", self.torque_cap[n]), ("Acceleration", self.args.servo_acceleration), ("Goal_Speed", self.args.servo_speed)):
            if self.hw.read(n, r) != v:
                raise RuntimeError(f"{n} {r} readback mismatch")
        # Goal = present before torque, so enabling never jumps.
        self.hw.write(n, "Goal_Position", p)
        if self.hw.read(n, "Torque_Enable") != 1:
            self.hw.write(n, "Torque_Enable", 1)
        if self.hw.read(n, "Torque_Enable") != 1:
            raise RuntimeError(f"{n} torque did not enable")
        j = self.j[n]
        j.update(present=p, desired=p, commanded=p, enabled=True, track_since=None, load_since=None)
        self.frozen_reason = None
        self.note(f"{n} torque ON, holding at {p} (cap {self.torque_cap[n]}/1000)")

    def release(self, n):
        self.hw.write(n, "Torque_Enable", 0)
        if self.hw.read(n, "Torque_Enable") != 0:
            raise RuntimeError(f"{n} torque-off NOT verified. DISCONNECT MOTOR POWER.")
        self.j[n].update(enabled=False, desired=None, commanded=None)
        self.note(f"{n} torque OFF")

    def handle(self, cmd):
        op, n = cmd.get("op"), cmd.get("joint")
        if n is not None and n not in self.names:
            raise ValueError("unknown joint")
        if op == "heartbeat":
            return
        if op == "freeze":
            self.freeze("operator freeze")
        elif op == "release":
            self.release(n)
        elif op == "release_all":
            for m in self.enabled():
                self.release(m)
        elif op == "enable":
            self.enable(n)
        elif op == "clear_fault":
            self.fault = None
            self.frozen_reason = None
            for m in self.enabled():
                self.j[m]["track_since"] = self.j[m]["load_since"] = None
            self.note("Fault cleared by operator")
        elif op == "speed":
            self.max_speed = max(1, min(self.args.max_speed_deg, float(cmd["value"]))) * COUNTS_PER_DEG
        elif op in ("target", "jog"):
            if self.fault:
                raise RuntimeError("Clear the fault first")
            j = self.j[n]
            if not j["enabled"]:
                raise RuntimeError(f"Enable {n} first")
            base = j["desired"] if op == "jog" else 0
            j["desired"] = self.clamp(n, base + float(cmd["value"]))
            self.frozen_reason = None
        else:
            raise ValueError(f"unknown op {op}")

    def read_sensors(self):
        pos = self.hw.read_all("Present_Position")
        for n, (v, s) in pos.items():
            self.j[n]["present"], self.j[n]["status"] = v, s
        if self.tick % 5 == 0:
            for reg, key in (("Present_Load", "load"), ("Present_Temperature", "temp"), ("Present_Voltage", "volt")):
                for n, (v, s) in self.hw.read_all(reg).items():
                    self.j[n][key] = decode_load(v) if key == "load" else v
                    self.j[n]["status"] |= s
                    if key == "temp":
                        self.track_temp(n, v)

    def track_temp(self, n, v):
        """A real servo cannot heat 10+ C in 0.2 s, so one high sample is logged, not trusted."""
        j = self.j[n]
        j["temp_max"] = v if j["temp_max"] is None else max(j["temp_max"], v)
        if self.args.max_temp and v >= self.args.max_temp:
            j["hot_reads"] += 1
            if j["hot_reads"] == 1:
                self.note(f"{n} temperature read {v} C once (limit {self.args.max_temp}). Faults only if it repeats.")
        else:
            j["hot_reads"] = 0

    def check_safety(self, now):
        for n in self.names:
            s = self.j[n]["status"]
            if s:
                self.set_fault(f"{n} alarm 0x{s:02x} ({', '.join(fault_names(s))})")
        if self.enabled() and now - self.last_seen > self.args.watchdog:
            if self.frozen_reason != "browser heartbeat lost":
                self.freeze("browser heartbeat lost")
        for n in self.enabled():
            j = self.j[n]
            err = abs(j["present"] - j["commanded"])
            j["track_since"] = (j["track_since"] or now) if err > self.args.tracking_limit else None
            if j["track_since"] and now - j["track_since"] > 0.6:
                self.set_fault(f"{n} tracking error {err} counts (blocked, too heavy, or torque cap too low)")
            heavy = abs(j["load"]) > 0.9 * self.torque_cap[n]
            j["load_since"] = (j["load_since"] or now) if heavy else None
            if j["load_since"] and now - j["load_since"] > 1.0:
                self.set_fault(f"{n} load {j['load']} near its cap {self.torque_cap[n]} for over 1 s")
            if j["hot_reads"] >= 3:
                self.set_fault(f"{n} temperature {j['temp']} C on {j['hot_reads']} reads in a row")

    def ramp(self, dt):
        if self.fault:
            return
        step = self.max_speed * dt
        for n in self.enabled():
            j = self.j[n]
            err = j["desired"] - j["commanded"]
            if err == 0:
                continue
            nxt = self.clamp(n, j["commanded"] + max(-step, min(step, err)))
            if nxt != j["commanded"]:
                self.hw.write(n, "Goal_Position", nxt)
                j["commanded"] = nxt

    def run(self):
        period = 1 / self.args.hz
        last = time.monotonic()
        while not self.stop.is_set():
            now = time.monotonic()
            dt, last = now - last, now
            try:
                while True:
                    cmd, reply = self.cmds.get_nowait()
                    try:
                        self.handle(cmd)
                        reply.put(None)
                    except Exception as exc:
                        self.note(f"Rejected {cmd.get('op')}: {exc}")
                        reply.put(str(exc))
            except queue.Empty:
                pass
            try:
                self.read_sensors()
                self.comm_errors = 0
                self.check_safety(now)
                self.ramp(dt)
            except Exception as exc:
                self.comm_errors += 1
                self.note(f"Bus error {self.comm_errors}: {exc}")
                if self.comm_errors >= 3:
                    self.fault = self.fault or f"bus communication failing: {exc}"
                    self.note("Bus failing. If anything moves, DISCONNECT 12 V MOTOR POWER.")
            self.tick += 1
            time.sleep(max(0, period - (time.monotonic() - now)))

    def shutdown(self):
        """Torque off every joint, verify, then restore volatile settings."""
        bad = []
        for n in self.names:
            try:
                if self.hw.read(n, "Torque_Enable"):
                    self.hw.write(n, "Torque_Enable", 0)
                if self.hw.read(n, "Torque_Enable"):
                    bad.append(n)
            except Exception as exc:
                bad.append(f"{n} ({exc})")
        if bad:
            print("STOP: torque-off not verified for " + ", ".join(bad) + ". DISCONNECT MOTOR POWER.", flush=True)
            return False
        for n, regs in self.originals.items():
            for r, v in regs.items():
                try:
                    self.hw.write(n, r, v)
                except Exception as exc:
                    print(f"Could not restore {n} {r}={v}: {exc}", flush=True)
        print("All six joints torque OFF (verified). Original speed, acceleration and torque cap restored.", flush=True)
        return True

    # ---- called from HTTP threads ---------------------------------------------------
    def submit(self, cmd, timeout=2.0):
        self.last_seen = time.monotonic()
        reply = queue.Queue()
        self.cmds.put((cmd, reply))
        try:
            return reply.get(timeout=timeout)
        except queue.Empty:
            return "controller did not answer"

    def snapshot(self):
        self.last_seen = time.monotonic()
        with self.lock:
            log = list(self.log)
        joints = []
        for n in self.names:
            j = self.j[n]
            joints.append({"name": n, "present": j["present"], "desired": j["desired"], "commanded": j["commanded"],
                           "enabled": j["enabled"], "load": j["load"], "temp": j["temp"], "temp_max": j["temp_max"],
                           "volt": None if j["volt"] is None else j["volt"] / 10, "status": j["status"],
                           "limits": self.limits[n], "cal": self.cal[n], "cap": self.torque_cap[n]})
        return {"joints": joints, "fault": self.fault, "frozen": self.frozen_reason, "log": log,
                "speed_deg": round(self.max_speed / COUNTS_PER_DEG, 1), "max_speed_deg": self.args.max_speed_deg,
                "simulate": self.args.simulate, "counts_per_deg": COUNTS_PER_DEG}


PAGE = (Path(__file__).with_name("jog_panel.html")).read_text


def find_cameras():
    """USB capture nodes by stable topology path, one per camera (skips metadata and usbv2 duplicates)."""
    base = Path("/dev/v4l/by-path")
    if not base.exists():
        return []
    return sorted(str(p) for p in base.iterdir() if p.name.endswith("video-index0") and "-usbv2-" not in p.name)


class Camera(threading.Thread):
    """Captures in its own thread so a camera problem never touches arm control."""

    def __init__(self, device, width, height, fps, stop):
        super().__init__(daemon=True)
        self.device, self.width, self.height, self.fps, self.stop = device, width, height, fps, stop
        self.label = "USB " + device.split("-usb-0:")[-1].split(":")[0] if "-usb-0:" in device else Path(device).name
        self.cond = threading.Condition()
        self.jpeg, self.seq, self.error, self.measured_fps, self.size = None, 0, None, 0.0, None

    def run(self):
        import subprocess
        try:
            real = str(Path(self.device).resolve())
            use = subprocess.run(["fuser", real], capture_output=True, text=True)
            if use.returncode == 0 and use.stdout.strip():
                raise RuntimeError(f"camera busy, held by process {use.stdout.strip()} (OBS or another preview?)")
            import cv2
            cap = cv2.VideoCapture(self.device, cv2.CAP_V4L2)
            if not cap.isOpened():
                raise RuntimeError("cannot open camera")
        except Exception as exc:
            self.error = str(exc)
            print(f"Camera {self.label}: {exc}. Arm control is not affected.", flush=True)
            return
        try:
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            cap.set(cv2.CAP_PROP_FPS, self.fps)
            fails, t0, n = 0, time.monotonic(), 0
            while not self.stop.is_set():
                ok, frame = cap.read()
                if not ok:
                    fails += 1
                    if fails >= 20:
                        self.error = "camera stopped delivering frames (unplugged?)"
                        print(f"Camera {self.label}: {self.error}", flush=True)
                        return
                    self.stop.wait(0.05)
                    continue
                fails = 0
                ok, enc = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
                if not ok:
                    continue
                n += 1
                now = time.monotonic()
                if now - t0 >= 1.0:
                    self.measured_fps, t0, n = n / (now - t0), now, 0
                with self.cond:
                    self.jpeg, self.size = enc.tobytes(), (frame.shape[1], frame.shape[0])
                    self.seq += 1
                    self.cond.notify_all()
        finally:
            cap.release()

    def info(self):
        return {"label": self.label, "device": self.device, "error": self.error,
                "fps": round(self.measured_fps, 1), "size": self.size}

    def save(self):
        with self.cond:
            jpg = self.jpeg
        if jpg is None:
            return None
        out = ROOT / "camera"
        out.mkdir(exist_ok=True)
        path = out / time.strftime(f"jog_{Path(self.device).resolve().name}_%Y%m%dT%H%M%S.jpg")
        path.write_bytes(jpg)
        return str(path)


def serve(ctrl, host, port, cameras=()):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def send(self, code, body, ctype="application/json"):
            data = body.encode() if isinstance(body, str) else body
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == "/":
                self.send(200, PAGE(), "text/html; charset=utf-8")
            elif self.path == "/state":
                s = ctrl.snapshot()
                s["cameras"] = [c.info() for c in cameras]
                self.send(200, json.dumps(s))
            elif self.path.startswith("/cam/") and self.path.endswith("/stream"):
                cam = self.camera()
                if cam is None:
                    return self.send(404, "{}")
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                seq = -1
                try:
                    while not ctrl.stop.is_set():
                        with cam.cond:
                            cam.cond.wait_for(lambda: cam.seq != seq or ctrl.stop.is_set(), timeout=1.0)
                            jpg, seq_now = cam.jpeg, cam.seq
                        if jpg is None or seq_now == seq:
                            if cam.error:
                                return
                            continue
                        seq = seq_now
                        self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                         + str(len(jpg)).encode() + b"\r\n\r\n" + jpg + b"\r\n")
                except (BrokenPipeError, ConnectionResetError):
                    pass
            else:
                self.send(404, "{}")

        def camera(self):
            try:
                i = int(self.path.split("/")[2])
                return cameras[i] if 0 <= i < len(cameras) else None
            except ValueError:
                return None

        def do_POST(self):
            if self.headers.get("Origin") not in (None, f"http://{host}:{port}", f"http://localhost:{port}"):
                return self.send(403, "{}")
            if self.path.startswith("/cam/") and self.path.endswith("/save"):
                cam = self.camera()
                saved = cam.save() if cam else None
                return self.send(200 if saved else 503, json.dumps({"saved": saved}))
            if self.path != "/cmd":
                return self.send(403, "{}")
            try:
                cmd = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            except Exception:
                return self.send(400, '{"error":"bad json"}')
            err = ctrl.submit(cmd)
            self.send(200 if err is None else 409, json.dumps({"error": err}))

    srv = ThreadingHTTPServer((host, port), Handler)
    srv.daemon_threads = True
    return srv


def load_calibration(cfg):
    raw = json.loads(calibration_path().read_text())
    if set(raw) != set(cfg["motors"]):
        raise ValueError("Calibration must contain all six expected motors")
    for n, mid in cfg["motors"].items():
        if raw[n]["id"] != mid or raw[n]["range_min"] >= raw[n]["range_max"]:
            raise ValueError(f"Invalid calibration entry for {n}")
    return raw


def preflight(hw, bus, calibration):
    """Read-only checks. Returns start positions. Raises on anything unexpected."""
    from dataclasses import asdict

    from lerobot.motors import MotorCalibration
    actual = bus.read_calibration()
    for n, c in calibration.items():
        if asdict(actual[n]) != asdict(MotorCalibration(**c)):
            raise RuntimeError(f"Device calibration for {n} differs from {calibration_path().name}. Not continuing.")
    start = {}
    for n in calibration:
        if hw.read(n, "Torque_Enable") != 0:
            raise RuntimeError(f"{n} already has torque enabled. Another program may be running.")
        if hw.read(n, "Operating_Mode") != 0:
            raise RuntimeError(f"{n} is not in position mode")
        start[n] = hw.read(n, "Present_Position")  # read_status raises on alarm bits
    return start


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_arm_argument(p)
    p.add_argument("--allow-motion", action="store_true", help="required to open the real arm")
    p.add_argument("--simulate", action="store_true", help="no hardware, simulated servos")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8780)
    p.add_argument("--hz", type=float, default=25)
    p.add_argument("--max-speed-deg", type=float, default=30, help="software ramp ceiling, deg/s (UI can lower it)")
    p.add_argument("--torque-limit", type=int, default=500, help="temporary cap for arm joints, 0..1000")
    p.add_argument("--gripper-torque-limit", type=int, default=300)
    p.add_argument("--servo-speed", type=int, default=800, help="servo Goal_Speed, a hardware ceiling under the ramp")
    p.add_argument("--servo-acceleration", type=int, default=50)
    p.add_argument("--margin", type=int, default=40, help="counts kept away from calibrated limits")
    p.add_argument("--wrist-roll-window-deg", type=float, default=45, help="wrist roll travel either side of start")
    p.add_argument("--tracking-limit", type=int, default=120, help="counts of lag before a fault")
    p.add_argument("--watchdog", type=float, default=1.0, help="seconds without page polling before freeze")
    p.add_argument("--max-temp", type=int, default=55)
    p.add_argument("--camera", action="append", help="capture device path, repeatable (default: every USB camera found)")
    p.add_argument("--no-camera", action="store_true")
    p.add_argument("--cam-width", type=int, default=640)
    p.add_argument("--cam-height", type=int, default=480)
    p.add_argument("--cam-fps", type=int, default=30)
    a = p.parse_args()
    select_arm(a.arm)
    if a.allow_motion == a.simulate:
        p.error("Choose exactly one of --simulate or --allow-motion")
    if a.host not in ("127.0.0.1", "localhost"):
        p.error("The panel only binds to localhost")
    if not (0 < a.torque_limit <= 1000 and 0 < a.gripper_torque_limit <= 1000 and 0 < a.max_speed_deg <= 90
            and 1 <= a.servo_acceleration <= 254 and 0 < a.servo_speed <= 3000 and 5 <= a.hz <= 50):
        p.error("A limit is out of its allowed range")

    import socket
    with socket.socket() as probe:
        if probe.connect_ex((a.host, a.port)) == 0:
            p.error(f"Port {a.port} is already used by another program. Pick a free one with --port.")

    cfg = hardware()
    calibration = load_calibration(cfg)
    if a.simulate:
        hw = SimHardware(calibration)
        start = {n: hw.read(n, "Present_Position") for n in calibration}
    else:
        from common import open_bus
        bus = open_bus()
        hw = RealHardware(bus)
        try:
            start = preflight(hw, bus, calibration)
            pcoef = {n: hw.read(n, "P_Coefficient") for n in calibration}
        except Exception:
            hw.close()
            raise
        print("Preflight passed: calibration matches, all torque off, no alarms.")
        print("Start positions:", start)
        print("Position P gains:", pcoef)
        print(f"Arm torque cap {a.torque_limit}/1000, gripper {a.gripper_torque_limit}/1000, speed <= {a.max_speed_deg} deg/s.")
        print("Before typing ARM: arm clamped down, workspace clear, no object in the gripper,")
        print("you are next to it and can reach the 12 V motor power disconnect.")
        if input("Type ARM to start the panel: ").strip() != "ARM":
            hw.close()
            print("Not started. Nothing was written.")
            return 0

    ctrl = Controller(hw, calibration, a, start)
    devices = [] if a.no_camera else (a.camera or find_cameras())
    cameras = [Camera(d, a.cam_width, a.cam_height, a.cam_fps, ctrl.stop) for d in devices]
    for cam in cameras:
        cam.start()
    print(f"Cameras: {', '.join(devices) or 'none'}", flush=True)
    srv = serve(ctrl, a.host, a.port, cameras)
    worker = threading.Thread(target=ctrl.run, daemon=True)
    worker.start()
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    print(f"Jog panel on http://{a.host}:{a.port}  (Ctrl+C here releases torque on all joints and exits)", flush=True)

    def term(*_):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, term)
    ok = True
    try:
        while worker.is_alive():
            worker.join(0.5)
    except KeyboardInterrupt:
        print("\nStopping. SUPPORT THE ARM: torque is about to be released.", flush=True)
    finally:
        ctrl.stop.set()
        worker.join(2)
        for cam in cameras:
            cam.join(1)
        srv.shutdown()
        try:
            ok = ctrl.shutdown()
        finally:
            hw.close()
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
