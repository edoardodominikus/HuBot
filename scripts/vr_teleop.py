"""VR teleoperation of BOTH arms with a Meta Quest: left controller -> LEFT arm, right controller -> RIGHT arm.

    sg dialout -c ".venv/bin/python scripts/vr_teleop.py"

then, in the Quest browser (same Wi-Fi), open the https address this prints, accept the certificate
warning once (the certificate is made on this PC), and press "Enter VR". Passthrough shows the real arms.

Controls (per hand; each arm is independent):
  hold GRIP    that arm follows the controller (relative: from where the arm is when you squeeze; let go and
               it holds still, so you can re-grip anywhere, like lifting a mouse)
  TRIGGER      closes that arm's gripper (released = open); only on an arm with an approved grasp section
  A (right)    STOP both arms: they brake and hold; then press Enter here to release (support them first)
  X (left)     hold 1 s: finish: both arms return to their start pose by themselves (slowly, checked), torque off
  buzz         that arm is holding: its target is unsafe or out of reach (the terminal says why)
Terminal: s + Enter (or Ctrl+C) = STOP, q + Enter = finish.
No controllers: put them down and the Quest switches to hand tracking. Curling the middle, ring and pinky
fingers is GRIP, the thumb to index pinch is TRIGGER, and stop / finish are on the keyboard (s / q + Enter).
Add --check first: it serves the same page and prints each controller's mapped motion, with no arm connected.

Mapping: the controller's motion since you squeezed moves the jaw tip by the same amount (x --scale) in the
table frame, assuming you face the table from the player's side (forward = away from you). The controller's
rotation turns the gripper the same way: tilting it tilts the fingers (as far as the 5-joint arm can), and
turning it about the fingers' direction (with the fingers down: turning your hand like a dial) turns wrist_roll. An inverse-kinematics solve per tick gives the joint goals.

Safety: every tick, each arm's next goal is stepped from its current goal at no more than 90% of that arm's
approved streaming speed (so the server's limiter never reshapes the path and the checked points are the
path), and checked with that arm's model: inside its reviewed ranges (5-count margin), gripper housing,
camera and jaws at least --floor-mm above the table, and every body of one arm at least --gap-mm from every
body of the other. A failing step is not sent: that arm holds. No pose from the headset for 0.25 s (Wi-Fi
drop, headset off) = both arms hold. The servers keep all their own limits (speed, acceleration, tracking,
alarms, 100 ms watchdog). An arm whose fast streaming is not approved runs at its ordinary streaming speed.
"""
import argparse
import json
import queue
import socket
import ssl
import subprocess
import sys
import threading
import time
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parent))
from grasp_tile import runs_dir  # noqa: E402
from real_arm_model import ARM, JAW_TIP, RealArmModel  # noqa: E402
from teleop import Server, key_pressed  # noqa: E402

DT = 1 / 30
SEGMENT_S = 50.0           # restart each arm's stream before the server's 60 s limit (the arms are staggered)
STALE_S = 0.25             # no headset pose for this long: both arms hold
RANGE_MARGIN = 5
SPEED_SHARE = 0.9          # the client steps at this share of the arm's approved stream speed
TIP_ABOVE_FLOOR_M = 0.008  # the hand target's jaw tip is kept this far above --floor-mm (it slides along the floor)
REACH_HOLD_M = 0.04        # IK further than this from the hand target: hold (closer: go to the nearest reachable)
DIR_WEIGHT = 1.0           # finger direction vs position in the IK (1 cm position = 0.1 rad of direction)
GRIP_OPEN_COUNTS = 447     # open width above the closed end (the stand-up's open width on the left arm)
FINISH_HOLD_S = 1.0
RETURN_DONE = 3            # counts: return is done when every joint is this close to the start pose
HERE = Path(__file__).resolve().parent
# WebXR local-floor (x right, y up, -z forward) -> table frame (+X away from the player, +Y left, +Z up)
VR_TO_TABLE = np.array([[0.0, 0.0, -1.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])


# Geometry ------------------------------------------------------------------------------------------------
def bodies(model, q):
    """Points along the arm: body origins, points along every link, and the fixed-jaw tip."""
    model._fk(q)
    pos = model.d.xpos + model.base
    parent = model.m.body_parentid
    pts = [pos[parent[i]] + s * (pos[i] - pos[parent[i]])
           for i in range(2, model.m.nbody) for s in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)]
    return np.array(pts + [model.tip(q)])


def solve_dls(res, x, lo, hi, iters=8, damping=1e-3, eps=1e-5):
    """Damped least squares from a warm start (the last goal), clipped to the joint limits each step."""
    r = res(x)
    for _ in range(iters):
        J = np.column_stack([(res(x + eps * e) - r) / eps for e in np.eye(len(x))])
        dx = np.linalg.solve(J.T @ J + damping * np.eye(len(x)), -J.T @ r)
        dx *= min(1.0, 0.3 / max(1e-9, np.abs(dx).max()))     # at most 0.3 rad per iteration
        x_new = np.clip(x + dx, lo, hi)
        r_new = res(x_new)
        if r_new @ r_new >= r @ r:                              # no progress: keep the better point
            damping *= 10
            if damping > 1e2:
                break
            continue
        x, r, damping = x_new, r_new, max(damping / 3, 1e-6)
        if np.abs(dx).max() < 1e-5:
            break
    return x


def twist_about(rot, axis):
    """Signed rotation angle (rad) of rot about the unit axis (swing-twist decomposition)."""
    x, y, z, w = rot.as_quat()
    a = 2 * np.arctan2(np.dot([x, y, z], axis), w)
    return (a + np.pi) % (2 * np.pi) - np.pi


class Arm:
    """One arm: its model, server, commanded goal and the hand that drives it."""

    def __init__(self, side, srv, floor_m, scale):
        self.side, self.srv, self.floor, self.scale = side, srv, floor_m, scale
        self.model = RealArmModel(arm=side)
        st = srv.hello["streaming"]
        fast = st.get("fast") or {}
        self.fast = fast.get("approved") is True
        self.v = (fast["max_speed_raw_per_s"] if self.fast else st["max_speed_raw_per_s"]) * SPEED_SHARE
        self.limits = self.model.limits(margin=RANGE_MARGIN)
        self.lo = np.array([self.model.ranges[n][0] + RANGE_MARGIN for n in ARM], float)
        self.hi = np.array([self.model.ranges[n][1] - RANGE_MARGIN for n in ARM], float)
        grip_range = srv.hello["ranges"]["gripper"]
        self.has_grip = srv.hello.get("grasp") is not None
        self.g_closed = grip_range[0]
        self.g_open = min(grip_range[0] + GRIP_OPEN_COUNTS, grip_range[1])
        pos = srv.hello["pos"]
        self.start = np.array([pos[n] for n in ARM], float)
        self.raw = np.clip(self.start, self.lo, self.hi)    # the commanded goal (float counts)
        self.g = None if not self.has_grip else int(min(max(pos["gripper"], self.g_closed), self.g_open))
        self.ref = None                                     # clutch reference while GRIP is held
        self.holding = None                                 # reason the arm is holding, or None
        self.mode = "idle"
        # stream state
        self.sid, self.seg_t0, self.streaming, self.pending = None, 0.0, False, None
        # roll sign: + wrist_roll turns the jaws right-handed about the finger direction?
        q = self.model.q(self.raw)
        _, R0 = self.model.gripper_pose(q)
        _, R1 = self.model.gripper_pose(np.r_[q[:4], q[4] + 0.05])
        turn = Rotation.from_matrix(R1 @ R0.T).as_rotvec()
        self.roll_sign = 1.0 if np.dot(turn, self.model.finger_dir(q)) >= 0 else -1.0

    # hand -> joint goal
    def engage(self, hand):
        q = self.model.q(self.raw)
        self.ref = {"p": np.array(hand["p"], float), "R": Rotation.from_quat(hand["q"]),
                    "tip": self.model.tip(q), "dir": self.model.finger_dir(q), "roll": q[4]}

    def hand_goal(self, hand):
        """Raw goal (float counts) for this hand pose, and None or the reason it cannot be reached."""
        r = self.ref
        dp = VR_TO_TABLE @ (np.array(hand["p"], float) - r["p"]) * self.scale
        rel = Rotation.from_quat(hand["q"]) * r["R"].inv()                  # world-frame rotation since engaging
        rel_t = Rotation.from_matrix(VR_TO_TABLE @ rel.as_matrix() @ VR_TO_TABLE.T)
        want_dir = rel_t.apply(r["dir"])
        roll = r["roll"] + self.roll_sign * twist_about(rel_t, r["dir"])     # the hand's turn about the fingers
        tip = r["tip"] + dp
        tip[2] = max(tip[2], self.floor + TIP_ABOVE_FLOOR_M)   # below the floor: slide along it instead
        lim = self.limits
        roll = float(np.clip(roll, lim[4, 0], lim[4, 1]))
        m, d, base = self.model.m, self.model.d, self.model.base
        gid, qadr = self.model.gripper, self.model.qadr

        def res(x):   # one forward kinematics per evaluation (tip and finger direction together)
            d.qpos[:] = 0
            d.qpos[qadr] = np.r_[x, roll]
            mujoco.mj_kinematics(m, d)
            v = d.xmat[gid].reshape(3, 3) @ JAW_TIP
            return np.r_[(d.xpos[gid] + v + base - tip) * 100, (v / np.linalg.norm(v) - want_dir) * DIR_WEIGHT]

        x = np.clip(self.model.q(self.raw)[:4], lim[:4, 0], lim[:4, 1])
        with self.model._lock:
            x = solve_dls(res, x, lim[:4, 0], lim[:4, 1])
        q = np.r_[x, roll]
        err = float(np.linalg.norm(self.model.tip(q) - tip))
        raw = np.clip(self.model.zero + self.model.sign * q * 4096 / (2 * np.pi), self.lo, self.hi)
        return raw, (f"out of reach ({err * 1000:.0f} mm short)" if err > REACH_HOLD_M else None)

    def step_toward(self, goal_raw):
        d = goal_raw - self.raw
        m = np.abs(d).max()
        f = 1.0 if m <= self.v * DT else self.v * DT / m
        return self.raw + d * f

    def check(self, cand, other_raw, other_model):
        if np.any(cand < self.lo) or np.any(cand > self.hi):
            return "outside the reviewed range"
        q = self.model.q(cand)
        low = self.model.lowest_body(q, include_jaws=True)
        if low < self.floor:
            return f"gripper would be {low * 1000:.0f} mm above the table (min {self.floor * 1000:.0f})"
        return None

    def goal_dict(self):
        return {n: int(round(v)) for n, v in zip(ARM, self.raw)}


def gap_between(a, a_raw, b, b_raw):
    return float(np.linalg.norm(bodies(a.model, a.model.q(a_raw))[:, None]
                                - bodies(b.model, b.model.q(b_raw))[None], axis=2).min())


# Headset link (HTTPS) ------------------------------------------------------------------------------------
class Link:
    """The latest pose packet from the headset, and the status sent back to it."""

    def __init__(self):
        self.lock = threading.Lock()
        self.hands, self.t = {}, 0.0
        self.status = {}
        self.packets = 0

    def put(self, hands):
        with self.lock:
            self.hands, self.t = hands, time.monotonic()
            self.packets += 1
            return dict(self.status)

    def get(self):
        with self.lock:
            fresh = time.monotonic() - self.t < STALE_S
            return (self.hands if fresh else {}), fresh


def valid_hand(h):
    try:
        p, q = [float(x) for x in h["p"]], [float(x) for x in h["q"]]
        ok = len(p) == 3 and len(q) == 4 and all(np.isfinite(p + q)) and abs(np.linalg.norm(q) - 1) < 0.05
        return ok and 0 <= float(h.get("trigger", 0)) <= 1 and 0 <= float(h.get("squeeze", 0)) <= 1
    except (KeyError, TypeError, ValueError):
        return False


def make_handler(link, page):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, body, ctype):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                self._send(200, page, "text/html; charset=utf-8")
            else:
                self._send(404, b"not found", "text/plain")

        def do_POST(self):
            if self.path != "/pose":
                return self._send(404, b"not found", "text/plain")
            n = int(self.headers.get("Content-Length", 0))
            try:
                msg = json.loads(self.rfile.read(min(n, 65536)))
                hands = {s: h for s, h in (msg.get("hands") or {}).items() if s in ("left", "right") and valid_hand(h)}
            except (ValueError, AttributeError):
                return self._send(400, b"{}", "application/json")
            status = link.put(hands)
            self._send(200, json.dumps({"arms": status}).encode(), "application/json")
    return Handler


def lan_ip():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("10.255.255.255", 1))   # no packet is sent; this picks the outgoing interface
        return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        s.close()


def certificate(ip):
    """Self-signed certificate for this PC's address (made once per address, kept in ~/.cache)."""
    d = Path.home() / ".cache/mahjongbot-vr"
    d.mkdir(parents=True, exist_ok=True)
    cert, key, tag = d / "cert.pem", d / "key.pem", d / "ip.txt"
    if not (cert.exists() and key.exists() and tag.exists() and tag.read_text().strip() == ip):
        subprocess.run(["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-keyout", str(key), "-out", str(cert),
                        "-days", "825", "-subj", "/CN=mahjongbot-vr",
                        "-addext", f"subjectAltName=IP:{ip},IP:127.0.0.1,DNS:localhost"],
                       check=True, capture_output=True)
        key.chmod(0o600)
        tag.write_text(ip)
    return cert, key


def serve_https(link, port):
    ip = lan_ip()
    cert, key = certificate(ip)
    httpd = ThreadingHTTPServer(("0.0.0.0", port), make_handler(link, (HERE / "vr/index.html").read_bytes()))
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.load_cert_chain(cert, key)
    httpd.socket = ctx.wrap_socket(httpd.socket, server_side=True)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd, f"https://{ip}:{port}/"


# Streams -------------------------------------------------------------------------------------------------
def start_stream(arm, out):
    arm.srv.n += 1
    arm.sid = arm.srv.n
    arm.srv.send(id=arm.sid, cmd="stream_start", dt=DT, gripper=arm.has_grip, label=f"vr-{arm.side}",
                 log_dir=str(out), **({"fast": True} if arm.fast else {}))
    first = arm.srv.get(10)
    if not first.get("ok"):
        raise RuntimeError(f"{arm.side} stream refused: {first}")
    arm.streaming, arm.seg_t0, arm.pending = True, time.monotonic(), None


def poll_replies(arm):
    """Non-blocking: the reply that ends this arm's stream, if it came."""
    while True:
        try:
            m = arm.srv.q.get_nowait()
        except queue.Empty:
            return None
        if m is None:
            raise RuntimeError(f"{arm.side} motor server exited")
        if m.get("id") == arm.sid:
            return m


def end_all(arms, timeout=8.0):
    """Ask every running stream to brake to a stop and wait for the ends."""
    for a in arms:
        if a.streaming and a.pending is None:
            try:
                a.srv.send(cmd="stream_end")
            except Exception:
                pass
            a.pending = time.monotonic()
    t_end = time.monotonic() + timeout
    for a in arms:
        while a.streaming and time.monotonic() < t_end:
            try:
                m = a.srv.q.get(timeout=0.5)
            except queue.Empty:
                continue
            if m is None or m.get("id") == a.sid:
                a.streaming = False


# Headset check (no arms) ---------------------------------------------------------------------------------
def check_headset(a):
    """Serve the page and print what each controller would do, with no serial port opened and no torque."""
    link = Link()
    httpd, url = serve_https(link, a.port)
    print(f"CHECK MODE: no arm is connected or moved.\nOn the Quest (same Wi-Fi): open {url} , accept the "
          "certificate warning, press Enter VR.\nStand at the player's side facing the table, then hold GRIP and "
          "move: the line shows the jaw tip motion in the table frame\n(+fwd = away from you, +left, +up), the "
          "turn in degrees, trigger and buttons. Ctrl+C to quit.", flush=True)
    ref, last = {}, 0.0
    try:
        while True:
            hands, fresh = link.get()
            for side in ("left", "right"):
                h = hands.get(side)
                if not h or h["squeeze"] <= 0.5:
                    ref.pop(side, None)
                elif side not in ref:
                    ref[side] = (np.array(h["p"], float), Rotation.from_quat(h["q"]))
            if time.monotonic() - last >= 0.2:
                last = time.monotonic()
                parts = []
                for side in ("left", "right"):
                    h = hands.get(side)
                    if not h:
                        parts.append(f"{side[0].upper()}: --")
                        continue
                    b = h.get("buttons", [])
                    btn = "A/X" if len(b) > 4 and b[4] else "   "
                    src = "hand " if h.get("src") == "hand" else ""
                    curl = f" curl {float(h['curl']):.2f}" if "curl" in h else ""
                    txt = f"{side[0].upper()}: {src}grip {'ON ' if h['squeeze'] > 0.5 else 'off'}{curl} trig {h['trigger']:.2f} {btn}"
                    if side in ref:
                        p0, r0 = ref[side]
                        dp = VR_TO_TABLE @ (np.array(h["p"], float) - p0) * a.scale * 1000
                        rel = Rotation.from_quat(h["q"]) * r0.inv()
                        rv = np.degrees(VR_TO_TABLE @ rel.as_rotvec())
                        txt += (f" fwd {dp[0]:+5.0f} left {dp[1]:+5.0f} up {dp[2]:+5.0f} mm"
                                f"  turn about fwd {rv[0]:+4.0f} left {rv[1]:+4.0f} up {rv[2]:+4.0f} deg")
                    parts.append(txt)
                state = f"packets {link.packets}" + ("" if fresh else " (STALE: arms would hold)")
                print(f"{state} | " + " | ".join(parts), flush=True)
            time.sleep(0.02)
    except KeyboardInterrupt:
        pass
    finally:
        httpd.shutdown()


# Main ----------------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arms", choices=("both", "left", "right"), default="both")
    ap.add_argument("--floor-mm", type=float, default=20.0, help="lowest any gripper (incl. jaws) may go")
    ap.add_argument("--gap-mm", type=float, default=80.0, help="closest the two arms' bodies may come")
    ap.add_argument("--scale", type=float, default=1.0, help="arm motion per hand motion")
    ap.add_argument("--port", type=int, default=8443)
    ap.add_argument("--check", action="store_true", help="headset and axis check only: no arm is connected or moved")
    a = ap.parse_args()
    if a.floor_mm < 10 or a.gap_mm < 50:
        ap.error("--floor-mm below 10 or --gap-mm below 50 is not allowed")
    if not 0.2 <= a.scale <= 2.0:
        ap.error("--scale must be in 0.2..2.0")
    if a.check:
        return check_headset(a)
    sides = ["left", "right"] if a.arms == "both" else [a.arms]
    link = Link()
    try:
        httpd, url = serve_https(link, a.port)
    except OSError as e:
        raise SystemExit(f"cannot serve on port {a.port} ({e}). Is another vr_teleop (e.g. --check) still running? "
                         "Stop it with Ctrl+C first.") from None
    out = runs_dir() / datetime.now().strftime("%Y%m%d-%H%M%S-vr")
    out.mkdir(parents=True, exist_ok=True)
    log = []

    def note(**ev):
        log.append(dict(ev, t=round(time.monotonic(), 3)))

    servers, arms = [], []
    released, enabled = False, set()
    try:
        for s in sides:
            servers.append(Server(arm=s))
        arms = [Arm(s, srv, a.floor_mm / 1000, a.scale) for s, srv in zip(sides, servers)]
        other = {x.side: next((y for y in arms if y is not x), None) for x in arms}
        if len(arms) == 2:
            d = gap_between(arms[0], arms[0].raw, arms[1], arms[1].raw)
            if d < a.gap_mm / 1000:
                raise SystemExit(f"the arms start {d * 1000:.0f} mm apart (min {a.gap_mm:.0f}); move them apart first")
        for arm in arms:
            print(f"{arm.side} arm: up to {arm.v / SPEED_SHARE:.0f} counts/s ({'fast' if arm.fast else 'ordinary'} stream), "
                  f"gripper {'driven by the trigger' if arm.has_grip else 'NOT driven (no approved grasp section)'}",
                  flush=True)
        note(event="arms", arms={x.side: {"fast": x.fast, "v": x.v, "grip": x.has_grip, "start": x.start.tolist()} for x in arms})
        print(f"\nOn the Quest (same Wi-Fi): open {url} , accept the certificate warning, press Enter VR.", flush=True)
        print("Waiting for the headset...", flush=True)
        while link.packets == 0:
            if key_pressed() == "s":
                raise KeyboardInterrupt
            time.sleep(0.1)
        print("Headset connected.", flush=True)
        for arm in arms:
            enabled.add(arm.side)   # torque may be on from here, even if the reply says it failed
            r = arm.srv.call("enable")
            if not r.get("ok"):
                raise SystemExit(f"{arm.side} arm enable failed: {r}")
            note(event="enable", side=arm.side, pos=r["pos"])
        print("Torque on. Hold GRIP on a controller to move that arm. A = stop, hold X = finish.", flush=True)
        for k, arm in enumerate(arms):
            start_stream(arm, out)
            arm.seg_t0 -= k * SEGMENT_S / 2        # stagger the segment restarts
        returning, finish_t = False, None
        last_print = {}
        next_t = time.monotonic()
        while True:
            hands, fresh = link.get()
            k = key_pressed()
            if k == "s" or (hands.get("right") and len(hands["right"]["buttons"]) > 4 and hands["right"]["buttons"][4]):
                note(event="stop", by="key" if k == "s" else "A")
                raise KeyboardInterrupt
            x_held = bool(hands.get("left") and len(hands["left"]["buttons"]) > 4 and hands["left"]["buttons"][4])
            finish_t = (finish_t or time.monotonic()) if x_held else None
            if not returning and (k == "q" or (finish_t and time.monotonic() - finish_t >= FINISH_HOLD_S)):
                returning = True
                note(event="return_start")
                print("\nFINISH: both arms return to their start pose by themselves (slowly, checked), then release.",
                      flush=True)
            for arm in arms:
                h = hands.get(arm.side)
                if returning:
                    arm.ref, arm.mode = None, "returning"
                    goal, why = arm.start.copy(), None
                    goal = np.clip(goal, arm.lo, arm.hi)
                    if arm.has_grip:
                        arm.g = arm.g_closed
                elif h and h["squeeze"] > 0.5:
                    if arm.ref is None:
                        arm.engage(h)
                        note(event="engage", side=arm.side)
                    arm.mode = "following"
                    goal, why = arm.hand_goal(h)
                else:
                    if arm.ref is not None:
                        note(event="disengage", side=arm.side)
                    arm.ref, arm.mode, goal, why = None, "idle", arm.raw.copy(), None
                if h and arm.has_grip and not returning:
                    arm.g = int(round(arm.g_open - float(h["trigger"]) * (arm.g_open - arm.g_closed)))
                if why is None:
                    cand = arm.step_toward(goal)
                    o = other[arm.side]
                    why = arm.check(cand, None, None)
                    if why is None and o is not None:
                        d = gap_between(arm, cand, o, o.raw)
                        if d < a.gap_mm / 1000:
                            why = f"would come within {d * 1000:.0f} mm of the other arm (min {a.gap_mm:.0f})"
                    if why is None:
                        arm.raw = cand
                if why and (arm.holding is None or arm.holding.split(" (")[0] != why.split(" (")[0]):
                    note(event="hold", side=arm.side, why=why)
                kind = why.split(" (")[0] if why else None
                if why and (last_print.get(arm.side) != kind or time.monotonic() - last_print.get(arm.side + "_t", 0) > 2.0):
                    print(f"  {arm.side.upper()} HOLDING: {why}", flush=True)
                    last_print[arm.side], last_print[arm.side + "_t"] = kind, time.monotonic()
                if not why:
                    last_print[arm.side] = None
                if not why and arm.holding:
                    print(f"  {arm.side} moving again", flush=True)
                arm.holding = why
            if not fresh and any(x.mode == "following" for x in arms):
                pass  # hands is empty when stale: every arm is idle (holds) this tick
            # send / segment handling
            for arm in arms:
                if arm.streaming and arm.pending is None:
                    arm.srv.send(q=arm.goal_dict(), **({"g": arm.g} if arm.has_grip else {}))
                    if time.monotonic() - arm.seg_t0 > SEGMENT_S and not returning:
                        arm.srv.send(cmd="stream_end")
                        arm.pending = time.monotonic()
                m = poll_replies(arm) if arm.streaming else None
                if m is not None:
                    arm.streaming = False
                    note(event="segment_end", side=arm.side, ok=m.get("ok"), reason=(m.get("summary") or {}).get("reason"),
                         error=m.get("error") or m.get("reason"))
                    if not m.get("ok") or arm.pending is None:
                        raise RuntimeError(f"{arm.side} stream stopped: {m.get('reason') or m.get('error') or m.get('summary')}")
                    arm.raw = np.array([m["pos"][n] for n in ARM], float).clip(arm.lo, arm.hi) if m.get("pos") else arm.raw
                    arm.ref = None   # re-grip after a segment restart
                    start_stream(arm, out)
            link.status = {x.side: {"mode": x.mode, "holding": x.holding} for x in arms}
            if returning and all(np.abs(x.raw - np.clip(x.start, x.lo, x.hi)).max() <= RETURN_DONE for x in arms):
                time.sleep(0.5)
                end_all(arms)
                for x in arms:
                    x.srv.call("release")
                released = True
                note(event="finished")
                print("Finished. Both arms back at their start pose; torque released.", flush=True)
                break
            next_t += DT
            time.sleep(max(0.0, next_t - time.monotonic()))
            if time.monotonic() - next_t > 0.5:
                next_t = time.monotonic()
    except BaseException as exc:
        stopped = isinstance(exc, KeyboardInterrupt)
        print("\nSTOP: ending the streams; the arms brake and hold." if stopped else f"\nSTOPPED: {exc}", flush=True)
        note(event="stopped", why="stop" if stopped else str(exc))
        end_all(arms)
        if enabled and not released:
            try:
                input("The arms are HOLDING. Support them, then press Enter to release their torque. ")
            except (EOFError, KeyboardInterrupt):
                pass
            for srv in servers:
                try:
                    srv.call("release", timeout=30)
                except Exception as e:
                    print(f"{srv.arm} release failed: {e}", flush=True)
            print("Torque released.", flush=True)
        if not stopped:
            raise
    finally:
        for srv in servers:
            srv.close()
        httpd.shutdown()
        (out / "vr.json").write_text(json.dumps({"args": vars(a), "events": log}, indent=1) + "\n")
        print(f"Log: {out}", flush=True)


if __name__ == "__main__":
    main()
