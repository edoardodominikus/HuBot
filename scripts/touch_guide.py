"""Live D435i guide for hand-posed joint-map calibration of the left SO-101.

The RGB stream finds ArUco ID 0 (the world origin) and draws each target point on
the real table. Put the fixed-jaw tip on the crosshair, hold still, press SPACE.
Motor positions come from so101_workspace/scripts/joint_stream.py, which is
read-only and refuses to run with torque on.

Keys: SPACE capture   N next   B back   U undo last capture   Q / Esc quit
"""

import argparse
import json
import os
import select
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from d435i_preview import RGB_SIZE, capture, find_d435i_stream, read_frame  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SO101 = Path(os.environ.get("SO101_HARDWARE", ROOT / "hardware"))
SIM_DIR = ROOT / "outputs/touch_guide/sim"

# World frame: origin at the marker centre on the tabletop, +X away from the
# player, +Y to the player's left, +Z up. Marker frame: +Y = world +X, +X = world -Y.
STEPS = [
    # id, kind, world mm, finger lean from vertical, hint
    ("GRIP-CLOSED", "gripper_closed", None, 0, "squeeze the jaws until the tips just touch, then SPACE (arm pose doesn't matter)"),
    ("GRIP-OPEN", "gripper_open", None, 0, "open the jaws as wide as comfortable, then SPACE. Close them again afterwards!"),
    ("P1", "point", (-185, 35, 0), 15, ""),
    ("P2", "point", (-145, 235, 0), 15, ""),
    ("P3", "point", (-105, 135, 0), 15, ""),
    ("P4", "point", (-105, 35, 0), 30, "turn the wrist a quarter turn from your usual grip"),
    ("P5", "point", (-65, 235, 0), 45, "shallow wrist"),
    ("P6", "point", (-65, 135, 0), 15, "steep wrist"),
    ("P7", "point", (-65, 135, 0), 45, "same spot as P6, shallow wrist"),
    ("P8", "point", (-25, 235, 0), 30, "turn the wrist a quarter turn from your usual grip"),
    ("P9", "point", (-25, 85, 0), 15, ""),
    ("P10", "point", (-85, 175, 30), 0, "FIRST stack 2 tiles flat inside the yellow outline, then touch the top"),
    ("P11", "point", (-85, 175, 30), 30, "keep the 2-tile stack, touch its top with the wrist tilted"),
    ("ROLL", "roll", (-45, 155, 50), 0, "fingers straight down, jaws close left-right, tip in the air"),
    ("CHECK", "point", (-98, -8, 15), 0, "top centre of the real tile (saved to the check file)"),
]
STACK_XY = (-85, 175)
MAX_SPREAD = 12
GRIP_TOLERANCE = 40  # counts above the closed reading still treated as closed
DEFAULT_HINT = "jaws CLOSED, tips on the red crosshair. Hold the upper arm so the camera can see the tips"
TILE = (30, 22, 14)  # mm along world X, Y, thickness


def world_to_marker(p):
    x, y, z = p
    return np.array([-y, x, z], float) / 1000


class Marker:
    def __init__(self, pose_json, marker_mm):
        data = json.loads(Path(pose_json).read_text())
        self.K = np.array(data["camera_matrix"], float)
        self.dist = np.array(data["distortion_coefficients"], float)
        R = np.array(data["marker_to_camera_rotation"], float)
        self.rvec = cv2.Rodrigues(R)[0]
        self.tvec = np.array(data["marker_to_camera_translation_m"], float).reshape(3, 1)
        self.saved = (self.rvec.copy(), self.tvec.copy())
        h = marker_mm / 2000
        self.square = np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]])
        params = cv2.aruco.DetectorParameters()
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        self.detector = cv2.aruco.ArucoDetector(
            cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50), params
        )
        self.last_seen = None

    def update(self, frame):
        corners, ids, _ = self.detector.detectMarkers(frame)
        if ids is None or np.count_nonzero(ids == 0) != 1:
            return False
        pts = corners[int(np.flatnonzero(ids.ravel() == 0)[0])].reshape(4, 2)
        ok, rvec, tvec = cv2.solvePnP(self.square, pts, self.K, self.dist, flags=cv2.SOLVEPNP_IPPE_SQUARE)
        if not ok or tvec[2, 0] <= 0:
            return False
        # Light smoothing against corner jitter.
        self.rvec = 0.7 * self.rvec + 0.3 * rvec if self.last_seen else rvec
        self.tvec = 0.7 * self.tvec + 0.3 * tvec if self.last_seen else tvec
        self.last_seen = time.monotonic()
        return True

    def px(self, world_mm):
        pts = np.atleast_2d([world_to_marker(p) for p in np.atleast_2d(world_mm)])
        out = cv2.projectPoints(pts, self.rvec, self.tvec, self.K, self.dist)[0].reshape(-1, 2)
        return [tuple(int(round(v)) for v in q) for q in out]


class Joints:
    """Reads joint_stream.py output without blocking the video loop."""

    def __init__(self, disabled, arm="left", hz=10):
        self.proc = None
        self.latest_t = None
        self.latest = None
        self.buffer = []
        self.error = "arm disabled (--no-arm)" if disabled else None
        self.closed = None
        self._partial = b""
        if disabled:
            return
        self.proc = subprocess.Popen(
            [str(SO101 / "scripts/run.sh"), "python", "scripts/joint_stream.py", "--arm", arm, "--hz", str(hz)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, cwd=SO101,
        )
        os.set_blocking(self.proc.stdout.fileno(), False)

    def poll(self):
        if self.proc is None:
            return
        if self.proc.poll() is not None and self.error is None:
            err = self.proc.stderr.read().decode(errors="replace").strip().splitlines()
            self.error = "joint stream stopped: " + (err[-1] if err else f"exit {self.proc.returncode}")
        while select.select([self.proc.stdout], [], [], 0)[0]:
            chunk = os.read(self.proc.stdout.fileno(), 65536)
            if not chunk:
                break
            self._partial += chunk
        *lines, self._partial = self._partial.split(b"\n")
        for line in lines:
            if not line.strip():
                continue
            msg = json.loads(line)
            if "error" in msg:
                self.error = msg["error"]
            elif "raw" in msg:
                self.latest = msg["raw"]
                self.latest_t = time.monotonic()
                self.buffer.append(msg["raw"])
                del self.buffer[:-60]

    def close(self):
        if self.proc and self.proc.poll() is None:
            self.proc.stdin.close()
            try:
                self.proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self.proc.terminate()


def text(img, s, org, scale=0.6, color=(255, 255, 255), bg=(25, 25, 25), thick=1):
    (w, h), base = cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    x, y = org
    cv2.rectangle(img, (x - 4, y - h - 6), (x + w + 4, y + base + 2), bg, -1)
    cv2.putText(img, s, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def arrow(img, a, b, color, label):
    cv2.arrowedLine(img, a, b, color, 3, cv2.LINE_AA, tipLength=0.12)
    text(img, label, (b[0] + 6, b[1] - 6), 0.6, color, (255, 255, 255), 2)


def draw(frame, marker, step_i, done, joints, sampling, status_msg):
    img = frame.copy()
    o, xa, ya, za = marker.px([(0, 0, 0), (100, 0, 0), (0, 100, 0), (0, 0, 100)])
    arrow(img, o, xa, (40, 40, 220), "+X")
    arrow(img, o, ya, (40, 160, 40), "+Y")
    arrow(img, o, za, (220, 90, 30), "+Z")
    text(img, "0,0,0", (o[0] + 8, o[1] + 22), 0.55, (20, 20, 20), (255, 255, 255), 2)

    # Stack outline for P10/P11 on the table.
    sx, sy = STACK_XY
    hx, hy = TILE[0] / 2, TILE[1] / 2
    outline = marker.px([(sx - hx, sy - hy, 0), (sx + hx, sy - hy, 0), (sx + hx, sy + hy, 0), (sx - hx, sy + hy, 0)])
    cv2.polylines(img, [np.array(outline)], True, (200, 200, 200), 1, cv2.LINE_AA)

    # Every target, small.
    for i, (sid, kind, p, *_ ) in enumerate(STEPS):
        if p is None or i == step_i:
            continue
        c = marker.px([p])[0]
        color = (60, 180, 60) if sid in done else (0, 120, 240)
        cv2.circle(img, c, 5, color, -1, cv2.LINE_AA)
        text(img, sid, (c[0] + 8, c[1] + 5), 0.45, color, (255, 255, 255), 1)

    sid, kind, p, lean, hint = STEPS[step_i]
    if p is not None:
        c = marker.px([p])[0]
        if p[2] > 0:
            g = marker.px([(p[0], p[1], 0)])[0]
            cv2.line(img, g, c, (0, 220, 255), 2, cv2.LINE_AA)
            if sid in ("P10", "P11"):
                cv2.polylines(img, [np.array(outline)], True, (0, 220, 255), 2, cv2.LINE_AA)
        for r, col, t in ((26, (255, 255, 255), 5), (26, (0, 0, 230), 2)):
            cv2.circle(img, c, r, col, t, cv2.LINE_AA)
        for dx, dy in ((1, 0), (0, 1)):
            cv2.line(img, (c[0] - 40 * dx, c[1] - 40 * dy), (c[0] - 10 * dx, c[1] - 10 * dy), (0, 0, 230), 2, cv2.LINE_AA)
            cv2.line(img, (c[0] + 10 * dx, c[1] + 10 * dy), (c[0] + 40 * dx, c[1] + 40 * dy), (0, 0, 230), 2, cv2.LINE_AA)
        cv2.circle(img, c, 3, (0, 0, 230), -1, cv2.LINE_AA)

    # Inset: simulated arm shape for this step.
    inset = SIM_DIR / f"{sid.split('-')[0] if sid.startswith('GRIP') else sid}_side.jpg"
    if inset.exists():
        sim = cv2.resize(cv2.imread(str(inset)), (384, 256))
        h, w = img.shape[:2]
        img[h - 266 : h - 10, w - 394 : w - 10] = sim
        cv2.rectangle(img, (w - 395, h - 267), (w - 9, h - 9), (255, 255, 255), 2)
        text(img, "simulated arm shape (side view, player edge on right)", (w - 390, h - 274), 0.45)

    # Header.
    cv2.rectangle(img, (0, 0), (img.shape[1], 92), (25, 25, 25), -1)
    where = f"X {p[0]}  Y {p[1]}  Z {p[2]} mm" if p else "anywhere"
    lean_txt = "straight down" if lean == 0 else f"lean ~{lean} deg, tips away from base"
    text(img, f"[{step_i + 1}/{len(STEPS)}] {sid}   {where}   {lean_txt if kind == 'point' else ''}", (12, 28), 0.75, (0, 200, 255), thick=2)
    text(img, hint or DEFAULT_HINT, (12, 56), 0.6, (0, 220, 255) if hint.startswith("FIRST") else (255, 255, 255))
    text(img, "SPACE capture   N next   B back   U undo   Q quit", (12, 82), 0.55, (180, 180, 180))

    # Footer status.
    age = None if marker.last_seen is None else time.monotonic() - marker.last_seen
    mtxt = "marker: live" if age is not None and age < 0.5 else (
        "marker: hidden, using last seen pose" if age is not None else "marker: not seen yet, using saved pose")
    mcol = (80, 220, 80) if "live" in mtxt else (0, 200, 255)
    h = img.shape[0]
    text(img, mtxt, (12, h - 70), 0.55, mcol)
    recent = joints.buffer[-10:]
    if len(recent) >= 5:
        move = max(max(r[k] for r in recent) - min(r[k] for r in recent) for k in recent[0])
        steady = move <= MAX_SPREAD
        text(img, f"steadiness: {move} counts over 1 s ({'OK, press SPACE' if steady else 'moving'})",
             (330, h - 70), 0.55, (80, 220, 80) if steady else (0, 140, 255))
    if joints.latest and joints.closed is not None and kind in ("point", "roll"):
        ok = joints.latest["gripper"] <= joints.closed + GRIP_TOLERANCE
        text(img, "gripper: closed" if ok else "gripper: OPEN, close it before capturing", (760, h - 70), 0.55,
             (80, 220, 80) if ok else (60, 60, 255))
    jtxt = joints.error or ("joints: " + "  ".join(f"{k[:6]} {v}" for k, v in joints.latest.items()) if joints.latest else "joints: waiting...")
    text(img, jtxt, (12, h - 44), 0.5, (80, 80, 255) if joints.error else (230, 230, 230))
    text(img, status_msg or f"captured: {len(done)} steps", (12, h - 16), 0.55, (0, 220, 255) if sampling else (230, 230, 230))
    return img


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pose-json", type=Path, default=ROOT / "configs/d435i_marker_pose.json")
    ap.add_argument("--marker-mm", type=float, default=96.0)
    ap.add_argument("--output", type=Path, default=SO101 / "diagnostics/reference_poses.jsonl")
    ap.add_argument("--check-output", type=Path, default=SO101 / "diagnostics/check_pose.jsonl")
    ap.add_argument("--no-arm", action="store_true", help="Camera overlay only, no motor reads")
    ap.add_argument("--snapshot", type=Path, help="Save one annotated frame and exit")
    ap.add_argument("--start", default="GRIP-CLOSED", help="Step id to start at")
    ap.add_argument("--max-spread", type=int, default=12,
                    help="Reject a capture if any joint moves more than this many counts (12 is about 1 degree)")
    a = ap.parse_args()
    global MAX_SPREAD
    MAX_SPREAD = a.max_spread

    marker = Marker(a.pose_json, a.marker_mm)
    joints = Joints(a.no_arm or a.snapshot is not None)
    step_i = next((i for i, s in enumerate(STEPS) if s[0] == a.start.upper()), 0)
    if a.output.exists():  # resuming: reuse the last closed-gripper reading
        for line in a.output.read_text().splitlines():
            rec = json.loads(line) if line.strip() else {}
            if rec.get("kind") == "gripper_closed":
                joints.closed = rec["raw"]["gripper"]
    done, history = set(), []
    shots = a.output.parent / "touch_captures"
    sampling_since, status_msg = None, ""
    window = "SO-101 touch guide"
    try:
        with capture(find_d435i_stream("RGB"), RGB_SIZE, "yuyv422", "bgr24") as stream:
            frames = 0
            while True:
                frame = np.ascontiguousarray(read_frame(stream, (*RGB_SIZE[::-1], 3), "uint8", "RGB"))
                frames += 1
                marker.update(frame)
                joints.poll()

                if sampling_since is not None and len(joints.buffer) >= 15:
                    rows = joints.buffer[-15:]
                    spread = {k: max(r[k] for r in rows) - min(r[k] for r in rows) for k in rows[0]}
                    sampling_since = None
                    sid, kind, p, lean, hint = STEPS[step_i]
                    worst = max(spread, key=spread.get)
                    gripper_now = int(np.median([r["gripper"] for r in rows]))
                    if kind in ("point", "roll") and joints.closed is None:
                        status_msg = "capture GRIP-CLOSED first (press B to go back)"
                        print(status_msg, flush=True)
                    elif kind in ("point", "roll") and gripper_now > joints.closed + GRIP_TOLERANCE:
                        status_msg = (f"REJECTED: gripper is open ({gripper_now}, closed is {joints.closed}). "
                                      "Close the jaws so the tips touch, then SPACE again.")
                        print(status_msg, flush=True)
                    elif spread[worst] > a.max_spread:
                        status_msg = (f"REJECTED: {worst} moved {spread[worst]} counts while sampling "
                                      f"(limit {a.max_spread}). Rest the tip on the table, hold still, SPACE again.")
                        print(status_msg, flush=True)
                    else:
                        raw = {k: int(np.median([r[k] for r in rows])) for k in rows[0]}
                        rec = {"kind": kind, "step": sid, "note": hint,
                               "timestamp_utc": datetime.now(timezone.utc).isoformat(), "raw": raw}
                        if p is not None and kind == "point":
                            rec["world_mm"] = list(map(float, p))
                        out = a.check_output if sid == "CHECK" else a.output
                        out.parent.mkdir(parents=True, exist_ok=True)
                        with open(out, "a") as f:
                            f.write(json.dumps(rec) + "\n")
                        shots.mkdir(parents=True, exist_ok=True)
                        cv2.imwrite(str(shots / f"{sid}_{rec['timestamp_utc'][:19].replace(':', '')}.jpg"), frame)
                        history.append((out, sid))
                        if kind == "gripper_closed":
                            joints.closed = raw["gripper"]
                        done.add(sid)
                        status_msg = f"saved {sid} to {out.name} (max movement {spread[worst]} counts)"
                        print(f"{status_msg}: {raw}", flush=True)
                        step_i = min(step_i + 1, len(STEPS) - 1)

                img = draw(frame, marker, step_i, done, joints, sampling_since is not None, status_msg)
                if a.snapshot is not None:
                    if frames >= 20:  # let exposure and marker tracking settle
                        a.snapshot.parent.mkdir(parents=True, exist_ok=True)
                        cv2.imwrite(str(a.snapshot), img)
                        print(f"Saved {a.snapshot}; marker {'seen' if marker.last_seen else 'NOT seen'}")
                        return
                    continue
                cv2.imshow(window, img)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                if key == ord("n"):
                    step_i, status_msg = min(step_i + 1, len(STEPS) - 1), ""
                elif key == ord("b"):
                    step_i, status_msg = max(step_i - 1, 0), ""
                elif key == ord("u") and history:
                    out, sid = history.pop()
                    lines = out.read_text().splitlines(keepends=True)
                    out.write_text("".join(lines[:-1]))
                    done.discard(sid)
                    step_i = next(i for i, s in enumerate(STEPS) if s[0] == sid)
                    status_msg = f"removed last capture ({sid})"
                elif key == ord(" "):
                    if joints.error or joints.latest is None:
                        status_msg = "no joint readings, cannot capture"
                        print(status_msg, joints.error or "", flush=True)
                    else:
                        joints.buffer.clear()
                        sampling_since = time.monotonic()
                        status_msg = "sampling... hold the arm still"
                        print(f"sampling {STEPS[step_i][0]}...", flush=True)
    finally:
        joints.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
