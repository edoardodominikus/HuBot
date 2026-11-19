"""Live view of the overhead and wrist cameras, with tile detection.

    .venv/bin/python scripts/camera_view.py            # cameras only
    .venv/bin/python scripts/camera_view.py --joints   # also read the arm (torque must be off)

Left: overhead camera with detected tiles (red boxes, world mm) and, with
--joints, the jaw tip predicted by the joint map (magenta). Middle: wrist
camera; with --joints, the spot under the jaw tips at tile height (magenta) and
tiles found in the wrist view (green). Right: top-down table view.
Keys: s = save snapshot to outputs/camera_view/, q = quit.
It never moves the arm; --joints uses the read-only joint stream, which refuses
to run while torque is on (e.g. while grasp_tile.py or move_pose.py runs).
"""

import os
import argparse
import json
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from camera_feeds import overhead_feed, wrist_feed  # noqa: E402
from detect_tile import TableView, detect, draw  # noqa: E402

WS = Path(os.environ.get("SO101_HARDWARE", ROOT / "hardware"))
PANEL = (640, 360)


def text(img, s, org, scale=0.55, col=(0, 220, 255), thick=1):
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, col, thick, cv2.LINE_AA)


BIG = dict(scale=1.0, thick=2)  # for labels drawn on full-resolution frames that are shown at half size


class Joints:
    """Read-only joint stream from the so101 workspace (torque must be off)."""

    def __init__(self):
        self.latest, self.error = None, None
        self.proc = subprocess.Popen(["./scripts/run.sh", "python", "scripts/joint_stream.py"], cwd=WS,
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        for line in self.proc.stdout:
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "raw" in msg:
                self.latest = msg["raw"]
        self.error = (self.proc.stderr.read() or "joint stream ended").strip().splitlines()[-1]

    def close(self):
        try:
            self.proc.stdin.close()
            self.proc.wait(timeout=3)
        except Exception:
            self.proc.kill()


def overlay_overhead(frame, view, tiles, tip_mm=None):
    out = frame.copy()
    for k, t in enumerate(tiles):
        box_w = [TableView.to_world(u, v) for u, v in t["box_view"]]
        pts = np.int32([view.project(w) for w in box_w])
        cv2.polylines(out, [pts], True, (0, 0, 255), 2)
        text(out, f"#{k} ({t['x_mm']:.0f},{t['y_mm']:.0f}) {t['yaw_deg']:+.0f}deg", tuple(pts[0] + [6, -8]), **BIG)
    if tip_mm is not None:
        p = tuple(int(v) for v in view.project(tip_mm))
        cv2.drawMarker(out, p, (255, 0, 255), cv2.MARKER_CROSS, 22, 2)
        text(out, f"jaw tip (map) {tip_mm[0]:.0f},{tip_mm[1]:.0f},{tip_mm[2]:.0f}", (p[0] + 12, p[1] + 4), col=(255, 0, 255), **BIG)
    return out


def overlay_wrist(frame, model, q, tiles_w=None):
    out = frame.copy()
    if model is None or q is None:
        return out
    tip = model.tip(q)
    p = model.project(q, [tip[0], tip[1], 0.015])[0]
    cv2.drawMarker(out, tuple(int(v) for v in p), (255, 0, 255), cv2.MARKER_CROSS, 30, 3)
    text(out, "under jaw tips", (int(p[0]) + 16, int(p[1])), col=(255, 0, 255), **BIG)
    for t in tiles_w or []:
        c = model.project(q, [t["x_mm"] / 1000, t["y_mm"] / 1000, 0.015])[0]
        cv2.circle(out, tuple(int(v) for v in c), 12, (0, 255, 0), 2)
        d = np.hypot(t["x_mm"] - tip[0] * 1000, t["y_mm"] - tip[1] * 1000)
        text(out, f"tile {d:.0f} mm from jaw centre", (int(c[0]) + 16, int(c[1]) + 30), col=(0, 255, 0), **BIG)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--joints", action="store_true", help="Read joint positions (read-only) for overlays")
    ap.add_argument("--no-detect", action="store_true")
    a = ap.parse_args()
    view = TableView()
    feeds = [overhead_feed(), wrist_feed()]
    model = joints = None
    if a.joints:
        from real_arm_model import RealArmModel, detect_tile_wrist
        model = RealArmModel()
        joints = Joints()
    out_dir = ROOT / "outputs/camera_view"
    last_detect, tiles, top = 0.0, [], np.zeros((550, 550, 3), np.uint8)
    try:
        while True:
            (ov, _), (wr, _) = feeds[0].get(), feeds[1].get()
            q = None
            if joints is not None and joints.latest:
                q = model.q(joints.latest)
            if ov is not None and not a.no_detect and time.monotonic() - last_detect > 0.5:
                top = view.warp(ov)
                tiles, _ = detect(top)
                last_detect = time.monotonic()
            left = np.zeros((720, 1280, 3), np.uint8) if ov is None else overlay_overhead(
                ov, view, tiles, None if q is None else model.tip(q) * 1000)
            tiles_w = None
            if wr is not None and q is not None:
                try:
                    tiles_w, _, _ = detect_tile_wrist(model, wr, q)
                except Exception:
                    tiles_w = None
            mid = np.zeros((720, 1280, 3), np.uint8) if wr is None else overlay_wrist(wr, model, q, tiles_w)
            panels = [cv2.resize(left, PANEL), cv2.resize(mid, PANEL), cv2.resize(draw(top, tiles), (PANEL[1], PANEL[1]))]
            for img, f in zip(panels, feeds):
                if f.error:
                    text(img, f.error[:70], (10, 340), col=(0, 0, 255))
            text(panels[0], "overhead", (10, 22))
            text(panels[1], "wrist", (10, 22))
            text(panels[2], "top-down (1 mm/px)", (10, 22))
            if joints is not None:
                msg = f"joints: {joints.latest}" if joints.latest else f"joints: {joints.error or 'waiting'}"
                text(panels[1], msg[:80], (10, 345), 0.4)
            canvas = np.hstack(panels)
            cv2.imshow("MahjongBot cameras (s = snapshot, q = quit)", canvas)
            key = cv2.waitKey(30) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("s"):
                out_dir.mkdir(parents=True, exist_ok=True)
                stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
                cv2.imwrite(str(out_dir / f"{stamp}_view.png"), canvas)
                if ov is not None:
                    cv2.imwrite(str(out_dir / f"{stamp}_overhead.png"), ov)
                if wr is not None:
                    cv2.imwrite(str(out_dir / f"{stamp}_wrist.png"), wr)
                print(f"saved {out_dir}/{stamp}_*.png  joints={joints.latest if joints else None}")
    finally:
        for f in feeds:
            f.stop()
        if joints is not None:
            joints.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
