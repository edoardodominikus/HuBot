"""Collect wrist-camera views of the table ArUco marker with joint readings.

Torque stays off; move the arm by hand. Whenever the wrist camera sees ArUco ID 0
completely, the arm has been still for a moment and the pose differs enough
from earlier captures, the encoder readings and the four marker corners are
saved. Aim for 30+ captures covering many different arm shapes and wrist rolls.

Keys: U undo last   Q / Esc quit
"""

import argparse
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from d435i_preview import read_frame  # noqa: E402
from touch_guide import SO101, Joints  # noqa: E402
from wrist_intrinsics import SIZE, find_wrist_camera, wrist_stream  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
ARM = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")


def marker_corners(detector, frame):
    """Recover ID 0 against printed grid lines, refining only on original pixels."""
    corners, ids, _ = detector.detectMarkers(frame)
    if ids is not None and np.any(ids == 0):
        return corners, ids
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    mask = cv2.threshold(gray, 70, 255, cv2.THRESH_BINARY)[1]
    corners, ids, _ = detector.detectMarkers(mask)
    if ids is not None and np.count_nonzero(ids == 0) == 1:
        pts = corners[int(np.flatnonzero(ids.ravel() == 0)[0])].reshape(4, 2)
        cv2.cornerSubPix(gray, pts, (4, 4), (-1, -1),
                         (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
    return corners, ids


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", choices=("left", "right"), default="left",
                    help="which arm (right: its wrist camera, lens file and its own output file)")
    ap.add_argument("--device", help="wrist camera (default for --arm right: configs/stand_setup.json right_wrist_camera)")
    ap.add_argument("--intrinsics", type=Path)
    ap.add_argument("--marker-mm", type=float, default=96.0)
    ap.add_argument("--output", type=Path)
    ap.add_argument("--target", type=int, default=40)
    ap.add_argument("--min-change", type=int, default=90, help="Counts (about 8 deg) some joint must differ from every earlier capture")
    ap.add_argument("--no-arm", action="store_true")
    ap.add_argument("--snapshot", type=Path)
    a = ap.parse_args()
    suffix = "" if a.arm == "left" else f"-{a.arm}"
    a.intrinsics = a.intrinsics or ROOT / f"configs/wrist_camera{'' if a.arm == 'left' else '_' + a.arm}.json"
    a.output = a.output or SO101 / f"diagnostics/wrist_marker_poses{suffix}.jsonl"
    if not a.device:  # both wrist cameras report the same name and serial: never pick one by name
        a.device = json.loads((ROOT / "configs/stand_setup.json").read_text())[f"{a.arm}_wrist_camera"]
    print(f"Arm: {a.arm}  camera: {a.device or 'auto'}  lens: {a.intrinsics.name}  output: {a.output}", flush=True)

    cal = json.loads(a.intrinsics.read_text())
    K = np.array(cal["camera_matrix"])
    dist = np.array(cal["distortion_coefficients"])
    h = a.marker_mm / 2000
    square = np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]])
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    detector = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50), params)

    offline = a.no_arm or a.snapshot is not None
    cal_path = SO101 / f"configs/calibration/so101_{a.arm}.json"
    cal_hash = None if offline else hashlib.sha256(cal_path.read_bytes()).hexdigest()
    saved = []
    if a.output.exists():
        saved = [json.loads(line) for line in a.output.read_text().splitlines() if line.strip()]
    if not offline and any(r.get("calibration_sha256") != cal_hash or r.get("arm") != a.arm
                           or r.get("device") != a.device for r in saved):
        raise SystemExit("Use a new output file for this calibration and wrist camera")
    joints = Joints(offline, arm=a.arm)
    shots = a.output.parent / f"wrist_captures{suffix}"
    msg = f"{len(saved)} captures already in {a.output.name}" if saved else ""
    frames = 0
    try:
        with wrist_stream(a.device or find_wrist_camera()) as stream:
            while True:
                frame = np.ascontiguousarray(read_frame(stream, (SIZE[1], SIZE[0], 3), "uint8", "wrist"))
                frames += 1
                joints.poll()
                img = frame.copy()
                corners, ids = marker_corners(detector, frame)
                pts = None
                if ids is not None and np.count_nonzero(ids == 0) == 1:
                    pts = corners[int(np.flatnonzero(ids.ravel() == 0)[0])].reshape(4, 2)
                    inside = np.all((pts > 15) & (pts < np.array(SIZE) - 15))
                    side = np.linalg.norm(pts[0] - pts[1])
                    if not inside or side < 50:
                        pts = None
                ready = False
                reason = "marker not fully visible"
                if pts is not None:
                    ok, rvec, tvec = cv2.solvePnP(square, pts, K, dist, flags=cv2.SOLVEPNP_IPPE_SQUARE)
                    proj = cv2.projectPoints(square, rvec, tvec, K, dist)[0].reshape(4, 2)
                    reproj = float(np.sqrt(np.mean(np.sum((proj - pts) ** 2, axis=1))))
                    cv2.polylines(img, [pts.astype(np.int32)], True, (0, 255, 0), 3, cv2.LINE_AA)
                    cv2.drawFrameAxes(img, K, dist, rvec, tvec, 0.05, 3)
                    recent = joints.buffer[-6:]
                    if joints.error or len(recent) < 6:
                        reason = joints.error or "waiting for joints"
                    else:
                        spread = max(max(r[k] for r in recent) - min(r[k] for r in recent) for k in ARM)
                        cur = np.array([joints.latest[k] for k in ARM])
                        nearest = min((np.abs(cur - np.array([s["raw"][k] for k in ARM])).max() for s in saved), default=1e9)
                        if spread > 5:
                            reason = f"hold still ({spread} counts)"
                        elif nearest < a.min_change:
                            reason = f"too similar to an earlier capture ({int(nearest)} < {a.min_change} counts): change the arm shape"
                        else:
                            ready, reason = True, "capturing"
                key = (cv2.waitKey(1) & 0xFF) if a.snapshot is None else 255
                if joints.latest and time.monotonic() - joints.latest_t > 0.25:
                    reason, ready = "stale joint feedback", False
                    joints.buffer.clear()
                if pts is not None and not joints.error and joints.latest and ready:
                    if hashlib.sha256(cal_path.read_bytes()).hexdigest() != cal_hash:
                        raise RuntimeError("Calibration changed during capture")
                    raw = {k: int(np.median([r[k] for r in joints.buffer[-6:]])) for k in joints.latest}
                    stamp = datetime.now(timezone.utc).isoformat()
                    rec = {"arm": a.arm, "device": a.device, "calibration_sha256": cal_hash, "kind": "wrist_marker", "timestamp_utc": stamp, "raw": raw,
                           "corners_px": pts.tolist(), "marker_mm": a.marker_mm,
                           "rvec": rvec.ravel().tolist(), "tvec_m": tvec.ravel().tolist(), "reproj_px": reproj}
                    a.output.parent.mkdir(parents=True, exist_ok=True)
                    with open(a.output, "a") as f:
                        f.write(json.dumps(rec) + "\n")
                    shots.mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(shots / f"{len(saved):03d}_{stamp[11:19].replace(':', '')}.jpg"), frame)
                    saved.append(rec)
                    msg = f"saved capture {len(saved)}: distance {np.linalg.norm(tvec) * 100:.0f} cm"
                    print(msg, raw, flush=True)
                elif key == ord("u") and saved:
                    saved.pop()
                    a.output.write_text("".join(json.dumps(r) + "\n" for r in saved))
                    msg = f"removed last capture, {len(saved)} left"

                # Per-joint coverage bars: how much of each joint's range has been visited.
                cv2.rectangle(img, (0, 0), (SIZE[0], 70), (25, 25, 25), -1)
                cv2.putText(img, f"captures {len(saved)}/{a.target}   {reason}", (12, 28),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.75, (80, 220, 80) if ready else (0, 200, 255), 2, cv2.LINE_AA)
                cv2.putText(img, msg or "keep the whole marker in view; vary height, tilt, side and wrist roll",
                            (12, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
                for j, k in enumerate(ARM):
                    y = SIZE[1] - 20 - 22 * (len(ARM) - 1 - j)
                    cv2.rectangle(img, (12, y - 14), (12 + 300, y + 2), (40, 40, 40), -1)
                    for s in saved:
                        x = 12 + int(300 * s["raw"][k] / 4095)
                        cv2.line(img, (x, y - 14), (x, y + 2), (80, 220, 80), 2)
                    if joints.latest:
                        x = 12 + int(300 * joints.latest[k] / 4095)
                        cv2.line(img, (x, y - 16), (x, y + 4), (0, 200, 255), 2)
                    cv2.putText(img, k, (320, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

                if a.snapshot is not None:
                    if frames >= 15:
                        a.snapshot.parent.mkdir(parents=True, exist_ok=True)
                        cv2.imwrite(str(a.snapshot), img)
                        print(f"Saved {a.snapshot}; marker {'seen' if pts is not None else 'not seen'}")
                        return
                    continue
                cv2.imshow("Wrist marker capture", img)
                if key in (ord("q"), 27):
                    break
    finally:
        joints.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
