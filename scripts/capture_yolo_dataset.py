"""Take real photos of the mahjong table for a YOLO dataset.

Opens the overhead D435i RGB stream (and optionally the two wrist cameras), shows a
live preview and saves a shot from every selected camera when you press SPACE.
Nothing moves: the arms are not powered or commanded by this script.

Set the table from outputs/yolo_table_layout/layout_ring.png (or layout.png for the
sim layout), then work in "scenes": one table arrangement per scene, a few shots
each, then rearrange and press N for the next scene.

Keys (preview window focused):
    SPACE  save one shot from every selected camera
    N      next scene (prints a suggestion for what to change)
    U      undo the last shot (deletes its files)
    Q/ESC  quit

    PYTHONPATH=src:. .venv/bin/python scripts/capture_yolo_dataset.py
    ... --cameras overhead,left,right --session evening_lamp

Output: <out>/<session>/images/<camera>/<session>_s###_k##_<camera>.jpg plus
manifest.jsonl (one line per image). Images are unlabelled. Label them afterwards
(for example in CVAT or Label Studio, YOLO export) before training.
"""

import argparse
import json
import random
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from camera_feeds import Feed, overhead_feed  # noqa: E402
from wrist_intrinsics import SIZE as WRIST_SIZE  # noqa: E402
from wrist_intrinsics import wrist_stream  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
STAND_SETUP = ROOT / "configs/stand_setup.json"
PANE_W = 640
STALE_S = 1.0

# Shown when a new scene starts, so the dataset covers more than one arrangement.
SUGGESTIONS = [
    "Shuffle which faces are where (hands, discards and the top layer of the wall).",
    "Change how many wall stacks are already drawn (move the gap, 5 to 20 stacks).",
    "Put the discards in a loose pile in the middle instead of rows.",
    "Turn a few face up tiles 5 to 30 degrees, like real careless discards.",
    "Change the light (room light only, desk lamp, window side) or close the curtain.",
    "Leave a hand or a sleeve partly in view near an edge.",
    "Add an exposed meld (3 tiles face up) in front of one opponent hand.",
    "Push the walls a little off square, as players do mid game.",
    "Use only half the tiles, spread face up anywhere on the table.",
    "Move the tripod head a few degrees left or right, then put it back next scene.",
]


def wrist_feed_at(name, device):
    return Feed(name, lambda: wrist_stream(device), (WRIST_SIZE[1], WRIST_SIZE[0], 3))


def open_feeds(cameras, setup):
    feeds = {}
    for cam in cameras:
        if cam == "overhead":
            feeds[cam] = overhead_feed()
        elif cam in ("left", "right"):
            # Both wrist cameras report the same name and serial, only the USB port tells them apart.
            feeds[cam] = wrist_feed_at(cam, setup[f"{cam}_wrist_camera"])
        else:
            raise SystemExit(f"Unknown camera {cam!r} (use overhead, left, right)")
    return feeds


def sharpness(img):
    return float(cv2.Laplacian(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())


def pane(img, label, warn):
    h, w = img.shape[:2]
    small = cv2.resize(img, (PANE_W, int(h * PANE_W / w)))
    color = (0, 0, 255) if warn else (0, 220, 0)
    cv2.putText(small, label, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
    cv2.putText(small, label, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    return small


def blank(text):
    img = np.zeros((360, PANE_W, 3), np.uint8)
    cv2.putText(img, text[:60], (10, 180), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 1)
    return img


def stack_panes(panes):
    h = max(p.shape[0] for p in panes)
    padded = [cv2.copyMakeBorder(p, 0, h - p.shape[0], 0, 0, cv2.BORDER_CONSTANT) for p in panes]
    return np.hstack(padded)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cameras", default="overhead", help="comma list of overhead,left,right")
    ap.add_argument("--out", type=Path, default=ROOT / "outputs/yolo_dataset/raw")
    ap.add_argument("--session", default=datetime.now().strftime("%Y%m%d-%H%M%S"),
                    help="name for this sitting, e.g. the lighting (default: date and time)")
    ap.add_argument("--layout", default="ring", choices=["ring", "sim", "free"],
                    help="which table plan you set up (stored in the manifest)")
    ap.add_argument("--scene", type=int, default=1, help="first scene number (to continue a session)")
    ap.add_argument("--min-sharpness", type=float, default=30.0,
                    help="Laplacian variance below this is flagged as blurry")
    ap.add_argument("--quality", type=int, default=95, help="JPEG quality")
    args = ap.parse_args()

    cameras = [c.strip() for c in args.cameras.split(",") if c.strip()]
    setup = json.loads(STAND_SETUP.read_text())
    session_dir = args.out / args.session
    for cam in cameras:
        (session_dir / "images" / cam).mkdir(parents=True, exist_ok=True)
    manifest = session_dir / "manifest.jsonl"
    shots = [json.loads(line) for line in manifest.open()] if manifest.exists() else []
    scene = args.scene
    shot_in_scene = sum(1 for s in shots if s["scene"] == scene and s["camera"] == cameras[0])
    rng = random.Random()
    history = []  # list of lists of manifest rows, for undo

    feeds = open_feeds(cameras, setup)
    print(f"Saving to {session_dir}")
    print("SPACE save | N next scene | U undo | Q quit")
    print(f"Scene {scene}: set the table as in the layout plan.")
    window = "YOLO dataset capture"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    message, message_until = "", 0.0
    try:
        while True:
            panes, now = [], time.monotonic()
            for cam, feed in feeds.items():
                frame, t = feed.get()
                if frame is None or now - t > STALE_S:
                    panes.append(blank(f"{cam}: no frame {feed.error or ''}"))
                    continue
                s = sharpness(frame)
                panes.append(pane(frame, f"{cam}  sharp {s:.0f}", s < args.min_sharpness))
            view = stack_panes(panes)
            status = (f"session {args.session} | scene {scene} | shots this scene {shot_in_scene}"
                      f" | total {len(shots) // max(len(cameras), 1)}")
            bar = np.zeros((60, view.shape[1], 3), np.uint8)
            cv2.putText(bar, status, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            if now < message_until:
                cv2.putText(bar, message, (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1)
            cv2.imshow(window, np.vstack([view, bar]))
            key = cv2.waitKey(30) & 0xFF

            if key in (ord("q"), 27):
                break
            if key == ord(" "):
                stamp = time.monotonic()
                rows, failed = [], None
                frames = {}
                for cam, feed in feeds.items():
                    try:
                        frames[cam] = feed.wait_newer(stamp, timeout=2.0)
                    except TimeoutError as exc:
                        failed = str(exc)
                        break
                if failed:
                    message, message_until = f"NOT saved: {failed}", time.monotonic() + 4
                    print(message)
                    continue
                shot_in_scene += 1
                blurry = []
                for cam, img in frames.items():
                    name = f"{args.session}_s{scene:03d}_k{shot_in_scene:02d}_{cam}.jpg"
                    path = session_dir / "images" / cam / name
                    cv2.imwrite(str(path), img, [cv2.IMWRITE_JPEG_QUALITY, args.quality])
                    s = sharpness(img)
                    if s < args.min_sharpness:
                        blurry.append(cam)
                    rows.append({
                        "file": str(path.relative_to(session_dir)), "camera": cam,
                        "session": args.session, "scene": scene, "shot": shot_in_scene,
                        "layout": args.layout, "width": img.shape[1], "height": img.shape[0],
                        "sharpness": round(s, 1), "blurry": s < args.min_sharpness,
                        "time": datetime.now().isoformat(timespec="seconds"),
                    })
                with manifest.open("a") as f:
                    for r in rows:
                        f.write(json.dumps(r) + "\n")
                shots += rows
                history.append(rows)
                message = f"saved scene {scene} shot {shot_in_scene}"
                if blurry:
                    message += f"  BLURRY: {', '.join(blurry)} (U to undo)"
                message_until = time.monotonic() + 3
                print(message)
            elif key == ord("n"):
                scene += 1
                shot_in_scene = 0
                tip = rng.choice(SUGGESTIONS)
                message, message_until = f"scene {scene}: {tip}", time.monotonic() + 8
                print(f"\nScene {scene}. Suggestion: {tip}")
            elif key == ord("u"):
                if not history:
                    message, message_until = "nothing to undo", time.monotonic() + 2
                    continue
                rows = history.pop()
                for r in rows:
                    (session_dir / r["file"]).unlink(missing_ok=True)
                files = {r["file"] for r in rows}
                shots = [s for s in shots if s["file"] not in files]
                manifest.write_text("".join(json.dumps(s) + "\n" for s in shots))
                if rows[0]["scene"] == scene:
                    shot_in_scene -= 1
                message, message_until = f"undid scene {rows[0]['scene']} shot {rows[0]['shot']}", time.monotonic() + 3
                print(message)
    finally:
        for feed in feeds.values():
            feed.stop()
        cv2.destroyAllWindows()
        per_cam = {c: sum(1 for s in shots if s["camera"] == c) for c in cameras}
        print(f"Done. Images per camera: {per_cam}. Manifest: {manifest}")


if __name__ == "__main__":
    main()
