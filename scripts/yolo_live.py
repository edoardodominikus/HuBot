"""Live HuBot tile detection on the three real cameras (overhead D435i, left and right wrist).

Cameras only: this script never opens the serial bus and nothing moves. Run it through the GPU queue:
    tspgpu -L hubot-yolo-live bash jobs/yolo_live.sh                       # live window
    tspgpu -L hubot-yolo-snap bash jobs/yolo_live.sh --headless --shots 3  # save frames, no window

Keys: SPACE save raw and annotated frames   m  next model   a  class-agnostic NMS on/off
      + / -  confidence   i  input size 960 <-> 1280   q / Esc  quit
"""

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from capture_yolo_dataset import (  # noqa: E402
    ROOT,
    STALE_S,
    STAND_SETUP,
    blank,
    open_feeds,
)

WEIGHTS = ROOT / "projects/vision/weights"


def annotate(frame, result, conf):
    out, found = frame.copy(), []
    for box, c, k in zip(result.boxes.xyxy.tolist(), result.boxes.conf.tolist(), result.boxes.cls.tolist()):
        name = result.names[int(k)]
        found.append(dict(tile=name, confidence=round(c, 3), box=[round(v, 1) for v in box]))
        x1, y1, x2, y2 = map(int, box)
        colour = (0, 200, 0) if c >= 0.7 else (0, 165, 255)   # orange: unsure
        cv2.rectangle(out, (x1, y1), (x2, y2), colour, 2)
        label = f"{name} {c:.2f}"
        cv2.putText(out, label, (x1, max(14, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3)
        cv2.putText(out, label, (x1, max(14, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, colour, 1)
    return out, found


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cameras", default="overhead,left,right")
    ap.add_argument("--weights", nargs="+", default=["hubot_with_real3_1280.pt", "hubot_with_real3.pt"])
    ap.add_argument("--conf", type=float, default=0.4)
    ap.add_argument("--iou", type=float, default=0.7)
    ap.add_argument("--imgsz", type=int, default=1280, choices=[960, 1280])
    ap.add_argument("--minutes", type=float, default=10, help="close by itself after this, to free the GPU")
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--shots", type=int, default=3, help="headless: frames saved per camera and model")
    ap.add_argument("--out", type=Path, default=ROOT / "outputs/yolo_live")
    a = ap.parse_args()

    import torch
    from ultralytics import YOLO

    # A torch.device keeps the queue's CUDA_VISIBLE_DEVICES. Ultralytics overwrites it to "0" for device=0,
    # which puts the job on physical GPU 0 even when it reserved GPU 1.
    gpu = torch.device("cuda:0")

    models = [(Path(w).stem, YOLO(str(WEIGHTS / w))) for w in a.weights]
    out = a.out / datetime.now().strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    feeds = open_feeds([c.strip() for c in a.cameras.split(",")], json.loads(STAND_SETUP.read_text()))
    log = []

    def detect(model, frame):
        return model.predict(frame, imgsz=a.imgsz, conf=a.conf, iou=a.iou, agnostic_nms=agnostic,
                             max_det=300, device=gpu, verbose=False)[0]

    def save(tag, cam, name, frame, shown, found):
        cv2.imwrite(str(out / f"{tag}_{cam}_raw.png"), frame)
        cv2.imwrite(str(out / f"{tag}_{cam}_{name}.jpg"), shown)
        log.append(dict(shot=tag, camera=cam, model=name, conf=a.conf, imgsz=a.imgsz, agnostic=agnostic, tiles=found))
        (out / "detections.json").write_text(json.dumps(log, indent=1))

    agnostic, pick, shot = True, 0, 0
    try:
        if a.headless:
            time.sleep(4)   # auto exposure
            for shot in range(1, a.shots + 1):
                print(f"progress {shot}/{a.shots}", flush=True)
                for cam, feed in feeds.items():
                    try:
                        frame = feed.wait_newer(time.monotonic(), 8)
                    except TimeoutError as exc:
                        print(f"  {cam}: {exc}", flush=True)
                        continue
                    for name, model in models:
                        shown, found = annotate(frame, detect(model, frame), a.conf)
                        save(f"s{shot}", cam, name, frame, shown, found)
                        print(f"  {cam} {name}: {len(found)} tiles "
                              + " ".join(f"{f['tile']}:{f['confidence']:.2f}" for f in found), flush=True)
            print("saved", out, flush=True)
            return
        window = "HuBot tile detection (no motion)"
        cv2.namedWindow(window, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window, 1600, 900)
        start, last_print, fps = time.monotonic(), -1, 0.0
        total = max(1, int(np.ceil(a.minutes)))
        while time.monotonic() - start < a.minutes * 60:
            minute = int((time.monotonic() - start) // 60)
            if minute != last_print:
                last_print = minute
                print(f"progress {minute + 1}/{total}", flush=True)
            t0, name, model = time.monotonic(), *models[pick]
            tiles, views = [], {}
            for cam, feed in feeds.items():
                frame, t = feed.get()
                if frame is None or time.monotonic() - t > STALE_S:
                    tiles.append(cv2.resize(blank(f"{cam}: no frame {feed.error or ''}"), (960, 540)))
                    continue
                shown, found = annotate(frame, detect(model, frame), a.conf)
                views[cam] = (frame, shown, found)
                small = cv2.resize(shown, (960, 540))
                cv2.putText(small, f"{cam}: {len(found)} tiles", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
                tiles.append(small)
            info = np.zeros((540, 960, 3), np.uint8)
            fps = 0.9 * fps + 0.1 / max(time.monotonic() - t0, 1e-3)
            left = a.minutes - (time.monotonic() - start) / 60
            for i, s in enumerate([f"model {name}  (m to switch)", f"conf {a.conf:.2f}  (+ / -)", f"size {a.imgsz}  (i)",
                                   f"agnostic NMS {agnostic}  (a)", f"{fps:.0f} rounds of cameras per second",
                                   f"closes in {left:.1f} min", f"SPACE saves ({shot} saved)", "q quits",
                                   "green: conf at least 0.70, orange: below"]):
                cv2.putText(info, s, (20, 50 + 50 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 1)
            tiles = (tiles + [info] * 4)[:4] if len(tiles) < 4 else tiles[:4]
            cv2.imshow(window, np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])]))
            k = cv2.waitKey(1) & 0xFF
            if k in (27, ord("q")):
                break
            if k == ord(" "):
                shot += 1
                for cam, (frame, shown, found) in views.items():
                    save(f"s{shot}", cam, name, frame, shown, found)
                print(f"saved shot {shot} in {out}", flush=True)
            elif k in (ord("+"), ord("=")):
                a.conf = min(0.95, a.conf + 0.05)
            elif k in (ord("-"), ord("_")):
                a.conf = max(0.05, a.conf - 0.05)
            elif k == ord("i"):
                a.imgsz = 960 if a.imgsz == 1280 else 1280
            elif k == ord("a"):
                agnostic = not agnostic
            elif k == ord("m"):
                pick = (pick + 1) % len(models)
    finally:
        for f in feeds.values():
            f.stop()
        for f in feeds.values():
            f.thread.join(timeout=3)
        cv2.destroyAllWindows() if not a.headless else None


if __name__ == "__main__":
    main()
