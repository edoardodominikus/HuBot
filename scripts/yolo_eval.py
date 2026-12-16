"""Real-camera test of the HuBot tile detector (overhead D435i). Cameras only, nothing moves.

Truth comes from a random plan the operator copies with real tiles, never from the model:
14 distinct faces per scene (2 rows of 7), so 3 scenes cover all 42 faces once. One session is one lighting
condition: 4 orientations x 3 scenes = 168 tiles, plus 3 scenes with no readable face (negatives).

    .venv/bin/python scripts/yolo_eval.py capture --session roomlight --seed 1
    tspgpu -L hubot-yolo-eval bash jobs/yolo_eval.sh outputs/yolo_eval/roomlight [more sessions]

Capture: copy the layout on the left, clear every other tile away, then click the centres of the four corner
tiles in the live view: top left, top right, bottom right, bottom left.
Keys: SPACE save the scene   c clear clicks   s skip   b back one scene   q / Esc quit (run again to resume)
"""

import argparse
import json
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
ROOT = Path(__file__).resolve().parents[1]
VISION = ROOT / "projects/vision"
ROWS, COLS = 2, 7
TURNS = {"upright": 0, "left": 90, "upside_down": 180, "right": 270}   # degrees anticlockwise in the image
NEGATIVES = ["empty table", "14 tiles face down", "empty table with your hand over it"]
CONFS = (0.25, 0.4, 0.6)
PRIMARY = ("hubot_with_real", 0.4)       # fixed before any test data exists


def make_plan(seed, names):
    rng = np.random.default_rng(seed)
    scenes = []
    for turn in TURNS:
        faces = rng.permutation(names).tolist()
        scenes += [dict(kind="tiles", turn=turn, faces=faces[i:i + ROWS * COLS])
                   for i in range(0, len(faces), ROWS * COLS)]
    scenes = [scenes[i] for i in rng.permutation(len(scenes))]
    scenes += [dict(kind="negative", turn=None, faces=[], note=n) for n in NEGATIVES]
    return [dict(id=i + 1, **s) for i, s in enumerate(scenes)]


def slot_centres(corners):
    """Pixel centres of all slots (row by row) from the clicked TL, TR, BR, BL tile centres."""
    src = np.float32([[0, 0], [COLS - 1, 0], [COLS - 1, ROWS - 1], [0, ROWS - 1]])
    H = cv2.getPerspectiveTransform(src, np.float32(corners))
    grid = np.float32([[[c, r] for r in range(ROWS) for c in range(COLS)]])
    return cv2.perspectiveTransform(grid, H)[0]


def score_scene(scene, detections):
    """Per-slot outcome. A detection belongs to the nearest slot within half the closest slot spacing."""
    if scene["kind"] == "negative":
        return [], len(detections)
    centres = slot_centres(scene["corners"])
    gaps = np.linalg.norm(centres[:, None] - centres[None], axis=2) + np.eye(len(centres)) * 1e9
    best, extra = {}, 0
    for d in sorted(detections, key=lambda d: -d["confidence"]):
        x1, y1, x2, y2 = d["box"]
        dist = np.linalg.norm(centres - [(x1 + x2) / 2, (y1 + y2) / 2], axis=1)
        i = int(dist.argmin())
        if dist[i] > gaps[i].min() / 2 or i in best:
            extra += 1                    # away from every tile, or a second box on one tile
        else:
            best[i] = d
    out = []
    for i, face in enumerate(scene["faces"]):
        d = best.get(i)
        status = "missed" if d is None else "correct" if d["tile"] == face else "wrong"
        out.append(dict(scene=scene["id"], slot=i, face=face, turn=scene["turn"], status=status,
                        read=d["tile"] if d else None, confidence=d["confidence"] if d else None))
    return out, extra


def wilson(k, n, z=1.96):
    if n == 0:
        return [0.0, 1.0]
    p, den = k / n, 1 + z * z / n
    mid, half = (p + z * z / (2 * n)) / den, z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [round(float(max(0, mid - half)), 4), round(float(min(1, mid + half)), 4)]


def rate(rows):
    k = sum(r["status"] == "correct" for r in rows)
    return dict(correct=k, total=len(rows), rate=round(k / max(len(rows), 1), 4), wilson95=wilson(k, len(rows)))


def scene_bootstrap(rows, n=2000):
    """95 % interval resampling whole scenes, because tiles in one photo are not independent."""
    by = defaultdict(list)
    for r in rows:
        by[(r.get("session"), r["scene"])].append(r["status"] == "correct")
    groups, rng = list(by.values()), np.random.default_rng(0)
    means = [np.mean(np.concatenate([groups[i] for i in rng.integers(len(groups), size=len(groups))])) for _ in range(n)]
    return [round(float(v), 4) for v in np.percentile(means, [2.5, 97.5])]


def summarise(rows, extra_tiles, extra_negative, scenes_negative):
    group = lambda key: {k: rate([r for r in rows if key(r) == k]) for k in sorted({key(r) for r in rows})}
    return dict(overall=rate(rows), scene_bootstrap95=scene_bootstrap(rows) if rows else None,
                wrong=sum(r["status"] == "wrong" for r in rows), missed=sum(r["status"] == "missed" for r in rows),
                extra_boxes_on_tile_scenes=extra_tiles, boxes_on_negative_scenes=extra_negative,
                negative_scenes=scenes_negative, by_orientation=group(lambda r: r["turn"]),
                by_suit=group(lambda r: r["face"][1]), by_session=group(lambda r: r["session"]),
                confusions=Counter(f"{r['face']} read as {r['read']}" for r in rows if r["status"] == "wrong").most_common(),
                missed_faces=Counter(r["face"] for r in rows if r["status"] == "missed").most_common())


def layout_image(scene, w=640):
    img = np.full((720, w, 3), 60, np.uint8)
    title = f"scene {scene['id']}: " + (scene["turn"] if scene["kind"] == "tiles" else "NEGATIVE")
    cv2.putText(img, title, (15, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
    if scene["kind"] == "negative":
        cv2.putText(img, scene["note"], (15, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 220, 255), 2)
        return img
    for i, face in enumerate(scene["faces"]):
        pic = cv2.resize(cv2.imread(str(VISION / f"tiles_raw/{face}.png")), (58, 80))
        for _ in range(TURNS[scene["turn"]] // 90):
            pic = cv2.rotate(pic, cv2.ROTATE_90_COUNTERCLOCKWISE)
        cx, cy = 50 + (i % COLS) * 90, 150 + (i // COLS) * 150
        h, ww = pic.shape[:2]
        img[cy - h // 2:cy - h // 2 + h, cx - ww // 2:cx - ww // 2 + ww] = pic
        cv2.putText(img, face, (cx - 14, cy + 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 220, 255), 2)
    for k, s in enumerate(["as the camera sees it (robot side at the bottom)", "leave at least 10 mm between tiles",
                           "remove every other tile from view", "click tile centres: TL, TR, BR, BL"]):
        cv2.putText(img, s, (15, 440 + 35 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 1)
    return img


def capture(a):
    from camera_feeds import overhead_feed

    out = a.out / a.session
    out.mkdir(parents=True, exist_ok=True)
    path = out / "plan.json"
    if path.exists():
        data = json.loads(path.read_text())
        print("resuming", path, "(its saved plan and seed are used)")
    else:
        data = dict(session=a.session, seed=a.seed, camera="overhead", scenes=make_plan(
            a.seed, sorted(json.loads((VISION / "classes.json").read_text(encoding="utf-8")))))
        path.write_text(json.dumps(data, indent=1))
    scenes = data["scenes"]
    i = next((k for k, s in enumerate(scenes) if "image" not in s), len(scenes))
    clicks, message, feed = [], "", overhead_feed()

    def on_mouse(event, x, y, flags, _):
        if event == cv2.EVENT_LBUTTONDOWN and x >= 640 and y < 720 and len(clicks) < 4:
            clicks.append([x - 640, y])

    win = "YOLO evaluation capture (no motion, no predictions)"
    cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(win, on_mouse)
    try:
        while i < len(scenes):
            scene = scenes[i]
            frame, t = feed.get()
            fresh = frame is not None and time.monotonic() - t < 1.0
            live = frame.copy() if fresh else np.zeros((720, 1280, 3), np.uint8)
            if not fresh:
                cv2.putText(live, f"no frame {feed.error or ''}"[:90], (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            for p in clicks:
                cv2.circle(live, tuple(p), 5, (0, 0, 255), 2)
            if len(clicks) == 4:
                for k, c in enumerate(slot_centres(clicks)):
                    cv2.putText(live, scene["faces"][k], (int(c[0]) - 12, int(c[1]) + 5),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 255), 2)
            plan = layout_image(scene)
            done = sum("image" in s for s in scenes)
            for k, s in enumerate([f"{data['session']}: {done}/{len(scenes)} saved", message,
                                   "SPACE save  c clear  s skip  b back  q quit"]):
                cv2.putText(plan, s, (15, 620 + 35 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 1)
            cv2.imshow(win, np.hstack([plan, live]))
            k = cv2.waitKey(30) & 0xFF
            if k in (27, ord("q")):
                break
            if k == ord("c"):
                clicks.clear()
            elif k in (ord("s"), ord("b")):
                i = min(i + 1, len(scenes) - 1) if k == ord("s") else max(i - 1, 0)
                clicks.clear()
            elif k == ord(" "):
                if scene["kind"] == "tiles" and len(clicks) != 4:
                    message = "click the 4 corner tiles first"
                    continue
                if not fresh:
                    message = "NOT saved: no camera frame"
                    continue
                name = f"scene_{scene['id']:02d}.png"
                cv2.imwrite(str(out / name), frame)
                scene.update(image=name, time=datetime.now().isoformat(timespec="seconds"))
                if scene["kind"] == "tiles":
                    scene["corners"] = [list(p) for p in clicks]
                path.write_text(json.dumps(data, indent=1))
                clicks.clear()
                message = f"saved scene {scene['id']}"
                i += 1
    finally:
        feed.stop()
        feed.thread.join(timeout=3)
        cv2.destroyAllWindows()
    print(f"{sum('image' in s for s in scenes)}/{len(scenes)} scenes saved in {out}")


def score(a):
    import torch
    from ultralytics import YOLO

    # A torch.device keeps the queue's CUDA_VISIBLE_DEVICES. Ultralytics overwrites it to "0" for device=0,
    # which puts the job on physical GPU 0 even when it reserved GPU 1.
    gpu = torch.device("cuda:0")

    data = []
    for d in a.sessions:
        plan = json.loads((d / "plan.json").read_text())
        data += [(d, dict(s, session=plan["session"])) for s in plan["scenes"] if "image" in s]
        missing = sum("image" not in s for s in plan["scenes"])
        if missing:
            print(f"WARNING {d}: {missing} planned scenes were not captured", flush=True)
    if not data:
        raise SystemExit("no captured scenes")
    models = ["hubot_with_real", "hubot_with_sim", "hubot_with_real3_1280"]
    a.out.mkdir(parents=True, exist_ok=True)
    report, per_tile, step = dict(primary=PRIMARY, scenes=len(data), results={}), {}, 0
    for m in models:
        model = YOLO(str(VISION / f"weights/{m}.pt"))
        found = []
        for d, scene in data:
            step += 1
            print(f"progress {step}/{len(models) * len(data)}", flush=True)
            img = cv2.imread(str(d / scene["image"]))
            r = model.predict(img, imgsz=1280, conf=min(CONFS), iou=0.7, agnostic_nms=True, max_det=300, device=gpu, verbose=False)[0]
            dets = [dict(tile=r.names[int(k)], confidence=float(c), box=b) for b, c, k in
                    zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist(), r.boxes.cls.tolist())]
            found.append(dets)
            shown = r.plot(line_width=1, font_size=10)
            cv2.imwrite(str(a.out / f"{scene['session']}_{scene['id']:02d}_{m}.jpg"), shown)
        for conf in CONFS:
            rows, e_tiles, e_neg, n_neg = [], 0, 0, 0
            for (d, scene), dets in zip(data, found):
                got, extra = score_scene(scene, [x for x in dets if x["confidence"] >= conf])
                rows += [dict(g, session=scene["session"]) for g in got]
                if scene["kind"] == "negative":
                    e_neg, n_neg = e_neg + extra, n_neg + 1
                else:
                    e_tiles += extra
            per_tile[(m, conf)] = rows
            report["results"][f"{m}@{conf}"] = summarise(rows, e_tiles, e_neg, n_neg)
    x, y = (per_tile[(m, PRIMARY[1])] for m in models)
    report["paired_at_primary_conf"] = dict(
        only_real_correct=sum(p["status"] == "correct" != q["status"] for p, q in zip(x, y)),
        only_sim_correct=sum(q["status"] == "correct" != p["status"] for p, q in zip(x, y)))
    (a.out / "report.json").write_text(json.dumps(report, indent=1))
    (a.out / "per_tile.json").write_text(json.dumps({f"{m}@{c}": v for (m, c), v in per_tile.items()}))
    for k, v in report["results"].items():
        print(k, v["overall"], "wrong", v["wrong"], "missed", v["missed"], "extra", v["extra_boxes_on_tile_scenes"],
              "negative boxes", v["boxes_on_negative_scenes"], flush=True)
    print(json.dumps(report["results"][f"{PRIMARY[0]}@{PRIMARY[1]}"], indent=1), report["paired_at_primary_conf"], flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("capture")
    c.add_argument("--session", required=True, help="lighting name, e.g. roomlight")
    c.add_argument("--seed", type=int, required=True)
    c.add_argument("--out", type=Path, default=ROOT / "outputs/yolo_eval")
    s = sub.add_parser("score", help="run through jobs/yolo_eval.sh only")
    s.add_argument("sessions", type=Path, nargs="+")
    s.add_argument("--out", type=Path, default=ROOT / "outputs/yolo_eval/results")
    a = ap.parse_args()
    (capture if a.cmd == "capture" else score)(a)


if __name__ == "__main__":
    main()
