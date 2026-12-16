"""Score the HuBot tile detectors (projects/vision/weights) on MuJoCo renders of our scenes.

Cases:
  1. table_d435i_<seed>: the Taiwanese LACK table (robot hand, discards, flowers, walls, opponents) from the
     D435i `rgbd` camera at 1280 x 720 with both arms parked. Seeds reshuffle every tile except the robot hand.
  2. grid_<seed>_<height>_<rotation>: the 18 top-down frames of demos/yolo_benchmark.py (34 faces, 640 x 640).

Labels follow projects/vision (make_sim.py): one axis-aligned box around the projected tile FACE, kept only when
at least half of the face is visible, it is seen at less than 65 degrees, and it is not cut by the image border.
Faces that are visible but fail those rules are "ignored": a detection on them is neither right nor wrong.
Simulator labels are used only for scoring. The detector only gets the RGB image.

Note: make_sim.py builds its training images from this same rig and these scanned faces, with random layouts. So
this checks our game layouts and camera, not the gap to the real camera.
"""

import argparse
import hashlib
import json
import os
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import cv2
import mujoco
import numpy as np
import yaml

from xlerobot_mahjong.detection_metrics import average_precision, box_iou, match
from xlerobot_mahjong.perception import CameraCalibration
from xlerobot_mahjong.scene import ROOT, Scene
from xlerobot_mahjong.yolo import YoloPerception

WEIGHTS = ROOT / "projects/vision/weights"
MAX_ANGLE_DEG = 65.0
MIN_VISIBLE = 0.5


def face_truth(scene, camera, width, height):
    """(labels, ignored) for every tile face the camera can see."""
    cal = CameraCalibration.from_mujoco(scene.model, scene.data, camera, width, height)
    renderer = scene._camera_renderer(camera, width, height)
    renderer.enable_segmentation_rendering()
    try:
        seg = renderer.render().copy()
    finally:
        renderer.disable_segmentation_rendering()
    cam_pos = cal.world_from_camera[:3, 3]
    hw, hl, hh = np.array(scene.config["tile_size"]) / 2
    local = np.array([[x * hw, y * hl, hh + 0.0002] for x, y in [(-1, -1), (1, -1), (1, 1), (-1, 1)]])
    zones = [p.get("zone") for p in scene.config.get("player_placements", [])]
    labels, ignored = [], []
    for i, tile_type in enumerate(scene.config["tile_identities"]):
        face_id = scene.model.geom(f"tile_{i}_face").id
        seen = int(((seg[:, :, 0] == face_id) & (seg[:, :, 1] == mujoco.mjtObj.mjOBJ_GEOM)).sum())
        if seen < 12:
            continue
        body = scene.data.body(f"tile_{i}")
        rot = body.xmat.reshape(3, 3)
        centre = rot @ local.mean(0) + body.xpos
        to_cam = cam_pos - centre
        angle = np.degrees(np.arccos(np.clip(rot[:, 2] @ to_cam / np.linalg.norm(to_cam), -1, 1)))
        try:
            corners = cal.world_to_pixel(local @ rot.T + body.xpos)
        except ValueError:
            continue
        mask = np.zeros((height, width), np.uint8)
        cv2.fillConvexPoly(mask, np.rint(corners).astype(np.int32), 1)
        fraction = seen / max(int(mask.sum()), 1)
        inside = bool(np.all(corners >= 0) and np.all(corners < [width, height]))
        x1, y1 = np.clip(corners.min(0), 0, [width, height])
        x2, y2 = np.clip(corners.max(0), 0, [width, height])
        item = dict(tile_type=tile_type, box=[float(x1), float(y1), float(x2), float(y2)],
                    zone=zones[i] if i < len(zones) else None, angle_deg=float(angle), visible=float(fraction))
        (labels if angle < MAX_ANGLE_DEG and fraction >= MIN_VISIBLE and inside else ignored).append(item)
    return labels, ignored


def drop_ignored(predictions, ignored):
    return [p for p in predictions if not any(box_iou(p["box"], t["box"]) >= 0.5 for t in ignored)]


def table_case(seed):
    from demos.lack_taiwanese import taiwanese_scene

    settings = yaml.safe_load((ROOT / "configs/lack_taiwanese.yaml").read_text())
    settings["seed"] = seed
    scene, _ = taiwanese_scene(settings)
    return scene


def grid_case(seed, height, rotation):
    from demos.yolo_benchmark import fixture

    scene = Scene(fixture(seed, height, rotation), arms=0)
    scene.step(1)
    return scene


def summary(records, confidences=(0.25, 0.4)):
    out = dict(images=len(records), labels=sum(len(r["truth"]) for r in records))
    for c in confidences:
        strict = match(records, confidence=c)
        out[f"conf_{c}"] = dict(class_aware=strict[0], class_agnostic=match(records, confidence=c, class_aware=False)[0])
        # right box, wrong face: which faces get confused
        boxes = match(records, confidence=c, class_aware=False)[3]
        out[f"conf_{c}"]["confusions"] = Counter(
            f"{t['tile_type']}->{p['tile_type']}" for p, t in boxes if p["tile_type"] != t["tile_type"]).most_common(12)
        zones = Counter(t.get("zone") or "grid" for r in records for t in r["truth"])
        hit = Counter(t.get("zone") or "grid" for p, t in strict[3])
        out[f"conf_{c}"]["recall_by_zone"] = {z: f"{hit[z]}/{n}" for z, n in sorted(zones.items())}
    out["mAP50"] = average_precision(records, 0.5)[0]
    out["mAP50_95"] = float(np.mean([average_precision(records, float(t))[0] for t in np.arange(0.5, 0.96, 0.05)]))
    return out


def draw(rgb, truth, ignored, preds, conf):
    left, right = rgb.copy(), rgb.copy()
    for t in ignored:
        x1, y1, x2, y2 = map(int, t["box"])
        cv2.rectangle(left, (x1, y1), (x2, y2), (150, 150, 150), 1)
    for t in truth:
        x1, y1, x2, y2 = map(int, t["box"])
        cv2.rectangle(left, (x1, y1), (x2, y2), (20, 220, 30), 1)
        cv2.putText(left, t["tile_type"], (x1, max(10, y1 - 2)), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (20, 220, 30), 1)
    scored = [{**p, "ok": False} for p in preds if p["confidence"] >= conf]
    for p in scored:
        p["ok"] = any(box_iou(p["box"], t["box"]) >= 0.5 and p["tile_type"] == t["tile_type"] for t in truth)
        x1, y1, x2, y2 = map(int, p["box"])
        colour = (20, 220, 30) if p["ok"] else (240, 40, 40)
        cv2.rectangle(right, (x1, y1), (x2, y2), colour, 1)
        cv2.putText(right, p["tile_type"], (x1, max(10, y1 - 2)), cv2.FONT_HERSHEY_SIMPLEX, 0.35, colour, 1)
    return cv2.cvtColor(np.hstack([left, right]), cv2.COLOR_RGB2BGR)


def run():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--weights", nargs="+", default=["hubot_with_real3_1280.pt", "hubot_with_real.pt", "hubot_with_sim.pt"])
    parser.add_argument("--table-seeds", type=int, nargs="+", default=[144, 1, 2, 3, 4])
    parser.add_argument("--no-grid", action="store_true")
    parser.add_argument("--iou", type=float, default=0.7)
    parser.add_argument("--output-dir", default="outputs/hubot_yolo_sim")
    args = parser.parse_args()
    import torch
    import ultralytics

    torch.set_num_threads(4)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    cases = [(f"table_d435i_{s}", lambda s=s: table_case(s), "rgbd", 1280, 720, 1280) for s in args.table_seeds]
    if not args.no_grid:
        cases += [(f"grid_{s}_{h}_{r}", lambda s=s, h=h, r=r: grid_case(s, h, r), "overhead", 640, 640, 640)
                  for s in (21, 22) for h in (0.45, 0.65, 0.85) for r in ("upright", "sideways", "random")]

    # Render every frame and its labels once, then run each model on the same images.
    frames = []
    total = len(cases) + len(cases) * len(args.weights)
    step = 0
    for name, make, camera, w, h, imgsz in cases:
        step += 1
        print(f"progress {step}/{total} render {name}", flush=True)
        scene = make()
        try:
            scene.model.vis.quality.offsamples = 0   # no MSAA, so segmentation IDs cannot blend
            rgb = scene.rgb(camera, w, h)
            truth, ignored = face_truth(scene, camera, w, h)
        finally:
            scene.close()
        cv2.imwrite(str(out / f"{name}.png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        frames.append(dict(name=name, rgb=rgb, truth=truth, ignored=ignored, imgsz=imgsz))
        print(f"  {name}: {len(truth)} labelled faces, {len(ignored)} ignored", flush=True)

    report = dict(gpu=torch.cuda.get_device_name(0), physical_gpu=os.environ.get("CUDA_VISIBLE_DEVICES"),
                  torch=torch.__version__, ultralytics=ultralytics.__version__, mujoco=mujoco.__version__,
                  iou=args.iou, agnostic_nms=True, label_rules=dict(max_angle_deg=MAX_ANGLE_DEG, min_visible=MIN_VISIBLE),
                  models={})
    for weights in args.weights:
        path = WEIGHTS / weights
        detector = YoloPerception(path, confidence=0.001, iou=args.iou, agnostic_nms=True)
        tag = path.stem
        records = []
        for f in frames:
            step += 1
            print(f"progress {step}/{total} {tag} {f['name']}", flush=True)
            detector.image_size = f["imgsz"]
            preds = drop_ignored([asdict(d) for d in detector.observe(f["rgb"])], f["ignored"])
            records.append(dict(name=f["name"], truth=f["truth"], predictions=preds))
            if f["name"].startswith("table") or f["name"].endswith("0.65_random"):
                cv2.imwrite(str(out / f"{tag}_{f['name']}.jpg"), draw(f["rgb"], f["truth"], f["ignored"], preds, 0.4))
            print(f"  {f['name']}: {json.dumps(match([records[-1]], confidence=0.4)[0])}", flush=True)
        tables = [r for r in records if r["name"].startswith("table")]
        grids = [r for r in records if r["name"].startswith("grid")]
        report["models"][tag] = dict(sha256=hashlib.sha256(path.read_bytes()).hexdigest(), classes=len(detector.model.names),
                                     table_d435i=summary(tables) if tables else None, grid=summary(grids) if grids else None)
        (out / f"{tag}_predictions.json").write_text(json.dumps(records))
    (out / "metrics.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    run()
