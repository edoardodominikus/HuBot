"""Queued YOLO on live MuJoCo RGB, with simulator labels used only for scoring."""

import argparse
import hashlib
import json
import os
import time
from dataclasses import asdict
from pathlib import Path

import cv2
import mujoco
import numpy as np
import torch
import ultralytics
import yaml

from xlerobot_mahjong.detection_metrics import average_precision, match
from xlerobot_mahjong.perception import CameraCalibration
from xlerobot_mahjong.scene import ROOT, Scene
from xlerobot_mahjong.yolo import YoloPerception


def truth_boxes(scene, camera, width, height):
    """Visible silhouette of each face up rigid tile, including visual face geoms."""
    scene.rgb(camera, width, height)
    renderer = scene.renderer
    renderer.enable_segmentation_rendering()
    try:
        renderer.update_scene(scene.data, camera=camera)
        seg = renderer.render().copy()
    finally:
        renderer.disable_segmentation_rendering()
    truth = []
    for i, tile_type in enumerate(scene.config["tile_identities"]):
        # Ignore hidden and upright faces. This score is for flat face up tiles.
        body = scene.data.body(f"tile_{i}")
        if body.xmat.reshape(3, 3)[2, 2] < 0.98:
            continue
        face_id = scene.model.geom(f"tile_{i}_face").id
        face = (seg[:, :, 0] == face_id) & (seg[:, :, 1] == mujoco.mjtObj.mjOBJ_GEOM)
        if face.sum() < 12:
            continue
        ids = [
            scene.model.geom(f"tile_{i}_{suffix}").id
            for suffix in ("collision", "face", "back")
        ]
        mask = np.isin(seg[:, :, 0], ids) & (seg[:, :, 1] == mujoco.mjtObj.mjOBJ_GEOM)
        # Multisampled segmentation edges can blend ID colors into other IDs.
        # Keep the largest connected silhouette, rejecting isolated edge artifacts.
        count, labels, stats, _ = cv2.connectedComponentsWithStats(
            mask.astype(np.uint8), 8
        )
        if count < 2:
            continue
        component = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        y, x = np.where(labels == component)
        truth.append(
            dict(
                tile_type=tile_type,
                box=[int(x.min()), int(y.min()), int(x.max() + 1), int(y.max() + 1)],
                position=scene.tile_pose(i)[:3].tolist(),
            )
        )
    return truth


def fixture(seed, height, rotation):
    cfg = yaml.safe_load((ROOT / "configs/simulation.yaml").read_text())
    types = [f"{i}{s}" for s in "mps" for i in range(1, 10)] + [
        f"{i}z" for i in range(1, 8)
    ]
    rng = np.random.default_rng(seed)
    rng.shuffle(types)
    poses = []
    for i in range(34):
        xy = np.array([(i % 7 - 3) * 0.043, (i // 7 - 2) * 0.049]) + rng.uniform(
            -0.002, 0.002, 2
        )
        yaw = (
            0
            if rotation == "upright"
            else np.pi / 2
            if rotation == "sideways"
            else rng.uniform(-np.pi, np.pi)
        )
        poses.append([*xy, 0.009, np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)])
    cfg.update(
        count=34,
        tile_poses=poses,
        tile_identities=types,
        mahjong_faces=True,
        show_sorting_regions=False,
        camera_overrides={
            "overhead": dict(pos=[0, 0, height], xyaxes=[1, 0, 0, 0, 1, 0], fovy=50)
        },
    )
    return cfg


def summary(records):
    strict, _, _, matches = match(records)
    agnostic = match(records, class_aware=False)[0]
    ap50, per_class = average_precision(records, 0.5)
    maps = [average_precision(records, float(t))[0] for t in np.arange(0.5, 0.96, 0.05)]
    errors = [
        np.linalg.norm(np.array(p["position"])[:2] - t["position"][:2]) * 1000
        for p, t in matches
        if "position" in p
    ]
    return dict(
        images=len(records),
        visible_labels=sum(len(r["truth"]) for r in records),
        confidence=0.25,
        iou=0.5,
        class_aware=strict,
        class_agnostic=agnostic,
        mAP50=ap50,
        mAP50_95=float(np.mean(maps)),
        AP50_per_class=per_class,
        matched_localization_mean_mm=float(np.mean(errors)) if errors else None,
        matched_localization_max_mm=float(np.max(errors)) if errors else None,
    )


def run():
    parser = argparse.ArgumentParser()
    parser.add_argument("--frames", type=int, default=100)
    parser.add_argument("--output-dir", default="outputs/yolo_benchmark")
    args = parser.parse_args()
    torch.set_num_threads(4)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    weights = ROOT / "assets/models/mahjong-yolo11s/yolo11s_best.pt"
    manifest = json.loads(weights.with_name("manifest.json").read_text())
    assert hashlib.sha256(weights.read_bytes()).hexdigest() == manifest["sha256"]
    detector = YoloPerception(weights, confidence=0.001)
    print("Checkpoint classes:", detector.model.names, flush=True)
    records = []
    cases = [
        (f"grid_{seed}_{height}_{rotation}", fixture(seed, height, rotation), 0)
        for seed in (21, 22)
        for height in (0.45, 0.65, 0.85)
        for rotation in ("upright", "sideways", "random")
    ]
    from demos.playing_turn import fixture as turn_fixture

    cases.append(("playing_turn", turn_fixture()[0], 1))
    from xlerobot_mahjong.layouts import table_config

    cases.append(("full_table", table_config("taiwanese", "playing", 21), 0))
    timings = None
    for name, cfg, arms in cases:
        scene = Scene(cfg, arms=arms)
        # Disable MSAA so segmentation ID colors cannot blend at geometry edges.
        scene.model.vis.quality.offsamples = 0
        try:
            scene.step(1)
            rgb = scene.rgb("overhead", 640, 640)
            cal = CameraCalibration.from_mujoco(
                scene.model, scene.data, width=640, height=640
            )
            truth = truth_boxes(scene, "overhead", 640, 640)
            predictions = detector.observe(rgb)
            positions = detector.tabletop_centers(
                predictions, cal, cfg["tile_size"][2] + 0.0002
            )
            preds = [
                {**asdict(d), "position": p["position"]}
                for d, p in zip(predictions, positions)
            ]
            record = dict(name=name, truth=truth, predictions=preds)
            records.append(record)
            cv2.imwrite(str(out / f"{name}.png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
            detector.confidence = 0.25
            detector.observe(rgb)
            annotated = detector.annotated_rgb()
            # GT boxes in green on a separate image, never fed to the network.
            reference = rgb.copy()
            for t in truth:
                x1, y1, x2, y2 = t["box"]
                cv2.rectangle(reference, (x1, y1), (x2, y2), (20, 220, 30), 1)
                cv2.putText(
                    reference,
                    t["tile_type"],
                    (x1, max(12, y1 - 2)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.35,
                    (20, 220, 30),
                    1,
                )
            cv2.imwrite(
                str(out / f"{name}_comparison.jpg"),
                cv2.cvtColor(np.hstack([reference, annotated]), cv2.COLOR_RGB2BGR),
            )
            if timings is None:
                for _ in range(10):
                    detector.observe(scene.rgb("overhead", 640, 640))
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                inference, renders, pipeline, forwards = [], [], [], []
                video = cv2.VideoWriter(
                    str(out / "live_detection.mp4"),
                    cv2.VideoWriter_fourcc(*"mp4v"),
                    20,
                    (640, 640),
                )
                if not video.isOpened():
                    raise RuntimeError("Video writer failed")
                for _ in range(args.frames):
                    scene.step(0.02)
                    torch.cuda.synchronize()
                    start = time.perf_counter()
                    frame = scene.rgb("overhead", 640, 640)
                    rendered = time.perf_counter()
                    detector.observe(frame)
                    torch.cuda.synchronize()
                    end = time.perf_counter()
                    renders.append(rendered - start)
                    inference.append(end - rendered)
                    pipeline.append(end - start)
                    forwards.append(detector.last_result.speed["inference"])
                    video.write(
                        cv2.cvtColor(detector.annotated_rgb(), cv2.COLOR_RGB2BGR)
                    )
                video.release()

                def timing(values):
                    return dict(
                        mean_ms=float(np.mean(values) * 1000),
                        p50_ms=float(np.median(values) * 1000),
                        p95_ms=float(np.percentile(values, 95) * 1000),
                        fps=float(1 / np.mean(values)),
                    )

                timings = dict(
                    warmup=10,
                    frames=args.frames,
                    batch=1,
                    image_size=[640, 640],
                    precision="FP32",
                    confidence=0.25,
                    detector=timing(inference),
                    rendering=timing(renders),
                    render_plus_detector=timing(pipeline),
                    forward_mean_ms=float(np.mean(forwards)),
                    peak_torch_allocated_MiB=torch.cuda.max_memory_allocated() / 2**20,
                    peak_torch_reserved_MiB=torch.cuda.max_memory_reserved() / 2**20,
                    note="Synchronized CUDA wall times. Excludes physics stepping, overlay drawing and video writing. FPS is throughput, not camera acquisition rate.",
                )
            detector.confidence = 0.001
            print(name, json.dumps(match([record])[0]), flush=True)
        finally:
            scene.close()
    report = dict(
        gpu=torch.cuda.get_device_name(0),
        physical_gpu=os.environ.get("CUDA_VISIBLE_DEVICES"),
        torch=torch.__version__,
        cuda=torch.version.cuda,
        ultralytics=ultralytics.__version__,
        mujoco=mujoco.__version__,
        model_sha256=manifest["sha256"],
        classes=detector.model.names,
        timing=timings,
        controlled_grid=summary(records[:18]),
        playing_turn=summary(records[18:19]),
        full_table=summary(records[19:]),
        limitations=[
            "Synthetic procedural textures only, no real photo validation set",
            "Custom 101 point AP, visible silhouette boxes, not the upstream dataset benchmark",
            "No grasp yaw estimation or instance tracking, upright and hidden faces not scored",
            "Truth labels used only for scoring, no detector inputs from object state",
        ],
    )
    (out / "predictions.json").write_text(json.dumps(records, indent=2))
    (out / "metrics.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    run()
