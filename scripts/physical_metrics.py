"""Evaluate archived detections against independent annotations. No model calls."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from scripts.commission_table import ROOT, digest
from scripts.physical_session import Session, atomic
from scripts.session_scan import save_result
from xlerobot_mahjong.detection_metrics import match


def evaluate(rows):
    metrics, _, _, pairs = match(rows, threshold=0.5, confidence=0.4, class_aware=False)
    times = [r["inference_ms"] for r in rows if r.get("inference_ms") is not None]
    distances = [
        np.linalg.norm(np.array(p["flat_xy_mm"]) - q["flat_xy_mm"])
        for p, q in pairs
        if p.get("flat_xy_mm") and q.get("flat_xy_mm")
    ]
    racks = [r for r in rows if r.get("expected_rack")]
    return dict(
        frames=len(rows),
        **metrics,
        correct_classes=sum(p["tile_type"] == q["tile_type"] for p, q in pairs),
        classification_accuracy=np.mean(
            [p["tile_type"] == q["tile_type"] for p, q in pairs]
        )
        if pairs
        else None,
        complete_racks=sum(r["rack"] == r["expected_rack"] for r in racks),
        tested_racks=len(racks),
        flat_errors_mm=distances,
        latency_p50_p95_ms=np.percentile(times, [50, 95]).tolist() if times else None,
    )


def archive(path):
    # Explicitly historical. No pairing invented for unsynchronized wrist or depth frames.
    data = json.loads((ROOT / "outputs/audit_yolo_frames/detections.json").read_text())
    s = Session(
        path,
        ROOT / "outputs/lack_d435i/stand_trial_20261120/marker_pose.json",
        "historical RGB only",
        {},
    )
    rows = [r for r in data if r["image"].endswith("_overhead.png")]
    for idx, r in enumerate(rows):
        p = Path(r["image"])
        key = f"{idx:04}"
        im = cv2.imread(str(p))
        if im is None:
            raise FileNotFoundError(p)
        meta = dict(
            bundle=key,
            session=s.id,
            source=s.source,
            calibration=s.survey.version,
            original=str(p),
            saved_ns=p.stat().st_mtime_ns,
            rgb_sha256=digest(p),
        )
        save_result(path, meta, im, r["tiles"], None, r["weights"])
    atomic(path / "finished.json", dict(frames=len(rows), source=s.source))


def score(folder, truth):
    records = []
    for item in truth:
        row = json.loads(
            (folder / "detections" / (item["bundle"] + ".json")).read_text()
        )
        if row["rgb_sha256"] != item["rgb_sha256"]:
            raise ValueError("Truth image mismatch")
        records.append(
            dict(
                **item,
                rack=row["rack"],
                inference_ms=row["inference_ms"],
                predictions=[dict(**b, tile_type=b["tile"]) for b in row["boxes"]],
            )
        )
    return {
        category: evaluate([r for r in records if r["category"] == category])
        for category in sorted({r["category"] for r in records})
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("session", type=Path)
    p.add_argument("--import-archive", action="store_true")
    p.add_argument("--truth", type=Path)
    a = p.parse_args()
    if a.import_archive:
        archive(a.session)
    if a.truth:
        print(json.dumps(score(a.session, json.loads(a.truth.read_text())), indent=2))
