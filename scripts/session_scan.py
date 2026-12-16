"""Bounded worker for jobs/session_scan.sh. No hardware, controls or hidden identities."""

import argparse
import time
from pathlib import Path

import cv2
import numpy as np

from scripts.commission_table import ROOT, Survey, digest
from scripts.physical_session import atomic, log, read_json

WEIGHTS = ROOT / "projects/vision/weights/hubot_with_real3_1280.pt"
CHECKPOINT = "c0fe13cf9b670ee9c5479c7e9339e56f7c1b0b6ee466fd219b982195307c8013"   # SHA-256 of WEIGHTS


def resolve_rack_overlap(records, centers):
    """Only narrow overlapping boxes when distinct slot assignments are forced."""
    row = [r for r in records if r["slots"]]
    if not row or any(r["confidence"] < 0.4 or len(r["slots"]) > 2 for r in row):
        return
    row.sort(key=lambda r: r["box"][0] + r["box"][2], reverse=True)
    remaining = [set(r["slots"]) for r in row]
    used = set()
    chosen = {}
    while len(chosen) < len(row):
        progress = False
        for i, candidates in enumerate(remaining):
            if i in chosen:
                continue
            free = candidates - used
            if not free:
                return
            if len(free) == 1:
                chosen[i] = free.pop()
                used.add(chosen[i])
                progress = True
        if not progress:
            return

    # Reject crossed assignments and duplicate detections of one face.
    def x(r):
        return (r["box"][0] + r["box"][2]) / 2

    for i in range(1, len(row)):
        a, b = chosen[i - 1], chosen[i]
        if b <= a or x(row[i - 1]) - x(row[i]) < 0.65 * abs(
            centers[a - 1][0] - centers[b - 1][0]
        ):
            return
    for i, r in enumerate(row):
        if len(r["slots"]) > 1:
            r["candidate_slots"] = r["slots"]
            r["slots"] = [chosen[i]]


def analyze(survey, boxes):
    centers = survey.rack()
    records = []
    for b in boxes:
        x1, y1, x2, y2 = b["box"]
        slots = [
            i for i, (x, y) in enumerate(centers) if x1 <= x <= x2 and y1 <= y <= y2
        ]
        xy = survey.plane([[(x1 + x2) / 2, (y1 + y2) / 2]])[0, :2]
        records.append(
            dict(
                **b,
                slots=[i + 1 for i in slots],
                flat_xy_mm=None
                if slots or np.max(abs(xy)) > 275
                else xy.round(1).tolist(),
            )
        )
    resolve_rack_overlap(records, centers)
    rack = []
    for i in range(1, 18):
        matches = [r for r in records if i in r["slots"]]
        rack.append(
            matches[0]["tile"]
            if len(matches) == 1
            and len(matches[0]["slots"]) == 1
            and matches[0]["confidence"] >= 0.4
            else None
        )
    return dict(boxes=records, rack=rack)


def save_result(path, meta, frame, boxes, elapsed, weights):
    s = Survey(path / "pose.json")
    session = read_json(path / "session.json")
    if (
        s.version != meta["calibration"]
        or meta["session"] != session["id"]
        or session["source"] != meta["source"]
    ):
        raise ValueError("Mismatched observation")
    key = meta["bundle"]
    if not key.isdecimal():
        raise ValueError("Invalid bundle")
    folder = path / "detections"
    folder.mkdir(exist_ok=True)
    result = dict(**meta, **analyze(s, boxes), inference_ms=elapsed, weights=weights)
    overlay = frame.copy()
    for row in result["boxes"]:
        x, y, u, v = map(round, row["box"])
        cv2.rectangle(overlay, (x, y), (u, v), (40, 238, 225), 2)
        cv2.putText(
            overlay,
            f"{row['tile']} {row['confidence']:.2f}",
            (x, max(16, y - 3)),
            0,
            0.55,
            (10, 245, 220),
            2,
        )
    if not cv2.imwrite(str(folder / (key + ".jpg")), overlay):
        raise OSError("Overlay write failed")
    atomic(folder / (key + ".json"), result)
    atomic(path / "latest_detection.json", result)
    log(path / "events.jsonl", event="detection", **result)
    return result


def run(path, count, follow):
    from xlerobot_mahjong.yolo import YoloPerception

    checkpoint = digest(WEIGHTS)
    if checkpoint != CHECKPOINT:
        raise ValueError("Unexpected checkpoint")
    files = sorted((path / "frames").glob("*/bundle.json"))[:count]
    total = count if follow else len(files)
    if not total:
        raise ValueError("No bundles")
    detector = YoloPerception(
        WEIGHTS, confidence=0.25, image_size=1280, agnostic_nms=True
    )
    previous = None
    for i in range(total):
        print(f"progress {i + 1}/{total}", flush=True)
        if follow:
            deadline = time.monotonic() + 15
            while True:
                meta = read_json(path / "latest.json")
                if meta and meta["bundle"] != previous:
                    break
                finished = read_json(path / "finished.json")
                if finished and finished.get("state") == "stopped" and previous:
                    print(f"Recording stopped after {i} detections", flush=True)
                    return
                if finished or time.monotonic() > deadline:
                    raise RuntimeError("No new bundle")
                time.sleep(0.05)
        else:
            meta = read_json(files[i])
        previous = meta["bundle"]
        if not previous.isdecimal():
            raise ValueError("Invalid bundle")
        rgb = path / "frames" / previous / "rgb.png"
        if digest(rgb) != meta["rgb_sha256"]:
            raise ValueError("RGB checksum mismatch")
        image = cv2.imread(str(rgb))
        t = time.perf_counter()
        detections = detector.observe(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        elapsed = round((time.perf_counter() - t) * 1000, 2)
        boxes = [
            dict(tile=b.tile_type, box=b.box, confidence=b.confidence)
            for b in detections
        ]
        save_result(path, meta, image, boxes, elapsed, checkpoint)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("session", type=Path)
    p.add_argument("--count", type=int, default=30)
    p.add_argument("--follow", action="store_true")
    args = p.parse_args()
    if not 1 <= args.count <= 1000:
        p.error("Use 1 to 1000 frames")
    run(args.session, args.count, args.follow)
