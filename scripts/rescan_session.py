"""Run the current detector over a recorded session again, into a NEW folder. The recording is only read.

The new folder links to the recorded frames and gets its own detections, so a replay or scripts.shadow_turns can
compare detectors on the same pictures. Submit through jobs/rescan_session.sh. No cameras, no motors."""

import argparse
import time
from pathlib import Path

import cv2

from scripts.commission_table import digest
from scripts.physical_session import read_json
from scripts.session_scan import CHECKPOINT, WEIGHTS, save_result


def prepare(source, out):
    out.mkdir(parents=True)                      # never into an existing folder
    for name in ("session.json", "pose.json"):
        (out / name).write_bytes((source / name).read_bytes())
    (out / "frames").symlink_to((source / "frames").resolve(), target_is_directory=True)


def run(source, out, every=1, limit=None):
    from xlerobot_mahjong.yolo import YoloPerception

    if digest(WEIGHTS) != CHECKPOINT:
        raise ValueError("Unexpected checkpoint")
    keys = sorted((p.parent.name for p in (source / "frames").glob("*/bundle.json")), key=int)[::every][:limit]
    if not keys:
        raise ValueError("No recorded bundles")
    prepare(source, out)
    detector = YoloPerception(WEIGHTS, confidence=0.25, image_size=1280, agnostic_nms=True)
    for i, key in enumerate(keys, 1):
        if i % 20 == 1 or i == len(keys):
            print(f"progress {i}/{len(keys)}", flush=True)
        folder = source / "frames" / key
        meta = read_json(folder / "bundle.json")
        if digest(folder / "rgb.png") != meta["rgb_sha256"]:
            raise ValueError("RGB checksum mismatch at " + key)
        image = cv2.imread(str(folder / "rgb.png"))
        t = time.perf_counter()
        found = detector.observe(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        ms = round((time.perf_counter() - t) * 1000, 2)
        save_result(out, meta, image, [dict(tile=b.tile_type, box=b.box, confidence=b.confidence) for b in found],
                    ms, CHECKPOINT)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--every", type=int, default=1)
    p.add_argument("--limit", type=int)
    a = p.parse_args()
    run(a.source, a.out, a.every, a.limit)
