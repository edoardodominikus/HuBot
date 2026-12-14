"""Check recorded feeds without devices. This does not approve the rig."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from scripts.commission_table import Survey, digest
from scripts.d435i_table_pose import estimate
from scripts.physical_session import CHANNELS, read_json


def check(path):
    meta = read_json(path / "session.json")
    if meta["source"] != "live":
        raise ValueError("Historical replays cannot count toward G0")
    survey = Survey(path / "pose.json")
    if survey.version != meta["calibration"]:
        raise ValueError("Pose hash mismatch")
    finished = read_json(path / "finished.json")
    if not finished:
        raise ValueError("Wait for recording to finish")
    nodes = [meta["devices"].get(k, {}).get("node") for k in CHANNELS]
    stamps = []
    skew = []
    coverage = []
    poses = []
    seen = {k: set() for k in CHANNELS}
    for f in sorted((path / "frames").glob("*/bundle.json")):
        b = read_json(f)
        if (
            b["bundle"] != f.parent.name
            or b["source"] != "live"
            or b["calibration"] != survey.version
            or b["session"] != meta["id"]
            or b["rgb_sha256"] != digest(f.parent / "rgb.png")
        ):
            raise ValueError("Inconsistent evidence")
        t = [b["arrival_monotonic_ns"][k] for k in CHANNELS]
        if str(t[0]) != b["bundle"] or max(t) - min(t) > 80_000_000:
            raise ValueError("Invalid timing")
        if stamps and min(np.array(t) - stamps[-1]) <= 0:
            raise ValueError("Repeated arrival")
        stamps.append(t)
        skew.append((max(t) - min(t)) / 1e6)
        for k in CHANNELS:
            filename = f.parent / (k + ".png")
            im = cv2.imread(str(filename), cv2.IMREAD_UNCHANGED)
            checksum = digest(filename)
            if im is None or b["image_sha256"][k] != checksum:
                raise ValueError(f"Invalid {k} frame")
            seen[k].add(checksum)
            if k == "depth":
                if im.dtype != np.uint16 or im.shape != (480, 848):
                    raise ValueError("Wrong native depth")
                coverage.append(float(np.mean(im > 0)))
            elif im.shape != (720, 1280, 3):
                raise ValueError("Wrong RGB size")
            elif k == "rgb":
                try:
                    pose, _ = estimate([im], 96, survey.K, survey.D, offline=True,
                                       printed=survey.raw.get("printed_grid", False))
                except RuntimeError:
                    continue
                poses.append(pose["camera_position_in_table_m"])
    if finished.get("accepted") != len(stamps):
        raise ValueError("Incomplete session")
    return dict(
        verified=False,
        check="Confirm wrist labels and yellow edges manually",
        devices=meta["devices"],
        unique_nodes=bool(all(nodes) and len(set(nodes)) == 4),
        bundles=len(stamps),
        distinct_images={k: len(v) for k, v in seen.items()},
        worst_skew_ms=max(skew, default=None),
        median_depth_valid=float(np.median(coverage)) if coverage else None,
        usable_marker_frames=len(poses),
        median_shift_mm=(np.median(poses, axis=0) * 1000 - survey.eye).tolist()
        if poses
        else None,
        recorder=finished,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("session", type=Path)
    print(json.dumps(check(p.parse_args().session), indent=2))
