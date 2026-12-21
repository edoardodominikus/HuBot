"""Measure synchronization and temporal proposals on previously scanned bundles."""

import argparse
import json
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

from scripts.table_twin import TableTwin
from scripts.verify_twin import stats


def audit(session, factory, limit=None):
    twin = TableTwin(SimpleNamespace(debug_path=session, recording=None), factory)
    keys = sorted((p.stem for p in (session / "detections").glob("*.json")), key=int)[
        :limit
    ]
    spans = []
    paired = Counter()
    marker = []
    public_counts = Counter()
    measured_counts = Counter()
    missing = 0
    proposals = []
    reviews = []
    seen = set()
    for i, key in enumerate(keys):
        if i % 200 == 0:
            print(i, len(keys), flush=True)
        s = twin.snapshot("frame", key)
        if s["motion_allowed"]:
            raise ValueError("Replay isolation failed")
        for tile in s["tiles"]:
            slot = tile.get("zone")
            if tile["visibility"] == "observed" and (slot or "").startswith("D"):
                public_counts[slot] += 1
                if tile.get("point_mm") and 8 <= tile["point_mm"][2] <= 19:
                    measured_counts[slot] += 1
        spans.append(s["sync"]["camera_span_ms"])
        paired.update(s["sync"]["paired_arms"])
        if s["marker"].get("survey_rms_px") is not None:
            marker.append(s["marker"]["survey_rms_px"])
        missing += int(bool(s["sync"]["missing_arms"]))
        if s["review"]:
            reviews.append(s["review"])
        if s["proposal"]:
            proposals.append(s["proposal"])
        if s["confirmed"]:
            seen.add(s["confirmed"]["observation"])
    return dict(
        session=twin.meta["id"],
        version=twin.cal.version,
        source=session.name,
        first=keys[0],
        last=keys[-1],
        observations=len(keys),
        camera_span_ms=stats(spans),
        survey_rms_px=stats(marker),
        paired_arms=dict(paired),
        incomplete_arm_frames=missing,
        public_detections=public_counts,
        measured_flat_detections=measured_counts,
        proposals=proposals,
        reviews=reviews,
        existing_confirmations=len(seen),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("session", "factory", "report"):
        parser.add_argument(k, type=Path)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    report = audit(args.session, args.factory, args.limit)
    with args.report.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    print("Proposals", len(report["proposals"]))
