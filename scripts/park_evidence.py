"""Offline support and parking assessment. Never enable, release or move a joint."""

import argparse
import json
from pathlib import Path

import numpy as np

from scripts.joint_feedback import check_positions


def static_window(samples, audit, target=None):
    if len(samples) < 16:
        raise ValueError("Need at least 16 samples")
    times = np.asarray([r["stamp_ns"] for r in samples], dtype=np.int64)
    gaps = np.diff(times)
    if (
        gaps.min() <= 0
        or gaps.max() > 500_000_000
        or times[-1] - times[0] < 2_000_000_000
    ):
        raise ValueError("Incomplete time coverage")
    limits = audit["limits"]
    blocks = list(audit["blocks"])
    if any(
        v["Torque_Enable"] or not v["matches_calibration"] or v["Status"]
        for v in audit["motors"].values()
    ):
        raise ValueError("Invalid startup audit")
    for sample in samples:
        if sample["arm"] != audit["arm"] or sample["stamp_ns"] <= audit["monotonic_ns"]:
            raise ValueError("Identity or timestamp mismatch")
        blocks.extend(check_positions(sample["positions"], limits))
    span = {}
    clearance = {}
    for k, (lo, hi) in limits.items():
        q = [row["positions"][k] for row in samples]
        span[k] = max(q) - min(q)
        clearance[k] = min(min(q) - lo, hi - max(q))
        if span[k] > 3:
            blocks.append(k + " changed by more than three counts")
        if target is not None and max(abs(t - target[k]) for t in q) > 3:
            blocks.append(k + " outside recorded pose")
    if target is None:
        blocks.append("No independently surveyed pose")
    return dict(
        arm=audit["arm"],
        duration_s=(int(times[-1]) - int(times[0])) / 1e9,
        samples=len(samples),
        span=span,
        margin_counts=clearance,
        blocks=sorted(set(blocks)),
        verified=False,
        motion_allowed=False,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("audit", "stream", "output"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    result = {}
    for arm in ("left", "right"):
        audit = json.loads((a.audit / f"{arm}.json").read_text())
        with (a.stream / f"{arm}.jsonl").open() as f:
            rows = [json.loads(s) for s in f if s.endswith("\n")]
        result[arm] = static_window(rows[-240:], audit)
    with a.output.open("x") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))
