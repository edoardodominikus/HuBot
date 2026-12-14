"""Join the existing EpisodeRecorder arm_state schema to native image bundles."""

import argparse
import json
from bisect import bisect_right
from pathlib import Path

from scripts.commission_table import digest
from scripts.physical_session import atomic, read_json


def align(raw, stamps):
    if (
        raw["clock"] != "time.monotonic"
        or raw["columns"] != ["t", "src", "pos", "goal"]
        or len(raw["joints"]) != 6
        or "gripper" not in raw["joints"]
    ):
        raise ValueError("Unexpected telemetry schema")
    rows = raw["rows"]
    times = [r[0] for r in rows]
    if not rows or times != sorted(times):
        raise ValueError("Empty or reversed telemetry")
    out = []
    for stamp in stamps:
        i = bisect_right(times, stamp) - 1
        if i < 0 or stamp - times[i] > 0.080:
            out.append(None)
            continue
        t, src, pos, goal = rows[i]
        if len(pos) != 6 or len(goal) != 6:
            raise ValueError("Six joint fields required")
        out.append(
            dict(
                t=t,
                age_ms=round((stamp - t) * 1000, 2),
                source=src,
                position_raw=dict(zip(raw["joints"], pos)),
                command_raw=dict(zip(raw["joints"], goal)),
            )
        )
    return out


def export(path, files):
    meta = read_json(path / "session.json")
    if meta["source"] != "live" or not (path / "finished.json").exists():
        raise ValueError("Use a closed physical capture")
    if files["left"].samefile(files["right"]):
        raise ValueError("Need two independent arm streams")
    bundles = [read_json(f) for f in sorted((path / "frames").glob("*/bundle.json"))]
    stamps = [r["arrival_monotonic_ns"]["rgb"] / 1e9 for r in bundles]
    sources = {k: read_json(f) for k, f in files.items()}
    for side, raw in sources.items():
        if raw.get("session") != meta["id"] or raw.get("arm") != side:
            raise ValueError("Require session and arm tags from recording host")
    result = {side: align(raw, stamps) for side, raw in sources.items()}
    if not all(any(data) for data in result.values()):
        raise ValueError("Missing overlapping telemetry")
    turns = read_json(path / "turn.json", {}).get("records", [])
    by_key = {r["observation"]: r for r in turns}
    with (path / "samples.jsonl").open("x") as f:
        for i, b in enumerate(bundles):
            k = b["bundle"]
            if b["session"] != meta["id"]:
                raise ValueError("Wrong session")
            item = dict(
                **b,
                images={
                    n: f"frames/{k}/{n}.png" for n in ("rgb", "depth", "left", "right")
                },
                arms={a: rows[i] for a, rows in result.items()},
                annotation=by_key.get(k),
            )
            f.write(json.dumps(item) + "\n")
    atomic(
        path / "feedback.json",
        dict(
            sources={k: digest(f) for k, f in files.items()},
            samples=len(bundles),
            missing={k: v.count(None) for k, v in result.items()},
            last={k: v[-1] for k, v in result.items()},
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("session", type=Path)
    for a in ("left", "right"):
        p.add_argument("--" + a, required=True, type=Path)
    args = p.parse_args()
    export(args.session, dict(left=args.left, right=args.right))
