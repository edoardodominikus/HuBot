"""Summarize a camera recording and optional compatible controller logs on CPU.
No simulator steps, device access, model inference, or changes to the recording.
"""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from scripts.table_twin import TableTwin, controller_sample


def stats(values):
    if not values:
        return None
    v = np.asarray(values, float)
    return dict(
        n=len(v),
        mean=round(float(v.mean()), 4),
        median=round(float(np.median(v)), 4),
        p95=round(float(np.percentile(v, 95)), 4),
        max=round(float(v.max()), 4),
    )


def evaluate(path, registration, archive, runs, native_count, profiles=()):
    t = TableTwin(
        SimpleNamespace(debug_path=path, recording=None, twin_profiles=profiles),
        registration,
        archive,
        runs,
    )
    report = dict(
        version=t.cal.version,
        manifest=t.cal.info,
        session=t.meta["id"],
        archive_sha256=getattr(t, "archive_hash", None),
        runs={},
        frames=[],
    )
    for ri, (name, side, events, sha) in enumerate(t.runs):
        err = []
        qerr = []
        replies = 0
        for i, e in enumerate(events):
            if not controller_sample([e]):
                continue
            replies += 1
            a = t.snapshot("run", run=ri, index=i)["arms"][side]
            if "tracking_mm" in a:
                err.append(a["tracking_mm"])
                qerr.append(
                    max(abs(j.get("error_raw", 0)) for j in a["joints"].values())
                )
        report["runs"][name] = dict(
            sha256=sha,
            arm=side,
            replies=replies,
            command_to_reply_fk_mm=stats(err),
            largest_joint_error_counts=stats(qerr),
        )
    print(report["runs"], flush=True)
    for kind, keys in [
        (
            "native",
            sorted(
                p.stem
                for p in (path / "detections").glob("*.json")
                if p.stem not in t.archive
            )[:native_count],
        ),
        ("archive", sorted(t.archive)),
    ]:
        for key in keys:
            j = t.snapshot("frame", key)
            json.dumps(j, allow_nan=False)
            n = len(t.assets[j["asset"]]["cloud"])
            assert (
                n == sum(j["cloud"].values()) * 12
                and not j["motion_allowed"]
                and all(not pose.get("unaligned") for pose in j["arms"].values())
            )
            report["frames"].append(
                dict(
                    key=key,
                    mode=kind,
                    build_ms=j["build_ms"],
                    bytes=n,
                    marker_rms_px=j["marker"]["rms_px"],
                    survey_rms_px=j["marker"].get("survey_rms_px"),
                    points=j["cloud"],
                    fit=j["registration"]["fitted"],
                    fusion_ms=j["fusion_ms"],
                    conflicts=sum(1 for r in j["walls"].values() if r.get("conflict")),
                    yolo=sum(1 for r in j["tiles"] if r["visibility"] == "observed"),
                )
            )
            if len(report["frames"]) % 10 == 0:
                print(len(report["frames"]), flush=True)
        rows = [f for f in report["frames"] if f["mode"] == kind]
        report[kind] = {
            k: stats([f[k] for f in rows if f[k] is not None])
            for k in (
                "build_ms",
                "marker_rms_px",
                "survey_rms_px",
                "bytes",
                "fusion_ms",
                "conflicts",
                "yolo",
            )
        }
        print(kind, report[kind], flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", type=Path)
    parser.add_argument("registration", type=Path)
    parser.add_argument("report", type=Path)
    parser.add_argument("--archive", type=Path)
    parser.add_argument(
        "--twin-profile", nargs=2, action="append", metavar=("ARM", "FILE")
    )
    parser.add_argument("--run", type=Path, action="append", default=[])
    parser.add_argument("--native-count", type=int, default=24)
    args = parser.parse_args()
    if args.native_count < 0 or args.report.exists():
        parser.error("Choose a new report path and nonnegative sample count")
    result = evaluate(
        args.session,
        args.registration,
        args.archive,
        args.run,
        args.native_count,
        args.twin_profile,
    )
    with args.report.open("x") as out:
        json.dump(result, out, indent=2, allow_nan=False)
        out.write("\n")
