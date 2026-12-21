"""Compare independent fixed jaw observations to FK in a closed capture on CPU."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from scripts import stack_height
from scripts.commission_table import digest
from scripts.table_twin import TableTwin, aligned, validated_bundle
from scripts.twin_geometry import raw_cloud, residual
from scripts.verify_twin import stats


def measured_tip(check, depth, pixel):
    """Project native points to a human labeled pixel. Never search around the FK estimate."""
    uv = np.asarray(pixel, float)
    if (
        uv.shape != (2,)
        or not np.isfinite(uv).all()
        or not (0 <= uv[0] < 1280 and 0 <= uv[1] < 720)
    ):
        raise ValueError("Need a fixed jaw landmark in the original RGB image")
    s = check.s
    reg = stack_height.Registration(s.K, cv2.Rodrigues(s.R)[0].ravel(), s.t)
    points = raw_cloud(check, reg, depth, step=1)
    camera = points @ s.R.T + s.t
    valid = camera[:, 2] > 0
    camera = camera[valid]
    if len(camera) == 0:
        raise ValueError("No native depth")
    ray = cv2.undistortPoints(uv.reshape(1, 1, 2), s.K, s.D).reshape(2)
    mask = np.linalg.norm(camera[:, :2] / camera[:, 2, None] - ray, axis=1) < 8 / min(
        s.K[0, 0], s.K[1, 1]
    )
    xyz = points[valid][mask]
    if len(xyz) < 10:
        raise ValueError("Insufficient depth at the reviewed landmark")
    hits = xyz[np.linalg.norm(s.project(xyz) - uv, axis=1) <= 4]
    if len(hits) < 10:
        raise ValueError("Insufficient depth at the reviewed landmark")
    z = hits @ s.R[2] + s.t[2]
    lo, mid, hi = np.percentile(z, [10, 50, 90])
    if hi - lo > 5:
        raise ValueError("Ambiguous depth edge at jaw tip")
    return (np.r_[ray, 1] * mid - s.t) @ s.R, dict(
        depth_samples=len(z), spread_mm=float(hi - lo)
    )


def evaluate(session, factory, labels):
    if not (session / "finished.json").is_file():
        raise ValueError("Use a closed capture")
    twin = TableTwin(SimpleNamespace(debug_path=session, recording=None), factory)
    doc = json.loads(labels.read_text())
    if (
        doc["session"] != twin.meta["id"]
        or twin.meta.get("twin_version") != doc["version"]
        or doc["version"] != twin.cal.version
    ):
        raise ValueError("Need synchronized capture and matching calibration")
    report = dict(
        session=doc["session"],
        version=doc["version"],
        labels_sha256=digest(labels),
        observations={},
        rejected=[],
        summary={},
        motion_allowed=False,
    )
    seen = set()
    for label in doc["observations"]:
        key, side = label["bundle"], label["arm"]
        if (
            not isinstance(key, str)
            or not key.isdecimal()
            or side not in ("left", "right")
            or (key, side) in seen
        ):
            raise ValueError("Invalid or repeated observation")
        seen.add((key, side))
        state = twin.snapshot("frame", key)
        arm = state["arms"].get(side)
        folder = session / "frames" / key
        meta = json.loads((folder / "bundle.json").read_text())
        if (
            label["rgb_sha256"] != meta["rgb_sha256"]
            or not label.get("reviewer")
            or label.get("stationary") is not True
        ):
            raise ValueError("Need reviewed stationary pose and original image hash")
        if not arm or arm["blocks"] or not aligned(int(key), arm):
            raise ValueError("Missing or blocked matched encoder sample")
        source = label["method"]
        extra = {}
        if source == "rgbd":
            _, depth, times, _ = validated_bundle(
                session, key, twin.meta["id"], twin.check.s.version, twin.cal.version
            )
            if not aligned(times["depth"], arm) or (
                state["marker"].get("survey_rms_px") is None
                or state["marker"]["survey_rms_px"] > stack_height.MARKER_MOVED_PX
            ):
                raise ValueError("Timing or camera registration uncertain")
            try:
                xyz, extra = measured_tip(twin.check, depth, label["fixed_tip_px"])
            except ValueError as exc:
                report["rejected"].append(dict(arm=side, bundle=key, reason=str(exc)))
                continue
            extra["fixed_tip_px"] = label["fixed_tip_px"]
            rotation = None
        elif source == "external_survey":
            if (
                not label.get("instrument")
                or not label.get("reference")
                or type(label["stamp_ns"]) is not int
                or not aligned(label["stamp_ns"], arm)
            ):
                raise ValueError(
                    "Need a time matched independent survey with reference"
                )
            xyz = label["table_mm"]
            rotation = label.get("rotation")
            extra.update(
                instrument=label["instrument"],
                reference=label["reference"],
                stamp_ns=label["stamp_ns"],
            )
        else:
            raise ValueError("Only reviewed RGBD or independent survey observations")
        record = dict(
            **residual(arm, xyz, rotation),
            **extra,
            method=source,
            reviewer=label["reviewer"],
            bundle_sha256=digest(folder / "bundle.json"),
        )
        report["observations"].setdefault(key, {})[side] = record
    for side in ("left", "right"):
        report["summary"][side] = {}
        for method in ("rgbd", "external_survey"):
            rows = [
                obs[side]
                for obs in report["observations"].values()
                if side in obs and obs[side]["method"] == method
            ]
            report["summary"][side][method] = dict(
                distance_mm=stats([r["distance_mm"] for r in rows]),
                signed_bias_mm=np.mean([r["delta_mm"] for r in rows], axis=0).tolist()
                if rows
                else None,
                orientation_deg=stats(
                    [
                        r["orientation_deg"]
                        for r in rows
                        if r["orientation_deg"] is not None
                    ]
                ),
            )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("session", "factory", "labels", "report"):
        parser.add_argument(key, type=Path)
    a = parser.parse_args()
    result = evaluate(a.session, a.factory, a.labels)
    with a.report.open("x") as out:
        json.dump(result, out, indent=2, allow_nan=False)
    print(result["summary"])
