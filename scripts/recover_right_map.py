"""Offline STS3215 coordinate change and independent wrist reprojection. No activation."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import yaml

from scripts.fit_wrist_joint_map import marker_world_corners, measured_camera_position
from scripts.real_arm_model import ARM, ROOT, WS, RealArmModel


def transfer(mapping, old, new, limits, pre, post):
    # LeRobot 0.7 STS3215 definition: present = actual - homing_offset.
    # No modulo or scaling: reject discontinuous domains and preserve directions.
    keys = {*ARM, "gripper"}
    for group in (old, new, mapping["joints"], limits, pre, post):
        if set(group) != keys:
            raise ValueError("Incomplete joint inventory")
    result = {}
    for name, j in mapping["joints"].items():
        a, b = old[name], new[name]
        if (
            a["id"] != b["id"]
            or a["drive_mode"] != 0
            or b["drive_mode"] != 0
            or j["sign"] not in (-1, 1)
            or any(j[k] != a[k] for k in ("range_min", "range_max"))
        ):
            raise ValueError(f"{name} mapping provenance mismatch")
        for row in (pre[name], post[name]):
            if (
                row["model_number"] != 777
                or row["id"] != a["id"]
                or row["Phase"] != pre[name]["Phase"]
                or row["status"] != "PASS"
            ):
                raise ValueError(f"{name} motor, phase or audit mismatch")
        delta = a["homing_offset"] - b["homing_offset"]
        lo, hi = limits[name]
        if not a["range_min"] <= lo < hi <= a["range_max"]:
            raise ValueError(f"{name} old review not contained in source calibration")
        lower = max(lo, lo + delta, b["range_min"])
        upper = min(hi, hi + delta, b["range_max"])
        if lower >= upper:
            raise ValueError(f"{name} no continuous overlap")
        result[name] = dict(
            delta=delta,
            sign=j["sign"],
            zero=j["raw_at_zero"] + delta,
            old_offset=a["homing_offset"],
            new_offset=b["homing_offset"],
            overlap=[lower, upper],
            new_range=[b["range_min"], b["range_max"]],
        )
    return result


def residuals(model, records, key):
    rows = []
    for r in records:
        if (
            r.get("arm") != "right"
            or r.get("calibration_sha256") != key
            or r["marker_mm"] != 96
            or r.get("device") != records[0]["device"]
        ):
            raise ValueError("Incompatible wrist record")
        q = model.q(r["raw"])
        R, p = model.camera(q)
        world = marker_world_corners(96)
        if np.any(((world - p) @ R)[:, 2] <= 0):
            raise ValueError("Marker behind predicted camera")
        errors = model.project(q, world) - np.asarray(r["corners_px"])
        rows.append(
            dict(
                time=r["timestamp_utc"],
                corner_rms_px=float(np.sqrt(np.mean(np.sum(errors**2, axis=1)))),
                camera_delta_mm=((p - measured_camera_position(r)) * 1000)
                .round(2)
                .tolist(),
                observation_rms_px=r["reproj_px"],
            )
        )
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--views", type=Path)
    ap.add_argument("--audit", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    a = ap.parse_args()

    def read(path):
        return json.loads(path.read_bytes())

    def motors(name):
        data = read(WS / "diagnostics" / f"motion-preflight-{name}.json")
        return {x["name"]: x for x in data["motors"]}

    mapping = yaml.safe_load((ROOT / "configs/real_joint_map_right.yaml").read_bytes())
    before = WS / "calibration_backups/20261214T094145_819316Z/1/so101_right.json"
    after = WS / "configs/calibration/so101_right.json"
    key = hashlib.sha256(after.read_bytes()).hexdigest()
    audit = read(a.audit)
    if (
        audit["arm"] != "right"
        or audit["calibration_sha256"] != key
        or not all(m["matches_calibration"] for m in audit["motors"].values())
    ):
        raise ValueError("Require matching right motor audit")
    # Use the original profile that matches the old encoder frame.
    profile = read(WS / "configs/right/motion.json.bak-20261214T101932_775968Z")
    joints = transfer(
        mapping,
        read(before),
        read(after),
        profile["validated_ranges_raw"],
        motors("20261214T094124Z"),
        motors("20261214T094512Z"),
    )
    model = RealArmModel(arm="right")
    model.zero = np.array([joints[n]["zero"] for n in ARM])
    model.ranges = {n: joints[n]["overlap"] for n in ARM}
    model.gripper_zero = joints["gripper"]["zero"]
    records = (
        [json.loads(line) for line in a.views.read_text().splitlines() if line.strip()]
        if a.views
        else []
    )
    result = dict(
        verified=False,
        motion_allowed=False,
        calibration_sha256=key,
        audit=str(a.audit),
        source_sha256=hashlib.sha256(before.read_bytes()).hexdigest(),
        joints=joints,
        old_base_mm=(model.base * 1000).tolist(),
        old_base_errors=residuals(model, records, key),
    )
    model.base = np.array([-252.635, -185.0, 2.4]) / 1000
    result["nominal_base_mm"] = (model.base * 1000).tolist()
    result["nominal_errors"] = residuals(model, records, key)
    result["poses"] = {}
    for name, pose in read(WS / "configs/right/poses.json").items():
        # Poses tagged with this calibration are already in the new numbering (2026-12-14).
        shifted = pose.get("calibration_sha256") != key
        q = {n: pose["raw"][n] + (joints[n]["delta"] if shifted else 0) for n in ARM}
        blocks = [
            n
            for n in ARM
            if not model.ranges[n][0] + 30 <= q[n] <= model.ranges[n][1] - 30
        ]
        result["poses"][name] = dict(
            candidate_only=q,
            outside_margin=blocks,
            fixed_tip_mm=(model.tip(model.q(q)) * 1000).round(2).tolist(),
        )
    with a.output.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
