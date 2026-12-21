"""Extract still wrist calibration views from a monitor session. No device IO."""

import argparse
import bisect
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from scripts.commission_table import ROOT, digest


def stable(samples, stamp, keys):
    i = bisect.bisect_left(keys, stamp)
    if i < 3 or i + 3 > len(keys):
        return None
    window = samples[i - 3 : i + 3]
    if max(abs(keys[j] - stamp) for j in range(i - 3, i + 3)) > 500_000_000 or any(
        s["blocks"] for s in window
    ):
        return None
    if any(
        max(s["positions"][k] for s in window) - min(s["positions"][k] for s in window)
        > 5
        for k in window[0]["positions"]
    ):
        return None
    return {
        k: int(np.median([s["positions"][k] for s in window]))
        for k in window[0]["positions"]
    }


def extract(path, stream, arm, output, stride):
    meta = json.loads((path / "session.json").read_text())
    if meta["source"] != "live" or meta["calibration"] != digest(path / "pose.json"):
        raise ValueError("Camera session mismatch")
    lens = ROOT / (
        "configs/wrist_camera.json"
        if arm == "left"
        else "configs/wrist_camera_right.json"
    )
    profile = json.loads(lens.read_text())
    K, D = (
        np.array(profile["camera_matrix"]),
        np.array(profile["distortion_coefficients"]),
    )
    with (stream / (arm + ".jsonl")).open() as f:
        rows = [json.loads(x) for x in f if x.endswith("\n")]
    keys = [s["stamp_ns"] for s in rows]
    if (
        not rows
        or any(s["arm"] != arm for s in rows)
        or any(a >= b for a, b in zip(keys, keys[1:]))
    ):
        raise ValueError("Invalid joint log")
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    detector = cv2.aruco.ArucoDetector(
        cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50), params
    )
    square = 0.048 * np.float64([[-1, 1, 0], [1, 1, 0], [1, -1, 0], [-1, -1, 0]])
    captures = []
    counts = Counter()
    for file in sorted((path / "frames").glob("*/bundle.json"))[::stride]:
        m = json.loads(file.read_text())
        image = file.parent / (arm + ".png")
        if m["session"] != meta["id"] or digest(image) != m["image_sha256"][arm]:
            raise ValueError("Wrong wrist evidence")
        stamp = m["arrival_monotonic_ns"][arm]
        raw = stable(rows, stamp, keys)
        counts["examined"] += 1
        counts["stationary_with_margin"] += int(raw is not None)
        corners, ids, _ = detector.detectMarkers(cv2.imread(str(image)))
        if ids is None or np.count_nonzero(ids == 0) != 1:
            continue
        pts = corners[int(np.flatnonzero(ids.ravel() == 0)[0])].reshape(4, 2)
        if (
            not np.all((pts > 15) & (pts < np.array([1280, 720]) - 15))
            or np.linalg.norm(pts[0] - pts[1]) < 50
        ):
            continue
        counts["visible"] += 1
        if not raw or any(
            max(abs(raw[k] - r["raw"][k]) for k in raw if k != "gripper") < 90
            for r in captures
        ):
            continue
        ok, v, t = cv2.solvePnP(square, pts, K, D, flags=cv2.SOLVEPNP_IPPE_SQUARE)
        if not ok or t[2, 0] <= 0:
            continue
        err = float(
            np.sqrt(
                np.mean(
                    np.sum(
                        (cv2.projectPoints(square, v, t, K, D)[0].reshape(4, 2) - pts)
                        ** 2,
                        axis=1,
                    )
                )
            )
        )
        if not np.isfinite(err) or err > 1:
            continue
        captures.append(
            dict(
                kind="wrist_marker",
                arm=arm,
                raw=raw,
                corners_px=pts.tolist(),
                marker_mm=96,
                rvec=v.ravel().tolist(),
                tvec_m=t.ravel().tolist(),
                reproj_px=err,
                bundle=m["bundle"],
                session=m["session"],
                stamp_ns=stamp,
                lens_sha256=digest(lens),
                camera=meta["devices"][arm],
            )
        )
    with (output / (arm + ".jsonl")).open("x") as f:
        for r in captures:
            print(json.dumps(r), file=f)
    return dict(
        examined=counts["examined"],
        visible=counts["visible"],
        stationary_with_margin=counts["stationary_with_margin"],
        distinct=len(captures),
        verified=False,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("session", "stream", "output"):
        p.add_argument(k, type=Path)
    p.add_argument("--stride", type=int, default=1)
    a = p.parse_args()
    if a.stride < 1:
        p.error("Use a positive stride")
    a.output.mkdir()
    report = {
        arm: extract(a.session, a.stream, arm, a.output, a.stride)
        for arm in ("left", "right")
    }
    (a.output / "summary.json").write_text(json.dumps(report, indent=2))
    print(report)
