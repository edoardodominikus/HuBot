"""Read original frame marker measurements from the running camera preview."""

import argparse
import http.client
import json
import re
import time
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np

from scripts.commission_table import Survey
from scripts.d435i_table_pose import TABLE_TO_MARKER, fit


def compare(survey, samples):
    if len(samples) < 20:
        raise ValueError("Fewer than 20 usable marker observations")
    corners = np.asarray([s["marker_corners_px"] for s in samples])
    uv = np.median(corners, axis=0)
    old = np.asarray(survey.raw["marker_corners_px"])
    eyes = 1000 * np.asarray([s["camera_position_in_table_m"] for s in samples])
    candidate = fit(uv, 96, survey.K, survey.D)
    if candidate is None:
        raise ValueError("Invalid median marker pose")
    rms, _, _, camera = candidate
    jitter = float(np.linalg.norm(corners - uv, axis=2).max())
    spread = np.ptp(eyes, axis=0)
    if jitter > 2 or spread.max() > 5:
        raise ValueError("Unstable marker pose")
    return dict(
        camera_shift_mm=(TABLE_TO_MARKER.T @ camera * 1000 - survey.eye)
        .round(3)
        .tolist(),
        max_corner_delta_px=float(np.linalg.norm(uv - old, axis=1).max()),
        jitter_px=jitter,
        spread_mm=spread.tolist(),
        rms_px=rms,
    )


def collect(url, pose):
    s = Survey(pose)
    dest = urlsplit(url)
    if dest.hostname != "127.0.0.1" or not re.fullmatch(
        "/debug/[a-zA-Z0-9_-]+/", dest.path
    ):
        raise ValueError("Use a local preview URL")
    seen = set()
    samples = []
    for _ in range(35):
        conn = http.client.HTTPConnection("127.0.0.1", dest.port, timeout=3)
        try:
            conn.request("GET", dest.path + "rgb")
            row = json.load(conn.getresponse())
        finally:
            conn.close()
        m = row.get("marker")
        stamp = row.get("arrival_ns")
        if (
            m
            and stamp not in seen
            and 0 <= time.monotonic_ns() - stamp < 500_000_000
            and m["marker_id"] == 0
            and m["marker_black_width_mm"] == 96
            and np.allclose(m["camera_matrix"], s.K)
            and np.allclose(m["distortion_coefficients"], s.D)
        ):
            samples.append(m)
            seen.add(stamp)
        if len(samples) == 30:
            break
        time.sleep(0.075)
    result = dict(
        camera_pose=s.version, frames=len(samples), motion_allowed=False, verified=False
    )
    try:
        result.update(compare(s, samples))
    except ValueError as error:
        result["block"] = str(error)
    print(json.dumps(result, indent=2))
    result.update(samples=samples, stamps_ns=sorted(seen))
    path = Path("outputs/integration") / f"live_marker_{time.time_ns()}.json"
    with path.open("x") as file:
        json.dump(result, file, indent=2)
    print(path)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("url")
    p.add_argument("pose", type=Path)
    a = p.parse_args()
    collect(a.url, a.pose)
