"""Compare an observed stack with an earlier exposed table at the same XY.
This is diagnostic evidence only. Identical pose files do not prove a stationary mount.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from scripts.commission_table import digest
from scripts.pickup_check import PickupCheck


def reference(check, folder, xy):
    meta = json.loads((folder / "bundle.json").read_text())
    f = folder / "depth.png"
    if meta["calibration"] != check.s.version or meta["image_sha256"][
        "depth"
    ] != digest(f):
        raise ValueError("Mismatched calibration or depth file")
    depth = cv2.imread(str(f), -1)
    cloud = check.points(depth, check.s.project([[*xy, 0]])[0])
    z = cloud[np.linalg.norm(cloud[:, :2] - xy, axis=1) <= 6, 2]
    if len(z) < 15 or np.ptp(np.percentile(z, [10, 90])) > 6:
        return None
    return float(np.median(z))


def measure(check, folder, live):
    pins = [
        r
        for r in live["pin"]
        if r.get("geometry")
        and r["pose"] == check.s.version
        and r["registration"] == check.registration
    ]
    if len(pins) < 3:
        raise ValueError("Insufficient resolved live pins")
    center = np.median([r["geometry"]["center_mm"] for r in pins], axis=0)
    samples = {
        p.name: reference(check, p, center[:2])
        for p in sorted((folder / "frames").iterdir())
        if (p / "bundle.json").exists()
    }
    valid = [h for h in samples.values() if h is not None]
    if len(valid) < 20:
        raise ValueError("Insufficient reference points")
    med = float(np.median(valid))
    return dict(
        reference_directory=str(folder),
        pose=check.s.version,
        reference_rgb_uv=check.s.project([[*center[:2], 0]])[0].tolist(),
        live_count=len(pins),
        live_xyz_mm=center.tolist(),
        reference_count=len(valid),
        reference_z_mm=med,
        reference_p10_p90_mm=np.percentile(valid, [10, 90]).tolist(),
        relative_height_mm=float(center[2] - med),
        verified=False,
        reference_samples=samples,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("capture", "registration", "observations", "result"):
        p.add_argument(key, type=Path)
    a = p.parse_args()
    row = measure(
        PickupCheck(a.capture / "pose.json", a.registration),
        a.capture,
        json.loads(a.observations.read_text()),
    )
    with a.result.open("x") as file:
        json.dump(row, file, indent=2)
    print({k: v for k, v in row.items() if k != "reference_samples"})
