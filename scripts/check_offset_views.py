"""Compare fixed recovered kinematics against independent marker views. Never activate."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from scripts.fit_wrist_joint_map import marker_world_corners
from scripts.real_arm_model import ARM, RealArmModel
from scripts.recover_right_map import residuals


def compare(model, records, recovery):
    nominal = np.array(recovery["nominal_base_mm"]) / 1000
    model.base = nominal
    model.zero = np.array([recovery["joints"][n]["zero"] for n in ARM])
    residuals(model, records, recovery["calibration_sha256"])
    if len(records) < 3:
        raise ValueError("Need separate validation views")
    world = marker_world_corners(96)
    measured = np.array([r["corners_px"] for r in records])
    states = [model.q(r["raw"]) for r in records]

    # Keep joint zeros and wrist attachment fixed. Test one constant table
    # translation and base yaw. Score each pose with that pose excluded.
    def errors(x, indices):
        rot = Rotation.from_euler("z", -x[3], degrees=True).as_matrix()
        local = nominal + (world - nominal - x[:3] / 1000) @ rot.T
        return np.array(
            [model.project(states[i], local) - measured[i] for i in indices]
        )

    def evaluate(indices):
        return least_squares(
            lambda x: errors(x, indices).ravel(), np.zeros(4), loss="soft_l1", f_scale=3
        ).x

    ids = list(range(len(records)))
    fit = evaluate(ids)
    held = np.stack([errors(evaluate([i for i in ids if i != j]), [j])[0] for j in ids])

    def rms(e):
        return np.sqrt(np.mean(np.sum(e**2, axis=-1), axis=-1)).round(2).tolist()

    return dict(
        views=len(ids),
        nominal_px=rms(errors(np.zeros(4), ids)),
        held_out_px=rms(held),
        diagnostic_xyz_mm_yaw_deg=fit.round(3).tolist(),
        verified=False,
        motion_allowed=False,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    a = parser.parse_args()
    records = [
        json.loads(x) for x in (a.folder / "wrist_right.jsonl").read_text().splitlines()
    ]
    data = json.loads((a.folder / "transfer.json").read_text())
    print(json.dumps(compare(RealArmModel(arm="right"), records, data)))
