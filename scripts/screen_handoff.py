"""Offline sequential right delivery / left acquisition. Does not certify clearance."""

import argparse
import json
from pathlib import Path

import numpy as np

from scripts.audit_wall_sweep import scene, sweep
from scripts.discard_layout import positions
from scripts.real_arm_model import RealArmModel
from scripts.web_grasp import solve


def screen(survey, audit, point):
    models = {}
    for side in ("right", "left"):
        model = RealArmModel(arm=side)
        model.base = (
            np.array(survey["arms"][side]["nominal_table_from_base"])[:3, 3] / 1000
        )
        readings = json.loads((audit / (side + ".json")).read_text())["motors"]
        start = model.q({k: v["Present_Position"] for k, v in readings.items()})
        models[side] = (model, start)
    x, y = point
    robot, q = models["right"]
    obstacle = scene(robot, 185 + y, False, x)
    other, initial = models["left"]
    for bx in (-68, -50, -30, -10):
        for by in (-90, -70, -50):
            row = dict(
                source="simulation",
                motion_allowed=False,
                buffer_mm=[bx, by],
                source_mm=[x, y],
                unavailable_if_occupied=[
                    key
                    for key, l, b, w, h in positions()
                    if abs(b - 275 - bx) < 11 + h / 2 and abs(275 - l - by) < 15 + w / 2
                ],
            )
            try:
                right = sweep(robot, obstacle, q, 30, -1, 185 + y, 0, x, 45, [bx, by])
                row["right"] = right
                if not right["issues"] and not right["penetration_mm"]:
                    row["left"] = []
                    for width in [22, 30]:
                        for sign in [-1, 1]:
                            lift = solve(
                                other,
                                initial,
                                np.array([float(bx), by, 14]),
                                90,
                                width,
                                sign,
                                None,
                                45,
                            )
                            row["left"].append(
                                dict(
                                    width=width,
                                    sign=sign,
                                    issues=lift["blocks"],
                                    worst=lift["worst"],
                                )
                            )
            except ValueError as exc:
                row["incomplete"] = str(exc)
            yield row


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("survey", "audit", "probes", "output"):
        p.add_argument(key, type=Path)
    a = p.parse_args()
    survey = json.loads(a.survey.read_text())
    samples = [
        d["geometry"]["center_mm"][:2]
        for d in json.loads(a.probes.read_text())
        if d.get("geometry")
        and d["pose"] == survey["calibration"]
        and d["expected_mm"] == 28
    ]
    if len(samples) < 3 or np.ptp(samples, axis=0).max() > 4:
        raise ValueError("Need three consistent W01 top measurements")
    with a.output.open("x") as out:
        for row in screen(survey, a.audit, np.median(samples, axis=0)):
            print(json.dumps(row), file=out)
            if "left" in row:
                print(row)
