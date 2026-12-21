"""Diagnostic only. Replay the measured W01 scene and stop above the tile."""

import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from scripts.audit_wall_sweep import scene
from scripts.real_arm_model import ARM, CPR, RealArmModel
from scripts.web_grasp import solve


def examine(folder):
    report = json.loads((folder / "transfer.json").read_text())
    surfaces = [
        r["geometry"]
        for r in json.loads((folder / "w01/results.json").read_text())
        if r.get("geometry") and r.get("expected_mm") == 28
    ]
    if len(surfaces) < 3:
        raise ValueError("Not enough W01 observations")
    xy = np.array([g["center_mm"][:2] for g in surfaces])
    if np.ptp(xy, axis=0).max() > 4:
        raise ValueError("Inconsistent stack positions")
    x, y = np.median(xy, axis=0)
    yaw = float(np.median([g["yaw_deg"] % 180 for g in surfaces]))
    model = RealArmModel(arm="right")
    model.base = np.asarray(report["nominal_base_mm"]) / 1000
    model.zero = np.array([report["joints"][k]["zero"] for k in ARM])
    model.ranges = {k: report["joints"][k]["overlap"] for k in ARM}
    model.gripper_zero = report["joints"]["gripper"]["zero"]
    m = scene(model, y + 185, False, x, intact=True)
    d = mj.MjData(m)
    start = model.q(report["poses"]["hover_way1"]["candidate_only"])
    f, p = model.jaw_tips(start, model.gripper_zero + CPR)
    angle = 2 * np.arcsin(42 * np.sin(0.5) / (1000 * np.linalg.norm(f - p)))
    for height in (80, 65, 45):
        for sign in (-1, 1):
            trace = []
            entry = dict(
                hover_mm=height,
                sign=sign,
                target=[x, y, 28],
                yaw_deg=yaw,
                nominal_open_raw=round(model.gripper_zero + CPR * angle),
                motion_allowed=False,
                peer_checked=False,
            )
            try:
                planned = solve(
                    model,
                    start,
                    np.array([x, y, 28.0]),
                    yaw,
                    30,
                    sign,
                    None,
                    height,
                    trace=trace,
                    approach_only=True,
                )
                end = trace[0][1][-1]
                entry.update(
                    blocks=planned["blocks"],
                    metrics=planned["worst"],
                    tip_mm=(model.tip(end) * 1000).round(2).tolist(),
                )
                hits = set()
                for q in np.linspace(start, end, 151):
                    model.raw(q)
                    d.qpos[model.qadr] = q
                    d.qpos[m.joint("gripper").qposadr] = angle
                    mj.mj_forward(m, d)
                    for c in d.contact:
                        bodies = [m.geom_bodyid[i] for i in c.geom]
                        if c.dist >= 0 or sorted(bodies) == [0, 1]:
                            continue
                        hits.add(
                            " / ".join(
                                m.geom(i).name or m.body(m.geom_bodyid[i]).name
                                for i in c.geom
                            )
                        )
                entry["contacts"] = sorted(hits)
            except ValueError as exc:
                entry["blocks"] = [str(exc)]
            yield entry


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    for row in examine(parser.parse_args().folder):
        print(json.dumps(row))
