"""Offline swept SO101 geometry against a connected wall, no motor transport.

Checks modeled robot collisions only. A slid tile is a hypothetical new
start pose. No friction, payload retention, peer arm or contact proof.
"""

import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from demos.lack_replay_layout import PLAYER_BUFFER
from scripts.real_arm_model import CPR, ROOT, RealArmModel
from scripts.web_grasp import solve


def scene(model, inset, thin, first_x=-53, *, intact=False):
    spec = mj.MjSpec.from_file(str(ROOT / "assets/robots/robotstudio_so101/so101.xml"))

    def box(name, xyz, size):
        spec.worldbody.add_geom(
            name=name,
            type=mj.mjtGeom.mjGEOM_BOX,
            pos=np.array(xyz) / 1000 - model.base,
            size=np.array(size) / 2000,
        )

    for i in range(12):
        box(
            f"W{i + 1:02}",
            [first_x + 22 * i, -185 + inset, 7 if i == 0 and not intact else 14],
            [22, 30, 14 if i == 0 and not intact else 28],
        )
    for i in range(16):
        box(f"H{i + 1:02}", [-104, -184 + 23 * i, 15], [14, 22, 30])
    box("paper", [0, 0, -6], [550, 550, 12])
    m = spec.compile()
    if thin:
        for i in range(m.ngeom):
            g = m.geom(i)
            if "jaw_box" in g.name and g.size[0] <= 0.0011:
                g.size[0] *= 0.5
    return m


def sweep(
    model, m, start, width, sign, inset, slide, first_x=-53, hover=65, buffer_mm=None
):
    d = mj.MjData(m)
    target = np.array([first_x - slide, -185.0 + inset, 28.0])
    trace = []
    result = solve(
        model,
        start,
        target,
        90,
        width,
        sign,
        np.r_[np.array(PLAYER_BUFFER) * 1000 if buffer_mm is None else buffer_mm, 0],
        hover,
        trace=trace,
    )

    # Nominal tip separation, not encoder calibration.
    def opening(mm):
        return 2 * np.arcsin(mm / diameter)

    f, p = model.jaw_tips(start, model.gripper_zero + model.gripper_sign * CPR)
    diameter = np.linalg.norm(f - p) * 1000 / np.sin(0.5)
    gap = opening(width + 12)
    closed = opening(width)

    def stages():
        for stage, samples in trace:
            for q in samples:
                yield (
                    stage,
                    q,
                    closed if stage in ("Lift", "Transport", "Place") else gap,
                )
            if stage in ("Grab", "Place"):
                values = np.linspace(gap, closed, 21)
                for a in values if stage == "Grab" else values[::-1]:
                    yield ("Close" if stage == "Grab" else "Open"), samples[-1], a

    hits = {}
    margin = set()
    for stage, q, a in stages():
        d.qpos[model.qadr] = q
        d.qpos[m.joint("gripper").qposadr] = a
        try:
            model.raw(q)
        except ValueError as e:
            margin.add(str(e).split()[0])
        mj.mj_forward(m, d)
        for c in d.contact:
            for i, j in (c.geom, c.geom[::-1]):
                if m.geom_bodyid[i] == 0 and m.geom_bodyid[j] > 1 and c.dist < 0:
                    label = m.geom(i).name + " / " + m.body(m.geom_bodyid[j]).name
                    contact = hits.setdefault(stage, {})
                    contact[label] = max(
                        contact.get(label, 0), round(-1000 * c.dist, 3)
                    )
    return dict(
        target_mm=target.tolist(),
        hover_mm=hover,
        inset_mm=inset,
        pre_slide_mm=slide,
        width_mm=width,
        sign=sign,
        issues=result["blocks"],
        worst=result["worst"],
        margin=sorted(margin),
        penetration_mm=hits,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("survey", "audit", "output"):
        parser.add_argument(arg, type=Path)
    parser.add_argument(
        "--measured",
        type=Path,
        help="JSON list of end stack probes. Use median XY and nominal double height.",
    )
    a = parser.parse_args()
    model = RealArmModel(arm="right")
    model.base = (
        np.array(
            json.loads(a.survey.read_text())["arms"]["right"]["nominal_table_from_base"]
        )[:3, 3]
        / 1000
    )
    start = model.q(
        {
            k: v["Present_Position"]
            for k, v in json.loads(a.audit.read_text())["motors"].items()
        }
    )
    with a.output.open("x") as out:
        first_x = -53
        offset = 0
        if a.measured:
            rows = json.loads(a.measured.read_text())
            centers = [
                row["geometry"]["center_mm"][:2]
                for row in rows
                if row.get("geometry")
                and row["pose"] == json.loads(a.survey.read_text())["calibration"]
                and row.get("expected_mm") == 28
            ]
            if len(centers) < 3 or np.ptp(centers, axis=0).max() > 4:
                raise ValueError("Need three consistent XY measurements")
            first_x, y = np.median(centers, axis=0)
            offset = y + 185
        for shift, slide, thin in [
            (0, 0, False),
            (10, 0, False),
            (30, 0, False),
            (0, 12, False),
            (0, 0, True),
        ]:
            inset = offset + shift
            m = scene(model, inset, thin, first_x)
            for width in (22, 30):
                for sign in (-1, 1):
                    for hover in (45, 65, 80):
                        try:
                            row = sweep(
                                model,
                                m,
                                start,
                                width,
                                sign,
                                inset,
                                slide,
                                first_x,
                                hover,
                            )
                        except ValueError as exc:
                            row = dict(
                                inset_mm=inset,
                                pre_slide_mm=slide,
                                hover_mm=hover,
                                width_mm=width,
                                sign=sign,
                                issues=[str(exc)],
                                incomplete=True,
                            )
                        print(
                            json.dumps(
                                dict(
                                    **row,
                                    thin_proxy=thin,
                                    source="simulation",
                                    motion_allowed=False,
                                )
                            ),
                            file=out,
                            flush=True,
                        )
