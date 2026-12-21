"""The robot's draw on the simulated connected wall table (2026-12-15): right arm wall slot -> B (grasp_tile,
website click path), then left arm B -> flip spot T -> flipped to stand facing the robot (flip_tile, layout
click start, left wrist size fit). Same table, same simulator, in sequence.

  MUJOCO_GL=egl python -m demos.connected_draw [--slot W01] [--layer upper] [--b-shift DX DY] [--error-mm ...]

--b-shift moves the transfer spot from the printed B (what-if: B sits about 14 mm from the standing hand).
"""

import argparse
import json
from pathlib import Path

import numpy as np

from demos.connected_flip import flip_args, layout_flip_class
from demos.connected_slice import click_target, post_deal, run_pick
from scripts import connected_sim as cs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--slot", default="W01")
    ap.add_argument("--layer", default="upper")
    ap.add_argument("--b-shift", type=float, nargs=2, default=[0.0, 0.0])
    ap.add_argument("--error-mm", type=float, nargs=3, default=None, help="right arm TRUE base minus believed, mm")
    ap.add_argument("--left-error-mm", type=float, nargs=3, default=None)
    ap.add_argument("--place-yaw", type=float, default=None, help="right arm: set the tile in B with its long side at this angle")
    ap.add_argument("--release-extra", type=float, default=None,
                    help="right arm: open only this many mm wider than the tile to let go (default: fully open)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=cs.OUT / "draw")
    a = ap.parse_args()
    err = {}
    if a.error_mm:
        err["right"] = dict(base_mm=a.error_mm)
    if a.left_error_mm:
        err["left"] = dict(base_mm=a.left_error_mm)
    shift = np.asarray(a.b_shift, float)
    tag = f"{a.slot}{a.layer[0]}_B{shift[0]:+.0f}{shift[1]:+.0f}" + ("" if a.place_yaw is None else f"_yaw{a.place_yaw:.0f}") + \
        ("" if a.release_extra is None else f"_rel{a.release_extra:.0f}") + ("_err" if err else "") + \
        (f"_{cs.layout_variant.name()}" if cs.layout_variant.name() else "")
    sim = cs.ConnectedSim(post_deal(a.seed), truth_error=err or None, out=a.out / tag)
    cs.set_active(sim)
    name = a.slot + ("u" if a.layer == "upper" else "l")
    i = sim.tile_index(name)
    dest = cs.CELLS["B"]["xy"] + shift      # the printed B (a layout variant may move it)
    report = dict(slot=a.slot, layer=a.layer, b_xy=dest.tolist(), truth_error=err or None, steps=[])

    # 1. right arm: wall -> B
    row = click_target(sim, a.slot, a.layer)
    sim.note(f"RIGHT: website click {row['layout']['slot']} {row['layout']['layer']} -> transfer spot {dest.round(0).tolist()}")
    job, res = run_pick(sim, "right", row, dest, place_yaw_deg=a.place_yaw, release_extra_mm=a.release_extra)
    st1 = sim.tile_state(i)
    ok1 = res["stopped"] is None and np.linalg.norm(np.array(st1["xyz_mm"][:2]) - dest) <= 8 and st1["state"] == "down"
    report["steps"].append(dict(step="right wall->B", ok=bool(ok1), result=res, tile=st1))

    # 2. left arm: B -> T flip
    ok2 = False
    if ok1:
        from types import SimpleNamespace

        from demos.connected_flip import click_free  # noqa: F401  (same click path)
        from scripts.layout_target import locate
        cls = layout_flip_class()
        from detect_tile import TableView
        pin = sim.overhead_survey.project([[*dest, 14.0]]).reshape(2)
        cls.row = locate(SimpleNamespace(s=sim.overhead_survey), sim.render("overhead"), None,
                         (int(round(pin[0])), int(round(pin[1]))), "lower")
        sim.note(f"LEFT: click on the transfer spot: {cls.row['geometry']['center_mm']} ({cls.row['layout']['source']})")
        job2 = cls(flip_args(spot=list(cs.CELLS["T"]["xy"])), sim.belief["left"], TableView(cs.SURVEY_POSE),
                   (cs.SimFeed(sim, "overhead"), cs.SimFeed(sim, "left")))

        def answer(prompt, keys):
            return next((k for k in ("c", "h", "r") if k in keys), None)

        cs.operate(job2, answer)
        statuses = [e["status"] for e in job2.events if "status" in e]
        res2 = dict(run=str(job2.out), stopped=next((s for s in statuses if s.startswith("STOPPED")), None),
                    statuses=statuses, robot_s=round(sim.clock, 1))
        st2 = sim.tile_state(i)
        face = sim.tile_pose(i)[1][:, 2]
        ok2 = res2["stopped"] is None and st2["state"] == "stand" and face[0] < -0.9 and \
            np.linalg.norm(np.array(st2["xyz_mm"][:2]) - cs.CELLS["T"]["xy"]) < 25
        report["steps"].append(dict(step="left B->T flip", ok=bool(ok2), result=res2, tile=st2,
                                    face_dir=face.round(3).tolist()))
    report.update(success=bool(ok1 and ok2 and not sim.disturbed), disturbed=sim.disturbed, notes=sim.notes,
                  robot_s=round(sim.clock, 1),
                  simplifications="kinematic tiles; flip = hinge model about the far bottom edge (validated in the "
                                  "physics sim); jaw balls only in the grip logic, not in the collision shapes")
    (sim.out / "report.json").write_text(json.dumps(report, indent=1, default=float) + "\n")
    video = sim.write_video(sim.out / f"draw_{tag}.mp4")
    print(json.dumps(dict(success=report["success"], steps=[(s["step"], s["ok"], s["result"]["stopped"]) for s in report["steps"]],
                          disturbed=sim.disturbed, tile=sim.tile_state(i), robot_s=report["robot_s"], video=str(video)),
                     indent=1, default=float))


if __name__ == "__main__":
    main()
