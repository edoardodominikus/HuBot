"""Left arm: the face-down tile in B -> flip spot T -> flipped to stand facing the robot, with the real
flip_tile.Flip (overhead classical detector through TableView on the live survey pose, left wrist camera
alignment, ball pinch, flip arc) on the simulated connected wall table. 2026-12-15.

  MUJOCO_GL=egl python -m demos.connected_flip [--yaw 132] [--error-mm dx dy dz]
"""

import argparse
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from demos.connected_slice import post_deal
from scripts import connected_sim as cs


def flip_args(**kw):
    import scripts.flip_tile as ft
    import scripts.stand_tile as st
    a = SimpleNamespace(tile=[30.0, 22.0, 14.0], spot=None, pins_fitted=True, pinch_cap=ft.PINCH_CAP_PCT,
                        pinch_squeeze=ft.PINCH_SQUEEZE, end_deg=ft.END_DEG, grip_in=ft.GRIP_IN * 1000, mode="arc",
                        auto=False, record=False, loop=0, loop_radius=15.0, loop_yaw=8.0, seed=None, no_record=True,
                        confirm_steps=False, no_stream=False, table_calibration=cs.SURVEY_POSE, target=None,
                        plane_offset=None, tilt_height=None, hold_torque=50.0, relocate_grip=st.FETCH_GRIP_PCT,
                        hold_squeeze=st.HOLD_SQUEEZE, arm="left", selected=None, place_mm=None)
    a.dry_run, a.grasp, a.open_raw, a.tile_width = False, True, st.OPEN_RAW, a.tile[1]
    a.grip_torque, a.grip_squeeze = a.pinch_cap, 0
    for k, v in kw.items():
        setattr(a, k, v)
    return a


def layout_flip_class():
    import scripts.flip_tile as ft

    class LayoutFlip(ft.Flip):
        """Flip whose start tile comes from a click on the printed layout (layout_target.locate, as the website
        does for a free tile: centre and angle from RGB edges), not from the classical overhead detector, which
        mis-detects on the printed sheet (2026-12-15: a 51 x 20 mm 'tile' at (-149, 125) while the tile was in B).
        The fetch then re-measures it with the left wrist camera before gripping, as on the real arm."""
        row = None

        def wait_for_tile(self):
            g = self.row["geometry"]
            xy = np.array(g["center_mm"][:2], float) / 1000
            yaw = None if g["yaw_deg"] is None else float(g["yaw_deg"])
            if yaw is None:
                # No angle from the overhead RGB (a face-down tile on the print): start from an angle the relocate
                # can plan; the fetch measures the real angle with the wrist camera above the tile and re-plans.
                q_ht = self.model.q(self.poses["hover_test"]["raw"])
                q0, self.q = self.q, (self.q if self.q is not None else q_ht)
                try:
                    for guess in (0.0, 45.0, 90.0, 135.0):
                        try:
                            self.plan_fetch(xy, guess, self.flip_spot, q_ht)
                            yaw = guess
                            break
                        except ft.gt.Halt:
                            continue
                finally:
                    self.q = q0
                if yaw is None:
                    raise ft.gt.Halt("no relocate grip plans for any angle at the clicked tile")
                self.log({"start_angle_guess_deg": yaw})
            tile = dict(x_mm=g["center_mm"][0], y_mm=g["center_mm"][1], yaw_deg=yaw, size_mm=[30.0, 22.0])
            self.log({"layout_click": self.row})
            if np.linalg.norm(xy - self.flip_spot) <= ft.SPOT_TOL and abs((yaw + 90) % 180 - 90) <= ft.YAW_TOL_DEG:
                return tile, xy
            self.fetch_from = (xy, yaw)
            self.log({"overhead_tile": tile, "fetch": True, "flip_spot_mm": (self.flip_spot * 1000).round(1).tolist()})
            return tile, self.flip_spot.copy()

    return LayoutFlip


def click_free(sim, cell, xy=None):
    from scripts.layout_target import locate
    xy = cs.CELLS[cell]["xy"] if xy is None else xy
    pin = sim.overhead_survey.project([[*xy, 14.0]]).reshape(2)
    return locate(SimpleNamespace(s=sim.overhead_survey), sim.render("overhead"), None,
                  (int(round(pin[0])), int(round(pin[1]))), "lower")


def run_flip(sim, source="B", spot=None):
    cs.set_active(sim)            # before any real motion class is imported or built
    spot = list(cs.CELLS["T"]["xy"]) if spot is None else spot   # the printed T (a layout variant may move it)
    cls = layout_flip_class()     # imports flip_tile, which puts scripts/ on the path
    from detect_tile import TableView

    view = TableView(cs.SURVEY_POSE)
    cls.row = click_free(sim, source, spot if source == "T" else None)
    sim.note(f"click on {source}: tile at {cls.row['geometry']['center_mm']} yaw {cls.row['geometry']['yaw_deg']} "
             f"({cls.row['layout']['source']})")
    job = cls(flip_args(spot=spot), sim.belief["left"], view, (cs.SimFeed(sim, "overhead"), cs.SimFeed(sim, "left")))

    def answer(prompt, keys):
        if "c" in keys:
            return "c"
        if "h" in keys:
            return "h"
        if "r" in keys:
            return "r"
        return None

    t0 = time.time()
    cs.operate(job, answer)
    statuses = [e["status"] for e in job.events if "status" in e]
    return job, dict(run=str(job.out), statuses=statuses, wall_s=round(time.time() - t0, 1), robot_s=round(sim.clock, 1),
                     stopped=next((s for s in statuses if s.startswith("STOPPED")), None))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--yaw", type=float, default=None, help="long axis of the tile, deg (default: 132 in B, where the "
                    "right arm left it; 0 at T, where the relocate leaves it)")
    ap.add_argument("--spot", type=float, nargs=2, default=None,
                    help="flip spot (mm, table frame) instead of the printed T; with --at T the tile starts there")
    ap.add_argument("--at", default="B", help="start cell: B (fetch first) or T (the flip spot: the flip itself)")
    ap.add_argument("--error-mm", type=float, nargs=3, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=cs.OUT / "flip")
    a = ap.parse_args()
    tiles = post_deal(a.seed)
    w = next(t for t in tiles if t["name"] == "W01u")
    if a.yaw is None:
        a.yaw = 132.0 if a.at == "B" else 0.0
    start = np.asarray(a.spot, float) if (a.spot and a.at == "T") else cs.CELLS[a.at]["xy"]
    w.update(xy=start, z=7.0, yaw=a.yaw)     # where the right arm (B) or the relocate (T) put it
    err = {"left": dict(base_mm=a.error_mm)} if a.error_mm else None
    tag = f"{a.at}_yaw{a.yaw:.0f}" + (f"_spot{a.spot[0]:.0f}_{a.spot[1]:.0f}" if a.spot else "") + ("_err" if err else "")
    sim = cs.ConnectedSim(tiles, truth_error=err, out=a.out / tag)
    i = sim.tile_index("W01u")
    job, res = run_flip(sim, a.at, spot=a.spot)
    after = sim.tile_state(i)
    T = np.asarray(a.spot, float) if a.spot else cs.CELLS["T"]["xy"]
    face = sim.tile_pose(i)[1][:, 2]
    ok = res["stopped"] is None and after["state"] == "stand" and face[0] < -0.9 and \
        np.linalg.norm(np.array(after["xyz_mm"][:2]) - T) < 25
    report = dict(result=res, tile_after=after, face_dir=face.round(3).tolist(), T_xy=list(T), success=bool(ok),
                  notes=sim.notes, truth_error=err,
                  simplifications="kinematic tiles; the flip uses a hinge model (tile turns about its far bottom edge "
                                  "while the ball pinch stays on it), validated separately in the physics sim")
    (sim.out / "report.json").write_text(json.dumps(report, indent=1, default=float) + "\n")
    video = sim.write_video(sim.out / f"flip_{tag}.mp4")
    print(json.dumps(dict(success=ok, stopped=res["stopped"], tile_after=after, face_dir=report["face_dir"],
                          robot_s=res["robot_s"], wall_s=res["wall_s"], video=str(video)), indent=1))


if __name__ == "__main__":
    main()
