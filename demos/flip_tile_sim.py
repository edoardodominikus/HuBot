"""Physics check of scripts/flip_tile.py: replay its planned joint path on the sim left arm.

Needs the jaw pins (default here): with the stock flat pads the flip fails in sim.

The real planner (RealArmModel, the same SO-101 MJCF) plans the flip relative to the
arm base. Here the same plan drives the MuJoCo left arm on an otherwise empty LACK
table, with the gripper doing what the real script does: close until the jaws stall
on the tile, then hold `squeeze` counts past that contact point. Arc legs are timed
at the real script's speed cap.

    MUJOCO_GL=egl PYTHONPATH=src:.:scripts python -m demos.flip_tile_sim [--squeeze 8 20 40] [--video]
"""

import argparse
import json
import sys
from pathlib import Path

import cv2
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import flip_tile as ft  # noqa: E402
import stand_tile as st  # noqa: E402
from real_arm_model import ARM, CPR, GRIPPER_RAW_ZERO, JAW_TIP, RealArmModel  # noqa: E402

from demos.lack_setup import camera_toward  # noqa: E402
from demos.lack_taiwanese import taiwanese_fixture  # noqa: E402
from xlerobot_mahjong.robot import ArmController  # noqa: E402
from xlerobot_mahjong.scene import Scene  # noqa: E402

# Face down, glyph top toward the robot (-X): after the flip the glyph is upright.
FLAT_FOR_FLIP = np.array([[0, -1, 0], [-1, 0, 0], [0, 0, -1]], float)
OPEN = (st.OPEN_RAW - GRIPPER_RAW_ZERO) / CPR
SIZE = (1440, 540)
PINS = {"protrude_m": 0.005, "fixed_z_m": -0.0975, "moving_y_m": -0.0745}   # same as configs/lack_taiwanese.yaml
DEBUG = bool(__import__("os").environ.get("FLIP_DEBUG"))


def run(squeeze, video_path=None, perturb=(0.0, 0.0, 0.0), out=None, side="left", grip_rad=None, tile_id=None, hide=True, pins=None):
    real = RealArmModel()
    cfg = taiwanese_fixture()
    if pins:
        cfg["robot"]["jaw_pins"] = pins
    sim_base = np.array(cfg["robot"]["mounts"][side], float)
    model = RealArmModel()
    model.base = sim_base.copy()        # plan relative to the sim arm, exactly as the real one is planned
    spot = ft.FLIP_SPOT - real.base[:2] + np.array(cfg["robot"]["mounts"]["left"], float)[:2]
    if side == "right":                 # mirror check: the tuned right-arm spot of demos/lack_taiwanese_pivot.py
        spot = spot * [1, -1]
    dx, dy, yaw = perturb
    centre = spot + [dx, dy]
    sx, sy = spot
    cams = cfg.setdefault("camera_overrides", {})
    cams["flip_side"] = camera_toward([sx - 0.13, sy + 0.08, 0.10], [sx + 0.01, sy, 0.012], 40)
    cams["screw_cam"] = camera_toward([sx + 0.075, sy + 0.012, 0.030], [sx - 0.006, sy, 0.012], 26)
    cams["seat3_eye"] = camera_toward([0.0, 0.725, 0.35], [sx + 0.01, sy, 0.015], 9)
    cams["seat2_eye"] = camera_toward([0.725, 0.0, 0.35], [sx + 0.01, sy, 0.015], 9)
    cams["robot_eye"] = camera_toward([-0.49, 0.0, 0.38], [sx + 0.01, sy, 0.015], 9)
    scene = Scene(cfg, arms=2)
    try:
        m, d = scene.model, scene.data
        arm = ArmController(scene, side)
        ArmController(scene, "right" if side == "left" else "left")
        # Empty table: every other tile is moved out of the way (no collisions, far below).
        n = m.nbody
        tiles = [b for b in range(n) if m.body(b).name.startswith("tile_")]
        tid = int(m.body(tiles[0]).name.split("_")[1]) if tile_id is None else tile_id
        for b in (tiles if hide else []):
            if b == m.body(f"tile_{tid}").id:
                continue
            for g in range(m.body_geomadr[b], m.body_geomadr[b] + m.body_geomnum[b]):
                m.geom_contype[g] = m.geom_conaffinity[g] = 0
                m.geom_rgba[g][3] = 0
            scene.set_tile_pose(int(m.body(b).name.split("_")[1]), [3.0, 0, -1.0, 1, 0, 0, 0])
        rot = Rotation.from_euler("z", np.radians(yaw)) * Rotation.from_matrix(FLAT_FOR_FLIP)
        h = cfg["tile_size"][2]
        scene.set_tile_pose(tid, [*centre, h / 2 + 0.0002, *np.roll(rot.as_quat(), 1)])
        scene.step(0.3)
        check = []
        # The sim arm and the real model must agree on where the jaw tip is.
        q0 = d.qpos[arm.qadr[:5]] if hasattr(arm, "qadr") else d.qpos[[m.jnt_qposadr[j] for j in arm.ids[:5]]]
        g = m.body(f"{side}_gripper").id
        sim_tip = d.xpos[g] + d.xmat[g].reshape(3, 3) @ JAW_TIP
        check.append(float(np.linalg.norm(sim_tip - model.tip(np.asarray(q0)))))

        a = np.radians(yaw)
        plan = ft.plan_flip(model, centre, [np.cos(a), np.sin(a)], (0.030, 0.022, 0.014))
        frames = []
        writer = None
        if video_path:
            writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), 30, SIZE)
        state = {"next": 0.0, "arm_table": 0}
        table_geoms = {i for i in range(m.ngeom) if (m.geom(i).name or "").startswith(("table", "lack"))}
        arm_bodies = {b for b in range(n) if m.body(b).name.startswith(f"{side}_")}

        def step():
            mujoco.mj_step(m, d)
            for c in d.contact[: d.ncon]:
                b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
                if (b1 in arm_bodies and c.geom2 in table_geoms) or (b2 in arm_bodies and c.geom1 in table_geoms):
                    state["arm_table"] += 1
            if writer is not None and d.time >= state["next"]:
                state["next"] = d.time + 1 / 30
                w3 = SIZE[0] // 3
                frame = np.hstack([scene.rgb(c, w3, SIZE[1]) for c in ("screw_cam", "flip_side", "seat3_eye")])
                bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
                cv2.putText(bgr, f"squeeze {squeeze} counts | t {d.time:.1f} s", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
                for k, title in enumerate(("jaw close-up (screw heads)", "side view", "seat 3 (left player) view")):
                    cv2.putText(bgr, title, (k * w3 + 10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
                writer.write(bgr)

        def move(q5, grip, seconds):
            start = d.ctrl[arm.aids].copy()
            goal = np.r_[q5, grip]
            k = max(1, round(seconds / m.opt.timestep))
            for i in range(1, k + 1):
                s = i / k
                s = s * s * (3 - 2 * s)
                d.ctrl[arm.aids] = start + s * (goal - start)
                step()

        def counts(qa, qb):
            return float(np.max(np.abs(np.asarray(qb) - np.asarray(qa))) * CPR)

        gq = lambda: float(d.qpos[m.jnt_qposadr[m.joint(f"{side}_gripper").id]])
        move(plan["hover"], OPEN, 2.0)
        move(plan["above"], OPEN, 1.0)
        move(plan["pinch"], OPEN, 1.2)
        if grip_rad is not None:
            move(plan["pinch"], 0.30, 0.3)   # stop short of the tile, then the light close below
        if DEBUG:
            gpos = d.xpos[g] + d.xmat[g].reshape(3, 3) @ JAW_TIP
            mj = m.body("left_moving_jaw_so101_v1").id
            print("tile", d.body(f"tile_{tid}").xpos.round(4), "fixed tip", gpos.round(4),
                  "moving jaw body", d.xpos[mj].round(4), "planned fixed tip", model.tip(plan["pinch"]).round(4),
                  "ctrl", d.ctrl[arm.aids].round(3), "qpos", d.qpos[[m.jnt_qposadr[j] for j in arm.ids]].round(3),
                  "touch", sorted({m.body(m.geom_bodyid[c.geom1]).name + "|" + m.body(m.geom_bodyid[c.geom2]).name
                                   for c in d.contact[: d.ncon] if f"tile_{tid}" in (m.body(m.geom_bodyid[c.geom1]).name, m.body(m.geom_bodyid[c.geom2]).name)}))
        # Close slowly until the jaw stalls on the tile (the real gripper's stall at the torque cap).
        contact = None
        target = OPEN
        tile_body = m.body(f"tile_{tid}").id
        fixed_body, moving_body = m.body(f"{side}_gripper").id, m.body(f"{side}_moving_jaw_so101_v1").id
        while grip_rad is None and target > -0.3:
            target -= 0.6 * m.opt.timestep * 5
            d.ctrl[arm.aids[-1]] = target
            for _ in range(5):
                step()
            if DEBUG and int(target * 1000) % 50 == 0:
                print(f"  close target {target:.3f} q {gq():.3f} tile y {d.body(f'tile_{tid}').xpos[1]:.4f} x {d.body(f'tile_{tid}').xpos[0]:.4f}", flush=True)
            touching = set()
            for c in d.contact[: d.ncon]:
                b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
                if tile_body in (b1, b2):
                    touching.add(b2 if b1 == tile_body else b1)
            if {fixed_body, moving_body} <= touching:   # both jaws on the tile: where the real servo stalls
                contact = gq()
                break
        hold = (contact if contact is not None else target) - squeeze / CPR
        if grip_rad is not None:          # fixed gripper angle instead (the sim pivot demo's close_rad)
            hold = grip_rad
        move(plan["pinch"], hold, 0.3)
        tilt_hist = []
        prev = plan["pinch"]
        for q in plan["arc"][1:]:
            move(q, hold, max(0.25, counts(prev, q) / ft.ARC_SPEED))
            prev = q
            ax = d.body(f"tile_{tid}").xmat.reshape(3, 3)
            tilt_hist.append(round(float(np.degrees(np.arccos(np.clip(-ax[2, 2], -1, 1)))), 1))
        for _ in range(int(0.3 / m.opt.timestep)):
            step()
        move(plan["arc"][-1], OPEN, 0.5)
        move(plan["up"], OPEN, 1.0)
        for _ in range(int(0.6 / m.opt.timestep)):
            step()
        ax = d.body(f"tile_{tid}").xmat.reshape(3, 3)
        pos = d.body(f"tile_{tid}").xpos.copy()
        result = {
            "squeeze_counts": squeeze,
            "perturb_mm_deg": [1000 * dx, 1000 * dy, yaw],
            "contact_rad": None if contact is None else round(contact, 3),
            "hold_goal_rad": round(hold, 3),
            "face_toward_robot": round(float(-ax[0, 2]), 3),
            "glyph_up": round(float(ax[2, 1]), 3),
            "standing_at_m": pos.round(4).tolist(),
            "tile_turn_per_step_deg": tilt_hist,
            "arm_table_contact_steps": state["arm_table"],
            "sim_vs_real_tip_mm": round(1000 * check[0], 2),
            "side": plan["side"],
        }
        result["success"] = bool(result["face_toward_robot"] > 0.97 and abs(result["glyph_up"]) > 0.97)
        if out is not None:
            for cam in ("screw_cam", "flip_side", "seat3_eye", "seat2_eye", "robot_eye"):
                cv2.imwrite(str(out / f"end_{cam}_sq{squeeze}.png"), cv2.cvtColor(scene.rgb(cam, 800, 600), cv2.COLOR_RGB2BGR))
        if writer is not None:
            writer.release()
        return result
    finally:
        scene.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--squeeze", type=int, nargs="+", default=[ft.PINCH_SQUEEZE])
    ap.add_argument("--no-pins", action="store_true", help="stock flat jaw pads (fails in every setting tried)")
    ap.add_argument("--perturb", action="store_true", help="also try the tile 6 mm and 6 deg off the outline")
    ap.add_argument("--video", action="store_true")
    ap.add_argument("--output-dir", type=Path, default=ROOT / "outputs/flip_tile_sim")
    a = ap.parse_args()
    a.output_dir.mkdir(parents=True, exist_ok=True)
    cases = [(0.0, 0.0, 0.0)]
    if a.perturb:
        cases += [(0.006, 0, 0), (-0.006, 0, 0), (0, 0.006, 0), (0, -0.006, 0), (0, 0, 6), (0, 0, -6)]
    rows = []
    for sq in a.squeeze:
        for case in cases:
            video = a.output_dir / f"flip_sq{sq}.mp4" if a.video and case == cases[0] else None
            r = run(sq, video, case, a.output_dir if case == cases[0] else None, pins=None if a.no_pins else PINS)
            print(json.dumps(r), flush=True)
            rows.append(r)
    (a.output_dir / "results.json").write_text(json.dumps(rows, indent=1) + "\n")
    return 0 if all(r["success"] for r in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
