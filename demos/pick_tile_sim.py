"""Sim replay of the real top-down pick (flip_tile.py relocate, key m) with the 4 mm black balls.

The real planner (Flip.plan_fetch, built offline with fake motors and cameras exactly as tests/test_flip_flow.py
does) plans hover -> grab -> lift -> carry -> set down -> rise in the real arm's frame. The joint path is
base-relative, so the same joints drive the MuJoCo left arm; the tile is placed where the real one would be
relative to the base. The gripper closes until both jaws touch the tile (the real servo's stall), then holds
HOLD_SQUEEZE counts past that contact, as the real relocate does.

    PYTHONPATH=src:.:scripts python -m demos.pick_tile_sim --video
    MAHJONG_SOFTWARE_GL=1 ...   # GPUs busy: render through Mesa surfaceless EGL (demos/surfaceless_gl.py)

Writes outputs/pick_tile_sim/result.json and, with --video, pick.mp4 (one view from across the table).
"""
import os

if os.environ.get("MAHJONG_SOFTWARE_GL"):
    os.environ["MUJOCO_GL"] = "egl"
    from demos import surfaceless_gl  # noqa: E402

    surfaceless_gl.install()
else:
    os.environ.setdefault("MUJOCO_GL", "egl")

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
import types  # noqa: E402
from pathlib import Path  # noqa: E402

import cv2  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))
os.environ.setdefault("MAHJONG_RUNS_DIR", tempfile.mkdtemp(prefix="mahjong_pick_sim_"))
import flip_tile as ft  # noqa: E402
import stand_tile as st  # noqa: E402
from detect_tile import TableView  # noqa: E402
from real_arm_model import CPR, GRIPPER_RAW_ZERO, JAW_TIP, RealArmModel  # noqa: E402
from test_grasp_flow import FakeFeed  # noqa: E402

from demos.flip_tile_sim import balls  # noqa: E402
from demos.lack_setup import camera_toward  # noqa: E402
from demos.lack_taiwanese import taiwanese_fixture  # noqa: E402
from xlerobot_mahjong.robot import ArmController  # noqa: E402
from xlerobot_mahjong.scene import Scene  # noqa: E402

OPEN = (st.OPEN_RAW - GRIPPER_RAW_ZERO) / CPR
SIZE = (1280, 720)
# Face up, glyph top pointing away from the robot (+X): it reads upright from the robot's seat.
FACE_UP = np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]], float)
SRC = np.array([-0.031, 0.0617])   # tests/test_flip_flow.py SRC: a tile beside the marker on 2026-11-30


def offline_job():
    """flip_tile.Flip with fake motors and cameras: only its planner is used."""
    model = RealArmModel()
    ov = cv2.imread(str(ROOT / "outputs/tile_detect/overhead.png"))
    wr = cv2.imread(str(ROOT / "outputs/hover_tile/wrist.png"))
    args = types.SimpleNamespace(tile=[30.0, 22.0, 14.0], spot=None, hold_torque=34.0, dry_run=False, grasp=True,
                                 record=False, open_raw=st.OPEN_RAW, tile_width=22.0, grip_torque=20.0,
                                 grip_squeeze=0, pinch_cap=20.0, pinch_squeeze=25, target=None, no_stream=False,
                                 mode="hang", auto=False)
    return ft.Flip(args, model, TableView(), (FakeFeed(ov), FakeFeed(wr)))


def run(src=SRC, yaw_deg=0.0, video_path=None, side="left"):
    job = offline_job()
    real_base = np.asarray(job.model.base, float)
    q_ht = job.model.q(job.poses["hover_test"]["raw"])
    plan = job.plan_fetch(np.asarray(src, float), yaw_deg, job.flip_spot, q_ht)

    cfg = taiwanese_fixture()
    cfg["robot"]["jaw_pins"] = dict(balls(), friction=1.0)
    sim_base = np.array(cfg["robot"]["mounts"][side], float)
    to_sim = lambda xy: np.asarray(xy, float) - real_base[:2] + sim_base[:2]
    s_src, s_dst = to_sim(src), to_sim(job.flip_spot)
    mid = (s_src + s_dst) / 2
    cams = cfg.setdefault("camera_overrides", {})
    # Both views from across the table, looking back at the arm: the second arm stays out of the way.
    cams["pick_view"] = camera_toward([mid[0] + 0.36, mid[1] + 0.17, 0.27], [mid[0] - 0.06, mid[1], 0.045], 40)
    scene = Scene(cfg, arms=2)
    try:
        m, d = scene.model, scene.data
        arm = ArmController(scene, side)
        ArmController(scene, "right" if side == "left" else "left")
        tiles = [b for b in range(m.nbody) if m.body(b).name.startswith("tile_")]
        tid = int(m.body(tiles[0]).name.split("_")[1])
        for b in tiles:   # empty table apart from the one tile
            if b == m.body(f"tile_{tid}").id:
                continue
            for g in range(m.body_geomadr[b], m.body_geomadr[b] + m.body_geomnum[b]):
                m.geom_contype[g] = m.geom_conaffinity[g] = 0
                m.geom_rgba[g][3] = 0
            scene.set_tile_pose(int(m.body(b).name.split("_")[1]), [3.0, 0, -1.0, 1, 0, 0, 0])
        rot = Rotation.from_euler("z", np.radians(yaw_deg)) * Rotation.from_matrix(FACE_UP)
        h = cfg["tile_size"][2]
        scene.set_tile_pose(tid, [*s_src, h / 2 + 0.0002, *np.roll(rot.as_quat(), 1)])
        scene.step(0.3)

        g = m.body(f"{side}_gripper").id
        q0 = d.qpos[[m.jnt_qposadr[j] for j in arm.ids[:5]]]
        sim_tip = d.xpos[g] + d.xmat[g].reshape(3, 3) @ JAW_TIP
        real_tip = job.model.tip(np.asarray(q0)) - real_base + sim_base
        tip_check_mm = float(1000 * np.linalg.norm(sim_tip - real_tip))

        writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), 30, SIZE) if video_path else None
        state = {"next": 0.0, "label": ""}

        def step():
            mujoco.mj_step(m, d)
            if writer is not None and d.time >= state["next"]:
                state["next"] = d.time + 1 / 30
                frame = scene.rgb("pick_view", SIZE[0], SIZE[1])
                bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
                cv2.putText(bgr, f"sim: {state['label']}", (14, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2)
                cv2.putText(bgr, "4 mm black balls, real planner path", (14, SIZE[1] - 18),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
                writer.write(bgr)

        def move(q5, grip, seconds, label):
            state["label"] = label
            start = d.ctrl[arm.aids].copy()
            goal = np.r_[q5, grip]
            k = max(1, round(seconds / m.opt.timestep))
            for i in range(1, k + 1):
                s = i / k
                s = s * s * (3 - 2 * s)
                d.ctrl[arm.aids] = start + s * (goal - start)
                step()

        def hold(seconds):
            for _ in range(int(seconds / m.opt.timestep)):
                step()

        gq = lambda: float(d.qpos[m.jnt_qposadr[m.joint(f"{side}_gripper").id]])
        tile_body = m.body(f"tile_{tid}").id
        fixed_body, moving_body = g, m.body(f"{side}_moving_jaw_so101_v1").id

        hold(0.4)
        move(plan["hover"], OPEN, 2.5, "move above the tile")
        hold(0.4)
        move(plan["grab"], OPEN, 1.6, "lower, jaws open")
        state["label"] = "close until both balls touch"
        contact, target = None, OPEN
        while target > -0.3:
            target -= 0.6 * m.opt.timestep * 5
            d.ctrl[arm.aids[-1]] = target
            for _ in range(5):
                step()
            touching = set()
            for c in d.contact[: d.ncon]:
                b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
                if tile_body in (b1, b2):
                    touching.add(b2 if b1 == tile_body else b1)
            if {fixed_body, moving_body} <= touching:
                contact = gq()
                break
        grip = (contact if contact is not None else target) - st.HOLD_SQUEEZE / CPR
        move(plan["grab"], grip, 0.3, "hold 10 counts past contact")
        move(plan["lift"], grip, 1.2, "lift")
        lifted_z = float(d.body(f"tile_{tid}").xpos[2])
        move(plan["carry"], grip, 2.2, "carry")
        move(plan["place"], grip, 1.2, "set down")
        move(plan["place"], OPEN, 0.4, "release")
        move(plan["rise"], OPEN, 1.0, "rise")
        hold(0.8)
        pos = d.body(f"tile_{tid}").xpos.copy()
        ax = d.body(f"tile_{tid}").xmat.reshape(3, 3)
        result = {
            "src_real_m": np.round(src, 4).tolist(), "spot_real_m": np.round(job.flip_spot, 4).tolist(),
            "grip_mode": plan["mode"], "contact_rad": None if contact is None else round(contact, 3),
            "tile_lifted_z_mm": round(lifted_z * 1000, 1),
            "placed_err_mm": round(float(1000 * np.linalg.norm(pos[:2] - s_dst)), 1),
            "face_up": round(float(ax[2, 2]), 3), "sim_vs_real_tip_mm": round(tip_check_mm, 2),
        }
        result["success"] = bool(contact is not None and result["tile_lifted_z_mm"] > h * 1000 / 2 + 15
                                 and result["placed_err_mm"] < 10 and result["face_up"] > 0.97)
        if writer is not None:
            writer.release()
        return result
    finally:
        scene.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--yaw", type=float, default=0.0, help="tile long axis angle, deg")
    ap.add_argument("--video", action="store_true")
    ap.add_argument("--output-dir", type=Path, default=ROOT / "outputs/pick_tile_sim")
    a = ap.parse_args()
    a.output_dir.mkdir(parents=True, exist_ok=True)
    r = run(yaw_deg=a.yaw, video_path=a.output_dir / "pick.mp4" if a.video else None)
    print(json.dumps(r), flush=True)
    (a.output_dir / "result.json").write_text(json.dumps(r, indent=1) + "\n")
    return 0 if r["success"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
