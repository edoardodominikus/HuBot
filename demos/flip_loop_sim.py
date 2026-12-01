"""Physics check of the unattended data-collection loop (scripts/flip_tile.py --loop).

One cycle = the hang flip (tile face down -> standing on its end, face toward the robot), then the reset
(plan_lay: pinch the standing tile again, carry it hanging to a random nearby spot, lower it onto its end and
run the flip arc backwards so it lies face down again). The next flip starts from where the tile really lies
(the real loop measures it with the wrist camera). Same sim left arm, balls and gripper logic as
demos/flip_tile_sim.py.

    MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=1 PYTHONPATH=src:.:scripts python -m demos.flip_loop_sim --cycles 5 [--video]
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
from real_arm_model import CPR, RealArmModel  # noqa: E402

from demos.flip_tile_sim import FLAT_FOR_FLIP, OPEN, SIZE, balls  # noqa: E402
from demos.lack_setup import camera_toward  # noqa: E402
from demos.lack_taiwanese import taiwanese_fixture  # noqa: E402
from xlerobot_mahjong.robot import ArmController  # noqa: E402
from xlerobot_mahjong.scene import Scene  # noqa: E402

TILE = (0.030, 0.022, 0.014)


def run(cycles, seed=0, squeeze=ft.PINCH_SQUEEZE, radius=0.020, yaw_deg=8.0, video_path=None, z_shift=0.0, pins=None,
        settle_s=0.6, carry_speed=ft.ARC_SPEED, shift_u=0.0, teleport=0.0, release_deg=None):
    real = RealArmModel()
    cfg = taiwanese_fixture()
    cfg["robot"]["jaw_pins"] = pins or balls()
    side_name = "left"
    sim_base = np.array(cfg["robot"]["mounts"][side_name], float)
    model = RealArmModel()
    model.base = sim_base.copy()
    spot = ft.FLIP_SPOT - real.base[:2] + sim_base[:2]
    sx, sy = spot
    cams = cfg.setdefault("camera_overrides", {})
    cams["flip_side"] = camera_toward([sx - 0.15, sy + 0.10, 0.12], [sx + 0.01, sy, 0.012], 50)
    cams["top"] = camera_toward([sx + 0.02, sy + 0.25, 0.06], [sx, sy, 0.015], 30)
    scene = Scene(cfg, arms=2)
    rng = np.random.default_rng(seed)
    try:
        m, d = scene.model, scene.data
        arm = ArmController(scene, side_name)
        ArmController(scene, "right")
        tiles = [b for b in range(m.nbody) if m.body(b).name.startswith("tile_")]
        tid = int(m.body(tiles[0]).name.split("_")[1])
        for b in tiles:
            if b == m.body(f"tile_{tid}").id:
                continue
            for g in range(m.body_geomadr[b], m.body_geomadr[b] + m.body_geomnum[b]):
                m.geom_contype[g] = m.geom_conaffinity[g] = 0
                m.geom_rgba[g][3] = 0
            scene.set_tile_pose(int(m.body(b).name.split("_")[1]), [3.0, 0, -1.0, 1, 0, 0, 0])
        scene.set_tile_pose(tid, [*spot, TILE[2] / 2 + 0.0002, *np.roll(Rotation.from_matrix(FLAT_FOR_FLIP).as_quat(), 1)])
        scene.step(0.3)
        tile_body = m.body(f"tile_{tid}").id
        fixed_body, moving_body = m.body(f"{side_name}_gripper").id, m.body(f"{side_name}_moving_jaw_so101_v1").id
        gid = m.jnt_qposadr[m.joint(f"{side_name}_gripper").id]
        writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), 30, SIZE) if video_path else None
        clock = {"next": 0.0, "label": ""}

        def step():
            mujoco.mj_step(m, d)
            if writer is not None and d.time >= clock["next"]:
                clock["next"] = d.time + 1 / 30
                w2 = SIZE[0] // 2
                bgr = cv2.cvtColor(np.hstack([scene.rgb(c, w2, SIZE[1]) for c in ("flip_side", "top")]), cv2.COLOR_RGB2BGR)
                cv2.putText(bgr, f"{clock['label']} | t {d.time:.1f} s", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                            (255, 255, 255), 1)
                writer.write(bgr)

        def wait(s):
            for _ in range(int(s / m.opt.timestep)):
                step()

        def move(q5, grip, seconds):
            start = d.ctrl[arm.aids].copy()
            goal = np.r_[q5, grip]
            k = max(1, round(seconds / m.opt.timestep))
            for i in range(1, k + 1):
                s = i / k
                d.ctrl[arm.aids] = start + s * s * (3 - 2 * s) * (goal - start)
                step()

        def path(qs, grip, speed):
            prev = d.ctrl[arm.aids][:5].copy()
            for q in qs:
                move(q, grip, max(0.25, float(np.max(np.abs(np.asarray(q) - prev)) * CPR) / speed))
                prev = np.asarray(q)

        def close():
            """Close slowly until both jaws touch the tile (the real stall); None if the jaws close empty."""
            target = float(d.ctrl[arm.aids[-1]])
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
                    return float(d.qpos[gid])
            return None

        def tile():
            R = d.body(tile_body).xmat.reshape(3, 3)
            u = -R[:, 1]                                  # long side, toward the end that was far when lying
            return {"xy": d.body(tile_body).xpos[:2].copy(), "z": float(d.body(tile_body).xpos[2]),
                    "face_down": float(-R[2, 2]), "face_toward_robot": float(-R[0, 2]),
                    "yaw_deg": float(np.degrees(np.arctan2(u[1], u[0])))}

        rows = []
        for k in range(cycles):
            row = {"cycle": k + 1}
            t0 = tile()
            row["start_mm_deg"] = [*(np.round((t0["xy"] - sim_base[:2]) * 1000, 1)).tolist(), round(t0["yaw_deg"], 1)]
            row["start_face_down"] = round(t0["face_down"], 3)
            # Flip (hang), planned from where the tile really lies (the real loop measures it with the wrist camera).
            clock["label"] = f"cycle {k + 1}: flip"
            a = np.radians(t0["yaw_deg"])
            try:
                plan = ft.plan_hang(model, t0["xy"], [np.cos(a), np.sin(a)], TILE, z_shift=z_shift)
            except Exception as exc:
                row.update(flip_ok=False, why=f"flip plan: {exc}")
                rows.append(row)
                break
            move(plan["hover"], OPEN, 1.5)
            move(plan["above"], OPEN, 1.0)
            move(plan["pinch"], OPEN, 1.2)
            contact = close()
            if contact is None:
                row.update(flip_ok=False, why="flip pinch closed empty")
                rows.append(row)
                break
            row["flip_contact_rad"] = round(contact, 3)
            hold = contact - squeeze / CPR
            move(plan["pinch"], hold, 0.3)
            path(plan["arc"][1:], hold, ft.ARC_SPEED)
            wait(0.3)
            move(plan["arc"][-1], OPEN, 0.5)
            move(plan["up"], OPEN, 1.0)
            wait(settle_s)
            t1 = tile()
            row["flip_ok"] = bool(t1["face_toward_robot"] > 0.97)
            row["after_flip_face_toward_robot"] = round(t1["face_toward_robot"], 3)
            if not row["flip_ok"]:
                rows.append(row)
                break
            # Reset (lay it back down face down at a random spot).
            clock["label"] = f"cycle {k + 1}: lay down"
            q_rel = plan["arc"][-1]
            try:
              if radius <= 0:
                u = np.array([np.cos(a), np.sin(a)])
                xy = ft.lay_in_place_target(model, q_rel, plan["side"], u, TILE) + u * shift_u
                lay = ft.plan_lay(model, q_rel, plan["side"], xy, u, TILE, ft.GRIP_IN, release_deg=release_deg)
              else:
                xy, u, lay = ft.sample_lay_target(model, rng, spot, q_rel, plan["side"], TILE, ft.GRIP_IN,
                                                  radius=radius, yaw_deg=yaw_deg)
            except Exception as exc:
                row.update(lay_ok=False, why=f"lay plan: {exc}")
                rows.append(row)
                break
            move(lay["grab_above"], OPEN, 0.8)
            move(lay["grab"], OPEN, 1.0)
            contact = close()
            row["stood_by_gripper"] = contact is not None      # the real loop's automatic success label
            if contact is None:
                row.update(lay_ok=False, why="lay pinch closed empty")
                rows.append(row)
                break
            hold = contact - squeeze / CPR
            move(lay["grab"], hold, 0.3)
            row["lay_contact_rad"] = round(contact, 3)
            row["tile_before_lift_mm"] = (np.round(np.r_[tile()["xy"] - sim_base[:2], tile()["z"]] * 1000, 1)).tolist()
            row["jaw_tip_before_lift_mm"] = (np.round(model.tip(d.ctrl[arm.aids][:5]) * 1000, 1)).tolist()
            path(lay["carry"][:lay["top_index"]], hold, ft.ARC_SPEED)
            wait(0.3)
            row["tile_lifted_z_mm"] = round(tile()["z"] * 1000, 1)
            path(lay["carry"][lay["top_index"]:], hold, carry_speed)
            path(lay["arc"][1:], hold, ft.ARC_SPEED)
            wait(0.3)
            move(lay["arc"][-1], OPEN, 0.5)
            move(lay["rise"], OPEN, 1.0)
            wait(settle_s)
            t2 = tile()
            err = float(np.linalg.norm(t2["xy"] - xy)) * 1000
            yaw_t = float(np.degrees(np.arctan2(u[1], u[0])))
            row.update(target_mm_deg=[*(np.round((xy - sim_base[:2]) * 1000, 1)).tolist(), round(yaw_t, 1)],
                       lay_face_down=round(t2["face_down"], 3), lay_pos_err_mm=round(err, 1),
                       lay_yaw_err_deg=round(t2["yaw_deg"] - yaw_t, 1), lay_tile_z_mm=round(t2["z"] * 1000, 1))
            # The real loop relocates the laid tile next: its wrist measurement accepts up to 30 mm (FETCH_MAX_JUMP) and
            # any angle, so what matters is face down and within reach of that, not exactly on target.
            row["lay_close"] = bool(err < 8 and abs(t2["yaw_deg"] - yaw_t) <= 5)
            row["lay_ok"] = bool(t2["face_down"] > 0.97 and err < 25)
            rows.append(row)
            print(json.dumps(row), flush=True)
            if not row["lay_ok"]:
                break
            if teleport > 0:   # stands in for the real loop's relocate (top-down pick, proven on the real arm)
                for _ in range(200):
                    r_, a_ = teleport * np.sqrt(rng.uniform()), rng.uniform(0, 2 * np.pi)
                    nxy = spot + r_ * np.array([np.cos(a_), np.sin(a_)])
                    nyaw = rng.uniform(-yaw_deg, yaw_deg)
                    try:
                        u_ = [np.cos(np.radians(nyaw)), np.sin(np.radians(nyaw))]
                        p_ = ft.plan_hang(model, nxy, u_, TILE)
                        q_ = p_["arc"][-1]
                        ft.plan_lay(model, q_, p_["side"], ft.lay_in_place_target(model, q_, p_["side"], u_, TILE), u_, TILE)
                        break
                    except Exception:
                        continue
                rot = Rotation.from_euler("z", np.radians(nyaw)) * Rotation.from_matrix(FLAT_FOR_FLIP)
                scene.set_tile_pose(tid, [*nxy, TILE[2] / 2 + 0.0002, *np.roll(rot.as_quat(), 1)])
                wait(0.3)
        if writer is not None:
            writer.release()
        return rows
    finally:
        scene.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cycles", type=int, default=5)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--squeeze", type=int, default=ft.PINCH_SQUEEZE)
    ap.add_argument("--radius", type=float, default=20.0, help="random lay targets within this of the flip spot, mm")
    ap.add_argument("--z-shift", type=float, default=0.0, help="mm: raise the flip path (the real arm stops high)")
    ap.add_argument("--carry-speed", type=float, default=ft.ARC_SPEED, help="counts/s while carrying the hanging tile")
    ap.add_argument("--shift-u", type=float, default=0.0, help="--radius 0: lay this far beyond the in-place spot along +X, mm")
    ap.add_argument("--torsional", type=float, default=0.0, help="ball twisting friction, m (0: free hinge)")
    ap.add_argument("--teleport", type=float, default=0.0,
                    help="--radius 0: after each lay, move the tile to a random face-down pose within this of the spot, mm "
                         "(stands in for the real relocate)")
    ap.add_argument("--yaw", type=float, default=8.0, help="random start yaw within +-this, deg")
    ap.add_argument("--release-deg", type=int, nargs="+", default=[ft.LAY_RELEASE_DEG])
    ap.add_argument("--video", action="store_true")
    ap.add_argument("--output-dir", type=Path, default=ROOT / "outputs/flip_loop_sim")
    a = ap.parse_args()
    a.output_dir.mkdir(parents=True, exist_ok=True)
    out = []
    for rel in a.release_deg:
     for s in a.seeds:
        video = a.output_dir / f"loop_seed{s}.mp4" if a.video else None
        rows = run(a.cycles, seed=s, squeeze=a.squeeze, radius=a.radius / 1000, video_path=video, z_shift=a.z_shift / 1000,
                   carry_speed=a.carry_speed, shift_u=a.shift_u / 1000,
                   teleport=a.teleport / 1000, release_deg=rel, yaw_deg=a.yaw,
                   pins=dict(balls(), **({"condim": 6, "torsional": a.torsional} if a.torsional else {})))
        done = sum(1 for r in rows if r.get("lay_ok"))
        print(f"release {rel}: seed {s}: {done}/{a.cycles} full cycles; stop: {rows[-1].get('why') if rows and not rows[-1].get('lay_ok') else '-'}",
              flush=True)
        out.append({"seed": s, "release_deg": rel, "rows": rows})
    (a.output_dir / "results.json").write_text(json.dumps(out, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
