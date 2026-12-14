"""One Taiwanese round played by the LEFT arm with the taped jaw screws, ending in a self-drawn hu.

The table is the tuned Taiwanese LACK snapshot reflected in y = 0, so the wall head and tail,
the flip spot, the discards and the flower area are all on the left arm's side. Screws stay on
the jaws for every move (the real hardware cannot switch them off). Left-arm IK is limited to
the real arm's reviewed joint ranges, and the flip is the real script's plan
(scripts/flip_tile.py plan_flip, contact-relative pinch, arc at its speed cap).

Round:
  1. robot: draw head (a flower) -> lay face down -> flip toward itself -> D435i reads it ->
     tip it face up -> flower area -> draw tail replacement -> lay -> flip -> read ->
     discard the East wind face up -> move the new tile into the gap -> park
  2. seats 1, 2, 3 (scripted humans): draw, discard
  3. robot: draw -> lay -> flip -> read 9p: self-drawn win -> hu: tip the winning tile and
     every hand tile face up

Reports, per phase, the simulated time and an estimate for the real arm at its approved
streaming caps (each move takes at least its largest joint change / cap).

    MUJOCO_GL=egl PYTHONPATH=src:.:scripts python -m demos.left_arm_round --video
"""

import argparse
import copy
import json
import sys
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from random import Random

import cv2
import mujoco
import numpy as np
import yaml
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import flip_tile as ft  # noqa: E402
import stand_tile as st  # noqa: E402
from real_arm_model import CPR, GRIPPER_RAW_ZERO, JAW_TIP, RealArmModel  # noqa: E402

from demos.game_state import DEFAULT_WEIGHTS  # noqa: E402
from demos.lack_setup import camera_toward  # noqa: E402
from demos.lack_taiwanese_pivot import FLAT_FOR_FLIP, INSET, PivotTurn  # noqa: E402
from demos.lack_taiwanese_turn import (  # noqa: E402
    VIDEO_FPS,
    VIDEO_SIZE,
    TaiwaneseTurn,
    TurnFailed,
)
from demos.lack_upright_grip import lift_with_contact, try_grasp  # noqa: E402
from demos.lack_wall_turn import (  # noqa: E402
    OperationMonitor,
    camera_readout,
    place_held,
    top_down,
)
from demos.upright_claim_flow import OPPONENT_HAND_SLOTS, UprightClaimFlow  # noqa: E402
from xlerobot_mahjong.game_state import (  # noqa: E402
    EventType,
    GameEvent,
    GameStateTracker,
    Phase,
)
from xlerobot_mahjong.practice_strategy import can_hu, rank_discards  # noqa: E402

SCREWS = {"style": "screw", "fixed_z_m": -0.0975, "moving_y_m": -0.0745}   # robot.py add_jaw_screws
# Jaw hardware options (--jaw). ball4 (the chosen hardware, 2026-11-28): a 4 mm black plastic ball glued
# on each finger face, the whole ball sticking out, same spot as the screw, about 7 mm from the tip
# (flip sweep 2026-11-28: passes squeeze 15/25/40).
JAWS = {
    "screw": (SCREWS, "taped screws"),
    "ball4": ({"radius_m": 0.002, "protrude_m": 0.004, "friction": 0.4, "condim": 6, "torsional": 0.001,
               "fixed_z_m": -0.0975, "moving_y_m": -0.0745, "rgba": [0.05, 0.05, 0.06, 1]}, "4 mm plastic balls"),
    # Glue target check (2026-11-30): ball centre 7 mm from each fingertip end. The flip alone passes
    # 4.5 to 7.5 mm with both balls level, but the full round at 6 mm failed (flower pick, then the tail flip).
    "ball4_7mm": ({"radius_m": 0.002, "protrude_m": 0.004, "friction": 0.4, "condim": 6, "torsional": 0.001,
                   "fixed_z_m": -0.09775, "moving_y_m": -0.0751, "rgba": [0.05, 0.05, 0.06, 1]}, "4 mm plastic balls, 7 mm from tip"),
}
# The real balls since 2026-11-30 evening: 4.5 mm from the fingertip end. Same geometry the real planner uses
# (flip_tile.BALL_FROM_TIP above the model tip point, as demos/flip_tile_sim.balls()); "ball4" above is ~7.3 mm.
# Contact set "round" = the ball4 contact values (mu 0.4, condim 6, torsional 0.001). "notwist" is the same with
# torsional 0: the hang flip sim is known to stall near 75 deg with any twisting friction, though the real hang
# worked (run 20261130-211834), so a hang failure that only happens with twist is a sim limitation.
_Z45 = float(JAW_TIP[2] + ft.BALL_FROM_TIP)
_BALL45 = {"radius_m": 0.002, "protrude_m": ft.BALL_PROTRUDE, "friction": 0.4, "condim": 6, "torsional": 0.001,
           "fixed_z_m": _Z45, "moving_y_m": -0.0745 + (_Z45 + 0.0975), "rgba": [0.05, 0.05, 0.06, 1]}
JAWS["ball4_4p5mm"] = (_BALL45, "4 mm plastic balls, 4.5 mm from end")
JAWS["ball4_4p5mm_notwist"] = ({**_BALL45, "torsional": 0.0}, "4 mm plastic balls, 4.5 mm from end, no twist")
# Isolation check (2026-12-09): the old ~7.3 mm position with torsional 0, to separate ball position from twist.
JAWS["ball4_notwist"] = ({**JAWS["ball4"][0], "torsional": 0.0}, "4 mm plastic balls, no twist")
JAW = {"pins": JAWS["ball4"][0], "label": JAWS["ball4"][1]}      # set by main() from --jaw
# Wall grip height per jaw (sim): screws 21 mm (24 drops the tile); balls 22-23 mm (19-20 drag the
# neighbour tile up to 7 mm, 21 moves it 2.02 mm, 24 drops the tile).
WALL_GRIP_M = {"taped screws": 0.021, "4 mm plastic balls": 0.022, "4 mm plastic balls, 7 mm from tip": 0.022,
               # 4.5 mm balls: not tuned yet, starts from the ball4 value (main() --wall-grip-mm overrides)
               "4 mm plastic balls, 4.5 mm from end": 0.022, "4 mm plastic balls, 4.5 mm from end, no twist": 0.022,
               "4 mm plastic balls, no twist": 0.022}
FLIP = {"mode": "arc"}   # set by main() from --flip: arc (plan_flip) or hang (plan_hang, the flip that worked for real)
OPEN = (st.OPEN_RAW - GRIPPER_RAW_ZERO) / CPR
CAPS = (100, 200)        # approved streaming caps, counts/s (motion.json streaming, streaming.fast)
WIN_TILE = "9p"
FALL_M = 0.029           # stand point to landed centre of a tipped tile (sim, incl. the ~5 mm release slide)


def left_settings():
    s = yaml.safe_load((ROOT / "configs/lack_taiwanese.yaml").read_text())
    s = copy.deepcopy(s)
    s["mirror_y"] = True
    # Hand 123m 567m 234p 78p 345s 9s + East. Turn 1: flower, tail gives 9s, discard East:
    # waiting on 6p/9p. Seats 1-3 draw 8m, 2z, 5p, then the robot draws 9p.
    s["tail_top"] = "9s"
    s["head_sequence"] = ["8m", "2z", "5p", WIN_TILE]
    flip = lambda v: v.__setitem__(1, -v[1])  # noqa: E731
    flip(s["robot_discard_xy"])
    s["robot_discard_xy"][1] += 0.002     # room for a discard that lands turned by up to 15 deg
    for p in s["robot_flower_xy"]:
        flip(p)
    flip(s["turn"]["discard_placement"]["center_m"])
    flip(s["pivot_turn"]["flower_xy_m"])
    flip(s["pivot_turn"]["stand_xy_m"])
    s["turn"]["arm"] = "left"
    # With the screws the wall tile slips out at the tuned 24 mm (sim: 24 and 26 mm drop the tail
    # tile on lift, 21 mm holds): grip nearer the top tile's centre (14 to 28 mm).
    for key in ("wall_grasp", "tail_grasp"):
        s["turn"][key]["height_m"] = WALL_GRIP_M[JAW["label"]]
    s["pivot_turn"]["jaw_pins"] = JAW["pins"]
    return s


def jaw_frame(lean_xy, tilt_deg, yaw_deg):
    """Fingers down, leaned tilt_deg toward lean_xy, jaws closing along horizontal yaw_deg."""
    tilt = np.radians(tilt_deg)
    forward = np.r_[np.sin(tilt) * np.asarray(lean_xy), -np.cos(tilt)]
    close = np.array([np.cos(np.radians(yaw_deg)), np.sin(np.radians(yaw_deg)), 0.0])
    close -= forward * (close @ forward)
    close /= np.linalg.norm(close)
    return np.column_stack((forward, np.cross(close, forward), close))


def plan_push_path(scene, arm, park, tile, seed, *, height=0.025, direction=None):
    """Jaws closed, tip behind the tile's top on the robot side, push it away: it falls face up."""
    c = scene.tile_pose(tile)[:3]
    fwd = -scene.data.body(f"tile_{tile}").xmat.reshape(3, 3)[:, 2].copy() if direction is None else np.array(direction, float)
    fwd[2] = 0
    fwd /= np.linalg.norm(fwd)
    start = c - 0.009 * fwd
    start[2] = height
    end = start + 0.036 * fwd
    base = scene.data.body("left_base").xpos[:2]
    radial = c[:2] - base
    radial /= np.linalg.norm(radial)
    last = None
    # Jaws closed: the jaw yaw is free (the reviewed wrist_roll range has a gap near slot 15 for
    # jaws closing along x).
    options = [(tilt, lean, yaw, start_q) for tilt in (0, 20, 35, 50) for lean in (fwd[:2], radial)
               for yaw in (0, 180, 30, -30, 60, -60, 90, -90, 120, -120, 150, -150) for start_q in (seed, park)]
    for tol, (tilt, lean, yaw, start_q) in [(t, o) for t in (0.003, 0.006) for o in options]:
            rot = jaw_frame(lean, tilt, yaw)
            try:
                q, path = start_q, []
                for p in (np.r_[start[:2], 0.060], start, end, np.r_[end[:2], 0.060]):
                    q = arm.inverse(p, rot, seed=q, tolerance=tol)
                    q[-1] = max(-0.15, arm.limits[-1, 0])
                    path.append(q)
                return path, tilt
            except ValueError as exc:
                last = exc
    raise TurnFailed(f"hu push unreachable for tile {tile}: {last}")

class LeftRound(PivotTurn):
    def __init__(self, out, video, video_name="left_arm_round.mp4", *, settings=None):
        self.claim_flow = None
        TaiwaneseTurn.__init__(
            self, out, video, left_settings() if settings is None else settings, video_name=video_name
        )
        self.pt = self.settings["pivot_turn"]
        self.upright_preview = False
        self.timeline = []
        self.pins, self.pin_bits = [], {}          # screws are always on
        m = self.scene.model
        self.screw_geoms = [g for g in range(m.ngeom) if "jaw_screw" in (m.geom(g).name or "") and m.geom(g).name.startswith("left_")]
        # Plan with the real arm's reviewed ranges (RealArmModel uses the same MJCF joints).
        self.real = RealArmModel()
        self.real.base = np.array(self.scene.config["robot"]["mounts"]["left"], float)
        reviewed = self.real.limits(margin=0)
        lim = self.arm.limits
        self.mjcf_limits = lim.copy()
        lim[:5, 0] = np.maximum(lim[:5, 0], reviewed[:, 0])
        lim[:5, 1] = np.minimum(lim[:5, 1], reviewed[:, 1])
        self.out_of_review = 0
        self.spot = np.asarray(ft.FLIP_SPOT, float) - RealArmModel().base[:2] + self.real.base[:2]
        # Timing log of every commanded move.
        self.moves = []
        self.phase = "setup"
        original = self.arm.move_joints

        def logged(target, duration=1.0):
            start = self.scene.data.ctrl[self.arm.aids].copy()
            counts = np.abs(np.asarray(target) - start) * CPR
            self.moves.append((self.phase, float(duration), float(counts[:5].max()), float(counts[5])))
            return original(target, duration)

        self.arm.move_joints = logged
        self.park = np.clip(self.park, lim[:, 0], lim[:, 1])
        self.manual = []        # (phase, seconds) of stepping not done through move_joints

    def extra_cameras(self, cfg):
        cfg["robot"]["jaw_pins"] = JAW["pins"]
        sx, sy = np.asarray(ft.FLIP_SPOT)  # real base == sim left mount
        cams = cfg["camera_overrides"]
        cams["game_view"] = camera_toward([0.12, 0.66, 0.60], [-0.04, 0.05, 0.02], 42)
        cams["flip_closeup"] = camera_toward([sx - 0.13, sy + 0.12, 0.12], [sx + 0.005, sy, 0.012], 38)
        cams["seat2_view"] = camera_toward([0.62, 0.0, 0.36], [-0.10, 0.04, 0.01], 42)
        cams["upright_row"] = camera_toward([-0.48, 0.0, 0.48], [-0.075, 0.0, 0.015], 38)
        if cfg["taiwanese"].get("reserve_wall"):
            cams["claim_overhead"] = {"pos": [0, 0, 0.78], "xyaxes": [1, 0, 0, 0, 1, 0], "fovy": 43}
            cfg["table_rgba"] = [0.07, 0.28, 0.17, 1]

    # ---------- video ----------
    def frame(self, stage):
        if self.claim_flow is not None and self.claim_flow.show_table:
            return self.claim_flow.frame(stage)
        camera = "upright_row" if self.upright_preview else "game_view"
        bgr = cv2.cvtColor(self.scene.rgb(camera, *VIDEO_SIZE), cv2.COLOR_RGB2BGR)
        cv2.rectangle(bgr, (0, 0), (VIDEO_SIZE[0], 48), (22, 22, 22), -1)
        cv2.putText(bgr, f"{self.caption}   |   {stage}", (16, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (246, 246, 246), 2, cv2.LINE_AA)
        cv2.putText(bgr, f"sim t {self.scene.data.time:5.1f} s   phase: {self.phase}", (16, VIDEO_SIZE[1] - 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        if self.upright_preview:
            return bgr
        w, h = INSET
        y = 60
        for title, camera in (("flip spot close-up", "flip_closeup"), ("seat 2 (opponent) view", "seat2_view")):
            image = cv2.cvtColor(self.scene.rgb(camera, w, h), cv2.COLOR_RGB2BGR)
            x = VIDEO_SIZE[0] - w - 12
            bgr[y : y + h, x : x + w] = image
            cv2.rectangle(bgr, (x - 2, y - 2), (x + w + 1, y + h + 1), (240, 240, 240), 2)
            cv2.rectangle(bgr, (x, y), (x + w, y + 26), (22, 22, 22), -1)
            cv2.putText(bgr, title, (x + 8, y + 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (246, 246, 246), 1, cv2.LINE_AA)
            y += h + 14
        return bgr

    def hold(self, stage, seconds=1.0):
        super().hold(stage, seconds)

    # ---------- helpers ----------
    def step_manual(self, monitor, n):
        m, d = self.scene.model, self.scene.data
        for _ in range(n):
            mujoco.mj_step(m, d)
            monitor.step()
        self.manual.append((self.phase, n * m.opt.timestep))

    def wall_draw(self, tile, label, grasp_key="wall_grasp", caption=None):
        """Either jaw orientation: the reviewed wrist range allows only one in places."""
        g = self.turn[grasp_key]
        first = g.get("close_sign", 1)
        last = None
        for sign, tilt in [(sg, t) for t in (g.get("tilt_deg", 0), 10, 20) for sg in (first, -first)]:
            # Tilted (stacks further from the arm): sim window with screws is narrow, 23 mm only
            # (21 mm drags the tile below 6 mm, 25 mm drops it).
            self.turn[grasp_key] = {**g, "close_sign": sign, "tilt_deg": tilt,
                                    "height_m": g["height_m"] if tilt == g.get("tilt_deg", 0) else 0.023}
            try:
                return super().wall_draw(tile, label, grasp_key, caption)
            except TurnFailed as exc:
                last = exc
                if "ik_failed" not in str(exc):
                    raise
                self.report["operations"].pop()
        raise last

    def flat_pick(self, tile, label, caption):
        self.turn["flat_grasp"] = {**self.pt["flat_grasp"], "close_sign": 1}
        return self.wall_draw(tile, label, "flat_grasp", caption)

    def tip(self, tile, settings, monitor, label):
        """Push a standing tile's top away from the robot so it falls face up (same push as the hu)."""
        path, _ = self.push_path(tile, self.scene.data.ctrl[self.arm.aids].copy())
        for stage, q, sec in zip(("over the tile", "down behind its top", "push it over", "up"), path,
                                 (1.0, 0.4, 0.55, 0.35), strict=True):
            monitor.move(stage, q, sec)
        monitor.settle(0.3)

    def grip_candidates(self, key):
        g = self.turn[key]
        tilts = (g["tilt_deg"], 0, 20, 30)
        if self.settings.get("middle_slot_regrip"):
            tilts += (5,)
        return [(sign, tilt) for sign in (g["sign"], -g["sign"]) for tilt in tilts]

    def place_reachable(self, tile, key, sign, tilt, center, above, tile_rotation):
        """Would a grip (sign, tilt) let place_held put the tile at center with tile_rotation?
        Same frames as try_grasp and place_held, solved before anything moves."""
        g = self.turn[key]
        pose = self.scene.tile_pose(tile)
        base = self.scene.data.body("left_base").xpos
        radial = pose[:2] - base[:2]
        radial /= np.linalg.norm(radial)
        R = top_down(sign, radial, tilt)
        tool = np.array([pose[0] + sign * (0.020 - self.scene.config["tile_size"][2] / 2), pose[1], g["height_m"]])
        offset = R.T @ (pose[:3] - tool)
        rot = tile_rotation @ self.axes(tile).T @ R
        try:
            q = self.arm.inverse(tool, R, seed=self.park, tolerance=0.002)
            q = self.arm.inverse(np.r_[center[:2], above] - rot @ offset, rot, seed=q, tolerance=0.008)
            self.arm.inverse(np.asarray(center) - rot @ offset, rot, seed=q, tolerance=0.008)
            return True
        except ValueError:
            return False

    def upright_pick(self, tile, key, label, candidates=None):
        g = self.turn[key]
        monitor = OperationMonitor(self.scene, self.arm, tile, self.capture)
        for sign, tilt in candidates or self.grip_candidates(key):
            if True:
                grasp = try_grasp(self.scene, self.arm, tile, sign, g["height_m"], g["opening_rad"],
                                  self.hold_steps, tilt, on_step=monitor.step)
                if grasp["status"] != "ik_failed":
                    if not grasp["success"]:
                        raise TurnFailed(f"{label}: could not lift ({grasp['status']}) {json.dumps({k: v for k, v in grasp.items() if k != 'detail'})}")
                    return monitor, grasp
        raise TurnFailed(f"{label}: no reachable upright grip")

    # ---------- the flip, as scripts/flip_tile.py does it ----------
    def flip_toward_robot(self, tile, monitor):
        s, m, d = self.scene, self.scene.model, self.scene.data
        pos = s.tile_pose(tile)[:3]
        ax = self.axes(tile)
        u = ax[:2, 1] / np.linalg.norm(ax[:2, 1])
        u = u if u[0] > 0 else -u            # toward the far edge (away from the robot)
        try:
            if FLIP["mode"] == "hang":
                plan = ft.plan_hang(self.real, pos[:2], u, (0.030, 0.022, 0.014))
            else:
                plan = ft.plan_flip(self.real, pos[:2], u, (0.030, 0.022, 0.014))
        except Exception as exc:  # gt.Halt
            raise TurnFailed(f"flip plan failed: {exc}")
        # The real planner checks the reviewed raw ranges; the MJCF wrist_flex stops at 1.658 rad,
        # a little below the real arm's reviewed top. Only the free-space hover goes past it.
        lo, hi = self.arm.limits[:5, 0], self.arm.limits[:5, 1]
        for key in ("hover", "above", "pinch", "up"):
            over = float(np.max(np.maximum(lo - plan[key], plan[key] - hi)))
            if over > (0.08 if key == "hover" else 1e-6):
                raise TurnFailed(f"flip {key} is {over:.3f} rad outside the sim joint range")
            plan[key] = np.clip(plan[key], lo, hi)
        plan["arc"] = [np.asarray(q) for q in plan["arc"]]
        if any(np.any(q < lo - 1e-6) or np.any(q > hi + 1e-6) for q in plan["arc"]):
            raise TurnFailed("flip arc outside the sim joint range")
        self.caption = "Robot: pinch, lift the near end, tile stands facing the robot"
        aids = self.arm.aids
        monitor.move("to the flip spot", np.r_[plan["hover"], OPEN], 1.2)
        monitor.move("above the near end", np.r_[plan["above"], OPEN], 0.8)
        monitor.move("down to the pinch", np.r_[plan["pinch"], OPEN], 0.9)
        # Close until both jaws (screw heads) touch the tile, as the real gripper stalls at its torque cap.
        tile_body = m.body(f"tile_{tile}").id
        jaws = {m.body("left_gripper").id, m.body("left_moving_jaw_so101_v1").id}
        gq = m.jnt_qposadr[m.joint("left_gripper").id]
        target, contact = OPEN, None
        monitor.stage = "close to contact"
        steps = 0
        while target > -0.3:
            target -= 0.003
            d.ctrl[aids[-1]] = target
            for _ in range(5):
                mujoco.mj_step(m, d)
                monitor.step()
            steps += 5
            touching = set()
            for c in d.contact[: d.ncon]:
                b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
                if tile_body in (b1, b2):
                    touching.add(b2 if b1 == tile_body else b1)
            if jaws <= touching:
                contact = float(d.qpos[gq])
                break
        self.manual.append((self.phase, steps * m.opt.timestep))
        if contact is None:
            raise TurnFailed("flip: jaws never touched the tile")
        hold = contact - ft.PINCH_SQUEEZE / CPR
        monitor.move("squeeze 25 counts past contact", np.r_[plan["pinch"], hold], 0.3)
        prev = plan["pinch"]
        hang = FLIP["mode"] == "hang"
        for k, q in enumerate(plan["arc"][1:], 1):
            counts = float(np.max(np.abs(np.asarray(q) - prev)) * CPR)
            if hang:
                stage = "lift, tile swings down" if k <= plan["top_index"] else "lower the hanging tile"
            else:
                stage = f"lift the near end ({k * ft.STEP_DEG} deg)"
            monitor.move(stage, np.r_[q, hold], max(0.25, counts / ft.ARC_SPEED))
            prev = np.asarray(q)
            if hang and k == plan["top_index"]:
                monitor.settle(ft.HANG_DWELL_S)   # real --auto dwell: the swinging tile settles before lowering
        monitor.settle(0.3)
        monitor.move("release", np.r_[plan["arc"][-1], OPEN], 0.4)
        monitor.move("rise", np.r_[plan["up"], OPEN], 0.7)
        monitor.move("park (out of the camera view)", self.park, 1.1)
        monitor.settle(0.3)
        ax = self.axes(tile)
        return {"face_toward_robot": float(-ax[0, 2]), "glyph_up": float(ax[2, 1]),
                "stood_at_m": s.tile_pose(tile)[:3].tolist(), "contact_rad": contact,
                "fixed_jaw_side": plan["side"]}

    def lay_flat(self, tile, monitor, center_xy, rotation, stage):
        """Face down at the flip spot. Small yaws are allowed: scripts/flip_tile.py accepts a tile up to
        YAW_TOL_DEG (12) off its outline and plans the flip along the tile's real axis."""
        placement = {**self.pt["flat_place"], "center_m": [*center_xy, 0.0095]}
        for yaw in (0, 6, -6, 10, -10):
            for turn in (0.0, np.pi):
                target = Rotation.from_euler("z", turn + np.radians(yaw)).as_matrix() @ rotation
                try:
                    place_held(self.scene, self.arm, tile, self.park, placement, monitor,
                               tile_rotation=target, park_after=False)
                    self.lay_yaw = yaw
                    return turn == 0.0
                except ValueError:
                    continue
        raise TurnFailed(f"{stage}: no reachable flat placement")

    def draw_flip_read(self, tile, label, grasp_key):
        monitor, grasp = self.wall_draw(tile, label, grasp_key)
        self.mark(f"drew {label}")
        self.caption = "Robot: lay it face down on its own side"
        upright_glyph = self.lay_flat(tile, monitor, self.spot, FLAT_FOR_FLIP, "lay flat")
        self.mark("laid face down at the flip spot")
        flip = self.flip_toward_robot(tile, monitor)
        ok = flip["face_toward_robot"] > 0.97 and abs(flip["glyph_up"]) > 0.97
        self.finish(f"{label}: flip up facing the robot", tile, monitor, ok, grasp=grasp, laid_glyph_toward_robot=upright_glyph,
                    lay_yaw_deg=self.lay_yaw, **flip)
        self.mark("standing, facing the robot")
        self.caption = "Robot: D435i reads the tile (only the robot can see its face)"
        readout_writer = None if self.upright_preview else self.writer
        readout = camera_readout(self.scene, self.rig, self.scene.tile_pose(tile).copy(), 17, self.out, readout_writer)
        self.report.setdefault("reads", []).append({"tile_type": self.identities[tile], "readout": readout})
        self.hold(f"D435i reads {self.identities[tile]}", 1.0)
        return monitor

    def discard_stances(self, goal_xy):
        facing = Rotation.from_quat(np.roll(self.scene.config["spare_slot_pose"][3:], -1)).as_matrix()
        for yaw in (0, -10, 10, -15, -20, 20, -25, -30):
            turn = Rotation.from_euler("z", yaw, degrees=True).as_matrix()
            stand = np.asarray(goal_xy) - FALL_M * turn[:2, 0]      # measured: lands about 29 mm ahead
            yield yaw, [*stand, 0.019], turn @ facing

    def stand_and_tip(self, tile, key, label, goal_xy):
        """Pick an upright tile, stand it near the destination and tip it face up."""
        settings = self.turn["discard_placement"]
        stances = list(self.discard_stances(goal_xy))
        for preferred in stances:
            _, center, facing = preferred
            good = [c for c in self.grip_candidates(key)
                    if self.place_reachable(tile, key, *c, center, settings["above_m"], facing)]
            if good:
                break
        else:
            raise TurnFailed(f"{label}: no grip can stand the tile there")
        monitor, grasp = self.upright_pick(tile, key, label, good)
        # The real grip can sit a little off the planned one (the tile settles between the jaws).
        # place_held solves its IK before moving, so the other stand yaws can be tried with the tile in hand.
        last = None
        for yaw, center, facing in (preferred, *[s for s in stances if s[0] != preferred[0]]):
            try:
                place_held(self.scene, self.arm, tile, self.park, {**settings, "center_m": center, "tolerance_m": 0.012},
                           monitor, park_after=False, tile_rotation=facing)
                break
            except ValueError as exc:
                last = exc
        else:
            raise TurnFailed(f"{label}: held tile cannot be stood at any yaw: {last}")
        stood = self.scene.tile_pose(tile)[:3].copy()
        self.tip(tile, None, monitor, label)
        pos = self.scene.tile_pose(tile)[:3]
        print(f"   {label}: stood at {stood.round(4)} yaw {yaw} -> {pos.round(4)}", flush=True)
        error = float(np.linalg.norm(pos[:2] - np.asarray(goal_xy)))
        grasp["stand_yaw_deg"] = yaw
        return monitor, grasp, error

    def expose_flower(self, tile, monitor):
        self.caption = f"Robot: {self.identities[tile]} is a flower: show it face up in the flower area"
        goal = np.asarray(self.pt["flower_xy_m"], float)
        monitor, grasp, error = self.stand_and_tip(tile, "gap_grasp", "flower", goal)
        self.finish("flower to exposed area", tile, monitor, error < 0.015 and self.axes(tile)[2, 2] > 0.98,
                    position_error_mm=1000 * error, grasp=grasp)
        self.mark("flower exposed")

    def discard(self, slot, goal_xy=None, *, meld=None):
        tile = self.hand.pop(slot)
        operation = f"discard slot {slot}"
        self.caption = f"Robot: discard {self.identities[tile]} from slot {slot}"
        if meld:
            operation = f"expose slot {slot} for {meld}"
            self.caption = f"Robot: take {self.identities[tile]} from slot {slot} for {meld}"
        goal = np.asarray(self.settings["robot_discard_xy"] if goal_xy is None else goal_xy)
        monitor, grasp, error = self.stand_and_tip(tile, "hand_grasp", operation, goal)
        return self.finish(operation, tile, monitor, error < 0.015 and self.axes(tile)[2, 2] > 0.98,
                           position_error_mm=1000 * error, grasp=grasp)

    def close_gap(self, slot, slot_pose, *, from_row=False, source_slot=17):
        tile = self.hand[source_slot]
        source = f"slot {source_slot}" if from_row else "the flip spot"
        self.caption = f"Robot: move {self.identities[tile]} from {source} into slot {slot}"
        if slot == 17:
            self.caption = f"Robot: insert drawn tile {self.identities[tile]} at the end of the row"
        placement = {**self.turn["slot_placement"], "center_m": [*slot_pose[:2], 0.018]}
        facing = Rotation.from_quat(np.roll(slot_pose[3:], -1)).as_matrix()
        good = [c for c in self.grip_candidates("gap_grasp")
                if self.place_reachable(tile, "gap_grasp", *c, placement["center_m"], placement["above_m"], facing)]
        monitor, grasp = self.upright_pick(tile, "gap_grasp", "new tile", good or None)
        place_held(self.scene, self.arm, tile, self.park, placement, monitor, tile_rotation=facing)
        pos = self.scene.tile_pose(tile)[:3]
        error = float(np.linalg.norm(pos[:2] - slot_pose[:2]))
        result = self.finish(f"new tile -> slot {slot}", tile, monitor,
                           error < 0.005 and self.axes(tile)[2, 1] > 0.98 and self.axes(tile)[0, 2] < -0.98,
                           position_error_mm=1000 * error, grasp=grasp)
        del self.hand[source_slot]
        self.hand[slot] = tile
        return result

    def refill_middle_slot(self, slot_pose, *, source_slot=17):
        """Regrip the drawn tile so the wrist can reach the center of the row."""
        tile = self.hand[source_slot]
        facing = Rotation.from_quat(np.roll(slot_pose[3:], -1)).as_matrix()
        regrip_facing = Rotation.from_euler("z", -45, degrees=True).as_matrix() @ facing
        placement = self.turn["slot_placement"]
        self.caption = "Robot: set the drawn tile down to change grip"
        monitor, grasp = self.upright_pick(tile, "gap_grasp", "middle-slot staging", [(1, 5)])
        place_held(
            self.scene, self.arm, tile, self.park,
            {**placement, "center_m": [-0.160, 0.080, 0.018], "above_m": 0.080},
            monitor, tile_rotation=regrip_facing,
        )
        self.finish("middle-slot regrip staging", tile, monitor, self.axes(tile)[2, 1] > 0.98, grasp=grasp)

        self.caption = "Robot: regrip and fill the opening in slot 9"
        position = self.scene.tile_pose(tile)[:3]
        grip_target = np.array([position[0] - 0.007, position[1], 0.022])
        monitor = OperationMonitor(self.scene, self.arm, tile, self.capture)
        grasp = lift_with_contact(
            self.scene, self.arm, tile, grip_target, top_down(-1), 0.70,
            self.hold_steps, on_step=monitor.step,
        )
        if not grasp["success"]:
            raise TurnFailed(f"Middle-slot regrip failed: {grasp}")
        # Compensate for the measured release offset of this regrip in the fixture.
        center = [slot_pose[0] + 0.006, slot_pose[1] + 0.003, 0.018]
        place_held(
            self.scene, self.arm, tile, self.park, {**placement, "center_m": center},
            monitor, tile_rotation=facing,
        )
        error = float(np.linalg.norm(self.scene.tile_pose(tile)[:2] - slot_pose[:2]))
        self.finish(
            "new tile -> slot 9", tile, monitor,
            error < 0.005 and self.axes(tile)[2, 1] > 0.98 and self.axes(tile)[0, 2] < -0.98,
            position_error_mm=1000 * error, grasp=grasp,
        )
        self.hand[9] = self.hand.pop(source_slot)

    # ---------- hu ----------
    def push_path(self, tile, seed, *, height=0.025, direction=None):
        return plan_push_path(self.scene, self.arm, self.park, tile, seed, height=height, direction=direction)

    def hu(self, drawn, *, already_in_row=False):
        self.phase = "hu"
        self.caption = f"Robot: {self.identities[drawn]} completes the hand. HU! (self-drawn)"
        self.hold("hu declared", 1.5)
        if not already_in_row:
            self.hand[17] = drawn
            self.close_gap(17, np.array(self.scene.config["spare_slot_pose"]))
        self.caption = "Robot: HU! push the whole hand face up"
        order = [self.hand[k] for k in sorted(self.hand, reverse=True)]   # nearest the arm first
        standing_before = {t: self.axes(t)[2, 1] > 0.9 for t in order}
        knocked_early = []
        tilts = {}
        retries = []
        q = self.scene.data.ctrl[self.arm.aids].copy()

        def push(tile, i, *, correction=False):
            nonlocal q
            monitor = OperationMonitor(self.scene, self.arm, tile, self.capture)
            options = {"height": 0.019, "direction": [1, 0, 0]} if correction else {}
            path, tilt = self.push_path(tile, q, **options)
            name = self.identities[tile] + f"#{i}"
            tilts[name] = tilt
            action = "finish tipping" if correction else "push"
            self.caption = f"Robot: Hu, {action} {self.identities[tile]} ({i + 1}/{len(order)})"
            for stage, qq, sec in zip(
                ("over the tile", "down behind its top", "push it over", "up"), path,
                (0.9 if i == 0 else 0.55, 0.35, 0.5, 0.3), strict=True,
            ):
                monitor.move(stage, qq, sec)
            q = path[-1]
            if monitor.arm_table_steps or monitor.arm_arm_steps or monitor.limit_steps:
                raise TurnFailed(f"Hu push for {name} failed collision or joint checks")

        for i, tile in enumerate(order):
            if self.axes(tile)[2, 1] < 0.9 and standing_before[tile]:
                knocked_early.append(self.identities[tile])
            if self.axes(tile)[2, 2] <= 0.95:
                print(f"Hu reveal {i + 1}/{len(order)}: {self.identities[tile]}", flush=True)
                push(tile, i)
        for i, tile in enumerate(order):
            if self.axes(tile)[2, 2] <= 0.95:
                retries.append(self.identities[tile] + f"#{i}")
                print(f"Finishing the reveal of {self.identities[tile]}", flush=True)
                push(tile, i, correction=True)
        self.arm.on_step = None
        monitor = OperationMonitor(self.scene, self.arm, order[0], self.capture)
        monitor.move("park", self.park, 1.2)
        monitor.settle(0.8)
        faces = {self.identities[t] + f"#{i}": round(float(self.axes(t)[2, 2]), 3) for i, t in enumerate(order)}
        ok = all(v > 0.95 for v in faces.values())     # tipped early by a neighbour's push is reported, not failed
        rec = {"operation": "hu: whole hand face up", "face_up_alignment": faces, "jaw_tilt_deg": tilts,
               "knocked_before_its_push": knocked_early, "correction_pushes": retries, "success": bool(ok)}
        self.report["operations"].append(rec)
        print(json.dumps(rec), flush=True)
        if not ok:
            raise TurnFailed("hu: not every tile ended face up")
        self.caption = f"HU! {self.identities[drawn]} completes the hand"
        self.hold("hand shown", 3.0)

    def hu_only(self):
        """Skip the turns: the winning tile goes straight to the spare slot, then the real hu sequence
        (move it into slot 17, push all 17). Same starting hand for every jaw, to compare jaws on the hu
        alone. Pictures are saved only when a renderer is available (MUJOCO_GL is not 'disable')."""
        import os
        import traceback

        s = self.scene
        try:
            tile = next(t for t in self.wall if self.identities[t] == WIN_TILE)
            s.set_tile_pose(tile, np.array(s.config["spare_slot_pose"], float))
            self.wall.remove(tile)
            mujoco.mj_forward(s.model, s.data)
            s.step(0.4)
            t0 = s.data.time
            self.hu(tile)
            self.report["sim_seconds"] = {"hu": round(s.data.time - t0, 1)}
            self.report["success"] = True
        except (TurnFailed, ValueError, RuntimeError) as exc:
            self.report["error"] = str(exc)
            self.report["traceback"] = traceback.format_exc(limit=6)
            print(self.report["traceback"], flush=True)
        finally:
            self.report["timing"] = self.timing()
            if self.writer is not None:
                self.writer.release()
            if os.environ.get("MUJOCO_GL") != "disable":
                cv2.imwrite(str(self.out / "hu_only_top_down.png"), cv2.cvtColor(s.rgb("top_down", 1600, 1200), cv2.COLOR_RGB2BGR))
            (self.out / "hu_only_result.json").write_text(json.dumps(self.report, indent=2, default=float) + "\n")
            s.close()
        return self.report

    # ---------- round ----------
    def run_upright_turn(self, *, full_round=False, silent_claims=False, claim_weights=None, player_view=False):
        """Play one upright robot turn or run the four-seat fixture through Hu."""
        scene = self.scene
        original_hand = self.hand.copy()
        slot_poses = {slot: scene.tile_pose(tile) for slot, tile in original_hand.items()}
        slot_poses[17] = np.asarray(scene.config["spare_slot_pose"])
        tracker = GameStateTracker.replay([
            GameEvent(
                "start", 1, EventType.HAND_STARTED, 0, robot_seat=0,
                robot_hand=tuple(self.identities[tile] for tile in original_hand.values()),
            ),
        ])
        counts = [len(tracker.snapshot().robot_hand)]

        def confirm(event_type, face=None, source=None, *, seat=0):
            sequence = tracker.snapshot().sequence + 1
            tracker.apply_event(GameEvent(
                f"event-{sequence}", sequence, event_type, seat, face, source_event_id=source,
            ))
            if seat == 0 and event_type in (EventType.DRAW_CONFIRMED, EventType.DISCARD_CONFIRMED):
                counts.append(len(tracker.snapshot().robot_hand))

        def row_image(name):
            image = cv2.cvtColor(scene.rgb("upright_row", *VIDEO_SIZE), cv2.COLOR_RGB2BGR)
            if not cv2.imwrite(str(self.out / f"{name}.png"), image):
                raise RuntimeError(f"Could not save {name}.png")
            if self.writer is not None:
                cv2.rectangle(image, (0, 0), (VIDEO_SIZE[0], 48), (22, 22, 22), -1)
                cv2.putText(image, self.caption, (16, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                            (246, 246, 246), 2, cv2.LINE_AA)
                for _ in range(2 * VIDEO_FPS):
                    self.writer.write(image)

        try:
            self.upright_preview = True
            if self.writer is not None and not self.writer.isOpened():
                raise RuntimeError("Could not open the upright turn video encoder")
            self.phase = "upright hand"
            self.caption = "Before: 16 upright tiles in the robot's hand"
            row_image("before")
            self.head_home_y = float(scene.tile_pose(self.wall[0])[1])
            discard_targets = {
                0: (self.settings["robot_discard_xy"], self.settings.get("second_discard_xy", [0.040, 0.100])),
                1: ([0.126, -0.140], [0.150, -0.140]),
                2: ([0.115, 0.036], [0.115, 0.060]),
                3: ([0.080, 0.125], [0.080, 0.156]),
            }
            if silent_claims:
                self.claim_flow = UprightClaimFlow(
                    self, discard_targets, claim_weights, player_view=player_view,
                )
                self.claim_flow.show_table = True
                self.claim_flow.status = "Seat 0 starts with 16 upright tiles"
                self.caption = "Opening layout: four dealt hands and the wall"
                self.hold("start of the hand", 2)
                self.claim_flow.show_table = False
            self.report["hu_checks"] = []
            self.report["decisions"] = []
            while tracker.snapshot().phase != Phase.ENDED:
                seat = tracker.snapshot().current_seat
                discard_index = len(tracker.snapshot().discards[seat])
                if not self.wall or self.identities[self.wall[0]].endswith("f"):
                    raise TurnFailed("The ordinary-turn fixture requires a regular wall draw")
                if seat:
                    self.phase = f"seat {seat} turn"
                    if self.claim_flow is not None:
                        discarded_tile = self.claim_flow.opponent_action(tracker.snapshot(), confirm)
                        discard = self.identities[discarded_tile]
                    else:
                        if discard_index >= len(discard_targets[seat]):
                            raise TurnFailed("The round fixture has used its scripted opponent slots")
                        discard = self.opponent_turn(seat, discard_targets[seat][discard_index])
                        confirm(EventType.DRAW_CONFIRMED, seat=seat)
                        confirm(EventType.DISCARD_CONFIRMED, discard, seat=seat)
                    snapshot = tracker.snapshot()
                    hu = can_hu(snapshot)
                    self.report["hu_checks"].append({"seat": seat, "source": "discard", "tile": discard, "hu": hu})
                    if hu:
                        confirm(EventType.HU_CONFIRMED, source=snapshot.last_discard.event_id)
                        self.caption = f"Robot calls Hu on seat {seat}'s {discard}"
                        row_image("after")
                        break
                    if self.claim_flow is not None and self.claim_flow.resolve(tracker, discarded_tile):
                        continue
                    confirm(EventType.NO_CLAIM_CONFIRMED, source=snapshot.last_discard.event_id, seat=seat)
                    continue

                self.phase = "robot draw"
                if len(counts) > 1:
                    self.slide_wall_end()
                drawn = self.wall[0]
                print("Drawing from the wall and flipping the tile upright…", flush=True)
                self.draw_flip_read(drawn, "head", "wall_grasp")
                face = self.identities[drawn]
                self.phase = "insert draw before deciding"
                print(f"Inserting the drawn {face} into the hand before deciding…", flush=True)
                self.hand[17] = drawn
                self.close_gap(17, slot_poses[17])
                confirm(EventType.DRAW_CONFIRMED, face)
                self.caption = f"Draw complete: {face} is upright in slot 17"
                row_image(f"draw_{discard_index + 1}_in_hand")
                snapshot = tracker.snapshot()
                hu = can_hu(snapshot)
                self.report["self_draw_hu"] = hu
                self.report["hu_checks"].append({"seat": seat, "source": "draw", "tile": face, "hu": hu})
                if hu:
                    confirm(EventType.HU_CONFIRMED, source=snapshot.last_draw.event_id)
                    if full_round:
                        print(f"Self-draw Hu on {face}. Revealing the hand…", flush=True)
                        self.hu(drawn, already_in_row=True)
                    self.caption = f"Self-draw Hu on {face}"
                    row_image("after")
                    break

                if discard_index >= len(discard_targets[seat]):
                    raise TurnFailed("The round fixture has used its robot discard slots")
                self.play_upright_discard(
                    drawn, snapshot, confirm, row_image, discard_targets[seat][discard_index],
                    slot_poses,
                )
                expected = Counter(tracker.snapshot().robot_hand)
                actual = Counter(self.identities[tile] for tile in self.hand.values())
                if self.hand.keys() != original_hand.keys() or actual != expected:
                    raise TurnFailed("The physical row and tracked hand disagree")
                confirm(EventType.NO_CLAIM_CONFIRMED, source=tracker.snapshot().last_discard.event_id)
                if not full_round:
                    break
            if silent_claims and (
                tracker.snapshot().phase != Phase.ENDED
                or not self.report.get("self_draw_hu")
                or len(self.report["camera_claims"]) != 3
            ):
                raise TurnFailed("The fixture did not verify all three claims and a self-draw Hu")
            self.report["success"] = True
        except (TurnFailed, ValueError, RuntimeError, ImportError) as exc:
            self.report["error"] = str(exc)
        finally:
            if self.writer is not None:
                self.writer.release()
            scene.close()
        events = tracker.event_history()
        self.report.update(
            robot_hand_counts=counts, events=[asdict(event) for event in events],
            game_state=asdict(tracker.snapshot()),
            replay_matches=GameStateTracker.replay(events).snapshot() == tracker.snapshot(),
        )
        (self.out / "result.json").write_text(json.dumps(self.report, indent=2, default=float) + "\n")
        return self.report

    def play_upright_discard(self, drawn, snapshot, confirm, row_image, target, slot_poses, *, slot_faces=None):
        print("Ranking discards and checking which hand slots the arm can reach…", flush=True)
        faces = slot_faces if slot_faces is not None else {slot: self.identities[tile] for slot, tile in self.hand.items()}
        scores = rank_discards(snapshot, list(faces.values()))
        placements = self.turn["slot_placement"]
        tested_slot = self.settings["robot_discard_slot"]
        slots_by_face = sorted(self.hand, key=lambda slot: (slot != tested_slot, slot))
        for score in scores:
            for slot in slots_by_face:
                if faces[slot] != score["tile"]:
                    continue
                tile = self.hand[slot]
                # Corrections to a tile's resting pose must not accumulate across turns.
                pose = slot_poses[slot]
                rotation = Rotation.from_quat(np.roll(pose[3:], -1)).as_matrix()
                middle_regrip = slot == 9 and self.settings.get("middle_slot_regrip")
                if middle_regrip:
                    stage_rotation = Rotation.from_euler("z", -45, degrees=True).as_matrix() @ rotation
                    if not self.place_reachable(
                        drawn, "gap_grasp", 1, 5, [-0.160, 0.080, 0.018], 0.080, stage_rotation,
                    ):
                        continue
                elif slot != 17 and not any(self.place_reachable(
                    drawn, "gap_grasp", *grip, [*pose[:2], 0.018], placements["above_m"], rotation,
                ) for grip in self.grip_candidates("gap_grasp")):
                    continue
                if any(self.place_reachable(
                    tile, "hand_grasp", *grip, center, self.turn["discard_placement"]["above_m"], facing,
                ) for _, center, facing in self.discard_stances(target)
                    for grip in self.grip_candidates("hand_grasp")):
                    break
            else:
                continue
            break
        else:
            raise TurnFailed("No upright hand slot passed the discard and replacement IK checks")

        decision = {"slot": slot, "discard": faces[slot], "ranked_row_faces": scores}
        self.report["decision"] = decision
        self.report["decisions"].append(decision)
        self.phase = "discard from upright hand"
        print(f"Removing {faces[slot]} from upright slot {slot}…", flush=True)
        self.discard(slot, target)
        confirm(EventType.DISCARD_CONFIRMED, faces[slot])
        self.caption = f"Discarded {faces[slot]} from slot {slot}. The gap is visible."
        row_image("gap")
        if slot != 17:
            self.phase = "close gap in upright hand"
            print(f"Moving the tile from slot 17 into the opening at slot {slot}…", flush=True)
            if middle_regrip:
                self.refill_middle_slot(pose)
            else:
                self.close_gap(slot, pose, from_row=True)
            self.caption = f"Filled slot {slot} with the drawn {self.identities[drawn]}"
        row_image("after")

    def robot_turn_one(self):
        self.phase = "robot turn 1"
        slot = self.settings["robot_discard_slot"]
        slot_pose = self.scene.tile_pose(self.hand[slot]).copy()
        tile = self.wall[0]
        monitor = self.draw_flip_read(tile, "head", "wall_grasp")
        if self.identities[tile].endswith("f"):
            self.phase = "robot turn 1 (flower)"
            self.expose_flower(tile, monitor)
            tile = self.wall[-1]
            monitor = self.draw_flip_read(tile, "tail (flower replacement)", "tail_grasp")
        self.phase = "robot turn 1 (discard)"
        self.hand[17] = tile
        self.discard(slot)
        self.mark("discarded")
        self.close_gap(slot, slot_pose)
        self.mark("new tile in the gap, parked")

    def slide_wall_end(self):
        """Table convention for a one-arm robot (scripted human action, kinematic): before the
        robot draws, a player slides the near wall so its live end is back at the robot's corner.
        The left arm's straight-down wall grip only reaches the first stacks; one stack further it
        needs a tilted grip that then cannot lay the tile square at the flip spot."""
        s = self.scene
        near = [t for t in self.wall if self.placements[t].get("wall_name") == "near"]
        if not near or self.wall[0] not in near:
            return 0.0
        home = self.head_home_y
        shift = home - s.tile_pose(self.wall[0])[1]
        if abs(shift) < 0.003:
            return 0.0
        self.caption = "Seat 3 (human) slides the wall's live end back to the robot's corner"
        start = {t: s.tile_pose(t).copy() for t in near}
        steps = max(1, round(1.0 * VIDEO_FPS))
        for k in range(1, steps + 1):
            f = k / steps
            for t in near:
                pose = start[t].copy()
                pose[1] += shift * f
                s.set_tile_pose(t, pose)
            mujoco.mj_forward(s.model, s.data)
            if self.writer is not None:
                self.writer.write(self.frame("sliding the wall"))
        s.step(0.3)
        self.report["operations"].append({"operation": "human: slide wall end", "shift_mm": round(1000 * shift, 1),
                                          "stacks_moved": len(near) // 2})
        print(f"wall slid {1000 * shift:.1f} mm", flush=True)
        return shift

    def run(self, opponents=True):
        s = self.scene
        t = {}
        try:
            self.hold(f"start: left arm, {JAW['label']} on both jaws", 1.5)
            t0 = s.data.time
            self.head_home_y = float(s.tile_pose(self.wall[0])[1])
            self.robot_turn_one()
            t["robot turn 1"] = s.data.time - t0
            self.hold(f"robot turn 1 done in {t['robot turn 1']:.1f} s (sim)", 1.0)
            self.phase = "opponents"
            for seat, xy in ((1, [0.126, -0.140]), (2, [0.115, 0.036]), (3, [0.080, 0.125])):
                self.opponent_turn(seat, xy)
            self.slide_wall_end()
            self.phase = "robot turn 2"
            t1 = s.data.time
            tile = self.wall[0]
            self.draw_flip_read(tile, "head", "wall_grasp")
            if self.identities[tile] != WIN_TILE:
                raise TurnFailed(f"drew {self.identities[tile]}, the script expected {WIN_TILE}")
            t["robot turn 2 (draw to read)"] = s.data.time - t1
            t2 = s.data.time
            self.hu(tile)
            t["hu"] = s.data.time - t2
            self.report["success"] = True
        except (TurnFailed, ValueError, RuntimeError) as exc:
            import traceback

            self.report["error"] = str(exc)
            self.report["traceback"] = traceback.format_exc(limit=6)
            print(self.report["traceback"], flush=True)
            self.hold(f"stopped: {exc}", 2.0)
        finally:
            self.report["timeline"] = self.timeline
            self.report["sim_seconds"] = {k: round(v, 1) for k, v in t.items()}
            self.report["timing"] = self.timing()
            if self.writer is not None:
                self.writer.release()
            for camera, name, size in (("game_view", "final_view", (1600, 1200)), ("top_down", "final_top_down", (1600, 1400)),
                                       ("seat2_view", "final_seat2_view", (1600, 1200))):
                cv2.imwrite(str(self.out / f"{name}.png"), cv2.cvtColor(s.rgb(camera, *size), cv2.COLOR_RGB2BGR))
            (self.out / "result.json").write_text(json.dumps(self.report, indent=2, default=float) + "\n")
            s.close()
        return self.report

    def timing(self):
        """Per phase: sim seconds, and the real arm's minimum at each approved cap (a move can't be
        faster than its largest joint change / cap; the gripper uses grasp.gripper_speed_raw 100)."""
        out = {}
        for phase, sec, arm_counts, grip_counts in self.moves:
            row = out.setdefault(phase, {"moves": 0, "sim_s": 0.0, **{f"real_min_s_at_{c}": 0.0 for c in CAPS}})
            row["moves"] += 1
            row["sim_s"] += sec
            for c in CAPS:
                row[f"real_min_s_at_{c}"] += max(sec, arm_counts / c, grip_counts / 100)
        for phase, sec in self.manual:
            row = out.setdefault(phase, {"moves": 0, "sim_s": 0.0, **{f"real_min_s_at_{c}": 0.0 for c in CAPS}})
            row["sim_s"] += sec
            for c in CAPS:
                row[f"real_min_s_at_{c}"] += sec
        return {k: {a: round(b, 1) if isinstance(b, float) else b for a, b in v.items()} for k, v in out.items()}


def add_round_options(parser):
    parser.add_argument("--jaw", choices=sorted(JAWS), default="ball4", help="finger tip hardware")
    parser.add_argument("--flip", choices=("arc", "hang"), default="arc",
                        help="arc: the old lift on the arc. hang: lift straight up, tile hangs, lower (worked on the real arm)")
    parser.add_argument("--wall-grip-mm", type=float, help="override the wall grip height for this jaw (sweeps)")


def apply_round_options(args):
    JAW["pins"], JAW["label"] = JAWS[args.jaw]
    FLIP["mode"] = args.flip
    if args.wall_grip_mm is not None:
        WALL_GRIP_M[JAW["label"]] = args.wall_grip_mm / 1000


def round_tag(args):
    """Output folder name: the jaw, plus the flip and wall grip when they are not the defaults (no overwrites)."""
    tag = args.jaw + ("" if args.flip == "arc" else f"_{args.flip}")
    return tag + ("" if args.wall_grip_mm is None else f"_wall{args.wall_grip_mm:g}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/left_arm_round")
    parser.add_argument("--video", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--auto-turn", action="store_true", help="Play one automatic turn using the upright hand row")
    mode.add_argument("--auto-round", action="store_true", help="Play a four-seat fixture through Hu")
    mode.add_argument("--middle-slot-turn", action="store_true", help="Play the tested middle-slot discard and refill fixture")
    mode.add_argument("--hu-only", action="store_true", help="skip the turns, only the left arm hu")
    add_round_options(parser)
    parser.add_argument("--tile-seed", type=int, help="Vary tile faces in the middle-and-end automatic round")
    parser.add_argument("--silent-claims", action="store_true", help="Observe three silent opponent claims during the round")
    parser.add_argument("--claim-weights", type=Path, help="Use these YOLO weights for claim detection")
    parser.add_argument("--claim-view", choices=("overhead", "player"),
                        help="Camera that supplies the silent claim detections (default: player)")
    args = parser.parse_args()
    if args.tile_seed is not None and not args.auto_round:
        parser.error("--tile-seed requires --auto-round")
    if args.silent_claims:
        if not args.auto_round or args.tile_seed not in (None, 867):
            parser.error("--silent-claims requires --auto-round and uses the seed 867 fixture")
        args.tile_seed = 867
        args.claim_view = args.claim_view or "player"
    if args.claim_weights is not None and not args.silent_claims:
        parser.error("--claim-weights requires --silent-claims")
    if args.claim_view == "player" and not args.silent_claims:
        parser.error("--claim-view player requires --silent-claims")
    if args.claim_view == "player" and args.claim_weights is None:
        args.claim_weights = DEFAULT_WEIGHTS
    apply_round_options(args)
    if args.auto_turn or args.auto_round or args.middle_slot_turn:
        folder, video_name = (
            ("auto_round", "upright_round.mp4") if args.auto_round else ("auto_upright", "upright_turn.mp4")
        )
        if args.middle_slot_turn:
            folder, video_name = "middle_slot", "middle_slot_turn.mp4"
        if args.tile_seed is not None:
            folder = f"varied_slots/seed_{args.tile_seed}"
        if args.silent_claims:
            folder = "silent_claim_round" if args.claim_view == "overhead" else "silent_claim_player_view"
            if args.claim_weights:
                folder += "_yolo"
        out = args.output_dir / folder / round_tag(args)
        out.mkdir(parents=True, exist_ok=True)
        print(f"Starting the MuJoCo upright-hand {'round' if args.auto_round else 'turn'}.", flush=True)
        if args.video:
            print(f"Recording to {out / video_name}. Open it after the run finishes.", flush=True)
        settings = left_settings()
        settings["head_top"] = settings["tail_top"]
        if args.middle_slot_turn:
            settings["head_top"] = "7z"
            settings["middle_slot_regrip"] = True
            settings["robot_discard_xy"] = [0.036, 0.120]
            hand = settings["robot_hand"]
            hand[8], hand[15] = hand[15], hand[8]
        if args.auto_round:
            # Two regular robot discards, each followed by all three opponents, before Hu.
            settings["head_top"] = "7z"
            settings["head_sequence"] = ["8m", "2z", "5p", "9s", "4z", "6m", "2s", WIN_TILE]
            settings["seed"] = 145
        if args.tile_seed is not None:
            rng = Random(args.tile_seed)
            suits = dict(zip("mps", rng.sample(list("mps"), 3), strict=True))
            hand = settings["robot_hand"]
            hand[8], hand[15] = sorted(rng.sample([f"{rank}z" for rank in range(1, 8)], 2))
            settings["robot_hand"] = [tile[0] + suits.get(tile[1], tile[1]) for tile in hand]
            settings["head_top"] = "4" + suits["p"]
            settings["head_sequence"][3] = "9" + suits["s"]
            settings["head_sequence"][-1] = "9" + suits["p"]
            settings["seed"] = args.tile_seed
            settings["middle_slot_regrip"] = True
            settings["second_discard_xy"] = settings["robot_discard_xy"]
            settings["robot_discard_xy"] = [0.036, 0.120]
        if args.silent_claims:
            settings["reserve_wall"] = True
            settings["opponent_hand_slots"] = OPPONENT_HAND_SLOTS
            settings["head_sequence"][-1:-1] = ["8s", "8p"]
        turn = LeftRound(out, args.video, video_name, settings=settings)
        report = turn.run_upright_turn(
            full_round=args.auto_round, silent_claims=args.silent_claims, claim_weights=args.claim_weights,
            player_view=args.claim_view == "player",
        )
        print(json.dumps({k: report.get(k) for k in ("success", "error", "robot_hand_counts", "hu_checks")}, indent=2))
        if args.video and report["success"]:
            print(f"Video ready: {out / video_name}", flush=True)
        return 0 if report["success"] else 1
    if args.jaw != "screw":
        args.output_dir = args.output_dir / round_tag(args)
    if args.hu_only:
        args.output_dir = args.output_dir / "hu_only"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    game = LeftRound(args.output_dir, args.video, "left_hu.mp4" if args.hu_only else "left_arm_round.mp4")
    report = game.hu_only() if args.hu_only else game.run()
    print(json.dumps({k: report.get(k) for k in ("success", "error", "sim_seconds", "timing")}, indent=2))
    return 0 if report["success"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
