"""Stand a flat mahjong tile up on its end with the real left SO-101 (strategy E from simulation).

    .venv/bin/python scripts/stand_tile.py [--tile 30 22 14] [--hold-torque 34]

The tile must lie with its long side pointing at the arm base, about 26 cm from it (the window
shows the spot in green). The camera updates the tile position as you move it. Press c when
the placement is ready to build the plan. Steps, each waiting for c:
  1. torque on, move above the tile, align with the wrist camera (fingers down)
  2. open the gripper, lean the fingers back and approach the tile slowly
  3. close firmly, lift 6 cm
  4. carry 7 cm further out while tilting the wrist forward as far as it goes
  5. lower until the tile's foot is just above the table, open, back away: the tile tips onto its end
  6. lift straight up, return to rest (direct when that path is clear, else via hover_test)
SPACE stops (the arm holds), then h = return to rest, r = release torque. Every motion limit
from so101_workspace/configs/motion.json still applies (enforced by arm_server.py).
"""

import argparse
import hashlib
import json
import os
import queue
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import grasp_tile as gt  # noqa: E402
import smooth_path  # noqa: E402
from camera_feeds import overhead_feed, wrist_feed  # noqa: E402
from detect_tile import TableView, detect_on_marker  # noqa: E402
from episode_recorder import TASK, EpisodeRecorder  # noqa: E402
from real_arm_model import (  # noqa: E402
    ARM,
    RealArmModel,
    detect_tile_edges_wrist,
    detect_tile_on_marker_wrist,
    fit_tile_wrist,
)
from tile_back_fit import fit_back_wrist  # noqa: E402

GRAB_DIST = 0.265         # tile centre distance from the arm base when grabbed, m (sim: 0.26-0.27 work, 0.25 fails)
LIFT_HEIGHT = 0.06        # lift after gripping, m (was 4 cm; operator: too low)
PLACE_OUT = 0.07          # stand it this much further out, m (replay: release 67.4-68.5 deg vs 65.0 tipping; 4 cm gave ~65)
DIST_TOL = 0.010
YAW_TOL_DEG = 12
FETCH_ANG_TOL = 6.0       # deg the fingers may sit off vertical in the relocate pick/place (5 joints: jaws square to the tile costs 2-4 deg)
FETCH_DROP = 0.003        # release the relocated tile this far above the table; it drops flat
AUTO_STEADY = 5          # --auto: overhead frames the tile must hold still for before acting
LIMIT_REACH_RAW = 10      # the motor server calls a gripper goal reached this far from it, and empty jaws settle 7 to 10
                          # counts short (real runs 11-30 to 12-16). So a close that "reached" the width limit may hold a
                          # tile or nothing: ask, never call it a miss (2026-12-17, run 20261217-161848, 2266 for 2256)
FETCH_GRIP_PCT = 30.0     # relocate close: torque cap, percent (carrying a flat tile needs little; 50% squeezed it)
HOLD_SQUEEZE = 10         # relocate hold: gripper goal this many counts past the contact point
FETCH_MEASURE_ITERS = 4
WRIST_FRAMES = 5          # wrist frames per measurement (combined by median)
WRIST_MIN_READS = 3       # of which at least this many must find the tile   # wrist measure / re-plan rounds above the tile before the pick
FETCH_MAX_JUMP = 0.030    # wrist and overhead disagree by more than this: stop rather than chase it
FETCH_JAW_TOL = 8.0
FETCH_TILT_MAX = 15.0     # relocate pick/place: fingers within this of vertical, deg       # jaws must close within this of square to the tile, deg
FETCH_POS_TOL = 0.004     # plan within this of the wrist-measured tile centre, m
FETCH_YAW_TOL = 5.0       # ... and this of its measured angle, deg
# 2026-12-17 (run 20261217-210909): a lamp washed the green out of a third of the tile, so every detector passed it over
# and the green tops of the standing hand were measured instead, 32 mm away. No reading on the hand row counts any more,
# and a washed out tile counts only with a nearly whole outline (it had 0.97) where the overhead camera saw it.
HAND_ROW_X_MM, HAND_ROW_HALF_MM = (-125.0, -85.0), 205.0      # no tile can lie with its centre in here while the hand stands
WASHED_MIN_AREA, WASHED_MIN_EDGE, WASHED_NEAR_MM = 0.25, 0.85, 12.0
FETCH_READ_KEEP_MM = 12.0 # wrist reads this far from the median position are another tile (run 20261216-202150: 40 mm)
FETCH_SPREAD_MAX_DEG = 20.0  # reads whose angles disagree more than this do not give the angle (same run: -24 to 45)
SPOT_TOL = 0.020          # tile centre to the outline centre: the planning direction is found for the outline's spot
OPEN_RAW = 2494           # 55 mm jaws
JAW_CLEAR = 0.006         # fixed jaw to tile edge before closing
GRAB_TIP_Z = 0.0065       # jaw contact height above the tile bottom (as in the successful grasp)
APPROACH_DIST = 0.04      # travel along the finger direction before closing, m
LEG_MAX = 700             # split joint moves into legs under the 800-count server limit (margin: the server measures from its goal, which settle corrections can move up to 90)
MARGIN = 15               # counts inside the reviewed ranges for these poses
TRANSIT_CLEAR = 0.020     # housing/camera and held tile clearance on ordinary moves, m
NEAR_CLEAR = 0.002        # ... on the slow moves at the tile
PLACE_CLEAR = 0.080       # tile-foot height while rotating, before lowering straight down, m (was 40; operator: rotate higher)
LOWER_STEP = 0.025        # fast part of the lowering: IK waypoints at most this far apart so the tile comes straight down, m
VIDEO_FPS = 15            # tilt-and-release clips from both cameras
REACH_MAX = 0.360         # ignore overhead detections farther than this from the arm base, m (2026-11-23: a shape in
                          # the far corner, 674 mm away, was picked over the real tile; farthest real pick so far 332 mm)
SLOW_ZONE = 0.020         # descents run at normal speed until the jaws are this far above the goal; slow + contact after, m
BACK_SLOW = 0.020         # after release, back away slowly for this far (the tile is standing), then normal speed, m
MOVE_SPEED = 60           # counts/s for the fast part of descents toward the table (server cap 100; slow near-table speed 20)
NEAR_SPEED = 40           # counts/s for the first BACK_SLOW of the back-away, next to the standing tile
FALSE_CONTACT_GAP = 0.015 # a contact signal with the jaw tip still this far above the goal is the arm's own load, m
FALSE_CONTACT_RETRIES = 3 # (2026-11-23: at 332 mm reach the shoulder lag tripped 80 mm up); retry this many times
# 2026-12-18 16:32 (real run 20261218-160457 and 20261218-163159-flip): held at the jaws' width limit, a tile lifted 6 cm
# turned about 15 deg in the jaws, and once rolled over on the balls and landed FACE UP, its face shown to the table.
# Operator: "use drag to move it to the proper space first then flip it. dont pull it too high". Drag mode (self.drag):
# lift DRAG_LIFT only, then a straight line at that height through waypoints DRAG_STEP apart, the wrist turning a little
# at each, at DRAG_SPEED. That close to the table the tile can not roll over (its ends meet the table first).
DRAG_LIFT = 0.004         # m, held tile about 5 mm above the table on the way
DRAG_STEP = 0.008         # m between drag waypoints
DRAG_SPEED = 60           # counts/s cap on the drag
DRAG_JAW_TOL = 20.0       # deg off square allowed at the middle waypoints (the held tile only turns that much on the way;
                          # the last one, the grab and the set down keep FETCH_JAW_TOL)
DRAG_ROLL_STEP_DEG = 25.0 # a bigger wrist turn between two waypoints means the wrist would turn over: refuse
# 2026-12-19: every real drag from B to F (69 mm) left the tile short of the planned spot, as the flip's wrist camera
# measured it before the pinch: 20261218-175741 (-4, -8), -185347 (-4, -8), -192116 (-3, -8), 20261219-140454 (-3, -8) mm.
# That is 8 mm short along the drag and 3.4 mm to its side, the same each time, and the flip then stood the tile where it
# lay (14.5 mm from where the turn looked for it on 12-19). The drag now aims that much further, so the tile lies on the
# spot. Only for drags at least DRAG_AIM_MIN long (the measured ones were 69 mm). Every leg is still checked as before.
# The 3.4 mm to the side is not corrected: it lies along the turn's push, and moving the tile that way would make the
# push (32 mm beyond the standing tile, onto DH01) miss more on the three real stands (12-19 check: 4.5, 16.9, 14.6 mm
# with it, 2.9, 13.4, 11.6 without, 5.1, 14.7, 17.3 before). The flips also scatter about 13 mm along the push by
# themselves, which no drag aim fixes.
DRAG_SHORT_ALONG = 0.0080 # m the tile ends short along the drag direction
DRAG_SHORT_SIDE = 0.0     # m to the side (+ is to the left of the drag direction): measured 3.4 mm, left uncorrected
DRAG_AIM_MIN = 0.030      # m
CARRY_CLEAR = 0.030       # held tile above the table while carrying and tilting, m (2026-11-23: 7 mm planned -> tile dragged on the table)
CARRY_VIA_RISE = (0.03, 0.05, 0.08)   # if the direct joint path dips, go via a half-tilted pose this much higher, m
# The tile is grabbed on the line from the arm base toward this point: 26.5 cm out that is about
# (11, 142) mm, and it is stood up 7 cm further out at about (81, 143) mm. Both are 4+ cm clear
# of the marker paper, which the wrist-camera tile detector ignores (a tile touching it reads badly).
TARGET_TOWARD = np.array([0.011, 0.142])    # 2026-11-23: on the arm's own side (line at -6 deg), away from the other arm on the right
PLANE_OFFSET_MAX = 12     # deg searched either side of the base line for a workable planning direction
# Previous spot: TARGET_TOWARD = np.array([-0.120, -0.059])  # 2026-11-20: moved ~3 cm toward the table centre (line at -60 deg)


def load_setup():
    """Camera ports and table calibration defaults (configs/stand_setup.json)."""
    p = ROOT / "configs/stand_setup.json"
    return json.loads(p.read_text()) if p.exists() else {}


def overhead_to_arm_offset(calibration):
    """Measured (x, y) mm to add to overhead-camera tile positions to match the arm/wrist-camera frame."""
    import yaml
    corr = ROOT / "configs/real_arm_corrections.yaml"
    table = (yaml.safe_load(corr.read_text()) or {}).get("overhead_to_arm_offset_mm", {}) if corr.exists() else {}
    name = Path(calibration).name if calibration else "default"
    key = next((k for k in table if calibration and str(calibration).endswith(k)), None) or (name if name in table else None)
    return np.array(table.get(key, [0.0, 0.0]), float) / 1000, key


class ClipRecorder:
    """Records both camera feeds to MP4 in a background thread (each new frame once, at most VIDEO_FPS)."""

    def __init__(self, out, name, feeds, log):
        import threading
        self.out, self.name, self.feeds, self.log = out, name, feeds, log
        self.writers, self.last_t, self.counts = {}, {}, {}
        self.stopping = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.t0 = time.monotonic()
        self.thread.start()

    def _run(self):
        tags = ("overhead", "wrist")
        while not self.stopping.is_set():
            for feed, tag in zip(self.feeds, tags):
                try:
                    f, t = feed.get()
                except Exception:
                    continue
                if f is None or t == self.last_t.get(tag):
                    continue
                self.last_t[tag] = t
                w = self.writers.get(tag)
                if w is None:
                    h, wd = f.shape[:2]
                    path = str(self.out / f"{self.name}_{tag}.mp4")
                    w = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), VIDEO_FPS, (wd, h))
                    if not w.isOpened():
                        continue
                    self.writers[tag] = w
                    self.counts[tag] = 0
                w.write(f)
                self.counts[tag] += 1
            self.stopping.wait(1.0 / VIDEO_FPS)

    def wait(self, seconds):
        import threading
        threading.Event().wait(seconds)

    def stop(self):
        self.stopping.set()
        self.thread.join(timeout=3)
        for w in self.writers.values():
            w.release()
        self.log({"video": {tag: f"{self.name}_{tag}.mp4" for tag in self.writers}, "frames": dict(self.counts),
                  "seconds": round(time.monotonic() - self.t0, 1)})


def plane_cache_path():
    """Where planning-direction search results are kept (env MAHJONG_PLANE_CACHE overrides, e.g. in tests)."""
    return Path(os.environ.get("MAHJONG_PLANE_CACHE") or ROOT / "outputs/plane_offset_cache.json")


# Stand methods that run the real arm, the recorder or the UI. They cannot change what the offline planning-direction
# search computes, so editing them must not throw the cached result away. Every other Stand method, every module-level
# constant and the whole arm model are part of the key: new planning code is included automatically.
NOT_PLANNING = {"__init__", "go", "descend", "streaming", "flow", "_flow", "measure_wrist",
                "fetch", "torque_up", "travel", "wait_for_tile", "wait_for_clear_start", "start_episode",
                "end_episode", "release", "halted", "sequence", "home", "rise_pose", "_rise", "go_home"}


def planning_code_hash():
    """Hash of the planning source text (parsed from this file, so test mocks cannot change it)."""
    import ast
    src = (ROOT / "scripts/stand_tile.py").read_text()
    code = hashlib.sha1((ROOT / "scripts/real_arm_model.py").read_bytes())
    for node in ast.parse(src).body:
        if isinstance(node, ast.ClassDef) and node.name == "Stand":
            for item in node.body:
                if not (isinstance(item, ast.FunctionDef) and item.name in NOT_PLANNING):
                    code.update(ast.get_source_segment(src, item).encode())
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            if any(isinstance(t, ast.Name) and t.id.isupper() and t.id != "NOT_PLANNING" for t in targets):
                code.update(ast.get_source_segment(src, node).encode())
    return code.hexdigest()[:12]


def plane_cache_key(spot, tile_m, place_clear):
    """The search result depends on the spot, the tile, the planning constants and the planning/model code
    (planning_code_hash): an edit to those makes a new key, so a stale result is never reused; edits to the
    motion, recording or UI code do not."""
    parts = [f"{v * 1000:.1f}" for v in (*spot, *tile_m)] + [f"{v:.4f}" for v in (GRAB_DIST, PLACE_OUT, DIST_TOL, place_clear)]
    return ",".join(parts) + "|p" + planning_code_hash()


class FlowFallback(Exception):
    """The continuous trajectory can't be used for this chain (nothing moved): use the stop-and-go moves."""


def leg(q, clear=TRANSIT_CLEAR, tile=False, cap=None, settle=False, tile_min=None, margin=MARGIN):
    """One waypoint of a chain for Stand.flow (the checks and options its stop-and-go move would have)."""
    return dict(q=q, clear=clear, tile=tile, cap=cap, settle=settle, tile_min=tile_min, margin=margin)


class Stand(gt.Grasp):
    recorder = None
    episode_outcome = None
    def __init__(self, args, model, view, feeds):
        super().__init__(args, model, view, feeds)
        self.L, self.W, self.T = (v / 1000 for v in args.tile)
        self.ov_to_arm, key = overhead_to_arm_offset(getattr(args, "table_calibration", None))
        target = getattr(args, "target", None)
        self.toward = np.asarray(target, float) / 1000 if target else TARGET_TOWARD
        self.plane_offset_deg = getattr(args, "plane_offset", None)
        th = getattr(args, "tilt_height", None)
        self.place_clear = PLACE_CLEAR if th is None else th / 1000
        if key:
            print(f"Overhead-to-arm correction for {key}: {np.round(self.ov_to_arm * 1000, 1).tolist()} mm", flush=True)
        self.target_world = None
        self.held = None  # (tile centre in gripper frame, tile long axis in gripper frame)
        self.fetch_from = None  # (arm-frame xy, yaw deg) when the operator asks the arm to bring the tile to the outline
        # Relocate options for subclasses (flip_tile.py). jaw_pin_m: how far a ball or pin on each jaw face sticks
        # out toward the tile (the open jaws then stay that much further away, and the held tile sits that much
        # less far over). place_axis: unit xy for the set-down tile's long side (None: the planning direction).
        self.jaw_pin_m = 0.0
        self.place_axis = None
        # Subclasses (flip_tile.py) may limit how far the jaws close on a tile: see tile_grip_floor.
        self.fetch_tip_z = gt.GRASP_TIP_Z   # relocate: jaw tips above the table when closing
        self.fetch_drop = FETCH_DROP        # relocate: release the tile this far above the table
        self.extended = False

    def tile_grip_floor(self, mode):
        """Gripper raw the jaws never close past when gripping the tile across its width or length (mode), or None."""
        return None

    # Geometry ------------------------------------------------------------------
    def radial(self, xy):
        """Planning direction for a tile at xy (the line from the base, turned by the plane offset), and distance from the base."""
        d = np.asarray(xy, float) - self.model.base[:2]
        u = d / np.linalg.norm(d)
        a = np.radians(self.plane_offset_deg or 0.0)
        return np.array([np.cos(a) * u[0] - np.sin(a) * u[1], np.sin(a) * u[0] + np.cos(a) * u[1]]), float(np.linalg.norm(d))

    def replay(self, xy):
        """Plan the whole stand-up offline for a tile at xy: hover, grab, lift, carry, tilt, release. Returns the release angle."""
        r, _ = self.radial(xy)
        held = self.held
        try:
            self.held = None
            q_hover, _, _ = self.solve(np.r_[xy, self.T / 2 + 0.08], np.array([0, 0, -1.0]), r, [0.3, 0.3, 0.6, 1.0, 0.0])
            _, q_grab, _ = self.plan_grab(xy, q_hover)
            p, R = self.model.gripper_pose(q_grab)
            w = np.r_[-r[1], r[0], 0.0]
            self.held = (R.T @ (np.r_[xy, self.T / 2] - p), R.T @ np.r_[r, 0.0], R.T @ w)
            q_lift, _, _ = self.solve(self.grip_point(q_grab) + [0, 0, LIFT_HEIGHT], self.model.finger_dir(q_grab), r, q_grab, wf=40.0)
            return self.plan_place(xy + r * PLACE_OUT, r, q_lift)[-1]
        finally:
            self.held = held

    def find_plane_offset(self, line):
        """The arm can only tilt the tile within narrow bands of direction, and the bands drift as the spot moves
        round the arm (2026-11-23: offset 0 works at -60 deg, +7 at -6 deg). Pick the smallest offset whose
        replay succeeds across the whole grab window."""
        spot = self.model.base[:2] + line * GRAB_DIST
        ends = [self.model.base[:2] + line * (GRAB_DIST + s * DIST_TOL) for s in (-1, 1)]
        for off in [0] + [s * k for k in range(1, PLANE_OFFSET_MAX + 1) for s in (1, -1)]:
            self.plane_offset_deg = float(off)
            angles = []
            for xy in [spot] + ends:
                try:
                    angles.append(self.replay(xy))
                except gt.Halt:
                    break
            if len(angles) == 3:
                print(f"Planning direction offset {off:+d} deg; replayed release angle {min(angles):.1f}-{max(angles):.1f} deg", flush=True)
                return float(off), angles
        self.plane_offset_deg = None
        raise gt.Halt(f"no planning direction within +-{PLANE_OFFSET_MAX} deg can stand the tile up from this spot")

    def frames(self, q):
        fixed, moving = self.model.jaw_tips(q, OPEN_RAW)  # open-jaw geometry: well-defined closing direction
        c = moving - fixed
        return fixed, self.model.finger_dir(q), c / np.linalg.norm(c)

    def grip_point(self, q):
        if self.held is None:
            fixed, f, c = self.frames(q)
            half = getattr(self, "jaw_half", None) or self.W / 2   # L/2 when gripping across the tile's length
            return fixed + c * (half + JAW_CLEAR) - f * (self.T / 2)
        p, R = self.model.gripper_pose(q)
        return p + R @ self.held[0]

    def tile_lowest(self, q):
        """Lowest point of the held tile (m) for joint angles q."""
        p, R = self.model.gripper_pose(q)
        c = p + R @ self.held[0]
        u = R @ self.held[1]
        n = np.cross(u, R @ self.held[2])
        w = R @ self.held[2]
        return min((c + su * u * self.L / 2 + sn * n * self.T / 2 + sw * w * self.W / 2)[2]
                   for su in (-1, 1) for sn in (-1, 1) for sw in (-1, 1))

    def tile_points(self, q, n=5):
        """Points (m) on the held tile's bottom face, an n x n grid, for joint angles q."""
        p, R = self.model.gripper_pose(q)
        c, u, w = p + R @ self.held[0], R @ self.held[1], R @ self.held[2]
        n_ = np.cross(u, w)
        n_ = n_ if n_[2] <= 0 else -n_            # the face nearer the table
        s = np.linspace(-1, 1, n)
        return np.array([c + su * u * self.L / 2 + sw * w * self.W / 2 + n_ * self.T / 2 for su in s for sw in s])

    def elevation(self, q):
        _, R = self.model.gripper_pose(q)
        u = R @ self.held[1]
        return float(np.degrees(np.arcsin(np.clip(abs(u[2]), 0, 1))))

    def lim(self):
        return self.model.limits(margin=MARGIN)

    def solve(self, target, f_goal, r, seed, wf=20.0):
        lim = self.lim()
        def res(q):
            f, c = self.frames(q)[1:]
            return np.r_[(self.grip_point(q) - target) * 100, (f - f_goal) * wf, c[2] * 2, (c @ np.r_[r, 0]) * 2]
        seeds = [seed, [0.3, 0.3, 0.6, 1.0, 0.0], [0.3, 0.6, -0.3, 0.6, 1.5], [0.4, 0.4, 0.4, 0.4, 0.0]]
        sol = min((least_squares(res, np.clip(s, lim[:, 0] + 1e-3, lim[:, 1] - 1e-3), bounds=(lim[:, 0], lim[:, 1]))
                   for s in seeds), key=lambda s: s.cost)
        f = self.frames(sol.x)[1]
        return sol.x, float(np.linalg.norm(self.grip_point(sol.x) - target)), float(np.degrees(np.arccos(np.clip(f @ f_goal, -1, 1))))

    @staticmethod
    def finger(deg, r, sign):
        b = np.radians(deg)
        return np.r_[sign * np.sin(b) * r, -np.cos(b)]

    def raw(self, q):
        return self.model.raw(q, margin=MARGIN)

    def check_leg(self, qa, qb, clear, what, tile=False):
        for s in np.linspace(0, 1, 25):
            q = qa + s * (qb - qa)
            low = self.model.lowest_body(q)
            if low < clear - 1e-4:
                raise gt.Halt(f"{what}: gripper/camera would come within {low * 1000:.0f} mm of the table")
            if tile and self.held is not None:
                tl = self.tile_lowest(q)
                # An exactly grounded tile can reconstruct a few ulps below zero.
                if tl < min(clear, 0.010) - 0.002 - 1e-9:
                    raise gt.Halt(f"{what}: the held tile would come within {tl * 1000:.0f} mm of the table")

    def leg_goals(self, qa, qb, goal_margin=MARGIN):
        # A measured starting position can be inside the reviewed servo limits
        # but within the extra margin we require for commanded targets.
        start = self.model.raw(qa, margin=0)
        end = self.model.raw(qb, margin=goal_margin)
        ra = np.array([start[j] for j in ARM])
        rb = np.array([end[j] for j in ARM])
        n = max(1, int(np.ceil(np.abs(rb - ra).max() / LEG_MAX)))
        return [self.raw(qa + (qb - qa) * k / n) for k in range(1, n)] + [end]

    def go(self, q_to, what, clear=TRANSIT_CLEAR, tile=False, goal_margin=MARGIN, gripper=None, **kw):
        """Joint-space move to q_to, split into bounded, clearance-checked legs. gripper: also move the gripper
        to this raw goal during the first leg (the server replies when both are done)."""
        qa = self.q.copy()
        goals = self.leg_goals(qa, q_to, goal_margin)
        self.check_leg(qa, q_to, clear, what, tile)
        for k, goal in enumerate(goals, start=1):
            label = what if len(goals) == 1 else f"{what} ({k}/{len(goals)})"
            # Only the last leg needs the server's settle-and-correct phase (up to 5 s each).
            leg = dict(kw) if k == len(goals) else {**kw, "settle": False}
            if k == 1 and gripper is not None:
                leg["gripper"] = int(gripper)
            r = self.move(goal, label, **leg)
            if "gripper" in r:
                self.grip_raw = r["gripper"]["pos"]
            if r.get("contact"):
                return r
        return r

    def descend(self, q_goal, what, gripper=None, **kw):
        """Slow move down to the tile with contact detection. A stretched-out arm's shoulder lag can trip the
        contact check while the jaws are still well up in the air; then keep going (the check stays on) instead
        of closing on nothing. Stops for real near the goal."""
        z_goal = self.model.tip(q_goal)[2]
        q_mid = self.slow_zone_start(self.q, q_goal)
        if q_mid is not None:
            fast = {k: v for k, v in kw.items() if k not in ("contact", "speed")}
            # The gripper opens during the fast part; the server waits for it before replying, so the jaws are
            # open before the slow, contact-checked part (the server refuses gripper motion there).
            self.go(q_mid, what + " (fast part)", speed=MOVE_SPEED, settle=False, gripper=gripper, **fast)
        elif gripper is not None:
            self.grip_raw = self.gripper(gripper, "gripper")["pos"]
        for attempt in range(FALSE_CONTACT_RETRIES + 1):
            rr = self.go(q_goal, what, **kw)
            if not rr.get("contact"):
                return rr
            gap = self.model.tip(self.q)[2] - z_goal
            if gap <= FALSE_CONTACT_GAP:
                return rr
            self.log({"false_contact": {"gap_mm": round(gap * 1000, 1), "reason": rr.get("reason"), "attempt": attempt}})
            if attempt == FALSE_CONTACT_RETRIES:
                break
            self.say(f"Contact signal with the jaws still {gap * 1000:.0f} mm above the grab height "
                     f"(the arm's own load, nothing there); continuing down")
        raise gt.Halt(f"{what}: stopped {gap * 1000:.0f} mm above the tile {FALSE_CONTACT_RETRIES + 1} times; "
                      f"something may be in the way")

    def streaming(self):
        """The server's approved streaming limits, or None (old server, not approved, or --no-stream)."""
        if getattr(self.a, "no_stream", False):
            return None
        return self.client.hello.get("streaming")

    def flow(self, legs, what, gripper=None, gripper_from=0, near_ok=False, recover=True):
        """Move through the chain of legs as ONE continuous trajectory (arm_server `traj`): no stop between the
        waypoints. Every leg gets the same clearance check as its stop-and-go move, and the smoothed path is
        checked again at its 50 Hz samples. Falls back to the stop-and-go moves when streaming is unavailable,
        the smoothed path fails a check, or the server refuses the trajectory (then nothing has moved).
        gripper: gripper goal from leg gripper_from on (rate-limited by the server).
        near_ok, recover: grasp_tile's settle recovery at the end. recover=False where the held tile touches the
        table: a miss there can be the table pushing back, so it stops."""
        s = self.streaming()
        if s:
            try:
                return self._flow(legs, what, s, gripper, gripper_from, near_ok, recover)
            except FlowFallback as exc:
                self.log({"flow_fallback": what, "why": str(exc)})
        r = None
        for k, lg in enumerate(legs):
            kw = {"settle": lg["settle"], "recover": recover, "near_ok": near_ok if k == len(legs) - 1 else False}
            if lg["cap"] is not None:
                kw["speed"] = lg["cap"]
            r = self.go(lg["q"], what, clear=lg["clear"], tile=lg["tile"], goal_margin=lg["margin"],
                        gripper=gripper if k == gripper_from else None, **kw)
            if r.get("contact"):
                return r
        return r

    def _flow(self, legs, what, s, gripper, gripper_from, near_ok=False, recover=True):
        if self.stop_requested:
            raise gt.Halt("stop pressed")
        prev = self.q
        for lg in legs:   # the same checks as each stop-and-go move (Halt if the plan itself is unsafe)
            self.check_leg(prev, lg["q"], lg["clear"], what, lg["tile"])
            prev = lg["q"]
        v, a = s["max_speed_raw_per_s"], s["max_accel_raw_per_s2"]
        dt = 1.0 / max(s["rates_hz"])
        start = self.model.raw(self.q, margin=0)
        try:
            wps = [np.array([start[j] for j in ARM], float)]
            wps += [np.array([self.model.raw(lg["q"], margin=lg["margin"])[j] for j in ARM], float) for lg in legs]
        except ValueError as exc:
            raise FlowFallback(str(exc))
        caps = [v if lg["cap"] is None else lg["cap"] for lg in legs]
        pts, seg, T = smooth_path.time_path(wps, caps, v, a, dt)
        if gripper is not None:
            # The gripper must be at its goal when the arm arrives: hold the end until it is.
            g_speed = self.client.hello.get("grasp", {}).get("gripper_speed_raw", 50)
            g_now = self.grip_raw if self.grip_raw is not None else self.client.hello.get("pos", {}).get("gripper", gripper)
            t_from = next((k for k in range(len(seg)) if seg[k] >= gripper_from), 0) * dt
            need = t_from + abs(gripper - g_now) / g_speed + 0.3
            if need > T:
                pts, seg, T = smooth_path.time_path(wps, caps, v, a, dt, hold_end_s=need - T)
        for k in range(0, len(pts), 2):   # the smoothed path cuts corners slightly: check it again
            lg = legs[seg[k]]
            q = self.model.q(pts[k])
            low = self.model.lowest_body(q)
            if low < lg["clear"] - 1e-4:
                raise FlowFallback(f"smoothed path: gripper/camera {low * 1000:.0f} mm above the table")
            if lg["tile"] and self.held is not None:
                tl = self.tile_lowest(q)
                if tl < min(lg["clear"], 0.010) - 0.002 - 1e-9:
                    raise FlowFallback(f"smoothed path: held tile {tl * 1000:.0f} mm above the table")
                if lg["tile_min"] is not None and min(tl, low + CARRY_CLEAR - TRANSIT_CLEAR) < lg["tile_min"]:
                    raise FlowFallback(f"smoothed path: held tile {tl * 1000:.0f} mm up while carrying")
        points = []
        for k, p in enumerate(pts):
            pt = {"q": {j: float(p[i]) for i, j in enumerate(ARM)}}
            if gripper is not None and seg[k] >= gripper_from:
                pt["g"] = int(gripper)
            points.append(pt)
        self.log({"flow": what, "legs": len(legs), "points": len(points), "seconds": round(T, 2)})
        call = dict(dt=dt, points=points, label=what.replace(" ", "_")[:40], settle=bool(legs[-1]["settle"]),
                    log_dir=str(self.out))
        if recover and legs[-1]["settle"]:
            r = self._settled("traj", points[-1]["q"], what, near_ok, points[-1].get("g"), **call)
        else:
            r = self.client.call("traj", **call)
        if not r.get("ok") and not r.get("stop") and not r.get("contact") \
                and str(r.get("error", "")).startswith("ValueError"):
            raise FlowFallback(f"server refused: {r['error']}")
        r = self.check(r, what)
        if "gripper" in r:
            self.grip_raw = r["gripper"]["pos"]
            if gripper > self.grip_raw + 15:   # opening must be complete (the jaws go around the tile next)
                self.grip_raw = self.gripper(gripper, what + " (gripper)")["pos"]
        self.check_temps()
        return r

    def path_point(self, qa, qb, dist):
        """Pose on the joint path qa -> qb where the jaw tip has moved dist from qa's, or None if the path is shorter."""
        p0 = self.model.tip(qa)
        if np.linalg.norm(self.model.tip(qb) - p0) <= dist + 0.005:
            return None
        lo, hi = 0.0, 1.0
        for _ in range(30):
            mid = (lo + hi) / 2
            if np.linalg.norm(self.model.tip(qa + mid * (qb - qa)) - p0) < dist:
                lo = mid
            else:
                hi = mid
        return qa + hi * (qb - qa)

    def slow_zone_start(self, qa, qb):
        """Pose on the joint path qa -> qb where the jaw tip is SLOW_ZONE above qb's, or None if already that close.
        The path is the same one the move would take; only the speed changes there."""
        z_goal = self.model.tip(qb)[2]
        if self.model.tip(qa)[2] - z_goal <= SLOW_ZONE + 0.005:
            return None
        lo, hi = 0.0, 1.0
        for _ in range(30):
            mid = (lo + hi) / 2
            if self.model.tip(qa + mid * (qb - qa))[2] - z_goal > SLOW_ZONE:
                lo = mid
            else:
                hi = mid
        return qa + lo * (qb - qa)

    # Planning ------------------------------------------------------------------
    def plan_grab(self, tile_xy, seed):
        r, _ = self.radial(tile_xy)
        # Grip point = fixed-jaw tip + half the tile thickness along the fingers: jaw tips GRAB_TIP_Z above the table.
        target = np.r_[tile_xy, self.T / 2 + GRAB_TIP_Z]
        grabs = []
        q_seed = seed
        for deg in range(0, 21):
            q, err, ang = self.solve(target, self.finger(deg, r, -1), r, q_seed)
            if err > 0.003 or ang > 6:   # fingers can't be exactly in the radial plane with the jaws square to the tile
                break
            if self.model.lowest_body(q) < NEAR_CLEAR:
                break
            grabs.append(q)
            q_seed = q
        if not grabs:
            raise gt.Halt("no leaning grab pose reachable for this tile position")

        # A reachable grab can still put its lead-in past the joint limits.
        # Prefer the greatest lean that also admits a clear, aligned approach.
        for q_grab in reversed(grabs):
            fingers = self.model.finger_dir(q_grab)
            approach = self.grip_point(q_grab) - fingers * APPROACH_DIST
            q_app, err, ang = self.solve(approach, fingers, r, q_grab)
            if err > 0.005 or ang > 6:
                continue
            try:
                self.check_leg(seed, q_app, TRANSIT_CLEAR, "lean back")
                self.check_leg(q_app, q_grab, NEAR_CLEAR, "approach")
            except gt.Halt:
                continue
            lean = float(np.degrees(np.arctan2(-(fingers[:2] @ r), -fingers[2])))
            return round(lean, 1), q_grab, q_app
        raise gt.Halt("no reachable, clear 40 mm approach to the grab pose")

    def plan_place(self, place_xy, r, seed):
        best = None
        q_seed = seed
        tipping_angle = np.degrees(np.arctan2(self.L, self.T))
        for deg in range(30, 96, 2):
            f_goal = self.finger(deg, r, +1)
            b = np.radians(min(deg + 10, 90))
            centre = np.r_[place_xy, (self.L / 2) * np.sin(b) + (self.T / 2) * np.cos(b) + getattr(self, "place_clear", PLACE_CLEAR)]
            q_tilt, err, ang = self.solve(centre, f_goal, r, q_seed)
            if err > 0.003 or ang > 2:
                continue
            q_seed = q_tilt

            # Start from the achieved pose. At the tabletop, joint limits can
            # reduce the angle even when a steeper pose is reachable in the air.
            drop = self.tile_lowest(q_tilt) - 0.001
            low_target = self.grip_point(q_tilt) - [0, 0, drop]
            q_low, err, _ = self.solve(low_target, self.model.finger_dir(q_tilt), r, q_tilt, wf=40.0)
            elev = self.elevation(q_low)
            if err > 0.003 or elev <= tipping_angle:
                continue
            if not 0 <= self.tile_lowest(q_low) <= NEAR_CLEAR:
                continue
            if best is not None and elev <= best[-1]:
                continue

            fingers = self.model.finger_dir(q_low)
            back_target = self.grip_point(q_low) - fingers * APPROACH_DIST + [0, 0, 0.03]
            q_back, err, _ = self.solve(back_target, fingers, r, q_low, wf=40.0)
            if err > 0.004:
                continue
            lower = self.plan_lower(q_tilt, q_low, r)
            if lower is None:
                continue
            try:
                self.check_leg(q_low, q_back, NEAR_CLEAR, "back away")
            except gt.Halt:
                continue
            q_via = self.plan_carry(seed, q_tilt, r, deg)
            if q_via is False:
                continue
            best = (deg, q_tilt, q_low, q_back, q_via, lower, elev)
        if best is None:
            raise gt.Halt(f"no clear place and retreat above the {tipping_angle:.0f} deg tipping angle")
        return best

    def plan_lower(self, q_tilt, q_low, r):
        """Waypoints from the tilt pose straight down to q_low (same tilt), LOWER_STEP apart, each solved by IK:
        one joint-space move over 8 cm bows sideways by ~6 mm. Returns the list ending in q_low, or None."""
        a, b = self.grip_point(q_tilt), self.grip_point(q_low)
        f = self.model.finger_dir(q_tilt)
        # Fast waypoints down to SLOW_ZONE above the end (the tile foot sits there), then one slow move with
        # contact detection: a single slow move instead of two (the slow zone used to straddle two waypoints).
        drop = a[2] - b[2]
        fast_drop = max(0.0, drop - SLOW_ZONE)
        n = int(np.ceil(fast_drop / LOWER_STEP)) if fast_drop > 0.002 else 0
        targets = [a + (b - a) * (fast_drop * k / n) / drop for k in range(1, n + 1)] if n else []
        path, q = [], q_tilt
        for t in targets:
            q, err, _ = self.solve(t, f, r, q, wf=40.0)
            if err > 0.002:
                return None
            path.append(q)
        path.append(q_low)
        prev = q_tilt
        try:
            for q in path:
                self.check_leg(prev, q, NEAR_CLEAR, "lower", tile=True)
                prev = q
        except gt.Halt:
            return None
        return path

    def carry_clear(self, qa, qb):
        """Lowest held-tile and housing height (m) along the joint-space path qa -> qb."""
        lows = []
        for s_ in np.linspace(0, 1, 41):
            q = qa + s_ * (qb - qa)
            lows.append(min(self.tile_lowest(q), self.model.lowest_body(q) + CARRY_CLEAR - TRANSIT_CLEAR))
        return min(lows)

    def plan_carry(self, q_from, q_tilt, r, deg):
        """None if the joint-space path from the lift to the tilt pose keeps the held tile CARRY_CLEAR above the
        table; else a half-tilted via pose higher up that does (False if none). Joint interpolation of a big
        tilt swings the tile's corner down well below both end poses."""
        if self.carry_clear(q_from, q_tilt) >= CARRY_CLEAR:
            return None
        a, b = self.grip_point(q_from), self.grip_point(q_tilt)
        for rise in CARRY_VIA_RISE:
            for frac_tilt in (0.5, 0.3, 0.7):
                target = (a + b) / 2 + [0, 0, rise]
                target[2] = max(a[2], b[2]) + rise
                f_goal = self.finger(deg * frac_tilt, r, +1)
                q_via, err, ang = self.solve(target, f_goal, r, q_from)
                if err > 0.005 or ang > 5:
                    continue
                if self.carry_clear(q_from, q_via) >= CARRY_CLEAR and self.carry_clear(q_via, q_tilt) >= CARRY_CLEAR:
                    return q_via
        return False

    def jaw_square_err(self, q, across):
        """Degrees between the jaws' closing direction and the horizontal direction `across` (either sign)."""
        c = self.frames(q)[2]
        h = c[:2] / max(np.linalg.norm(c[:2]), 1e-9)
        return float(np.degrees(np.arccos(np.clip(abs(h @ across), 0, 1))))

    def plan_fetch(self, src, yaw_deg, spot, seed):
        """Top-down pick at src, carry, and set the tile down flat on spot with its long side along the planning
        direction there. Every pose is planned (and clearance-checked) before torque comes on.

        Wrist roll covers only about 163 deg (raw 2150-4000), so for some tile angles the jaws cannot close
        square across the 22 mm width; then grip across the 30 mm length (fits the 55 mm jaws) instead."""
        errors = []
        for mode in ("width", "length"):
            try:
                return self._plan_fetch(src, yaw_deg, spot, seed, mode)
            except gt.Halt as exc:
                errors.append(f"{mode}: {exc}")
        raise gt.Halt("relocate: no square grip; " + " | ".join(errors))

    def topdown(self, centre_xy, close_dir, tip_z, seed, half):
        """Fingers (near) straight down, jaws closing along close_dir (either sign), fixed-jaw tip `half`
        beside centre_xy at height tip_z. Roll from roll_for_yaw, reach from model.ik (as in grasp_tile.py),
        iterated because the best roll depends a little on the arm pose. Returns q, pos err, tilt, jaw err."""
        q = np.asarray(seed, float)
        yaw_c = float(np.degrees(np.arctan2(close_dir[1], close_dir[0])))
        for _ in range(3):
            roll, _ = self.model.roll_for_yaw(q, yaw_c - 90.0)
            u = self.frames(np.r_[q[:4], roll])[2][:2]
            u = u / np.linalg.norm(u)
            goal = np.r_[np.asarray(centre_xy) - u * half, tip_z]
            q, err, tilt = self.model.ik(goal, roll, np.r_[q[:4], roll])
        return q, float(err), float(tilt), self.jaw_square_err(q, np.asarray(close_dir) / np.linalg.norm(close_dir))

    def _plan_fetch(self, src, yaw_deg, spot, seed, mode):
        a = np.array([np.cos(np.radians(yaw_deg)), np.sin(np.radians(yaw_deg))])
        tip_z = self.fetch_tip_z   # jaw tips above the table when closing on the tile
        perp = lambda v: np.array([-v[1], v[0]])
        r_d = np.asarray(self.place_axis, float) if self.place_axis is not None else self.radial(spot)[0]
        # jaws close across the width (perpendicular to the long axis) or along the length
        close_pick, close_place = (perp(a), perp(r_d)) if mode == "width" else (a, r_d)
        half = self.W / 2 if mode == "width" else self.L / 2
        held0, self.held = self.held, None
        half0 = getattr(self, "jaw_half", None)
        self.jaw_half = half
        try:
            def need(name, sol, pos_tol=0.003):
                q, err, tilt, jaw = sol
                if err > pos_tol or tilt > FETCH_TILT_MAX:
                    raise gt.Halt(f"cannot reach the {name} pose ({err * 1000:.0f} mm off, fingers {tilt:.0f} deg from vertical)")
                if jaw > FETCH_JAW_TOL:
                    raise gt.Halt(f"jaws {jaw:.0f} deg off square at the {name} pose")
                self.raw(q)  # inside the reviewed joint ranges
                return q
            open_half = half + JAW_CLEAR + self.jaw_pin_m   # jaws open: fixed jaw (or its pin) JAW_CLEAR from the tile edge
            q_h = need("above-the-tile", self.topdown(src, close_pick, self.T + 0.08, seed, open_half), pos_tol=0.010)
            q_g = need("grab", self.topdown(src, close_pick, tip_z, q_h, open_half))
            self.check_leg(q_h, q_g, NEAR_CLEAR, "relocate: descend to the tile")
            self.held = self.held_flat(q_g, src, a)
            drag = bool(getattr(self, "drag", False))
            lift = DRAG_LIFT if drag else LIFT_HEIGHT
            q_l = need("lift", self.topdown(src, close_pick, tip_z + lift, q_g, open_half), pos_tol=0.003 if drag else 0.010)
            self.check_leg(q_g, q_l, NEAR_CLEAR, "relocate: lift", tile=True)
            # held: the tile sits against the fixed jaw, so the fixed-jaw tip is `half` from its centre
            path = []
            if drag:
                spot = self.drag_aim(src, spot)
                path = self.drag_path(src, spot, close_pick, close_place, self.fetch_drop + tip_z + lift, q_l, half, need)
                q_c = path[-1]
            else:
                q_c = need("above-the-start-spot", self.topdown(spot, close_place, self.fetch_drop + tip_z + lift, q_l, half))
                self.check_leg(q_l, q_c, 0.010, "relocate: carry", tile=True)
            q_p = need("set-down", self.topdown(spot, close_place, self.fetch_drop + tip_z, q_c, half))
            self.check_leg(q_c, q_p, NEAR_CLEAR, "relocate: set down", tile=True)
            if self.tile_lowest(q_p) < -0.001:
                raise gt.Halt(f"set-down would press the tile {-self.tile_lowest(q_p) * 1000:.0f} mm into the table")
            self.held = None
            q_up = need("rise", self.topdown(spot, close_place, self.fetch_drop + tip_z + LIFT_HEIGHT, q_p, half), pos_tol=0.010)
            self.check_leg(q_p, q_up, NEAR_CLEAR, "relocate: rise")
            return dict(hover=q_h, grab=q_g, lift=q_l, carry=q_c, place=q_p, rise=q_up, axis=a, mode=mode, path=path,
                        held=self.held_flat(q_g, src, a),
                        drag=dict(src=np.asarray(src, float), close_pick=close_pick, close_place=close_place) if drag else None)
        finally:
            self.held = held0
            self.jaw_half = half0

    @staticmethod
    def drag_aim(src, spot):
        """Where the drag sets the tile down so that it ends on spot (DRAG_SHORT_ALONG, DRAG_SHORT_SIDE)."""
        src, spot = np.asarray(src, float), np.asarray(spot, float)
        d = float(np.linalg.norm(spot - src))
        if d < DRAG_AIM_MIN:
            return spot
        u = (spot - src) / d
        side = np.array([-u[1], u[0]])
        return spot + u * DRAG_SHORT_ALONG - side * DRAG_SHORT_SIDE

    def drag_path(self, src, spot, close_pick, close_place, z, seed, half, need):
        """Waypoints of the drag: the held tile's centre on the straight line src -> spot at jaw tip height z, the
        jaws' closing direction turned a little at each one (the shorter way, closing directions are the same both
        ways round). Every leg is checked with the tile held (it must stay off the table). Halt when the wrist would
        turn over between two waypoints."""
        src, spot = np.asarray(src, float), np.asarray(spot, float)
        a0 = np.arctan2(close_pick[1], close_pick[0])
        d = (np.arctan2(close_place[1], close_place[0]) - a0 + np.pi / 2) % np.pi - np.pi / 2
        n = max(4, int(np.ceil(np.linalg.norm(spot - src) / DRAG_STEP)))
        path, prev = [], np.asarray(seed, float)
        for k in range(1, n + 1):
            s_ = k / n
            ang = a0 + d * s_
            q, err, tilt, jaw = self.topdown(src + (spot - src) * s_, np.array([np.cos(ang), np.sin(ang)]), z, prev, half)
            if k < n:
                if jaw > DRAG_JAW_TOL:
                    raise gt.Halt(f"jaws {jaw:.0f} deg off square at the drag waypoint {k}/{n} pose")
                jaw = 0.0
            q = need(f"drag waypoint {k}/{n}", (q, err, tilt, jaw))
            if abs(np.degrees(q[4] - prev[4])) > DRAG_ROLL_STEP_DEG:
                raise gt.Halt(f"relocate: the wrist roll would have to swing {abs(np.degrees(q[4] - prev[4])):.0f} deg at drag "
                              f"waypoint {k}/{n} (end of its range), spinning the tile near the table")
            self.check_leg(prev, q, NEAR_CLEAR, "relocate: drag", tile=True)
            path.append(q)
            prev = q
        return path

    def held_flat(self, q, xy, a):
        """Held-tile model for a flat tile at xy (long axis a) gripped at pose q. The moving jaw pushes it
        JAW_CLEAR against the fixed jaw; its centre is T/2 up (the grip point sits GRAB_TIP_Z higher)."""
        c = self.frames(q)[2]
        p, R = self.model.gripper_pose(q)
        centre = np.r_[np.asarray(xy) - c[:2] * (JAW_CLEAR - self.jaw_pin_m), self.T / 2]
        return (R.T @ (centre - p), R.T @ np.r_[a, 0.0], R.T @ np.r_[-a[1], a[0], 0.0])

    def off_the_hand(self, tiles):
        """Without the readings on HuBot's standing hand: its green tops look like lying tiles from above. All of them when
        the tile to fetch itself was seen there (no hand stands then)."""
        lo, hi = HAND_ROW_X_MM
        there = lambda x, y: lo < x < hi and abs(y) < HAND_ROW_HALF_MM
        src = getattr(self, "fetch_from", None)
        if src is not None and there(*np.asarray(src[0])[:2] * 1000):
            return list(tiles or [])
        return [t for t in tiles or [] if not there(t["x_mm"], t["y_mm"])]

    def washed_tile(self, frame, size):
        """The tile to fetch when a lamp washes out its green: a nearly whole 30 x 22 mm outline, mostly green, where the
        overhead camera saw it. [] otherwise."""
        src = np.asarray(self.fetch_from[0]) * 1000
        tiles = fit_tile_wrist(self.model, frame, self.q, z=self.T, tile_size_mm=size, min_area=WASHED_MIN_AREA,
                               min_edge=WASHED_MIN_EDGE)[0]
        return [t for t in self.off_the_hand(tiles) if np.hypot(t["x_mm"] - src[0], t["y_mm"] - src[1]) <= WASHED_NEAR_MM][:1]

    def measure_wrist(self):
        """Tile under the wrist camera, in the model's world (consistent with the jaws). Each of several frames
        is measured against the marker when it is in view, else by fitting the tile box to its face print and
        outline, else by the ordinary table detector; the readings are combined (median) because a single
        frame's angle can be several degrees off. Returns (tile, how) or None."""
        time.sleep(0.4)
        self.check(self.client.call("positions"), "read positions")
        tip = self.model.tip(self.q)[:2] * 1000
        size = (self.L * 1000, self.W * 1000)
        reads, first, vis_keep = [], None, None
        t0 = time.monotonic()
        for attempt in range(WRIST_FRAMES):
            if self.stop_requested:
                raise gt.Halt("stop pressed")
            frame = self.wrist.wait_newer(t0, timeout=5)
            t0 = time.monotonic()
            first = frame if first is None else first
            # 2026-12-15: the known-size fit first (the right arm's fix; in simulation the marker method jumped
            # 8 to 30 mm and 88 deg between frames over B, next to the marker). The others stay as fallbacks.
            tiles, vis = self.off_the_hand(fit_tile_wrist(self.model, frame, self.q, z=self.T, tile_size_mm=size)[0]), None
            how = "size_fit"
            if not tiles and getattr(self, "fetch_from", None) is not None:      # 2026-12-17: a lamp reflection on the back
                tiles, how = fit_back_wrist(self.model, frame, self.q, np.asarray(self.fetch_from[0]) * 1000), "back_fit"
                tiles = self.off_the_hand(tiles)
                if not tiles:
                    tiles, how = self.washed_tile(frame, size), "washed"
            if not tiles:
                tiles, vis = detect_tile_on_marker_wrist(self.model, frame, self.q, size, self.T * 1000)
                how, tiles = "marker", self.off_the_hand(tiles)
            if not tiles:
                tiles, vis = detect_tile_edges_wrist(self.model, frame, self.q, size, self.T * 1000)
                how = tiles[0]["method"] if tiles else how
                tiles = self.off_the_hand(tiles)
            if not tiles:
                tiles, _, _ = gt.detect_tile_wrist(self.model, frame, self.q, tile_size_mm=size)
                how, tiles = "table", self.off_the_hand(tiles)
            if tiles:
                t = min(tiles, key=lambda t: np.hypot(t["x_mm"] - tip[0], t["y_mm"] - tip[1]))
                reads.append((t, how))
                vis_keep = vis if vis is not None else vis_keep
        n = len([e for e in self.events if "fetch_measure" in e])
        if first is not None:
            cv2.imwrite(str(self.out / f"fetch_measure_{n}_wrist.png"), first)
        if vis_keep is not None:
            cv2.imwrite(str(self.out / f"fetch_measure_{n}_fit.png"), vis_keep)
        self.log({"fetch_reads": [{"how": h, **{k: t.get(k) for k in ("x_mm", "y_mm", "yaw_deg", "fill")}} for t, h in reads]})
        if len(reads) < WRIST_MIN_READS:
            return None
        xy = np.median([[t["x_mm"], t["y_mm"]] for t, _ in reads], axis=0)
        near = [(t, h) for t, h in reads if np.hypot(t["x_mm"] - xy[0], t["y_mm"] - xy[1]) <= FETCH_READ_KEEP_MM]
        if len(near) < len(reads):
            self.log({"fetch_reads_dropped": len(reads) - len(near), "keep_mm": FETCH_READ_KEEP_MM})
        if len(near) < WRIST_MIN_READS:
            return None
        reads = near
        xy = np.median([[t["x_mm"], t["y_mm"]] for t, _ in reads], axis=0)
        ang = np.radians([2 * t["yaw_deg"] for t, _ in reads])           # long axis: 180 deg periodic
        yaw = np.degrees(np.arctan2(np.median(np.sin(ang)), np.median(np.cos(ang)))) / 2
        hows = [h for _, h in reads]
        how = max(set(hows), key=hows.count)
        t = dict(reads[0][0], x_mm=round(float(xy[0]), 1), y_mm=round(float(xy[1]), 1), yaw_deg=round(float(yaw), 1))
        spread = float(np.max(np.abs((np.array([r["yaw_deg"] for r, _ in reads]) - yaw + 90) % 180 - 90)))
        self.wrist_tiles = [t]
        self.log({"fetch_measure": {k: t.get(k) for k in ("x_mm", "y_mm", "yaw_deg", "fill")}, "method": how,
                  "reads": len(reads), "yaw_spread_deg": round(spread, 1), "tip_mm": tip.round(1).tolist()})
        if spread > FETCH_SPREAD_MAX_DEG:
            raise gt.Halt(f"relocate: the wrist camera's angle readings of the tile disagree by up to {spread:.0f} deg "
                          f"({how} detector); not picking it up at a guessed angle. Turn the tile straight by hand")
        return t, how

    def fetch(self, q_ht, spot, then=None):
        """Pick the tile up where it lies and set it down on the start spot. Returns False if it was missed.
        then: pose to go on to after letting go (the flip's hover). With auto and streaming the rise and that move
        are one motion (2026-12-16 evening), else only the rise."""
        src, yaw = self.fetch_from
        plan = self.plan_fetch(src, yaw, spot, q_ht)
        self.check_route(self.q, plan["hover"], "hover")
        self.say(f"Relocate: tile at ({src[0] * 1000:.0f}, {src[1] * 1000:.0f}) mm (arm frame), angle {yaw:+.0f} deg, "
                 f"{np.linalg.norm(src - self.model.base[:2]) * 1000:.0f} mm from the base")
        self.gate("Plan: pick the tile straight down, lift 6 cm, carry it to the green outline and set it down flat, "
                  "then continue with the stand-up. Press c to switch torque on and move above the tile.")
        self.torque_up(q_ht)
        self.say("Moving above the tile")
        if getattr(self, "auto", False) and self.streaming() and self.direct_ok(self.q, plan["hover"]):
            self.log({"route": "move above the tile", "via": None, "auto": "one motion"})
            self.flow([leg(plan["hover"], settle=True)], "move above the tile", near_ok=True)
        else:
            self.travel(plan["hover"], "move above the tile", near_ok=True)
        self.snapshot("fetch_hover")
        # The overhead camera sees only part of a tile lying across the marker, and can be 90 deg off in its
        # angle. Measure it from above with the wrist camera and re-plan until the plan matches what is seen.
        for it in range(FETCH_MEASURE_ITERS):
            m = self.measure_wrist()
            if m is None:
                raise gt.Halt("relocate: the wrist camera cannot see the tile from above it")
            t, how = m
            seen = np.array([t["x_mm"], t["y_mm"]]) / 1000
            dyaw = abs((t["yaw_deg"] - yaw + 90) % 180 - 90)
            dpos = float(np.linalg.norm(seen - src))
            if dpos > FETCH_MAX_JUMP:
                raise gt.Halt(f"relocate: the wrist camera sees a tile {dpos * 1000:.0f} mm from where it was expected "
                              f"(more than {FETCH_MAX_JUMP * 1000:.0f} mm); not trusting it")
            self.say(f"Wrist camera ({how}): tile at ({t['x_mm']:.0f}, {t['y_mm']:.0f}) mm, angle {t['yaw_deg']:+.0f} deg; "
                     f"plan was {dpos * 1000:.0f} mm and {dyaw:.0f} deg off")
            if dpos <= FETCH_POS_TOL and dyaw <= FETCH_YAW_TOL:
                break
            src, yaw = seen, float(t["yaw_deg"])
            plan = self.plan_fetch(src, yaw, spot, self.q)
            self.go(plan["hover"], "re-centre above the tile", near_ok="last")
        else:
            raise gt.Halt(f"relocate: the wrist measurement did not settle after {FETCH_MEASURE_ITERS} tries")
        self.fetch_from = (src, yaw)
        self.snapshot("fetch_measured")
        g_cfg = self.client.hello["grasp"]
        contact = {"joints": gt.CONTACT_JOINTS, "delta": g_cfg["contact_lag_delta_raw"]}
        lo, hi = self.client.hello["ranges"]["gripper"]
        self.gate("Above the tile to relocate. Press c to open the gripper and descend around it.")
        rr = self.descend(plan["grab"], "descend to the tile", gripper=OPEN_RAW, clear=NEAR_CLEAR,
                          speed=g_cfg["descend_speed_raw_per_s"], contact=contact)
        if rr.get("contact"):
            self.say(f"Contact while descending: {rr.get('reason')}")
        self.snapshot("fetch_grab")
        self.gate("Jaws around the tile. Press c to close the gripper.")
        cap = round(getattr(self.a, "relocate_grip", FETCH_GRIP_PCT) * 10)
        floor = self.tile_grip_floor(plan["mode"])
        g = self.gripper(max(lo, floor or lo), "close gripper", torque_limit=cap)
        self.grip_raw = g["pos"]
        at_floor = floor is not None and not g["stalled"] and g["pos"] <= floor + LIMIT_REACH_RAW
        if at_floor:
            # Reached the width limit before stalling: the tile is held at the reference width (or missed:
            # the gate below shows the wrist camera before the lift).
            self.say(f"Gripper stopped at its width limit ({g['pos']}, limit {floor}): check the tile is between the balls.")
        elif not (g["stalled"] and g["pos"] > gt.JAWS_TOUCH + 25):
            self.say(f"Missed: the jaws closed to {g['pos']}.")
            self.gripper(OPEN_RAW, "open gripper")
            self.go(plan["hover"], "back up", clear=NEAR_CLEAR)
            self.gate("Missed the tile. Press c to return to rest.")
            self.home("missed")
            return False
        # Hold just past the contact point: the servo then presses only lightly instead of
        # driving toward fully closed at the torque cap for the whole carry.
        squeeze = int(getattr(self.a, "hold_squeeze", HOLD_SQUEEZE))
        hold_goal = max(lo, floor or lo, g["pos"] - squeeze)
        h = self.gripper(hold_goal, "set holding squeeze")
        self.grip_raw = h["pos"]
        self.log({"relocate_grip": {"contact": g["pos"], "hold_goal": hold_goal, "hold_pos": h["pos"], "cap": cap,
                                    "width_limit": floor, "stopped_at_limit": at_floor}})
        self.held = self.held_flat(self.q, src, plan["axis"])   # from the pose actually reached
        self.log({"relocate_grip_mode": plan["mode"]})
        plan = self.replan_set_down(plan, spot)
        self.say(f"Gripping (contact at {g['pos']}, holding {squeeze} counts past it, cap {cap / 10:.0f}%). "
                 + (f"Lifting {DRAG_LIFT * 1000:.0f} mm and dragging it along the table." if plan.get("path") else
                  f"Lifting {LIFT_HEIGHT * 100:.0f} cm."))
        if plan.get("path"):
            # 2026-12-18: drag mode. A 4 mm lift, then the straight line along the table, slow, one motion (or
            # stop-and-go when streaming is off); the set down below starts right above the spot.
            self.go(plan["lift"], "lift a little", clear=NEAR_CLEAR, tile=True)
            if not getattr(self, "auto", False):
                self.gate("Holding the tile just above the table. Press c to drag it to the green outline.")
            legs = [leg(q, clear=NEAR_CLEAR, tile=True, cap=DRAG_SPEED) for q in plan["path"]]
            legs[-1]["settle"] = True
            self.flow(legs, "drag along the table")
        elif getattr(self, "auto", False) and self.streaming():
            # 2026-12-16 evening: carry and the fast part of the set down as ONE motion (no stop above the spot).
            # Settles only at its end, just above the slow zone, so the contact move starts still.
            # The loaded lift stays its own settled move (it stopped 21 mm low without the settle, 2026-11-23)
            self.go(plan["lift"], "lift", clear=NEAR_CLEAR, tile=True)
            q_mid = self.slow_zone_start(plan["carry"], plan["place"])
            legs = [leg(plan["carry"], clear=0.010, tile=True, tile_min=CARRY_CLEAR - 0.005)]
            if q_mid is not None:
                legs.append(leg(q_mid, clear=NEAR_CLEAR, tile=True, cap=MOVE_SPEED))
            legs[-1]["settle"] = True
            self.flow(legs, "carry and lower")
        else:
            self.go(plan["lift"], "lift", clear=NEAR_CLEAR, tile=True)   # settle: loaded, it stops short (see below)
            self.gate("Holding the tile. Press c to carry it to the green outline.")
            self.go(plan["carry"], "carry to the start spot", clear=0.010, tile=True)
        rr = self.descend(plan["place"], "set it down", clear=NEAR_CLEAR, tile=True, speed=g_cfg["descend_speed_raw_per_s"], contact=contact)
        if rr.get("contact"):
            self.say(f"Tile touched the table: {rr.get('reason')}")
        self.snapshot("fetch_placed")
        self.gate("Tile on the start spot. Press c to let go and rise.")
        self.gripper(OPEN_RAW, "open gripper")
        self.held = None
        self.fetch_from = None
        if then is not None and getattr(self, "auto", False) and self.streaming():
            try:
                around = getattr(self, "around", None)
                if around is not None:
                    around.check([plan["rise"], then], "moving above the set down tile")
                self.check_leg(plan["rise"], then, TRANSIT_CLEAR, "moving above the set down tile")
                lo = self.client.hello["ranges"]["gripper"][0]
                # Straight up beside the tile, then on to the flip's hover, the gripper closing on the way there
                self.flow([leg(plan["rise"], clear=NEAR_CLEAR), leg(then, settle=True)], "rise and move above it",
                          gripper=lo, gripper_from=1, near_ok="last")
                return True
            except gt.Halt as exc:
                if self.stop_requested:
                    raise
                self.log({"rise_then": "separate moves", "why": str(exc)})
        self.go(plan["rise"], "rise", clear=NEAR_CLEAR, settle=False)
        # The gripper closes during the next move (an open jaw confuses the wrist camera when aligning).
        return True

    def replan_set_down(self, plan, spot):
        """After gripping: the arm can stop a few mm short of the planned grab pose (2026-11-30: 3 mm higher), so
        the tile hangs lower in the jaws than planned and the planned set-down would press it into the table.
        Raise carry, set-down and rise by that shortfall so the tile (as actually held) lands fetch_drop up. A tile
        that sits higher than planned is set down up to 5 mm lower, so it is not dropped from higher up."""
        short = max(self.fetch_drop - self.tile_lowest(plan["place"]), -0.005)
        self.log({"relocate_set_down_shortfall_mm": round(short * 1000, 2)})
        if abs(short) <= 0.0005:
            return plan
        if short > 0.015:
            raise gt.Halt(f"relocate: the tile hangs {short * 1000:.0f} mm lower in the jaws than planned; not setting it down")
        r_d = np.asarray(self.place_axis, float) if self.place_axis is not None else self.radial(spot)[0]
        close_place = np.array([-r_d[1], r_d[0]]) if plan["mode"] == "width" else r_d
        half = self.W / 2 if plan["mode"] == "width" else self.L / 2
        tip_z = self.fetch_tip_z + short
        def need(name, sol, pos_tol=0.003):
            q, err, tilt, jaw = sol
            if err > pos_tol or tilt > FETCH_TILT_MAX or jaw > FETCH_JAW_TOL:
                raise gt.Halt(f"relocate: cannot reach the raised {name} pose ({err * 1000:.0f} mm off, {tilt:.0f} deg, jaws {jaw:.0f} deg)")
            self.raw(q)
            return q
        half0, self.jaw_half = getattr(self, "jaw_half", None), half
        try:
            path, q_l = [], plan["lift"]
            if plan.get("drag"):
                # the 4 mm lift is raised by the shortfall too, so the held tile still clears the table on the drag
                dg = plan["drag"]
                if short > 0:
                    q_l = need("lift", self.topdown(dg["src"], dg["close_pick"], tip_z + DRAG_LIFT, plan["lift"],
                                                    half + JAW_CLEAR + self.jaw_pin_m))
                    self.check_leg(self.q, q_l, NEAR_CLEAR, "relocate: lift", tile=True)
                spot = self.drag_aim(dg["src"], spot)
                path = self.drag_path(dg["src"], spot, dg["close_pick"], dg["close_place"],
                                      self.fetch_drop + tip_z + DRAG_LIFT, q_l, half, need)
                q_c = path[-1]
            else:
                q_c = need("above-the-start-spot", self.topdown(spot, close_place, self.fetch_drop + tip_z + LIFT_HEIGHT, plan["carry"], half))
            q_p = need("set-down", self.topdown(spot, close_place, self.fetch_drop + tip_z, q_c, half))
            q_up = need("rise", self.topdown(spot, close_place, self.fetch_drop + tip_z + LIFT_HEIGHT, q_p, half), pos_tol=0.010)
        finally:
            self.jaw_half = half0
        if not path:
            self.check_leg(plan["lift"], q_c, 0.010, "relocate: carry", tile=True)
        self.check_leg(q_c, q_p, NEAR_CLEAR, "relocate: set down", tile=True)
        self.say(f"The tile sits {abs(short) * 1000:.1f} mm {'lower' if short > 0 else 'higher'} in the jaws than planned: "
                 f"setting it down that much {'higher' if short > 0 else 'lower'}.")
        return dict(plan, lift=q_l, carry=q_c, place=q_p, rise=q_up, **({"path": path} if path else {}))

    def torque_up(self, q_ht):
        r_on = self.check(self.client.call("enable"), "torque on")
        self.torque_on = True
        self.rest = {j: r_on["pos"][j] for j in ARM}
        lo, hi = self.client.hello["ranges"]["gripper"]
        if r_on["pos"].get("gripper", gt.JAWS_TOUCH) > gt.JAWS_TOUCH + 30:
            self.gripper(lo, "close gripper")
        self.extended = True

    def direct_ok(self, qa, qb):
        """True if the straight joint path qa -> qb passes both clearance checks (no need for the hover_test detour)."""
        try:
            self.check_path(qa, qb)
            self.check_leg(qa, qb, TRANSIT_CLEAR, "direct")
            return True
        except gt.Halt:
            return False

    def check_route(self, qa, qb, what):
        """Raise unless qa -> qb is clear directly or via hover_test."""
        if self.direct_ok(qa, qb):
            return
        q_ht = self.model.q(self.poses["hover_test"]["raw"])
        self.check_leg(q_ht, qb, TRANSIT_CLEAR, what)

    def travel(self, q_to, what, gripper=None, **kw):
        """Move straight to q_to when that path is clear. hover_test (2026-11-19, set up for the old spot on the
        far side) swings the pan ~800 counts out and back, so it is only a fallback now."""
        if self.direct_ok(self.q, q_to):
            self.log({"route": what, "via": None})
            return self.go(q_to, what, gripper=gripper, **kw)
        self.log({"route": what, "via": "hover_test"})
        self.go(self.model.q(self.poses["hover_test"]["raw"]), "move to hover_test", settle=False, gripper=gripper)
        return self.go(q_to, what, **kw)

    # Sequence ------------------------------------------------------------------
    def wait_for_tile(self):
        line = self.toward - self.model.base[:2]
        line /= np.linalg.norm(line)
        spot = self.model.base[:2] + line * GRAB_DIST
        if self.plane_offset_deg is None:
            # The search replays the stand-up in simulation for each candidate direction (about 40 s); its result
            # is kept per spot, tile and planner version, so only the first run at a spot waits for it.
            path = plane_cache_path()
            key = plane_cache_key(spot, (self.L, self.W, self.T), self.place_clear)
            try:
                cache = json.loads(path.read_text())
            except (OSError, ValueError):
                cache = {}
            if key in cache:
                self.plane_offset_deg = float(cache[key]["offset_deg"])
                self.log({"plane_offset_deg": self.plane_offset_deg, "replay_release_deg": cache[key]["replay_release_deg"],
                          "cached": True})
            else:
                self.status = "Planning the stand-up for this spot (first run here: about 40 s)..."
                self.say(self.status)
                self.plane_offset_deg, angles = self.find_plane_offset(line)
                self.log({"plane_offset_deg": self.plane_offset_deg, "replay_release_deg": angles})
                cache[key] = {"offset_deg": self.plane_offset_deg, "replay_release_deg": angles}
                try:
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_text(json.dumps(cache, indent=1) + "\n")
                except OSError as exc:
                    print(f"Could not save the planning direction ({exc})", flush=True)
        axis, _ = self.radial(spot)   # the tile's long side lies along the planning direction
        perp = np.array([-axis[1], axis[0]])
        # The outline is drawn in the overhead camera's frame: shift the arm-frame spot back by the correction.
        self.target_world = [np.r_[(spot - self.ov_to_arm + su * axis * self.L / 2 + sw * perp * self.W / 2) * 1000, self.T * 1000]
                             for su, sw in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        self.prompt_keys = ("c",)
        auto = getattr(self.a, "auto", False)
        seen = []   # recent tile positions, for --auto: act only on a steady detection
        try:
            while not self.stop_requested:
                frame = self.overhead.wait_newer(time.monotonic(), timeout=5)
                tiles, _ = gt.detect(self.view.warp(frame))
                if not tiles and hasattr(self.view, "calib"):
                    on_marker = detect_on_marker(frame, self.view, (self.L * 1000, self.W * 1000), self.T * 1000)
                    tiles = [on_marker] if on_marker else []
                # Only what the arm can reach counts; of that, the detection nearest the start spot.
                far = [t for t in tiles if np.linalg.norm(np.array([t["x_mm"], t["y_mm"]]) / 1000 + self.ov_to_arm
                                                          - self.model.base[:2]) > REACH_MAX]
                tiles = sorted((t for t in tiles if t not in far),
                               key=lambda t: np.linalg.norm(np.array([t["x_mm"], t["y_mm"]]) / 1000 + self.ov_to_arm - spot))
                self.tiles_overhead = tiles
                ready = False
                if tiles:
                    tile = tiles[0]
                    xy = np.array([tile["x_mm"], tile["y_mm"]]) / 1000 + self.ov_to_arm  # arm frame
                    r, d = self.radial(xy)
                    radial_yaw = np.degrees(np.arctan2(r[1], r[0]))
                    yaw_err = abs((tile["yaw_deg"] - radial_yaw + 90) % 180 - 90)
                    off_spot = float(np.linalg.norm(xy - spot))
                    ready = abs(d - GRAB_DIST) <= DIST_TOL and yaw_err <= YAW_TOL_DEG and off_spot <= SPOT_TOL
                    self.status = (f"Live tile ({tile['x_mm']:.0f}, {tile['y_mm']:.0f}) mm | {off_spot * 1000:.0f} mm from the outline | "
                                   f"{d * 1000:.0f} mm from base | {yaw_err:.0f} deg turned from the outline")
                    if tile.get("on_marker"):
                        self.status += " | on the marker"
                    if not ready:
                        self.status += " | Move or turn the tile to match the green outline."
                else:
                    self.status = "Looking for a flat tile. The green outline shows where to put it." + (
                        f" (ignoring {len(far)} detection(s) beyond the arm's {REACH_MAX * 1000:.0f} mm reach)" if far else "")
                if ready:
                    self.prompt = "Placement ready. Press c to plan the stand-up."
                elif tiles:
                    self.prompt = "Tile is off the green outline. Press m to let the arm pick it up and set it there, or move it by hand."
                else:
                    self.prompt = None
                self.prompt_keys = ("c",) if ready else ("m",) if tiles else ()
                seen = (seen + [xy.copy()])[-AUTO_STEADY:] if tiles else []
                steady = len(seen) == AUTO_STEADY and max(np.linalg.norm(p - seen[-1]) for p in seen) < 0.004
                if auto and steady:
                    key = "c" if ready else "m"
                    print(f"[auto] tile steady at ({tile['x_mm']:.0f}, {tile['y_mm']:.0f}) mm: pressing {key}", flush=True)
                    self.keys.put(key)

                try:
                    key = self.keys.get(timeout=0.2)
                except queue.Empty:
                    continue
                if key == "stop" or self.stop_requested:
                    break
                if ready and key == "c":
                    self.log({"overhead_tile": {k: tile[k] for k in ("x_mm", "y_mm", "yaw_deg", "size_mm")}})
                    return tile, xy
                if tiles and not ready and key == "m":
                    self.log({"overhead_tile": {k: tile[k] for k in ("x_mm", "y_mm", "yaw_deg", "size_mm")}, "fetch": True,
                              "on_marker": bool(tile.get("on_marker"))})
                    self.fetch_from = (xy, float(tile["yaw_deg"]))
                    return tile, spot
            raise gt.Halt("stop pressed")
        finally:
            self.prompt = None
            self.prompt_keys = ()
            self.target_world = None

    def wait_for_clear_start(self, q_hover):
        while True:
            # holder: a website run may take over an arm the motors hold (default_hold)
            self.client = self.motor_client() if getattr(self, "twin_feed", None) or getattr(self, "holder", None) \
                else gt.ArmClient(self.log)
            if not self.client.hello.get("ok"):
                raise gt.Halt(f"motor server refused: {self.client.hello}")
            self.q = self.model.q(self.client.hello["pos"])
            try:
                self.check_path(self.q, q_hover)
                self.leg_goals(self.q, q_hover)
                self.leg_goals(q_hover, self.q, goal_margin=0)
            except (gt.Halt, ValueError) as exc:
                if getattr(self, "taken", None) is not None:     # held by the motors: closing would let it fall
                    raise gt.Halt(f"Start pose blocked: {exc}") from exc
                self.client.close()
                self.client = None
                self.say(f"Start pose blocked: {exc}")
                self.gate(
                    "Support the arm, disconnect motor power and tip the gripper up into its folded rest pose. "
                    "Restore motor power, then press c to recheck the start pose."
                )
            else:
                self.start_episode()
                return

    # Dataset recording (--record) ------------------------------------------------
    def start_episode(self):
        if not getattr(self.a, "record", False) or self.recorder is not None:
            return
        feeds = {"wrist_left": self.wrist, "overhead": self.overhead, "wrist_right": getattr(self, "wrist_right", None)}
        info = {"args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(self.a).items()},
                "streaming": self.client.hello.get("streaming"), "start_pos": self.client.hello.get("pos")}
        try:
            self.recorder = EpisodeRecorder(self.out, feeds, self.client, info=info,
                                            task=getattr(self, "episode_task", None) or TASK)
        except Exception as exc:  # before torque: the arm is limp at rest, so refuse rather than run unrecorded
            raise gt.Halt(f"recording could not start: {exc}")
        self.log({"episode": str(self.recorder.dir)})
        self.say("Recording this run as a dataset episode")

    def end_episode(self, recorded=None):
        rec = self.recorder
        if rec is None or rec.done:
            return
        outcome = self.episode_outcome or "completed"
        meta = rec.stop(outcome, recorded=recorded)
        self.log({"episode_saved": str(rec.dir), "outcome": outcome,
                  "frames": {n: c["frames"] for n, c in meta["cameras"].items()},
                  "arm_rows": (meta["arm_state"] or {}).get("rows")})
        if outcome != "completed":
            rec.label(False)
            return
        try:
            k = self.gate("Episode saved. Did the tile stand up? Press y (yes) or n (no).", keys=("y", "n"),
                          hold_limit=False)
        except (gt.Halt, gt.AutoReturn):
            return  # unlabelled; label later in episode.json
        rec.label(k == "y")
        self.log({"episode_success": k == "y"})
        self.say(f"Episode labelled: {'tile stood' if k == 'y' else 'tile did not stand'}")

    def release(self):
        super().release()
        r = getattr(self, "last_release", None) or {}
        self.end_episode(recorded=r.get("recorded"))

    def halted(self, exc):
        self.episode_outcome = f"stopped: {exc}"
        super().halted(exc)

    def sequence(self):
        tile, xy = self.wait_for_tile()
        r, d = self.radial(xy)
        hover_test = self.poses["hover_test"]["raw"]
        q_ht = self.model.q(hover_test)
        if self.fetch_from is not None:
            self.wait_for_clear_start(q_ht)
            if not self.fetch(q_ht, xy):
                return
            # Now above the start spot: plan the stand-up from here.
            q_hover, e1, _ = self.solve(np.r_[xy, self.T / 2 + 0.08], np.array([0, 0, -1.0]), r, self.q, wf=20.0)
            self.plan_grab(xy, q_hover)
            self.gate("Tile set on the start spot. Press c to move above it and start the stand-up.")
            self.say("Moving above the tile (closing the gripper on the way)")
            self.go(q_hover, "move above the tile", gripper=self.client.hello["ranges"]["gripper"][0])
        else:
            self.say(f"Tile at ({tile['x_mm']:.0f}, {tile['y_mm']:.0f}) mm, {d * 1000:.0f} mm from the base")
            self.wait_for_clear_start(q_ht)
            # Check the initial hover and approach before torque comes on.
            q_hover, e1, _ = self.solve(np.r_[xy, self.T / 2 + 0.08], np.array([0, 0, -1.0]), r, q_ht, wf=20.0)
            lean, q_grab, q_app = self.plan_grab(xy, q_hover)
            self.check_route(self.q, q_hover, "hover")
            self.gate(f"Plan: grab with the fingers leaning back {lean} deg, then tilt forward to stand it {PLACE_OUT * 100:.0f} cm further out. "
                      f"Press c to switch torque on and move above the tile.")
            self.torque_up(q_ht)
            self.say("Moving above the tile")
            self.travel(q_hover, "move above the tile")
        lo, hi = self.client.hello["ranges"]["gripper"]
        z_h = self.T / 2 + 0.08
        t = self.align(z_h, gt.ALIGN_MAX_MM, iters=4, tile_size_mm=(self.L * 1000, self.W * 1000))
        xy = np.array([t["x_mm"], t["y_mm"]]) / 1000
        r, d = self.radial(xy)
        lean, q_grab, q_app = self.plan_grab(xy, self.q)
        self.snapshot("aligned")
        self.gate(f"Aligned ({self.offset_mm:.1f} mm). Press c to open the gripper and lean back to the grab pose.")
        # Lean back and run the fast part of the approach as one motion; the jaws open on the way.
        q_mid = self.slow_zone_start(q_app, q_grab)
        legs = [leg(q_app, settle=True)]
        if q_mid is not None:
            legs.append(leg(q_mid, clear=NEAR_CLEAR, cap=MOVE_SPEED))
        self.flow(legs, "lean back and approach", gripper=OPEN_RAW)
        g_cfg = self.client.hello["grasp"]
        contact = {"joints": gt.CONTACT_JOINTS, "delta": g_cfg["contact_lag_delta_raw"]}
        rr = self.descend(q_grab, "approach the tile", clear=NEAR_CLEAR, speed=g_cfg["descend_speed_raw_per_s"], contact=contact)
        if rr.get("contact"):
            self.say(f"Contact while approaching: {rr.get('reason')}")
        self.snapshot("at_grab")
        self.gate("Jaws around the tile. Press c to close the gripper firmly.")
        cap = round(self.a.hold_torque * 10)
        g = self.gripper(lo, "close gripper", torque_limit=cap)
        self.grip_raw = g["pos"]
        if not (g["stalled"] and g["pos"] > gt.JAWS_TOUCH + 25):
            self.say(f"Missed: the jaws closed to {g['pos']}.")
            self.gripper(OPEN_RAW, "open gripper")
            self.go(q_app, "back off", clear=NEAR_CLEAR)
            self.gate("Missed the tile. Press c to return to rest.")
            return self.home("missed")
        # Model the held tile: centre and long axis from the aligned pose, fixed in the gripper frame.
        p, R = self.model.gripper_pose(self.q)
        centre = np.r_[xy, self.T / 2]
        w = np.r_[-r[1], r[0], 0.0]
        self.held = (R.T @ (centre - p), R.T @ np.r_[r, 0.0], R.T @ w)
        self.say(f"Gripping (gripper at {g['pos']}). Lifting {LIFT_HEIGHT * 100:.0f} cm.")
        q_lift, err, _ = self.solve(self.grip_point(self.q) + [0, 0, LIFT_HEIGHT], self.model.finger_dir(self.q), r, self.q, wf=40.0)
        # Settle here: holding the tile the arm stopped 54 counts short on the shoulder without it (2026-11-23),
        # leaving the tile 21 mm low, and the tilt could not be planned from there.
        self.go(q_lift, "lift", clear=NEAR_CLEAR, tile=True)
        place_xy = xy + r * PLACE_OUT
        try:
            tilt, q_tilt, q_low, q_back, q_via, lower, elev = self.plan_place(place_xy, r, self.q)
        except gt.Halt as exc:
            # The loaded arm may have stopped short of the lift pose: re-send it (with settle) and plan again.
            self.log({"replan_after_lift": str(exc), "lift_error_counts": {
                j: int(self.raw(self.q)[j] - self.raw(q_lift)[j]) for j in ARM}})
            self.say("Lift ended low; correcting it before planning the tilt")
            self.go(q_lift, "lift (correct)", clear=NEAR_CLEAR, tile=True)
            tilt, q_tilt, q_low, q_back, q_via, lower, elev = self.plan_place(place_xy, r, self.q)
        tipping_angle = float(np.degrees(np.arctan2(self.L, self.T)))
        self.log({
            "planned_release_elevation_deg": elev,
            "tipping_angle_deg": tipping_angle,
            "planned_tile_foot_mm": float(self.tile_lowest(q_low) * 1000),
        })
        self.snapshot("lifted")
        self.gate(f"Holding the tile. Press c to carry it {PLACE_OUT * 100:.0f} cm out and tilt forward {tilt} deg (tile about {elev:.0f} deg "
                  f"from flat at release; it tips upright past about {tipping_angle:.0f}).")
        rec = ClipRecorder(self.out, "tilt_release", (self.overhead, self.wrist), self.log)
        try:
            self.say(f"Rotating with the tile foot {self.tile_lowest(q_tilt) * 1000:.0f} mm above the table, "
                     f"then lowering it straight down ({len(lower)} steps)")
            # One motion: carry (via a higher half-tilted pose if needed), tilt, and the straight-line lowering
            # waypoints down to SLOW_ZONE above the table. Only the end (20 mm up) settles, so a loaded arm's
            # sag can't start the slow contact move lower than planned.
            legs = []
            if q_via is not None:
                legs.append(leg(q_via, tile=True, settle=True, tile_min=CARRY_CLEAR - 0.005))
            legs.append(leg(q_tilt, tile=True, tile_min=CARRY_CLEAR - 0.005))
            for k, q_step in enumerate(lower[:-1]):
                legs.append(leg(q_step, clear=NEAR_CLEAR, tile=True, settle=(k == len(lower) - 2)))
            self.flow(legs, "carry, tilt and lower")
            rr = self.go(lower[-1], "lower to the table (slow)", clear=NEAR_CLEAR, tile=True,
                         speed=g_cfg["descend_speed_raw_per_s"], contact=contact)
            if rr.get("contact"):
                self.say(f"Tile foot touched the table: {rr.get('reason')}")
            self.snapshot("before_release")
            self.gate("Tile foot at the table. Press c to open the gripper and back away (the tile should tip onto its end).")
            g = self.gripper(OPEN_RAW, "open gripper")
            self.grip_raw = g["pos"]
            self.held = None
            q_b1 = self.path_point(self.q, q_back, BACK_SLOW)
            legs = [leg(q_b1, clear=NEAR_CLEAR, cap=NEAR_SPEED)] if q_b1 is not None else []
            self.flow(legs + [leg(q_back, clear=NEAR_CLEAR)], "back away")
        except BaseException:
            rec.stop()
            raise
        # The video keeps running through the rise (the tile settles meanwhile; no standing still for it).
        def after_rise():
            rec.stop()
            self.snapshot("released")
        try:
            self.gate("Released. Look at the tile: standing? Press c to return to rest.")
        except BaseException:
            after_rise()
            raise
        self.home("stand attempt complete", after_rise=after_rise)

    def home(self, why, after_rise=None):
        """Lift straight up keeping the wrist angle, then back to rest (direct when clear, else via hover_test).
        after_rise: called once the rise is done (or failed), e.g. to stop the video."""
        self.say("Returning to rest" + (f" ({why})" if why else ""))
        lo = self.client.hello["ranges"]["gripper"][0]
        q_rest = self.model.q(self.rest)
        up = self.rise_pose(self.q)
        if self.streaming() and up is not None and self.direct_ok(up[0], q_rest):
            # Rise and go home in one motion; the gripper closes during the move home.
            self.say(f"Rising {up[1] * 1000:.0f} mm and returning to rest in one motion")
            try:
                self.flow([leg(up[0], clear=0.0, margin=0), leg(q_rest, margin=0)], "rise and return to rest",
                          gripper=lo, gripper_from=1)
            finally:
                if after_rise is not None:
                    after_rise()
            self.extended = False
            self.release()
            return
        try:
            self._rise()
        finally:
            if after_rise is not None:
                after_rise()
        self.travel(self.model.q(self.rest), "move to rest", goal_margin=0, settle=False,   # torque goes off next
                    gripper=lo)                                                          # closing on the way
        self.extended = False
        self.release()

    def rise_pose(self, q):
        """(pose straight above q, rise in m), or None. Keeps roughly the same wrist angle; a low, leaning pose
        can't always be held exactly while rising, so accept a looser angle and smaller rises before giving up."""
        r, _ = self.radial(self.model.tip(q)[:2])
        f = self.model.finger_dir(q)
        for dz, wf, tol in ((0.06, 40.0, 0.005), (0.06, 10.0, 0.010), (0.04, 10.0, 0.010), (0.025, 5.0, 0.010)):
            q_up, err, _ = self.solve(self.grip_point(q) + [0, 0, dz], f, r, q, wf=wf)
            if err < tol:
                return q_up, dz
        return None

    def _rise(self):
        up = self.rise_pose(self.q)
        if up is not None:
            self.say(f"Rising {up[1] * 1000:.0f} mm before going home")
            self.go(up[0], "lift straight up", clear=0.0, goal_margin=0, settle=False)
        else:
            self.say("Could not plan a straight rise; trying the move home directly")

    def go_home(self, why=""):  # used by stop handling and automatic returns
        self.home(why)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tile", type=float, nargs=3, default=[30.0, 22.0, 14.0], metavar=("LENGTH", "WIDTH", "THICK"),
                    help="Tile size in mm")
    ap.add_argument("--hold-torque", type=float, default=50.0,
                    help="Gripper torque cap while holding, percent (sim with the 30x22x14 tile: 50%% stands it 5/6, 34%% only 3/6)")
    ap.add_argument("--target", type=float, nargs=2, metavar=("X", "Y"),
                    help="Table point (mm) that sets the direction from the arm base; the tile goes "
                         f"{GRAB_DIST * 1000:.0f} mm from the base toward it (default {TARGET_TOWARD[0] * 1000:.0f} {TARGET_TOWARD[1] * 1000:.0f})")
    ap.add_argument("--plane-offset", type=float, metavar="DEG",
                    help="Planning direction offset from the base line; default: search for one at startup")
    ap.add_argument("--relocate-grip", type=float, default=FETCH_GRIP_PCT,
                    help="Gripper torque cap (percent) when picking the tile up to move it to the outline")
    ap.add_argument("--tilt-height", type=float, default=PLACE_CLEAR * 1000,
                    help="tile-foot height (mm) while rotating; it is then lowered straight down (default %(default).0f)")
    ap.add_argument("--hold-squeeze", type=int, default=HOLD_SQUEEZE,
                    help="While carrying, hold the gripper goal this many counts past the contact point")
    ap.add_argument("--auto", action="store_true",
                    help="After the one confirmation before torque comes on, continue every step by itself "
                         "(and start the relocate when the tile is off the outline). SPACE still stops.")
    ap.add_argument("--record", action="store_true",
                    help="Save the run as a dataset episode (all three cameras + every arm state read) in the run "
                         "folder's episode/; you label it at the end (y/n)")
    ap.add_argument("--no-stream", action="store_true",
                    help="Use the stop-and-go moves only (no continuous trajectories, even if the server allows them)")
    setup = load_setup()
    ap.add_argument("--wrist-device", default=setup.get("left_wrist_camera"),
                    help="Video device for the calibrated LEFT wrist camera (default: configs/stand_setup.json)")
    ap.add_argument("--right-wrist-device", default=setup.get("right_wrist_camera"),
                    help="Right wrist camera, shown in the window only (default: configs/stand_setup.json)")
    ap.add_argument("--table-calibration", type=Path,
                    default=ROOT / setup["table_calibration"] if setup.get("table_calibration") else None,
                    help="Saved overhead marker pose JSON (default: configs/stand_setup.json)")
    a = ap.parse_args()
    # The two wrist cameras are identical models with the same serial: never guess which one is the left.
    if not a.wrist_device or not Path(a.wrist_device).exists():
        ap.error(f"left wrist camera {a.wrist_device!r} not found; check the USB port and configs/stand_setup.json")
    if a.right_wrist_device and Path(a.right_wrist_device).resolve() == Path(a.wrist_device).resolve():
        ap.error("the left and right wrist cameras are the same device")
    if a.table_calibration and not a.table_calibration.exists():
        ap.error(f"table calibration {a.table_calibration} not found")
    print(f"Left wrist camera: {a.wrist_device} -> {Path(a.wrist_device).resolve()}", flush=True)
    print(f"Table calibration: {a.table_calibration}", flush=True)
    a.dry_run, a.grasp, a.open_raw, a.tile_width, a.grip_torque, a.grip_squeeze = False, True, OPEN_RAW, a.tile[1], a.hold_torque, 0
    if not 5 <= a.hold_torque <= 50:
        ap.error("--hold-torque must be between 5 and 50 percent")
    if not 5 <= a.relocate_grip <= 50:
        ap.error("--relocate-grip must be between 5 and 50 percent")
    if not 0 <= a.hold_squeeze <= 40:
        ap.error("--hold-squeeze must be between 0 and 40 counts")
    model = RealArmModel()
    view = TableView(a.table_calibration) if a.table_calibration else TableView()
    feeds = (overhead_feed(), wrist_feed(a.wrist_device))
    job = Stand(a, model, view, feeds)
    extra = []
    if a.right_wrist_device and Path(a.right_wrist_device).exists():
        job.wrist_right = wrist_feed(a.right_wrist_device)   # display only: never used for control
        extra.append(job.wrist_right)
    job.start()
    gui_model = RealArmModel()
    win = "MahjongBot stand tile (c continue, m move tile to the outline, SPACE stop, r release, h return, q quit)"
    try:
        while True:
            cv2.imshow(win, gt.compose(job, view, gui_model))
            k = cv2.waitKey(30) & 0xFF
            if k == ord(" "):
                job.request_stop()
            elif k in (ord("c"), ord("r"), ord("h"), ord("m"), ord("y"), ord("n")):
                job.keys.put(chr(k))
            elif k in (ord("q"), 27):
                if job.torque_on:
                    job.say("Torque is on: press SPACE to stop first, then r to release.")
                else:
                    break
    finally:
        if job.torque_on:
            print("Window closed with torque on: stopping. Support the arm.", flush=True)
            job.request_stop()
        if job.recorder is not None and not job.recorder.done:
            job.episode_outcome = job.episode_outcome or "program ended before torque release"
            try:
                job.recorder.stop(job.episode_outcome)
                job.recorder.label(False)
            except Exception as exc:
                print(f"Episode could not be closed cleanly: {exc}", flush=True)
        for f in list(feeds) + extra:
            f.stop()
        cv2.destroyAllWindows()
        if job.client is not None:
            job.client.close()
        print(f"Run folder: {job.out}")


if __name__ == "__main__":
    main()
