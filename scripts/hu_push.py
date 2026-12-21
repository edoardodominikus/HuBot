"""Hu reveal on the connected wall table: push the standing hand face up, one SO-101 at a time.

The user's plan (2026-12-15): every demo feature first in simulation on HUBOT_CONNECTED_WALL.pdf with the real
code, then on the real arms. This file is that real code. The same HuPush job runs

  * in simulation: demos/connected_hu.py (connected_sim.SimArmClient stands in for arm_server), and
  * on a real arm: the camera website (scripts/web_motion.py, actions hu_plan and hu_start), one arm at a time,
    left first, then right, each run started by the operator.

What one push does (hand tiles stand on their 22 x 14 mm end, faces toward HuBot, -x):
  1. jaw tips ABOVE_Z_MM above the table in front of the slot (jaws closed),
  2. the wrist camera lines up the printed layout (layout_register.place_check, standing tiles masked) and the
     target moves by the measured arm model error,
  3. slow contact checked descent to PUSH_Z_MM in front of the tile face (FACE_GAP_MM away),
  4. slow contact checked push toward +x until the tips are PUSH_PAST_MM past the face plane: the tile turns
     about its far bottom edge and falls on its back, face up (it tips at about 25 deg),
  5. up to ABOVE_Z_MM, next slot.

allocate() splits the hand between the arms by what each arm's model can reach (with a margin for the model
error) and names every slot neither arm can push, so the operator is told before anything moves (user's rule,
2026-12-15: never skip silently). verify_faces() reads the overhead YOLO detections after the reveal.
"""

import json
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from scripts import grasp_tile as gt
from scripts.real_arm_model import ARM, CPR, JAW_TIP, RANGE_MARGIN

ALL_HAND_SLOTS = tuple(f"H{i:02}" for i in range(1, 18))   # every printed hand cell
HAND_SLOTS = ALL_HAND_SLOTS   # the hu hand fills H01 to H17 (user, 2026-12-16: "H01 H02 ... still need to push
                              # it"); a slot no arm reaches goes to the helper, never dropped
PUSH_DIR = np.array([1.0, 0.0])   # hand faces look toward HuBot (-x), so pushing toward +x lays them face up
TILE_THICK_MM = 14.0
TILE_TALL_MM = 30.0
PUSH_Z_MM = 25.0          # jaw tip height while pushing (tile centre of mass is at 15 mm). 2026-12-16: was 20; the
                          # first real push sagged to 15 mm and stopped, the user asked for "a bit higher"
FACE_GAP_MM = 6.0         # tips this far in front of the face before the push
PUSH_PAST_MM = 18.0       # tips this far past the face plane at the end of the push
ABOVE_Z_MM = 60.0         # travel height of the tips over the row (tiles stand 30 mm)
ABOVE_OUT_MM = 20.0       # detour over the row for a wrist turn that would pass too near the other arm
DIRECT_LOW_MM = 50.0       # rest <-> the row without the turn over hover_test: the jaw tips stay this high (stacks: 30 mm)
TRAVEL_LOW_MM = 42.0      # lowest tip height accepted on a travel path between slots
MAX_TILT_DEG = 50.0       # fingers may lean this far from vertical while pushing
IK_TOL_MM = 4.0
REACH_MARGIN_MM = 8.0     # a slot counts as reachable when it also is at +-this in x and y (arm model error)
LAND_MM = TILE_THICK_MM / 2 + TILE_TALL_MM / 2   # fallen tile centre from the slot centre along PUSH_DIR
MASK_MARGIN_MM = 8.0      # standing tiles hidden from the layout registration with this margin
REG_REUSE_MAX = 2         # slots in a row that may reuse the previous registration
FIRST_MARGIN_MM = 0.1     # first registration: one self consistent candidate, half the usual margin
FIRST_WINDOW_MM = 20.0    # first registration: model error searched (seen 11 to 16 mm on the right arm)
# 2026-12-19 21:16 and 21:40: the one slot discard push of H08 stopped twice on its first line up (margin 0.08, need
# 0.10, best shift -2 -2 and -2 -1) while the left arm's accepted line ups that day were all within a few mm of that.
# Operator: "why cant we just do it without aligning everytime for discard tile?". So every accepted line up of a hand
# slot is remembered per arm and calibration (HU_PRIOR_FILE next to the runs). A first line up that is refused then
# (1) still counts when its best answer is within HU_AGREE_MM of a correction this arm really measured nearby and its
# runner up is not (rivals lie 6 mm and more away), else (2) the median remembered correction is used as it is, as a
# run already reuses the previous slot's, when they spread at most HU_PRIOR_SPREAD_MM. The tile edges in the same wrist
# picture still give the tile's own place along the row. Only corrections of the same calibration from the last
# HU_PRIOR_MAX_H hours count, the last HU_PRIOR_USE within HU_PRIOR_NEAR slots first. Seen near H08 on the left arm:
# two groups, about (1, 1) and (-2, -2), 4.5 mm apart.
HU_PRIOR_FILE, HU_PRIOR_KEEP, HU_PRIOR_USE, HU_PRIOR_NEAR = "hu_prior.json", 40, 5, 3
HU_PRIOR_MAX_H, HU_PRIOR_SPREAD_MM, HU_AGREE_MM = 12.0, 5.0, 3.0
YOLO_MATCH_PX = 30        # a face up detection this close (box centre) to where the tile should land
# Sag (2026-12-16, first real left push): with the arm stretched, the lift and the elbow servos stop 5 to 9 counts
# short against gravity (jaw tips 5 mm under the goal), and the base stops 3 to 5 counts short of a turn.
TRIM_JOINTS = ("shoulder_lift", "elbow_flex", "wrist_flex")
TRIM_MAX_RAW = 20         # goals move at most this far from the plan to make up for the sag
TRIM_GAIN = 0.7           # share of the last move's error added to the trim
PAN_LEAD_RAW = 3          # base goal this far past the plan in the direction it turns
RUN_MARGIN = 5            # counts a goal keeps from the reviewed range while the arm works (the plans made before torque on
                          # keep RANGE_MARGIN, 30): a pose a few counts past the 30 must not stop or skip anything
                          # (operator, 2026-12-17: "just clamp it or have some correction not making it stopped")
SAG_ALLOW_MM = 6.0        # a step may start this far under its lowest planned height (the sag before the trim)
ROW_AGREE_MM = 3.0        # printed layout and tile edges disagreeing more than this along the row is reported


def slot_xy(slot):
    from scripts.layout_target import table_xy
    from scripts.connected_wall import marks
    for k, from_left, from_hubot, *_ in marks():
        if k == slot:
            return table_xy(from_left, from_hubot)
    raise KeyError(slot)


def push_points(xy_mm, d=PUSH_DIR, front_mm=0.0, lat_mm=0.0, bias_mm=0.0):
    """(above start, start, end, above end) jaw tip points in mm for a tile standing at xy_mm. front_mm: how far
    the closed jaws reach past the fixed jaw tip toward the tile (jaw_front_mm); the start keeps that part
    FACE_GAP_MM from the face, the end still takes the tip PUSH_PAST_MM past it. lat_mm: the jaws' footprint
    centre along the row relative to the fixed tip; the tip goes that far the other way, so the jaws push the
    middle of the tile and not its neighbour. bias_mm: footprint centre this far from the tile centre along the
    row (plan_slot chooses it)."""
    d = np.asarray(d, float)
    xy = np.asarray(xy_mm, float) + np.array([-d[1], d[0]]) * (bias_mm - lat_mm)
    face = xy - d * TILE_THICK_MM / 2
    s = face - d * (FACE_GAP_MM + max(0.0, front_mm))
    e = face + d * PUSH_PAST_MM
    return [np.r_[s, ABOVE_Z_MM], np.r_[s, PUSH_Z_MM], np.r_[e, PUSH_Z_MM], np.r_[e, ABOVE_Z_MM]]


def hovering(exc):
    """Mark a stop raised while the arm only hovers above the table and touches nothing (a camera or plan refusal).
    A turn run may then return to its default position by itself (web_turn.ReturnsOnRefusal), as h would."""
    exc.hovering = True
    return exc


def closed_grip_raw(arm):
    """Gripper raw the hu pushes use: the bottom of the arm's reviewed gripper range (jaws shut)."""
    return int(json.loads((gt.WS / gt.MOTION_BY_ARM[arm]).read_text())["validated_ranges_raw"]["gripper"][0])


PREVIEW_EXTRA_MM = 1.0      # a push is only started with this much more than OTHER_ARM_CLEAR_MM on every step
OTHER_ARM_CLEAR_MM = 15.0   # least gap between this arm and the other arm (at rest) anywhere on a hu path
PATH_SAMPLES = 8            # joint path samples checked against the other arm per move
# Where each arm sits at rest. Right: the enable reply of run 20261215-013924-dry (as connected_sim.REST_RAW).
# Left: poses.json rest_folded. The real arm rests wherever it was left with torque off: the operator must fold
# the other arm to this rest before a hu run (the website's confirm text says so).
REST_RAW = {"right": {"shoulder_pan": 2011, "shoulder_lift": 839, "elbow_flex": 2666, "wrist_flex": 1984,
                      "wrist_roll": 2172, "gripper": 1923}}


def rest_raw(arm):
    if arm in REST_RAW:
        return dict(REST_RAW[arm])
    return dict(json.loads((gt.WS / gt.POSES_BY_ARM[arm]).read_text())["rest_folded"]["raw"])


def hull_gap(A, B, tol=1e-6, max_iter=200):
    """Distance (m) between the convex hulls of two vertex sets, never more than the true one.

    2026-12-16: MuJoCo 3.3.7's mj_geomDistance is not safe to use here. Along one lowering step whose true gap
    stays at 16.2 mm it returned values down to 1.6 mm in 5 % of the samples (the false stops of the v6 hu
    runs), and elsewhere up to 0.45 mm too much. This walks to the closest points with support points (as GJK
    does) and returns the separation along the final direction, which is a proven lower bound. 0.0 when they meet."""
    from scipy.optimize import nnls
    P = [A[0] - B[0]]
    lo = 0.0
    for _ in range(max_iter):
        M = np.array(P).T
        w, _ = nnls(np.vstack([M, np.full(M.shape[1], 10.0)]), np.array([0.0, 0.0, 0.0, 10.0]))
        w /= w.sum()
        p = M @ w
        n = float(np.linalg.norm(p))
        if n < 1e-7:
            return 0.0
        u = p / n
        s = A[np.argmin(A @ u)] - B[np.argmax(B @ u)]
        lo = max(lo, float(s @ u))
        if n - lo < tol:
            break
        P = [x for x, k in zip(P, w) if k > 1e-12] + [s]
    return lo


# Parking (user's sequence, 2026-12-16): before an arm pushes, the other arm turns its folded base away from the
# hand row to the end of its reviewed pan range and lets go. Only shoulder_pan moves, so the arm stays folded high
# (wrist and jaws 109 mm up on the left, 229 mm on the right) and a vertical axis holds with torque off.
# Model check 12-16: with the right arm parked (pan bottom, jaws end behind its base) the left arm reaches H04 to H06
# with the 8 mm margin and H03 without it. The left arm turns outward to pan 1300 (jaws end past the table's +y
# edge at y 373 mm): the right arm then reaches H08 to H11 with the margin, H07 and H12 without. Further out (pan
# 844) its lower arm swings round into the right arm's space (0 to 3 mm at H10 to H12); the top end of its range
# swings it over the standing hand. Raw shoulder_pan counts; None = the bottom of the reviewed range.
PARK_PAN_RAW = {"left": 1300, "right": None}
FOLDED_MIN_MM = 100.0                       # folded: wrist, gripper, camera and jaws all this high above the table


def park_pan(model):
    lo, hi = model.ranges["shoulder_pan"]
    pan = PARK_PAN_RAW[model.arm]
    return int(lo + RANGE_MARGIN if pan is None else pan)


def park_raw(model, raw=None):
    """The arm's folded rest (or `raw`) with the base turned to its park end."""
    return dict(raw or rest_raw(model.arm), shoulder_pan=park_pan(model))


class OtherArm:
    """Clearance between this arm and the other arm held at its rest pose (2026-12-15 simulation: with the
    left jaws planned over the whole push, the left camera mount came down on the resting right upper arm
    at H03). Both arms use the MJCF collision shapes, as the simulator does, at their model bases."""

    def __init__(self, model, other_model, other_raw=None):
        import mujoco
        xml = Path(__file__).resolve().parents[1] / "assets/robots/robotstudio_so101/so101.xml"
        spec = mujoco.MjSpec()
        for name, m in (("me", model), ("other", other_model)):
            a = mujoco.MjSpec.from_file(str(xml))
            spec.attach(a, frame=spec.worldbody.add_frame(pos=np.asarray(m.base, float).tolist()), prefix=name + "_")
        self.m = spec.compile()
        self.d = mujoco.MjData(self.m)
        self.mj = mujoco
        self.model, self.other_model = model, other_model
        self.other_arm = other_model.arm
        self.other_raw = raw = dict(other_raw or rest_raw(other_model.arm))
        self.qadr = {n: [self.m.joint(f"{n}_{j}").qposadr[0] for j in ARM] for n in ("me", "other")}
        self.gadr = {n: self.m.joint(f"{n}_gripper").qposadr[0] for n in ("me", "other")}
        self.d.qpos[self.qadr["other"]] = other_model.q(raw)
        if "gripper" in raw:
            self.d.qpos[self.gadr["other"]] = other_model.gripper_sign * (raw["gripper"] - other_model.gripper_zero) / CPR
        self.d.qpos[self.gadr["me"]] = model.gripper_sign * (closed_grip_raw(model.arm) - model.gripper_zero) / CPR

        def geoms(prefix):
            out = []
            for g in range(self.m.ngeom):
                b = self.m.body(self.m.geom_bodyid[g]).name
                if b.startswith(prefix) and (self.m.geom_contype[g] or self.m.geom_conaffinity[g]):
                    out.append(g)
            return out
        self.mine, self.theirs = geoms("me_"), geoms("other_")
        self.hulls = {g: self._hull(g) for g in self.mine + self.theirs}
        self.d.qpos[self.qadr["me"]] = model.q(rest_raw(model.arm))
        mujoco.mj_kinematics(self.m, self.d)
        self.theirs_world = {g: self._world(g) for g in self.theirs}      # the other arm does not move

    def _hull(self, g):
        """(vertices in the geom frame, radius added around them)."""
        from scipy.spatial import ConvexHull
        T, m, s = self.mj.mjtGeom, self.m, self.m.geom_size[g]
        t = m.geom_type[g]
        if t == T.mjGEOM_SPHERE:
            return np.zeros((1, 3)), float(s[0])
        if t == T.mjGEOM_CAPSULE:
            return np.array([[0, 0, -s[1]], [0, 0, s[1]]], float), float(s[0])
        if t == T.mjGEOM_BOX:
            return np.array([[x, y, z] for x in (-s[0], s[0]) for y in (-s[1], s[1]) for z in (-s[2], s[2])]), 0.0
        if t == T.mjGEOM_MESH:
            a = m.geom_dataid[g]
            v = np.asarray(m.mesh_vert[m.mesh_vertadr[a]:m.mesh_vertadr[a] + m.mesh_vertnum[a]], float)
            return v[ConvexHull(v).vertices], 0.0
        raise ValueError(f"no clearance rule for collision shape type {t}")

    def _world(self, g):
        v, r = self.hulls[g]
        return v @ self.d.geom_xmat[g].reshape(3, 3).T + self.d.geom_xpos[g], r

    def clearance_mm(self, q):
        """(least gap in mm, 'my body / their body') with this arm at q (model joint angles)."""
        mj, m, d = self.mj, self.m, self.d
        d.qpos[self.qadr["me"]] = q
        mj.mj_kinematics(m, d)
        best, pair = 0.1, None            # nothing beyond 100 mm matters
        near = []
        for a in self.mine:
            for b in self.theirs:
                near.append((np.linalg.norm(d.geom_xpos[a] - d.geom_xpos[b]) - m.geom_rbound[a] - m.geom_rbound[b], a, b))
        world = {}
        for gap, a, b in sorted(near):    # nearest bounding spheres first, so most pairs are never measured
            if gap >= best:
                break
            if a not in world:
                world[a] = self._world(a)
            (va, ra), (vb, rb) = world[a], self.theirs_world[b]
            dist = hull_gap(va, vb) - ra - rb
            if dist < best:
                best, pair = dist, (a, b)
        if pair is None:
            return best * 1000, ""
        name = lambda g: m.body(m.geom_bodyid[g]).name.split("_", 1)[1]
        return best * 1000, f"{name(pair[0])} / {self.other_arm} {name(pair[1])}"

    def check(self, qs, what="", extra_mm=0.0):
        """ValueError when any of the joint configurations comes within OTHER_ARM_CLEAR_MM (+ extra_mm) of the
        other arm."""
        for q in qs:
            gap, pair = self.clearance_mm(np.asarray(q, float))
            if gap < OTHER_ARM_CLEAR_MM + extra_mm:
                raise ValueError(f"{what + ': ' if what else ''}{pair} would be {gap:.0f} mm from the resting "
                                 f"{self.other_arm} arm (need {OTHER_ARM_CLEAR_MM + extra_mm:.0f})")

    def check_path(self, qa, qb, what="", extra_mm=0.0):
        qa, qb = np.asarray(qa, float), np.asarray(qb, float)
        self.check([qa + (qb - qa) * t for t in np.linspace(0, 1, PATH_SAMPLES + 1)[1:]], what, extra_mm)


SECTION_BODIES = ("gripper", "moving_jaw_so101_v1", "camera_mount", "wrist")


def _section_shapes(model):
    """[(geom, body, hull vertices, hull edges)] of the wrist, gripper, jaws and camera collision shapes."""
    if getattr(model, "_hu_shapes", None) is None:
        import mujoco
        from scipy.spatial import ConvexHull
        T, M, out = mujoco.mjtGeom, model.m, []
        ball = np.random.default_rng(0).normal(size=(200, 3))
        ball /= np.linalg.norm(ball, axis=1)[:, None]
        for g in range(M.ngeom):
            body = M.body(M.geom_bodyid[g]).name
            if body not in SECTION_BODIES or not (M.geom_contype[g] or M.geom_conaffinity[g]):
                continue
            t, sz = M.geom_type[g], M.geom_size[g]
            if t == T.mjGEOM_MESH:
                a = M.geom_dataid[g]
                v = np.array(M.mesh_vert[M.mesh_vertadr[a]:M.mesh_vertadr[a] + M.mesh_vertnum[a]], float)
            elif t == T.mjGEOM_BOX:
                v = np.array([[x, y, z] for x in (-sz[0], sz[0]) for y in (-sz[1], sz[1]) for z in (-sz[2], sz[2])])
            elif t == T.mjGEOM_SPHERE:
                v = ball * sz[0]
            elif t == T.mjGEOM_CAPSULE:
                v = np.vstack([ball * sz[0] + [0, 0, sz[1]], ball * sz[0] - [0, 0, sz[1]]])
            else:
                raise RuntimeError(f"no section rule for collision shape type {t}")
            f = ConvexHull(v).simplices
            e = np.unique(np.sort(np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [0, 2]]]), 1), axis=0)
            used = np.unique(e)
            out.append((g, body, v[used], np.searchsorted(used, e)))
        model._hu_shapes = out
    return model._hu_shapes


def jaw_section(model, q, d=PUSH_DIR, band_mm=TILE_TALL_MM + 3 - PUSH_Z_MM, grip_raw=None):
    """[(body, Nx2 points)]: the part of every shape that is at most band_mm above the fixed jaw tip (what can
    meet a standing tile), seen from above, in mm from the tip: front along d, lateral along the row (d turned
    +90 deg). 2026-12-16: shapes are cut at the band, edges included. Counting only vertices inside the band
    missed housings that cross it (H01: 8 mm reported toward H02, 36 mm true)."""
    import mujoco
    grip_raw = closed_grip_raw(model.arm) if grip_raw is None else grip_raw
    shapes, out = _section_shapes(model), []
    dd = np.r_[np.asarray(d, float), 0.0]
    axes = np.column_stack([dd, [-dd[1], dd[0], 0.0], [0.0, 0.0, 1.0]]) * 1000
    with model._lock:
        model._fk(np.asarray(q, float))
        D = model.d
        D.qpos[model.m.joint("gripper").qposadr[0]] = model.gripper_sign * (grip_raw - model.gripper_zero) / CPR
        mujoco.mj_kinematics(model.m, D)
        tip = D.xpos[model.gripper] + D.xmat[model.gripper].reshape(3, 3) @ JAW_TIP
        for g, body, v, e in shapes:
            w = (v @ D.geom_xmat[g].reshape(3, 3).T + D.geom_xpos[g] - tip) @ axes
            h = w[:, 2] - band_mm
            if h.min() > 0:
                continue
            pts = [w[h <= 0, :2]]
            x = h[e[:, 0]] * h[e[:, 1]] < 0
            if x.any():
                i, j = e[x, 0], e[x, 1]
                pts.append((w[i] + (w[j] - w[i]) * (h[i] / (h[i] - h[j]))[:, None])[:, :2])
            out.append((body, np.vstack(pts)))
    return out


def jaw_footprint(model, q, d=PUSH_DIR, band_mm=TILE_TALL_MM + 3 - PUSH_Z_MM, grip_raw=None):
    """(front, lateral min, lateral max) in mm of jaw_section, relative to the fixed jaw tip."""
    p = np.vstack([np.zeros((1, 2))] + [x for _, x in jaw_section(model, q, d, band_mm, grip_raw)])
    return float(p[:, 0].max()), float(p[:, 1].min()), float(p[:, 1].max())


def jaw_front_mm(model, q, d=PUSH_DIR):
    return jaw_footprint(model, q, d)[0]



ROLL_SAMPLES = 25         # wrist rolls sampled across the reviewed range for the 'free' jaw choice
FRONT_WEIGHT = 1.0        # plan score: jaw reach toward the tile (mm) ...
TILT_WEIGHT = 0.3         # ... plus this times the finger tilt (deg) ...
SLACK_WEIGHT = 4.0        # ... minus this times the room to the closest limit (mm, at most 3); lowest wins
TILE_HALF_MM = 11.0


def roll_options(model, q, jaw):
    """Wrist rolls to try: jaws closing along the push ('x'), along the row ('y'), or ('free') both of those,
    the current roll and ROLL_SAMPLES rolls across the reviewed range."""
    out = []
    if jaw in ("x", "free"):
        out.append(model.roll_for_yaw(q, 90.0)[0])
    if jaw in ("y", "free"):
        out.append(model.roll_for_yaw(q, 0.0)[0])
    if jaw == "free":
        out.append(float(q[4]))
        lo, hi = model.limits()[4]
        out += list(np.linspace(lo, hi, ROLL_SAMPLES))
    return out


NEIGHBOUR_KEEP_MM = 2.0   # the gripper stays this far from the near edge of the nearest standing tile (nominal slot)
GRAZE_IN_MM, GRAZE_OUT_MM = 2.0, 3.0   # no finger side between 2 mm inside and 3 mm outside the pushed tile's edge:
                          # 2026-12-16 the fixed finger slid down H02's side while the moving one pushed its face
CONTACT_OFF_MM = 6.0      # the pushing finger meets the face this close to its middle (else the tile twists)
PUSH_FACE_TOP_MM = TILE_TALL_MM - 3   # the pushing finger reaches below this height (2026-12-16: at a 25 mm push
                                      # the moving jaw of an H02 plan hung at 29.6 mm and slid over the top)
FOOT_SAMPLES = (0.0, 0.25, 0.5, 0.75, 1.0)   # poses checked along the low push (the wrist leans more as it goes)
LYING_KEEP_MM = 2.0       # what reaches over the lying tiles at the end of a push stays this far above them
PITCH_MM = 23.0
OPEN_ROOM = (200.0, 200.0)
# 2026-12-20, operator: "h07 always fail when left arm hubot try to push it down during dual arm hu movement". H07 is the
# left arm's last slot and the only one with both neighbours already down (H06 by the right arm, H08 just before).
# With nothing standing best_shift took the gripper nearly centred (bias -3.5 mm, the other finger) instead of the
# +18.5 to +20.5 mm of every other slot. Real runs: at -3.5 H07 stayed standing or leaning in 5 of 6 (12-17 22:24, 12-18
# 18:00, 12-19 20:18, 22:02, 22:43, 23:39; it fell at 12-18 18:31), at +18.5 it fell (12-17 17:46, H06 still standing).
# So a push with no standing neighbour is planned as if the neighbour the arm sweeps toward still stood (SWEEP_NEAR_MM,
# what a standing neighbour gives), and only when that can not be planned with the room really open.
SWEEP_ROOM = True
SWEEP_NEAR_MM = 10.0      # PITCH_MM - TILE_HALF_MM - NEIGHBOUR_KEEP_MM (measured rows gave 9.2 to 9.9)


def sweep_near(room, toward):
    """The room to plan first when no neighbour stands (SWEEP_ROOM): as if the next slot toward which the arm sweeps
    (toward -1 / +1, lower / higher numbers) still stood. None: plan with room as it is."""
    if not SWEEP_ROOM or not toward or tuple(room) != OPEN_ROOM:
        return None
    return (SWEEP_NEAR_MM, OPEN_ROOM[1]) if toward < 0 else (OPEN_ROOM[0], SWEEP_NEAR_MM)


def room_mm(k, standing, row=None):
    """(toward lower numbers, toward higher numbers): how far from slot k's centre along the row the gripper may
    reach before it is NEIGHBOUR_KEEP_MM from the nearest standing hand tile. row: hand_row.HandRow, where the
    tiles were measured (2026-12-16: tiles pushed together stand 22.3 mm apart, not 23)."""
    n = slot_no(k)
    gap = (lambda m: abs(m - n) * PITCH_MM) if row is None else (lambda m: row.apart(n, m))
    lo = [gap(slot_no(s)) for s in standing if slot_no(s) < n]
    hi = [gap(slot_no(s)) for s in standing if slot_no(s) > n]
    far = lambda g: OPEN_ROOM[0] if not g else round(min(g) - TILE_HALF_MM - NEIGHBOUR_KEEP_MM, 1)
    return far(lo), far(hi)


def _fingers(section):
    """[(lateral lo, hi, points)] merged per body: the side faces each finger really has."""
    out = []
    for body in SECTION_BODIES:
        parts = sorted(((float(p[:, 1].min()), float(p[:, 1].max()), p) for b, p in section if b == body),
                       key=lambda t: t[0])
        run = None
        for lo, hi, p in parts:
            if run is not None and lo <= run[1] + 0.5:
                run = (run[0], max(run[1], hi), np.vstack([run[2], p]))
            else:
                if run is not None:
                    out.append(run)
                run = (lo, hi, p)
        if run is not None:
            out.append(run)
    return [(lo, hi, _outline(p)) for lo, hi, p in out]


def _outline(points):
    """Corner points of the convex hull, in order."""
    from scipy.spatial import ConvexHull, QhullError
    try:
        return points[ConvexHull(points).vertices]
    except QhullError:
        return points


def _front_within(h, lo, hi):
    """Largest front of the convex outline h over the lateral range lo..hi, or None outside it."""
    if hi < h[:, 1].min() or lo > h[:, 1].max():
        return None
    a, b = h, np.roll(h, -1, axis=0)
    best = [float(v) for v in h[(h[:, 1] >= lo) & (h[:, 1] <= hi), 0]]
    for edge in (lo, hi):
        x = (a[:, 1] - edge) * (b[:, 1] - edge) < 0
        if x.any():
            t = (edge - a[x, 1]) / (b[x, 1] - a[x, 1])
            best.append(float((a[x, 0] + t * (b[x, 0] - a[x, 0])).max()))
    return max(best) if best else None


def placement(sections, room, shift, low=None):
    """Judge a push whose fixed tip runs `shift` mm (along the row) from the tile centre: (slack, contact) or a
    reason string. slack: how far the closest limit is (mm); contact: where the pushing finger meets the face.
    low: the same poses' sections below PUSH_FACE_TOP_MM, where a finger really pushes the face (default: sections)."""
    slack, contact = 50.0, 0.0
    for n, fingers in enumerate(sections):
        pushing = None
        for lo, hi, pts in fingers:
            lo, hi = lo + shift, hi + shift
            slack = min(slack, lo + room[0], room[1] - hi)
            if slack < 0:
                return f"the gripper would reach {-slack:.0f} mm too far toward a standing tile"
            # a side facing the tile: the low side of a finger at its high edge, or the other way round
            for side_at in (lo, -hi):
                past = side_at - TILE_HALF_MM
                if -GRAZE_IN_MM < past < GRAZE_OUT_MM:
                    return "a finger would slide along the side of the tile"
                slack = min(slack, past - GRAZE_OUT_MM if past >= GRAZE_OUT_MM else -GRAZE_IN_MM - past)
        for lo, hi, pts in (fingers if low is None else low[n]):
            lo, hi = lo + shift, hi + shift
            f = _front_within(pts, -TILE_HALF_MM - shift, TILE_HALF_MM - shift)
            if f is not None and (pushing is None or f > pushing[0]):
                pushing = (f, (max(lo, -TILE_HALF_MM) + min(hi, TILE_HALF_MM)) / 2)
        if pushing is None:
            return "no finger in front of the tile"
        if abs(pushing[1]) > CONTACT_OFF_MM:
            return f"the push would land {abs(pushing[1]):.0f} mm from the middle of the tile"
        contact = max(contact, abs(pushing[1]))
    return slack, contact


def best_shift(sections, room, low=None):
    """(shift, slack, contact) with the best placement, ValueError with the commonest reason if none works."""
    best, why = None, {}
    for shift in np.arange(-30.0, 30.01, 0.5):
        r = placement(sections, room, shift, low)
        if isinstance(r, str):
            why[r.split(" mm")[0].rstrip("0123456789 ") or r] = r
            continue
        score = 2.0 * min(r[0], 3.0) - 0.5 * r[1] - 0.02 * abs(shift)
        if best is None or score > best[0]:
            best = (score, float(shift), *r)
    if best is None:
        raise ValueError("no sideways position fits: " + "; ".join(list(why.values())[:3]))
    return best[1:]


def _push_joints(model, xy_mm, front, roll, seed, shift):
    """IK along the four push points; ValueError if one is out of reach, too tilted or outside the reviewed range."""
    qs, raws, tilts = [], [], []
    q = np.asarray(seed, float)
    for p in push_points(xy_mm, front_mm=front, bias_mm=shift):
        q, err, tilt = model.ik(p / 1000, roll, q)
        if err * 1000 > IK_TOL_MM:
            raise ValueError(f"cannot reach {np.round(p).tolist()} mm (IK error {err * 1000:.0f} mm)")
        if tilt > MAX_TILT_DEG:
            raise ValueError(f"fingers {tilt:.0f} deg from vertical at {np.round(p).tolist()} mm")
        raws.append(model.raw(q))
        qs.append(q)
        tilts.append(tilt)
    return qs, raws, tilts


def _ik_near(model, p_mm, roll, q):
    """The joints next to q that put the tip at p_mm (one start of model.ik instead of three)."""
    from scipy.optimize import least_squares
    lim, full, goal = model.limits()[:4], lambda x: np.r_[x, roll], np.asarray(p_mm, float) / 1000
    res = lambda x: np.r_[(model.tip(full(x)) - goal) * 100, (model.finger_dir(full(x)) - [0, 0, -1]) * 0.3]
    x0 = np.clip(np.asarray(q, float)[:4], lim[:, 0] + 1e-3, lim[:, 1] - 1e-3)
    return full(least_squares(res, x0, bounds=(lim[:, 0], lim[:, 1])).x)


def _first_pose(model, xy_mm, roll, seed):
    """(q, gripper section) with the tip in front of the slot, or the reason it is out of reach. Remembered per
    model: it does not depend on the neighbours, and one plan asks for it for every room."""
    memo = model.__dict__.setdefault("_hu_first", {})
    key = (tuple(np.round(xy_mm, 3)), round(float(roll), 6), tuple(np.round(np.asarray(seed, float), 5)))
    if key not in memo:
        if len(memo) > 20000:
            memo.clear()
        start = push_points(xy_mm)[1]
        q0, err, _ = model.ik(start / 1000, roll, np.asarray(seed, float))
        memo[key] = (f"cannot reach {np.round(start).tolist()} mm (IK error {err * 1000:.0f} mm)"
                     if err * 1000 > IK_TOL_MM else (q0, _fingers(jaw_section(model, q0)), _low_fingers(model, q0)))
    return memo[key]


def _low_fingers(model, q):
    """_fingers of the parts below PUSH_FACE_TOP_MM, or [] when none reaches that low."""
    return _fingers(jaw_section(model, q, band_mm=PUSH_FACE_TOP_MM - PUSH_Z_MM))


def lying_cols(k, standing, hand, row=None):
    """Where (mm along the row from slot k) the hand's other tiles already lie, as far as a gripper can reach."""
    n = slot_no(k)
    at = (lambda m: (m - n) * PITCH_MM) if row is None else (lambda m: round(row.y(m) - row.y(n), 1))
    return tuple(sorted(at(slot_no(s)) for s in set(hand) - set(standing) - {k} if abs(slot_no(s) - n) <= 4))


def same_around(plan, around, tol_mm=0.3):
    """True when a plan was made for these neighbours (room and lying tiles within tol_mm)."""
    for what, v in around.items():
        old = tuple(plan.get(what, ()))
        if len(old) != len(v) or any(abs(a - b) > tol_mm for a, b in zip(old, v)):
            return False
    return True


def over_lying_mm(model, q, tip_x_mm, slot_x_mm, shift, lying, d=PUSH_DIR):
    """How far (mm, > 0 is a hit) the gripper's parts below the top of a lying tile reach into the tiles that lie
    in front of the row at the end of a push (tip at tip_x_mm, `shift` mm along the row). 2026-12-16: the right
    moving jaw hung low enough to press on H10 at H11. The tile just pushed counts too, without the extra height."""
    strip, worst = slot_x_mm + LAND_MM - TILE_TALL_MM / 2 - 1.0, -200.0
    for keep, cols in ((LYING_KEEP_MM, lying), (0.0, (0.0,))):
        if not cols:
            continue
        for _, p in jaw_section(model, q, d, band_mm=TILE_THICK_MM + keep - PUSH_Z_MM):
            h = _outline(p)
            for c in cols:
                f = _front_within(h, c - TILE_HALF_MM - keep - shift, c + TILE_HALF_MM + keep - shift)
                if f is not None:
                    worst = max(worst, f + tip_x_mm - strip)
    return worst


def _score(front, tilt, slack, contact):
    return FRONT_WEIGHT * front + TILT_WEIGHT * tilt - SLACK_WEIGHT * min(slack, 3.0) + contact


FULL_PLANS = 4            # wrist rolls planned completely, most promising first; the best of these wins


def plan_slot(model, xy_mm, seed, jaw="free", rolls=None, avoid=None, room=OPEN_ROOM, lying=()):
    """Joint plan for one push, at the sideways position where the pushing finger meets the face near its middle,
    no finger slides along the tile's side and nothing comes near a tile still standing (room, from room_mm)
    or low over one already down (lying, from lying_cols).
    Everything is measured on the true gripper cross section at FOOT_SAMPLES poses of the real, shifted push
    (2026-12-16). Among the wrist rolls the least reach toward the tile plus tilt wins, with a bonus for slack.
    Returns dict(q=[4 q], raw=[4 raw], roll, tilt_deg, front_mm, bias_mm, slack_mm, contact_mm, width_mm, room)."""
    last, clash, best, good, cands = "no wrist roll to try", None, None, 0, []
    for roll in (roll_options(model, seed, jaw) if rolls is None else rolls):
        first = _first_pose(model, xy_mm, roll, seed)
        if isinstance(first, str):
            last = first
            continue
        try:
            _, slack, contact = best_shift([first[1]], room, [first[2]])
        except ValueError as exc:
            last = str(exc)
            continue
        tilt = np.degrees(np.arccos(np.clip(-model.finger_dir(first[0])[2], -1, 1)))
        front = max(0.0, *(float(p[:, 0].max()) for _, _, p in first[1]))
        cands.append((_score(front, tilt, slack, contact), float(roll), first[1], first[2]))
    for _, roll, section, low in sorted(cands, key=lambda c: c[0]):
        if good >= FULL_PLANS:
            break
        try:
            sections, lows = [section], [low]
            for _ in range(4):
                shift, slack, contact = best_shift(sections, room, lows)
                front = max(0.0, *(float(p[:, 0].max()) for _, _, p in sections[0]))
                qs, raws, tilts = _push_joints(model, xy_mm, front, roll, seed, shift)
                pts, qq, sections, lows, mids = push_points(xy_mm, front_mm=front, bias_mm=shift), qs[1], [], [], []
                for t in FOOT_SAMPLES:
                    qq = _ik_near(model, pts[1] + (pts[2] - pts[1]) * t, roll, qq)
                    mids.append(qq)
                    sections.append(_fingers(jaw_section(model, qq)))
                    lows.append(_low_fingers(model, qq))
                if np.abs(mids[-1] - qs[2]).max() > 0.05:
                    raise ValueError("the arm would change its posture during the push")
                r = placement(sections, room, shift, lows)
                grown = max(float(p[:, 0].max()) for _, _, p in sections[0]) - front
                if not isinstance(r, str) and grown <= 1.0:
                    slack, contact = r
                    break
            else:
                raise ValueError(r if isinstance(r, str) else "the jaw reach does not settle")
            hit = over_lying_mm(model, qs[2], pts[2][0], xy_mm[0], shift, lying)
            if hit > 0:
                raise ValueError(f"a low part of the gripper would reach {hit:.0f} mm into the tiles already down")
            if avoid is not None:
                try:
                    avoid.check([qs[0]], extra_mm=PREVIEW_EXTRA_MM)
                    path = [qs[0], *mids, qs[3]]
                    for qa, qb in zip(path, path[1:]):
                        avoid.check_path(qa, qb, extra_mm=PREVIEW_EXTRA_MM)
                except ValueError as exc:
                    clash = f"every wrist roll that fits the tile brings the arm too near the other arm ({exc})"
                    raise
            lo = min(f[0] for s in sections for f in s)
            hi = max(f[1] for s in sections for f in s)
            plan = dict(q=qs, raw=raws, roll=float(roll), tilt_deg=round(max(tilts), 1), front_mm=round(front, 1),
                        bias_mm=shift, slack_mm=round(slack, 1), contact_mm=round(contact, 1),
                        width_mm=round(hi - lo, 1), room=tuple(room), lying=tuple(lying))
            plan["score"] = _score(front, plan["tilt_deg"], slack, contact)
            good += 1
            if best is None or plan["score"] < best["score"]:
                best = plan
        except ValueError as exc:
            last = str(exc)
    if best is None:
        raise ValueError(clash or last)
    return best


def reach(model, slots, seed, jaw="free", margin_mm=REACH_MARGIN_MM, avoid=None):
    """{slot: dict(ok, robust, tilt_deg, why)} for one arm (belief model, no camera), as if no neighbour stood:
    check_sequence then finds an order in which each push fits between the tiles that do."""
    out = {}
    for k in slots:
        xy = slot_xy(k)
        try:
            p = plan_slot(model, xy, seed, jaw, avoid=avoid)
        except ValueError as exc:
            out[k] = dict(ok=False, robust=False, tilt_deg=None, why=str(exc))
            continue
        bad = []
        for dx, dy in ((margin_mm, 0), (-margin_mm, 0), (0, margin_mm), (0, -margin_mm)):
            try:
                plan_slot(model, xy + [dx, dy], seed, jaw, rolls=[p["roll"]], avoid=avoid)
            except ValueError as exc:
                bad.append(f"{dx:+.0f},{dy:+.0f} mm: {exc}")
        out[k] = dict(ok=True, robust=not bad, tilt_deg=p["tilt_deg"], front_mm=p["front_mm"], width_mm=p["width_mm"],
                      roll=round(p["roll"], 3), why="; ".join(bad))
    return out


def allocate(reach_by_arm, slots=HAND_SLOTS):
    """Split the hand: left arm from the +y end (H17) inward, right arm from the -y end (H03) inward.

    A slot only one arm reaches robustly goes to that arm; a slot both reach is shared so both arms get about
    the same number; a slot reached only without margin goes to the better arm, marked marginal; a slot no arm
    reaches goes to the helper (proactive prompt). Returns dict(left=[...], right=[...], helper=[...],
    marginal=[...], reasons={slot: text})."""
    slots = sorted(slots, key=lambda k: slot_xy(k)[1])          # -y (right arm side) first
    rob = {a: {k for k in slots if reach_by_arm.get(a, {}).get(k, {}).get("robust")} for a in ("left", "right")}
    nom = {a: {k for k in slots if reach_by_arm.get(a, {}).get(k, {}).get("ok")} for a in ("left", "right")}
    left, right, helper, marginal, reasons = [], [], [], [], {}
    both = [k for k in slots if k in rob["left"] and k in rob["right"]]
    only_l = [k for k in slots if k in rob["left"] and k not in rob["right"]]
    only_r = [k for k in slots if k in rob["right"] and k not in rob["left"]]
    # Shared slots: the -y part to the right arm, the +y part to the left arm, balancing the totals.
    n_r = max(0, min(len(both), (len(only_l) + len(both) - len(only_r) + 1) // 2))
    right += only_r + both[:n_r]
    left += only_l + both[n_r:]
    for k in slots:
        if k in left or k in right:
            continue
        cand = [a for a in ("left", "right") if k in nom[a]]
        if cand:
            a = min(cand, key=lambda a: reach_by_arm[a][k]["tilt_deg"])
            (left if a == "left" else right).append(k)
            marginal.append(k)
            reasons[k] = f"{a} arm reaches it only without the {REACH_MARGIN_MM:.0f} mm margin: " + \
                reach_by_arm[a][k]["why"]
        else:
            helper.append(k)
            reasons[k] = "; ".join(f"{a}: {reach_by_arm.get(a, {}).get(k, {}).get('why', 'not checked')}"
                                   for a in ("left", "right"))
    left.sort(key=lambda k: -slot_xy(k)[1])     # left arm: outer end (H17) first
    right.sort(key=lambda k: slot_xy(k)[1])     # right arm: outer end (H03) first
    return dict(left=left, right=right, helper=helper, marginal=marginal, reasons=reasons)


def helper_message(plan):
    if not plan["helper"]:
        return ""
    one = len(plan["helper"]) == 1
    return ("Neither arm can push " + ", ".join(plan["helper"]) + " face up. If " + ("a tile stands there"
            if one else "tiles stand there") + ", please turn " + ("it" if one else "them")
            + " face up by hand BEFORE the arms start, lying just in front of the slot, so the neighbours have "
            "a free side.")


def verify_faces(detections, project, slots, min_conf=0.4):
    """Which pushed slots show a face up tile where it should have landed, from overhead YOLO detections.

    detections: [(class name, confidence, [x1, y1, x2, y2])] on the overhead RGB; project(xyz_mm) -> pixel.
    Returns {slot: dict(revealed, face, conf, pixel)}."""
    out = {}
    for k in slots:
        land = slot_xy(k) + PUSH_DIR * LAND_MM
        px = np.asarray(project([land[0], land[1], TILE_THICK_MM]), float).reshape(2)
        best = None
        for name, conf, box in detections:
            if conf < min_conf:
                continue
            c = np.array([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2])
            d = float(np.linalg.norm(c - px))
            if d <= YOLO_MATCH_PX and (best is None or d < best[0]):
                best = (d, name, conf)
        out[k] = dict(revealed=best is not None, face=None if best is None else best[1],
                      conf=None if best is None else round(float(best[2]), 2), pixel=px.round(1).tolist())
    return out


STEP_MM = 15.0            # lowering and pushing go in contact checked steps this long (like grasp descend_to)


def slot_no(k):
    return int(k[1:])


def push_order(slots, standing):
    """Order an arm's slots so every push has a free side where possible, and say which side is free.

    2026-12-15 (sim, tiles jittered 3 mm / 4 deg as if placed by hand): centred jaws caught a standing
    neighbour's edge across the 1 mm gaps. A neighbour that is already down (or an empty cell) is harmless:
    a lying tile is 14 mm tall and the jaw tips push at 20 mm. So each push starts next to a free cell,
    sweeping on along the row. Returns [(slot, side)], side +1 / -1 = the higher / lower numbered neighbour
    is free (only that one), 2 = both free, 0 = neither (pushed centred, logged)."""
    standing = set(standing)
    remaining = list(slots)
    out, last = [], None

    def side(k):
        return free_side(k, standing)

    while remaining:
        free = [k for k in remaining if side(k) != 0]
        nxt = [k for k in free if last is not None and abs(slot_no(k) - slot_no(last)) == 1]
        k = (nxt or free or remaining)[0]
        out.append((k, side(k)))
        remaining.remove(k)
        standing.discard(k)
        last = k
    return out


def free_side(k, standing):
    """Which neighbour of slot k is not standing: +1 / -1 the higher / lower numbered one, 2 both, 0 neither."""
    lo, hi = f"H{slot_no(k) - 1:02}" not in standing, f"H{slot_no(k) + 1:02}" not in standing
    return 2 if lo and hi else 1 if hi else -1 if lo else 0


def tip_line(a, b):
    """[(point mm, "(i/n)")] along a straight tip line a -> b in pieces of at most STEP_MM, without a."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    n = max(1, int(np.ceil(np.linalg.norm(b - a) / STEP_MM)))
    return [(a + (b - a) * i / n, f"({i}/{n})") for i in range(1, n + 1)]


VIEW_RADIUS = 2.0          # image points further than this from the lens axis are drawn at it (picture corners: 1.6)


def image_points(model, q, pts_mm):
    """Wrist image points of table points, finite and outside the picture when they are out of view, or None when
    one is beside or behind the camera. 2026-12-16: the lens formula grows with the 7th power away from the axis, so
    a tile at the far end of the row got corners at millions of pixels. Drawing that mask above H01 took 33 s and
    covered the whole picture, so the printed layout was refused too."""
    R, p = model.camera(q)
    cam = (np.asarray(pts_mm, float).reshape(-1, 3) / 1000 - p) @ R
    if cam[:, 2].min() <= 0.01:
        return None
    n = cam[:, :2] / cam[:, 2:]
    n *= np.minimum(1.0, VIEW_RADIUS / np.maximum(np.linalg.norm(n, axis=1), 1e-9))[:, None]
    return cv2.projectPoints(np.c_[n, np.ones(len(n))], np.zeros(3), np.zeros(3), model.K, model.dist)[0].reshape(-1, 2)


class PlanError(gt.Halt):
    """A push could not be planned (nothing moved for it): the slot is skipped and the operator told."""


class EmptySlot(PlanError):
    """The wrist camera sees the printed cell and no tile standing on it (2026-12-16: H17 was empty)."""


class WeakLineUp(ValueError):
    """A first line up whose one self consistent answer did not win by FIRST_MARGIN_MM. Carries that answer."""

    def __init__(self, text, model_xy, info):
        super().__init__(text)
        self.model_xy, self.info = model_xy, info


class HuPush(gt.Grasp):
    """One arm pushes its share of the hand face up. args: arm, slots (in order), dry_run (visit and register
    above each slot, never lower), auto, jaw ('free', 'x' or 'y'), hand (all standing hand slots, for masking)."""

    def __init__(self, args, model, view, feeds):
        args.selected = None
        args.place_mm = None
        super().__init__(args, model, view, feeds)
        old = self.out
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        self.out = gt.runs_dir() / f"{stamp}-hu-{self.arm}{'-dry' if args.dry_run else ''}"
        self.out.mkdir(parents=True, exist_ok=True)
        try:
            old.rmdir()
        except OSError:
            pass
        self.hand = list(getattr(args, "hand", None) or args.slots)
        self.down = set(getattr(args, "down", None) or [])      # hand slots the other arm already laid down
        planned = getattr(args, "order", None)      # plan_report's checked order (check_sequence), else push_order
        standing = set(k for k in self.hand if k not in self.down)
        if planned:
            self.order = []
            for k in planned:
                self.order.append((k, free_side(k, standing)))
                standing.discard(k)
        else:
            self.order = push_order(list(args.slots), standing)
        self.slots = [k for k, _ in self.order]
        self.side = dict(self.order)
        self.jaw = getattr(args, "jaw", "free")
        self.pushed = []          # slots pushed (the arm went through the push without a stop)
        self.skipped = {}         # slot -> why it could not be planned (operator turns it by hand)
        self.on_slot = None       # optional callable(slot) before each slot (job progress lines)
        self.registration = {}    # slot -> place_check info or reuse note
        self.shift = None         # table minus model, mm, from the last accepted registration
        self.reg_age = 0
        self.completed = False
        self.mode = "hu-dry" if args.dry_run else "hu"
        self.dry_down = set()     # slots a dry run has passed (assumed down for the next ones)
        self.avoid = None         # OtherArm: clearance to the other arm at rest (set by the website / the demo)
        self.own_process = False  # plan the pushes in a process of their own (hu_plan_worker); the dashboard needs it
        self.planner = None
        self.other_place = "folded at rest"   # gate text; "parked (base turned away)" when it is
        from scripts.hand_row import HandRow
        self.row = HandRow({slot_no(k): float(slot_xy(k)[1]) for k in ALL_HAND_SLOTS})   # measured tile places
        self.empty = []           # slots the wrist camera saw empty (nothing to push)
        self.frame = None         # last wrist picture used for a registration
        self.trim = {j: 0.0 for j in TRIM_JOINTS}   # raw counts added to the planned goals (sag)
        self.pan_lead = 0
        self.pan_goal = None

    # Motion helpers -----------------------------------------------------------
    def go_above(self, p_mm, roll, what, near_ok=False):
        """To a point above the row: straight, or when that path fails a check, with the wrist turned before or
        after the move, or turned ABOVE_OUT_MM further over the row, where a push ends too (2026-12-16: in a dry
        run the turn from H02 to H01 passes 14 mm from the parked right arm). Every part is checked before the
        first one moves."""
        goal, here, old = np.asarray(p_mm, float), self.tip_mm(), float(self.q[4])
        out = np.r_[PUSH_DIR * ABOVE_OUT_MM, 0.0]
        first = None
        for route in ([(goal, roll)], [(here, roll), (goal, roll)], [(goal, old), (goal, roll)],
                      [(here + out, old), (here + out, roll), (goal + out, roll), (goal, roll)]):
            q, extra = self.q, PREVIEW_EXTRA_MM if len(route) > 1 else 0.0
            try:
                for p, r in route:
                    _, raw = self.solve_tip(q, p, r, what, TRAVEL_LOW_MM, extra)
                    q = self.model.q(raw)
            except PlanError as exc:
                first = first or exc
                continue
            for n, (p, r) in enumerate(route, 1):
                done = self.go_tip(p, r, what if len(route) == 1 else f"{what} ({n}/{len(route)})",
                                   low_ok_mm=TRAVEL_LOW_MM, near_ok=near_ok if n == len(route) else False)
            return done
        raise first

    def solve_tip(self, qa, p_mm, roll, what, low_ok_mm=None, extra_mm=0.0):
        """(q, raw) that takes the jaw tip from joints qa to p_mm, with every check; PlanError if one fails."""
        q, err, tilt = self.model.ik(np.asarray(p_mm, float) / 1000, roll, qa)
        if err * 1000 > IK_TOL_MM:
            raise PlanError(f"{what}: cannot reach {np.round(p_mm).tolist()} mm (IK error {err * 1000:.0f} mm)")
        if tilt > MAX_TILT_DEG:
            raise PlanError(f"{what}: fingers would be {tilt:.0f} deg from vertical")
        try:
            raw = self.model.raw(q, margin=RUN_MARGIN)
        except ValueError as exc:
            raise PlanError(f"{what}: {exc}") from exc
        low = low_ok_mm if low_ok_mm is not None else min(p_mm[2], self.model.tip(qa)[2] * 1000)
        start = self.model.tip(qa)[2] * 1000
        if start < low:
            # the arm sags under its goal (2026-12-16: 15 mm at a 20 mm goal stopped the first real push). Leaving
            # from where it hangs is fine, as long as the path goes no lower than that.
            if start < low - SAG_ALLOW_MM:
                raise PlanError(f"{what}: the jaw tips hang at {start:.0f} mm, {low - start:.0f} mm under the plan")
            low = start
        try:
            self.check_path(qa, q, low_ok_mm=low)
        except gt.Halt as exc:
            raise PlanError(f"{what}: {exc}") from exc
        if self.avoid is not None:
            try:
                self.avoid.check_path(qa, q, extra_mm=extra_mm)
            except ValueError as exc:
                raise PlanError(f"{what}: {exc}") from exc
        return q, raw

    def preview_push(self, k, pm, roll, low):
        """Solve and check every lowering, push and rising step from where the arm is now, before any of them
        moves (2026-12-16): a step that fails here is a skip with the jaws still above the tiles."""
        q = np.asarray(self.q, float)
        a = self.tip_mm()
        for b, what in ((pm[1], f"lower beside {k}"), (pm[2], f"push {k}"), (pm[3], f"up from {k}")):
            for p, part in tip_line(a, b):
                _, raw = self.solve_tip(q, p, roll, f"{what} {part}", low, PREVIEW_EXTRA_MM)
                q = self.model.q(raw)       # the next step starts from the rounded servo goal
            a = b

    def go_tip(self, p_mm, roll, what, *, slow=False, contact=False, low_ok_mm=None, near_ok=False):
        _, raw = self.solve_tip(self.q, p_mm, roll, what, low_ok_mm)
        kw = {}
        g = self.client.hello["grasp"]
        if slow:
            kw["speed"] = g["descend_speed_raw_per_s"]
        if contact:
            kw["contact"] = {"joints": gt.CONTACT_JOINTS, "delta": g["contact_lag_delta_raw"]}
        return self.move_trimmed(raw, what, near_ok=near_ok, **kw)

    def trimmed(self, raw):
        """The goal sent for the planned raw: plus the trim on the joints that sag, and the base a little past the
        plan in the direction it turns. Never outside the reviewed ranges (less the usual margin)."""
        out = {j: int(raw[j]) for j in ARM}
        for j, t in self.trim.items():
            out[j] += int(round(t))
        if self.pan_goal is not None and abs(raw["shoulder_pan"] - self.pan_goal) >= 2:
            self.pan_lead = int(np.sign(raw["shoulder_pan"] - self.pan_goal)) * PAN_LEAD_RAW
        out["shoulder_pan"] += self.pan_lead
        ranges = self.client.hello["ranges"]
        for j in ARM:
            lo, hi = ranges[j][0] + RANGE_MARGIN, ranges[j][1] - RANGE_MARGIN
            out[j] = int(np.clip(out[j], min(lo, raw[j]), max(hi, raw[j])))
        return out

    def move_trimmed(self, raw, what, **kw):
        """move() to the trimmed goal, then learn the trim from where the joints stopped."""
        sent = self.trimmed(raw)
        r = self.move(sent, what, **kw)
        self.pan_goal = int(raw["shoulder_pan"])
        pos = r.get("pos") or {}
        if r.get("ok") and not r.get("contact") and all(j in pos for j in TRIM_JOINTS):
            for j in TRIM_JOINTS:
                self.trim[j] = float(np.clip(self.trim[j] + TRIM_GAIN * (raw[j] - pos[j]), -TRIM_MAX_RAW, TRIM_MAX_RAW))
            self.log({"hu_trim": {j: round(v, 1) for j, v in self.trim.items()}, "pan_lead": self.pan_lead,
                      "error": {j: int(raw[j]) - int(pos[j]) for j in ARM if j in pos}})
        return r

    def roll_here(self):
        """The wrist roll the arm has, kept inside the margin every goal needs. 2026-12-17 17:18: a push planned at that
        margin ended 2 counts past it, the rise was refused, and both arms stood there until the operator released one."""
        lo, hi = sorted(float(v) for v in self.model.limits()[4])
        i = ARM.index("wrist_roll")
        ends = [self.model.ranges["wrist_roll"][0] + RANGE_MARGIN + 2, self.model.ranges["wrist_roll"][1] - RANGE_MARGIN - 2]
        a, b = sorted((e - self.model.zero[i]) / (self.model.sign[i] * CPR) for e in ends)
        return float(np.clip(self.q[4], max(a, lo), min(b, hi)))

    def straight(self, qa, qb):
        """Fast hu: True when the arm may go straight between its rest and the row. 2026-12-17: hover_test lies over the
        middle of the table, so the left went from H17 to its rest over the place where the right arm works (it waited
        16 s there in the simulator), and that way takes 12.6 s instead of 4.6 s."""
        if not getattr(self, "fast_push", False) or self.avoid is None:
            return False
        tip, link = self.model.path_minima(qa, qb)
        if tip * 1000 < DIRECT_LOW_MM or link * 1000 < gt.MIN_LINK_PATH_MM:
            return False
        try:
            self.avoid.check_path(qa, qb, "direct")
        except ValueError:
            return False
        return True

    def go_home(self, why=""):
        """Grasp.go_home rises with grasp_tile.plan, which refuses fingers more than 30 deg from vertical; the
        push poses lean up to MAX_TILT_DEG, so rise with the push planner first (same roll), then the usual
        hover_test -> rest -> torque off."""
        self.say("Returning to rest" + (f" ({why})" if why else ""))
        tip = self.tip_mm()
        if tip[2] < ABOVE_Z_MM - 2:
            self.go_tip([tip[0], tip[1], ABOVE_Z_MM], self.roll_here(), "rise", low_ok_mm=tip[2] - 1)
        hover = self.poses["hover_test"]["raw"]

        def plain():
            self.move(hover, "move to hover_test")
            return self.move(self.rest, "move to rest")
        if getattr(self, "completed", False) and not getattr(self, "home_refused", False):
            # 2026-12-17: a normal end returns in one motion, a stop the plain way
            floor = min(gt.MIN_TIP_PATH_MM, ABOVE_Z_MM - 5) / 1000
            q_ht, q_rest = self.model.q(hover), self.model.q(self.rest)
            try:
                self.check_path(self.q, q_ht, low_ok_mm=floor * 1000)
                self.check_path(q_ht, q_rest)
                if self.avoid is not None:
                    self.avoid.check_path(self.q, q_ht, "home")
                    self.avoid.check_path(q_ht, q_rest, "home")
            except (ValueError, gt.Halt) as exc:   # the arm holds above the row: h is then the plain way as before
                self.home_refused = True
                raise gt.Halt(f"the way home: {exc}") from exc
            legs = [(hover, floor, None), (self.rest, gt.MIN_TIP_PATH_MM / 1000, 0)]
            if self.straight(self.q, q_rest):
                legs = [(self.rest, DIRECT_LOW_MM / 1000, 0)]
            self.log({"hu_home": "direct" if len(legs) == 1 else "over hover_test"})
            self.travel(legs, "return to rest", plain)
        else:
            plain()
        self.extended = False
        self.release()

    def hide_polygons(self, q, shift=None):
        """Image polygons of every standing hand tile (and those already pushed, lying in front) for the
        registration, in the model frame shifted by `shift` (default: the last registration)."""
        if shift is None:
            shift = self.shift
        sh = np.zeros(2) if shift is None else np.asarray(shift, float)
        m = MASK_MARGIN_MM
        polys = []
        for k in self.hand:
            if k in self.empty:
                continue
            c = np.array([slot_xy(k)[0], self.row.y(slot_no(k))]) - sh
            if k in self.pushed or k in self.down:
                c = c + PUSH_DIR * LAND_MM
                hx, hy, top = TILE_TALL_MM / 2 + m, 11 + m, TILE_THICK_MM + 2
            else:
                hx, hy, top = TILE_THICK_MM / 2 + m, 11 + m, TILE_TALL_MM + 3
            pts = [[c[0] + sx * hx, c[1] + sy * hy, z] for sx in (-1, 1) for sy in (-1, 1) for z in (0.0, top)]
            px = image_points(self.model, q, pts)
            if px is None:
                continue
            polys.append(cv2.convexHull(np.round(px).astype(np.int32)).reshape(-1, 2))
        return polys

    def register_slot(self, slot):
        """Model frame xy (mm) of the slot from the printed layout in the wrist view."""
        from scripts.layout_register import place_check
        frame = self.frame = self.wrist_frame(f"{slot}_register")
        xy = slot_xy(slot)
        kw = dict(prior_mm=self.shift) if self.shift is not None else dict(window_mm=FIRST_WINDOW_MM)
        try:
            if self.shift is None:
                model_xy, info = self.first_registration(frame, xy)
            else:
                model_xy, info = place_check(self.model, frame, self.q, xy, hide_px=self.hide_polygons(self.q), **kw)
        except ValueError as exc:
            self.log({"hu_register_refused": dict(slot=slot, reason=str(exc))})
            self.slot_view = dict(ok=False, slot=slot, text=str(exc))
            if self.shift is not None and self.reg_age < REG_REUSE_MAX:
                self.reg_age += 1
                self.registration[slot] = dict(reused=True, reason=str(exc), shift_mm=list(self.shift))
                self.say(f"{slot}: printed layout not clear ({exc}); using the previous slot's correction")
                return xy - np.asarray(self.shift, float)
            rem = self.remembered_shift(slot) if self.shift is None else None
            if rem is None:
                raise hovering(gt.Halt(f"{slot}: wrist camera could not line up the printed layout: {exc}")) from exc
            shift, pts = rem
            n = len(pts)

            def seen_before(sh):
                return sh is not None and float(np.min(np.hypot(*(pts - np.asarray(sh, float)).T))) <= HU_AGREE_MM

            weak = exc if isinstance(exc, WeakLineUp) else None
            rival = weak and weak.info.get("rival")
            if weak and seen_before(weak.info["shift_mm"]) and not seen_before(rival[2:4] if rival else None):
                # measured now, it is a correction this arm really showed nearby, and the runner up is not one
                model_xy, info = weak.model_xy, dict(weak.info, accepted_by="agrees with earlier pushes",
                                                    remembered_mm=pts.round(2).tolist())
                self.say(f"{slot}: printed layout lined up weakly ({exc}), but this arm measured the same correction "
                         f"in its last {n} pushes nearby; using it")
            elif shift is not None:   # as a run reuses the previous slot's correction
                self.reg_age = REG_REUSE_MAX     # the slots after this one must line up on their own
                self.shift = [float(v) for v in shift]
                self.layout_shift = self.shift
                self.registration[slot] = dict(remembered=True, reason=str(exc), shift_mm=list(self.shift), remembered_n=n)
                self.log({"hu_register_remembered": dict(slot=slot, shift_mm=self.shift, n=n)})
                self.say(f"{slot}: printed layout not clear ({exc}); using this arm's correction from its last {n} "
                         "pushes nearby")
                return xy - np.asarray(self.shift, float)
            else:
                raise hovering(gt.Halt(f"{slot}: wrist camera could not line up the printed layout: {exc}. This arm's "
                                       f"last {n} corrections nearby disagree too much to use one")) from exc
        if info.get("accepted_by") != "agrees with earlier pushes":
            self.remember_shift(slot, info)
        self.reg_age = 0
        self.shift = (xy - model_xy).tolist()
        self.layout_shift = self.shift          # the website's wrist view draws the lined up layout (cyan)
        self.slot_view = dict(ok=True, slot=slot, shift_mm=info["shift_mm"], margin_mm=info["margin_mm"],
                              prior_mm=self.shift if kw.get("prior_mm") else None)
        self.registration[slot] = info
        self.log({"hu_register": dict(slot=slot, **info)})
        return model_xy

    def hu_prior_file(self):
        out = getattr(self, "out", None)
        return None if out is None else Path(out).parent / HU_PRIOR_FILE

    def remember_shift(self, slot, info):
        """Keep an accepted line up of a hand slot for the next runs of this arm (HU_PRIOR_FILE)."""
        f, key = self.hu_prior_file(), (getattr(self, "calibration", None) or {}).get("key")
        if f is None or key is None or not str(slot).startswith("H"):
            return
        try:
            d = json.loads(f.read_text()) if f.exists() else {}
            rows = d.setdefault(self.arm, [])
            rows.append(dict(calibration=key, slot=slot, shift_mm=[round(float(v), 2) for v in info["shift_mm"]],
                             margin_mm=info.get("margin_mm"), time=time.time(), run=str(self.out)))
            d[self.arm] = rows[-HU_PRIOR_KEEP:]
            f.write_text(json.dumps(d, indent=1) + "\n")
        except (OSError, ValueError, KeyError, TypeError) as exc:
            self.log({"hu_prior_not_saved": str(exc)})

    def remembered_shift(self, slot):
        """(median correction, the corrections) of this arm's last accepted line ups near slot. None: none of this
        calibration in the last HU_PRIOR_MAX_H hours. The median is None when they spread more than
        HU_PRIOR_SPREAD_MM around it (then only a weak line up that matches one of them is used)."""
        f, key = self.hu_prior_file(), (getattr(self, "calibration", None) or {}).get("key")
        if f is None or key is None or not str(slot).startswith("H"):
            return None
        try:
            rows = json.loads(f.read_text()).get(self.arm, []) if f.exists() else []
            rows = [r for r in rows if r.get("calibration") == key and time.time() - r["time"] <= HU_PRIOR_MAX_H * 3600]
            near = [r for r in rows if abs(slot_no(r["slot"]) - slot_no(slot)) <= HU_PRIOR_NEAR] or rows
        except (OSError, ValueError, KeyError, TypeError):
            return None
        near = near[-HU_PRIOR_USE:]
        if not near:
            return None
        pts = np.array([r["shift_mm"] for r in near], float)
        mid = np.median(pts, axis=0)
        if np.max(np.hypot(*(pts - mid).T)) > HU_PRIOR_SPREAD_MM:
            self.log({"hu_prior_spread": dict(slot=slot, shifts=pts.tolist())})
            mid = None
        return mid, pts

    def locate(self, k, physical):
        """(model frame xy to push at, row reading) for slot k. The printed layout gives the arm model's error; the
        tile edges in the same wrist picture check it against the tiles measured before and give the tile's own
        place along the row (hand_row). physical: hand slots where a tile may really stand. EmptySlot: none there."""
        from scripts import hand_row
        prev = None if self.shift is None else list(self.shift)
        try:
            xy_m = self.register_slot(k)
            failed = None
        except gt.Halt as exc:
            if prev is None or self.frame is None:
                raise
            failed, self.shift = exc, list(prev)
        n = slot_no(k)
        try:
            seen = hand_row.measure(self.model, self.frame, self.q, np.asarray(slot_xy(k)) - self.shift)
        except ValueError as exc:
            seen = None
            self.log({"hu_row_unseen": dict(slot=k, reason=str(exc))})
        ts = self.row.tile_shift(seen, None if prev is None else prev[1], self.shift[1])
        if failed is not None and (ts is None or ts[2] > 1.5):
            raise failed
        if ts is not None and ts[2] <= 1.5:
            sy, matched, worst = ts
            note = dict(row_shift_y=round(sy, 2), layout_shift_y=round(self.shift[1], 2), row_tiles=matched)
            self.registration.setdefault(k, {}).update(note)
            if failed is not None:
                self.say(f"{k}: printed layout not usable ({failed}); the {matched} tile(s) already measured give "
                         "the correction along the row")
            elif abs(sy - self.shift[1]) > ROW_AGREE_MM:
                self.say(f"{k}: the printed layout puts the row {sy - self.shift[1]:+.0f} mm from where the tiles "
                         "already measured are; using the tiles")
            self.shift = [self.shift[0], sy]
            self.layout_shift = self.shift
        r = self.row.read(n, seen, self.shift[1], {slot_no(s) for s in physical | {k}})
        self.log({"hu_row": dict(slot=k, shift_mm=[round(v, 2) for v in self.shift], **r)})
        self.slot_view = dict(getattr(self, "slot_view", None) or {}, row=r["how"], row_off_mm=r["off"])
        if r["how"] == "empty":
            raise EmptySlot(f"no tile stands at {k} (the wrist camera sees the printed cell empty)")
        return np.array([slot_xy(k)[0] - self.shift[0], r["y"] - self.shift[1]]), r

    def first_registration(self, frame, xy):
        """First registration of this arm, with no correction known yet.

        The tile masks must sit where the tiles really are, but where they are is what is being measured.
        Masks drawn at the uncorrected model position make the 'no correction' answer look better than it is
        (2026-12-15 simulation: right arm 11 mm off, margin 0.15 to 0.19 against the zero shift). So the best
        two candidates are each tried again with the masks drawn at that candidate. A candidate is
        self consistent when it still wins with its own masks. Exactly one candidate must be self consistent
        (the other one's own masks then argue against it too), and it must win by at least half the usual
        margin (FIRST_MARGIN_MM)."""
        from scripts.layout_register import SAME_ANSWER_MM, place_check
        _, info0 = place_check(self.model, frame, self.q, xy, hide_px=self.hide_polygons(self.q, np.zeros(2)),
                               window_mm=FIRST_WINDOW_MM, margin_min=-np.inf)
        cands = [info0["shift_mm"]] + ([info0["rival"][2:4]] if info0["rival"] else [])
        agree, why = [], []
        for c in cands:
            m_xy, inf = place_check(self.model, frame, self.q, xy, hide_px=self.hide_polygons(self.q, c),
                                    window_mm=FIRST_WINDOW_MM, margin_min=-np.inf)
            if np.hypot(inf["shift_mm"][0] - c[0], inf["shift_mm"][1] - c[1]) <= SAME_ANSWER_MM:
                agree.append((m_xy, dict(inf, candidates=[list(map(float, x)) for x in cands])))
            else:
                why.append(f"shift {c[0]:+.0f}, {c[1]:+.0f}: with its own masks the best is "
                           f"{inf['shift_mm'][0]:+.0f}, {inf['shift_mm'][1]:+.0f}")
        # 2026-12-19 16:50 (run 20261219-165013-hu-left): the two starting candidates were 6.1 mm apart and with
        # their own masks both settled 3.2 mm apart, (-5, +2) and (-6, +5). Closer than SAME_ANSWER_MM is one
        # correction (place_check counts it so too): keep the better line up. Its margin still counts against
        # the real rivals, which lay 19 mm away.
        agree.sort(key=lambda a: a[1].get("score_mm", 0.0))
        agree = [a for i, a in enumerate(agree)
                 if all(np.hypot(a[1]["shift_mm"][0] - b[1]["shift_mm"][0], a[1]["shift_mm"][1] - b[1]["shift_mm"][1])
                        > SAME_ANSWER_MM for b in agree[:i])]
        if len(agree) > 1:
            raise ValueError("two corrections both fit the printed layout: " +
                             " and ".join(f"{a[1]['shift_mm'][0]:+.0f}, {a[1]['shift_mm'][1]:+.0f}" for a in agree))
        if not agree:
            raise ValueError("no correction is consistent with the tile masks (" + "; ".join(why) + ")")
        m_xy, inf = agree[0]
        if inf["margin_mm"] < FIRST_MARGIN_MM:
            raise WeakLineUp(f"the printed layout lines up almost as well elsewhere (margin {inf['margin_mm']:.2f} mm, "
                             f"need {FIRST_MARGIN_MM:.2f}; best shift {inf['shift_mm'][0]:+.0f}, "
                             f"{inf['shift_mm'][1]:+.0f})", m_xy, inf)
        from scripts.layout_register import MAX_SHIFT_MM
        if np.hypot(*inf["shift_mm"]) > MAX_SHIFT_MM - 5:
            raise ValueError(f"the slot looks {np.hypot(*inf['shift_mm']):.0f} mm from where the arm model puts it "
                             f"(more than {MAX_SHIFT_MM - 5:.0f} mm is not trusted)")
        return m_xy, inf

    def sweep_toward(self):
        """-1 / +1: this arm sweeps toward lower / higher numbered slots (the left arm H17 to H07 is -1)."""
        slots = list(getattr(self, "slots", None) or ())
        if len(slots) > 1:
            return -1 if slot_no(slots[-1]) < slot_no(slots[0]) else 1
        return -1 if getattr(self, "arm", None) == "left" else 1

    def plan_push(self, xy_mm, seed, **around):
        """plan_slot for this arm, in the planning process when there is one. ValueError: it can not be planned.
        With no neighbour standing (room OPEN_ROOM) it first plans as if the next slot of the sweep still stood
        (SWEEP_ROOM). The plan keeps the room it was asked for, so same_around still matches it."""
        room = tuple(around.get("room", OPEN_ROOM))
        near = sweep_near(room, self.sweep_toward())
        if near is not None:
            try:
                plan = self._plan_push(xy_mm, seed, **dict(around, room=near))
                return dict(plan, room=room, planned_room=near)
            except ValueError as exc:
                self.log({"sweep_room_refused": str(exc), "room": list(near)})
        return self._plan_push(xy_mm, seed, **around)

    def _plan_push(self, xy_mm, seed, **around):
        if self.planner is None:
            return plan_slot(self.model, xy_mm, seed, self.jaw, avoid=self.avoid, **around)
        from scripts.hu_plan_worker import WorkerError
        t0 = time.monotonic()
        try:
            return self.planner.plan(xy_mm, seed, self.jaw, **around)
        except WorkerError as exc:
            raise gt.Halt(str(exc)) from None
        finally:
            self.log({"hu_plan_s": round(time.monotonic() - t0, 2)})

    # Sequence -------------------------------------------------------------------
    def sequence(self):
        try:
            self._sequence()
        finally:
            if self.planner is not None:
                self.planner.close()

    def _sequence(self):
        dry = self.a.dry_run
        if not self.slots:
            raise gt.Halt("no slots assigned to this arm")
        self.calibration = gt.calibration_identity(self.model, getattr(self, "survey_id", None))
        self.log({"calibration": self.calibration, "hu_slots": self.slots, "hand": self.hand, "jaw": self.jaw,
                  "already_down": sorted(self.down), "order": self.order,
                  "other_arm_check": None if self.avoid is None else dict(arm=self.avoid.other_arm,
                                                                          clear_mm=OTHER_ARM_CLEAR_MM)})
        self.snapshot("start")
        self.client = self.motor_client()
        if not self.client.hello.get("ok"):
            raise gt.Halt(f"motor server refused: {self.client.hello}")
        start = self.client.hello["pos"]
        self.q = q_rest = self.model.q(start)
        hover_test = self.poses["hover_test"]["raw"]
        q_ht = self.model.q(hover_test)
        plans, standing = {}, set(self.hand) - self.down
        if self.own_process:
            from scripts.hu_plan_worker import PlanWorker, WorkerError
            try:
                self.planner = PlanWorker(self.model, self.avoid, q_ht, lambda: self.stop_requested)
            except WorkerError as exc:
                raise gt.Halt(str(exc)) from None
        if self.planner is not None:
            self.planner.remember = True        # the same plans every run: from the disk when nothing has changed
        for n, k in enumerate(self.slots, 1):   # refuse before torque: every push must plan with the arm model
            self.say(f"Checking push {n}/{len(self.slots)} ({k}) with the arm model, torque is still off")
            if self.stop_requested:
                raise gt.Halt("stop pressed")
            try:
                plans[k] = self.plan_push(slot_xy(k), q_ht, room=room_mm(k, standing - {k}),
                                          lying=lying_cols(k, standing, self.hand))
                standing.discard(k)
            except ValueError as exc:
                raise gt.Halt(f"{k} cannot be pushed by the {self.arm} arm: {exc}") from exc
        if self.planner is not None:
            self.planner.remember = False
        self.check_path(q_rest, q_ht)
        first = plans[self.slots[0]]
        self.check_path(q_ht, first["q"][0], low_ok_mm=ABOVE_Z_MM - 5)
        if self.avoid is not None:
            try:
                self.avoid.check_path(q_rest, q_ht, "rest to hover_test")
                self.avoid.check_path(q_ht, first["q"][0], f"hover_test to above {self.slots[0]}")
            except ValueError as exc:
                raise gt.Halt(str(exc)) from exc
        self.gate(f"HU REVEAL, {self.arm.upper()} arm{' (DRY RUN: no tile is touched)' if dry else ''}: "
                  f"{', '.join(self.slots)}. The other arm must be {self.other_place}. Keep hands clear. "
                  "Press c to switch torque on.")
        r = self.check(self.client.call("enable"), "torque on")
        self.torque_on = True
        self.rest = {j: r["pos"][j] for j in ARM}
        lo = self.client.hello["ranges"]["gripper"][0]
        if r["pos"].get("gripper", lo) > lo + 30:
            self.gripper(lo, "close the jaws")
        self.say("Moving to hover_test")
        self.extended = True
        out = [(hover_test, gt.MIN_TIP_PATH_MM / 1000, None)]
        if getattr(self, "fast_push", False):      # on to the first tile without a stop (both legs checked above)
            out.append((first["raw"][0], min(gt.MIN_TIP_PATH_MM, ABOVE_Z_MM - 5) / 1000, None))
            if self.straight(self.q, first["q"][0]):
                out = [(first["raw"][0], DIRECT_LOW_MM / 1000, None)]
        self.travel(out, "move to hover_test",
                    lambda: self.move(hover_test, "move to hover_test", settle=False), settle=False)
        there = {j: int(self.pos_raw[j]) for j in ARM}      # measured: no range check, it is only compared
        if not getattr(self, "fast_push", False) or \
                max(abs(first["raw"][0][j] - there[j]) for j in ARM) > 40:      # the fast travel ended there already
            self.move_trimmed(first["raw"][0], f"move above {self.slots[0]}", near_ok="last")   # locate() measures next
        for n, k in enumerate(self.slots, 1):
            try:
                self.push_slot(n, k, plans[k], dry)
            except EmptySlot as exc:
                self.empty.append(k)
                self.skipped[k] = str(exc)
                self.log({"hu_empty": dict(slot=k, reason=str(exc))})
                self.say(f"OPERATOR: {exc}. Nothing to push there; if a tile belongs there, place it and turn it "
                         "face up by hand after the arms finish.")
            except PlanError as exc:
                # Nothing moved toward this tile: tell the operator now and carry on (user's rule, 12-15)
                self.skipped[k] = str(exc)
                self.log({"hu_skipped": dict(slot=k, reason=str(exc))})
                self.say(f"OPERATOR: {k} cannot be pushed by the {self.arm} arm ({exc}). "
                         "Please turn it face up by hand after the arms finish.")
                if self.tip_mm()[2] < ABOVE_Z_MM - 2:
                    t = self.tip_mm()
                    self.go_tip([t[0], t[1], ABOVE_Z_MM], self.roll_here(), "rise", low_ok_mm=t[2] - 1)
        self.completed = True
        self.go_home("hu reveal dry run complete" if dry else "hu reveal complete")

    def stepped(self, a, b, roll, what, slow=True, contact=True, low_ok_mm=None):
        """Straight tip line a -> b (mm) in contact checked pieces of at most STEP_MM; the first contact
        returns the server reply, else None."""
        for p, part in tip_line(a, b):
            r = self.go_tip(p, roll, f"{what} {part}", slow=slow, contact=contact, low_ok_mm=low_ok_mm)
            if r.get("contact"):
                return r
        return None

    def push_slot(self, n, k, plan, dry):
        if self.on_slot is not None:
            self.on_slot(k)
        # what really stands now: a slot skipped earlier still stands, whatever the planned order assumed
        # (a dry run touches nothing, so it assumes its earlier slots down and checks the planned sequence)
        physical = set(self.hand) - self.down - set(self.pushed) - set(self.empty)
        standing = physical - self.dry_down - {k}
        self.side[k] = free_side(k, standing)
        around = dict(room=room_mm(k, standing, self.row), lying=lying_cols(k, standing, self.hand, self.row))
        guess = np.array([slot_xy(k)[0], self.row.y(slot_no(k))]) - (0 if self.shift is None else np.asarray(self.shift))
        if not same_around(plan, around):
            try:
                plan = self.plan_push(guess, self.q, **around)
            except ValueError as exc:
                raise PlanError(f"with the neighbours as they are now: {exc}") from exc
        roll = plan["roll"]
        p = push_points(guess, front_mm=plan["front_mm"], bias_mm=plan["bias_mm"])
        if n > 1:
            self.go_above(p[0], roll, f"move above {k}", near_ok="last")
        xy_m, found = self.locate(k, physical)
        # where the tiles stand now: the neighbours' room and the target may have moved
        around = dict(room=room_mm(k, standing, self.row), lying=lying_cols(k, standing, self.hand, self.row))
        if not same_around(plan, around) or float(np.linalg.norm(xy_m - guess)) > 1.5:
            # the corrected spot may need another wrist roll (or be out of reach): plan it again
            try:
                plan = self.plan_push(xy_m, self.q, **around)
            except ValueError as exc:
                raise PlanError(f"after the wrist correction ({found['how']} at {found['off']:+.1f} mm): {exc}") from exc
            roll = plan["roll"]
        self.log({"hu_plan": {kk: plan[kk] for kk in ("roll", "bias_mm", "slack_mm", "contact_mm", "front_mm",
                                                      "tilt_deg", "room", "planned_room", "lying") if kk in plan}, "slot": k})
        pm = push_points(xy_m, front_mm=plan["front_mm"], bias_mm=plan["bias_mm"])
        corr = float(np.linalg.norm(pm[0][:2] - self.tip_mm()[:2]))
        if corr > 1.5 or abs(roll - self.q[4]) > np.deg2rad(2):
            self.go_above(pm[0], roll, f"correct above {k} ({corr:.0f} mm)")
        self.snapshot(f"{k}_above")
        low = PUSH_Z_MM - 2
        self.preview_push(k, pm, roll, low)
        if dry:
            self.dry_down.add(k)
            self.say(f"DRY RUN {n}/{len(self.slots)}: above {k}, correction {corr:.0f} mm")
            return
        self.push_steps(n, k, pm, roll, low)

    def push_steps(self, n, k, pm, roll, low):
        """Lower, push and rise in contact checked steps (the fast push falls back on these, hu_fast)."""
        self.gate(f"Above {k} ({n}/{len(self.slots)}). Press c to lower beside it and push it face up.")
        self.say(f"Pushing {k} ({n}/{len(self.slots)})")
        try:
            # From the first lowering step on, a planning failure is a stop, not a skip: the jaws are beside
            # (or against) the tile, which may be leaning; the operator decides.
            r = self.stepped(self.tip_mm(), pm[1], roll, f"lower beside {k}", low_ok_mm=low)
            if r is not None:
                raise gt.Halt(f"{k}: contact while lowering beside the tile ({r.get('reason')}), jaw tips at "
                              f"{self.tip_mm()[2]:.0f} mm. The jaws may be on the tile")
            r = self.stepped(pm[1], pm[2], roll, f"push {k}", low_ok_mm=low)
            if r is not None:
                raise gt.Halt(f"{k}: the push met resistance ({r.get('reason')}). Check the tile")
            self.stepped(pm[2], pm[3], roll, f"up from {k}", slow=False, contact=False, low_ok_mm=low)
        except PlanError as exc:
            raise gt.Halt(f"{k}: {exc} (during the push; the jaws are next to the tile)") from None
        self.pushed.append(k)
        self.log({"hu_pushed": k})
        self.snapshot(f"{k}_pushed")


class ParkArm(gt.Grasp):
    """Turn a folded arm's base to its park end (to='park') or back to its rest pan (to='rest'), then release
    torque. Only shoulder_pan moves. Refused unless the arm is folded (every link FOLDED_MIN_LINK_MM above the
    table), the turn keeps the table and other arm clearances, and the operator presses c before torque."""

    def __init__(self, args, model, view, feeds):
        args.selected = None
        args.place_mm = None
        super().__init__(args, model, view, feeds)
        old = self.out
        self.to = args.to
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        self.out = gt.runs_dir() / f"{stamp}-hu-{'park' if self.to == 'park' else 'unpark'}-{self.arm}"
        self.out.mkdir(parents=True, exist_ok=True)
        try:
            old.rmdir()
        except OSError:
            pass
        self.mode = "hu-park" if self.to == "park" else "hu-unpark"
        self.completed = False
        self.avoid = None           # OtherArm: the other arm where it is now
        self.final_raw = None       # joint positions after the turn (the next run's OtherArm pose)
        self.on_done = None         # optional callable(final_raw) after a completed turn
        self.slots, self.pushed, self.skipped = [], [], {}
        self.start_goal = None

    def target_pan(self):
        return park_pan(self.model) if self.to == "park" else int(rest_raw(self.arm)["shoulder_pan"])

    def go_home(self, why=""):
        """Back to the pan the turn started from (the arm stays folded), then torque off."""
        self.say("Turning back" + (f" ({why})" if why else ""))
        if self.start_goal is not None and self.torque_on:
            self.move(self.start_goal, "turn back")
        self.release()

    def sequence(self):
        if self.to not in ("park", "rest"):
            raise gt.Halt("park target must be park or rest")
        self.snapshot("start")
        self.client = self.motor_client()
        if not self.client.hello.get("ok"):
            raise gt.Halt(f"motor server refused: {self.client.hello}")
        start = {j: int(self.client.hello["pos"][j]) for j in ARM}
        q0 = self.model.q(start)
        low = self.model.lowest_body(q0, include_jaws=True) * 1000
        if low < FOLDED_MIN_MM:
            raise gt.Halt(f"the {self.arm} arm is not folded (wrist or jaws {low:.0f} mm above the table, need "
                          f"{FOLDED_MIN_MM:.0f}). Fold it to rest first")
        goal = dict(start, shoulder_pan=self.target_pan())
        q1 = self.model.q(goal)
        lo, hi = self.model.ranges["shoulder_pan"]     # only the base moves: only its range is checked
        if not lo + RANGE_MARGIN <= goal["shoulder_pan"] <= hi - RANGE_MARGIN:
            raise gt.Halt(f"shoulder_pan {goal['shoulder_pan']} outside its reviewed range [{lo}, {hi}] less "
                          f"{RANGE_MARGIN}")
        swing = min(self.model.lowest_body(q0 + (q1 - q0) * t, include_jaws=True) for t in np.linspace(0, 1, 25))
        if swing * 1000 < FOLDED_MIN_MM:
            raise gt.Halt(f"the turn would bring the wrist or jaws down to {swing * 1000:.0f} mm")
        self.check_path(q0, q1)
        if self.avoid is not None:
            try:
                self.avoid.check_path(q0, q1, "turning the base")
            except ValueError as exc:
                raise gt.Halt(str(exc)) from exc
        self.log({"park": dict(to=self.to, start=start, goal=goal,
                               other_arm=None if self.avoid is None else self.avoid.other_arm)})
        if abs(goal["shoulder_pan"] - start["shoulder_pan"]) <= 5:
            self.say(f"The {self.arm} arm is already {'parked' if self.to == 'park' else 'at its rest pan'}")
            self.final_raw = start
        else:
            self.gate(f"{'PARK' if self.to == 'park' else 'UNPARK'} {self.arm.upper()} arm: torque on, turn only the "
                      f"base from {start['shoulder_pan']} to {goal['shoulder_pan']} (the arm stays folded), torque "
                      "off. Keep hands clear of the turning arm. Press c to switch torque on.")
            r = self.check(self.client.call("enable"), "torque on")
            self.torque_on = True
            now = {j: int(r["pos"][j]) for j in ARM}
            self.start_goal = now
            self.move(dict(now, shoulder_pan=goal["shoulder_pan"]), "turn the base")
            r = self.check(self.client.call("positions"), "read positions")
            self.final_raw = {j: int(r["pos"][j]) for j in ARM}
            self.release()
        self.completed = True
        if self.on_done is not None:
            self.on_done(self.final_raw)
        self.say(f"{self.arm} arm {'parked' if self.to == 'park' else 'back at its rest pan'}")


def args_for(arm, slots, *, hand=HAND_SLOTS, down=(), dry_run=False, auto=False, jaw="free", order=None):
    from types import SimpleNamespace
    return SimpleNamespace(dry_run=dry_run, grasp=not dry_run, arm=arm, slots=list(slots), hand=list(hand),
                           down=list(down), auto=auto, jaw=jaw, tile_width=gt.TILE_SHORT_MM, open_raw=None,
                           order=None if order is None else [k for k in order if k in slots])


def blocks_of(slots):
    """Runs of neighbouring slot numbers, each sorted low to high."""
    out = []
    for k in sorted(slots, key=slot_no):
        if out and slot_no(k) == slot_no(out[-1][-1]) + 1:
            out[-1].append(k)
        else:
            out.append([k])
    return out


def block_orders(block, standing):
    """Candidate push orders for one block: start at s, then sweep from s down to the block's low end, then up
    to its high end (each later push has the just pushed neighbour free). Starts with a free outer neighbour
    first, then the rest from the middle out (a start between two standing tiles needs narrow jaws)."""
    def order(s):
        i = block.index(s)
        return [s] + block[:i][::-1] + block[i + 1:]
    ends = [k for k in (block[0], block[-1]) if free_side(k, standing) != 0]
    mid = (len(block) - 1) / 2
    rest = sorted((k for k in block if k not in ends), key=lambda k: abs(block.index(k) - mid))
    return [order(s) for s in dict.fromkeys(ends + rest)]


def check_sequence(plan, models, seeds, avoids, first, slots, jaw="free", memo=None):
    """Choose each arm's push order so every push plans with the neighbours it will really have (first arm, then
    the other; helper slots are turned by the operator before the start). Per block of neighbouring slots the
    first start that makes every push plan is taken (block_orders). If none does, the first failing push goes
    to the helper (which frees its neighbours) and the search runs again. Returns {arm: [(slot, side)]}."""
    memo = {} if memo is None else memo     # (arm, slot, room, lying) -> (None or why it does not plan, slack)

    def plan_of(arm, k, standing):
        room, lying = room_mm(k, set(standing) - {k}), lying_cols(k, standing, slots)
        key = (arm, k, room, lying)
        if key not in memo:
            try:
                p = plan_slot(models[arm], slot_xy(k), seeds[arm], jaw, avoid=avoids[arm], room=room,
                              lying=lying)
                memo[key] = (None, (p or {}).get("slack_mm", 0.0))
            except ValueError as exc:
                memo[key] = (str(exc), None)
        return memo[key]

    def ranked(arm, block, standing):
        """block_orders, with the starts between two standing tiles tried roomiest first"""
        cands = block_orders(block, standing)
        ends = [c for c in cands if free_side(c[0], standing) != 0]
        mid = [c for c in cands if free_side(c[0], standing) == 0]
        slack = lambda c: plan_of(arm, c[0], standing)[1]
        mid.sort(key=lambda c: (slack(c) is None, -(slack(c) or 0.0)))
        return ends + mid

    arms = [a for a in (first, "left" if first == "right" else "right") if a in models]
    for _ in range(len(slots) + 1):
        standing = set(slots) - set(plan["helper"])
        orders, failed = {}, None
        for arm in arms:
            orders[arm] = []
            for block in blocks_of(plan[arm]):
                first_fail = None
                for cand in ranked(arm, block, standing):
                    st, seq, bad = set(standing), [], None
                    for k in cand:
                        side = free_side(k, st)
                        why = plan_of(arm, k, st)[0]
                        if why:
                            bad = (k, why)
                            break
                        seq.append((k, side))
                        st.discard(k)
                    if bad is None:
                        orders[arm] += seq
                        standing = st
                        break
                    first_fail = first_fail or bad
                else:
                    failed = (arm, *first_fail)
                    break
            if failed:
                break
        if not failed:
            return orders
        arm, k, why = failed
        plan[arm].remove(k)
        plan["helper"].append(k)
        plan["reasons"][k] = f"{arm} arm: no push order lets it plan ({why})"
    return orders


def plan_report(models, slots=HAND_SLOTS, jaw="free", parked=False, first=None):
    """Reach of both arms and the allocation, for the website and the simulation (no motors). parked: each arm
    pushes while the other is parked (park_raw), else while it is at rest. first: the arm that pushes first;
    default left (the user's sequence), and when parked also right, keeping the order with fewer helper slots."""
    reach_by_arm, seeds, avoids = {}, {}, {}
    for arm, model in models.items():
        poses = json.loads((gt.WS / gt.POSES_BY_ARM[arm]).read_text())
        seeds[arm] = seed = model.q(poses["hover_test"]["raw"])
        others = [m for a, m in models.items() if a != arm]
        avoids[arm] = avoid = OtherArm(model, others[0], park_raw(others[0]) if parked else None) if others else None
        reach_by_arm[arm] = reach(model, slots, seed, jaw, avoid=avoid)
    import copy
    base, memo, plan = allocate(reach_by_arm, slots), {}, None
    for f in ([first] if first else ["left", "right"] if parked else ["left"]):
        p = copy.deepcopy(base)
        p["order"] = check_sequence(p, models, seeds, avoids, f, slots, jaw, memo)
        p["first"] = f
        p["helper"] = sorted(p["helper"], key=slot_no)
        if plan is None or len(p["helper"]) < len(plan["helper"]):
            plan = p
        if not plan["helper"]:
            break
    plan["message"] = helper_message(plan)
    plan["reach"] = reach_by_arm
    plan["parked"] = bool(parked)
    return plan


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Offline hu reveal plan (arm models only, no motors, no cameras)")
    ap.add_argument("--jaw", default="free", choices=("free", "x", "y"))
    ap.add_argument("--slots", nargs="*", default=list(HAND_SLOTS))
    a = ap.parse_args()
    from scripts.real_arm_model import RealArmModel
    survey = json.loads((Path(__file__).resolve().parents[1] / "outputs/integration/survey.json").read_text())
    models = {}
    for arm in ("left", "right"):
        m = RealArmModel(arm=arm)
        m.base = np.asarray(survey["arms"][arm]["nominal_table_from_base"], float)[:3, 3] / 1000
        models[arm] = m
    t0 = time.time()
    print(json.dumps(plan_report(models, a.slots, a.jaw), indent=1, default=float))
    print(f"planned in {time.time() - t0:.0f} s")
