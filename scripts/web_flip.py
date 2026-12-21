"""Flip a loose face down tile with the left arm from the camera website (2026-12-16).

The motion is flip_tile's "hang" flip that worked on the real arm on 2026-11-30: pinch the HuBot side end lightly with
the 4 mm balls, lift 40 mm so the far end swings down, set the tile on its end with its face toward HuBot. New here:

  * the tile comes from a click on the overhead picture, not from the old table detector
  * nothing is taken at the printed spot T any more. It lies 3 mm from W40, and the wall rows sit up to 5 mm off their
    cells. A tile that lies straight with free space around it is flipped where it is, any other one is first carried
    to the nearest spot that is free
  * the whole open gripper is checked against a height map (wall slots and loose tiles) and against the other arm

flip_tile and stand_tile import `grasp_tile`, the website uses `scripts.grasp_tile`. Two copies mean two motor clients
(2026-12-15 incident), so flip_module() makes them one and refuses otherwise."""

import sys
import time
from datetime import datetime
from types import SimpleNamespace

import cv2
import numpy as np

from scripts import default_hold
from scripts import grasp_tile as gt
from scripts import layout_target

ARM_NAME = "left"                 # only the left jaws carry the balls
CELL_MM = 4
X_MM, Y_MM = (-230, 260), (-60, 300)     # the left arm's side of the table
SIDE_CLEAR_MM = 5.0               # free space around every part of the gripper at tile height
ABOVE_CLEAR_MM = 4.0              # and above a tile it passes over
ARM_MM = 60.0                     # depth above this is an arm or a hand. What is under it counts as not seen
TILE_SEEN_MM = 8.0                # depth above this is something (a flat tile reads about 11)
OWN_RADIUS_MM = 24.0              # depth this close to the clicked centre is the tile itself
MARKER_KEEP_MM = 48 + 8           # flip spots stay off the marker paper, the wrist fit is bad there
SPOT_STEP_MM = 10
ROOM_MM = 30.0                    # the open jaws reach about this far past the tile
SEARCH_S = 10.0                   # longest search for a place to carry the tile to
BODIES = ("wrist", "gripper", "camera_mount", "moving_jaw_so101_v1")


def flip_module():
    """flip_tile running on this process's one grasp_tile (same motor client, same Halt)."""
    if sys.modules.setdefault("grasp_tile", gt) is not gt:
        raise ValueError("Flip refused: a second copy of the motor code is loaded. Restart the dashboard")
    import flip_tile as ft
    if ft.gt is not gt or ft.st.gt is not gt:
        raise ValueError("Flip refused: the flip code uses another copy of the motor code. Restart the dashboard")
    return ft


# What stands around the tile ---------------------------------------------------------------------------------
class Heights:
    """Height map (mm) of everything the gripper must not touch, already grown by SIDE_CLEAR_MM."""

    def __init__(self):
        self.nx, self.ny = (X_MM[1] - X_MM[0]) // CELL_MM, (Y_MM[1] - Y_MM[0]) // CELL_MM
        self.raw = np.zeros((self.nx, self.ny), np.float32)
        self.seen = np.zeros((self.nx, self.ny), bool)
        self.grown = self.raw

    def index(self, xy):
        i = np.floor((np.asarray(xy, float) - [X_MM[0], Y_MM[0]]) / CELL_MM).astype(int)
        return i, (i >= 0).all(-1) & (i < [self.nx, self.ny]).all(-1)

    def box(self, centre, half, top):
        lo = np.clip(np.floor((np.asarray(centre) - half - [X_MM[0], Y_MM[0]]) / CELL_MM), 0, [self.nx, self.ny]).astype(int)
        hi = np.clip(np.ceil((np.asarray(centre) + half - [X_MM[0], Y_MM[0]]) / CELL_MM), 0, [self.nx, self.ny]).astype(int)
        part = self.raw[lo[0]:hi[0], lo[1]:hi[1]]
        np.maximum(part, top, out=part)

    def points(self, pts, own=None):
        """pts: depth points (mm, table frame). own: centre of the clicked tile, whose points are left out."""
        pts = np.asarray(pts, float).reshape(-1, 3)
        pts = pts[pts[:, 2] < ARM_MM]
        i, ok = self.index(pts[:, :2])
        self.seen[tuple(i[ok].T)] = True
        if own is not None:
            ok &= np.hypot(*(pts[:, :2] - own).T) > OWN_RADIUS_MM
        ok &= pts[:, 2] > TILE_SEEN_MM
        n, top = np.zeros_like(self.raw), np.zeros_like(self.raw)
        np.add.at(n, tuple(i[ok].T), 1)
        np.maximum.at(top, tuple(i[ok].T), pts[ok, 2] + 4)       # depth reads tiles about 3 mm low
        self.raw = np.maximum(self.raw, np.where(n >= 3, np.maximum(top, 15), 0)).astype(np.float32)

    def done(self):
        r = int(np.ceil(SIDE_CLEAR_MM / CELL_MM))
        self.grown = cv2.dilate(self.raw, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
        return self

    def hit(self, pts):
        """(x, y, height) of something these gripper points (mm) would touch, or None."""
        i, ok = self.index(pts[:, :2])
        if not len(pts):
            return None
        h = np.zeros(len(pts))
        h[ok] = self.grown[tuple(i[ok].T)]
        bad = np.flatnonzero((h > 0) & (pts[:, 2] < h + ABOVE_CLEAR_MM))
        return None if not len(bad) else (*pts[bad[0], :2].round().tolist(), float(h[bad[0]]))

    def free(self, xy, half):
        """Nothing in this rectangle, and depth really saw it."""
        lo, a = self.index(np.asarray(xy) - half)
        hi, b = self.index(np.asarray(xy) + half)
        if not (a and b):
            return False
        s = np.s_[lo[0]:hi[0] + 1, lo[1]:hi[1] + 1]
        return not self.raw[s].any() and self.seen[s].mean() > 0.4


def spot_problem(heights, xy, half, name):
    """None when Heights.free(xy, half) holds, else what is wrong there, in words for the operator. 2026-12-18 17:07:
    "The flip spot of the turn is not empty" alone did not say that a face down tile from an earlier try lay there."""
    lo, a = heights.index(np.asarray(xy) - half)
    hi, b = heights.index(np.asarray(xy) + half)
    if not (a and b):
        return f"{name} is outside the depth camera's map"
    s = np.s_[lo[0]:hi[0] + 1, lo[1]:hi[1] + 1]
    r = heights.raw[s]
    if r.any():
        i, j = np.unravel_index(int(np.argmax(r)), r.shape)
        x, y = X_MM[0] + (lo[0] + i + 0.5) * CELL_MM, Y_MM[0] + (lo[1] + j + 0.5) * CELL_MM
        return f"{name} is not empty: something {r.max():.0f} mm high lies at ({x:.0f}, {y:.0f}) mm. Clear it"
    if heights.seen[s].mean() <= 0.4:
        return f"the depth camera does not see {name} (an arm or a hand hides it)"
    return None


HAND_TOP_MM = 31.0                         # standing hand tiles' tops (overhead depth 28 to 31, 2026-12-18)
SHADOW_MARGIN_MM = 3.0
# 2026-12-19 15:34: 6 mm kept false trail points 25 to 29 mm high at x -94 to -90 (in front of H07 to H09) and the
# flip planner refused every carry from B ("29 mm high at (-82, -20)"). Real tops end at -96, a tile top standing
# further forward still stays: its ray passes the hand above the tops (not hidden).
HAND_FRONT_MM = 2.0


def hand_shadow(check, hand_xy=None, top_mm=HAND_TOP_MM, margin_mm=SHADOW_MARGIN_MM):
    """Filter for web_flip.look: leaves out depth points the camera cannot really see because the standing hand is in
    the way. 2026-12-18 15:20 (real frames, live session 20261218_151818): the overhead camera stands on HuBot's side,
    so the hand hides a strip in front of it. The edges of the hand's tops leave a trail of false points there, 26 mm
    high at x -96 falling to 5 mm at x -64, about 10 mm at x -76 to -72 in every frame and single 13 to 15 mm points at
    x -82 in about half. web_turn.check_place refused B ("15 mm high at (-68, 24)") with the jaws 29 mm from the real tiles.
    A point counts as hidden when the depth camera's ray to it passes the hand row lower than its tops plus margin_mm.
    Those are exactly the trail (it lies on rays that graze the tops). A tile really lying in front of the hand stands
    above that line for most of its length and stays. The hand's own points stay. 2026-12-18 15:57 the flip
    planner (web_motion._flip_choice) refused the left arm's carry from B the same way ("15 mm high at (-70, -27)")."""
    from scripts import hand_pick
    hand = np.array(list((hand_xy or hand_pick.hand_positions()).values()), float)
    cam = (np.asarray(check.t, float) - check.s.t) @ check.s.R          # depth camera centre, table mm
    half_x = hand_pick.THICK_MM / 2 + 1.0
    x0, x1 = hand[:, 0].min() - half_x, hand[:, 0].max() + half_x
    y0, y1 = hand[:, 1].min() - 13.0, hand[:, 1].max() + 13.0

    def keep(pts):
        pts = np.asarray(pts, float).reshape(-1, 3)
        d = pts - cam
        hidden = np.zeros(len(pts), bool)
        for x in np.linspace(x0, x1, 5):                    # where the ray crosses the hand's slab
            with np.errstate(divide="ignore", invalid="ignore"):
                s = (x - cam[0]) / d[:, 0]
            between = (s > 0) & (s < 1)
            at = cam + s[:, None] * d
            hidden |= between & (at[:, 1] >= y0) & (at[:, 1] <= y1) & (at[:, 2] < top_mm + margin_mm)
        # the hand's own points stay, 6 mm in front of it too (a tile standing a little forward; real tops end at -96)
        in_hand = (pts[:, 0] >= x0) & (pts[:, 0] < x1 + HAND_FRONT_MM) & (pts[:, 1] >= y0) & (pts[:, 1] <= y1)
        return pts[~hidden | in_hand]

    return keep


def look(check, image, depth, own=None, keep=None):
    """Heights from the wall stack estimate and one depth frame. keep: optional filter of the depth points (n x 3 mm, table
    frame) -> the ones to use (web_turn.check_place leaves out what the camera cannot see behind the hand)."""
    from scripts import overhead_perception
    h = Heights()
    stack = overhead_perception.estimate(check, image, depth) if hasattr(check, "R") else {}
    for slot, (xy, yaw) in layout_target.WALL.items():
        n = (stack.get(slot) or {}).get("height")
        if n != 0:                                    # unsure counts as two tiles
            half = np.array([15.0, 11.0]) if abs((yaw + 90) % 180 - 90) < 45 else np.array([11.0, 15.0])
            h.box(xy, half + 3, 14.0 * (2 if n is None else n))
    centre = np.array([(X_MM[0] + X_MM[1]) / 2, (Y_MM[0] + Y_MM[1]) / 2, 0.0])
    uv = check.s.project([centre])[0]
    far = check.s.project([[x, y, 0.0] for x in X_MM for y in Y_MM])
    pts = check.points(depth, uv.round().astype(int).tolist(), radius=int(np.hypot(*(far - uv).T).max()))
    h.points(pts if keep is None else keep(pts), own)
    return h.done()


class Gripper:
    """Points on the surface of the wrist, housing, camera and open jaws for any arm pose."""

    def __init__(self, model, jaw_raw):
        import mujoco
        from scipy.spatial import ConvexHull
        self.mj, self.model = mujoco, model
        self.d = mujoco.MjData(model.m)
        self.jaw = model.gripper_sign * (jaw_raw - model.gripper_zero) / gt_cpr()
        self.jadr = model.m.joint("gripper").qposadr[0]
        m, T, self.parts = model.m, mujoco.mjtGeom, []
        ball = np.random.default_rng(0).normal(size=(60, 3))
        ball /= np.linalg.norm(ball, axis=1)[:, None]
        for g in range(m.ngeom):
            if m.body(m.geom_bodyid[g]).name not in BODIES or not (m.geom_contype[g] or m.geom_conaffinity[g]):
                continue
            s = m.geom_size[g]
            if m.geom_type[g] == T.mjGEOM_MESH:
                a = m.geom_dataid[g]
                v = np.array(m.mesh_vert[m.mesh_vertadr[a]:m.mesh_vertadr[a] + m.mesh_vertnum[a]], float)
            elif m.geom_type[g] == T.mjGEOM_BOX:
                v = np.array([[x, y, z] for x in (-s[0], s[0]) for y in (-s[1], s[1]) for z in (-s[2], s[2])])
            elif m.geom_type[g] in (T.mjGEOM_SPHERE, T.mjGEOM_CAPSULE):
                half = s[1] if m.geom_type[g] == T.mjGEOM_CAPSULE else 0.0
                v = np.vstack([ball * s[0] + [0, 0, e] for e in {half, -half}])
            else:
                raise RuntimeError(f"no surface rule for collision shape type {m.geom_type[g]}")
            out = [v]
            for tri in v[ConvexHull(v).simplices]:        # fill every face with points at most 4 mm apart
                n = max(1, int(np.ceil(max(np.linalg.norm(tri[i] - tri[i - 1]) for i in range(3)) / 0.004)))
                ab = np.array([(i, j) for i in range(n + 1) for j in range(n + 1 - i)], float) / n
                out.append(tri[0] + ab @ np.array([tri[1] - tri[0], tri[2] - tri[0]]))
            self.parts.append((g, v, np.unique(np.round(np.vstack(out), 4), axis=0)))

    def points(self, q, below_mm=1e9):
        """Surface points (mm) of the parts that reach below below_mm."""
        self.d.qpos[:] = 0
        self.d.qpos[self.model.qadr] = q
        self.d.qpos[self.jadr] = self.jaw
        self.mj.mj_kinematics(self.model.m, self.d)
        out = [np.zeros((0, 3))]
        for g, corners, v in self.parts:
            R, t = self.d.geom_xmat[g].reshape(3, 3).T, self.d.geom_xpos[g] + self.model.base
            if 1000 * ((corners @ R)[:, 2].min() + t[2]) < below_mm:
                p = 1000 * (v @ R + t)
                out.append(p[p[:, 2] < below_mm])
        return np.vstack(out)


def gt_cpr():
    from scripts.real_arm_model import CPR
    return CPR


class Around:
    """Everything a flip is checked against. raises gt.Halt with a plain reason."""

    def __init__(self, heights, gripper, other=None):
        self.heights, self.gripper, self.other = heights, gripper, other

    def check(self, qs, what):
        top = float(self.heights.grown.max()) + ABOVE_CLEAR_MM
        for a, b in zip(qs, qs[1:]):
            for t in np.linspace(0, 1, 7)[0 if a is qs[0] else 1:]:
                q = a + (b - a) * t
                hit = self.heights.hit(self.gripper.points(q, top))
                if hit:
                    raise gt.Halt(f"{what}: the gripper would touch something {hit[2]:.0f} mm high at "
                                  f"({hit[0]:.0f}, {hit[1]:.0f}) mm")
        if self.other is not None:
            try:
                self.other.check(qs, what)
            except ValueError as exc:
                raise gt.Halt(str(exc)) from exc


# The run ---------------------------------------------------------------------------------------------------------
def args_for(auto=False):
    ft = flip_module()
    st = ft.st
    return SimpleNamespace(
        tile=[30.0, 22.0, 14.0], spot=None, pins_fitted=True, pinch_cap=ft.PINCH_CAP_PCT, pinch_squeeze=ft.PINCH_SQUEEZE,
        end_deg=ft.END_DEG, grip_in=ft.GRIP_IN * 1000, mode="hang", auto=auto, record=False, loop=0, no_record=True,
        seed=None, no_stream=False, table_calibration=None, target=None, plane_offset=None, tilt_height=None,
        hold_torque=50.0, relocate_grip=st.FETCH_GRIP_PCT, hold_squeeze=st.HOLD_SQUEEZE, arm=ARM_NAME, selected=None,
        place_mm=None, dry_run=False, grasp=True, open_raw=st.OPEN_RAW, tile_width=22.0, grip_torque=ft.PINCH_CAP_PCT,
        grip_squeeze=0)


def flip_class(gate_mixin):
    """WebFlip with the website's gates. Built on first use, because it needs the single grasp_tile copy."""
    ft = flip_module()

    class WebFlip(default_hold.Holds, gate_mixin, ft.Flip):      # takes over a left arm held at its default position
        """One flip of the clicked tile. Asks before every step unless args.auto."""

        def __init__(self, args, model, view, feeds, row, around):
            super().__init__(args, model, view, feeds)
            old = self.out
            self.out = gt.runs_dir() / f"{datetime.now():%Y%m%d-%H%M%S}-flip"
            self.out.mkdir(parents=True, exist_ok=True)
            try:
                old.rmdir()
            except OSError:
                pass
            self.web_mode, self.completed, self.prompt_id = "flip", False, None      # `mode` is flip_tile's own word
            self.row, self.around = row, around
            self.ov_to_arm = np.zeros(2)          # the calibrated arm model works in the table frame
            self.go_pressed = True                # the button was the go for the first Continue
            self.ask_now = False
            self.never_ask = False                # a full turn's flip (web_motion._flip_start): it never waits for a press
            self.goal = None                      # (xy m, yaw deg) where the wrist camera must find the tile

        # Gates
        def log(self, ev):
            super().log(ev)
            face = ev.get("face_check")
            if face is not None:
                f = face["green_back_fraction"]
                self.ask_now = f is None or face["pixels"] < 100 or f < face["min"]
            if "pinch" in ev or "relocate_grip" in ev:      # stopped at the width limit: maybe nothing is held
                self.ask_now = bool((ev.get("pinch") or ev["relocate_grip"])["stopped_at_limit"])

        def gate(self, prompt, keys=("c",), hold_limit=True, stop_ends=True):
            if self.progress is not None:
                self.progress.note(prompt)
            if self.go_pressed and prompt.startswith("Plan:"):
                if self.stop_requested:
                    raise gt.Halt("stop pressed")
                self.go_pressed = False
                self.log({"auto_continue": prompt, "go": "website"})
                return "c"
            ask, self.ask_now = self.ask_now, False
            if ask and self.a.auto and self.never_ask:
                # 2026-12-19 20:00 operator: "for flip movement in the next action we dont need to press action to let him
                # continue". The ball pinch sits at the jaws' width limit (2256), so a good grip asked here almost every
                # time. A turn's flip goes on: the wrist camera lines up on the tile at the flip spot, and the turn's
                # overhead camera checks the tile stands (web_turn.Turn.stood) and asks a person only when it does not
                self.log({"not_asked": prompt})
            elif ask and self.a.auto:
                self.a.auto = False               # something looked wrong: this one question needs an answer
                try:
                    return super().gate(prompt, keys, hold_limit, stop_ends)
                finally:
                    self.a.auto = True
            return super().gate(prompt, keys, hold_limit, stop_ends)

        # Plans, checked against the surroundings
        def make_plan(self, xy, u, seed=None):
            return plan(self.model, xy, u, self.around, seed, self.grip_in)

        def plan_fetch(self, src, yaw_deg, spot, seed):
            # The fingers lean a few degrees differently at the two places, so the carried tile comes down slightly
            # tilted and its low corner would touch. Plan the set down higher then. The run itself measures how the
            # tile hangs and still lets its lowest corner go fetch_drop above the table (replan_set_down).
            drop, p = self.fetch_drop, None
            try:
                for extra in (0.0, 0.0015, 0.003):
                    self.fetch_drop = drop + extra
                    try:
                        p = super().plan_fetch(src, yaw_deg, spot, seed)
                        break
                    except gt.Halt as exc:
                        if extra == 0.003 or "the held tile would come" not in str(exc) and "press the tile" not in str(exc):
                            raise
            finally:
                self.fetch_drop = drop
            path = list(p.get("path") or [])
            self.around.check([p[k] for k in ("hover", "grab", "lift")] + (path or [p["carry"]]) + [p["place"], p["rise"]],
                              "carrying the tile")
            if path:
                # 2026-12-18 drag: the held tile itself passes a few mm above the table, its ends beyond the jaws.
                # Anything lying in its way (a discard, a hand tile) refuses the plan.
                held0, self.held = self.held, p["held"]
                try:
                    for q in path:
                        hit = self.around.heights.hit(self.tile_points(q) * 1000)
                        if hit:
                            raise gt.Halt(f"dragging the tile: it would touch something {hit[2]:.0f} mm high at "
                                          f"({hit[0]:.0f}, {hit[1]:.0f}) mm")
                finally:
                    self.held = held0
            return p

        def wait_for_tile(self):
            xy, yaw, spot = self.row["xy"], self.row["yaw"], self.row["spot"]
            self.log({"flip_tile": dict(tile_mm=(xy * 1000).round(1).tolist(), yaw_deg=yaw, in_place=spot is None,
                                        spot_mm=None if spot is None else (spot * 1000).round(1).tolist())})
            tile = dict(x_mm=xy[0] * 1000, y_mm=xy[1] * 1000, yaw_deg=yaw, size_mm=[30.0, 22.0])
            if spot is None:
                self.spot, self.goal = xy, (xy, yaw)
                return tile, xy
            self.spot = self.flip_spot = spot
            self.fetch_from, self.goal = (xy, yaw), (spot, 0.0)
            return tile, spot

        def align(self, z, max_mm, iters, *, tile_size_mm=None):
            # The known size fit at the tile's own place, so wall tiles and printed cells in view do not matter.
            xy, yaw = self.goal
            self.selected = {"geometry": {"center_mm": [xy[0] * 1000, xy[1] * 1000, 14.0], "yaw_deg": yaw}}
            self.layout = dict(kind="free", slot=None, layer="lower", grip_mm=None, match=dict(across_mm=15.0, along_mm=15.0))
            try:
                return super().align(z, max_mm, iters, tile_size_mm=tile_size_mm)
            finally:
                self.selected = self.layout = None

        def flip_here(self, p, lo):
            self.say("Lining up above the tile for the flip")
            res = super().flip_here(p, lo)
            self.completed = res is not None
            return res

        def hang(self, p):
            self.say("Lifting the end of the tile so it swings upright")
            super().hang(p)

    return WebFlip


def plan(model, xy, u, around, seed=None, grip_in=None):
    """plan_hang with the fixed jaw on whichever side of the tile has room."""
    ft = flip_module()
    why = []
    for side in (1, -1):
        try:
            p = ft.plan_hang(model, xy, u, seed=seed, grip_in=ft.GRIP_IN if grip_in is None else grip_in, sides=(side,))
            around.check([p["hover"], p["above"], *p["arc"], p["up"]], "flipping")
            return p
        except gt.Halt as exc:
            why.append(str(exc))
    raise gt.Halt(next((w for w in why if w.startswith("flipping")), why[0]))


ONLY_NEAR_MM = 8.0        # with a fixed flip spot: a tile this close to it is flipped where it lies


def choose(model, around, xy_mm, yaw_deg, hover_raw, only=None):
    """How to flip the tile at xy_mm: dict(xy, yaw, spot, why). spot None: where it lies, else the free place (m) it
    is carried to first, long side away from HuBot. ValueError when the arm can not do it.
    only: the one place (mm) this flip may happen at (the full turn: one push from there must reach the discard cell)."""
    ft = flip_module()
    xy, q_ht = np.asarray(xy_mm, float)[:2] / 1000, model.q(hover_raw)
    why = "its angle is not clear from above"
    if yaw_deg is not None:
        off = abs((yaw_deg + 90) % 180 - 90)
        if off > ft.YAW_TOL_DEG:
            why = f"it is turned {off:.0f} deg, its long side must point away from HuBot"
        elif np.abs(xy * 1000).max() < MARKER_KEEP_MM + 15:
            why = "it lies on the marker paper"
        elif only is not None and np.hypot(*(xy * 1000 - only)) > ONLY_NEAR_MM:
            why = "it must be flipped on the turn's flip spot"
        else:
            try:
                a = np.radians(yaw_deg)
                u = np.array([np.cos(a), np.sin(a)])
                plan(model, xy, u if u[0] >= 0 else -u, around, q_ht)
                return dict(xy=xy, yaw=float(yaw_deg), spot=None, why="")
            except gt.Halt as exc:
                why = str(exc)
    job = flip_class(_NoGate).__new__(flip_class(_NoGate))
    planner(job, model, around)
    guesses, last = [], None
    for guess in (0.0, 45.0, 90.0, 135.0) if yaw_deg is None else (float(yaw_deg),):
        try:
            reach_down(job, xy, guess, q_ht)      # else no destination can help
            guesses.append(guess)
        except gt.Halt as exc:
            last = exc
    if not guesses:
        raise ValueError(f"The left arm cannot flip this tile ({why}) and cannot pick it up: {last}")
    end, tried = time.monotonic() + SEARCH_S, []
    if only is not None:
        places = [np.asarray(only, float)]
        bad = spot_problem(around.heights, places[0], np.array([15.0, 11.0]) + 4, "the flip spot of the turn")
        if bad:
            raise ValueError(bad[0].upper() + bad[1:])
    else:
        places = spots(around.heights, xy * 1000)
    for spot in places:
        if time.monotonic() > end:
            break
        if any(np.hypot(*(spot - t)) < 2 * SPOT_STEP_MM for t in tried):
            continue                              # right beside a place that just failed
        try:
            plan(model, spot / 1000, [1.0, 0.0], around, q_ht)
            for guess in guesses:
                try:
                    job.plan_fetch(xy, guess, spot / 1000, q_ht)
                    return dict(xy=xy, yaw=guess, spot=spot / 1000, why=why)
                except gt.Halt as exc:
                    last = exc
        except gt.Halt as exc:
            last = exc
        tried.append(spot)
    raise ValueError(f"The left arm cannot flip this tile where it lies ({why}), and found no free place to carry it to"
                     + (f". Last try: {last}" if last else ""))


def reach_down(job, xy, yaw_deg, seed):
    """Halt unless the open jaws can go down around the tile, across its width or its length."""
    a = np.array([np.cos(np.radians(yaw_deg)), np.sin(np.radians(yaw_deg))])
    last = None
    for close, size in ((np.array([-a[1], a[0]]), job.W), (a, job.L)):
        half = size / 2 + flip_module().st.JAW_CLEAR + job.jaw_pin_m
        job.jaw_half = size / 2
        qs = []
        try:
            for z in (job.T + 0.08, job.fetch_tip_z):
                q, err, tilt, jaw = job.topdown(xy, close, z, qs[-1] if qs else seed, half)
                if err > 0.010 or tilt > 15 or jaw > 8:
                    raise gt.Halt("out of reach, or the wrist cannot turn to its angle")
                qs.append(q)
            job.around.check(qs, "going down to the tile")
            return
        except gt.Halt as exc:
            last = exc
        finally:
            job.jaw_half = None
    raise last


class _NoGate:
    progress = None


def planner(job, model, around):
    """Only what Stand.plan_fetch reads, so a plan needs no cameras, log folder or motor server."""
    ft = flip_module()
    job.model, job.around, job.held, job.fetch_from = model, around, None, None
    job.L, job.W, job.T = 0.030, 0.022, 0.014
    job.fetch_tip_z, job.fetch_drop, job.jaw_pin_m = ft.FETCH_TIP_Z, ft.FETCH_RELEASE_Z, ft.BALL_PROTRUDE
    job.place_axis, job.plane_offset_deg = np.array([1.0, 0.0]), None
    job.drag = True      # as Flip.__init__ (2026-12-18): plan the same drag the run will do
    return job


def spots(heights, near_mm, limit=40, margin=10.0):
    """Free places for a flat tile (mm), off the marker paper: those with ROOM_MM around them first, then nearest."""
    half = np.array([15.0, 11.0]) + margin
    out = [np.array([x, y], float) for x in range(-120, 31, SPOT_STEP_MM) for y in range(40, 241, SPOT_STEP_MM)
           if (abs(x) > MARKER_KEEP_MM + 15 or abs(y) > MARKER_KEEP_MM + 11) and heights.free([x, y], half)]
    roomy = np.array([15.0, 11.0]) + ROOM_MM
    return sorted(out, key=lambda p: (not heights.free(p, roomy),
                                      float(np.hypot(*(p - np.asarray(near_mm, float)[:2])))))[:limit]
