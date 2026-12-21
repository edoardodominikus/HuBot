"""Flip a flat tile up so its face looks at the robot, with the real left SO-101.

This is the "flip toward yourself" from simulation (demos/lack_taiwanese_pivot.py),
mirrored to the left arm. The tile lies face down with its long side along +X
(pointing away from the robot). The jaws come straight down either side of its
robot-side end, pinch it LIGHTLY, and move on an arc about its far bottom edge.
The far edge stays on the table, the tile turns between the jaw tips and ends
standing with its face toward the robot (seen only by the robot side).

    .venv/bin/python scripts/flip_tile.py --plan-only   # no arm, no cameras
    .venv/bin/python scripts/flip_tile.py               # real run, every step waits for c

Check the plan in physics first: demos/flip_tile_sim.py replays this exact joint path in MuJoCo.

Steps of a real run, each waiting for c:
  1. lay the tile face down anywhere the arm reaches. c flips it where it lies (long side pointing away from
     the robot, off the marker paper). m first picks it up (any angle, also on the marker paper), sets it
     down flat at the flip spot (--spot X Y, default the tuned sim spot) with its long side along +X, then flips
  2. torque on, move above the tile, align with the wrist camera
  3. open the gripper, move above the robot-side end, lower the jaws either side of it
  4. close lightly: contact at a low torque cap, then hold only --pinch-squeeze counts past it, and never
     closer than TILE_GRIP_MIN_RAW (the operator's hand-set reference grip, 2256 across the 22 mm width)
  5. lift the near end on the arc (60 counts/s); the far edge stays on the table

NEEDS JAW PINS: in simulation the flip only works with a small round pin on each jaw tip
(src/xlerobot_mahjong/robot.py add_jaw_pins). The stock flat pads clamp or drop the tile.
A real run refuses to start without --pins-fitted.
  6. open, rise straight up, look at the tile, return to rest
SPACE stops (the arm holds), then h = return to rest, r = release torque. Every motion limit
from so101_workspace/configs/motion.json still applies (enforced by arm_server.py).

Dataset recording:
    ... --mode hang --auto --record              one flip, saved as an episode; press y/n at the end
    ... --mode hang --loop 20 [--seed 1]         unattended collection (someone stays at SPACE)

--loop N repeats, after the one start confirmation:
  1. flip (hang) from the current start pose, recorded as episodes/<n>_flip (task FLIP_TASK)
  2. back down onto the released tile and close at the light cap: it stalls on the 22 mm width only if the tile
     stayed standing. That is the episode's automatic success label (label_episode.py corrects it)
  3. lay it face down in place: the flip arc backwards about its robot-side edge, letting go at LAY_RELEASE_DEG
     (recorded as episodes/<n>_lay)
  4. relocate it (top-down pick) to a random start pose within --loop-radius of the first tile, long side within
     --loop-yaw of +X; the wrist camera re-measures it first
  5. before the next flip, the aligned wrist view must show the tile's green back (BACK_MIN_FRACTION)
It ends at rest with torque off on anything doubtful: a tile that fell, an unconfirmed or missed pinch, a contact,
a tile not face down, a relocate that cannot see it, motors not cooling (rests to cool at --cool-at).
Summary: <run>/loop.json. Physics check of the cycle: demos/flip_loop_sim.py.
"""

import argparse
import json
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
import stand_tile as st  # noqa: E402
from episode_recorder import EpisodeRecorder  # noqa: E402
from real_arm_model import ARM, CPR, GRIPPER_RAW_ZERO, RealArmModel  # noqa: E402

# Tile centre lying flat (m, table frame). Mirror of the tuned sim spot of the right arm,
# (-0.082, -0.210): it then stands at about (-0.060, +0.210). Closer to the robot the
# camera mount hits the shoulder in sim; toward the side the outer jaw reaches the
# neighbouring player's hand.
FLIP_SPOT = np.array([-0.082, 0.210])
YAW_TOL_DEG = 12          # tile long side within this of +X
SPOT_TOL = 0.012          # tile centre within this of the outline before planning, m
# 2026-12-18 16:05 (real run 20261218-160457-flip): picked up from B at -32 deg with the jaws at their width limit (no
# squeeze), the tile turned about 15 deg inside them during the 22 deg wrist turn and lay at -14 deg after the set down.
# The overhead camera judged it straight enough, so a new run did not relocate it, only the wrist camera saw the -14.
# --auto runs now pick it up once more where it lies and set it down straight (the same relocate as m), then line up again.
STRAIGHTEN_TRIES = 1
STRAIGHTEN_MAX_DEG = 40.0
GRIP_IN = 0.006           # pinch this far in from the robot-side end, m. Was 10 mm (sim pinch.grip_in_m); 2026-11-30 real
                          # 30 deg test: the operator saw it pinch too near the middle and the tile turned too little.
                          # Sim works at 4-10 mm; 6 mm keeps the ball off the rounded end with ~2 mm alignment error
# Jaw path copied from the sim flip that works (demos/lack_taiwanese_pivot.py): a point PINCH_HEIGHT
# above the tile's bottom face, measured along the turning tile's normal, and the fixed-jaw tip a constant
# PINCH_DROP below it. The tip therefore ends a little past and below the tile's top corner, which keeps
# pushing the tile round instead of letting it lag and slip out.
PINCH_HEIGHT = 0.010
PINCH_DROP = 0.0038
PINCH_CLEAR = 0.005       # fixed jaw to tile edge, m; the moving jaw only closes to the other edge (a loose cradle)
STEP_DEG = 10
END_DEG = 90
ABOVE = 0.045             # start of the descent above the pinch pose, m
RISE = 0.040              # rise after letting go, m
# Sim (demos/flip_tile_sim.py, 2026-11-27, left arm, reviewed joint ranges): the flip needs the
# jaw pins (robot.py add_jaw_pins, 5 mm round pin per jaw tip). With the stock flat pads it failed
# at every speed and grip tried. With pins it worked for an arc at 60-80 counts/s (40 failed: the
# tile slips out) and a hold 15-50 counts past the contact point (2-5 dropped it, 80 clamped it).
BALL_PROTRUDE = 0.004     # 4 mm ball taped/glued on each jaw face (2026-11-30), sticks out this far toward the tile
FETCH_RELEASE_Z = 0.001   # relocate: release 1 mm up, tile resting (2026-11-30: dropped from 3 mm it turned 34 deg)
BALL_CLOSE_RAW = 2080     # never close the gripper past this: the balls touch at about raw 2062 (stalls at 2060-2064
                          # on 2026-11-30), 2080 leaves them about 2.3 mm apart (model: 0.13 mm per count here).
                          # A tile pinched ball to ball across its 22 mm width holds at about 2256 (user's reference
                          # grip, outputs/flip_tile/reference_grip_20261130), so grips are unaffected. The balls moved
                          # 3 mm toward the tip on 2026-11-30 evening: re-check where they touch.
TILE_GRIP_MIN_RAW = 2256  # never squeeze a tile (across its 22 mm width) tighter than this: the operator's hand-set
                          # reference grip, balls pinching the tile firmly enough to carry it (2026-11-30, torque-off
                          # read; outputs/flip_tile/reference_grip_20261130). Flip pinch and relocate grip both obey it.
BALL_TOUCH_RAW = 2062     # gripper raw where the empty balls touch (2026-11-30, balls at 7.5 mm; re-check at 4.5 mm)
BALL_MM_PER_COUNT = 0.022 / (TILE_GRIP_MIN_RAW - BALL_TOUCH_RAW)   # ball gap per count near a tile's size (~0.113)
BALL_FROM_TIP = 0.0015    # ball centre above the model's tip point (real_arm_model.JAW_TIP, 3 mm above the jaw's
                          # actual end): balls moved to 4.5 mm from the fingertip end, 2026-11-30 evening. At 7.5 mm
                          # the sim flip failed once the arm stopped 1.5 mm high (real descents stop 1.5-3 mm high),
                          # at 4.5 mm it held up to 3.5 mm (demos/flip_tile_sim.py --ball-from-end)
FETCH_TIP_Z = 0.006       # 2026-12-16: 5 -> 6 mm. With the left arm calibration of that day the housing's lowest point
                          # is 3 mm below the model tip, so 5 mm left exactly the 2 mm limit and the lift was refused. Before:
                          # relocate grip: model tip 5 mm up -> balls about 6.5 mm up the 14 mm tile's side (8-9.5 mm
                          # when the arm stops short; with the balls at 7.5 mm from the end it was 9.5 mm). The real
                          # grab stops 1.5-3 mm short (2026-11-30 runs), so the default 7 mm could put them at the top
                          # edge; below 5 mm the gripper housing comes within 2 mm of the table.
ARC_SPEED = 60            # counts/s cap on every arc leg (approved streaming limit 100)
PINCH_CAP_PCT = 20.0      # gripper torque cap while finding contact, percent
PINCH_SQUEEZE = 25        # hold the gripper goal this many counts past the contact point (sim window 15-50)
POS_TOL = 0.002
MIN_HOVER = 0.060         # lowest wrist-camera height above the table for the alignment (tile in view, clear of the jaws)
FLIP_TASK = "Flip the face-down mahjong tile so it stands on its end facing the robot."
LAY_TASK = "Lay the standing mahjong tile face down."
COOL_MAX_S = 900          # --loop: longest wait at rest for the motors to cool before giving up
ANG_TOL_DEG = 6.0           # fingers off vertical / jaws off the tile axis (5 joints: both exact is not always possible)


def frame(model, q):
    """Fixed-jaw tip, jaw axis pointing down (gripper body -Z, the jaw faces are parallel to it) and the
    horizontal closing direction (gripper body +X: the fixed jaw's inner face looks that way)."""
    tip = model.tip(q)
    _, R = model.gripper_pose(q)
    c = R[:, 0].copy()
    c[2] = 0
    return tip, -R[:, 2], c / np.linalg.norm(c)


def solve_tip(model, target, close_dir, seeds, margin=st.MARGIN):
    """Fingers straight down, fixed-jaw tip at target, jaws closing along close_dir."""
    lim = model.limits(margin=margin)
    down = np.array([0, 0, -1.0])

    def res(q):
        tip, f, c = frame(model, q)
        return np.r_[(tip - target) * 100, (f - down) * 20, (c - close_dir) * 5]

    best = None
    for s in seeds:
        sol = least_squares(res, np.clip(s, lim[:, 0] + 1e-3, lim[:, 1] - 1e-3), bounds=(lim[:, 0], lim[:, 1]))
        if best is None or sol.cost < best.cost:
            best = sol
        if best.cost < 1e-6:
            break
    tip, f, c = frame(model, best.x)
    err = float(np.linalg.norm(tip - target))
    tilt = float(np.degrees(np.arccos(np.clip(-f[2], -1, 1))))
    twist = float(np.degrees(np.arccos(np.clip(c @ close_dir, -1, 1))))
    return best.x, err, tilt, twist


SEEDS = ([0.3, 0.3, 0.6, 1.0, 0.0], [0.3, 0.6, -0.3, 0.6, 1.5], [0.4, 0.4, 0.4, 0.4, 0.0],
         [0.0, 0.2, 0.8, 1.2, 0.0], [-0.2, 0.3, 0.5, 1.2, 1.5])


def plan_flip(model, centre_xy, axis_xy, tile=(0.030, 0.022, 0.014), seed=None, grip_in=GRIP_IN,
              height=PINCH_HEIGHT, clear=PINCH_CLEAR, step_deg=STEP_DEG, end_deg=END_DEG, drop=PINCH_DROP, sides=(1, -1),
              z_shift=0.0):
    """Joint poses for the flip of a flat tile centred at centre_xy whose long side points along axis_xy
    (toward the far edge that stays on the table). Tries the fixed jaw on either side of the tile.
    z_shift raises every arc point (sim only: the real arm stops 1.5-3 mm above its goals).
    Returns dict(hover, above, pinch, arc, up, side, details) or raises gt.Halt."""
    L, W, T = tile
    u = np.r_[np.asarray(axis_xy, float) / np.linalg.norm(axis_xy), 0.0]
    w = np.cross([0, 0, 1.0], u)
    z = np.array([0, 0, 1.0])
    hinge = np.r_[centre_xy, 0.0] + u * L / 2
    r = L - grip_in
    angles = np.radians(np.arange(0, end_deg + 0.1, step_deg))
    seeds0 = ([seed] if seed is not None else []) + list(SEEDS)
    reasons = []
    for side in sides:
        # Closing direction points from the fixed jaw across the tile to the moving jaw.
        c = side * w
        offset = -c * (W / 2 + clear)

        def point(th):
            return (hinge + r * (-np.cos(th) * u + np.sin(th) * z) + height * (np.sin(th) * u + np.cos(th) * z)
                    - drop * z + offset + z_shift * z)

        try:
            arc, q = [], None
            for th in angles:
                q, err, tilt, twist = solve_tip(model, point(th), c, ([q] if q is not None else []) + seeds0)
                if err > POS_TOL or tilt > ANG_TOL_DEG or twist > ANG_TOL_DEG:
                    raise gt.Halt(f"arc {np.degrees(th):.0f} deg unreachable (tip {err * 1000:.1f} mm, "
                                  f"fingers {tilt:.1f} deg, jaws {twist:.1f} deg)")
                model.raw(q, margin=st.MARGIN)   # inside the reviewed ranges, or ValueError
                arc.append(q)
            above, err, *_ = solve_tip(model, point(0) + [0, 0, ABOVE], c, [arc[0]] + seeds0)
            up, err2, *_ = solve_tip(model, point(angles[-1]) + [0, 0, RISE], c, [arc[-1]] + seeds0)
            if max(err, err2) > 0.004:
                raise gt.Halt("approach or rise pose unreachable")
            # Wrist camera pose: the highest of HOVER_ABOVE..MIN_HOVER above the tile reachable with the fingers
            # straight down. 2026-11-30 21:34: near the edge of reach 94 mm was not, the old fallback put the camera
            # 49 mm up while the alignment still planned for 94, and the tile ended up hidden by the fingers.
            hover = None
            for z_h in np.arange(T + gt.HOVER_ABOVE, MIN_HOVER - 1e-9, -0.005):
                q_h, err3, tilt3, _ = solve_tip(model, np.r_[centre_xy, z_h], c, [above] + seeds0)
                if err3 <= 0.004 and tilt3 <= ANG_TOL_DEG:
                    hover, hover_z = q_h, float(z_h)
                    break
            if hover is None:
                raise gt.Halt(f"no wrist-camera pose at least {MIN_HOVER * 1000:.0f} mm above the tile (too far "
                              f"out; move it closer to the arm, or press m to let the arm move it)")
            for q_ in (above, up, hover):
                model.raw(q_, margin=st.MARGIN)
            lows = [model.lowest_body(q_) for q_ in arc]
            jaws = [model.lowest_body(q_, include_jaws=True) for q_ in arc]
            if min(lows) < st.NEAR_CLEAR or min(jaws) < 0.002:
                raise gt.Halt(f"housing {min(lows) * 1000:.0f} mm or jaws {min(jaws) * 1000:.0f} mm from the table")
            raw = [model.raw(q_, margin=st.MARGIN) for q_ in arc]
            span = {j: int(max(rw[j] for rw in raw) - min(rw[j] for rw in raw)) for j in ARM}
            return dict(hover=hover, above=above, pinch=arc[0], arc=arc, up=up, side=side, close_dir=c,
                        details=dict(side=side, arc_joint_span_counts=span,
                                     lowest_housing_mm=round(min(lows) * 1000, 1),
                                     lowest_jaw_mm=round(min(jaws) * 1000, 1),
                                     hinge_m=hinge.round(4).tolist(),
                                     hover_z_mm=round(hover_z * 1000, 1)))
        except (gt.Halt, ValueError) as exc:
            reasons.append(f"fixed jaw on side {side:+d}: {exc}")
    raise gt.Halt("no flip plan: " + "; ".join(reasons))


class Flip(st.Stand):
    def __init__(self, args, model, view, feeds):
        super().__init__(args, model, view, feeds)
        # No --spot: dynamic mode. Take the tile wherever it lies (nearest reachable one) and plan there.
        self.spot = None if args.spot is None else np.asarray(args.spot, float) / 1000
        self._plan_cache = (None, None)   # (rounded tile pose, None if the flip plans there, else the reason)
        # m: pick the tile up where it lies and set it down here, long side pointing away from the robot (+X).
        self.flip_spot = FLIP_SPOT.copy() if args.spot is None else np.asarray(args.spot, float) / 1000
        self.jaw_pin_m = BALL_PROTRUDE
        self.fetch_tip_z = FETCH_TIP_Z
        self.fetch_drop = FETCH_RELEASE_Z
        self.place_axis = np.array([1.0, 0.0])
        # --end-deg below 90: a staged test. Lift only this far, then lower back down the same arc and let go.
        self.end_deg = getattr(args, "end_deg", END_DEG)
        self.grip_in = getattr(args, "grip_in", GRIP_IN * 1000) / 1000
        self.mode = getattr(args, "mode", "arc")
        self.auto = bool(getattr(args, "auto", False))
        self.straighten_left = STRAIGHTEN_TRIES
        # 2026-12-18: relocate by dragging the tile 4 mm above the table (a 6 cm lift once rolled it face up)
        self.drag = not getattr(args, "no_drag", False)
        self.episode_task = FLIP_TASK      # --record (single run): the episode's instruction text
        self.snap_prefix = ""              # --loop: snapshots and clips per cycle (c001_aligned_wrist.png, ...)
        self.stop_reason = None
        self.loop_n = int(getattr(args, "loop", 0) or 0)
        self.loop_record_on = self.loop_n > 0 and not getattr(args, "no_record", False)
        self.loop_radius = getattr(args, "loop_radius", 15.0) / 1000
        self.loop_yaw = getattr(args, "loop_yaw", 8.0)
        self.loop_centre = None
        self.rng = np.random.default_rng(getattr(args, "seed", None))

    def make_plan(self, xy, u, seed=None):
        tile = (self.L, self.W, self.T)
        if self.mode == "hang":
            return plan_hang(self.model, xy, u, tile, seed=seed, grip_in=self.grip_in)
        return plan_flip(self.model, xy, u, tile, seed=seed, end_deg=self.end_deg, grip_in=self.grip_in)

    def tile_grip_floor(self, mode):
        """The operator's reference grip squeezes the 22 mm width to raw TILE_GRIP_MIN_RAW. Across the length the
        same squeeze sits (L - W) further open."""
        extra = 0.0 if mode == "width" else self.L - self.W
        return TILE_GRIP_MIN_RAW + round(extra / BALL_MM_PER_COUNT)

    def outline(self):
        u, w = np.array([1.0, 0]), np.array([0, 1.0])
        return [np.r_[(self.spot - self.ov_to_arm + su * u * self.L / 2 + sw * w * self.W / 2) * 1000, self.T * 1000]
                for su, sw in ((-1, -1), (1, -1), (1, 1), (-1, 1))]

    def wait_for_clear_start(self, q_hover):
        """As Stand, then keep every gripper close at least BALL_CLOSE_RAW: all closing goals in stand_tile,
        grasp_tile and here use the server's reported gripper minimum, so raising it here covers them all."""
        super().wait_for_clear_start(q_hover)
        lo, hi = self.client.hello["ranges"]["gripper"]
        # a copy: a held connection keeps its own limits for later runs
        self.client.hello = dict(self.client.hello, ranges=dict(self.client.hello["ranges"],
                                                                gripper=[max(lo, BALL_CLOSE_RAW), hi]))
        self.log({"gripper_close_limit": {"server_min": lo, "used_min": max(lo, BALL_CLOSE_RAW)}})

    def plan_ok(self, xy, yaw_deg):
        """None if a flip plans from this tile pose, else a short reason (cached per 2 mm / 2 deg)."""
        key = (round(xy[0] * 500), round(xy[1] * 500), round(yaw_deg / 2))
        if self._plan_cache[0] != key:
            try:
                self.make_plan(xy, self.tile_axis(yaw_deg))
                why = None
            except gt.Halt as exc:
                why = str(exc)
            self._plan_cache = (key, why)
        return self._plan_cache[1]

    def wait_for_tile(self):
        dynamic = self.spot is None
        if not dynamic:
            self.target_world = self.outline()
        try:
            while not self.stop_requested:
                frame_ = self.overhead.wait_newer(time.monotonic(), timeout=5)
                tiles, _ = gt.detect(self.view.warp(frame_))
                if not tiles and hasattr(self.view, "calib"):   # a tile on the marker paper (same as stand_tile.py)
                    on_marker = st.detect_on_marker(frame_, self.view, (self.L * 1000, self.W * 1000), self.T * 1000)
                    tiles = [on_marker] if on_marker else []
                ready, tile = False, None
                if dynamic:   # only tiles the arm can reach, nearest the arm first
                    tiles = [t for t in tiles if np.linalg.norm(np.array([t["x_mm"], t["y_mm"]]) / 1000 + self.ov_to_arm
                                                                - self.model.base[:2]) <= st.REACH_MAX]
                if tiles:
                    anchor = self.model.base[:2] if dynamic else self.spot
                    tiles.sort(key=lambda t: np.linalg.norm(np.array([t["x_mm"], t["y_mm"]]) / 1000 + self.ov_to_arm - anchor))
                    tile = tiles[0]
                    xy = np.array([tile["x_mm"], tile["y_mm"]]) / 1000 + self.ov_to_arm
                    yaw_err = abs((tile["yaw_deg"] + 90) % 180 - 90)
                    if dynamic:
                        self.spot = xy
                        self.target_world = self.outline()
                        if tile.get("on_marker"):
                            # 2026-11-30: the wrist camera could not align on a tile touching the marker (masked,
                            # and the overhead and wrist positions disagreed by 15 mm), so refuse before moving.
                            why = "it is on the marker paper; slide it at least 2 cm off the paper"
                        elif yaw_err > YAW_TOL_DEG:
                            why = f"turned {yaw_err:.0f} deg; turn its long side to point away from the robot"
                        else:
                            why = self.plan_ok(xy, tile["yaw_deg"])
                        ready = why is None
                        self.status = (f"Tile at ({xy[0] * 1000:.0f}, {xy[1] * 1000:.0f}) mm, turned {yaw_err:.0f} deg: "
                                       + ("flip planned here" if ready else f"cannot flip here ({why})"))
                    else:
                        off = float(np.linalg.norm(xy - self.spot))
                        ready = off <= SPOT_TOL and yaw_err <= YAW_TOL_DEG
                        self.status = (f"Tile {off * 1000:.0f} mm from the outline, turned {yaw_err:.0f} deg"
                                       + ("" if ready else " | lay it FACE DOWN on the green outline"))
                else:
                    self.status = ("Looking for a flat tile in reach. Lay it face down, long side pointing away from the robot."
                                   if dynamic else "Looking for a flat tile. Lay it face down on the green outline.")
                self.tiles_overhead = tiles[:1]
                movable = bool(tiles) and np.linalg.norm(xy - self.model.base[:2]) <= st.REACH_MAX
                if ready:
                    self.prompt = ("Press c to flip it where it lies, or m to pick it up and set it down at the flip spot first."
                                   if movable else "Placement ready. Press c to plan the flip.")
                elif movable:
                    self.prompt = "Press m to pick it up and set it down at the flip spot, then flip it."
                else:
                    self.prompt = None
                self.prompt_keys = (("c",) if ready else ()) + (("m",) if movable else ())
                try:
                    key = self.keys.get(timeout=0.2)
                except queue.Empty:
                    continue
                if key == "stop" or self.stop_requested:
                    break
                if ready and key == "c":
                    self.log({"overhead_tile": {k: tile[k] for k in ("x_mm", "y_mm", "yaw_deg", "size_mm")}})
                    return tile, xy
                if movable and key == "m":
                    self.log({"overhead_tile": {k: tile[k] for k in ("x_mm", "y_mm", "yaw_deg", "size_mm")}, "fetch": True,
                              "on_marker": bool(tile.get("on_marker")), "flip_spot_mm": (self.flip_spot * 1000).round(1).tolist()})
                    self.fetch_from = (xy, float(tile["yaw_deg"]))
                    return tile, self.flip_spot.copy()
            raise gt.Halt("stop pressed")
        finally:
            self.prompt, self.prompt_keys, self.target_world = None, (), None

    def hang(self, plan):
        """Lift straight up (the tile should swing down on the balls), pause, lower it onto its end, let go."""
        k = plan["top_index"]
        up = [st.leg(q, clear=st.NEAR_CLEAR, cap=ARC_SPEED, margin=st.MARGIN) for q in plan["arc"][1:k + 1]]
        up[-1]["settle"] = True
        self.flow(up, "lift straight up")
        if self.auto:   # let the tile stop swinging; SPACE still stops
            t_end = time.monotonic() + HANG_DWELL_S
            while time.monotonic() < t_end:
                if self.stop_requested:
                    raise gt.Halt("stop pressed")
                time.sleep(0.05)
        self.snapshot("hanging")
        self.gate(f"Lifted {plan['details']['lift_mm']:.0f} mm. The tile should hang straight down between the balls, "
                  "face toward the robot. How far did it swing? Press c to lower it onto its end and let go.")
        down = [st.leg(q, clear=st.NEAR_CLEAR, cap=ARC_SPEED, margin=st.MARGIN) for q in plan["arc"][k + 1:]]
        down[-1]["settle"] = True
        self.flow(down, "lower onto its end", recover=False)      # the tile meets the table: a miss stops
        self.snapshot("set_down_held")
        self.gate("Tile on its end, still pinched. Press c to open and rise.")
        self.grip_raw = self.gripper(st.OPEN_RAW, "open gripper")["pos"]
        if self.auto:   # slow for the first BACK_SLOW beside the standing tile, then normal speed, one motion
            q_b1 = self.path_point(self.q, plan["up"], st.BACK_SLOW)
            legs = [st.leg(q_b1, clear=st.NEAR_CLEAR, cap=st.NEAR_SPEED)] if q_b1 is not None else []
            self.flow(legs + [st.leg(plan["up"], clear=st.NEAR_CLEAR)], "rise off the tile")
        else:
            self.go(plan["up"], "rise off the tile", clear=st.NEAR_CLEAR, speed=st.NEAR_SPEED)

    def tile_axis(self, yaw_deg):
        a = np.radians(yaw_deg)
        u = np.array([np.cos(a), np.sin(a)])
        u = u if u[0] >= 0 else -u   # far edge away from the robot
        if np.degrees(np.arccos(np.clip(u[0], -1, 1))) > YAW_TOL_DEG:
            raise gt.Halt(f"tile is turned {yaw_deg:.0f} deg (limit {YAW_TOL_DEG} deg); turn it by hand, "
                          "or run again and press m to let the arm set it down straight")
        return u

    # Single run ---------------------------------------------------------------------------------------------------
    def sequence(self):
        if self.loop_n:
            return self.run_loop()
        q_ht = self.model.q(self.poses["hover_test"]["raw"])
        tile, xy = self.wait_for_tile()
        plan, lo = self.first_approach(tile, xy, q_ht)
        self.to_hover(plan, lo)
        res = self.flip_here(plan, lo)
        if res is None:
            return
        self.snapshot("released")
        self.gate("Look at the tile: standing, face toward the robot? Press c to return to rest.")
        self.home("hang attempt complete" if self.mode == "hang" else "flip attempt complete")

    def first_approach(self, tile, xy, q_ht):
        """Everything before the move above the tile: the plan, the one confirmation and torque on (and the
        relocate when m was pressed). Returns (plan, lowest gripper goal)."""
        if self.fetch_from is not None:
            # Pick it up where it lies, set it down flat at the flip spot (long side along +X), then flip.
            plan = self.make_plan(xy, self.place_axis, seed=q_ht)   # refuse before any motion
            self.wait_for_clear_start(q_ht)
            if not self.fetch(q_ht, xy, then=plan["hover"]):
                return None, None
            plan = self.make_plan(xy, self.place_axis, seed=self.q)
            self.log({"plan_after_relocate": plan["details"]})
            self.gate("Tile set down at the flip spot. Press c to move above it (closing the gripper) and start the flip.")
        else:
            u = self.tile_axis(tile["yaw_deg"])
            self.wait_for_clear_start(q_ht)
            plan = self.make_plan(xy, u, seed=q_ht)
            self.log({"plan_overhead": plan["details"]})
            self.check_route(self.q, plan["hover"], "hover")
            what = (f"lift it straight up {HANG_LIFT * 1000:.0f} mm so it swings down on the balls" if self.mode == "hang"
                    else f"lift it {self.end_deg} deg about the far edge")
            loop = (f" Then {self.loop_n} unattended cycles (flip, check, lay down, relocate); SPACE stops."
                    if self.loop_n else "")
            self.gate(f"Plan: pinch the robot-side end lightly and {what}.{loop} "
                      f"Press c to switch torque on and move above the tile.")
            self.torque_up(q_ht)
        return plan, self.client.hello["ranges"]["gripper"][0]

    def to_hover(self, plan, lo):
        here, there = self.model.raw(self.q, margin=0), self.model.raw(plan["hover"], margin=0)
        if max(abs(here[j] - there[j]) for j in here) <= 10 and (self.grip_raw or 0) <= lo + 30:
            return       # already there with the jaws closed (the relocate ended above the tile)
        if self.auto and self.direct_ok(self.q, plan["hover"]):
            self.log({"route": "move above the tile", "via": None, "auto": "one motion"})
            self.flow([st.leg(plan["hover"], settle=True)], "move above the tile", gripper=lo, near_ok=True)
        else:
            self.travel(plan["hover"], "move above the tile", gripper=lo, near_ok=True)

    def torque_up(self, q_ht):
        # --loop: the relocate between cycles runs with torque already on. An arm taken over from its hold also has
        # torque on, but no rest pose yet, and must be marked as used.
        if self.torque_on and hasattr(self, "rest"):
            return
        super().torque_up(q_ht)

    def snapshot(self, name):
        super().snapshot(self.snap_prefix + name)

    def flip_here(self, plan, lo):
        """From above the tile: align with the wrist camera, pinch, flip, let go and rise.
        Returns dict(plan, u) once the jaws are open above the released tile, or None after going home
        (contact while lowering, or the pinch missed)."""
        # Align at the height the plan could reach (the tile can be near the edge of reach), not a fixed one.
        t = self.align(plan["details"]["hover_z_mm"] / 1000, gt.ALIGN_MAX_MM, iters=4,
                       tile_size_mm=(self.L * 1000, self.W * 1000))
        xy = np.array([t["x_mm"], t["y_mm"]]) / 1000
        try:
            u = self.tile_axis(t["yaw_deg"])
        except gt.Halt:
            a = np.radians(t["yaw_deg"])
            turn = float(np.degrees(np.arccos(min(1.0, abs(np.cos(a))))))
            if not (self.auto and not self.loop_n and self.straighten_left > 0 and turn <= STRAIGHTEN_MAX_DEG):
                raise
            self.straighten_left -= 1
            self.log({"straighten": {"tile_wrist_mm": [t["x_mm"], t["y_mm"], t["yaw_deg"]], "turn_deg": round(turn, 1),
                                     "tries_left": self.straighten_left}})
            self.say(f"The tile lies turned {t['yaw_deg']:.0f} deg (limit {YAW_TOL_DEG}): picking it up once more to set it "
                     "down straight")
            q_ht = self.model.q(self.poses["hover_test"]["raw"])
            self.fetch_from = (xy, float(t["yaw_deg"]))
            plan = self.make_plan(xy, self.place_axis, seed=self.q)       # refuse before any motion
            if not self.fetch(q_ht, xy, then=plan["hover"]):
                return None
            plan = self.make_plan(xy, self.place_axis, seed=self.q)
            self.log({"plan_after_straighten": plan["details"]})
            return self.flip_here(plan, lo)
        plan = self.make_plan(xy, u, seed=self.q)
        self.log({"plan_wrist": plan["details"], "tile_wrist_mm": [t["x_mm"], t["y_mm"], t["yaw_deg"]]})
        self.snapshot("aligned")
        frame_, _ = self.wrist.get()
        back, n_px = back_fraction(self.model, frame_, self.q, xy, t["yaw_deg"], (self.L, self.W, self.T)) \
            if frame_ is not None else (None, 0)
        self.log({"face_check": {"green_back_fraction": None if back is None else round(back, 3), "pixels": n_px,
                                 "min": BACK_MIN_FRACTION}})
        if back is None or n_px < 100 or back < BACK_MIN_FRACTION:
            what = (f"only {back * 100:.0f}% of the tile top looks like its green back" if back is not None and n_px >= 100
                    else "the wrist camera could not check which face is up")
            if self.loop_n:   # a face-up flip would be recorded as a success with the face turned away
                self.stop_reason = f"not face down: {what}"
                self.home(self.stop_reason)
                return None
            self.say(f"Check the tile is FACE DOWN: {what}.")
        self.gate(f"Aligned ({self.offset_mm:.1f} mm). Press c to open the gripper and move above the robot-side end.")
        if self.auto:
            # One motion to above the end and on down to SLOW_ZONE over the pinch, the gripper opening meanwhile.
            # The slow contact descent refuses gripper motion, so make sure the jaws are fully open before it.
            q_mid = self.slow_zone_start(plan["above"], plan["pinch"])
            legs = [st.leg(plan["above"], clear=st.NEAR_CLEAR)]
            if q_mid is not None:
                legs.append(st.leg(q_mid, clear=st.NEAR_CLEAR, cap=st.MOVE_SPEED, settle=True))
            self.flow(legs, "above the robot-side end and down", gripper=st.OPEN_RAW)
            self.grip_raw = self.gripper(st.OPEN_RAW, "open gripper")["pos"]
        else:
            self.go(plan["above"], "above the robot-side end", clear=st.NEAR_CLEAR, gripper=st.OPEN_RAW)
        g_cfg = self.client.hello["grasp"]
        contact = {"joints": gt.CONTACT_JOINTS, "delta": g_cfg["contact_lag_delta_raw"]}
        rr = self.descend(plan["pinch"], "lower the jaws beside the tile", clear=st.NEAR_CLEAR,
                          speed=g_cfg["descend_speed_raw_per_s"], contact=contact)
        if rr.get("contact"):
            self.say(f"Contact while lowering ({rr.get('reason')}): a jaw may be on the tile.")
            self.gate("Look at the jaws. Press c to rise and return to rest.")
            self.go(plan["above"], "rise", clear=st.NEAR_CLEAR)
            self.stop_reason = "contact while lowering for the flip pinch"
            self.home("contact while lowering")
            return None
        self.snapshot("at_pinch")
        cap = round(self.a.pinch_cap * 10)
        self.gate(f"Jaws either side of the tile. Press c to close LIGHTLY (cap {self.a.pinch_cap:.0f}%, "
                  f"then hold {self.a.pinch_squeeze} counts past contact, never past the reference grip "
                  f"{self.tile_grip_floor('width')}).")
        floor = max(lo, self.tile_grip_floor("width"))
        g = self.gripper(floor, "find contact", torque_limit=cap)
        at_floor = not g["stalled"] and g["pos"] <= floor + st.LIMIT_REACH_RAW
        if at_floor:
            self.say(f"Gripper stopped at its width limit ({g['pos']}, limit {floor}) without stalling: "
                     "the balls hold the tile at the reference width, or missed it. Check the wrist view.")
            if self.loop_n:   # unattended: never lift a pinch that may be empty
                self.gripper(st.OPEN_RAW, "open gripper")
                self.go(plan["above"], "rise", clear=st.NEAR_CLEAR)
                self.stop_reason = f"flip pinch stopped at the width limit {g['pos']} without stalling"
                self.home("pinch not confirmed")
                return None
        elif not (g["stalled"] and g["pos"] > gt.JAWS_TOUCH + 25):
            self.say(f"Missed: the jaws closed to {g['pos']}.")
            self.gripper(st.OPEN_RAW, "open gripper")
            self.go(plan["above"], "rise", clear=st.NEAR_CLEAR)
            self.stop_reason = f"flip pinch missed (jaws closed to {g['pos']})"
            self.home("missed")
            return None
        goal = max(floor, g["pos"] - self.a.pinch_squeeze)
        h = self.gripper(goal, "light pinch", torque_limit=cap)
        self.grip_raw = h["pos"]
        self.log({"pinch": {"contact": g["pos"], "goal": goal, "pos": h["pos"], "cap": cap, "width_limit": floor,
                            "stopped_at_limit": at_floor,
                            "contact_rad": (g["pos"] - GRIPPER_RAW_ZERO) / CPR}})
        self.gate(f"Pinching (contact {g['pos']}, holding at {h['pos']}). "
                  + ("The jaw reading cannot tell a held tile from empty jaws here. Look: is the tile between the balls? "
                     if at_floor else "") + "Press c to "
                  + (f"lift straight up {plan['details']['lift_mm']:.0f} mm and pause." if self.mode == "hang" else
                     f"lift the near end {self.end_deg} deg on the arc ({len(plan['arc']) - 1} slow steps)."))
        rec = st.ClipRecorder(self.out, self.snap_prefix + "flip", (self.overhead, self.wrist), self.log)
        try:
            if self.mode == "hang":
                self.hang(plan)
                return dict(plan=plan, u=u)
            legs = [st.leg(q, clear=st.NEAR_CLEAR, cap=ARC_SPEED, margin=st.MARGIN) for q in plan["arc"][1:]]
            legs[-1]["settle"] = True
            self.flow(legs, "flip arc", recover=False)        # the tile's far edge is on the table
            if self.end_deg < END_DEG:
                self.snapshot(f"held_{self.end_deg}deg")
                self.gate(f"Staged test: the tile should be lifted {self.end_deg} deg with its far edge still on the "
                          "table and the balls still on its sides. Press c to lower it back down the arc and let go.")
                back = [st.leg(q, clear=st.NEAR_CLEAR, cap=ARC_SPEED, margin=st.MARGIN) for q in plan["arc"][-2::-1]]
                back[-1]["settle"] = True
                self.flow(back, "lower back down the arc", recover=False)
                self.grip_raw = self.gripper(st.OPEN_RAW, "open gripper")["pos"]
                self.go(plan["above"], "rise off the tile", clear=st.NEAR_CLEAR, speed=st.NEAR_SPEED)
            else:
                self.snapshot("standing_held")
                self.gate("The tile should stand in the jaws, face toward the robot. Press c to open and rise.")
                self.grip_raw = self.gripper(st.OPEN_RAW, "open gripper")["pos"]
                self.go(plan["up"], "rise off the tile", clear=st.NEAR_CLEAR, speed=st.NEAR_SPEED)
            return dict(plan=plan, u=u)
        finally:
            rec.stop()

    # Unattended data collection (--loop) ---------------------------------------------------------------------------
    def loop_record(self, k, kind, task):
        """Start one dataset episode (its own folder under episodes/). None when recording is off."""
        if not self.loop_record_on:
            return None
        feeds = {"wrist_left": self.wrist, "overhead": self.overhead, "wrist_right": getattr(self, "wrist_right", None)}
        info = {"args": {k_: (str(v) if isinstance(v, Path) else v) for k_, v in vars(self.a).items()},
                "loop_cycle": k, "kind": kind, "streaming": self.client.hello.get("streaming")}
        rec = EpisodeRecorder(self.out, feeds, self.client, info=info, task=task, subdir=f"episodes/{k:03d}_{kind}")
        self.log({"episode": str(rec.dir), "kind": kind, "cycle": k})
        return rec

    def loop_close(self, rec, outcome, success, source):
        if rec is None:
            return
        if not rec.done:
            r = getattr(self, "last_release", None) or {}
            rec.stop(outcome, recorded=r.get("recorded") if not self.torque_on else None)
        rec.meta["label_source"] = source
        rec.label(success)
        self.log({"episode_saved": str(rec.dir), "outcome": outcome, "success": success, "label_source": source})

    def sample_loop_spot(self, src, yaw_deg):
        """Next face-down start pose: random within --loop-radius of the first tile, long side within --loop-yaw
        of +X, such that the relocate from src, the flip and the lay-down afterwards all plan."""
        reasons = []
        tile = (self.L, self.W, self.T)
        for _ in range(60):
            r, a = self.loop_radius * np.sqrt(self.rng.uniform()), self.rng.uniform(0, 2 * np.pi)
            xy = self.loop_centre + r * np.array([np.cos(a), np.sin(a)])
            yaw = np.radians(self.rng.uniform(-self.loop_yaw, self.loop_yaw))
            u = np.array([np.cos(yaw), np.sin(yaw)])
            try:
                p = self.make_plan(xy, u, seed=self.q)
                q_rel = p["arc"][-1]
                plan_lay(self.model, q_rel, p["side"], lay_in_place_target(self.model, q_rel, p["side"], u, tile), u,
                         tile, self.grip_in)
                axis0 = self.place_axis
                self.place_axis = u
                try:
                    self.plan_fetch(src, yaw_deg, xy, self.q)
                finally:
                    self.place_axis = axis0
                return xy, u
            except (gt.Halt, ValueError) as exc:
                reasons.append(str(exc)[:100])
        raise gt.Halt(f"no next start pose within {self.loop_radius * 1000:.0f} mm plans (e.g. {reasons[:2]})")

    def check_and_lay(self, res):
        """Back down onto the released tile and close at the light pinch cap: it is there (stalls on its 22 mm
        width) only if it stayed standing. If it is, lay it down face down in place (the flip arc backwards).
        Returns (stood: True / False / None if unclear, lay target xy or None)."""
        plan, u = res["plan"], res["u"]
        tile = (self.L, self.W, self.T)
        q_rel, side = plan["arc"][-1], plan["side"]
        target = lay_in_place_target(self.model, q_rel, side, u, tile)
        lay = plan_lay(self.model, q_rel, side, target, u, tile, self.grip_in)
        self.log({"plan_lay": lay["details"]})
        g_cfg = self.client.hello["grasp"]
        contact = {"joints": gt.CONTACT_JOINTS, "delta": g_cfg["contact_lag_delta_raw"]}
        rr = self.descend(lay["grab"], "back down beside the standing tile", clear=st.NEAR_CLEAR,
                          speed=g_cfg["descend_speed_raw_per_s"], contact=contact)
        if rr.get("contact"):
            self.say(f"Contact while lowering to the standing tile ({rr.get('reason')}).")
            self.go(lay["grab_above"], "rise", clear=st.NEAR_CLEAR)
            return None, None
        self.snapshot("check")
        lo = self.client.hello["ranges"]["gripper"][0]
        floor = max(lo, self.tile_grip_floor("width"))
        cap = round(self.a.pinch_cap * 10)
        g = self.gripper(floor, "check the tile stands", torque_limit=cap)
        stood = True if (g["stalled"] and g["pos"] >= floor + 8) else False if (not g["stalled"] and g["pos"] <= floor + 5) else None
        self.log({"stand_check": {"pos": g["pos"], "stalled": g["stalled"], "width_limit": floor, "stood": stood}})
        if not stood:
            self.gripper(st.OPEN_RAW, "open gripper")
            self.go(lay["grab_above"], "rise", clear=st.NEAR_CLEAR)
            return stood, None
        goal = max(floor, g["pos"] - self.a.pinch_squeeze)
        self.grip_raw = self.gripper(goal, "light pinch", torque_limit=cap)["pos"]
        legs = [st.leg(q, clear=st.NEAR_CLEAR, cap=ARC_SPEED, margin=st.MARGIN) for q in lay["carry"] + lay["arc"][1:]]
        legs[-1]["settle"] = True
        self.flow(legs, "lay it down face down", recover=False)
        self.snapshot("laid_held")
        self.grip_raw = self.gripper(st.OPEN_RAW, "open gripper")["pos"]
        self.go(lay["rise"], "rise off the laid tile", clear=st.NEAR_CLEAR, speed=st.NEAR_SPEED)
        self.snapshot("laid")
        return True, target

    def cool_down(self):
        """Between cycles: if any motor is at --cool-at, wait at rest (torque on, folded, little load) until all
        are at --resume-at. SPACE stops. Gives up after COOL_MAX_S."""
        r = self.client.call("temps")
        temps = r.get("temps") or {}
        hot = max(temps.values()) if temps else 0
        self.log({"temps": temps})
        if hot < self.a.cool_at:
            return
        self.say(f"Motors at {hot} C: cooling at rest until all are at {self.a.resume_at} C")
        self.travel(self.model.q(self.rest), "move to rest to cool", goal_margin=0)
        self.extended = False
        t_end = time.monotonic() + COOL_MAX_S
        while True:
            for _ in range(100):
                if self.stop_requested:
                    raise gt.Halt("stop pressed")
                time.sleep(0.1)
            temps = self.client.call("temps").get("temps") or {}
            hot = max(temps.values()) if temps else 0
            self.status = f"Cooling at rest: hottest motor {hot} C (resume at {self.a.resume_at} C)"
            if hot <= self.a.resume_at:
                self.log({"cooled": temps})
                self.extended = True
                return
            if time.monotonic() > t_end:
                raise gt.AutoReturn(f"motors still at {hot} C after {COOL_MAX_S // 60} min of cooling")

    def run_loop(self):
        """--loop N: flip, check it stood (re-grip), lay it back down face down, relocate it to a random nearby
        spot, repeat. Each flip (and each lay-down) is its own dataset episode, labelled automatically by the
        re-grip check. Any doubt ends the loop at rest with torque off: a missed or unconfirmed pinch, a contact,
        a tile that fell (the face it landed on is unknown), a relocate the wrist camera cannot confirm."""
        q_ht = self.model.q(self.poses["hover_test"]["raw"])
        tile, xy = self.wait_for_tile()
        plan, lo = self.first_approach(tile, xy, q_ht)
        if plan is None:
            return
        self.loop_centre = np.asarray(xy, float).copy()
        summary = {"cycles": [], "stood": 0, "fell": 0, "centre_mm": (self.loop_centre * 1000).round(1).tolist()}
        k = 0
        try:
            while k < self.loop_n:
                k += 1
                row = {"cycle": k, "start_mm": (np.asarray(xy) * 1000).round(1).tolist()}
                summary["cycles"].append(row)
                self.snap_prefix = f"c{k:03d}_"
                self.say(f"Cycle {k}/{self.loop_n}: flip")
                rec = self.loop_record(k, "flip", FLIP_TASK)
                try:
                    self.to_hover(plan, lo)
                    res = self.flip_here(plan, lo)
                except BaseException as exc:
                    self.loop_close(rec, f"stopped: {exc}", False, "stopped")
                    raise
                if res is None:
                    self.loop_close(rec, f"stopped: {self.stop_reason}", False, "stopped")
                    row["result"] = self.stop_reason
                    return
                if rec is not None:
                    rec.stop("completed")
                lay_rec = self.loop_record(k, "lay", LAY_TASK)
                try:
                    stood, target = self.check_and_lay(res)
                except BaseException as exc:
                    self.loop_close(rec, "completed", None, "unchecked: stopped during the re-grip")
                    self.loop_close(lay_rec, f"stopped: {exc}", False, "stopped")
                    raise
                self.loop_close(rec, "completed", stood, "auto: re-grip stalled on the tile's width" if stood else
                                "auto: re-grip closed empty" if stood is False else "unclear: re-grip")
                row["stood"] = stood
                if not stood:
                    self.loop_close(lay_rec, "no standing tile", False, "auto")
                    key = "fell" if stood is False else "unclear"
                    summary[key] = summary.get(key, 0) + 1
                    self.stop_reason = ("the tile did not stay standing; lay it face down and run again" if stood is False
                                        else "the re-grip was unclear (contact, or no clean stall); check the tile")
                    row["result"] = self.stop_reason
                    self.home(self.stop_reason)
                    return
                summary["stood"] += 1
                row["laid_mm"] = (target * 1000).round(1).tolist()
                if k >= self.loop_n:
                    self.loop_close(lay_rec, "completed", None, "unchecked: last cycle")
                    break
                # Relocate to a new random start pose (also confirms with the wrist camera that it lies flat there).
                yaw_now = float(np.degrees(np.arctan2(res["u"][1], res["u"][0])))
                try:
                    xy, u = self.sample_loop_spot(target, yaw_now)
                    self.cool_down()
                    self.fetch_from, self.place_axis = (target, yaw_now), u
                    self.snap_prefix = f"c{k:03d}_reset_"
                    ok = self.fetch(q_ht, xy)
                except BaseException as exc:
                    self.loop_close(lay_rec, f"relocate stopped: {exc}", None, "unchecked: relocate stopped")
                    raise
                self.loop_close(lay_rec, "completed", bool(ok), "auto: relocate found it flat near the target")
                if not ok:
                    self.stop_reason = "relocate missed the tile"
                    row["result"] = self.stop_reason
                    return
                plan = self.make_plan(xy, u, seed=self.q)
            self.snap_prefix = "end_"
            self.home(f"loop done: {k} cycles")
        finally:
            summary["done"] = k
            summary["stop_reason"] = self.stop_reason
            (self.out / "loop.json").write_text(json.dumps(summary, indent=1) + "\n")
            print(f"Loop: {summary['stood']} of {k} flips stood. {self.stop_reason or ''}", flush=True)


HANG_LIFT = 0.040          # hang mode: raise the pinch this far straight up (the tile swings down on the ball hinge)
HANG_STEP = 0.005         # hang mode: straight-line waypoint spacing, m
HANG_PLACE_GAP = 0.001    # hang mode: the hanging tile's lower end this far above the table when let go
HANG_DWELL_S = 0.8        # --auto: pause at the top so the swinging tile settles before it is lowered


def plan_hang(model, centre_xy, axis_xy, tile=(0.030, 0.022, 0.014), seed=None, grip_in=GRIP_IN, lift=HANG_LIFT,
              z_shift=0.0, place_gap=HANG_PLACE_GAP, sides=(1, -1)):
    """Hang mode (operator's idea, 2026-11-30): pinch the robot-side end on the balls exactly as the flip does, lift
    straight up so the far end swings down on the ball hinge (face toward the robot), then lower straight down until
    the hanging tile's far end is place_gap above the table and let go. Fingers stay vertical the whole time.
    Returns the plan_flip keys; arc = pinch, lift waypoints, lower waypoints (the last is the set-down pose)."""
    L, W, T = tile
    base = plan_flip(model, centre_xy, axis_xy, tile, seed=seed, grip_in=grip_in, end_deg=0, z_shift=z_shift, sides=sides)
    c, q = base["close_dir"], base["pinch"]
    p0 = model.tip(q)
    # Hanging, the far end is (L - grip_in) below the ball centre, which is BALL_FROM_TIP above the tip point.
    z_place = (L - grip_in) + place_gap - BALL_FROM_TIP
    z_top = max(p0[2] + lift, z_place + 0.015)
    up_n = max(1, int(np.ceil((z_top - p0[2]) / HANG_STEP)))
    down_n = max(1, int(np.ceil((z_top - z_place) / HANG_STEP)))
    zs = list(np.linspace(p0[2], z_top, up_n + 1)[1:]) + list(np.linspace(z_top, z_place, down_n + 1)[1:])
    arc = [q]
    for z in zs:
        q, err, tilt, twist = solve_tip(model, np.r_[p0[:2], z], c, [q] + list(SEEDS))
        if err > POS_TOL or tilt > ANG_TOL_DEG or twist > ANG_TOL_DEG:
            raise gt.Halt(f"hang: {z * 1000:.0f} mm unreachable (tip {err * 1000:.1f} mm, fingers {tilt:.1f} deg)")
        model.raw(q, margin=st.MARGIN)
        arc.append(q)
    up, err, *_ = solve_tip(model, np.r_[p0[:2], z_place + RISE], c, [arc[-1]] + list(SEEDS))
    if err > 0.004:
        raise gt.Halt("hang: rise pose unreachable")
    model.raw(up, margin=st.MARGIN)
    lows = [model.lowest_body(q_) for q_ in arc]
    if min(lows) < st.NEAR_CLEAR:
        raise gt.Halt(f"hang: housing {min(lows) * 1000:.0f} mm from the table")
    return dict(base, arc=arc, up=up, top_index=up_n,
                details=dict(base["details"], mode="hang", lift_mm=round(float(z_top - p0[2]) * 1000, 1),
                             place_tip_mm=round(float(z_place) * 1000, 1), waypoints=len(arc)))


LAY_CARRY_CLEAR = 0.015   # lay: carry the hanging tile with its lower end this far above the table, m
LAY_STEP = 0.005          # lay: carry waypoint spacing, m
LAY_RELEASE_DEG = 45      # lay: open the jaws once the arc has tipped the tile to this (90 = standing). Sim 2026-12-01
                          # (demos/flip_loop_sim.py, 4 seeds x 8 cycles): 30 and 45 same, 60 worse, 70 every lay failed


def plan_lay(model, q_rel, side, target_xy, target_axis, tile=(0.030, 0.022, 0.014), grip_in=GRIP_IN,
             release_deg=None):
    """Reset for unattended data collection: the reverse of the hang flip.

    The tile stands on its end where the hang flip let go (jaws at q_rel). Pinch it there again, lift it so it
    hangs on the balls, carry it to stand over target_xy, lower it onto its end and run the flip arc BACKWARDS
    about its robot-side bottom edge, so it lies face down again centred at target_xy with its long side along
    target_axis. The arc uses the ball geometry of the hang pinch (ball PINCH_HEIGHT - PINCH_DROP + BALL_FROM_TIP
    above the table when the tile lies flat), so its last pose is the next flip's pinch pose.
    Returns dict(grab, grab_above, carry, top_index, arc, rise, hover, details) or raises gt.Halt."""
    L, W, T = tile
    h_ball = PINCH_HEIGHT - PINCH_DROP + BALL_FROM_TIP
    lay = plan_flip(model, target_xy, target_axis, tile, grip_in=grip_in, height=h_ball, drop=BALL_FROM_TIP,
                    end_deg=END_DEG, sides=(side,))
    arc = lay["arc"][::-1]                       # standing (90 deg) -> lying (0 deg)
    release_deg = LAY_RELEASE_DEG if release_deg is None else release_deg
    arc = arc[:(END_DEG - release_deg) // STEP_DEG + 1]   # let go here: gravity lays it the rest of the way
    p_rel = model.tip(q_rel)
    _, _, c_old = frame(model, q_rel)
    p90 = model.tip(arc[0])
    c_new = lay["close_dir"]
    if float(c_old @ c_new) < np.cos(np.radians(30)):
        raise gt.Halt("lay: the target turns the jaws more than 30 deg from the release pose")
    z_top = max(p90[2], p_rel[2]) + LAY_CARRY_CLEAR
    pts = []
    n = max(1, int(np.ceil((z_top - p_rel[2]) / LAY_STEP)))
    pts += [(np.r_[p_rel[:2], z], c_old) for z in np.linspace(p_rel[2], z_top, n + 1)[1:]]
    top_index = len(pts)
    d = float(np.linalg.norm(p90[:2] - p_rel[:2]))
    n = max(1, int(np.ceil(d / LAY_STEP)))
    for s in np.linspace(0, 1, n + 1)[1:]:
        c = (1 - s) * c_old + s * c_new
        pts.append((np.r_[(1 - s) * p_rel[:2] + s * p90[:2], z_top], c / np.linalg.norm(c)))
    n = max(1, int(np.ceil((z_top - p90[2]) / LAY_STEP)))
    pts += [(np.r_[p90[:2], z], c_new) for z in np.linspace(z_top, p90[2], n + 1)[1:-1]]
    carry, q = [], q_rel
    for p, c in pts:
        q, err, tilt, twist = solve_tip(model, p, c, [q] + list(SEEDS))
        if err > POS_TOL or tilt > ANG_TOL_DEG or twist > ANG_TOL_DEG:
            raise gt.Halt(f"lay: carry point {np.round(p * 1000).tolist()} mm unreachable (tip {err * 1000:.1f} mm, "
                          f"fingers {tilt:.1f} deg, jaws {twist:.1f} deg)")
        model.raw(q, margin=st.MARGIN)
        carry.append(q)
    carry.append(arc[0])
    grab_above, err, *_ = solve_tip(model, p_rel + [0, 0, ABOVE], c_old, [q_rel] + list(SEEDS))
    if err > 0.004:
        raise gt.Halt("lay: pose above the standing tile unreachable")
    model.raw(grab_above, margin=st.MARGIN)
    lows = [model.lowest_body(q_) for q_ in carry]
    if min(lows) < st.NEAR_CLEAR:
        raise gt.Halt(f"lay: housing {min(lows) * 1000:.0f} mm from the table while carrying")
    rise, err, *_ = solve_tip(model, model.tip(arc[-1]) + [0, 0, RISE], lay["close_dir"], [arc[-1]] + list(SEEDS))
    if err > 0.004:
        raise gt.Halt("lay: rise pose unreachable")
    model.raw(rise, margin=st.MARGIN)
    return dict(grab=q_rel, grab_above=grab_above, carry=carry, top_index=top_index, arc=arc, rise=rise,
                hover=lay["hover"], side=side, close_dir=c_new,
                details=dict(lay["details"], mode="lay", target_mm=(np.asarray(target_xy) * 1000).round(1).tolist(),
                             target_yaw_deg=round(float(np.degrees(np.arctan2(target_axis[1], target_axis[0]))), 1),
                             release_deg=release_deg, carry_mm=round(d * 1000, 1), carry_tip_z_mm=round(float(z_top) * 1000, 1),
                             waypoints=len(carry) + len(arc)))


def lay_in_place_target(model, q_rel, side, axis_xy, tile=(0.030, 0.022, 0.014)):
    """The face-down centre whose lay arc starts exactly where the jaws let go (no carry)."""
    L, W, T = tile
    u = np.asarray(axis_xy, float) / np.linalg.norm(axis_xy)
    w = np.array([-u[1], u[0]])
    h_ball = PINCH_HEIGHT - PINCH_DROP + BALL_FROM_TIP
    return model.tip(q_rel)[:2] - (L / 2 + h_ball) * u + side * w * (W / 2 + PINCH_CLEAR)


def sample_lay_target(model, rng, centre_xy, q_rel, side, tile, grip_in, radius=0.020, yaw_deg=8.0, tries=60):
    """A random face-down pose within radius of centre_xy (long side within yaw_deg of +X) that both the lay and
    the next hang flip can plan. Returns (xy, axis, lay_plan) or raises gt.Halt."""
    reasons = []
    for _ in range(tries):
        r, a = radius * np.sqrt(rng.uniform()), rng.uniform(0, 2 * np.pi)
        xy = np.asarray(centre_xy, float) + r * np.array([np.cos(a), np.sin(a)])
        yaw = np.radians(rng.uniform(-yaw_deg, yaw_deg))
        u = np.array([np.cos(yaw), np.sin(yaw)])
        try:
            lay = plan_lay(model, q_rel, side, xy, u, tile, grip_in)
            plan_hang(model, xy, u, tile, seed=lay["arc"][-1], grip_in=grip_in)
            return xy, u, lay
        except (gt.Halt, ValueError) as exc:
            reasons.append(str(exc)[:80])
    raise gt.Halt(f"no reachable lay target within {radius * 1000:.0f} mm in {tries} tries (e.g. {reasons[:2]})")


BACK_MIN_FRACTION = 0.5   # --loop: the tile counts as face down when at least this much of its footprint looks green
BACK_INSET_MM = 3.0       # ... measured this far inside its outline (edges blur, the jaws can cover a corner)


def back_fraction(model, frame, q, xy, yaw_deg, tile=(0.030, 0.022, 0.014)):
    """Share of the tile's top face (seen by the wrist camera from above) that is its green back. A face-down tile
    shows its green back (about 1); face up it shows the white face (about 0); on its side, a white and green strip.
    Returns (fraction, number of visible pixels)."""
    L, W, T = tile
    view, valid, _ = model.topdown(frame, q, xy, T, half_mm=40)
    hsv = cv2.cvtColor(view, cv2.COLOR_BGR2HSV)
    # real back (2026-11-30 wrist frames, washed out by the table light): hue 54-71, saturation 28-58; white table
    # saturation <= 11. The ivory face is yellower (hue below 35) and paler.
    green = (hsv[..., 0] >= 35) & (hsv[..., 0] <= 95) & (hsv[..., 1] >= 20) & (hsv[..., 2] >= 30)
    # view pixel (u, v) is world x = cx + 40 - v, y = cy + 40 - u (mm): the tile box centred at (40, 40)
    a = np.radians(yaw_deg)
    hl, hw = L * 500 - BACK_INSET_MM, W * 500 - BACK_INSET_MM
    pts = []
    for su, sw in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
        dx = su * hl * np.cos(a) - sw * hw * np.sin(a)
        dy = su * hl * np.sin(a) + sw * hw * np.cos(a)
        pts.append([40 - dy, 40 - dx])
    box = np.zeros(view.shape[:2], np.uint8)
    cv2.fillPoly(box, [np.round(pts).astype(np.int32)], 1)
    inside = (box > 0) & valid
    n = int(inside.sum())
    return (float(green[inside].mean()) if n else 0.0), n


def plan_only(args):
    model = RealArmModel()
    tile = tuple(v / 1000 for v in args.tile)
    spot = np.asarray(args.spot if args.spot is not None else FLIP_SPOT * 1000, float) / 1000
    rows = []
    for dx, dy, yaw in [(0, 0, 0), (0.008, 0, 0), (-0.008, 0, 0), (0, 0.008, 0), (0, -0.008, 0), (0, 0, 8), (0, 0, -8)]:
        a = np.radians(yaw)
        try:
            p = plan_flip(model, spot + [dx, dy], [np.cos(a), np.sin(a)], tile, grip_in=args.grip_in / 1000)
            rows.append({"dx_mm": dx * 1000, "dy_mm": dy * 1000, "yaw_deg": yaw, "ok": True, **p["details"]})
        except gt.Halt as exc:
            rows.append({"dx_mm": dx * 1000, "dy_mm": dy * 1000, "yaw_deg": yaw, "ok": False, "why": str(exc)})
    for r in rows:
        print(json.dumps(r))
    p = plan_flip(model, spot, [1, 0], tile, grip_in=args.grip_in / 1000)
    out = {k: (np.asarray(v).tolist() if k != "details" else v) for k, v in p.items()}
    path = Path(args.save_plan)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1) + "\n")
    print(f"Nominal plan saved to {path}")
    return 0 if all(r["ok"] for r in rows) else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tile", type=float, nargs=3, default=[30.0, 22.0, 14.0], metavar=("LENGTH", "WIDTH", "THICK"))
    ap.add_argument("--spot", type=float, nargs=2, default=None, metavar=("X", "Y"),
                    help="Fixed outline: tile centre lying flat, mm in the table frame (tuned sim spot: "
                         f"{(FLIP_SPOT * 1000).round().tolist()}). Default: no outline, flip the tile where it lies")
    ap.add_argument("--pins-fitted", action="store_true",
                    help="Confirm a round pin is fitted on each jaw tip. In simulation the flip fails with the stock flat pads")
    ap.add_argument("--pinch-cap", type=float, default=PINCH_CAP_PCT, help="Gripper torque cap, percent (5-40)")
    ap.add_argument("--pinch-squeeze", type=int, default=PINCH_SQUEEZE,
                    help="Hold the gripper this many counts past contact (0-60, sim window 15-50). Too much clamps the tile, too little drops it")
    ap.add_argument("--end-deg", type=int, default=END_DEG,
                    help=f"Staged test: lift only this far (multiple of {STEP_DEG}), then lower back down and let go. "
                         f"Default {END_DEG} = full flip")
    ap.add_argument("--grip-in", type=float, default=GRIP_IN * 1000,
                    help=f"mm from the tile's robot-side end to the pinch (4-12, default {GRIP_IN * 1000:g})")
    ap.add_argument("--mode", choices=["arc", "hang"], default="arc",
                    help="arc: lift the near end on an arc about the far edge. hang: lift straight up so the tile swings "
                         "down on the balls (pause to look), then lower it onto its end")
    ap.add_argument("--auto", action="store_true",
                    help="hang mode only: after the start prompts run straight through (no c between steps), with the "
                         "moves joined into continuous motions. SPACE still stops")
    ap.add_argument("--record", action="store_true",
                    help="Save this run as a dataset episode (all cameras + every arm state read); you label it y/n at the end")
    ap.add_argument("--loop", type=int, default=0, metavar="N",
                    help="Unattended data collection, hang mode: N cycles of flip, re-grip check (the automatic "
                         "success label), lay it back down face down, relocate it to a random nearby start pose. "
                         "Every flip and lay-down is recorded as its own episode. Implies --auto. Ends at rest with "
                         "torque off on anything unexpected (or a tile that fell). Someone must stay at SPACE")
    ap.add_argument("--loop-radius", type=float, default=15.0, help="--loop: start poses within this of the first tile, mm")
    ap.add_argument("--loop-yaw", type=float, default=8.0, help=f"--loop: start yaw within +-this, deg (max {YAW_TOL_DEG - 2})")
    ap.add_argument("--seed", type=int, default=None, help="--loop: random seed for the start poses")
    ap.add_argument("--no-record", action="store_true", help="--loop: do not record episodes")
    ap.add_argument("--confirm-steps", action="store_true",
                    help="--loop: keep every c prompt (no --auto), for the first supervised cycles")
    ap.add_argument("--cool-at", type=int, default=50, help="--loop: rest to cool when a motor reaches this, C")
    ap.add_argument("--resume-at", type=int, default=45, help="--loop: resume once all motors are at or below this, C")
    ap.add_argument("--plan-only", action="store_true", help="Plan for the spot and small offsets, no arm and no cameras")
    ap.add_argument("--save-plan", default=str(ROOT / "outputs/flip_tile/plan.json"))
    ap.add_argument("--no-stream", action="store_true")
    setup = st.load_setup()
    ap.add_argument("--wrist-device", default=setup.get("left_wrist_camera"))
    ap.add_argument("--table-calibration", type=Path,
                    default=ROOT / setup["table_calibration"] if setup.get("table_calibration") else None)
    a = ap.parse_args()
    if a.plan_only:
        return plan_only(a)
    if not a.pins_fitted:
        ap.error("the flip only worked in simulation with a round pin on each jaw tip (stock flat pads failed every "
                 "setting). Fit the pins, then pass --pins-fitted. --plan-only needs no pins")
    if a.loop:
        if a.mode != "hang":
            ap.error("--loop needs --mode hang")
        if a.record:
            ap.error("--loop records every cycle by itself; drop --record (or pass --no-record)")
        if not 0 < a.loop_yaw <= YAW_TOL_DEG - 2 or not 0 <= a.loop_radius <= 40:
            ap.error(f"--loop-yaw must be in (0, {YAW_TOL_DEG - 2}] deg and --loop-radius in [0, 40] mm")
        if not 35 <= a.resume_at < a.cool_at <= 53:
            ap.error("need 35 <= --resume-at < --cool-at <= 53 C (the hard stop is 55 C)")
        a.auto = not a.confirm_steps
    if a.auto and a.mode != "hang":
        ap.error("--auto is only for --mode hang")
    if not 4 <= a.grip_in <= 12:
        ap.error("--grip-in must be between 4 and 12 mm")
    if not (STEP_DEG <= a.end_deg <= END_DEG and a.end_deg % STEP_DEG == 0):
        ap.error(f"--end-deg must be a multiple of {STEP_DEG} between {STEP_DEG} and {END_DEG}")
    if not 5 <= a.pinch_cap <= 40:
        ap.error("--pinch-cap must be between 5 and 40 percent")
    if not 0 <= a.pinch_squeeze <= 60:
        ap.error("--pinch-squeeze must be between 0 and 60 counts")
    if not a.wrist_device or not Path(a.wrist_device).exists():
        ap.error(f"left wrist camera {a.wrist_device!r} not found; check configs/stand_setup.json")
    from camera_feeds import overhead_feed, wrist_feed
    from detect_tile import TableView
    a.dry_run, a.grasp, a.open_raw, a.tile_width = False, True, st.OPEN_RAW, a.tile[1]
    a.grip_torque, a.grip_squeeze = a.pinch_cap, 0
    model = RealArmModel()
    view = TableView(a.table_calibration) if a.table_calibration else TableView()
    feeds = (overhead_feed(), wrist_feed(a.wrist_device))
    job = Flip(a, model, view, feeds)
    job.start()
    gui_model = RealArmModel()
    win = "MahjongBot flip tile (c continue, SPACE stop, r release, h return, q quit)"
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
        for f in feeds:
            f.stop()
        cv2.destroyAllWindows()
        if job.client is not None:
            job.client.close()
        print(f"Run folder: {job.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
