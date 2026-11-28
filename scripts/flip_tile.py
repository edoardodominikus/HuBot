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
  1. put the tile face down on the green outline (long side along the arrow)
  2. torque on, move above the tile, align with the wrist camera
  3. open the gripper, move above the robot-side end, lower the jaws either side of it
  4. close lightly: contact at a low torque cap, then hold only --pinch-squeeze counts past it
  5. lift the near end on the arc (60 counts/s); the far edge stays on the table

NEEDS JAW PINS: in simulation the flip only works with a small round pin on each jaw tip
(src/xlerobot_mahjong/robot.py add_jaw_pins). The stock flat pads clamp or drop the tile.
A real run refuses to start without --pins-fitted.
  6. open, rise straight up, look at the tile, return to rest
SPACE stops (the arm holds), then h = return to rest, r = release torque. Every motion limit
from so101_workspace/configs/motion.json still applies (enforced by arm_server.py).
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
from real_arm_model import ARM, CPR, GRIPPER_RAW_ZERO, RealArmModel  # noqa: E402

# Tile centre lying flat (m, table frame). Mirror of the tuned sim spot of the right arm,
# (-0.082, -0.210): it then stands at about (-0.060, +0.210). Closer to the robot the
# camera mount hits the shoulder in sim; toward the side the outer jaw reaches the
# neighbouring player's hand.
FLIP_SPOT = np.array([-0.082, 0.210])
YAW_TOL_DEG = 12          # tile long side within this of +X
SPOT_TOL = 0.012          # tile centre within this of the outline before planning, m
GRIP_IN = 0.010           # pinch this far in from the robot-side end, m (sim pinch.grip_in_m)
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
ARC_SPEED = 60            # counts/s cap on every arc leg (approved streaming limit 100)
PINCH_CAP_PCT = 20.0      # gripper torque cap while finding contact, percent
PINCH_SQUEEZE = 25        # hold the gripper goal this many counts past the contact point (sim window 15-50)
POS_TOL = 0.002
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
              height=PINCH_HEIGHT, clear=PINCH_CLEAR, step_deg=STEP_DEG, end_deg=END_DEG, drop=PINCH_DROP, sides=(1, -1)):
    """Joint poses for the flip of a flat tile centred at centre_xy whose long side points along axis_xy
    (toward the far edge that stays on the table). Tries the fixed jaw on either side of the tile.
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
                    - drop * z + offset)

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
            hover, err3, *_ = solve_tip(model, np.r_[centre_xy, T + gt.HOVER_ABOVE], c, [above] + seeds0)
            if max(err, err2) > 0.004:
                raise gt.Halt("approach or rise pose unreachable")
            if err3 > 0.004:      # align from above the pinch point instead of the tile centre
                hover = above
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
                                     hinge_m=hinge.round(4).tolist()))
        except (gt.Halt, ValueError) as exc:
            reasons.append(f"fixed jaw on side {side:+d}: {exc}")
    raise gt.Halt("no flip plan: " + "; ".join(reasons))


class Flip(st.Stand):
    def __init__(self, args, model, view, feeds):
        super().__init__(args, model, view, feeds)
        self.spot = np.asarray(args.spot, float) / 1000

    def outline(self):
        u, w = np.array([1.0, 0]), np.array([0, 1.0])
        return [np.r_[(self.spot - self.ov_to_arm + su * u * self.L / 2 + sw * w * self.W / 2) * 1000, self.T * 1000]
                for su, sw in ((-1, -1), (1, -1), (1, 1), (-1, 1))]

    def wait_for_tile(self):
        self.target_world = self.outline()
        try:
            while not self.stop_requested:
                frame_ = self.overhead.wait_newer(time.monotonic(), timeout=5)
                tiles, _ = gt.detect(self.view.warp(frame_))
                ready, tile = False, None
                if tiles:
                    tiles.sort(key=lambda t: np.linalg.norm(np.array([t["x_mm"], t["y_mm"]]) / 1000 + self.ov_to_arm - self.spot))
                    tile = tiles[0]
                    xy = np.array([tile["x_mm"], tile["y_mm"]]) / 1000 + self.ov_to_arm
                    yaw_err = abs((tile["yaw_deg"] + 90) % 180 - 90)
                    off = float(np.linalg.norm(xy - self.spot))
                    ready = off <= SPOT_TOL and yaw_err <= YAW_TOL_DEG
                    self.status = (f"Tile {off * 1000:.0f} mm from the outline, turned {yaw_err:.0f} deg"
                                   + ("" if ready else " | lay it FACE DOWN on the green outline"))
                else:
                    self.status = "Looking for a flat tile. Lay it face down on the green outline."
                self.tiles_overhead = tiles[:1]
                self.prompt = "Placement ready. Press c to plan the flip." if ready else None
                self.prompt_keys = ("c",) if ready else ()
                try:
                    key = self.keys.get(timeout=0.2)
                except queue.Empty:
                    continue
                if key == "stop" or self.stop_requested:
                    break
                if ready and key == "c":
                    self.log({"overhead_tile": {k: tile[k] for k in ("x_mm", "y_mm", "yaw_deg", "size_mm")}})
                    return tile, xy
            raise gt.Halt("stop pressed")
        finally:
            self.prompt, self.prompt_keys, self.target_world = None, (), None

    def tile_axis(self, yaw_deg):
        a = np.radians(yaw_deg)
        u = np.array([np.cos(a), np.sin(a)])
        u = u if u[0] >= 0 else -u   # far edge away from the robot
        if np.degrees(np.arccos(np.clip(u[0], -1, 1))) > YAW_TOL_DEG:
            raise gt.Halt(f"tile is turned {yaw_deg:.0f} deg; lay its long side along the arrow")
        return u

    def sequence(self):
        tile, xy = self.wait_for_tile()
        u = self.tile_axis(tile["yaw_deg"])
        q_ht = self.model.q(self.poses["hover_test"]["raw"])
        self.wait_for_clear_start(q_ht)
        plan = plan_flip(self.model, xy, u, (self.L, self.W, self.T), seed=q_ht)
        self.log({"plan_overhead": plan["details"]})
        self.check_route(self.q, plan["hover"], "hover")
        self.gate(f"Plan: pinch the robot-side end lightly and lift it {END_DEG} deg about the far edge. "
                  f"Press c to switch torque on and move above the tile.")
        self.torque_up(q_ht)
        self.travel(plan["hover"], "move above the tile")
        lo = self.client.hello["ranges"]["gripper"][0]
        t = self.align(self.T + gt.HOVER_ABOVE, gt.ALIGN_MAX_MM, iters=4, tile_size_mm=(self.L * 1000, self.W * 1000))
        xy = np.array([t["x_mm"], t["y_mm"]]) / 1000
        u = self.tile_axis(t["yaw_deg"])
        plan = plan_flip(self.model, xy, u, (self.L, self.W, self.T), seed=self.q)
        self.log({"plan_wrist": plan["details"], "tile_wrist_mm": [t["x_mm"], t["y_mm"], t["yaw_deg"]]})
        self.snapshot("aligned")
        self.gate(f"Aligned ({self.offset_mm:.1f} mm). Press c to open the gripper and move above the robot-side end.")
        self.go(plan["above"], "above the robot-side end", clear=st.NEAR_CLEAR, gripper=st.OPEN_RAW)
        g_cfg = self.client.hello["grasp"]
        contact = {"joints": gt.CONTACT_JOINTS, "delta": g_cfg["contact_lag_delta_raw"]}
        rr = self.descend(plan["pinch"], "lower the jaws beside the tile", clear=st.NEAR_CLEAR,
                          speed=g_cfg["descend_speed_raw_per_s"], contact=contact)
        if rr.get("contact"):
            self.say(f"Contact while lowering ({rr.get('reason')}): a jaw may be on the tile.")
            self.gate("Look at the jaws. Press c to rise and return to rest.")
            self.go(plan["above"], "rise", clear=st.NEAR_CLEAR)
            return self.home("contact while lowering")
        self.snapshot("at_pinch")
        cap = round(self.a.pinch_cap * 10)
        self.gate(f"Jaws either side of the tile. Press c to close LIGHTLY (cap {self.a.pinch_cap:.0f}%, "
                  f"then hold {self.a.pinch_squeeze} counts past contact).")
        g = self.gripper(lo, "find contact", torque_limit=cap)
        if not (g["stalled"] and g["pos"] > gt.JAWS_TOUCH + 25):
            self.say(f"Missed: the jaws closed to {g['pos']}.")
            self.gripper(st.OPEN_RAW, "open gripper")
            self.go(plan["above"], "rise", clear=st.NEAR_CLEAR)
            return self.home("missed")
        goal = max(lo, g["pos"] - self.a.pinch_squeeze)
        h = self.gripper(goal, "light pinch", torque_limit=cap)
        self.grip_raw = h["pos"]
        self.log({"pinch": {"contact": g["pos"], "goal": goal, "pos": h["pos"], "cap": cap,
                            "contact_rad": (g["pos"] - GRIPPER_RAW_ZERO) / CPR}})
        self.gate(f"Pinching (contact {g['pos']}, holding at {h['pos']}). Press c to lift the near end "
                  f"{END_DEG} deg on the arc ({len(plan['arc']) - 1} slow steps).")
        rec = st.ClipRecorder(self.out, "flip", (self.overhead, self.wrist), self.log)
        try:
            legs = [st.leg(q, clear=st.NEAR_CLEAR, cap=ARC_SPEED, margin=st.MARGIN) for q in plan["arc"][1:]]
            legs[-1]["settle"] = True
            self.flow(legs, "flip arc")
            self.snapshot("standing_held")
            self.gate("The tile should stand in the jaws, face toward the robot. Press c to open and rise.")
            self.grip_raw = self.gripper(st.OPEN_RAW, "open gripper")["pos"]
            self.go(plan["up"], "rise off the tile", clear=st.NEAR_CLEAR, speed=st.NEAR_SPEED)
        finally:
            rec.stop()
        self.snapshot("released")
        self.gate("Look at the tile: standing, face toward the robot? Press c to return to rest.")
        self.home("flip attempt complete")


def plan_only(args):
    model = RealArmModel()
    tile = tuple(v / 1000 for v in args.tile)
    spot = np.asarray(args.spot, float) / 1000
    rows = []
    for dx, dy, yaw in [(0, 0, 0), (0.008, 0, 0), (-0.008, 0, 0), (0, 0.008, 0), (0, -0.008, 0), (0, 0, 8), (0, 0, -8)]:
        a = np.radians(yaw)
        try:
            p = plan_flip(model, spot + [dx, dy], [np.cos(a), np.sin(a)], tile)
            rows.append({"dx_mm": dx * 1000, "dy_mm": dy * 1000, "yaw_deg": yaw, "ok": True, **p["details"]})
        except gt.Halt as exc:
            rows.append({"dx_mm": dx * 1000, "dy_mm": dy * 1000, "yaw_deg": yaw, "ok": False, "why": str(exc)})
    for r in rows:
        print(json.dumps(r))
    p = plan_flip(model, spot, [1, 0], tile)
    out = {k: (np.asarray(v).tolist() if k != "details" else v) for k, v in p.items()}
    path = Path(args.save_plan)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1) + "\n")
    print(f"Nominal plan saved to {path}")
    return 0 if all(r["ok"] for r in rows) else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tile", type=float, nargs=3, default=[30.0, 22.0, 14.0], metavar=("LENGTH", "WIDTH", "THICK"))
    ap.add_argument("--spot", type=float, nargs=2, default=(FLIP_SPOT * 1000).tolist(), metavar=("X", "Y"),
                    help="Tile centre lying flat, mm in the table frame (default %(default)s)")
    ap.add_argument("--pins-fitted", action="store_true",
                    help="Confirm a round pin is fitted on each jaw tip. In simulation the flip fails with the stock flat pads")
    ap.add_argument("--pinch-cap", type=float, default=PINCH_CAP_PCT, help="Gripper torque cap, percent (5-40)")
    ap.add_argument("--pinch-squeeze", type=int, default=PINCH_SQUEEZE,
                    help="Hold the gripper this many counts past contact (0-60, sim window 15-50). Too much clamps the tile, too little drops it")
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
    if not 5 <= a.pinch_cap <= 40:
        ap.error("--pinch-cap must be between 5 and 40 percent")
    if not 0 <= a.pinch_squeeze <= 60:
        ap.error("--pinch-squeeze must be between 0 and 60 counts")
    if not a.wrist_device or not Path(a.wrist_device).exists():
        ap.error(f"left wrist camera {a.wrist_device!r} not found; check configs/stand_setup.json")
    from camera_feeds import overhead_feed, wrist_feed
    from detect_tile import TableView
    a.dry_run, a.grasp, a.open_raw, a.tile_width = False, True, st.OPEN_RAW, a.tile[1]
    a.grip_torque, a.grip_squeeze, a.auto, a.record = a.pinch_cap, 0, False, False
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
            elif k in (ord("c"), ord("r"), ord("h")):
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
        for f in feeds:
            f.stop()
        cv2.destroyAllWindows()
        if job.client is not None:
            job.client.close()
        print(f"Run folder: {job.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
