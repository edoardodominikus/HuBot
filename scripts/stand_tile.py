"""Stand a flat mahjong tile up on its end with the real left SO-101 (strategy E from simulation).

    .venv/bin/python scripts/stand_tile.py [--tile 33 24 15] [--hold-torque 34]

The tile must lie with its long side pointing at the arm base, about 26 cm from it (the window
shows the spot in green). Steps, each waiting for c:
  1. torque on, move above the tile, align with the wrist camera (fingers down)
  2. open the gripper, lean the fingers back and approach the tile slowly
  3. close firmly, lift 4 cm
  4. carry 4 cm further out while tilting the wrist forward as far as it goes
  5. lower until the tile's foot is just above the table, open, back away: the tile tips onto its end
  6. lift straight up, return via hover_test to rest
SPACE stops (the arm holds), then h = return to rest, r = release torque. Every motion limit
from so101_workspace/configs/motion.json still applies (enforced by arm_server.py).
"""

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import grasp_tile as gt  # noqa: E402
from camera_feeds import overhead_feed, wrist_feed  # noqa: E402
from detect_tile import TableView  # noqa: E402
from real_arm_model import ARM, RealArmModel  # noqa: E402

GRAB_DIST = 0.26          # tile centre distance from the arm base when grabbed, m
PLACE_OUT = 0.04          # stand it this much further out, m
DIST_TOL = 0.015
YAW_TOL_DEG = 12
OPEN_RAW = 2494           # 55 mm jaws
JAW_CLEAR = 0.006         # fixed jaw to tile edge before closing
GRAB_TIP_Z = 0.0065       # jaw contact height above the tile bottom (as in the successful grasp)
LEG_MAX = 700             # split joint moves into legs under the 800-count server limit
MARGIN = 15               # counts inside the reviewed ranges for these poses
TRANSIT_CLEAR = 0.020     # housing/camera and held tile clearance on ordinary moves, m
NEAR_CLEAR = 0.002        # ... on the slow moves at the tile


class Stand(gt.Grasp):
    def __init__(self, args, model, view, feeds):
        super().__init__(args, model, view, feeds)
        self.L, self.W, self.T = (v / 1000 for v in args.tile)
        self.target_world = None
        self.held = None  # (tile centre in gripper frame, tile long axis in gripper frame)
        self.extended = False

    # Geometry ------------------------------------------------------------------
    def radial(self, xy):
        d = np.asarray(xy, float) - self.model.base[:2]
        return d / np.linalg.norm(d), float(np.linalg.norm(d))

    def frames(self, q):
        fixed, moving = self.model.jaw_tips(q, OPEN_RAW)  # open-jaw geometry: well-defined closing direction
        c = moving - fixed
        return fixed, self.model.finger_dir(q), c / np.linalg.norm(c)

    def grip_point(self, q):
        if self.held is None:
            fixed, f, c = self.frames(q)
            return fixed + c * (self.W / 2 + JAW_CLEAR) - f * (self.T / 2)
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
                if tl < min(clear, 0.010) - 0.002:
                    raise gt.Halt(f"{what}: the held tile would come within {tl * 1000:.0f} mm of the table")

    def go(self, q_to, what, clear=TRANSIT_CLEAR, tile=False, **kw):
        """Joint-space move to q_to, split into legs under the move limit, each leg clearance-checked."""
        qa = self.q.copy()
        ra, rb = np.array([self.raw(qa)[j] for j in ARM]), np.array([self.raw(q_to)[j] for j in ARM])
        n = max(1, int(np.ceil(np.abs(rb - ra).max() / LEG_MAX)))
        self.check_leg(qa, q_to, clear, what, tile)
        for k in range(1, n + 1):
            qk = qa + (q_to - qa) * k / n
            r = self.move(self.raw(qk), what if n == 1 else f"{what} ({k}/{n})", **kw)
            if r.get("contact"):
                return r
        return r

    # Planning ------------------------------------------------------------------
    def plan_grab(self, tile_xy, seed):
        r, _ = self.radial(tile_xy)
        # Grip point = fixed-jaw tip + half the tile thickness along the fingers: jaw tips GRAB_TIP_Z above the table.
        target = np.r_[tile_xy, self.T / 2 + GRAB_TIP_Z]
        best = None
        for deg in range(0, 21):
            q, err, ang = self.solve(target, self.finger(deg, r, -1), r, seed if best is None else best[1])
            if err > 0.003 or ang > 3:
                break
            if self.model.lowest_body(q) < NEAR_CLEAR:
                break
            best = (deg, q)
        if best is None:
            raise gt.Halt("no leaning grab pose reachable for this tile position")
        deg, q_grab = best
        f = self.model.finger_dir(q_grab)
        q_app, err, _ = self.solve(target - f * 0.04, self.finger(deg, r, -1), r, q_grab)
        if err > 0.003:
            raise gt.Halt("approach pose unreachable")
        return deg, q_grab, q_app, target

    def plan_place(self, place_xy, r, seed):
        best = None
        q_seed = seed
        for deg in range(30, 96, 2):
            f_goal = self.finger(deg, r, +1)
            b = np.radians(min(deg + 10, 90))
            centre = np.r_[place_xy, (self.L / 2) * np.sin(b) + (self.T / 2) * np.cos(b) + 0.025]
            q, err, ang = self.solve(centre, f_goal, r, q_seed)
            if err > 0.003 or ang > 2:
                if best is not None:
                    break
                continue
            elev = self.elevation(q)
            if best is None or elev > best[3]:
                best = (deg, q, centre, elev)
            q_seed = q
        if best is None:
            raise gt.Halt("no tilted place pose reachable")
        deg, q_tilt, centre, elev = best
        drop = self.tile_lowest(q_tilt) - 0.001
        q_low, err, _ = self.solve(centre - [0, 0, drop], self.model.finger_dir(q_tilt), r, q_tilt, wf=40.0)
        if err > 0.003:
            raise gt.Halt("lowering pose unreachable")
        f = self.model.finger_dir(q_low)
        p_back = self.grip_point(q_low) - f * 0.04 + [0, 0, 0.03]
        q_back, err, _ = self.solve(p_back, f, r, q_low, wf=40.0)
        if err > 0.004:
            raise gt.Halt("back-away pose unreachable")
        return deg, q_tilt, q_low, q_back, elev

    # Sequence ------------------------------------------------------------------
    def wait_for_tile(self):
        line = np.array([-0.106, 0.0]) - self.model.base[:2]
        line /= np.linalg.norm(line)
        spot = self.model.base[:2] + line * GRAB_DIST
        perp = np.array([-line[1], line[0]])
        self.target_world = [np.r_[(spot + su * line * self.L / 2 + sw * perp * self.W / 2) * 1000, self.T * 1000]
                             for su, sw in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        while True:
            tile = self.find_tile()
            xy = np.array([tile["x_mm"], tile["y_mm"]]) / 1000
            r, d = self.radial(xy)
            radial_yaw = np.degrees(np.arctan2(r[1], r[0]))
            yaw_err = abs(((tile["yaw_deg"] - radial_yaw) + 90) % 180 - 90)
            if abs(d - GRAB_DIST) <= DIST_TOL and yaw_err <= YAW_TOL_DEG:
                self.target_world = None
                return tile, xy
            self.gate(f"Tile at ({tile['x_mm']:.0f}, {tile['y_mm']:.0f}) mm is {d * 1000:.0f} mm from the arm base "
                      f"(want {GRAB_DIST * 1000:.0f}) and turned {yaw_err:.0f} deg from pointing at the base (want under "
                      f"{YAW_TOL_DEG}). Move it onto the green outline, long side pointing at the arm base, then press c to check again.")

    def sequence(self):
        tile, xy = self.wait_for_tile()
        r, d = self.radial(xy)
        self.say(f"Tile at ({tile['x_mm']:.0f}, {tile['y_mm']:.0f}) mm, {d * 1000:.0f} mm from the base")
        self.client = gt.ArmClient(self.log)
        if not self.client.hello.get("ok"):
            raise gt.Halt(f"motor server refused: {self.client.hello}")
        start = self.client.hello["pos"]
        self.q = self.model.q(start)
        hover_test = self.poses["hover_test"]["raw"]
        q_ht = self.model.q(hover_test)
        # Plan everything before torque comes on.
        q_hover, e1, _ = self.solve(np.r_[xy, self.T / 2 + 0.08], np.array([0, 0, -1.0]), r, q_ht, wf=20.0)
        lean, q_grab, q_app, grab_target = self.plan_grab(xy, q_hover)
        self.check_path(self.q, q_ht)
        self.check_leg(q_ht, q_hover, TRANSIT_CLEAR, "hover")
        self.check_leg(q_hover, q_app, TRANSIT_CLEAR, "lean back")
        self.check_leg(q_app, q_grab, NEAR_CLEAR, "approach")
        self.gate(f"Plan: grab with the fingers leaning back {lean} deg, then tilt forward to stand it 4 cm further out. "
                  f"Press c to switch torque on and move above the tile.")
        r_on = self.check(self.client.call("enable"), "torque on")
        self.torque_on = True
        self.rest = {j: r_on["pos"][j] for j in ARM}
        lo, hi = self.client.hello["ranges"]["gripper"]
        if r_on["pos"].get("gripper", gt.JAWS_TOUCH) > gt.JAWS_TOUCH + 30:
            self.gripper(lo, "close gripper")
        self.say("Moving to hover_test")
        self.move(hover_test, "move to hover_test", settle=False)
        self.extended = True
        self.say("Moving above the tile")
        self.go(q_hover, "move above the tile")
        z_h = self.T / 2 + 0.08
        t = self.align(z_h, gt.ALIGN_MAX_MM, iters=4)
        xy = np.array([t["x_mm"], t["y_mm"]]) / 1000
        r, d = self.radial(xy)
        lean, q_grab, q_app, grab_target = self.plan_grab(xy, self.q)
        self.check_leg(self.q, q_app, TRANSIT_CLEAR, "lean back")
        self.check_leg(q_app, q_grab, NEAR_CLEAR, "approach")
        self.snapshot("aligned")
        self.gate(f"Aligned ({self.offset_mm:.1f} mm). Press c to open the gripper and lean back to the grab pose.")
        g = self.gripper(OPEN_RAW, "open gripper")
        self.grip_raw = g["pos"]
        self.go(q_app, "lean back")
        g_cfg = self.client.hello["grasp"]
        contact = {"joints": gt.CONTACT_JOINTS, "delta": g_cfg["contact_lag_delta_raw"]}
        rr = self.go(q_grab, "approach the tile", clear=NEAR_CLEAR, speed=g_cfg["descend_speed_raw_per_s"], contact=contact)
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
        self.say(f"Gripping (gripper at {g['pos']}). Lifting 4 cm.")
        q_lift, err, _ = self.solve(self.grip_point(self.q) + [0, 0, 0.04], self.model.finger_dir(self.q), r, self.q, wf=40.0)
        self.go(q_lift, "lift", clear=NEAR_CLEAR, tile=True, speed=g_cfg["descend_speed_raw_per_s"])
        place_xy = xy + r * PLACE_OUT
        tilt, q_tilt, q_low, q_back, elev = self.plan_place(place_xy, r, self.q)
        self.check_leg(self.q, q_tilt, 0.010, "carry and tilt", tile=True)
        self.snapshot("lifted")
        self.gate(f"Holding the tile. Press c to carry it 4 cm out and tilt forward {tilt} deg (tile about {elev:.0f} deg "
                  f"from flat; it tips upright past about {np.degrees(np.arctan2(self.L, self.T)):.0f}).")
        self.go(q_tilt, "carry and tilt", clear=0.010, tile=True, speed=40)
        self.check_leg(self.q, q_low, NEAR_CLEAR, "lower", tile=True)
        rr = self.go(q_low, "lower to the table", clear=NEAR_CLEAR, tile=True,
                     speed=g_cfg["descend_speed_raw_per_s"], contact=contact)
        if rr.get("contact"):
            self.say(f"Tile foot touched the table: {rr.get('reason')}")
        self.snapshot("before_release")
        self.gate("Tile foot at the table. Press c to open the gripper and back away (the tile should tip onto its end).")
        g = self.gripper(OPEN_RAW, "open gripper")
        self.grip_raw = g["pos"]
        self.held = None
        self.go(q_back, "back away", clear=NEAR_CLEAR, speed=g_cfg["descend_speed_raw_per_s"])
        time.sleep(1.0)
        self.snapshot("released")
        self.gate("Released. Look at the tile: standing? Press c to return to rest.")
        self.home("stand attempt complete")

    def home(self, why):
        """Lift straight up keeping the wrist angle, then back via hover_test to rest."""
        self.say("Returning to rest" + (f" ({why})" if why else ""))
        lo = self.client.hello["ranges"]["gripper"][0]
        r, _ = self.radial(self.model.tip(self.q)[:2])
        f = self.model.finger_dir(self.q)
        q_up, err, _ = self.solve(self.grip_point(self.q) + [0, 0, 0.06], f, r, self.q, wf=40.0)
        if err < 0.005:
            self.go(q_up, "lift straight up", clear=0.0)
        try:
            self.gripper(lo, "close gripper")
        except gt.Halt:
            pass
        self.go(self.model.q(self.poses["hover_test"]["raw"]), "move to hover_test")
        self.move(self.rest, "move to rest")
        self.extended = False
        self.release()

    def go_home(self, why=""):  # used by stop handling and automatic returns
        self.home(why)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tile", type=float, nargs=3, default=[33.0, 24.0, 15.0], metavar=("LENGTH", "WIDTH", "THICK"),
                    help="Tile size in mm")
    ap.add_argument("--hold-torque", type=float, default=34.0,
                    help="Gripper torque cap while holding, percent (sim used about 34%%; server caps at its approved limit)")
    a = ap.parse_args()
    a.dry_run, a.grasp, a.auto, a.open_raw, a.tile_width, a.grip_torque, a.grip_squeeze = False, True, False, OPEN_RAW, a.tile[1], a.hold_torque, 0
    if not 5 <= a.hold_torque <= 50:
        ap.error("--hold-torque must be between 5 and 50 percent")
    model = RealArmModel()
    view = TableView()
    feeds = (overhead_feed(), wrist_feed())
    job = Stand(a, model, view, feeds)
    job.start()
    gui_model = RealArmModel()
    win = "MahjongBot stand tile (c continue, SPACE stop, r release, h return, q quit)"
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


if __name__ == "__main__":
    main()
