"""Move one standing tile with a front and back pinch: hand removal, insertion, discard.

    source and target   centres (table mm) of a standing tile, face toward HuBot
    dry_run=True        go above the source and the target only: never below ABOVE_Z_MM, never touch the gripper

A discard is this move followed by a tip over push. The push is NOT here: it needs HuPush's sag trim and footprint
choice (scripts/hu_push.py). Without the trim the first real push stopped itself (2026-12-16).

NOT COMMISSIONED and not wired to any button or command line: no real arm has run this. It is a grasp_tile.Grasp, so
the gates, the stop key, contact checks, temperature limit and release behave as in every other run, and the motor
server's approved limits apply unchanged. The caller must supply the positions as MEASURED (scripts/hand_row for the
hand) and must verify the result with the camera afterwards: finishing without a stop is not success.
"""

from datetime import datetime

import cv2
import numpy as np

from scripts import grasp_tile as gt
from scripts import hand_pick, hu_push
from scripts.real_arm_model import ARM

DESCEND_MM = (48.0, 41.0, 34.0, 27.0, hand_pick.PINCH_Z_MM)   # contact checked steps beside the tile
PLACE_GAP_MM = 1.0          # the tile is let go this far above the table
TRAVEL_LOW_MM = 56.0        # jaw tips never lower than this while a tile crosses other tiles (bottom 5 mm over them)
GRIP_TORQUE_PCT = 15.0      # as grasp_tile's default pick
SQUEEZE_RAW = 15


class HandMove(gt.Grasp):
    def __init__(self, args, model, view, feeds, *, source_mm, target_mm, neighbours_mm=(), other=None):
        args.selected, args.place_mm = None, None
        super().__init__(args, model, view, feeds)
        old = self.out
        self.out = gt.runs_dir() / f"{datetime.now():%Y%m%d-%H%M%S}-handmove-{self.arm}{'-dry' if args.dry_run else ''}"
        self.out.mkdir(parents=True, exist_ok=True)
        try:
            old.rmdir()
        except OSError:
            pass
        self.setup(source_mm, target_mm, neighbours_mm, other)

    def setup(self, source_mm, target_mm, neighbours_mm, other):
        self.source, self.target = np.asarray(source_mm, float), np.asarray(target_mm, float)
        self.neighbours, self.other = list(neighbours_mm), other
        self.top_m = hand_pick.TALL_MM / 1000
        self.holding = False
        self.completed = False

    # Checked travel ---------------------------------------------------------------------------------------------
    def clear(self, qa, qb, what, low_mm):
        self.check_path(qa, qb, low_ok_mm=low_mm)
        if self.other is not None:
            try:
                self.other.check_path(qa, qb, what)
            except ValueError as exc:
                raise gt.Halt(str(exc)) from exc

    def go(self, raw, what, low_mm=TRAVEL_LOW_MM, **kw):
        self.clear(self.q, self.model.q(raw), what, low_mm)
        return self.move(raw, what, **kw)

    def step_to(self, z_mm, xy_mm, what, contact=True):
        """One slow straight step with the tip held over xy_mm. A contact while going down stops the run."""
        q, _ = self.plan(np.r_[xy_mm, z_mm] / 1000)
        if self.other is not None:
            self.clear(self.q, q, what, min(z_mm, self.tip_mm()[2]))
        r = self.move_tip_z(z_mm / 1000, what, slow=True, contact=contact, xy=np.asarray(xy_mm) / 1000)
        if r.get("contact"):
            raise gt.Halt(f"{what}: contact at {self.tip_mm()[2]:.0f} mm: {r.get('reason')}")

    # Sequence ---------------------------------------------------------------------------------------------------
    def plans(self):
        """Both ends planned before torque goes on. Halt with the reason when either can not be done."""
        out = []
        for name, centre, near in (("source", self.source, self.neighbours), ("target", self.target, self.neighbours)):
            p = hand_pick.plan_pinch(self.model, centre, near, self.other)
            if not p.ok:
                raise gt.Halt(f"{name} ({centre[0]:.0f}, {centre[1]:.0f}) mm: {p.reason}")
            out.append(p)
        return out

    def sequence(self):
        dry = self.a.dry_run
        self.snapshot("start")
        take, put = self.plans()
        self.log({"hand_move": dict(source=self.source.tolist(), target=self.target.tolist(),
                                    take=vars(take), put=vars(put))})
        mid_source = np.asarray(self.model.tip(self.model.q(take.raw_grip)))[:2] * 1000   # fixed tip at the grip
        mid_target = np.asarray(self.model.tip(self.model.q(put.raw_grip)))[:2] * 1000
        self.gate(f"Take the standing tile at ({self.source[0]:.0f}, {self.source[1]:.0f}) mm to "
                  f"({self.target[0]:.0f}, {self.target[1]:.0f}) mm with the {self.arm.upper()} arm "
                  f"({'DRY RUN, nothing is touched' if dry else 'REAL'}). Press c to switch torque on.")
        self.client = self.motor_client()
        if not self.client.hello.get("ok"):
            raise gt.Halt(f"motor server refused: {self.client.hello}")
        self.q = self.model.q(self.client.hello["pos"])
        hover = self.poses["hover_test"]["raw"]
        self.clear(self.q, self.model.q(hover), "move to hover_test", 40.0)
        self.clear(self.model.q(hover), self.model.q(take.raw_above), "move above the source", 40.0)
        r = self.check(self.client.call("enable"), "torque on")
        self.torque_on, self.extended = True, True
        self.rest = {j: r["pos"][j] for j in ARM}
        lo, hi = self.client.hello["ranges"]["gripper"]
        self.go(hover, "move to hover_test", low_mm=40.0, settle=False)
        self.go(take.raw_above, "move above the source", low_mm=40.0)
        self.snapshot("above_source")
        if dry:
            self.gate("DRY RUN: the jaw tips are 25 mm over the source tile. Check by eye that they straddle it front "
                      "and back, then press c.")
            self.go(put.raw_above, "move above the target", low_mm=40.0)
            self.snapshot("above_target")
            self.gate("DRY RUN: the jaw tips are over the target. Check by eye, then press c to return to rest.")
            self.go_home("dry run complete")
            return
        self.gripper(take.open_raw, "open gripper")
        self.gate("Jaws open. Check one finger is in front of the tile and one behind it. Press c to go down.")
        for z in DESCEND_MM:
            self.step_to(z, mid_source, f"down beside the tile to {z:.0f} mm")
        g = self.gripper(lo, "close gripper", torque_limit=round(GRIP_TORQUE_PCT * 10))
        self.holding = bool(g.get("stalled")) and g["pos"] > self.jaws_touch + 25
        self.log({"grip": g, "holding": self.holding})
        self.snapshot("closed")
        if not self.holding:
            self.gripper(take.open_raw, "open gripper")
            self.step_to(hand_pick.ABOVE_Z_MM, mid_source, "rise", contact=False)
            raise gt.Halt(f"missed: the jaws closed to {g['pos']}")
        self.gripper(max(lo, g["pos"] - SQUEEZE_RAW), "set holding squeeze")
        self.step_to(hand_pick.CARRY_Z_MM, mid_source, "lift the tile straight up", contact=False)
        self.snapshot("lifted")
        self.gate("Tile lifted clear. Check the neighbours did not move. Press c to carry it.")
        self.go(put.raw_carry, "carry to the target")
        self.gate("Above the target. Press c to set the tile down.")
        for z in (48.0, 34.0, hand_pick.PINCH_Z_MM + PLACE_GAP_MM):
            self.step_to(z, mid_target, f"set down to {z:.0f} mm")
        self.gripper(put.open_raw, "open gripper")
        self.holding = False
        self.step_to(hand_pick.ABOVE_Z_MM, mid_target, "rise off the tile", contact=False)
        self.snapshot("placed")
        self.go_home("tile moved")
        self.completed = True


FLAT_DOWN_MM = (45.0, 34.0, 24.0, 15.0, hand_pick.FLAT_Z_MM)
FLAT_SET_MM = (45.0, 30.0, 18.0, hand_pick.FLAT_Z_MM + PLACE_GAP_MM)


class FlatTake(HandMove):
    """Take a tile lying face up (long side along table x, as after a push) to a discard cell, width grip.

    source_mm and yaw come from the operator's two clicks on the overhead picture. At both ends the wrist camera
    lines up the printed layout to remove the arm model's error. NOT COMMISSIONED: no real arm has run this."""

    def __init__(self, args, model, view, feeds, *, source_mm, yaw_deg, target_mm, neighbours_mm=(), other=None):
        # Never import flip_tile at the top: it loads the motor code under a second name, and the website's status
        # poll loads this file, so every flip was refused (2026-12-17). flip_module keeps one copy.
        from scripts.web_flip import flip_module
        self.ft = flip_module()
        self.yaw = float(yaw_deg)
        super().__init__(args, model, view, feeds, source_mm=source_mm, target_mm=target_mm,
                         neighbours_mm=neighbours_mm, other=other)

    def setup(self, source_mm, target_mm, neighbours_mm, other):
        super().setup(source_mm, target_mm, neighbours_mm, other)
        self.shift = None           # table minus model, mm, from the printed layout
        self.held_local = None      # corners of the held tile in the gripper frame, set when the jaws close

    def plan_end(self, name, xy, yaw, shift=(0.0, 0.0), held=False):
        near = [np.asarray(n, float) - shift for n in self.neighbours]
        p = hand_pick.plan_flat(self.model, xy, yaw, near, self.other, held=held)
        if not p.ok:
            raise gt.Halt(f"{name} ({xy[0]:.0f}, {xy[1]:.0f}) mm: {p.reason}")
        return p

    def plans(self):
        take = self.plan_end("tile", self.source, self.yaw)
        put = self.plan_end("cell", self.target, 0.0, held=True)
        self.clear(self.model.q(take.raw_carry), self.model.q(put.raw_carry), "carry to the cell", TRAVEL_LOW_MM)
        return take, put

    def hide(self, tile_mm):
        """Image polygons of the tiles in the wrist view (not printed ink): the taken tile and the standing row."""
        boxes = [] if tile_mm is None else [(np.asarray(tile_mm, float), 19.0, 15.0, hand_pick.THICK_MM + 2)]
        boxes += [(np.asarray(n, float), 11.0, 15.0, hand_pick.TALL_MM + 3) for n in self.neighbours]
        polys = []
        for c, hx, hy, top in boxes:
            c = c - (np.zeros(2) if self.shift is None else self.shift)
            px = hu_push.image_points(self.model, self.q, [[c[0] + sx * hx, c[1] + sy * hy, z]
                                                           for sx in (-1, 1) for sy in (-1, 1) for z in (0.0, top)])
            if px is not None:
                polys.append(cv2.convexHull(np.round(px).astype(np.int32)).reshape(-1, 2))
        return polys

    def remember_held(self, raw):
        """Where the tile sits in the jaws, so that it can be hidden from the camera check while carried. Only one
        jaw moves, so the closed tile lies against the fixed ball, wherever it lay before."""
        fixed, moving = self.model.jaw_tips(self.q, raw)
        u = np.r_[(moving - fixed)[:2], 0]
        u /= np.linalg.norm(u)                  # across the tile's 22 mm
        v = np.array([-u[1], u[0], 0])          # along its 30 mm
        c = fixed + u * (hand_pick.BALL_MM[self.arm] + hand_pick.WIDE_MM / 2) / 1000
        corners = np.array([np.r_[(c + u * su * 0.016 + v * sv * 0.020)[:2], z] for su in (-1, 1) for sv in (-1, 1)
                            for z in (-0.004, (hand_pick.THICK_MM + 4) / 1000)])
        _, R = self.model.gripper_pose(self.q)
        self.held_local = (corners - self.model.tip(self.q)) @ R

    def held_polygon(self):
        _, R = self.model.gripper_pose(self.q)
        px = self.model.project(self.q, self.model.tip(self.q) + self.held_local @ R.T)
        return cv2.convexHull(np.round(px).astype(np.int32)).reshape(-1, 2)

    def line_up(self, name, table_mm, tile_mm):
        """Model frame xy to command so that the jaws are over table_mm."""
        frame = self.wrist_frame(f"{name}_layout")
        # a held tile is in the jaws, not on the table: hide it where it is
        polys = self.hide(None) + [self.held_polygon()] if self.holding else self.hide(tile_mm)
        try:
            model_xy, info = gt.destination_check(self.model, frame, self.q, table_mm, polys, self.shift)
        except ValueError as exc:
            self.log({"take_layout_refused": dict(end=name, reason=str(exc))})
            raise gt.Halt(f"{name}: {exc}" + (". Holding the tile" if self.holding else "")) from exc
        self.shift = np.asarray(table_mm, float) - model_xy
        self.log({"take_layout": dict(info, end=name, model_shift_mm=self.shift.round(1).tolist())})
        self.say(f"Wrist camera: {name} lined up with the printed layout "
                 f"({np.linalg.norm(self.shift):.0f} mm correction)")
        return np.asarray(model_xy, float)

    def tip_xy(self, raw):
        return np.asarray(self.model.tip(self.model.q(raw)))[:2] * 1000

    def sequence(self):
        dry = self.a.dry_run
        self.snapshot("start")
        take, put = self.plans()
        self.log({"flat_take": dict(source=self.source.tolist(), yaw=self.yaw, target=self.target.tolist(),
                                    take=vars(take), put=vars(put))})
        self.gate(f"TAKE A TILE, {self.arm.upper()} arm{' (DRY RUN: nothing is touched)' if dry else ''}: the face "
                  f"up tile at ({self.source[0]:.0f}, {self.source[1]:.0f}) mm to the cell at ({self.target[0]:.0f}, "
                  f"{self.target[1]:.0f}) mm. That cell and the cells beside it must be empty. Keep hands clear. "
                  "Press c to switch torque on.")
        self.client = self.motor_client()
        if not self.client.hello.get("ok"):
            raise gt.Halt(f"motor server refused: {self.client.hello}")
        self.q = self.model.q(self.client.hello["pos"])
        hover = self.poses["hover_test"]["raw"]
        self.clear(self.q, self.model.q(hover), "move to hover_test", 40.0)
        self.clear(self.model.q(hover), self.model.q(take.raw_above), "move above the tile", 40.0)
        r = self.check(self.client.call("enable"), "torque on")
        self.torque_on, self.extended = True, True
        self.rest = {j: r["pos"][j] for j in ARM}
        lo, hi = self.client.hello["ranges"]["gripper"]
        if self.arm == "left":      # the balls: no close, not even go_home's, presses them into each other
            lo = max(lo, self.ft.BALL_CLOSE_RAW)    # a copy: a held connection keeps its own limits for later runs
            self.client.hello = dict(self.client.hello,
                                     ranges=dict(self.client.hello["ranges"], gripper=[lo, hi]))
        floor = max(lo, self.ft.TILE_GRIP_MIN_RAW) if self.arm == "left" else lo    # the balls' reference grip
        if r["pos"].get("gripper", lo) > lo + 30:
            self.gripper(floor, "close the jaws")
        self.go(hover, "move to hover_test", low_mm=40.0, settle=False)
        self.go(take.raw_above, "move above the tile", low_mm=40.0, near_ok="last")     # line_up() measures next
        take = self.plan_end("tile", self.line_up("tile", self.source, self.source), self.yaw, self.shift)
        self.go(take.raw_above, "correct over the tile", low_mm=40.0)
        self.snapshot("above_source")
        if dry:
            self.gate("DRY RUN: the closed jaws are 25 mm over the tile. Check by eye that they are over its middle, "
                      "then press c.")
            self.go(put.raw_above, "move above the cell", low_mm=40.0, near_ok="last")
            put = self.plan_end("cell", self.line_up("cell", self.target, None), 0.0, self.shift, held=True)
            self.go(put.raw_above, "correct over the cell", low_mm=40.0)
            self.snapshot("above_target")
            self.gate("DRY RUN: the jaws are over the cell. Check by eye, then press c to return to rest.")
            self.go_home("dry run complete")
            self.completed = True
            return
        self.gripper(take.open_raw, "open gripper")
        self.gate("Jaws open. Check they straddle the tile's 22 mm width and clear the standing tiles. "
                  "Press c to go down.")
        xy = self.tip_xy(take.raw_grip)
        for z in FLAT_DOWN_MM:
            self.step_to(z, xy, f"down beside the tile to {z:.0f} mm")
        cap = round(self.ft.PINCH_CAP_PCT * 10)
        g = self.gripper(floor, "close gripper", torque_limit=cap)
        if g.get("stalled") and g["pos"] > self.jaws_touch + 25:
            g = self.gripper(max(floor, g["pos"] - self.ft.PINCH_SQUEEZE), "set holding squeeze", torque_limit=cap)
        self.holding = True         # at the width limit only the camera and the operator can tell (flip_tile)
        self.remember_held(g["pos"])
        self.log({"grip": g, "width_limit": floor})
        self.snapshot("closed")
        self.step_to(hand_pick.FLAT_CARRY_Z_MM, xy, "lift the tile straight up", contact=False)
        self.snapshot("lifted")
        self.gate(f"Is the tile in the jaws (they closed to {g['pos']}) and did the standing tiles stay? "
                  "Press c to carry it. If not, press STOP, then return to rest.")
        self.go(put.raw_carry, "carry to the cell", near_ok="last")
        put = self.plan_end("cell", self.line_up("cell", self.target, None), 0.0, self.shift, held=True)
        self.go(put.raw_carry, "correct over the cell")
        self.gate("Above the cell. Press c to set the tile down.")
        xy = self.tip_xy(put.raw_grip)
        for z in FLAT_SET_MM:
            self.step_to(z, xy, f"set down to {z:.0f} mm")
        self.gripper(put.open_raw, "open gripper")
        self.holding = False
        self.step_to(hand_pick.FLAT_ABOVE_Z_MM, xy, "rise off the tile", contact=False)
        self.snapshot("placed")
        self.go_home("tile moved")
        self.completed = True
