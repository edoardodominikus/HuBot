"""The left arm stands the drawn tile into the hand, or takes a hand tile out to the flip spot (2026-12-17).

    insert    look at the hole, push it open when it is under HOLE_MIN_MM, look again, fetch the drawn tile, set it in
    remove    take the standing hand tile and stand it where the flip leaves a tile, ready for the tip over push
    dry run   the looks and the way over both ends with closed jaws. Nothing is touched

NOT COMMISSIONED: no real arm has run this. Contact simulation: demos/hand_insert_sim.py.

Where things are comes from the wrist camera, in the arm model's own frame. 2026-12-16 pictures: the same tile measures
3 mm apart with the wrist at -18 and at -105 degrees, and 0.2 mm apart in two pictures at -105. A grip more than about
1 mm off the tile's middle lets it hang crooked. So every look has the wrist turn of the grip that follows it."""

import time
from datetime import datetime

import numpy as np

from scripts import grasp_tile as gt
from scripts import hand_carry as hc
from scripts import hand_pick as hp
from scripts import hand_row, hu_push

CELLS = tuple(f"H{n:02}" for n in range(7, 16))     # the hand cells the simulation passed, out and in
LOOK_BACK_MM = 23.0          # the tips this far on HuBot's side of the row, as in the real pictures
LOOK_SIDE_MM = (26.0, 12.0)  # and this far to the +y side: the camera looks past the jaws to the -y side
LOOK_Z_MM = 57.0
LOOK_AGREE_MM = 1.2          # two looks at the same edge
EXPECT_MM = 9.0              # a tile or hole further than this from where the overhead camera has it is not the one
SOLE_MM = 1.5                # contact this near the table while setting down is the table
GRIP_LOW_MM = 4.0            # a grip this much thinner than a tile is no grip
CARRY_SPEED_RAW = 60         # counts/s while the tile hangs in the jaws, as the flip's arc (flip_tile.ARC_SPEED). In the
                             # simulation 200 swung it out of the balls along the row
DWELL_S = 1.0                # the hanging tile settles over the target before it goes down
ROUGH_MM = 3.0               # the plan before torque uses the overhead's places: this much less room than the real check


class HandCarry(hu_push.HuPush):
    """args as hu_push.args_for("left", []) with dry_run. Set by the caller: kind, source_mm and target_mm (table),
    others {name: table xy} of every other standing tile, lying [table xy], around (web_flip.Around, the row left out)."""

    kind, around, lying = "insert", None, ()

    def __init__(self, args, model, view, feeds):
        super().__init__(args, model, view, feeds)
        old, dry = self.out, args.dry_run
        self.out = gt.runs_dir() / f"{datetime.now():%Y%m%d-%H%M%S}-hand-{self.kind}{'-dry' if dry else ''}"
        self.out.mkdir(parents=True, exist_ok=True)
        try:
            old.rmdir()
        except OSError:
            pass
        self.mode = f"hand-{self.kind}" + ("-dry" if dry else "")
        self.hu_retired = True          # not a hu push: nothing for the hu record

    # Looking ------------------------------------------------------------------------------------------------------------
    def near_row(self, lo, hi, centre_y):
        """The standing tiles next to a measured tile or hole, where they are at the closest: touching its sides."""
        for side, edge in ((1, hi), (-1, lo)):
            ks = sorted((k for k, v in self.others.items() if (v[1] - self.offset[1] - centre_y) * side > 0),
                        key=lambda k: abs(self.others[k][1] - self.offset[1] - centre_y))[:2]
            for n, k in enumerate(ks):
                y = edge + side * (hp.WIDE_MM / 2 + n * hand_row.TOUCH_MM) + self.offset[1]
                if abs(y - self.offset[1] - centre_y) < abs(self.others[k][1] - self.offset[1] - centre_y):
                    self.others[k] = np.array([self.others[k][0], y])

    def look(self, name, centre_mm, roll, what, hole):
        """Model frame (x, y, width) of the standing tile, or of the hole between two, near centre_mm (model frame)."""
        got = []
        for k, side in enumerate(LOOK_SIDE_MM, 1):
            self.go_tip([centre_mm[0] - LOOK_BACK_MM, centre_mm[1] + side, LOOK_Z_MM], roll, f"look at {what} ({k}/2)",
                        low_ok_mm=hu_push.TRAVEL_LOW_MM)
            frame = self.wrist_frame(f"{name}_look{k}")
            try:
                seen = hand_row.measure(self.model, frame, self.q, np.asarray(centre_mm, float))
            except ValueError as exc:
                raise gt.Halt(f"{what}: {exc}") from exc
            got.append(seen)
            self.log({"hand_look": dict(name=name, k=k, tiles=seen["tiles"], cuts=seen["cuts"])})
        find = hole_in if hole else tile_in
        try:
            lo, hi, x = find(got[0], centre_mm)
        except ValueError as exc:
            raise gt.Halt(f"{what}: {exc}") from exc
        again = [y for y, kind in got[1]["cuts"] if abs(y - lo) < 4.0]
        if not again or min(abs(y - lo) for y in again) > LOOK_AGREE_MM:
            raise gt.Halt(f"{what}: the two wrist pictures do not agree on its edge "
                          + (f"({min(again, key=lambda y: abs(y - lo)) - lo:+.1f} mm)" if again else "(it is not in the second)"))
        out = np.array([x, (lo + hi) / 2]), hi - lo
        self.edges = (lo, hi)
        self.log({"hand_found": dict(name=name, at_mm=out[0].round(2).tolist(), width_mm=round(out[1], 2),
                                     expected_mm=np.round(centre_mm, 2).tolist())})
        self.snapshot(f"{name}_look")
        return out

    # Planning -----------------------------------------------------------------------------------------------------------
    def carry_plan(self, source, target, rough=False):
        """A Carry in the model frame, checked against the row, what lies around and the other arm. rough: before the
        wrist camera has measured anything, the overhead's places are a few mm off, so ROUGH_MM less room is asked. The
        plan the arm then follows is made again from the wrist camera with the full room."""
        near = [np.asarray(v, float) - self.offset for v in self.others.values()]
        p = hc.plan(self.model, source, target, near, self.avoid, keep_mm=hp.KEEP_MM - (ROUGH_MM if rough else 0.0))
        if not p.ok:
            raise gt.Halt(p.reason)
        for end, name in ((p.take, "at the tile"), (p.put, "at the target")):
            self.clear_of([self.model.q(end.raw_above), self.model.q(end.raw_grip)], name, end.open_raw)
        if self.around is not None:     # over the row: what depth sees (the row itself is lower than the carried tile)
            self.around.check(p.path, "carrying the tile")
        return p

    def clear_of(self, qs, what, raw):
        """The open jaws going down between qs[0] and qs[-1] stay off the discards lying on the table."""
        if len(self.lying):
            from scripts.web_turn import lying_gap
            near = [np.asarray(v, float) - self.offset for v in self.lying]
            gap = min(lying_gap(self.model, qs[0] + (qs[-1] - qs[0]) * t, raw, near) for t in np.linspace(0, 1, 6))
            if gap < hp.KEEP_MM:
                raise gt.Halt(f"{what}: the gripper would come {gap:.1f} mm from a discard")

    def open_hole(self, at, width):
        """The closed jaws push the two sides of the row apart."""
        w = hc.widen(self.model, at[1] + width / 2, at[1] - width / 2, at[0], self.closed)
        if not w.ok:
            raise gt.Halt(f"the hole cannot be opened: {w.reason}")
        self.clear_of([w.above, w.down[-1]], "opening the hole", self.closed)
        if self.around is not None:
            self.around.check([self.model.q(hp.plan_pinch(self.model, at, (), facing=-1).raw_above), w.above], "over the hole")
        self.log({"widen": dict(width_mm=round(width, 2), jaws_mm=w.width_mm, stops=w.low)})
        self.gate(f"The hole is {width:.0f} mm wide, a tile needs {hc.HOLE_MIN_MM:.0f}. The closed jaws go down into it and push "
                  "the tiles on both sides a few mm apart. Press c to let them.")
        spot = lambda q: (self.model.tip(q) * 1000, float(q[4]))
        p, roll = spot(w.above)
        self.go_tip(p, roll, "above the hole", low_ok_mm=hu_push.TRAVEL_LOW_MM)
        low = hc.WIDEN_Z_MM - 2
        for q in w.down:
            self.touchless(*spot(q), "down into the hole", low)
        for q in w.push:
            self.touchless(*spot(q), "push the tiles apart", low)
        tip, roll = spot(self.q)
        for z in (30.0, hp.ABOVE_Z_MM):
            self.go_tip([tip[0], tip[1], z], roll, "up out of the hole", slow=True, low_ok_mm=low)
        self.snapshot("hole_open")

    def go_tip(self, p_mm, roll, what, *, speed=None, **kw):
        """hu_push's go_tip, with a lower speed for the moves that carry the tile."""
        if speed is None:
            return super().go_tip(p_mm, roll, what, **kw)
        _, raw = self.solve_tip(self.q, p_mm, roll, what, kw.get("low_ok_mm"))
        return self.move_trimmed(raw, what, speed=speed)

    def dwell(self):
        time.sleep(DWELL_S)

    def touchless(self, p, roll, what, low):
        r = self.go_tip(p, roll, what, slow=True, contact=True, low_ok_mm=low)
        if r.get("contact"):
            raise gt.Halt(f"{what}: contact at {self.tip_mm()[2]:.0f} mm: {r.get('reason')}")
        return r

    # The run ------------------------------------------------------------------------------------------------------------
    def _sequence(self):
        dry, put_in = self.a.dry_run, self.kind == "insert"
        self.closed = self.jaw_floor()
        self.offset = np.zeros(2)                 # table minus model at the hand row, from the wrist camera
        self.calibration = gt.calibration_identity(self.model, getattr(self, "survey_id", None))
        self.snapshot("start")
        self.say("Checking the whole way with the arm model")
        plan = self.carry_plan(self.source_mm, self.target_mm, rough=True)
        self.log({"hand_carry": dict(kind=self.kind, source_mm=np.round(self.source_mm, 1).tolist(), dry=dry,
                                     target_mm=np.round(self.target_mm, 1).tolist(), take=vars(plan.take), put=vars(plan.put)),
                  "calibration": self.calibration})
        self.client = self.motor_client()
        if not self.client.hello.get("ok"):
            raise gt.Halt(f"motor server refused: {self.client.hello}")
        self.q = q_rest = self.model.q(self.client.hello["pos"])
        hover = self.poses["hover_test"]["raw"]
        q_ht = self.model.q(hover)
        self.check_path(q_rest, q_ht)
        if self.avoid is not None:
            try:
                self.avoid.check_path(q_rest, q_ht, "start to hover_test")
            except ValueError as exc:
                raise gt.Halt(str(exc)) from exc
        self.gate(("DRY RUN, nothing is touched. " if dry else "") + "LEFT arm: " + (
            "stand the new tile into the hand" if put_in else "take a tile out of the hand") + ". Keep hands clear. Press c to start.")
        r = self.check(self.client.call("enable"), "torque on")
        self.torque_on = True
        self.rest = {j: r["pos"][j] for j in gt.ARM}
        lo, hi = self.client.hello["ranges"]["gripper"]
        self.client.hello = dict(self.client.hello,             # the balls: no close, not even go_home's, goes past this
                                 ranges=dict(self.client.hello["ranges"], gripper=[max(lo, self.closed), hi]))
        if r["pos"].get("gripper", lo) > self.closed + 30:
            self.gripper(self.closed, "close the jaws")
        self.extended = True
        self.travel([(hover, gt.MIN_TIP_PATH_MM / 1000, None)], "move to hover_test",
                    lambda: self.move(hover, "move to hover_test", settle=False), settle=False)

        roll_take, roll_put = (float(self.model.q(e.raw_grip)[4]) for e in (plan.take, plan.put))
        target = np.asarray(self.target_mm, float)
        if put_in:
            target, width = self.look("hole", self.target_mm, roll_put, "the hole in the hand", True)
            self.offset = np.asarray(self.target_mm, float) - target       # the row: the arm model's error there
            self.near_row(*self.edges, target[1])
            if width < hc.HOLE_MIN_MM and not dry:
                self.open_hole(target, width)
                target, width = self.look("hole2", target, roll_put, "the opened hole", True)
                self.near_row(*self.edges, target[1])
                if width < hc.HOLE_MIN_MM:
                    raise gt.Halt(f"the hole is still only {width:.1f} mm wide (need {hc.HOLE_MIN_MM:.1f})")
        source, width = self.look("tile", self.source_mm, roll_take, "the tile", False)
        if not put_in:              # a hand tile: its error is the row's. The drawn tile's own place says nothing about the row
            self.offset = np.asarray(self.source_mm, float) - source
            self.near_row(*self.edges, source[1])
            target = target - self.offset          # nothing stands there to look at: take the arm's error along
        plan = self.carry_plan(source, target)
        self.log({"hand_carry_measured": dict(source=source.round(2).tolist(), target=target.round(2).tolist(),
                                              model_error_mm=self.offset.round(2).tolist(), bow_mm=plan.bow_mm)})
        q_take, q_put = self.model.q(plan.take.raw_grip), self.model.q(plan.put.raw_grip)
        a, _ = hc.tip_for(self.model, q_take, plan.take.open_raw, source, False)
        b, ub = hc.tip_for(self.model, q_put, plan.put.open_raw, target, True)
        roll_take, roll_put = float(q_take[4]), float(q_put[4])
        above = hp.ABOVE_Z_MM
        self.go_tip([*a, above], roll_take, "above the tile", low_ok_mm=hu_push.TRAVEL_LOW_MM)
        self.snapshot("above_tile")
        if dry:
            self.gate("DRY RUN: the closed jaws are beside and over the tile to take, on the side away from HuBot. Do they line up "
                      "with its middle along the row? Press c to go on.")
            self.go_tip([*b, hc.CARRY_MM], roll_put, "above the target", low_ok_mm=hu_push.TRAVEL_LOW_MM)
            self.snapshot("above_target")
            self.gate("DRY RUN: the jaws are over " + ("the hole" if put_in else "the flip spot") + ", on the side away from HuBot. Do "
                      "they line up with its middle? Press c to return.")
            self.completed = True
            self.go_home("dry run complete")
            return
        self.gripper(plan.take.open_raw, "open the jaws")
        self.gate("Is one finger in front of the tile and one behind it, in the middle of its width? Press c to go down.")
        for z in hc.DOWN_MM:
            self.touchless([*a, z], roll_take, f"down beside the tile to {z:.0f} mm", hp.PINCH_Z_MM - 2)
        self.grip()
        for z in (30.0, 45.0, hc.CARRY_MM):
            self.go_tip([*a, z], roll_take, "lift the tile straight up", slow=True, low_ok_mm=hp.PINCH_Z_MM - 2)
        self.dwell()
        self.snapshot("lifted")
        self.gate("Does the tile hang straight in the jaws, and did the other tiles stay? Press c to carry it. If not, press STOP.")
        for q in plan.path[1:]:
            self.go_tip(self.model.tip(q) * 1000, float(q[4]), "carry the tile over", low_ok_mm=hc.CARRY_MM - 6, speed=CARRY_SPEED_RAW)
        self.go_tip([*b, hc.CARRY_MM], roll_put, "over the target", low_ok_mm=hc.CARRY_MM - 6, speed=CARRY_SPEED_RAW)
        self.dwell()
        self.snapshot("over_target")
        self.gate("Is the tile right over " + ("the hole" if put_in else "the flip spot") + "? Press c to set it down.")
        for z in hc.SET_MM:
            r = self.go_tip([*b, z], roll_put, f"set the tile down to {z:.0f} mm", slow=True, contact=True, low_ok_mm=hp.PINCH_Z_MM - 2)
            if r.get("contact"):
                if self.tip_mm()[2] > hp.PINCH_Z_MM + SOLE_MM:
                    raise gt.Halt(f"the tile met something at {self.tip_mm()[2] - hp.PINCH_Z_MM:.0f} mm over the table: {r.get('reason')}")
                break
        here = self.tip_mm()[2]
        self.gripper(plan.put.open_raw, "let go")
        self.holding = False
        off = b - ub * hc.BACK_OFF_MM
        self.go_tip([*off, here], roll_put, "the finger leaves the tile", slow=True, low_ok_mm=here - 3)
        for z in (35.0, above):
            self.go_tip([*off, z], roll_put, "rise", slow=True, low_ok_mm=here - 3)
        self.snapshot("placed")
        self.completed = True
        self.go_home("the tile stands in the hand" if put_in else "the tile stands on the flip spot")

    # The grip -------------------------------------------------------------------------------------------------------------
    @staticmethod
    def jaw_floor():
        from scripts.web_flip import flip_module
        return flip_module().BALL_CLOSE_RAW

    def grip(self):
        """Close lightly on the 14 mm thickness, as the flip does on the width: stall, then a small squeeze."""
        from scripts.web_flip import flip_module
        ft = flip_module()
        cap = round(ft.PINCH_CAP_PCT * 10)
        thin = ft.BALL_TOUCH_RAW + (hp.THICK_MM - GRIP_LOW_MM) / 1000 / ft.BALL_MM_PER_COUNT
        g = self.gripper(self.closed, "close on the tile", torque_limit=cap)
        self.holding = bool(g.get("stalled")) and g["pos"] > thin
        self.log({"grip": g, "thinnest_raw": round(thin), "holding": self.holding})
        self.snapshot("closed")
        if not self.holding:
            raise gt.Halt(f"the jaws closed to {g['pos']} without a tile between them")
        self.gripper(max(self.closed, g["pos"] - ft.PINCH_SQUEEZE), "set holding squeeze", torque_limit=cap)

    def go_home(self, why=""):
        """As the hu push, which never opens its jaws: here they close once they are up, unless they hold the tile."""
        tip = self.tip_mm()
        if tip[2] < hp.ABOVE_Z_MM - 2:
            self.go_tip([tip[0], tip[1], hp.ABOVE_Z_MM + 5], self.roll_here(), "rise", low_ok_mm=tip[2] - 1)
        if getattr(self, "holding", False):
            self.say("The jaws still hold the tile. It comes along and drops when torque goes off")
        else:
            self.gripper(self.closed, "close the jaws")
        super().go_home(why)


def tile_in(seen, centre_mm):
    """(lo, hi, x) of the one whole tile nearest centre_mm. ValueError when none is near."""
    t = min(seen["tiles"], key=lambda t: abs((t["lo"] + t["hi"]) / 2 - centre_mm[1]), default=None)
    if t is None or abs((t["lo"] + t["hi"]) / 2 - centre_mm[1]) > EXPECT_MM:
        raise ValueError("the wrist camera does not see both sides of it")
    return t["lo"], t["hi"], t["x"]


def hole_in(seen, centre_mm):
    """(lo, hi, x): the empty stretch around centre_mm between the end of one tile and the start of the next."""
    below = [y for y, kind in seen["cuts"] if kind == "top" and y < centre_mm[1] + 2]
    over = [y for y, kind in seen["cuts"] if kind == "bottom" and y > centre_mm[1] - 2]
    if not below or not over:
        raise ValueError("the wrist camera does not see the tiles on both sides of it")
    lo, hi = max(below), min(over)
    vis, tile = seen["cover"](lo + 2, hi - 2)
    if not hp.WIDE_MM - 1 <= hi - lo <= 2 * hp.WIDE_MM or abs((lo + hi) / 2 - centre_mm[1]) > EXPECT_MM:
        raise ValueError(f"the hole it sees is {hi - lo:.0f} mm wide, {(lo + hi) / 2 - centre_mm[1]:+.0f} mm from the cell")
    if vis < 0.8 or tile > 0.1:
        raise ValueError("the hole is not clearly empty")
    xs = [t["x"] for t in seen["tiles"] if min(abs(t["hi"] - lo), abs(t["lo"] - hi)) < 3] or [t["x"] for t in seen["tiles"]]
    if not xs:
        raise ValueError("no whole tile is seen beside it")
    return lo, hi, float(np.mean(xs))
