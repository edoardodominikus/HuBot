"""One press plays HuBot's whole turn (2026-12-17): draw, flip, read, decide, discard, check with the camera.

    draw      the arm on that side of the wall takes the tile. The left arm sets it down on the flip spot itself, the
              right arm (it does not reach the flip spot) on a shared spot, from where the flip carries it on
    flip      scripts/web_flip at ONE fixed spot, because one push from there must reach discard cell DH01
    read      a vote of the overhead detector over many pictures. Not sure: the operator names the tile
    decide    xlerobot_mahjong.turn_cycle and predictive_discard (or the running game's own decision)
    discard   the drawn tile: one tip over push, it lands face up on DH01
              a hand tile: the operator moves the two tiles by hand, the hand tile onto DH01. Taking a tile out of the
              hand and putting one back has never worked on the real arm, so it is not offered here
    check     the camera must see the right tile on the right cell. Only then is the turn done
    move on   the left arm picks the discard up flat (hand_move.FlatTake) and sets it down on the next free cell of RIVER,
              because the next flip needs DH01 empty. Asks at every step. A dry run on this camera survey comes first

The order, the pauses and "never skip the check" are TurnCycle's. Every motion is one of the website's own runs, started
one after the other through the same checks, locks, STOP and heartbeat as from its own tab. This file adds one motion:
TurnPush, the hu push at a tile that stands off the hand row. It asks before it touches the tile until the operator
confirmed one that worked on this camera survey.

`m` is the running web_motion.WebMotion."""

import json
import os
import secrets
import threading
import time
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from scripts import (
    default_hold,
    hand_advice,
    hand_pick,
    hu_push,
    layout_target,
    web_flip,
)
from scripts import grasp_tile as gt
from scripts.transfer_zone import CELL_HALF, DISCARD_CELLS
from xlerobot_mahjong.game_state import EventType, GameEvent, GameStateTracker
from xlerobot_mahjong.practice_strategy import FACES
from xlerobot_mahjong.turn_cycle import Result, Step, TurnCycle

ARM = "left"
FILE = "turn.json"                        # next to web_motion's state.json
# Table mm. From here the flip, the push behind the hand and the landing on DH01 all plan, with the left player's first
# discards lying (tmp_tests/turn/chain.py, fine.py). 3 mm nearer to the hand the push is refused: too close to it.
FLIP_MM = (-48.0, 85.0)
SHARED_MM = (-40.0, 16.0)                 # the right arm reaches it from W01 to W05, the left one carries on from it
# 2026-12-19 22:16: the right arm swings its base about 47 deg from W01 to B with the wrist roll unchanged, so every
# drawn tile lay on B turned -26 to -34 deg (15 draws that day). To grip it the left jaws turn the same way, and the
# back of the gripper swings over the standing hand near H07 and H08: the flips at 15:34 (-32 deg) and 22:16 (-34
# deg, 4 mm nearer the hand) found no safe grip. Operator: "just fix it directly now". The right arm now turns its
# wrist on the carry to set the tile down with its long side as near pointing away from HuBot (0 deg) as its wrist
# reaches (grasp_tile.plan_place, args.place_yaw_deg; on 12-15 it reached 106 to 166 deg at B, so about 14 deg off).
BUFFER_YAW_DEG = 0.0
STAND_OFF_MM = np.array([-8.0, 2.0])      # where the flip leaves the tile standing, measured on run 20261217-171354
LAND_MM = 32.0                            # a pushed tile's centre behind the standing one (real pushes: 27 to 37)
PUSH_CELL, HAND_CELL = "DH01", "DH01"     # every discard lands on DH01 first, then the arm moves it on (RIVER)
# 2026-12-17 (tmp_tests/turn/flatriver.py, arm models): the cells the left arm can carry a discard to from DH01, in an
# order that works. Its open jaws reach over the 3 mm between two cells, so a cell next to a lying discard is reachable
# from one side only. DH02, DH10 and DH11 touch the flip spot, DH03, DH04, DH12 and DH13 the shared spot, DH09 blocks
# the flip, DH05 works only before DH07 and lies on the marker. At DH15 the open jaws overlap DR01, the right player's
# first discard. DH09 to DH16 are hidden from the overhead camera by HuBot's rack: the operator confirms those.
RIVER = ("DH07", "DH14")
# 2026-12-19 23:30, operator: "leave it on dh01, ask a person only when needed". No arm carries a discard off DH01 any
# more (tidy, next_action.settled). It stays there until HuBot's next turn needs DH01 for its flip and push: then Next
# action asks a person to put it on one of KEEP_CELLS (next_action.choose). A hand push discard in B's or F's way still
# moves on by arm.
KEEP_ON_PUSH_CELL = True
KEEP_CELLS = ("DH07", "DH06", "DH08", "DH16", "DH15")    # clear of B, F and both pushes (blocks_next_turn is None)
HIDDEN = {f"DH{i:02}" for i in range(9, 17)}
LIE_HALF = np.array([15.0, 11.0])        # a discard lies with its long side along x
TWIST_IOU, TWIST_AGREE_MM, TWIST_MAX_DEG = 0.7, 8.0, 15.0    # when the fitted twist of the discard counts
MOVE_NEAR_MM = 90.0                      # lying tiles this close to either end are kept clear of
CELL_OK_MM = 11.0                         # as the game record reads a cell
STAND_NEAR_MM = 14.0                      # a standing tile this close to where it should be is the flipped one
BACK_LOOK_S = 3.0                         # find_back: new pictures tried this long before it says no
PLACED_NEAR_MM = 14.0                     # and a tile set down this close to its spot is the drawn one
READ_MIN, READ_S = 25, 20.0               # pictures that must show the tile, and how long to collect them
READ_SHARE = 0.95                         # 2026-12-17: a 7 bamboo read as 9 bamboo in 18 % of the pictures
READ_CONF = 0.6
# 2026-12-19, operator: "just make it run for all the trial without i need to press anything". The three real reads so
# far all stopped although the camera's answer was the one the operator then typed: 12-18 18:55 8p in 25 of 25 pictures
# at confidence 0.40, 12-18 19:23 7s in 21 of 25 (9s in 4), 12-19 14:06 8s at 0.81 but standing 14.5 mm from where the
# turn looked (window 14 mm). Now a face counts when it is in READ_SHARE of the pictures at READ_CONF_ALL, or in
# READ_MAJORITY of them at READ_CONF. Up to READ_ENOUGH pictures are collected first (a clear reading stops at READ_MIN).
READ_CONF_ALL, READ_MAJORITY, READ_ENOUGH = 0.35, 0.8, 50
FLIPPED_NEAR_MM = 20.0                    # the flipped tile is looked for this far from where it should stand
AUTO_GO_S = 5.0                           # after the camera saw the person's tile go in: this long before the arm moves
WATCH_GOOD = 2                            # readings in a row that must show it (each takes a few seconds)
CHECK_MIN, CHECK_SHARE = 12, 0.8
PAGE_WAIT_S = 6.0
READY_WAIT_S = 180.0                       # a draw waits this long for checks that only say "wait" (reach map, depth age)
BY_HAND = ("PICK_HAND_TILE", "INSERT_HAND_TILE")
# 2026-12-18 19:35, operator: "we can just discard it and we will use human to help the hubot to put the new tile into
# our row". A person always stands the kept new tile into the hand; the arm takes the hand tile out and pushes it.
# False gives the arm's insert back (hand_insert, H07..H15, with its own dry run).
INSERT_BY_PERSON = True
# 2026-12-19: the gates answer themselves now, so nobody looks at the tile after the flip. FLIP_TILE passes only when the
# camera sees a tile standing where the flip leaves it (STOOD_MIN pictures in STOOD_S). Of the last 5 real flips two fell
# back face down when the jaws opened (12-18 19:21, 12-19 14:52) and at 12-19 14:04 a person held the tile.
STOOD_MIN, STOOD_S = 5, 6.0
# 2026-12-19, operator: "i thought we can just use position that is the same like the hu movement without new planning?"
# A hand tile is discarded by the hu push of its own slot (hu_push.HuPush, one slot): the hu's slot places, printed layout
# line up and sag trim, contact checked. It then lies face up about LAND_MM behind its slot, in HuBot's back discard
# row. False gives the old way back (hand_insert carries the tile to the flip spot, then the push to DH01).
HAND_PUSH = True
# One slot pushes plan from H05 to H17 with the row standing (web_take.SLOTS), but H16 and H17 land 30 and 19 mm from
# the wall stack W40: those go by hand.
HAND_PUSH_SLOTS = tuple(f"H{i:02}" for i in range(5, 16))
# The right arm's hu push for HuBot's claim tiles (ClaimShow with both arms): none. 2026-12-19 plan check with the arm
# models (hu_push.plan_slot, the rest of the row standing): the right arm fits H01 only (it lands 19 mm from W01) and
# H09 to H12 with 0.1 to 0.7 mm to spare. At H02 to H08 its gripper reaches 26 to 30 mm into a standing neighbour.
# Its hu share works only because it goes up from H01, each lower neighbour already down. The left fits H03 to H17.
# The simulator agreed: every claim run that gave the right arm a tile stopped with "no sideways position fits".
RIGHT_PUSH_SLOTS = ()
HAND_LAND_NEAR_MM = 20.0                  # the pushed tile is looked for this far from slot + LAND_MM
HAND_LAND_FREE_MM = 26.0                  # no tile may lie this close to where the push lays the hand tile
# A pushed discard this close to the shared spot to flip spot drag or to the flip push is carried on to the river: a
# tile at B turned 30 degrees reaches 19 mm from its middle, a lying discard 19 mm, the open jaws about 10 mm more.
KEEP_CLEAR_MM = 48.0
LABELS = dict(DRAW_TILE="Take the tile from the wall", PLACE_IN_BUFFER="Check where it was set down",
              FLIP_TILE="Flip it upright", IDENTIFY_TILE="Read the tile", DECIDE="Choose the discard",
              PICK_HAND_TILE="Take the discard out of the hand", DISCARD_TILE="Discard", INSERT_HAND_TILE="Put the new tile in the hand",
              VERIFY_STATE="Check the table with the camera")


# What was shown to work -------------------------------------------------------------------------------------------
def load(m):
    from scripts import web_motion as wm
    try:
        rec = json.loads((Path(wm.STATE).parent / FILE).read_text())
    except (OSError, ValueError):
        rec = {}
    # a new survey locks the motions again, the tiles on the table stay where they are
    return rec if rec.get("survey") == m.survey_id() else dict(survey=m.survey_id(), river=rec.get("river", []))


def save(m, rec):
    from scripts import web_motion as wm
    file = Path(wm.STATE).parent / FILE
    file.parent.mkdir(parents=True, exist_ok=True)
    tmp = file.with_suffix(".tmp")
    tmp.write_text(json.dumps(rec, indent=1) + "\n")
    os.replace(tmp, file)


# What the overhead detector sees ------------------------------------------------------------------------------------
def standing_xy(survey, box):
    """Centre (mm) of a tile standing with its face toward HuBot: the box ends at the face's bottom edge."""
    x1, _, x2, y2 = box
    return survey.plane([[(x1 + x2) / 2, y2]], 0)[0, :2] + [hu_push.TILE_THICK_MM / 2, 0]


def lying_xy(survey, box):
    x1, y1, x2, y2 = box
    return survey.plane([[(x1 + x2) / 2, (y1 + y2) / 2]], hand_pick.THICK_MM)[0, :2]


class Vote:
    """Faces seen at one place over many different pictures."""

    def __init__(self):
        self.n, self.faces, self.conf, self.xy = 0, Counter(), defaultdict(list), []

    def add(self, hit):
        self.n += 1
        if hit is not None:
            self.faces[hit[0]] += 1
            self.conf[hit[0]].append(hit[1])
            self.xy.append(hit[2])

    @property
    def seen(self):
        return sum(self.faces.values())

    def best(self):
        """(face, share of the pictures that show a tile, mean confidence) or (None, 0, 0)."""
        if not self.faces:
            return None, 0.0, 0.0
        face, n = self.faces.most_common(1)[0]
        return face, n / self.seen, float(np.mean(self.conf[face]))

    def where(self):
        return np.median(np.array(self.xy), axis=0) if self.xy else None

    def view(self):
        return dict(pictures=self.n, seen=self.seen, faces=dict(self.faces.most_common(4)),
                    at_mm=None if not self.xy else self.where().round(1).tolist())


def nearest(survey, boxes, place, spot, within):
    """(face, confidence, xy) of the box closest to spot, or None."""
    best = None
    for b in boxes:
        xy = place(survey, b["box"])
        d = float(np.hypot(*(xy - spot)))
        if d <= within and (best is None or d < best[0]):
            best = d, (b["tile"], float(b["confidence"]), xy)
    return None if best is None else best[1]


class Shifted:
    """web_flip.Gripper where the arm really is: its model pose plus the correction the wrist camera measured."""

    def __init__(self, gripper, shift_mm):
        self.gripper, self.shift = gripper, np.r_[(0.0, 0.0) if shift_mm is None else shift_mm, 0.0]

    def points(self, q, below_mm=1e9):
        return self.gripper.points(q, below_mm) + self.shift


# The one new motion -------------------------------------------------------------------------------------------------
REG_PICTURES = 2      # wrist pictures tried for the line up above the flipped tile before the run gives up


class ReturnsOnRefusal:
    """Mixin for turn runs, before default_hold.Holds. The user, 2026-12-19 16:55: in Follow the game no run may end in
    a plain stop; HuBot does the step itself or asks a person. A stop raised while the arm only hovers (hu_push.hovering:
    a camera or plan refusal, nothing touched) goes back to the default position by itself, the way h does, and the
    turn then retries or asks. Any other stop (stop pressed, tracking, contact, motors) waits for the operator as
    before. why_stopped keeps the reason of every stop for the turn's question (the status reads "The motors hold the
    left arm here" once h was pressed: 16:50 turn ec436d8b8e81); returned_by_itself says the arm went back alone."""

    why_stopped = None
    returned_by_itself = False

    def halted(self, exc):
        self.why_stopped = self.why_stopped or str(exc)
        moved = self.torque_on and (self.taken is None or self.taken.used)
        if not (moved and getattr(exc, "hovering", False)):
            return super().halted(exc)
        self.returned_by_itself = True
        self.log({"turn_refused_return": str(exc)})
        self.say(f"{exc}. Going back to the default position by itself")
        self.snapshot("stopped")
        self.stop_requested = False
        try:
            self.go_home("after the refusal")
        except Exception as exc2:      # the plain stop: the operator decides
            return super().halted(gt.Halt(f"{exc}; the way back failed: {exc2}"))


def push_job(m, s, stand_mm, auto):
    """A hu push at a tile standing at stand_mm (table mm), away from the row. Built, not started."""
    from scripts import web_flip
    from scripts import web_motion as wm

    class TurnPush(ReturnsOnRefusal, default_hold.Holds, wm.WebHuPush):
        def plan_free(self, xy_mm, seed):
            """The push plan, with the gripper also kept off the standing hand behind it and everything else. Every
            refusal here is made before the arm moves on (hu_push.hovering)."""
            try:
                try:
                    plan = self.plan_push(xy_mm, seed, room=hu_push.OPEN_ROOM, lying=())
                except ValueError as exc:
                    raise gt.Halt(f"the flipped tile cannot be pushed: {exc}") from exc
                # the plan is in the arm model's frame, the map in the table's: shift is table minus model
                grip = Shifted(self.around.gripper, self.shift)
                web_flip.Around(self.around.heights, grip).check(plan["q"], "pushing the flipped tile")
                hand = getattr(self.around, "hand", None)
                if hand is not None:
                    hand.check(grip, plan["q"], "pushing the flipped tile")
            except gt.Halt as exc:
                raise hu_push.hovering(exc)
            return plan

        def hide_polygons(self, q, shift=None):
            polys = super().hide_polygons(q, shift)
            sh = self.shift if shift is None else shift
            c = self.stand - (np.zeros(2) if sh is None else np.asarray(sh, float))
            m_ = hu_push.MASK_MARGIN_MM
            px = hu_push.image_points(self.model, q, [[c[0] + sx * (7 + m_), c[1] + sy * (11 + m_), z]
                                                      for sx in (-1, 1) for sy in (-1, 1) for z in (0.0, 33.0)])
            if px is not None:
                import cv2
                polys.append(cv2.convexHull(np.round(px).astype(np.int32)).reshape(-1, 2))
            return polys

        def _sequence(self):
            self.calibration = gt.calibration_identity(self.model, getattr(self, "survey_id", None))
            self.log({"turn_push": dict(stand_mm=self.stand.tolist(), cell=PUSH_CELL), "calibration": self.calibration})
            self.snapshot("start")
            self.client = self.motor_client()
            if not self.client.hello.get("ok"):
                raise gt.Halt(f"motor server refused: {self.client.hello}")
            self.q = q_rest = self.model.q(self.client.hello["pos"])
            hover = self.poses["hover_test"]["raw"]
            q_ht = self.model.q(hover)
            if self.own_process:
                from scripts.hu_plan_worker import PlanWorker, WorkerError
                try:
                    self.planner = PlanWorker(self.model, self.avoid, q_ht, lambda: self.stop_requested)
                except WorkerError as exc:
                    raise gt.Halt(str(exc)) from None
            self.say("Checking the push with the arm model")
            plan = self.plan_free(self.stand, q_ht)
            self.check_path(q_rest, q_ht)
            self.check_path(q_ht, plan["q"][0], low_ok_mm=hu_push.ABOVE_Z_MM - 5)
            if self.avoid is not None:
                try:
                    self.avoid.check_path(q_rest, q_ht, "start to hover_test")
                    self.avoid.check_path(q_ht, plan["q"][0], "hover_test to above the tile")
                except ValueError as exc:
                    raise gt.Halt(str(exc)) from exc
            self.gate(f"PUSH THE FLIPPED TILE over onto {PUSH_CELL}, LEFT arm. Keep hands clear. Press c to start.")
            r = self.check(self.client.call("enable"), "torque on")
            self.torque_on = True
            self.rest = {j: r["pos"][j] for j in gt.ARM}
            lo = self.client.hello["ranges"]["gripper"][0]
            if r["pos"].get("gripper", lo) > lo + 30:
                self.gripper(lo, "close the jaws")
            self.say("Moving to hover_test")
            self.extended = True
            self.travel([(hover, gt.MIN_TIP_PATH_MM / 1000, None)], "move to hover_test",
                        lambda: self.move(hover, "move to hover_test", settle=False), settle=False)
            self.move_trimmed(plan["raw"][0], "move above the tile", near_ok="last")
            for n in range(1, REG_PICTURES + 1):    # a fresh picture first, then the run goes back and the turn decides
                frame = self.frame = self.wrist_frame("drawn_register")
                try:
                    xy_m, info = self.first_registration(frame, self.stand)
                    break
                except ValueError as exc:
                    self.log({"hu_register_refused": dict(slot="drawn", reason=str(exc), picture=n)})
                    if n == REG_PICTURES:
                        raise hu_push.hovering(gt.Halt(
                            f"the wrist camera could not line up the printed layout: {exc}")) from exc
                    time.sleep(0.3)
            self.shift = self.layout_shift = (self.stand - xy_m).tolist()
            self.log({"hu_register": dict(slot="drawn", **info)})
            if float(np.linalg.norm(self.shift)) > 1.5:
                plan = self.plan_free(xy_m, self.q)
            roll = plan["roll"]
            pm = hu_push.push_points(xy_m, front_mm=plan["front_mm"], bias_mm=plan["bias_mm"])
            corr = float(np.linalg.norm(pm[0][:2] - self.tip_mm()[:2]))
            if corr > 1.5 or abs(roll - self.q[4]) > np.deg2rad(2):
                try:
                    self.go_above(pm[0], roll, f"correct above the tile ({corr:.0f} mm)")
                except hu_push.PlanError as exc:     # no route planned: nothing moved
                    raise hu_push.hovering(exc)
            self.snapshot("drawn_above")
            low = hu_push.PUSH_Z_MM - 2
            try:
                self.preview_push("the tile", pm, roll, low)
            except hu_push.PlanError as exc:
                raise hu_push.hovering(gt.Halt(str(exc))) from exc
            self.push_steps(1, "drawn", pm, roll, low)
            self.completed = True
            self.go_home("the tile is on the table")

    model = m._model(ARM)
    args = hu_push.args_for(ARM, [], hand=hu_push.ALL_HAND_SLOTS, auto=auto)
    args.direct = auto
    job = TurnPush(args, model, None, (s.feeds["rgb"], s.feeds[ARM]))
    job.slots, job.stand = ["drawn"], np.asarray(stand_mm, float)
    job.own_process, job.hu_retired = True, True        # not part of the hu reveal's record of laid tiles
    job.survey_id, job.web_mode = m.survey_id(), "turn-push"
    job.around = look_around(m, model, web_flip, job.stand)
    job.status = "Checking the push with the arm model. Torque goes on after this"
    return job


def look_around(m, model, web_flip, stand):
    """What the closed gripper must stay clear of during the push: the hand, the wall and what depth sees now. The
    other arm is checked by the run itself (avoid)."""
    from scripts.physical_session import synchronized
    pair = synchronized(m.server.feeds, ("rgb", "depth"), {})
    image, _ = pair.get("rgb", (None, 0))
    depth, t = pair.get("depth", (None, 0))
    if image is None or depth is None or not 0 <= time.monotonic() - t < 0.5:
        raise ValueError("No fresh depth picture to check the space around the tile")
    # the hand's shadow filter as for the flip (2026-12-18): the push starts right behind the tile, on the hand's side.
    # The hand strip itself is checked exactly (HandRow), everything else on the 4 mm map.
    seen = []

    def keep(pts):
        pts = web_flip.hand_shadow(m.server.pickup_check)(pts)
        zone = pts[:, 0] < HAND_ZONE_X_MM
        seen.append(pts[zone & (pts[:, 2] > web_flip.TILE_SEEN_MM)])
        return pts[~zone]
    h = web_flip.look(m.server.pickup_check, image, depth, stand, keep=keep)
    around = web_flip.Around(h.done(), web_flip.Gripper(model, hu_push.closed_grip_raw(ARM)))
    around.hand = HandRow(list(hand_pick.hand_positions().values()), seen[0] if seen else np.zeros((0, 3)))
    return around


HAND_ZONE_X_MM = -85.0      # table x below this (the standing hand and the strip in front of it): checked by HandRow


class HandRow:
    """Exact clearance check of the gripper against HuBot's standing hand, for the push of the flipped tile.

    2026-12-18 18:56 (turn 1942e3779f23, runs 185618 and 185640-hu-left): the flipped tile stood at (-61, 82), 5 mm
    nearer the hand than usual. Every wrist roll was refused on the 4 mm height map, which rounds each hand box and
    depth point out to whole cells and then grows them by two more cells (up to about 12 mm in all). Measured exactly
    on that frame the best roll kept 6.6 mm from the hand boxes (each already 2 mm larger than the tile) and 6.8 mm
    from the nearest depth point on the hand. The same clearance as the map, without the rounding: no gripper part
    below a box's top + ABOVE_CLEAR comes within SIDE_CLEAR of the box, and none comes within SIDE_CLEAR of a depth
    point there unless it passes more than ABOVE_CLEAR above it."""

    HALF = np.array([7.0, 11.0]) + 2

    def __init__(self, centres, points):
        from scipy.spatial import cKDTree
        self.centres = np.asarray(centres, float).reshape(-1, 2)
        self.points = np.asarray(points, float).reshape(-1, 3)
        self.tree = cKDTree(self.points[:, :2]) if len(self.points) else None

    def gap(self, pts):
        """(least gap mm, where) of these gripper points (mm, table frame) to the hand."""
        from scripts import web_flip
        best, where = 99.0, None
        low = pts[pts[:, 2] < hand_pick.TALL_MM + web_flip.ABOVE_CLEAR_MM]
        for c in self.centres:
            d = np.abs(low[:, :2] - c) - self.HALF
            g = np.hypot(*np.clip(d, 0, None).T)
            if len(g) and g.min() < best:
                i = int(g.argmin())
                best, where = float(g[i]), (low[i], hand_pick.TALL_MM)
        if self.tree is not None:
            near = self.tree.query_ball_point(pts[:, :2], web_flip.SIDE_CLEAR_MM + 3)
            for i, js in enumerate(near):
                for j in js:
                    hp = self.points[j]
                    if pts[i, 2] < hp[2] + web_flip.ABOVE_CLEAR_MM:
                        g = float(np.hypot(*(pts[i, :2] - hp[:2])))
                        if g < best:
                            best, where = g, (pts[i], float(hp[2]))
        return best, where

    def check(self, gripper, qs, what):
        from scripts import web_flip
        for a, b in zip(qs, qs[1:]):
            for t in np.linspace(0, 1, 7)[0 if a is qs[0] else 1:]:
                g, where = self.gap(gripper.points(a + (b - a) * t, hand_pick.TALL_MM + 15))
                if g < web_flip.SIDE_CLEAR_MM:
                    p, h = where
                    raise gt.Halt(f"{what}: the gripper would come {g:.1f} mm from HuBot's hand ({h:.0f} mm high) at "
                                  f"({p[0]:.0f}, {p[1]:.0f}) mm (needs {web_flip.SIDE_CLEAR_MM:.0f})")


# The turn ---------------------------------------------------------------------------------------------------------------
class Stopped(Exception):
    pass


def arm_for_slot(slot):
    """Every hand slot is the left arm's (a person does the ones it can not). Copies of a face in the cells the arm
    stands tiles into and out of come first."""
    return "left"


def _cell_rank(slot):
    from scripts import hand_insert
    return 0 if slot in hand_insert.CELLS else 1


arm_for_slot.rank = _cell_rank


class Turn(threading.Thread):
    """One turn. TurnCycle calls run_step() for every step, operator answers come in through answer()."""

    def __init__(self, m, plan, hand_map, tracker, *, ask, from_spot, game=None):
        """game: a robot_turn.Game when a recorded hand is played, None for a practice turn."""
        super().__init__(daemon=True)
        self.game = game
        self.m, self.plan, self.id = m, plan, secrets.token_hex(6)
        self.ask_each, self.active, self.stopping = ask, True, False
        self.need = None                  # what the operator has to answer: dict(kind, text, ...)
        self.spoken = None                # dict(id, text): words the page says once (scripts/dashboard/cameras.html)
        self.reply, self.cv = None, threading.Condition()
        self.note, self.started = "", time.monotonic()
        self.at = np.array(SHARED_MM if plan["arm"] == "right" else FLIP_MM)      # where the drawn tile lies now
        self.stand = self.landed = None
        self.reading = None               # the last vote, for the page
        self.outcome = None               # done, hu, stopped, ended
        self.pushed = False
        self.moving = None                # the river cell the discard is being moved to
        self.discarded_by_hand = False    # the operator put the hand tile on the discard cell himself
        self.hand_landed = None           # table mm where the hand push laid the discard (HAND_PUSH)
        self.seen_by_operator = False     # the camera could not check the pushed discard, the operator said it lies there
        self.cycle = TurnCycle(tracker, Backend(self), hand_map, arm_for_slot, wall_slot=(plan["slot"], plan["layer"]),
                               discard_cell=PUSH_CELL, hand_cell=HAND_CELL, draw_arm=plan["arm"],
                               min_confidence=READ_CONF_ALL, timeouts={}, decide=game and game.decide)
        self.cycle.start()
        if from_spot:                     # the tile already lies face down on its spot
            self.cycle.queue = [s for s in self.cycle.queue if s.name not in ("DRAW_TILE", "PLACE_IN_BUFFER")]

    # Operator -----------------------------------------------------------------------------------------------------------
    def stop(self):
        self.stopping = True
        with self.cv:
            self.need = None              # no answer counts any more
            self.cv.notify_all()

    def question(self, kind, text, **extra):
        """Wait for the operator. Returns the answer's body. Stopped when Stop or End the turn is pressed."""
        watch = extra.pop("watch", None)
        with self.cv:
            self.reply = None
            self.need = dict(kind=kind, text=text, id=secrets.token_hex(6), **extra)
            if watch is not None:
                threading.Thread(target=self.watch_insert, args=(self.need["id"], *watch), daemon=True).start()
            while self.reply is None and not self.stopping and not self.m.closed.is_set():
                self.cv.wait(0.5)
            self.need, reply = None, self.reply
        if reply is None:
            raise Stopped()
        return reply

    def say(self, text):
        """Words the page says once, and shows as the turn's note."""
        self.note = text
        self.spoken = dict(id=secrets.token_hex(6), text=text)

    def watch_insert(self, need_id, face, cell, hand):
        """2026-12-19, operator: no presses during the trial. While the person stands the new tile into the hand: answer
        Done once the camera reads the whole rack as it should be now (hand, the {slot: face} before the turn, plus `face`
        in `cell`, every other cell empty, nothing unsure) and nothing standing on the flip spot, in WATCH_GOOD readings in
        a row. This is the only clearance check before the arm reaches into the same row: a hand anywhere over the rack
        hides or changes tiles, so such a reading never counts."""
        stand, good = np.array(FLIP_MM) + STAND_OFF_MM, 0
        want = dict(hand, **{cell: face})
        want = [want.get(f"H{n:02}") for n in range(1, 18)]
        time.sleep(2.0)
        while not self.stopping and not self.m.closed.is_set():
            with self.cv:
                if self.need is None or self.need["id"] != need_id:
                    return
            try:
                seen = steady_hand(self.m)
                rack = list(seen.get("rack") or [])
                v, = self.votes([(standing_xy, stand, FLIPPED_NEAR_MM)], lambda v: v.n >= 6, 3.0)
            except Exception as exc:          # a camera hiccup: the Done button still works
                self.log(watch_error=f"{type(exc).__name__}: {exc}")
                time.sleep(1.0)
                continue
            ok = rack[:17] + [None] * (17 - len(rack)) == want and not seen.get("shaky") and v.n >= 3 and v.seen <= 1
            good = good + 1 if ok else 0
            if good >= WATCH_GOOD:
                self.log(watch_done=dict(cell=cell, face=face, rack=rack, flip_spot=v.view()))
                try:
                    self.answer(dict(id=need_id, say="done", auto=True))
                except ValueError:            # answered by a press meanwhile
                    pass
                return
            time.sleep(0.3)

    def answer(self, body):
        with self.cv:
            need = self.need
            if need is None or body.get("id") != need["id"]:
                raise ValueError("That question is no longer open")
            if body.get("say") not in need["answers"]:
                raise ValueError("Not one of the answers")
            if body["say"] == "face" and body.get("face") not in FACES + tuple(f"{i}f" for i in range(1, 9)):
                raise ValueError("Choose the tile")
            self.reply, self.need = dict(body), None       # a second click finds no open question
            self.cv.notify_all()

    def log(self, **kw):
        try:
            with (gt.runs_dir() / "turns.jsonl").open("a") as f:
                f.write(json.dumps(dict(kw, turn=self.id, time=time.strftime("%Y-%m-%d %H:%M:%S")), default=str) + "\n")
        except OSError:
            pass

    # The loop ------------------------------------------------------------------------------------------------------------
    def run(self):
        c = self.cycle
        self.log(start=self.plan)
        try:
            while c.status in ("running", "paused"):
                if self.stopping:
                    raise Stopped()
                if c.status == "paused":
                    self.paused()
                    continue
                s = c.queue[0]
                if self.ask_each and s.name in ("DRAW_TILE", "FLIP_TILE", "DISCARD_TILE") + BY_HAND \
                        and not (s.name == "DISCARD_TILE" and (self.discarded_by_hand or self.hand_landed is not None)) \
                        and not (s.name == "INSERT_HAND_TILE" and INSERT_BY_PERSON):
                    say = self.question("go", f"Next: {self.describe(s)}. Keep hands clear.", answers=["go", "end"])
                    if say["say"] == "end":
                        raise Stopped()
                self.note = LABELS[s.name]
                c.step()
                self.log(step=c.log[-1] if c.log else None)
            self.outcome = c.status
            if c.status == "done" and self.game:
                self.note = self.game.landed(None if self.discarded_by_hand else self.hand_landed)
            if c.status == "done" and self.pushed and not load(self.m).get("push_ok"):
                say = self.question("review", "The camera sees the tile on its cell. Did the push go well, with nothing "
                                    "else moved? Yes lets the next turn push without asking.", answers=["yes", "no"])
                rec = load(self.m)
                rec.update(push_ok=say["say"] == "yes", push_run=str(self.m.job.out), time=time.strftime("%Y-%m-%d %H:%M:%S"))
                save(self.m, rec)
            if c.status == "done" and not self.game:       # in a recorded hand people may still claim the tile: MoveOn
                self.tidy()
        except Stopped:
            self.outcome = self.outcome or "stopped"
        except Exception as exc:
            self.outcome = "stopped"
            self.note = f"The turn ended: {type(exc).__name__}: {exc}"
            print(self.note, flush=True)
        finally:
            self.finish()

    def finish(self):
        if self.game:
            self.game.end()
        self.need, self.active = None, False
        self.log(outcome=self.outcome, note=self.note)

    # Moving the discard on ---------------------------------------------------------------------------------------------
    def tidy(self):
        """Carry the discard from DH01 to the next free RIVER cell: the next turn flips over DH01. A discard the hand push
        laid (HAND_PUSH) stays where it lies unless it is in the next turn's way (blocks_next_turn)."""
        here, name = np.array(DISCARD_CELLS[PUSH_CELL]), PUSH_CELL
        if getattr(self, "source_mm", None) is not None:      # MoveOn of a discard the hand push laid (next_action)
            here, name = self.source_mm, self.source_cell
        elif self.hand_landed is not None and not self.discarded_by_hand:
            here, name = self.hand_landed, f"the place in front of {self.cycle.choice['slot']}"
            why = blocks_next_turn(here)
            self.log(hand_discard_stays=why is None, why=why, at_mm=here.round(1).tolist())
            if why is None:
                self.note = f"{self.cycle.choice['tile']} lies face up in front of {self.cycle.choice['slot']}, clear of the next turn"
                return
            self.note = f"{self.cycle.choice['tile']} lies face up, but {why}: the arm moves it on"
        if name == PUSH_CELL and KEEP_ON_PUSH_CELL:
            self.note = (f"{self.cycle.choice['tile']} lies on {PUSH_CELL}. It stays there until the next turn needs "
                         f"{PUSH_CELL}: then a person moves it")
            return
        used = load(self.m).get("river", [])
        # from DH01 any river cell; a hand tile that was in B's or F's way only to a cell out of it (DH14 is not)
        cell = next((k for k in RIVER if k not in used and (name == PUSH_CELL or blocks_next_turn(cell_xy(k)) is None)), None)
        if cell is None:
            self.note += (f". No river cell is free for it: move the tile on {name} by hand before the next turn"
                          + ("" if name == PUSH_CELL else ", it is in the way of the shared spot B"))
            return
        self.moving = cell
        try:
            while True:
                why = self.move_on(cell, here, name)
                if why is None:
                    break
                self.log(move_failed=why, cell=cell)
                r = self.question("fix", f"Moving the discard to {cell}: {why}. Try again, or put it on {cell} by hand "
                                  "and press Done.", answers=["retry", "done", "end"],
                                  move=dict(tile=(self.cycle.choice or {}).get("tile", "the discard"),
                                            src=getattr(self, "source_cell", None) or (
                                                PUSH_CELL if name == PUSH_CELL else self.cycle.choice["slot"]), dst=cell))
                if r["say"] == "end":
                    self.note += f". The discard still lies on {name}: move it before the next turn"
                    return
                if r["say"] == "done":
                    self.log(done_by_operator="MOVE_DISCARD", cell=cell)
                    break
            rec = load(self.m)
            rec["river"] = [*rec.get("river", []), cell]
            save(self.m, rec)
            if self.game:
                self.game.moved(cell)
            self.outcome = "done"
            self.note = f"{self.cycle.choice['tile']} lies on {cell}. " + (f"{PUSH_CELL} is free for the next turn" if name == PUSH_CELL
                                                                         else "The shared spot B is free for the next turn")
        except Stopped:
            self.note = (f"The turn is done, but moving the discard to {cell} was stopped. Look where that tile is and put "
                         f"it on {cell} by hand. {PUSH_CELL if name == PUSH_CELL else 'The shared spot B'} must be empty before the next turn")
            raise
        finally:
            self.moving = None

    def lying_now(self, source):
        """Where the camera sees lying tiles near the move, the discard itself and the hand row left out."""
        seen, stamps, end = [], set(), time.monotonic() + 3.0
        while len(stamps) < 5 and time.monotonic() < end and not self.stopping:
            row = self.m.server.live_yolo.read()
            if "error" in row or row["stamp"] in stamps:
                time.sleep(0.03)
                continue
            stamps.add(row["stamp"])
            for b in row["boxes"]:
                xy = lying_xy(self.m.server.pickup_check.s, b["box"])
                if xy[0] > -88 and np.hypot(*(xy - source)) > 12 and not any(np.hypot(*(xy - p)) < 6 for p in seen):
                    seen.append(xy)
        known = [cell_xy(k) for k in load(self.m).get("river", [])]
        return [p for p in seen + known if min(np.hypot(*(p - source)), np.hypot(*(p - cell_xy(self.moving)))) < MOVE_NEAR_MM]

    def move_on(self, cell, here=None, name=PUSH_CELL):
        """None when the discard was moved from here (DH01 by default) to cell and that was checked, else the reason."""
        face = self.cycle.choice["tile"]
        here = np.array(DISCARD_CELLS[PUSH_CELL]) if here is None else np.asarray(here, float)
        v, = self.votes([(lying_xy, here, 2 * CELL_OK_MM)], lambda v: v.seen >= CHECK_MIN, 8.0)
        if v.seen < CHECK_MIN:
            return f"the camera does not see the discard on {name}"
        source = v.where()
        if cell not in HIDDEN:
            there, = self.votes([(lying_xy, cell_xy(cell), CELL_OK_MM + 4)], lambda v: v.n >= CHECK_MIN, 6.0)
            if there.seen > 3:
                return f"a {there.best()[0]} already lies on {cell}"
        else:                             # nobody but the operator can tell, and the record is only as good as "New hand"
            r = self.question("check", f"The camera cannot see {cell} behind the rack. Is {cell} empty?", answers=["yes", "no"])
            if r["say"] != "yes":
                return f"{cell} is not empty"
        lying = self.lying_now(source)
        twist = twist_of(self.m, source)
        self.log(move_from=source.round(1).tolist(), twist_deg=twist, cell=cell, lying=[p.round(1).tolist() for p in lying])
        if twist is not None and abs(twist) > TWIST_MAX_DEG:
            return f"the discard is turned {abs(twist):.0f} degrees, put it straight on {name}"
        yaw = twist or 0.0
        turned = "The camera could not measure its twist, the arm takes it as straight. " if twist is None else ""
        rec = load(self.m)
        if rec.get("move_ok") is not True:
            bad = self.web(lambda: start_move(self.m, source, yaw, cell, True, lying))
            if bad:
                return f"the dry run stopped: {bad.reason}"
            r = self.question("review", turned + f"Dry run of the move to {cell}: were the closed jaws over the middle of the tile "
                              f"on {name}, then over the middle of {cell}? Yes lets the arm move it now.",
                              answers=["yes", "no"])
            rec = load(self.m)
            rec.update(move_ok=r["say"] == "yes", move_dry_run=self.last_run)
            save(self.m, rec)
            if r["say"] != "yes":
                return "the dry run was not right"
        if self.ask_each:
            r = self.question("go", turned + f"Next: the left arm picks {face} up from {name} and sets it down on {cell}. "
                              "Keep hands clear.", answers=["go", "end"])
            if r["say"] == "end":
                raise Stopped()
        self.note = f"Moving {face} to {cell}"
        bad = self.web(lambda: start_move(self.m, source, yaw, cell, False, lying, auto=not self.ask_each))
        if bad:
            return bad.reason
        self.log(moved=dict(cell=cell, source_mm=source.round(1).tolist(), run=self.last_run))
        left, = self.votes([(lying_xy, here, 2 * CELL_OK_MM)], lambda v: v.n >= CHECK_MIN, 6.0)
        if left.seen > 3:
            return f"the camera still sees a tile on {name}"
        if cell in HIDDEN:
            r = self.question("check", f"The camera cannot see {cell} behind the rack. Does {face} lie face up on {cell}?",
                              answers=["yes", "no"])
            return None if r["say"] == "yes" else f"{face} is not on {cell}"
        v, = self.votes([(lying_xy, cell_xy(cell), 2 * CELL_OK_MM)], lambda v: v.seen >= CHECK_MIN, 12.0)
        got, share, _ = v.best()
        if v.seen < CHECK_MIN or got != face or share < CHECK_SHARE:
            return f"the camera does not see {face} on {cell} (reads {got})"
        off = float(np.linalg.norm(v.where() - cell_xy(cell)))
        return None if off <= CELL_OK_MM else f"{face} lies {off:.0f} mm from {cell}, put it on the cell"

    def describe(self, s):
        c = self.cycle
        if s.name == "DRAW_TILE":
            return f"the {s.arm} arm takes {self.plan['slot']} {self.plan['layer']} from the wall"
        if s.name == "FLIP_TILE":
            return "the left arm " + ("flips the tile upright" if self.plan["arm"] == "left" else
                                      "carries the tile to the flip spot and flips it upright")
        if s.name == "INSERT_HAND_TILE":
            return f"the left arm stands the new {self.cycle.drawn} into the free cell {s.target}"
        if s.name == "PICK_HAND_TILE":
            if HAND_PUSH:
                return f"the left arm pushes {s.face} in {s.source} over, face up, as in the hu"
            return f"the left arm takes {s.face} out of {s.source} and stands it on the flip spot"
        return f"the left arm pushes {c.choice['tile']} over onto {PUSH_CELL}"

    def paused(self):
        """TurnCycle stopped at a step: ask what to do."""
        c = self.cycle
        s = c.queue[0] if c.queue else None
        why = c.paused_reason
        if s is None:                     # a flower: the turn can not go on by itself
            self.question("end", f"{why}. Finish this turn by hand.", answers=["end"])
            raise Stopped()
        if s.name == "IDENTIFY_TILE":
            guesses = list((self.reading or {}).get("faces", {}))
            r = self.question("face", f"{why.split(': ', 1)[-1]}. Which tile is it?", answers=["face", "retry", "end"],
                              guesses=guesses)
        elif s.name == "DECIDE":
            r = self.question("fix", f"{why}. Put that right in Follow the game, then try again.", answers=["retry", "end"]) \
                if self.game else \
                self.question("end", f"{why}. This choice is yours. Finish the turn by hand.", answers=["end"])
        else:
            answers = ["retry", "end"] if s.name == "VERIFY_STATE" else ["retry", "done", "end"]
            r = self.question("fix", f"{why}. " + {
                "VERIFY_STATE": "Put it right, then look again.",
                "PICK_HAND_TILE": f"Try this step again, or put {s.face} from {s.source} face up on {HAND_CELL} by hand "
                                  "and press Done.",
                "DISCARD_TILE": f"Try this step again, or lay {(c.choice or {}).get('tile') or 'the tile'} from the flip "
                                f"spot face up on {PUSH_CELL} by hand and press Done."}.get(s.name, "Try this step again, or do it by hand and press Done."),
                answers=answers)
        if r["say"] == "end":
            raise Stopped()
        if r["say"] == "face":
            self.log(face_by_operator=r["face"], reading=self.reading)
            try:
                c.operator_done(face=r["face"])
            except ValueError as exc:
                c.paused_reason = f"IDENTIFY_TILE: {exc}"
        elif r["say"] == "done":
            self.log(done_by_operator=s.name)
            if s.name == "PICK_HAND_TILE":    # the person put it on HAND_CELL: VERIFY_STATE looks there
                self.discarded_by_hand, self.hand_landed = True, None
            c.operator_done()
        else:
            c.retry()

    def by_hand(self, s, why):
        """The operator does this step of a hand tile discard. Result of the step."""
        c = self.cycle
        if s.name == "INSERT_HAND_TILE":
            text = f"Please stand the new {c.drawn} from the flip spot into the free cell {s.target} of HuBot's hand, face toward HuBot"
            move = dict(tile=c.drawn, src="F", dst=s.target)
        else:
            text = f"Please put {s.face} from {s.source} of HuBot's hand face up on {HAND_CELL}"
            move = dict(tile=s.face, src=s.source, dst=HAND_CELL)
        # move: for the page's 3D table twin, an arrow from where the tile is to where the person puts it
        if s.name == "INSERT_HAND_TILE":          # the camera says Done by itself (watch_insert)
            text += ". HuBot goes on by itself once the camera sees it in the row"
        r = self.question("hand", f"{text}. {why}.", answers=["done", "end"], move=move,
                          watch=None if s.name != "INSERT_HAND_TILE" else (c.drawn, s.target, dict(c.hand_map)))
        if r["say"] == "end":
            raise Stopped()
        if r.get("auto"):
            self.say(f"Thank you. The left arm starts in {AUTO_GO_S:.0f} seconds. Keep hands clear.")
            end = time.monotonic() + AUTO_GO_S
            while time.monotonic() < end:
                if self.stopping:
                    raise Stopped()
                time.sleep(0.1)
        self.log(done_by_operator=s.name, why=why)
        if s.name == "PICK_HAND_TILE":
            self.discarded_by_hand = True
        return Result(True, "done by the operator", dict(by="operator", why=why))

    # Steps, called by TurnCycle ------------------------------------------------------------------------------------------
    def run_step(self, s):
        return dict(DRAW_TILE=self.draw, PLACE_IN_BUFFER=self.placed, FLIP_TILE=self.flip, IDENTIFY_TILE=self.read,
                    DISCARD_TILE=self.push, VERIFY_STATE=self.verify, INSERT_HAND_TILE=self.carry,
                    PICK_HAND_TILE=self.carry)[s.name](s)

    def carry(self, s):
        """The left arm stands the drawn tile into the free cell, or the hand tile onto the flip spot (hand_insert)."""
        from scripts import hand_insert
        put_in = s.name == "INSERT_HAND_TILE"
        cell = s.target if put_in else s.source
        kind = "insert" if put_in else "remove"
        if put_in and INSERT_BY_PERSON:
            return self.by_hand(s, f"Then the left arm takes {self.cycle.choice['tile']} out of "
                                f"{self.cycle.choice['slot']} and discards it")
        if not put_in and HAND_PUSH:
            return self.hand_push(s)
        if s.arm != ARM or s.source != "F" and put_in:
            return self.by_hand(s, "This step is not one the arm does")
        if cell not in hand_insert.CELLS:
            lo, hi = hand_insert.CELLS[0], hand_insert.CELLS[-1]
            if put_in:
                why = (f"The arm can not reach {cell}: at the end of the row its wrist can not turn the jaws square to "
                       f"the tile. It reaches {lo} to {hi}. Once this turn is done the hand's empty cell is "
                       f"{self.cycle.choice['slot']}, so from the next turn on the arm does this itself. Next time, set "
                       f"the hand up with its empty cell between {lo} and {hi}")
            else:
                why = (f"The arm can not reach {cell}; it reaches {lo} to {hi}. Every copy of {s.face} in the hand "
                       f"lies outside those cells")
            return self.by_hand(s, why)
        stand = np.array(FLIP_MM) + STAND_OFF_MM
        if put_in:
            v, = self.votes([(standing_xy, stand, STAND_NEAR_MM)], lambda v: v.seen >= 8, 8.0)
            if v.seen < 8:
                return Result(False, "the camera does not see where the new tile stands")
            source, target = v.where(), hu_push.slot_xy(cell)
        else:
            source, target = hu_push.slot_xy(cell), stand
        others = {k: hu_push.slot_xy(k) for k in self.cycle.hand_map if k != cell}
        if not put_in:      # the new tile already stands in its cell: hand_map takes it in only when the turn is done
            others.update({e["step"]["target"]: hu_push.slot_xy(e["step"]["target"]) for e in self.cycle.log
                           if e["ok"] and e["step"]["name"] == "INSERT_HAND_TILE"})
        lying = self.lying_near([source, target])
        rec = load(self.m)
        if rec.get(f"carry_ok_{kind}") is not True:
            bad = self.web(lambda: start_carry(self.m, kind, source, target, others, lying, True))
            if bad:
                return Result(False, f"the dry run stopped: {bad.reason}", bad.evidence)
            r = self.question("review", f"Dry run of the arm {'standing the new tile into' if put_in else 'taking a tile out of'} "
                              "the hand: were the closed jaws over the middle of the tile, then over the middle of "
                              + ("the free cell" if put_in else "the flip spot") + "? Yes lets the arm do it now.",
                              answers=["yes", "no"])
            rec = load(self.m)
            rec.update({f"carry_ok_{kind}": r["say"] == "yes", f"carry_dry_run_{kind}": self.last_run})
            save(self.m, rec)
            if r["say"] != "yes":
                return self.by_hand(s, "The dry run was not right")
        self.note = self.describe(s)
        bad = self.web(lambda: start_carry(self.m, kind, source, target, others, lying, False, auto=not self.ask_each))
        if bad:
            return bad
        if put_in:          # the flip spot must be free for the hand tile
            v, = self.votes([(standing_xy, stand, STAND_NEAR_MM)], lambda v: v.n >= CHECK_MIN, 6.0)
            if v.seen > 3:
                return Result(False, "the camera still sees a tile standing on the flip spot", dict(run=self.last_run))
            return Result(True, "", dict(run=self.last_run))
        v, = self.votes([(standing_xy, stand, STAND_NEAR_MM)], lambda v: v.seen >= READ_MIN, READ_S)
        face, share, _ = v.best()
        if v.seen < CHECK_MIN or face != s.face or share < CHECK_SHARE:
            return Result(False, f"the flip spot should show {s.face} standing, the camera reads {face}", dict(v.view(), run=self.last_run))
        self.stand = v.where()
        return Result(True, "", dict(v.view(), run=self.last_run))

    def hand_push(self, s):
        """PICK_HAND_TILE as the hu push of the hand tile's own slot (HAND_PUSH). It lays the tile face up behind its slot,
        which is the discard: DISCARD_TILE has nothing left to do, VERIFY_STATE looks there."""
        slot, face = s.source, s.face
        if slot not in HAND_PUSH_SLOTS:
            return self.by_hand(s, f"The left arm's push reaches {HAND_PUSH_SLOTS[0]} to {HAND_PUSH_SLOTS[-1]} only")
        land = np.asarray(hu_push.slot_xy(slot), float) + [LAND_MM, 0.0]
        there = self.lying_near([land], HAND_LAND_FREE_MM)
        if there:
            return self.by_hand(s, f"A tile already lies where the push would lay {face}, at ({there[0][0]:.0f}, "
                                f"{there[0][1]:.0f}) mm")
        standing = sorted(set(self.cycle.hand_map) | {e["step"]["target"] for e in self.cycle.log
                                                      if e["ok"] and e["step"]["name"] == "INSERT_HAND_TILE"})
        self.note = self.describe(s)
        bad = self.web(lambda: start_hand_push(self.m, slot, standing, not self.ask_each))
        if bad:
            return bad
        v, = self.votes([(lying_xy, land, HAND_LAND_NEAR_MM)], lambda v: v.seen >= CHECK_MIN, 10.0)
        got, share, _ = v.best()
        if v.seen < CHECK_MIN or got != face or share < CHECK_SHARE:
            sees = f"reads {got}" if v.seen >= 3 else "does not see a tile"
            r = self.question("check", f"The camera {sees} in front of {slot}. Does {face} lie face up there?",
                              answers=["yes", "no"])
            if r["say"] != "yes":
                return Result(False, f"{face} does not lie face up in front of {slot}", dict(v.view(), run=self.last_run))
            self.log(hand_push_seen_by_operator=dict(slot=slot, camera=v.view()))
            self.seen_by_operator = v.seen < CHECK_MIN
        self.hand_landed = v.where() if v.seen >= 3 else land
        self.log(hand_pushed=dict(slot=slot, face=face, at_mm=self.hand_landed.round(1).tolist(), run=self.last_run))
        return Result(True, "", dict(v.view(), run=self.last_run, at_mm=self.hand_landed.round(1).tolist()))

    def lying_near(self, points, within=60.0):
        """Table mm of the discards the camera sees lying near these points, and those the record has in the river."""
        seen, stamps, end = [], set(), time.monotonic() + 3.0
        while len(stamps) < 5 and time.monotonic() < end and not self.stopping:
            row = self.m.server.live_yolo.read()
            if "error" in row or row["stamp"] in stamps:
                time.sleep(0.03)
                continue
            stamps.add(row["stamp"])
            for b in row["boxes"]:
                xy = lying_xy(self.m.server.pickup_check.s, b["box"])
                if xy[0] > -88 and not any(np.hypot(*(xy - p)) < 6 for p in seen):
                    seen.append(xy)
        known = [cell_xy(k) for k in load(self.m).get("river", [])]
        return [p for p in seen + known if min(np.hypot(*(p - np.asarray(q))) for q in points) < within]

    def web(self, start):
        """Start one website run and wait for its end. None when it completed, else a Result with the reason."""
        end = time.monotonic() + PAGE_WAIT_S
        while time.monotonic() - self.m.last_poll > 0.8:        # every run needs a page that is open now
            if self.stopping or time.monotonic() > end:
                return Result(False, "the website page is not open")
            time.sleep(0.05)
        before = self.m.job
        try:
            start()
        except ValueError as exc:
            return Result(False, f"not started: {exc}")
        job = self.m.job
        if job is before:
            return Result(False, "the run did not start")
        while not job.finished or job.torque_on:
            if self.stopping and not job.stop_requested:
                job.request_stop()
            if self.m.closed.is_set():
                return Result(False, "the dashboard closed")
            time.sleep(0.1)
        job.review_kept = True            # the turn's own camera checks answer for it
        if self.stopping:
            return Result(False, "stopped")
        if not job.completed:
            why = getattr(job, "why_stopped", None)
            return Result(False, why or job.status, dict(run=str(job.out),
                                                         returned=getattr(job, "returned_by_itself", False) is True))
        self.last_run = str(job.out)
        return None

    def ready(self, arm):
        """None once the pick checks pass. Checks that only wait (reach map being worked out, a depth reading a few
        seconds old) are waited for up to READY_WAIT_S. A check that says bad fails the step at once."""
        end = time.monotonic() + READY_WAIT_S
        while not self.stopping:
            state = self.m._readiness(arm)
            if state["ready"]:
                return None
            wrong = [c for c in state["checks"] if c["state"] == "bad"]
            if wrong or time.monotonic() > end:
                return Result(False, "not ready to pick: " + "; ".join(
                    f"{c['name']}: {c['text']}" for c in (wrong or [c for c in state["checks"] if c["state"] == "wait"])))
            self.note = "Waiting before the draw: " + "; ".join(
                c["text"] for c in state["checks"] if c["state"] == "wait")
            time.sleep(0.5)
        return Result(False, "stopped")

    def draw(self, s):
        p, arm = self.plan, s.arm
        bad = self.ready(arm)
        if bad:
            return bad
        self.note = LABELS["DRAW_TILE"]
        bad = self.web(lambda: self.m._start(dict(
            action="start", arm=arm, mode="grasp", ack=True, auto=True, direct=True, pin=p["pin"], layer=p["layer"],
            slot=p["slot"]), place=lambda row, model: check_place(self.m, p["spot_mm"], row, model, yaw=self.place_yaw(arm)),
            place_yaw=self.place_yaw(arm)))
        return bad or (self.placed(s) if arm == "left" else Result(True, "", dict(run=self.last_run)))

    def place_yaw(self, arm):
        """The set down angle of the drawn tile: straight on B for the right arm (BUFFER_YAW_DEG), as it lands else."""
        return BUFFER_YAW_DEG if arm == "right" and tuple(self.plan.get("spot_mm") or ()) == tuple(SHARED_MM) else None

    def placed(self, s):
        """Where the drawn tile really lies, from the overhead picture."""
        seen = []
        t = find_back(self.m, self.at, BACK_LOOK_S, seen)
        if t is None:
            pic = keep_miss(seen, f"{self.id}-place")
            return Result(False, f"the camera does not see the tile at ({self.at[0]:.0f}, {self.at[1]:.0f}) mm",
                          dict(picture=pic))
        return Result(True, "", dict(tile_mm=[t["x_mm"], t["y_mm"]], yaw_deg=t["yaw_deg"]))

    def flip(self, s):
        seen = []
        t = find_back(self.m, self.at, BACK_LOOK_S, seen)
        if t is None:
            pic = keep_miss(seen, f"{self.id}-flip")
            return Result(False, "the camera does not see the green back of the drawn tile on its spot in "
                          f"{BACK_LOOK_S:.0f} s of pictures" + (f" (last one: {pic})" if pic else ""), dict(picture=pic))
        pin = self.m.server.pickup_check.s.project([[t["x_mm"], t["y_mm"], 14.0]])[0].round().astype(int).tolist()
        bad = self.web(lambda: self.m._flip_start(dict(action="flip_start", pin=pin, spot=None, balls=True, pause=False,
                                                       ack=True), only=FLIP_MM, auto=True))
        if bad:
            self.at = np.array(FLIP_MM) if self.plan["arm"] == "right" and find_back(self.m, FLIP_MM) else self.at
            return bad
        return self.stood(t)

    def stood(self, t):
        """FLIP_TILE's result once its run completed: the camera must see the tile standing (STOOD_MIN)."""
        stand = np.array(FLIP_MM) + STAND_OFF_MM
        v, = self.votes([(standing_xy, stand, FLIPPED_NEAR_MM)], lambda v: v.seen >= STOOD_MIN, STOOD_S)
        if v.seen >= STOOD_MIN:
            return Result(True, "", dict(run=self.last_run, tile=t, standing=v.view()))
        back = find_back(self.m, FLIP_MM, BACK_LOOK_S)
        self.log(flip_not_standing=dict(standing=v.view(), back=back, run=self.last_run))
        if back is not None:              # face down near F: a second flip starts from there (Try again)
            self.at = np.array([back["x_mm"], back["y_mm"]])
            return Result(False, "the tile fell back face down when the jaws opened. Try again flips it once more. Or "
                          "stand it up by hand, face toward HuBot, and press Done",
                          dict(run=self.last_run, fell_mm=self.at.round(1).tolist()))
        return Result(False, f"the camera does not see the tile standing on the flip spot (seen in {v.seen} of {v.n} "
                      "pictures). Stand it up by hand, face toward HuBot, and press Done",
                      dict(run=self.last_run, standing=v.view()))

    def votes(self, looks, enough, limit_s):
        """Vote objects filled from detector rows taken from now on. looks: [(place, spot, within mm)]."""
        out, last, t0 = [Vote() for _ in looks], None, time.monotonic_ns()
        end = time.monotonic() + limit_s
        while time.monotonic() < end and not self.stopping and not enough(*out):
            row = self.m.server.live_yolo.read()
            if "error" in row or row["stamp"] == last or row["stamp"] < t0:
                time.sleep(0.03)
                continue
            last = row["stamp"]
            for v, (place, spot, within) in zip(out, looks):
                v.add(nearest(self.m.server.pickup_check.s, row["boxes"], place, spot, within))
        return out

    def read(self, s):
        def clear(v):
            _, share, conf = v.best()
            return share >= READ_SHARE and conf >= READ_CONF
        v, = self.votes([(standing_xy, np.array(FLIP_MM) + STAND_OFF_MM, FLIPPED_NEAR_MM)],
                        lambda v: v.seen >= READ_ENOUGH or v.seen >= READ_MIN and clear(v), READ_S)
        self.reading = v.view()
        face, share, conf = v.best()
        if v.seen < READ_MIN:
            return Result(False, f"the standing tile was readable in {v.seen} of {v.n} pictures only", self.reading)
        self.stand = v.where()
        if not (share >= READ_SHARE and conf >= READ_CONF_ALL or share >= READ_MAJORITY and conf >= READ_CONF):
            return Result(False, "the camera reads " + ", ".join(f"{k} in {n}" for k, n in v.faces.most_common(3))
                          + f" of {v.seen} pictures (confidence {conf:.2f})", self.reading)
        return Result(True, "", dict(self.reading, share=round(share, 2), confidence=round(conf, 2)), face, conf)

    def push(self, s):
        if self.discarded_by_hand:
            return Result(True, "done by the operator", dict(by="operator"))
        if self.hand_landed is not None:
            return Result(True, "laid face up by the hand push", dict(at_mm=self.hand_landed.round(1).tolist()))
        if self.stand is None:            # the operator named the face: the place still comes from the camera
            v, = self.votes([(standing_xy, np.array(FLIP_MM) + STAND_OFF_MM, FLIPPED_NEAR_MM)],
                            lambda v: v.seen >= 8, 8.0)
            if v.seen < 8:
                return Result(False, "the camera does not see where the flipped tile stands")
            self.stand = v.where()
        lands = self.stand + [LAND_MM, 0]
        miss = float(np.linalg.norm(lands - DISCARD_CELLS[PUSH_CELL]))
        if miss > CELL_OK_MM - 2:
            return Result(False, f"from where the tile stands the push would end {miss:.0f} mm from {PUSH_CELL}",
                          dict(stand_mm=self.stand.tolist()))
        auto = load(self.m).get("push_ok") is True and not self.ask_each
        bad = self.web(lambda: start_push(self.m, self.stand, auto))
        if bad is not None and bad.evidence.get("returned") and not self.stopping:
            # the run refused while hovering and went back by itself: once more with fresh pictures, then a person
            self.log(push_retry=bad.reason, run=bad.evidence.get("run"))
            self.say(f"The push refused ({bad.reason}). HuBot tries once more")
            bad = self.web(lambda: start_push(self.m, self.stand, auto))
        self.stand = None                 # a retry measures again
        self.pushed = self.pushed or bad is None
        return bad or Result(True, "", dict(run=self.last_run, expected_miss_mm=round(miss, 1)))

    def verify(self, s):
        """The discard lies face up on its cell, nothing stands on the flip spot any more, and a new hand tile is in."""
        pushed = self.hand_landed is not None and not self.discarded_by_hand
        cell = self.hand_landed if pushed else np.array(DISCARD_CELLS[s.source])
        where = f"in front of {self.cycle.choice['slot']}" if pushed else f"on {s.source}"
        v, up = self.votes([(lying_xy, cell, 2 * CELL_OK_MM), (standing_xy, np.array(FLIP_MM) + STAND_OFF_MM, 10.0)],
                           lambda v, up: v.seen >= CHECK_MIN, 12.0)
        face, share, _ = v.best()
        self.landed = v.view()
        if pushed and self.seen_by_operator and v.seen < CHECK_MIN:
            off = 0.0                     # the camera could not see it after the push either, the operator saw it
        else:
            if v.seen < CHECK_MIN:
                return Result(False, f"the camera sees no tile {where}", self.landed)
            off = float(np.linalg.norm(v.where() - cell))
            if face != s.face or share < CHECK_SHARE:
                return Result(False, f"{where} should show {s.face}, the camera reads {face}", self.landed)
            if off > CELL_OK_MM:
                return Result(False, f"{s.face} lies {off:.0f} mm from {'where the push laid it' if pushed else s.source}"
                              + ("" if pushed else ", put it on the cell"), self.landed)
        if self.cycle.choice["source"] == "hand":
            if up.seen > 3:
                return Result(False, f"the new {self.cycle.drawn} still stands on the flip spot", self.landed)
            rack = steady_hand(self.m).get("rack") or []
            i, old = int(s.target[1:]) - 1, int(self.cycle.choice["slot"][1:]) - 1
            if i >= len(rack) or rack[i] != self.cycle.drawn:
                return Result(False, f"{s.target} should show {self.cycle.drawn}, the camera reads "
                              f"{rack[i] if i < len(rack) else None}", self.landed)
            if old < len(rack) and rack[old]:
                return Result(False, f"{self.cycle.choice['slot']} should be empty, the camera reads {rack[old]} there", self.landed)
        self.note = (f"{s.face} lies face up {where}" if pushed else f"{s.face} lies on {s.source}, {off:.0f} mm from its middle")
        return Result(True, "", dict(self.landed, off_mm=round(off, 1)))


class MoveOn(Turn):
    """Only tidy(), as a press of its own: a recorded hand's discard goes on from DH01 once nobody can claim it."""

    def __init__(self, m, face, *, ask, game, src=PUSH_CELL, at_mm=None):
        threading.Thread.__init__(self, daemon=True)
        self.m, self.id, self.game = m, secrets.token_hex(6), game
        self.plan = dict(slot=src, layer="", arm=ARM, move=face)
        self.source_cell = src
        self.source_mm = None if src == PUSH_CELL else np.asarray(at_mm if at_mm is not None else cell_xy(src), float)[:2]
        self.ask_each, self.active, self.stopping, self.need = ask, True, False, None
        self.reply, self.cv = None, threading.Condition()
        self.note, self.started, self.outcome, self.moving = f"Moving {face} on", time.monotonic(), None, None
        self.stand = self.landed = self.reading = self.hand_landed = None
        self.cycle = SimpleNamespace(choice=dict(tile=face, source="drawn", slot=None), log=[], queue=[], drawn=None, status="done")

    def run(self):
        self.log(start=self.plan)
        try:
            self.tidy()
            self.outcome = self.outcome or "stopped"
        except Stopped:
            self.outcome = "stopped"
        except Exception as exc:
            self.outcome, self.note = "stopped", f"The move ended: {type(exc).__name__}: {exc}"
            print(self.note, flush=True)
        finally:
            self.finish()


class ClaimDiscard(Turn):
    """HuBot's discard right after its own Pong or Chi: no draw, only the discard from the hand (user 2026-12-19: "build the
    discard after a claim turn, since we did this movement in hu movement"). The left arm pushes the chosen hand tile
    over, face up, as the hu reveal does (hand_push, H05 to H15). The flow records the discard from its own view once
    the turn says the tile landed. A failed push asks: try again, or put the tile on `cell` by hand and press Done."""

    def __init__(self, m, face, slot, hand_map, *, cell, ask, game):
        threading.Thread.__init__(self, daemon=True)
        self.m, self.id, self.game = m, secrets.token_hex(6), game
        self.plan = dict(slot=slot, layer="", arm=ARM, discard=face)
        self.cell = cell or HAND_CELL
        self.ask_each, self.active, self.stopping, self.need, self.spoken = ask, True, False, None, None
        self.reply, self.cv = None, threading.Condition()
        self.note, self.started, self.outcome, self.moving = f"Discarding {face} from {slot}", time.monotonic(), None, None
        self.at = np.array(FLIP_MM)
        self.stand = self.landed = self.reading = self.hand_landed = None
        self.pushed = self.discarded_by_hand = self.seen_by_operator = False
        self.step = Step("PICK_HAND_TILE", ARM, slot, None, face)
        self.cycle = SimpleNamespace(choice=dict(tile=face, source="hand", slot=slot), log=[], queue=[self.step],
                                     drawn=None, status="running", hand_map=dict(hand_map))

    def run(self):
        s, c = self.step, self.cycle
        self.log(start=self.plan)
        try:
            while True:
                if self.stopping:
                    raise Stopped()
                if self.ask_each:
                    say = self.question("go", f"Next: {self.describe(s)}. Keep hands clear.", answers=["go", "end"])
                    if say["say"] == "end":
                        raise Stopped()
                t0 = time.monotonic()
                r = self.hand_push(s)
                c.log.append(dict(step=asdict(s), ok=r.ok, reason=r.reason, seconds=round(time.monotonic() - t0, 2),
                                  evidence=r.evidence))
                self.log(step=c.log[-1])
                if r.ok:
                    break
                fix = self.question("fix", f"{LABELS[s.name]}: {r.reason}. Try this step again, or put {s.face} from "
                                    f"{s.source} face up on {self.cell} by hand and press Done.", answers=["retry", "done", "end"],
                                    move=dict(tile=s.face, src=s.source, dst=self.cell))
                if fix["say"] == "end":
                    raise Stopped()
                if fix["say"] == "done":
                    self.log(done_by_operator=s.name)
                    self.discarded_by_hand, self.hand_landed = True, None
                    c.log.append(dict(step=asdict(s), ok=True, reason="done by the operator", seconds=None, evidence={}))
                    break
            c.queue, c.status = [], "done"
            self.outcome = "done"
            self.note = self.game.landed(None if self.discarded_by_hand else self.hand_landed) if self.game else (
                f"{s.face} lies on {self.cell}" if self.discarded_by_hand else f"{s.face} lies face up in front of {s.source}")
        except Stopped:
            self.outcome = self.outcome or "stopped"
        except Exception as exc:
            self.outcome, self.note = "stopped", f"The discard ended: {type(exc).__name__}: {exc}"
            print(self.note, flush=True)
        finally:
            self.finish()


class ClaimShow(Turn):
    """HuBot's own Chi, Pong or Kong: the left arm pushes the claim tiles out of the hand, face up, as the hu does
    (hand_push, H05 to H15), and a person takes them with the claimed tile to the meld cells. 2026-12-19 operator:
    "during chi or pong or gang is it possible to push which tiles that is needed to be a group? and then human will
    help him put it on the inner hubot m side". The run records nothing: the flow records the claim once the claimed
    tile left its cell and the rack lacks these tiles. Every tile it laid is named to the flow (Game.shown), which
    leaves it out of the discards. pushes: [(slot, face)] in push order. then: the person's words after the run."""

    OWN_MM = 12.0                         # a tile this close to one this run laid is that tile, not a stranger

    def __init__(self, m, claimed, pushes, hand_map, *, then, ask, game, dst=None, arms=None):
        threading.Thread.__init__(self, daemon=True)
        self.m, self.id, self.game, self.dst = m, secrets.token_hex(6), game, dst or "M"
        # arms: {slot: arm}. A tile in the right arm's share makes it one run of both arms at once (web_motion's
        # _hu_both_start in its claim mode: the hu's gates and the two arm coordinator keep them apart)
        self.arms = dict(arms or {k: ARM for k, _ in pushes})
        self.dual = any(a == "right" for a in self.arms.values())
        slot, face = pushes[0]
        self.plan = dict(slot=slot, layer="", arm=ARM, claim=claimed, pushes=[list(p) for p in pushes])
        self.cell, self.claimed, self.then = HAND_CELL, claimed, then
        self.ask_each, self.active, self.stopping, self.need, self.spoken = ask, True, False, None, None
        self.reply, self.cv = None, threading.Condition()
        self.note, self.started, self.outcome, self.moving = (f"Showing {' '.join(f for _, f in pushes)} for the claim of "
                                                              f"{claimed}"), time.monotonic(), None, None
        self.at = np.array(FLIP_MM)
        self.stand = self.landed = self.reading = self.hand_landed = None
        self.pushed = self.discarded_by_hand = self.seen_by_operator = False
        self.steps = [Step("PICK_HAND_TILE", ARM, k, None, f) for k, f in pushes]
        self.mine, self.by_person = [], []
        self.cycle = SimpleNamespace(choice=dict(tile=face, source="hand", slot=slot), log=[], queue=list(self.steps),
                                     drawn=None, status="running", hand_map=dict(hand_map))

    def describe(self, s):
        return f"the left arm pushes {s.face} in {s.source} over, face up, for the claim of {self.claimed}"

    def lying_near(self, points, within=60.0):
        """As Turn's, without the claim tiles this run laid itself: the hu lays its tiles side by side too."""
        return [p for p in super().lying_near(points, within)
                if all(np.hypot(*(np.asarray(p, float) - q)) > self.OWN_MM for q in self.mine)]

    def by_hand(self, s, why):
        r = self.question("hand", f"Please take {s.face} out of {s.source} of HuBot's hand: it goes with the claimed "
                          f"{self.claimed} to HuBot's meld cells. {why}. Then press Done.", answers=["done", "end"],
                          move=dict(tile=s.face, src=s.source, dst=self.dst))
        if r["say"] == "end":
            raise Stopped()
        self.log(done_by_operator=s.name, slot=s.source, why=why)
        return Result(True, "done by the operator", dict(by="operator", why=why))

    def shown_check(self, s):
        """After a push of both arms: the camera must see s's tile face up in front of its slot, or a person says so."""
        land = np.asarray(hu_push.slot_xy(s.source), float) + [LAND_MM, 0.0]
        v, = self.votes([(lying_xy, land, HAND_LAND_NEAR_MM)], lambda v: v.seen >= CHECK_MIN, 10.0)
        got, share, _ = v.best()
        if v.seen < CHECK_MIN or got != s.face or share < CHECK_SHARE:
            sees = f"reads {got}" if v.seen >= 3 else "does not see a tile"
            r = self.question("check", f"The camera {sees} in front of {s.source}. Does {s.face} lie face up there?",
                              answers=["yes", "no"])
            if r["say"] != "yes":
                return Result(False, f"{s.face} does not lie face up in front of {s.source}", v.view())
        xy = v.where() if v.seen >= 3 else land
        return Result(True, "", dict(v.view(), at_mm=np.asarray(xy, float).round(1).tolist()))

    def run_dual(self):
        """Both arms push their claim tiles at once. A tile already lying where one would land goes to the person, as in
        hand_push. A run that stops asks: try the rest again, or take them by hand."""
        c, todo = self.cycle, list(self.steps)
        for s in list(todo):
            land = np.asarray(hu_push.slot_xy(s.source), float) + [LAND_MM, 0.0]
            there = self.lying_near([land], HAND_LAND_FREE_MM)
            if there:
                self.by_hand(s, f"A tile already lies where the push would lay {s.face}, at ({there[0][0]:.0f}, "
                             f"{there[0][1]:.0f}) mm")
                self.by_person.append(s.face)
                todo.remove(s)
                c.hand_map.pop(s.source, None)
        while todo:
            if self.stopping:
                raise Stopped()
            orders = {a: [s.source for s in todo if self.arms[s.source] == a] for a in ("left", "right")}
            words = " and ".join(f"{s.face} from {s.source} ({self.arms[s.source]} arm)" for s in todo)
            if self.ask_each:
                say = self.question("go", f"Next: both arms push {words} over, face up. Keep hands clear.",
                                    answers=["go", "end"])
                if say["say"] == "end":
                    raise Stopped()
            self.note, t0 = f"Both arms push {words} over", time.monotonic()
            bad = self.web(lambda: self.m._hu_both_start(dict(action="hu_both_start", mode="hu-both", ack=True,
                                                              direct=True), claim=dict(orders=orders)))
            pushed = set(getattr(self.m.job, "pushed", ()) or ())
            self.log(claim_both=dict(orders=orders, pushed=sorted(pushed), ok=bad is None, run=self.last_run,
                                     why=None if bad is None else bad.reason, seconds=round(time.monotonic() - t0, 1)))
            for s in [s for s in todo if s.source in pushed]:
                r = self.shown_check(s)
                c.log.append(dict(step=asdict(s), ok=r.ok, reason=r.reason, seconds=None, evidence=r.evidence))
                self.log(step=c.log[-1])
                if r.ok:
                    self.mine.append(np.asarray(r.evidence["at_mm"], float))
                    if self.game:
                        self.game.shown(s.face, r.evidence["at_mm"])
                else:
                    self.by_person.append(s.face)      # not where it should be: the person finds it
                todo.remove(s)
                c.hand_map.pop(s.source, None)
            if not todo:
                break
            why = bad.reason if bad is not None else "these were not pushed"
            fix = self.question("fix", f"Showing {' '.join(s.face for s in todo)}: {why}. Try those again, or take them "
                                f"out of {' '.join(s.source for s in todo)} by hand and press Done. They go with the "
                                f"claimed {self.claimed} to HuBot's meld cells.", answers=["retry", "done", "end"],
                                move=dict(tile=todo[0].face, src=todo[0].source, dst=self.dst))
            if fix["say"] == "end":
                raise Stopped()
            if fix["say"] == "done":
                self.log(done_by_operator="claim tiles", slots=[s.source for s in todo])
                self.by_person += [s.face for s in todo]
                for s in todo:
                    c.hand_map.pop(s.source, None)
                todo = []
        c.queue = []

    def run(self):
        c = self.cycle
        self.log(start=dict(self.plan, arms=self.arms))
        try:
            for s in ([] if self.dual else self.steps):
                c.choice = dict(tile=s.face, source="hand", slot=s.source)
                while True:
                    if self.stopping:
                        raise Stopped()
                    if self.ask_each:
                        say = self.question("go", f"Next: {self.describe(s)}. Keep hands clear.", answers=["go", "end"])
                        if say["say"] == "end":
                            raise Stopped()
                    t0 = time.monotonic()
                    r = self.hand_push(s)
                    c.log.append(dict(step=asdict(s), ok=r.ok, reason=r.reason, seconds=round(time.monotonic() - t0, 2),
                                      evidence=r.evidence))
                    self.log(step=c.log[-1])
                    if r.ok and r.evidence.get("by") == "operator":
                        self.by_person.append(s.face)
                        break
                    if r.ok:
                        xy = np.asarray(r.evidence["at_mm"], float)
                        self.mine.append(xy)
                        if self.game:
                            self.game.shown(s.face, xy.tolist())
                        break
                    fix = self.question("fix", f"Showing {s.face} from {s.source}: {r.reason}. Try this push again, or take "
                                        f"{s.face} out of {s.source} by hand and press Done. It goes with the claimed "
                                        f"{self.claimed} to HuBot's meld cells.", answers=["retry", "done", "end"],
                                        move=dict(tile=s.face, src=s.source, dst=self.dst))
                    if fix["say"] == "end":
                        raise Stopped()
                    if fix["say"] == "done":
                        self.log(done_by_operator=s.name, slot=s.source)
                        c.log.append(dict(step=asdict(s), ok=True, reason="done by the operator", seconds=None, evidence={}))
                        self.by_person.append(s.face)
                        break
                c.hand_map.pop(s.source, None)        # no longer standing: the next push plans without it
                c.queue = c.queue[1:]
            if self.dual:
                self.run_dual()
            c.queue, c.status = [], "done"
            self.outcome = "done"
            self.note = "Now a person: " + self.then
        except Stopped:
            self.outcome = self.outcome or "stopped"
        except Exception as exc:
            self.outcome, self.note = "stopped", f"The claim push ended: {type(exc).__name__}: {exc}"
            print(self.note, flush=True)
        finally:
            self.finish()


class Backend:
    """TurnCycle wants an object whose run(step) does the step. Turn.run is already the thread's."""

    def __init__(self, turn):
        self.turn = turn

    def run(self, step):
        return self.turn.run_step(step)


def hand_push_job(m, s, slot, standing, auto):
    """The hu push of one hand slot, as the hu reveal and the Take a tile tab push it (hu_push.HuPush). Built, not
    started. standing: the hand slots where a tile stands now (the new tile included)."""
    from scripts import web_motion as wm

    class TurnHandPush(ReturnsOnRefusal, default_hold.Holds, wm.WebHuPush):     # takes over a left arm held at its default position
        pass

    auto = bool(auto)
    args = hu_push.args_for(ARM, [slot], hand=list(standing), auto=auto)
    args.direct = auto
    job = TurnHandPush(args, m._model(ARM), None, (s.feeds["rgb"], s.feeds[ARM]))
    job.own_process, job.hu_retired = True, True          # not part of the hu reveal's record of laid tiles
    job.survey_id, job.web_mode = m.survey_id(), "turn-hand-push"
    job.status = "Checking the push with the arm model. Torque goes on after this"
    return job


def start_hand_push(m, slot, standing, auto):
    """Start TurnHandPush as start_push starts its run: the right arm's real pose is read first."""
    from scripts.check_rest_pose import read_arm
    other = "right"
    s = m._free_arm(ARM)
    held = m.holds[other].active
    with m.lock:
        m.reading = True
    try:
        try:
            raw = m.holds[other].positions() if held else m._read_exclusively(other, read_arm)
        except (RuntimeError, OSError) as exc:
            raise ValueError(f"Cannot read the {other} arm to keep clear of it: {exc}") from exc
        job = hand_push_job(m, s, slot, standing, auto)
        job.avoid = hu_push.OtherArm(job.model, m._model(other), raw)
        job.other_place = ("held still where it is now" if held else "still where it is now, torque off") + \
            " (its position was just read)"
        job.log({"web_start": dict(mode="turn-hand-push", slot=slot, standing=list(standing), other_raw=raw, auto=auto)})
        with m.lock:
            if m.job is not None and (not m.job.finished or m.job.torque_on):
                raise ValueError("A run is still active")
            m._retire_hu()
            m.job, m.message, m.heartbeat_stopped = job, "", False
            m.hu_parked.pop(ARM, None)
    finally:
        m.reading = False
    m._launch_job(job)


def start_push(m, stand_mm, auto):
    """Start TurnPush as web_take starts its runs: the right arm's real pose is read first."""
    from scripts.check_rest_pose import read_arm
    other = "right"
    s = m._free_arm(ARM)
    held = m.holds[other].active
    with m.lock:
        m.reading = True
    try:
        try:
            raw = m.holds[other].positions() if held else m._read_exclusively(other, read_arm)
        except (RuntimeError, OSError) as exc:
            raise ValueError(f"Cannot read the {other} arm to keep clear of it: {exc}") from exc
        job = push_job(m, s, stand_mm, auto)
        job.avoid = hu_push.OtherArm(job.model, m._model(other), raw)
        job.log({"web_start": dict(mode="turn-push", stand_mm=np.asarray(stand_mm).tolist(), other_raw=raw, auto=auto)})
        with m.lock:
            if m.job is not None and (not m.job.finished or m.job.torque_on):
                raise ValueError("A run is still active")
            m._retire_hu()
            m.job, m.message, m.heartbeat_stopped = job, "", False
            m.hu_parked.pop(ARM, None)
    finally:
        m.reading = False
    m._launch_job(job)


def cell_xy(cell):
    """Table mm of any discard cell."""
    from scripts import stack_height
    for k, xy, _w, _d in stack_height._cells():
        if k == cell:
            return np.asarray(xy, float)
    raise KeyError(cell)


def blocks_next_turn(xy):
    """Why a discard lying at xy (table mm) is in the next turn's way, or None: the drag from the shared spot B to the
    flip spot F, and the flip push from where the flipped tile stands to DH01, need KEEP_CLEAR_MM around them. A rough
    rule of distances, not an arm model plan: each motion still checks its own way."""
    p = np.asarray(xy, float)
    stand = np.array(FLIP_MM) + STAND_OFF_MM
    for a, b, what in ((SHARED_MM, FLIP_MM, "the drag from the shared spot to the flip spot"),
                       (stand, DISCARD_CELLS[PUSH_CELL], f"the flip push to {PUSH_CELL}")):
        a, b = np.asarray(a, float), np.asarray(b, float)
        t = float(np.clip(np.dot(p - a, b - a) / np.dot(b - a, b - a), 0.0, 1.0))
        d = float(np.linalg.norm(p - (a + t * (b - a))))
        if d < KEEP_CLEAR_MM:
            return f"it lies {d:.0f} mm from {what}"
    return None


def lying_gap(model, q, raw_open, lying):
    """Least top view gap between the gripper parts below a lying tile's top (+1 mm) and the lying tiles (table mm,
    in the model frame). hand_pick.neighbour_gap_mm is the same for standing tiles."""
    import cv2
    tip = model.tip(q) * 1000
    band = hand_pick.THICK_MM + 1.0 - tip[2]
    if band <= 0 or not len(lying):
        return 99.0
    worst = 99.0
    for _, pts in hu_push.jaw_section(model, q, band_mm=band, grip_raw=raw_open):
        hull = cv2.convexHull(np.float32(pts + tip[:2])).reshape(-1, 2)
        for c in lying:
            worst = min(worst, hand_pick._poly_gap(hull, hand_pick._rect(c, *LIE_HALF)))
    return float(worst)


def twist_of(m, at_mm):
    """Degrees the discard at at_mm is turned from straight, or None when the camera cannot tell."""
    from scripts.tile_back_fit import fit_face_up
    frame = m.server.feeds["rgb"].get()[0]
    t = None if frame is None else fit_face_up(frame, m.server.pickup_check.s.project, at_mm)
    if t is None or t["iou"] < TWIST_IOU or np.hypot(t["x_mm"] - at_mm[0], t["y_mm"] - at_mm[1]) > TWIST_AGREE_MM:
        return None
    return t["yaw_deg"]


def move_job(m, s, model, other, source_mm, yaw_deg, cell, dry, lying, auto=False):
    """hand_move.FlatTake from the discard at source_mm to cell, also kept clear of the lying tiles. Built, not started."""
    from scripts import hand_move
    from scripts import web_motion as wm

    class TurnMove(default_hold.Holds, wm._BrowserGate, hand_move.FlatTake):
        def plan_end(self, name, xy, yaw, shift=(0.0, 0.0), held=False):
            p = super().plan_end(name, xy, yaw, shift, held)
            near = [np.asarray(c, float) - shift for c in self.lying]
            qa, qg = self.model.q(p.raw_above), self.model.q(p.raw_grip)
            gap = min(lying_gap(self.model, (1 - t) * qa + t * qg, p.open_raw, near) for t in np.linspace(0, 1, 8))
            if gap < hand_pick.KEEP_MM:
                raise gt.Halt(f"{name} ({xy[0]:.0f}, {xy[1]:.0f}) mm: the open jaws would come {gap:.1f} mm from a "
                              "lying tile" + ("" if held else f". Put the discard straight on the middle of {PUSH_CELL}"))
            return p

    # auto (2026-12-19, operator: no presses in the trial): a real run of an approved move goes through its "Press c"
    # checks by itself, as the draw and the flip do. A dry run always waits. STOP still stops it at any time.
    auto = bool(auto) and not dry
    args = SimpleNamespace(dry_run=dry, grasp=not dry, arm=ARM, auto=auto, direct=auto,
                           tile_width=gt.TILE_SHORT_MM, open_raw=None)
    job = TurnMove(args, model, None, (s.feeds["rgb"], s.feeds[ARM]), source_mm=np.asarray(source_mm, float),
                   yaw_deg=yaw_deg, target_mm=cell_xy(cell), neighbours_mm=list(hand_pick.hand_positions().values()),
                   other=other)
    job.lying = [np.asarray(c, float) for c in lying]
    job.prompt_id = None
    job.mode, job.web_mode = "take", "take-pick-dry" if dry else "take-pick"
    job.survey_id = m.survey_id()
    return job


def start_move(m, source_mm, yaw_deg, cell, dry, lying, auto=False):
    """Start TurnMove as start_push starts its run: the right arm's real pose is read first."""
    from scripts.check_rest_pose import read_arm
    other = "right"
    s = m._free_arm(ARM)
    held = m.holds[other].active
    with m.lock:
        m.reading = True
    try:
        try:
            raw = m.holds[other].positions() if held else m._read_exclusively(other, read_arm)
        except (RuntimeError, OSError) as exc:
            raise ValueError(f"Cannot read the {other} arm to keep clear of it: {exc}") from exc
        model = m._model(ARM)
        job = move_job(m, s, model, hu_push.OtherArm(model, m._model(other), raw), source_mm, yaw_deg, cell, dry,
                       lying, auto)
        job.log({"web_start": dict(mode=job.web_mode, source_mm=np.asarray(source_mm).tolist(), yaw_deg=yaw_deg, cell=cell,
                                   lying=[c.tolist() for c in job.lying], other_raw=raw)})
        with m.lock:
            if m.job is not None and (not m.job.finished or m.job.torque_on):
                raise ValueError("A run is still active")
            m._retire_hu()
            m.job, m.message, m.heartbeat_stopped = job, "", False
            m.hu_parked.pop(ARM, None)
    finally:
        m.reading = False
    m._launch_job(job)


class Follows:
    """web_flip.Gripper where the arm really is while a HandCarry runs: its model pose plus the job's offset now."""

    def __init__(self, gripper, job):
        self.gripper, self.job = gripper, job

    def points(self, q, below_mm=1e9):
        return self.gripper.points(q, below_mm) + np.r_[getattr(self.job, "offset", np.zeros(2)), 0.0]


def carry_job(m, s, model, other, kind, source_mm, target_mm, others, lying, dry, auto=False):
    """hand_insert.HandCarry from source_mm to target_mm (table mm). Built, not started. NOT COMMISSIONED."""
    from scripts import hand_insert, web_flip
    from scripts import web_motion as wm

    TurnCarry = type("TurnCarry", (default_hold.Holds, wm._BrowserGate, hand_insert.HandCarry), dict(kind=kind))
    auto = bool(auto) and not dry          # as move_job: a real run of an approved carry, never a dry run
    args = hu_push.args_for(ARM, [], hand=hu_push.ALL_HAND_SLOTS, auto=auto)
    args.dry_run, args.direct, args.auto = dry, auto, auto
    job = TurnCarry(args, model, None, (s.feeds["rgb"], s.feeds[ARM]))
    job.source_mm, job.target_mm = np.asarray(source_mm, float), np.asarray(target_mm, float)
    job.others = {k: np.asarray(v, float) for k, v in others.items()}
    job.lying = [np.asarray(c, float) for c in lying]
    job.avoid, job.own_process = other, False
    job.slots = []
    from scripts.physical_session import synchronized
    pair = synchronized(m.server.feeds, ("rgb", "depth"), {})
    image, _ = pair.get("rgb", (None, 0))
    depth, t = pair.get("depth", (None, 0))
    if image is None or depth is None or not 0 <= time.monotonic() - t < 0.5:
        raise ValueError("No fresh depth picture to check the space over the hand")
    heights = web_flip.look(m.server.pickup_check, image, depth, job.source_mm,     # the carried tile left out
                            keep=lambda pts: web_flip.hand_shadow(m.server.pickup_check)(pts))
    job.around = web_flip.Around(heights, Follows(web_flip.Gripper(model, hu_push.closed_grip_raw(ARM)), job))
    job.prompt_id = None
    job.survey_id, job.web_mode = m.survey_id(), job.mode
    job.status = "Checking the whole way with the arm model. Torque goes on after this"
    return job


def start_carry(m, kind, source_mm, target_mm, others, lying, dry, auto=False):
    """Start TurnCarry as start_move starts its run: the right arm's real pose is read first."""
    from scripts.check_rest_pose import read_arm
    other = "right"
    s = m._free_arm(ARM)
    held = m.holds[other].active
    with m.lock:
        m.reading = True
    try:
        try:
            raw = m.holds[other].positions() if held else m._read_exclusively(other, read_arm)
        except (RuntimeError, OSError) as exc:
            raise ValueError(f"Cannot read the {other} arm to keep clear of it: {exc}") from exc
        model = m._model(ARM)
        job = carry_job(m, s, model, hu_push.OtherArm(model, m._model(other), raw), kind, source_mm, target_mm, others,
                        lying, dry, auto)
        job.log({"web_start": dict(mode=job.web_mode, source_mm=job.source_mm.tolist(), target_mm=job.target_mm.tolist(),
                                   others={k: v.tolist() for k, v in job.others.items()},
                                   lying=[c.tolist() for c in job.lying], other_raw=raw)})
        with m.lock:
            if m.job is not None and (not m.job.finished or m.job.torque_on):
                raise ValueError("A run is still active")
            m._retire_hu()
            m.job, m.message, m.heartbeat_stopped = job, "", False
            m.hu_parked.pop(ARM, None)
    finally:
        m.reading = False
    m._launch_job(job)


def find_back(m, near_mm, limit_s=0.0, seen=None):
    """The face down tile lying by itself near near_mm, or None. limit_s: keep trying new pictures this long. 2026-12-18
    17:56 (turn bdd1fab00c60): one picture missed the tile the check before had found a minute earlier, twice, and the
    turn stopped; while the camera reopens there is no picture at all. seen: a list that gets the last picture tried."""
    from scripts.tile_back_fit import OVERHEAD_GREEN_HSV, fit_back
    end, last = time.monotonic() + limit_s, None
    while True:
        frame, stamp = m.server.feeds["rgb"].get()
        if frame is not None and stamp != last:
            last = stamp
            if seen is not None:
                seen[:] = [frame]
            t = fit_back(frame, m.server.pickup_check.s.project, near_mm, green_hsv=OVERHEAD_GREEN_HSV)
            if t is not None and np.hypot(t["x_mm"] - near_mm[0], t["y_mm"] - near_mm[1]) <= PLACED_NEAR_MM:
                return t
        if time.monotonic() >= end:
            return None
        time.sleep(0.1)


def keep_miss(seen, name):
    """Saves the picture a check did not find its tile in (runs folder, turn_pictures). Its path, or ""."""
    if not seen:
        return ""
    import cv2
    path = gt.runs_dir() / "turn_pictures" / f"{time.strftime('%Y%m%d-%H%M%S')}-{name}.jpg"
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(path), seen[0])
    except (OSError, cv2.error):
        return ""
    return str(path)


def flip_spot_problem(m):
    """None when the overhead depth sees the flip spot empty, else what is there. Checked before the right arm draws:
    2026-12-18 17:06 the turn drew W03 to B in 97 s, then the flip refused because a face down tile from an earlier
    try lay on F (the detector, which looks for faces, does not see a back)."""
    from scripts import web_flip
    from scripts.physical_session import synchronized
    pair = synchronized(m.server.feeds, ("rgb", "depth"), {})
    image, _ = pair.get("rgb", (None, 0))
    depth, t = pair.get("depth", (None, 0))
    if image is None or depth is None or not 0 <= time.monotonic() - t < 0.5:
        return "there is no fresh depth picture to check the flip spot"
    h = web_flip.look(m.server.pickup_check, image, depth, keep=web_flip.hand_shadow(m.server.pickup_check))
    return web_flip.spot_problem(h, FLIP_MM, np.array([15.0, 11.0]) + 4, "the flip spot")


# Website ------------------------------------------------------------------------------------------------------------------
def steady_hand(m, limit_s=4.0):
    """hand_watch's reading from pictures taken from now on. It only collects pictures while somebody asks."""
    stamps, end = set(), time.monotonic() + limit_s
    while True:
        v, row = m.server.hand_watch.view(), m.server.live_yolo.read()
        if "stamp" in row:
            stamps.add(row["stamp"])
        if len(stamps) > hand_advice.SAMPLES or time.monotonic() > end:
            return v
        time.sleep(0.05)


def hand_now(m, want=16, fewer=0):
    """{slot: face} of the tiles the camera reads steadily in the rack, 16 or `want` of them (fewer once HuBot has
    claimed), or up to `fewer` less (claim tiles already pushed out). ValueError with the reason otherwise."""
    v = steady_hand(m)
    rack = v.get("rack")
    if not rack:
        raise ValueError("The camera does not read HuBot's hand yet: " + str(v.get("text", "")))
    if v.get("shaky"):
        raise ValueError("The camera is not sure about " + ", ".join(v["shaky"]))
    hand = {f"H{i:02}": t for i, t in enumerate(rack, 1) if t}
    if not want - fewer <= len(hand) <= want:
        raise ValueError(f"HuBot's hand must show {want} tiles before it draws, the camera sees {len(hand)}")
    if any(t not in FACES for t in hand.values()):
        raise ValueError("Put the flowers aside first")
    if max(Counter(hand.values()).values()) > 4:
        raise ValueError("The camera reads the same tile five times. Check the hand")
    return hand


def tracker_for(hand):
    """A practice game: HuBot holds this hand and draws first. Nothing is written to the running game's record."""
    t = GameStateTracker()
    t.apply_event(GameEvent("turn-start", 1, EventType.HAND_STARTED, 0, robot_seat=0, robot_hand=tuple(hand.values())))
    return t


hand_shadow = web_flip.hand_shadow       # moved to web_flip 2026-12-18 16:00 (the flip planner uses it too)


def check_place(m, spot_mm, row, model, yaw=None):
    """spot_mm when the tile at row can be set down there, else ValueError.

    Not web_motion._check_destination: that one wants 35 mm of empty table all around, and counts whatever the depth
    camera sees in that direction. Behind the standing hand it sees the hand, so it refuses both of the turn's spots
    (real frames of 2026-12-17). Here every depth point counts where it really is, and instead of the 35 mm the open
    gripper itself is checked at the set down, 5 mm wider than it is, against everything seen plus the full hand."""
    from scripts import web_flip
    from scripts import web_motion as wm
    from scripts.physical_session import synchronized
    pair = synchronized(m.server.feeds, ("rgb", "depth"), {})
    image, _ = pair.get("rgb", (None, 0))
    depth, t = pair.get("depth", (None, 0))
    if image is None or depth is None or not 0 <= time.monotonic() - t < 0.5:
        raise ValueError("No fresh depth picture to check the spot")
    check, spot = m.server.pickup_check, np.asarray(spot_mm, float)
    h = web_flip.look(check, image, depth, keep=hand_shadow(check))
    if not h.free(spot, np.array([19.0, 19.0] if tuple(spot_mm) == SHARED_MM else [17.0, 14.0])):
        raise ValueError(f"The spot at ({spot[0]:.0f}, {spot[1]:.0f}) mm is not clear, or an arm or a hand hides it")
    for xy in hand_pick.hand_positions().values():
        h.box(xy, np.array([7.0, 11.0]) + 2, hand_pick.TALL_MM)
    h.done()
    raw, plans = wm.OPEN_RAW[model.arm], []
    try:
        gt.carry_plan_check(model, np.asarray(row["geometry"]["center_mm"], float), row["geometry"].get("yaw_deg"),
                            row.get("layout"), spot, raw, plans=plans, place_yaw_deg=yaw)
        grip = web_flip.Gripper(model, raw)
        for p in plans:
            tip = model.tip(p["q_dest"])
            low, err, _ = model.ik(np.r_[tip[:2], p["z_low"]], p["q_dest"][4], p["q_dest"])
            hit = h.hit(grip.points(low, 60.0)) if err <= 0.004 else None
            if err > 0.004 or hit:
                raise gt.Halt("out of reach low down" if not hit else
                              f"the gripper would touch something {hit[2]:.0f} mm high at ({hit[0]:.0f}, {hit[1]:.0f}) mm")
    except gt.Halt as exc:
        raise ValueError(f"The {model.arm} arm cannot set the tile down there: {exc}") from exc
    return [float(v) for v in spot]


def cell_clear(m):
    """ValueError when something lies where the pushed tile goes."""
    row = m.server.live_yolo.read()
    if "error" in row:
        raise ValueError(row["error"])
    hit = nearest(m.server.pickup_check.s, row["boxes"], lying_xy, np.array(DISCARD_CELLS[PUSH_CELL]),
                  float(2 * CELL_HALF[1]))
    if hit:
        raise ValueError(f"A {hit[0]} lies on or beside {PUSH_CELL}. The flip spot overlaps that cell, so it must be free")


def plan_turn(m, slot, layer, from_spot=False, want=16):
    """Everything that can be checked before an arm moves. dict for the page, ValueError with the first reason."""
    if slot not in layout_target.WALL or layer not in layout_target.LAYERS:
        raise ValueError("Choose a wall stack and top or bottom")
    arm = "right" if int(slot[1:]) <= 20 else "left"
    hand = hand_now(m, want)
    cell_clear(m)
    if not m.grasp_unlocked(ARM) or (arm == "right" and not from_spot and not m.grasp_unlocked(arm)):
        raise ValueError(f"The {arm} arm's picks are locked until a dry run on this camera survey is confirmed")
    # 2026-12-19, operator: "dont lock flip in next action button". A turn's flip goes on by itself (Turn.flip passes
    # auto=True) and the camera must see the tile standing afterwards (Turn.stood). The Flip tab keeps its own lock.
    s = m.server.pickup_check.s
    spot = SHARED_MM if arm == "right" else FLIP_MM
    px = lambda p: s.project([p])[0].round().astype(int).tolist()
    plan = dict(slot=slot, layer=layer, arm=arm, spot_mm=list(spot),
                pin=px([*layout_target.WALL[slot][0], layout_target.LAYERS[layer]]), hand=hand, from_spot=from_spot,
                push_ok=load(m).get("push_ok") is True)
    if arm == "right":
        bad = flip_spot_problem(m)
        if bad:
            raise ValueError(f"Before the turn: {bad}")
    if from_spot:
        if find_back(m, spot, BACK_LOOK_S) is None:
            raise ValueError(f"The camera sees no face down tile by itself at ({spot[0]:.0f}, {spot[1]:.0f}) mm")
    else:
        row, model = m._layout_row(dict(pin=plan["pin"], layer=layer, slot=slot)), m._model(arm)
        m._reach_check(row, model)
        check_place(m, spot, row, model)
    return plan


def launch(m, turn):
    """One turn at a time, and the recorded game must agree that now is the moment."""
    if turn.game:
        turn.game.begin(turn)             # before m.lock: the game has locks of its own
    try:
        with m.lock:
            if m.turn is not None and m.turn.active:
                raise ValueError("A turn is already running")
            m.turn = turn
        turn.start()
    except BaseException:
        if turn.game:
            turn.game.end()
        raise


def start_move_on(m, face, used, *, ask, game, src=PUSH_CELL, at_mm=None):
    """The press for MoveOn. used: the RIVER cells the record already knows. src, at_mm: the cell the record has the
    discard on, and where the camera saw it (a hand push lays it in front of the hand, not on DH01)."""
    if m.turn is not None and m.turn.active:
        raise ValueError("A turn is already running")
    m._free_arm(ARM)
    rec = load(m)
    rec["river"] = [k for k in RIVER if k in used]
    save(m, rec)
    launch(m, MoveOn(m, face, ask=ask, game=game, src=src, at_mm=at_mm))
    return m.status(heartbeat=False)


def start_claim_discard(m, face, slot, hand_map, *, cell, ask, game):
    """The press for ClaimDiscard (next_action). hand_map: {slot: face} the camera reads in HuBot's rack now."""
    if m.turn is not None and m.turn.active:
        raise ValueError("A turn is already running")
    if not HAND_PUSH or slot not in HAND_PUSH_SLOTS or hand_map.get(slot) != face:
        raise ValueError(f"The left arm can not push {face} over from {slot}")
    m._free_arm(ARM)
    launch(m, ClaimDiscard(m, face, slot, hand_map, cell=cell, ask=ask, game=game))
    return m.status(heartbeat=False)


def start_claim_show(m, claimed, pushes, hand_map, *, then, ask, game, dst=None, arms=None):
    """The press for ClaimShow (next_action). pushes: [(slot, face)], hand_map: {slot: face} the camera reads now,
    arms: {slot: arm} (the left arm alone when None)."""
    if m.turn is not None and m.turn.active:
        raise ValueError("A turn is already running")
    arms = dict(arms or {k: ARM for k, _ in pushes})
    reach = lambda k: k in RIGHT_PUSH_SLOTS if arms.get(k) == "right" else arms.get(k) == ARM and k in HAND_PUSH_SLOTS  # noqa: E731
    if not HAND_PUSH or not pushes or any(not reach(k) or hand_map.get(k) != f for k, f in pushes) \
            or len({k for k, _ in pushes}) != len(pushes):
        raise ValueError("The arms can not push these claim tiles over: " + " ".join(f"{f} from {k}" for k, f in pushes))
    m._free_arm(ARM)
    if "right" in arms.values():
        m._free_arm("right")
    launch(m, ClaimShow(m, claimed, pushes, hand_map, then=then, ask=ask, game=game, dst=dst, arms=arms))
    return m.status(heartbeat=False)


def command(m, body, game=None):
    """game: only next_action passes it, never a request of the page."""
    action = body["action"]
    if action in ("turn_plan", "turn_start"):
        need = {"action", "slot", "layer", "from_spot"} | ({"ask", "balls", "ack"} if action == "turn_start" else set())
        if set(body) != need or type(body["from_spot"]) is not bool:
            raise ValueError("Expected slot, layer and from_spot" + (", ask, balls and ack" if len(need) > 4 else ""))
        if m.turn is not None and m.turn.active:
            raise ValueError("A turn is already running")
        if game is None:
            from scripts.next_action import game_of
            if game_of(m) is not None:    # a practice turn would move tiles the record knows nothing about
                raise ValueError("A hand is being recorded. Play HuBot's turn with the Next action button, so that the record "
                                 "stays right")
        if action == "turn_plan":
            return dict(plan=plan_turn(m, body["slot"], body["layer"], body["from_spot"]))
        if body["ack"] is not True or type(body["ask"]) is not bool:
            raise ValueError("Expected ask and acknowledged")
        if body["balls"] is not True:
            raise ValueError("The flip needs the 4 mm balls on both left jaw tips. Fit them and tick the box")
        m._free_arm(ARM)                  # no other run, no other arm process, page open, speeds approved
        tracker = game.tracker() if game else None
        plan = plan_turn(m, body["slot"], body["layer"], body["from_spot"], len(tracker.snapshot().robot_hand) if game else 16)
        turn = Turn(m, plan, plan["hand"], tracker or tracker_for(plan["hand"]), ask=body["ask"], from_spot=body["from_spot"],
                    game=game)
        launch(m, turn)
        return m.status(heartbeat=False)
    if action == "turn_river":
        if set(body) != {"action", "clear"} or body["clear"] is not True:
            raise ValueError("Expected clear")
        if m.turn is not None and m.turn.active:
            raise ValueError("A turn is running")
        rec = load(m)
        rec["river"] = []
        save(m, rec)
        return m.status(heartbeat=False)
    if action == "turn_answer":
        if m.turn is None or not m.turn.active:
            raise ValueError("No turn is running")
        m.turn.answer(body)
        return m.status(heartbeat=False)
    raise ValueError("Unknown action")


def view(m):
    """For status(). Needs m.lock."""
    rec = load(m)
    used = rec.get("river", [])
    out = dict(push_ok=rec.get("push_ok") is True, move_ok=rec.get("move_ok") is True,
               carry_ok={k: rec.get(f"carry_ok_{k}") is True for k in ("insert", "remove")}, flip_mm=list(FLIP_MM),
               shared_mm=list(SHARED_MM), cell=PUSH_CELL, hand_cell=HAND_CELL, river=list(RIVER), river_used=used,
               river_next=next((k for k in RIVER if k not in used), None), run=None)
    t = m.turn
    if t is not None:
        c = t.cycle
        done = [dict(label=LABELS[e["step"]["name"]], ok=e["ok"], reason=e["reason"]) for e in c.log]
        ch = c.choice
        out["run"] = dict(
            id=t.id, active=t.active, outcome=t.outcome, note=t.note, need=t.need, done=done,
            now=None if not t.active else f"Move the discard to {t.moving}" if t.moving else
            LABELS[c.queue[0].name] if c.queue else None,
            next=[LABELS[s.name] for s in c.queue[1:]], drawn=c.drawn, reading=t.reading, landed=t.landed,
            choice=None if not ch else dict(tile=ch["tile"], source=ch.get("source"), slot=ch.get("slot")),
            seconds=round(time.monotonic() - t.started), slot=t.plan["slot"], layer=t.plan["layer"], arm=t.plan["arm"],
            moving=t.moving, say=getattr(t, "spoken", None),
            # the hand's free cell the new tile goes into (a hand tile discard), for the 3D table twin's route
            free=next((getattr(st, "target", None) for st in c.queue if st.name == "INSERT_HAND_TILE"), None)
            or next((e["step"].get("target") for e in c.log if e["step"]["name"] == "INSERT_HAND_TILE"), None))
    return out
