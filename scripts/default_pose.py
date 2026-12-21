"""Default position of each arm: save where it stands now, and drive back there (camera website, 2026-12-16).

Saving reads the joints with torque off (scripts/check_rest_pose.py) and moves nothing. A position outside the
approved range is not saved; the message names the range it needs.

GoDefault is one supervised run with the same limits, STOP and torque rules as a grasp. It goes straight when that
keeps the jaws high above every tile, else through hover_test, and is refused before torque when neither path is
clear of the table and the other arm.
"""

import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np

from scripts import check_rest_pose
from scripts import grasp_tile as gt
from scripts.real_arm_model import ARM

FILE = Path(__file__).resolve().parents[1] / "outputs/integration/web_motion/default_pose.json"
STRAIGHT_TIP_MM = 90      # the direct way only with the jaw tips this high all along (standing tiles are 30 mm)
THERE_RAW = 25            # every joint within this of the default: already there


def load():
    try:
        return json.loads(FILE.read_text())
    except (OSError, ValueError):
        return {}


def calibration_key(arm):
    """Saved raw numbers are only valid with the calibration they were read under."""
    cfg = json.loads((gt.WS / gt.MOTION_BY_ARM[arm]).read_text())
    cal = json.loads((gt.WS / cfg["calibration_file"]).read_text())
    return {j: [c["range_min"], c["range_max"], c["homing_offset"]] for j, c in sorted(cal.items())}


def get(arm):
    """Saved raw joints of this arm, or None (never saved, or the arm was recalibrated since)."""
    row = load().get(arm)
    if not row or row.get("calibration") != calibration_key(arm):
        return None
    return {j: int(row["raw"][j]) for j in ARM}


def save(arm, read=check_rest_pose.read_arm):
    """Read the arm (torque off) and store it. ValueError with a plain reason when it can not be the default."""
    raw = read(arm)
    report = check_rest_pose.check(arm, raw)
    bad = {j: v for j, v in report["joints"].items() if v["state"] != "ok"}
    if bad:
        raise ValueError(f"Not saved, the {arm} arm stands outside its approved range: " + "; ".join(
            f"{j} at {v['raw']}, approved {v['approved'][0]} to {v['approved'][1]}, "
            + (f"needs {v['proposed'][0]} to {v['proposed'][1]}" if v["proposed"] else
               f"and beyond the calibrated travel {v['travel'][0]} to {v['travel'][1]}: move it back a little")
            for j, v in bad.items()))
    if not report["path"]["ok"]:
        raise ValueError(f"Not saved: from here the jaws would pass only {report['path']['tip_mm']} mm above the "
                         "table on the way out. Fold the arm higher")
    data = load()
    data[arm] = dict(raw=raw, calibration=calibration_key(arm), time=time.strftime("%Y-%m-%d %H:%M:%S"))
    FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp = FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=1) + "\n")
    tmp.replace(FILE)
    return raw


def route(model, start, default, hover, avoid=None, fold=None):
    """[(raw goal, words)] from start to default, checked; [] when already there. ValueError: no clear path."""
    if max(abs(start[j] - default[j]) for j in ARM) <= THERE_RAW:
        return []
    qs, qd, qh = (model.q(r) for r in (start, default, hover))
    tip, link = model.path_minima(qs, qd)
    why = f"straight there the jaws pass {tip * 1000:.0f} mm above the table"
    if tip * 1000 >= STRAIGHT_TIP_MM and link * 1000 >= gt.MIN_LINK_PATH_MM:
        try:
            if avoid is not None:
                avoid.check_path(qs, qd, "going to the default position")
            return [(default, "move to the default position")]
        except ValueError as exc:
            why = str(exc)
    if fold is not None:
        # 2026-12-16 23:29: an arm that had sunk to 41 mm found no way, over the table it dipped to 38 mm. Up to the
        # folded pose first its jaws only rise. Same limits as over the table, then the direct way as above.
        qf = model.q(fold)
        (t1, l1), (t2, l2) = model.path_minima(qs, qf), model.path_minima(qf, qd)
        if t1 * 1000 >= gt.MIN_TIP_PATH_MM - 1 and t2 * 1000 >= STRAIGHT_TIP_MM and min(l1, l2) * 1000 >= gt.MIN_LINK_PATH_MM:
            try:
                if avoid is not None:
                    avoid.check_path(qs, qf, "going to the folded position")
                    avoid.check_path(qf, qd, "going to the default position")
                legs = [(dict(fold), "move to the folded position")]
                same = max(abs(fold[j] - default[j]) for j in ARM) <= THERE_RAW
                return legs if same else legs + [(default, "move to the default position")]
            except ValueError:
                pass
    for a, b in ((qs, qh), (qh, qd)):
        tip, link = model.path_minima(a, b)
        if tip * 1000 < gt.MIN_TIP_PATH_MM - 1 or link * 1000 < gt.MIN_LINK_PATH_MM:
            raise ValueError(f"No clear way to the default position: {why}, and over the table the jaws pass "
                             f"{tip * 1000:.0f} mm up (need {gt.MIN_TIP_PATH_MM}). Lift the arm by hand and try again")
        if avoid is not None:
            avoid.check_path(a, b, "going to the default position")
    return [(hover, "move to hover_test"), (default, "move to the default position")]


class GoDefault(gt.Grasp):
    """Drive one arm from wherever it stands to args.default_raw (its saved default, or the folded and turned away
    pose the hu plan assumes), then release torque."""

    def __init__(self, args, model, view, feeds):
        args.selected = None
        args.place_mm = None
        super().__init__(args, model, view, feeds)
        old = self.out
        self.out = gt.runs_dir() / f"{datetime.now():%Y%m%d-%H%M%S}-default-{self.arm}"
        self.out.mkdir(parents=True, exist_ok=True)
        try:
            old.rmdir()
        except OSError:
            pass
        self.mode, self.completed, self.avoid = "default", False, None
        self.default = {j: int(args.default_raw[j]) for j in ARM}
        self.place = getattr(args, "place_name", None) or "default position"
        self.hold_there = getattr(args, "hold_there", False)     # the website keeps torque on (scripts/default_hold.py)
        self.final_raw, self.on_done = None, None      # on_done(final_raw) after a completed move

    def legs(self, start):
        from scripts.default_hold import folded
        try:
            fold = folded(self.arm)
        except (ValueError, OSError):     # calibrated again: the two other ways remain
            fold = None
        try:
            return route(self.model, start, self.default, self.poses["hover_test"]["raw"], self.avoid, fold)
        except ValueError as exc:
            raise gt.Halt(str(exc)) from exc

    def go_home(self, why=""):
        """Return after a stop: plan again from where the arm holds now."""
        self.say(f"Going on to the {self.place}" + (f" ({why})" if why else ""))
        r = self.check(self.client.call("positions"), "read positions")
        for goal, what in self.legs({j: int(r["pos"][j]) for j in ARM}):
            self.move(goal, what)
        self.extended = False
        self.release()

    def sequence(self):
        self.snapshot("start")
        self.client = self.motor_client()
        if not self.client.hello.get("ok"):
            raise gt.Halt(f"motor server refused: {self.client.hello}")
        start = {j: int(self.client.hello["pos"][j]) for j in ARM}
        legs = self.legs(start)
        self.log({"go_default": dict(start=start, goal=self.default, legs=[w for _, w in legs])})
        if not legs and not self.hold_there and not self.torque_on:
            self.finish(start, f"The {self.arm} arm is already at its {self.place}")
            return
        self.gate(f"Move the {self.arm.upper()} arm to its {self.place}, then "
                  f"{'the motors hold it there' if self.hold_there else 'torque off'}. Press c to start.")
        r = self.check(self.client.call("enable"), "torque on")
        self.torque_on = True
        if r["pos"].get("gripper", self.jaws_touch) > self.jaws_touch + 30:
            self.gripper(self.client.hello["ranges"]["gripper"][0], "close gripper")
        self.say(f"Moving to the {self.place}")
        self.extended = len(legs) > 1

        def plain():
            for goal, what in legs:
                self.move(goal, what)
        # 2026-12-17: the legs route() checked, as one trajectory when this arm streams fast enough (floor: the lowest
        # route() allowed for any leg). A return after a stop (go_home) keeps the plain moves.
        floor = (gt.MIN_TIP_PATH_MM - 1) / 1000
        if getattr(self, "unattended", False):      # the automatic fold (page closed, warm elbow): nobody at the stop key
            plain()
        elif legs:
            self.travel([(goal, floor, 0) for goal, _ in legs], f"move to the {self.place}", plain)
        self.extended = False
        r = self.check(self.client.call("positions"), "read positions")
        self.release()
        self.finish({j: int(r["pos"][j]) for j in ARM}, f"The {self.arm} arm is at its {self.place}")

    def finish(self, raw, words):
        self.final_raw, self.completed = raw, True
        if self.on_done is not None:
            self.on_done(raw)
        self.say(words)
