"""Supervised pick of one mahjong tile with the real left SO-101, with live camera view.

    scripts/grasp_tile.py --inspect-target --target SNAPSHOT --survey SURVEY --table-pose POSE

Dashboard snapshots are diagnostic only. Both --dry-run and --grasp involve real
motion and require verified geometry and live authorization.

Steps (each waits for your key press):
  1. find the tile with the overhead camera
  2. torque on, move via hover_test to 80 mm above the tile
  3. align with the wrist camera until the tile is under the jaw centre (< 3 mm),
     turn the wrist so the jaws close across the tile's short side
  4. descend slowly to 30 mm above the tile and align again   (dry run ends here)
  5. open the gripper, descend to grasp height, close, lift 2 cm, put it back
  6. return via hover_test to rest and release torque

Window keys: c = continue at a prompt, SPACE = stop now (arm freezes where it is),
r = release torque after a stop (support the arm first), h = return to rest after
a stop, q = quit (only when torque is off).
Motor limits are enforced by so101_workspace/scripts/arm_server.py; it also needs
grasp.approved in configs/motion.json. The arm never waits at a stretched-out pose
for more than 2 minutes, and returns to rest if any motor reaches 55 C.
"""

import argparse
import json
import math
import os
import queue
import re
import subprocess
import sys
import textwrap
import threading
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import smooth_path  # noqa: E402
from camera_feeds import overhead_feed, wrist_feed  # noqa: E402
from camera_view import PANEL, overlay_overhead, overlay_wrist, text  # noqa: E402
from detect_tile import TableView, detect  # noqa: E402
from pin_target import match_target, pickup_candidate
from real_arm_model import (  # noqa: E402
    ARM,
    CPR,
    WS,
    RealArmModel,
    detect_tile_wrist,
    fit_tile_wrist,
)
from tile_back_fit import fit_back_wrist  # noqa: E402

# Settle recovery (2026-12-17, run 20261217-202158: the right arm's pan stopped 5 counts short above W01 against its
# approved settle tolerance of 4, and the whole pick stopped although the wrist camera alignment came next).
# Only a plain settle miss is recovered. Contact, tracking limit, operator, temperature and bus stops still stop.
# Nothing here changes a server limit: the arm server keeps its tolerances, and every retry is the same target at
# the same limits. Off until configs/settle_recovery.json has "approved": true.
SETTLE_RECOVERY_FILE = ROOT / "configs/settle_recovery.json"
SETTLE_MISS = "did not settle within tolerance"
SETTLE_RECOVERY_FLOWS = ("Grasp", "WebGrasp")   # when the file names none ("flows": the approved run classes, by name,
                                                # so that a subclass such as a calibration sweep never inherits it)
SETTLE_TWO_ARM_FLOWS = ("GatedWebHuPush",)      # both arms work at once: needs "two_arm_approved" as well
SETTLE_RETRIES = 2            # fresh settle attempts at the same target
SETTLE_RECOVER_MAX_RAW = 20   # a joint further off than this may be blocked (H12 run: elbow +92): always stop
SETTLE_ACCEPT_RAW = 10        # only where the wrist camera measures next: continue when every joint is this close


def settle_recovery_settings():
    """{"approved": bool, ...} from SETTLE_RECOVERY_FILE; missing or unreadable means not approved."""
    try:
        d = json.loads(SETTLE_RECOVERY_FILE.read_text())
    except (OSError, ValueError):
        return {"approved": False}
    return d if isinstance(d, dict) else {"approved": False}


NEIGHBOUR_MAX_MM = 30.0   # empty slot: offer only a wall slot this close (the next one, 22 mm pitch)
ARM_FILES_FOR_ID = {"left": ("configs/real_joint_map.yaml", "configs/wrist_camera.json", "configs/motion.json"),
                    "right": ("configs/real_joint_map_right.yaml", "configs/wrist_camera_right.json",
                              "configs/right/motion.json")}
WALL_FIT_ALONG_MM = 4.0     # accepted reading may move the target this far along the row from the slot + drift
WALL_FIT_ACROSS_MM = 8.0    # ... and this far across the row (stacks are not always on the line)
WALL_SHIFT_STEP_MM = 5.0    # print registration may change this much between frames (arm/camera error)
WALL_SHIFT_YAW_DEG = 2.0
WALL_SHIFT_REUSE_MAX = 2    # frames in a row the previous registration may stand in when the print is not seen
WALL_OCC_MIN_VISIBLE = 0.25  # occupancy is only judged when this much of the stack top is visible
WALL_OCC_MIN_GREEN = 0.5
SLOT_PRIOR_KEEP = 5       # accepted slot checks remembered per arm (median used as the prior)


def calibration_identity(model, survey_id=None):
    """What the arm model and its corrections depend on. Logged per run; remembered corrections are only
    reused under the same identity (joint map, wrist lens, motion profile, base, table survey)."""
    import hashlib
    files = {}
    for kind, rel in zip(("joint_map", "lens", "motion"), ARM_FILES_FOR_ID.get(getattr(model, "arm", "left"), ())):
        root = WS if kind == "motion" else ROOT
        path = Path(getattr(model, "map_path", root / rel)) if kind == "joint_map" else root / rel
        try:
            files[kind] = hashlib.sha256(path.read_bytes()).hexdigest()[:16]
        except OSError:
            files[kind] = None
    ident = dict(arm=getattr(model, "arm", None), base_mm=[round(float(v) * 1000, 2) for v in getattr(model, "base", [])],
                 survey=survey_id, **files)
    ident["key"] = hashlib.sha256(json.dumps(ident, sort_keys=True).encode()).hexdigest()[:16]
    return ident


def wall_slot_check(model, frame, q, tiles, target_xy, target_yaw, match, prior_mm=None):
    """(model frame tile on the target wall slot, info) or ValueError. Lines up the printed layout in the
    wrist view (scripts/layout_register.py, 2026-12-15) so the decision does not rest on the arm model's
    absolute accuracy. Tests replace this function.

    prior_mm (2026-12-15 evening, real run 20261215-201231 W04 upper refused with margin 0.09 although its best
    answer was the arm's usual (-9, +2) mm error): the model error earlier accepted checks measured. Used
    only to break ties: when the overall best hypothesis lies within PRIOR_WINDOW_MM of it, rivals further
    away (a slot 22 mm over) are dropped before the margin test. Otherwise the check is unchanged."""
    if str(ROOT) not in sys.path:
        sys.path.insert(1, str(ROOT))
    from scripts import layout_register
    reg = layout_register.register(model, frame, q, target_xy)
    used = False
    hyps = reg["hypotheses"]
    if prior_mm is not None and hyps:
        near = lambda h: np.hypot(h[2] - prior_mm[0], h[3] - prior_mm[1]) <= layout_register.PRIOR_WINDOW_MM
        close = next((h for h in hyps if near(h)), None)
        # 2026-12-16 (real run 20261216-141520, W04): jaws and tiles hid most lines and a line-up 27 mm away, one slot
        # over, scored 0.03 better. A calibrated arm is a few mm off, never a slot, so the close answer stands
        # unless the far one is clearly better (then the arm, sheet or calibration has moved: refuse as before).
        sure = getattr(model, "calibration_file", None) and close is not None and \
            close[0] - hyps[0][0] < layout_register.MARGIN_MIN_MM
        if near(hyps[0]) or sure:
            reg = dict(reg, hypotheses=[h for h in hyps if near(h)])
            used = True
    try:
        t, info = layout_register.slot_gate(reg, tiles, target_xy, target_yaw, match)
    except ValueError as exc:
        # 2026-12-15: the stacks may sit a few mm along their row from the print (the row adds up); accept
        # that only when the whole visible row agrees (layout_register.row_drift_gate), else the first reason.
        try:
            t, info = layout_register.row_drift_gate(reg, tiles, target_xy, target_yaw, match)
        except ValueError as drift_exc:
            raise ValueError(f"{exc} ({drift_exc})") from exc
    info["prior_mm"] = [round(float(v), 1) for v in prior_mm] if used else None
    return t, info

TILE_TOP = 0.014          # tile lying flat (measured 30 x 22 x 14 mm)
HOVER_ABOVE = 0.080       # jaw tips above the tile top while aligning
# How far the fingers may lean from vertical. 35 since 2026-12-16 (operator: "approve changing the fingers to 35"), it
# was 30 and the right arm stopped at 32 deg with W01's top tile in its jaws. Where there is a choice of height, one
# with at most LEAN_GOOD_DEG is still taken first.
LEAN_MAX_DEG = 35
LEAN_GOOD_DEG = 30
# Lower hovers when the fingers would lean past 30 deg (e.g. the right arm over a 28 mm stack top),
# as the reach scans do (80, 65, 45 mm); 50 mm stays above the 45 mm low alignment.
HOVER_CHOICES = (0.080, 0.065, 0.050)
HOVER_TRIES = [(lean, up) for lean in (LEAN_GOOD_DEG, LEAN_MAX_DEG) for up in HOVER_CHOICES]
DRY_ABOVE = 0.045         # last wrist alignment (and end of the dry run) this far above the tile top
GRASP_TIP_Z = 0.007       # jaw tips above the table when closing
LIFT = 0.020
DESCEND_STEP = 0.015
ALIGN_TOL_MM = 3.0
ALIGN_MAX_MM = 25.0       # largest correction trusted from one wrist measurement at hover height
LOW_ALIGN_MAX_MM = 8.0    # ... and once low
TILE_SHORT_MM = 22.0      # tile width across which the jaws close (measured)
JAW_CLEAR_MM = 6.0        # gap between the fixed jaw and the tile edge before closing
JAWS_TOUCH = 2058         # gripper raw where the empty jaws meet (2026-11-19 test, left arm)
# Per arm. Right: closed at 2057 before the 2026-12-14 recalibration; the gripper homing offset
# went -650 -> -450, so 1857 now (same as the joint map's raw_at_zero). The servo's own
# Min_Position_Limit is 1918 (end of the new calibration sweep, jaws about 8 mm apart), so an
# empty close stops there without stalling. Not yet measured with the jaws shut.
JAWS_TOUCH_BY_ARM = {"left": JAWS_TOUCH, "right": 1857}
MOTION_BY_ARM = {"left": "configs/motion.json", "right": "configs/right/motion.json"}
# A move longer than max_move_raw is sent as pieces of the same straight joint path, each this far under
# multi_joint.max_move_raw (the server measures from its last goal, which settle
# corrections can leave up to settle_correction_max_raw = 90 counts from the measured position).
MOVE_SLACK = 90
MOVE_SPLIT_MARGIN = 120
# 2026-12-15 evening: the left too. Its W40 dry run (20261215-204319) refused because the left model is about
# 16 mm off over its wall; replayed offline, the size fit + slot check accepts W40 (margin 0.33, model error
# about (-4, -8) mm) where the old absolute check lost the tile.
WRIST_FIT_ARMS = ("right", "left")   # known-size wrist fit (fit_tile_wrist) for layout targets
SLOT_CHECK_ARMS = ("right", "left")  # printed layout slot check for wall targets
SLOT_FOLLOW_MM = 10.0  # later wrist frames: the accepted wall tile moves at most this much in the model frame
CARRY_ABOVE = 0.060       # carry height: jaw tips this far above the grip height (tile bottom about 55 mm up)
CARRY_BOTTOM_MIN = 0.045  # 2026-12-16 (run 20261216-192005): over W01's top tile the full 60 mm lift leans the fingers 32 deg
                          # and the arm stopped holding the tile. A lower lift is used there, with the tile's bottom at least
                          # this high: 17 mm over a two tile wall, the arm sags about 5 mm
PLACE_ABOVE = 0.002       # release with the jaw tips this far above the grip height
RELEASE_RAISE_MAX = 0.006  # 2026-12-16 (run 20261216-221534): when the fingers would lean past LEAN_MAX at the usual
                           # release height, let go up to this much higher (the tile then drops at most 8 mm, flat)
GRIP_SAG = 0.003           # the measured grip height can end this far below the planned one (221534: 2 mm)
GRIP_HIGH = 0.004          # or this far above it (contact on the way down, then the 3 mm back off)
PREGRIP_SPARE_DEG = 1.0    # lean spare of the carry check made before the grip (grip pose predicted, not measured)
WEB_SPARE_DEG = 1.5        # and of the website's check of a destination (wrist roll and grip both predicted)
ROLL_RESID_MAX_DEG = 8.0  # largest jaw angle error accepted from the wrist roll limits
POSES_BY_ARM = {"left": "configs/poses.json", "right": "configs/right/poses.json"}
HOLD_LIMIT_S = 120
TEMP_LIMIT_C = 55
CONTACT_JOINTS = ["shoulder_lift", "elbow_flex", "wrist_flex"]
CONTACT_ZONE = 0.025      # contact checks only when the jaw tips go below tile top + this
# Speed, part A (2026-12-16, from the 227 s run 20261216-141706). Commanded speeds stay within motion.json.
# The measured jaw tip sits up to 18 mm BELOW the commanded height while the arm moves and until the server's
# settle correction (the elbow and the lift sag 30 to 40 counts), so the fast heights keep that much to spare.
FAST_FLOOR_PICK = 0.052   # jaw tips at transit speed down to here near a pick: 34 mm with the sag, above a two tile
#                           stack (28 mm) and a standing hand tile (30 mm)
FAST_FLOOR_PLACE = 0.045  # ... and above a destination the depth camera saw empty: held tile bottom 20 mm up with the sag
LAST_STEP = 0.004         # a contact checked step takes a smaller remainder than this with it (at most 19 mm)
NEAR_RISE = 0.020         # moving up from the table: this far at NEAR_SPEED_RAW, then transit speed
NEAR_SPEED_RAW = 50
CORRECT_WHILE_LOWERING_MM = 6.0   # destination correction up to this is made by the first lowering move
MIN_TIP_PATH_MM = 40
MIN_LINK_PATH_MM = 60


FAST_ARMS = ("right", "left")   # speed part A: plain pick and place. Left added 2026-12-16 evening: its tip sags at
                                # most 22 mm below the goal near the table (motor log grasp-20261216T120518Z), the right
                                # arm 28 mm (grasp-right-20261216T081711Z), so the right arm's fast floors hold for both
# Straight lines and one trajectory per free-air stretch (2026-12-16 evening, "glide"). Industrial pick and place does
# the same: a joint move (PTP) for the long way through free air, straight lines (LIN) to approach, lift and carry,
# blended corners so the arm never stops between them. Contact checked descents stay ordinary moves.
GLIDE_MIN_SPEED = 60      # streaming speed (counts/s) from which one trajectory is faster than stop and go moves.
                          # Right arm streaming is approved at 20, so it keeps the moves until that is raised
SLOW_MIN_S = 1.6           # arm_server: a contact checked slow part lasts at least CONTACT_BASELINE_S + 0.5 s
TRAVEL_CHECK_RAW = 30     # 2026-12-17 travel(): the other arm is checked along the blended path at least this often (counts)
GLIDE_ARMS = ("left", "right")   # right: streaming 100 approved 2026-12-16 22:06, air test PASS 22:10
                          # (stream_tests/20261216-220940-air-right: traj and stream, pan and 3-joint lift, worst lag 0.69
                          # of the limit, no tick misses, 37 C)
GLIDE_STEP = 0.008        # straight lines: one IK solution every this far
GLIDE_JUMP = 0.15         # rad, largest joint change between two samples (more means the IK switched branch)
HELD_CLEAR = 0.038        # bottom of a held tile while it moves sideways: two tile stack (28 mm) + 10 mm
DIRECT_TIP_MIN = 0.080    # rest to the tile without the hover_test detour only if the jaw tips stay this high (commanded:
                          # the left tip ran up to 37 mm below its goal during moves, the hand and stacks are 30 mm)
LAYER_CHECK_ARMS = ("right",)   # wrist stack count: 58 of 58 on real right frames, not reliable on the left yet
PLACE_AGREE_MM = 5.0      # calibrated arms: largest difference between the errors seen at the pick and at the place


def destination_check(model, frame, q, dest_xy, hide_px, prior_mm=None):
    """Printed layout check above the destination (test seam, like wall_slot_check)."""
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from scripts.layout_register import place_check
    # 2026-12-16 (real run 20261216-140751): the held tile hides the cells at the destination, so a second line-up
    # 6 mm away scored the same although the best one (0, +2) matched the pick's error (-2, +3). A calibrated arm's
    # error is a few mm and the same at pick and place, so that agreement settles the tie. Uncalibrated: as before.
    agree = PLACE_AGREE_MM if getattr(model, "calibration_file", None) else None
    return place_check(model, frame, q, dest_xy, hide_px=hide_px, prior_mm=prior_mm, agree_mm=agree)


def runs_dir():
    """Where run logs, snapshots and videos go: MAHJONG_RUNS_DIR (tests use a temp dir), else configs/storage.json
    runs_dir when its drive is mounted (the data HDD), else outputs/grasp_runs."""
    env = os.environ.get("MAHJONG_RUNS_DIR")
    if env:
        return Path(env)
    try:
        cfg = json.loads((ROOT / "configs/storage.json").read_text())
        p = Path(cfg["runs_dir"])
        if p.parent.is_dir():
            return p
        print(f"Note: {p.parent} is not available (data HDD not mounted?); saving this run under outputs/grasp_runs",
              flush=True)
    except (OSError, KeyError, ValueError):
        pass
    return ROOT / "outputs/grasp_runs"


class Halt(Exception):
    """Stop where we are: the arm holds and the operator decides (release or return)."""


class AutoReturn(Exception):
    """Go back to rest without waiting (hold time or temperature limit)."""


class CarryRefused(Exception):
    """The stepwise carry could not continue from the real carry pose; the tile was lowered again."""


class GlideOff(Exception):
    """A trajectory could not be planned or was refused before anything moved: use the ordinary moves."""


def carry_lifts(tile_top_m):
    """(greatest lean, lift above the grip height) to try for a carry: upright first, then highest (see
    CARRY_BOTTOM_MIN). 1 deg spare, because the same lift is planned again from the measured pose."""
    least = CARRY_BOTTOM_MIN - (tile_top_m - TILE_TOP)
    ups = [up for up in (0.060, 0.055, 0.050, 0.045, 0.040, 0.035) if least - 1e-9 <= up <= CARRY_ABOVE + 1e-9]
    return [(lean - 1, up) for lean in (LEAN_GOOD_DEG, LEAN_MAX_DEG) for up in ups]


def carry_plan_check(model, center_mm, yaw_deg, layout, place_mm, open_raw, spare=WEB_SPARE_DEG, plans=None,
                     place_yaw_deg=None):
    """The website's check of a destination (2026-12-16, run 20261216-221534): Grasp.plan_tile_carry for the grip the run
    will make on the tile at center_mm (its top face), from the tile angle and wrist rolls the run can choose.
    Halt with the reason when any of them could grip the tile but not set it down at place_mm (mm).
    plans: a list that gets every carry plan, for a caller that checks what stands around the destination.
    place_yaw_deg: the angle the run sets the tile down at (args.place_yaw_deg), so this checks the same carry."""
    from types import SimpleNamespace
    job = Grasp.__new__(Grasp)
    job.model, job.arm, job.layout = model, model.arm, layout
    job.top_m = center_mm[2] / 1000
    job.place_mm = [float(place_mm[0]), float(place_mm[1])]
    job.a = SimpleNamespace(tile_width=TILE_SHORT_MM, place_yaw_deg=place_yaw_deg)
    job.grip_width = TILE_SHORT_MM
    job.log = job.say = lambda *a, **k: None
    tile_c = np.asarray(center_mm[:2], float) / 1000
    lim = model.limits()[4]
    poses = json.loads((WS / POSES_BY_ARM[model.arm]).read_text())
    q_ht = model.q(poses["hover_test"]["raw"])
    starts = [q_ht[4], (lim[0] + lim[1]) / 2]        # the run turns the wrist from its start roll
    yaws = [0.0, 90.0] if yaw_deg is None else [float(yaw_deg)]
    done = []
    for yaw in yaws:
        for roll0 in starts:
            job.q = np.r_[q_ht[:4], roll0]
            for lean, above in HOVER_TRIES:
                try:
                    job.q, _ = job.plan(np.r_[tile_c, job.top_m + above], roll=roll0, seed=job.q, lean=lean)
                    break
                except Halt:
                    continue
            roll, _ = job.choose_grip(yaw)
            if any(abs(roll - r) < np.deg2rad(2) and w == job.grip_width for r, w in done):
                continue
            done.append((roll, job.grip_width))
            job.q, _ = job.plan(np.r_[tile_c, job.top_m + DRY_ABOVE], roll=roll, seed=job.q)
            plan = job.carry_check(tile_c, open_raw, spare=spare)
            if plans is not None:
                if isinstance(plan, dict) and place_yaw_deg is not None:
                    plan["place_yaw_got"] = getattr(job, "place_yaw_got", None)
                plans.append(plan)
    return True


def simulator_active():
    """True inside a connected_sim process (2026-12-15 incident: a sim run started the real arm server)."""
    for name in ("scripts.connected_sim", "connected_sim"):
        mod = sys.modules.get(name)
        if mod is not None and getattr(mod, "ACTIVE", None) is not None:
            return True
    return False


SENT_KEEP = 600        # motion goals kept per run for the dashboard's 3D path


def note_goal(log, cmd, kw):
    """Just before a motion goes to the motor server: its goal joints, kept on the run (log is the run's own log), so the
    dashboard's 3D table twin can draw the path so far and the motion going now (2026-12-19, operator: "give
    visualization inside the 3d map trajectory"). Only records. It never stops or changes the motion."""
    try:
        job = getattr(log, "__self__", None)
        if job is None or cmd not in ("move", "traj"):
            return
        if cmd == "move":
            goals = [kw.get("goal")]
        else:
            pts = kw.get("points") or []
            goals = [p.get("q") for p in pts[::max(1, len(pts) // 24)]] + [pts[-1].get("q")] if pts else []
        goals = [[float(g[j]) for j in ARM] for g in goals if isinstance(g, dict) and all(j in g for j in ARM)]
        if not goals:
            return
        sent = job.__dict__.setdefault("sent_goals", [])
        sent.extend(goals)
        del sent[:-SENT_KEEP]
        job.sent_total = getattr(job, "sent_total", 0) + len(goals)
        job.sent_leg = len(goals)      # the last sent_leg goals are the motion going now
    except Exception:
        pass


class ArmClient:
    def __init__(self, log, arm="left", *, twin_feed=None, ready=None):
        if simulator_active():
            raise RuntimeError("refusing to start the real motor server inside a simulation process")
        self.log = log
        if arm not in ("left", "right"):
            raise ValueError(f"unknown arm {arm!r}")
        # Always name the arm explicitly: never inherit SO101_ARM from the shell.
        self.twin_feed = twin_feed
        args = ["./scripts/run.sh", "python", "scripts/arm_server.py", "--allow-motion"]
        options = dict(cwd=WS, env=dict(os.environ, SO101_ARM=arm),
                       stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1,
                       # Ctrl+C in the terminal must not reach the motor server: 2026-12-17 00:06 it cut torque at
                       # once and the held arm dropped, before the dashboard could fold it. When this side ends, the
                       # server sees its input close and holds 15 s as documented.
                       start_new_session=True)
        self.p = (twin_feed.launch(args, options, ready) if twin_feed is not None
                  else subprocess.Popen(args, **options))
        self.lock = threading.Lock()
        self.n = 0
        try:
            self.hello = self._reply(0)
            if self.twin_feed is not None and not ready():
                raise Halt("Control session expired while connecting to the arm")
        except Exception:
            if self.twin_feed is not None:
                self.close()
            raise

    def _send(self, msg):
        with self.lock:
            try:
                self.p.stdin.write(json.dumps(msg) + "\n")
                self.p.stdin.flush()
            except (ValueError, OSError) as exc:   # closed by the window (main thread) or the server exited
                raise Halt(f"motor server connection closed ({exc.__class__.__name__})") from None

    def _reply(self, mid):
        while True:
            line = self.p.stdout.readline()
            if not line:
                raise Halt("motor server exited (see the terminal for its message)")
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                # 2026-12-17: keep the server's settle messages ("shoulder_pan stopped -5 from target; correction
                # 2/4"); they were dropped, so a settle stop could not show whether the corrections ran.
                if "correction" in line:
                    self.log({"server": line.strip()})
                continue
            if r.get("id") == mid:
                return r

    def call(self, cmd, **kw):
        self.n += 1
        msg = dict(id=self.n, cmd=cmd, **kw)
        note_goal(self.log, cmd, kw)
        self._send(msg)
        r = self._reply(self.n)
        self.log({"call": msg, "reply": {k: v for k, v in r.items() if k != "id"}})
        return r

    def stop(self):
        try:
            self._send({"id": "stop", "cmd": "stop"})
        except Exception:
            pass

    def close(self):
        try:
            self.p.stdin.close()
            self.p.wait(timeout=30)
        except Exception:
            self.p.kill()
        finally:
            if self.twin_feed is not None:
                self.twin_feed.released(self.p)


class Grasp(threading.Thread):
    fast = False   # speed part A, set in __init__ (subclasses and the left arm keep the old motion)

    @staticmethod
    def fast_for(arm, cls):
        """Speed part A only for the plain right arm pick and place: Grasp itself or the dashboard's WebGrasp
        (which only adds the browser keys). Stand, Flip, HuPush, CalibSweep and the left arm keep the old motion."""
        return arm in FAST_ARMS and cls.__name__ in ("Grasp", "WebGrasp") and cls.run is Grasp.run

    def __init__(self, args, model, view, feeds):
        super().__init__(daemon=True)
        self.a, self.model, self.view = args, model, view
        self.overhead, self.wrist = feeds
        self.selected = getattr(args,"selected",None)
        self.top_m = self.selected["geometry"]["center_mm"][2]/1000 if self.selected else TILE_TOP
        self.keys = queue.Queue()
        self.client = None
        self.q = None
        self.tiles_overhead = []
        self.wrist_tiles = []
        self.slot_view = None     # last wall slot check for the live wrist view: accepted/refused, margin, shift
        self.status = "starting"
        self.prompt = None
        self.offset_mm = None
        self.temps = {}
        self.torque_on = False
        self.finished = False
        self.stop_requested = False
        self.extended = False
        self.grip_raw = None
        self.prompt_keys = ()
        self.gate_started = None
        self.hold_limit_active = False
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        self.out = runs_dir() / f"{stamp}-{'dry' if args.dry_run else 'grasp'}"
        self.out.mkdir(parents=True, exist_ok=True)
        self.events = []
        self.arm = getattr(args, "arm", "left")
        self.fast = self.fast_for(self.arm, type(self))
        if getattr(model, "arm", "left") != self.arm:
            raise ValueError(f"model is for the {model.arm} arm, run is for the {self.arm} arm")
        self.jaws_touch = JAWS_TOUCH_BY_ARM[self.arm]
        self.poses = json.loads((WS / POSES_BY_ARM[self.arm]).read_text())
        self.place_mm = getattr(args, "place_mm", None)  # table x, y (mm) to carry the tile to, or None
        self.layout = (self.selected or {}).get("layout")  # web_motion layout target (2026-12-14), or None
        self.slot_lock = None  # model frame (x, y) mm of the wall tile the slot check accepted
        self.layout_shift = None  # model error (table minus model, mm) the slot check measured at the pick
        self.grip_width = getattr(args, "tile_width", TILE_SHORT_MM)  # tile size across the jaws, mm
        self.hover_above = HOVER_ABOVE
        self.max_move = json.loads((WS / MOTION_BY_ARM[self.arm]).read_text())["multi_joint"]["max_move_raw"]
        self.pos_raw = None  # last measured arm joint positions from the motor server

    # Helpers ------------------------------------------------------------------
    def motor_client(self):
        feed = getattr(self, "twin_feed", None)
        if feed is not None:
            return ArmClient(self.log, self.arm, twin_feed=feed, ready=self.twin_ready)
        return ArmClient(self.log, self.arm)

    def log(self, ev):
        ev = dict(ev, t=round(time.monotonic(), 2))
        self.events.append(ev)
        (self.out / "events.json").write_text(json.dumps(self.events, indent=1) + "\n")

    def say(self, s):
        self.status = s
        print(s, flush=True)
        self.log({"status": s})

    def wrist_frame(self, purpose):
        """A wrist frame for a decision, paired with the joint state it is measured with. Reads positions, waits
        for a frame that arrived after that read, saves it under a unique number and logs the pair, so replays
        never guess which q goes with which image (2026-12-15: align_z{z}_{i} names were overwritten)."""
        r = self.check(self.client.call("positions"), "read positions")
        t_pos = time.monotonic()
        frame = self.wrist.wait_newer(t_pos, timeout=5)
        _, t_frame = self.wrist.get()
        self.frame_seq = getattr(self, "frame_seq", 0) + 1
        name = f"f{self.frame_seq:03d}_{purpose}_wrist.png"
        cv2.imwrite(str(self.out / name), frame)
        self.log({"frame": dict(seq=self.frame_seq, file=name, purpose=purpose,
                                q_raw={j: int(r["pos"][j]) for j in ARM if j in r["pos"]},
                                t_positions=round(t_pos, 3), t_frame=round(float(t_frame), 3),
                                calibration=(getattr(self, "calibration", None) or {}).get("key"))})
        return frame

    def snapshot(self, name):
        for feed, tag in ((self.overhead, "overhead"), (self.wrist, "wrist")):
            f, _ = feed.get()
            if f is not None:
                cv2.imwrite(str(self.out / f"{name}_{tag}.png"), f)

    def request_stop(self):
        self.stop_requested = True
        if self.client is not None:
            self.client.stop()
        self.keys.put("stop")

    def check(self, r, what):
        if r.get("pos"):
            self.pos_raw = {j: int(r["pos"][j]) for j in ARM if j in r["pos"]}
        if r.get("ok"):
            if "pos" in r:
                self.q = self.model.q(r["pos"])
            return r
        if r.get("contact"):
            if "pos" in r and r["pos"]:
                self.q = self.model.q(r["pos"])
            return r
        raise Halt(f"{what}: {r.get('reason') or r.get('error') or 'stopped'}")

    def gate(self, prompt, keys=("c",), hold_limit=True, stop_ends=True):
        """Wait for one of `keys`. stop_ends=False: SPACE (a stop) does not end the wait; used while the arm
        holds after a stop, where only the operator's r/h may decide."""
        if getattr(self.a, "auto", False) and keys == ("c",) and self.torque_on:
            # --auto: only the first prompt (before torque) waits; SPACE still stops everything.
            if self.stop_requested:
                raise Halt("stop pressed")
            self.log({"auto_continue": prompt})
            print(f"[auto] {prompt}", flush=True)
            return "c"
        self.prompt = prompt
        self.prompt_keys = keys
        self.gate_started = time.monotonic()
        self.hold_limit_active = hold_limit
        last_temp = 0.0
        print(prompt, flush=True)
        print(">>> " + self.key_hint(keys) + " <<<", flush=True)
        try:
            while True:
                if self.stop_requested:
                    if stop_ends:
                        raise Halt("stop pressed")
                    self.stop_requested = False
                try:
                    k = self.keys.get(timeout=0.1)
                except queue.Empty:
                    k = None
                if k == "stop":
                    if stop_ends:
                        raise Halt("stop pressed")
                    continue
                if k in keys:
                    return k
                if self.torque_on and time.monotonic() - last_temp > 10:
                    self.check_temps()
                    last_temp = time.monotonic()
                if hold_limit and self.torque_on and self.extended and time.monotonic() - self.gate_started > HOLD_LIMIT_S:
                    raise AutoReturn(f"waited {HOLD_LIMIT_S} s at a stretched-out pose")
        finally:
            self.prompt = None

    def check_temps(self):
        r = self.client.call("temps")
        if r.get("ok"):
            self.temps = r["temps"]
            hot = {j: t for j, t in self.temps.items() if t >= TEMP_LIMIT_C}
            if hot:
                self.confirm_hot(hot)

    def confirm_hot(self, hot):
        """A reading at the limit is read twice more at once; any second reading at the limit (or a failed read)
        returns to rest as before. Approved by the operator 2026-12-16: both low calibration sweeps were ended by one
        bus misread of the gripper (55 and 58 C with 39 and 40 C just before and after). The limit is unchanged."""
        for _ in range(2):
            time.sleep(0.05)
            r = self.client.call("temps")
            t = r.get("temps") or {}
            again = {j: v for j, v in t.items() if v >= TEMP_LIMIT_C}
            if not r.get("ok") or any(j not in t for j in hot) or again:
                raise AutoReturn(f"motor temperature limit: {again or hot}")
            self.temps = t
        self.log({"temperature_misread": hot, "now": self.temps})
        self.say(f"Ignored a single false temperature reading: {hot}")

    def move(self, raw, what, **kw):
        here = self.pos_raw
        step = self.max_move - MOVE_SPLIT_MARGIN
        dist = max(abs(raw[j] - here[j]) for j in ARM) if here and len(here) == len(ARM) else 0
        # Only moves the server could refuse are split. 2026-12-16: it measures from its last goal, which this side
        # does not see, so from MOVE_SLACK below the limit (left dry run 20261216-162211: 799 measured, 801 refused).
        if dist > self.max_move - MOVE_SLACK and "contact" not in kw and step > 0:
            n = math.ceil(dist / step)
            for k in range(1, n):
                mid = {j: int(round(here[j] + (raw[j] - here[j]) * k / n)) for j in ARM}
                self._move_once(mid, f"{what} ({k}/{n})", **dict(kw, settle=False))
        return self._move_once(raw, what, **kw)

    def _move_once(self, raw, what, near_ok=False, recover=True, **kw):
        if self.stop_requested:
            raise Halt("stop pressed")
        if recover and kw.get("settle", True) and not kw.get("contact"):
            r = self._settled("move", raw, what, near_ok, kw.get("gripper"), goal=raw, **kw)
        else:
            r = self.client.call("move", goal=raw, **kw)
        r = self.check(r, what)
        if r.get("ok"):
            self.check_temps()
        return r

    def settle_recovery_on(self):
        """Is this run one of the approved ones, and may this arm settle again now? While the other arm works too the
        operator must also have approved that it carries on meanwhile (two_arm_approved)."""
        s = settle_recovery_settings()
        name = type(self).__name__
        if s.get("approved") is not True or name not in s.get("flows", SETTLE_RECOVERY_FLOWS):
            return False
        if s.get("two_arm_approved") is True:
            return True
        other = getattr(self.client, "other_arm_active", None)
        return name not in SETTLE_TWO_ARM_FLOWS and not (other is not None and other())

    def _settled(self, cmd, target, what, near_ok, jaws, **kw):
        """One settled, not contact checked command, with recover_settle when this run may use it. The coordinator
        holds back its stop of the other arm for a settle miss meanwhile, every other outcome passes it on."""
        if not self.settle_recovery_on():
            return self.recover_settle(self.client.call(cmd, **kw), target, what, near_ok, on=False)
        c = self.client
        c.defer_settle = True
        try:
            r = first = c.call(cmd, **kw)
            missed = not first.get("ok") and str(first.get("reason", "")).startswith(SETTLE_MISS)
            try:
                r = self.recover_settle(first, target, what, near_ok)
                if missed and r.get("ok") and jaws is not None and "gripper" not in r:
                    # the server stopped the jaws where they were when the arm missed: finish their motion
                    r = dict(r, gripper=self.gripper(jaws, what + " (gripper)"))
            except BaseException as exc:
                if missed and hasattr(c, "stop_others"):
                    c.stop_others(f"{what}: {exc}")
                raise
            if missed and not r.get("ok") and hasattr(c, "stop_others"):
                c.stop_others(r.get("reason") or r.get("error") or "stop")
            return r
        finally:
            c.defer_settle = False

    def recover_settle(self, r, target, what, near_ok=False, on=True):
        """A move that ended a few counts outside the server's settle tolerance, instead of a stop.

        Only for a reply whose reason is a settle miss (no contact, no operator stop). The server has frozen the
        arm where it stopped. Then settle again at the same target, at most SETTLE_RETRIES times: the pan sticks, and a
        fresh attempt starts its pushes on the side where it stuck (right arm logs to 2026-12-17: pushes under 10
        counts moved it 0 of 11 times, 15 or more 5 of 5; the failed run ended at 6).
        near_ok: the wrist camera measures next, so within SETTLE_ACCEPT_RAW is enough. True = at once, "last" =
        only when the retries are used (alignment moves are small, so try to make them first).
        A joint more than SETTLE_RECOVER_MAX_RAW off stops as before. Returns the reply to pass to check()."""
        if r.get("ok") or not r.get("stop") or r.get("contact") \
                or not str(r.get("reason", "")).startswith(SETTLE_MISS):
            return r
        target = {j: int(round(target[j])) for j in ARM}
        for attempt in range(SETTLE_RETRIES + 1):
            pos = r.get("pos") or {}
            if not all(j in pos for j in ARM):
                self.log({"settle_miss": what, "attempt": attempt, "action": "stop: no position in the reply"})
                return r
            off = {j: int(pos[j]) - target[j] for j in ARM}
            worst = max(abs(v) for v in off.values())
            shown = ", ".join(f"{j} {v:+d}" for j, v in off.items() if v)
            entry = {"settle_miss": what, "arm": self.arm, "attempt": attempt, "off_raw": off, "target": target,
                     "near_ok": near_ok}
            if not on:
                self.log(dict(entry, action="stop: settle recovery not approved for this run"))
                return r
            if worst > SETTLE_RECOVER_MAX_RAW:
                self.log(dict(entry, action=f"stop: more than {SETTLE_RECOVER_MAX_RAW} counts off"))
                return r
            if self.stop_requested:
                self.log(dict(entry, action="stop: stop pressed"))
                return r
            if worst <= SETTLE_ACCEPT_RAW and (near_ok is True or (near_ok == "last" and attempt == SETTLE_RETRIES)):
                self.log(dict(entry, action="accepted: the wrist camera measures next"))
                self.say(f"{what}: {shown} counts off, close enough, the wrist camera measures next")
                return dict(r, ok=True, stop=False, settle_accepted=off)
            if attempt == SETTLE_RETRIES:
                self.log(dict(entry, action="stop: retries used"))
                return r
            self.log(dict(entry, action="settle again"))
            self.say(f"{what}: {shown} counts off, settling again ({attempt + 1}/{SETTLE_RETRIES})")
            self.check_temps()
            r = self.client.call("move", goal=target, settle=True)
            if r.get("ok"):
                p = r.get("pos") or {}
                self.log({"settle_recovered": what, "arm": self.arm, "attempt": attempt + 1,
                          "off_raw": {j: int(p[j]) - target[j] for j in ARM if j in p}})
                return r
            if r.get("contact") or not r.get("stop") or not str(r.get("reason", "")).startswith(SETTLE_MISS):
                return r
        return r

    def tip_mm(self):
        return self.model.tip(self.q) * 1000

    def plan(self, goal_m, roll=None, seed=None, lean=LEAN_MAX_DEG):
        roll = self.q[4] if roll is None else roll
        q, err, tilt = self.model.ik(np.asarray(goal_m, float), roll, self.q if seed is None else seed)
        if err > 0.004:
            raise Halt(f"cannot reach {np.round(np.asarray(goal_m) * 1000).tolist()} mm (IK error {err * 1000:.0f} mm)")
        if tilt > lean:
            raise Halt(f"fingers would be {tilt:.0f} deg from vertical")
        return q, self.model.raw(q)

    def check_path(self, qa, qb, low_ok_mm=None):
        tip, link = self.model.path_minima(qa, qb)
        tip_min = MIN_TIP_PATH_MM if low_ok_mm is None else low_ok_mm
        if tip * 1000 < tip_min - 1 or link * 1000 < MIN_LINK_PATH_MM:
            raise Halt(f"planned path too close to the table (jaw tip {tip * 1000:.0f} mm, links {link * 1000:.0f} mm)")

    # Straight lines and trajectories (glide) ------------------------------------------
    def glide_limits(self):
        """The server's streaming limits when one trajectory is the faster way for this run, else None."""
        if not self.fast or getattr(self.a, "no_stream", False) or self.client is None \
                or getattr(self, "arm", "left") not in GLIDE_ARMS:
            return None
        s = (self.client.hello or {}).get("streaming")
        if not s or s.get("max_speed_raw_per_s", 0) < GLIDE_MIN_SPEED:
            return None
        return s

    def line(self, q0, p1, roll1=None, lean=LEAN_MAX_DEG):
        """Joint poses (after q0) that move the jaw tips along the straight line to p1 (m), one every GLIDE_STEP.
        roll1: wrist roll at the end (turned evenly on the way), default unchanged. GlideOff when a point is out of
        reach, leans too far or the arm would have to swap to another way of reaching it."""
        p0 = self.model.tip(q0)
        p1 = np.asarray(p1, float)
        n = max(1, int(math.ceil(np.linalg.norm(p1 - p0) / GLIDE_STEP)))
        r0 = float(q0[4])
        r1 = r0 if roll1 is None else float(roll1)
        out, q = [], np.asarray(q0, float)
        for k in range(1, n + 1):
            f = k / n
            qn, err, tilt = self.model.ik(p0 + (p1 - p0) * f, r0 + (r1 - r0) * f, q)
            if err > 0.004 or tilt > lean:
                raise GlideOff(f"straight line to {np.round(p1 * 1000).tolist()} mm: a point is out of reach "
                               f"({err * 1000:.0f} mm, fingers {tilt:.0f} deg)")
            if np.abs(qn - q).max() > GLIDE_JUMP:
                raise GlideOff("straight line: the arm would have to swap to another way of reaching it")
            out.append(qn)
            q = qn
        return out

    def glide(self, parts, what, settle=True, gripper=None, gripper_from=0, held=None, limits=None, other=False,
              slow_part=None, contact=None, near_ok=False):
        """Run the parts as ONE trajectory (arm_server traj), corners blended, no stop between them.
        parts: [(joint poses, speed cap counts/s or None, lowest jaw tip height m[, range margin])]. Every 20 ms sample is checked
        again: jaw tips above that part's floor, links MIN_LINK_PATH_MM up, and with held=(xy, tip to tile bottom m)
        the held tile at least HELD_CLEAR up once it has moved 3 mm sideways. GlideOff (nothing moved) when a check
        fails or the server refuses the trajectory."""
        if self.stop_requested:
            raise Halt("stop pressed")
        s = self.glide_limits() if limits is None else limits
        if s is None:
            raise GlideOff("no fast trajectory streaming for this arm")
        v, a = s["max_speed_raw_per_s"], s["max_accel_raw_per_s2"]
        dt = 1.0 / max(s["rates_hz"])
        here = self.check(self.client.call("positions"), what)["pos"]
        # a joint resting a few counts past its range end (torque on accepts that) starts at the range end
        ranges = (self.client.hello or {}).get("ranges") or {}
        start = [min(max(here[j], ranges[j][0]), ranges[j][1]) if j in ranges else here[j] for j in ARM]
        wps, caps, floors = [np.array(start, float)], [], []
        try:
            for part in parts:
                qs, cap, floor = part[:3]
                for q in qs:
                    # inside the reviewed ranges (ValueError), then unrounded counts. A 4th part item: margin (0 for
                    # the measured rest pose, as the ordinary return uses it)
                    self.model.raw(q) if len(part) < 4 else self.model.raw(q, margin=part[3])
                    wps.append(np.asarray(self.model.zero, float) + np.asarray(self.model.sign, float)
                               * np.asarray(q, float)[:5] * CPR)
                    caps.append(v if cap is None else min(cap, v))
                    floors.append(floor)
        except ValueError as exc:      # outside the reviewed joint ranges
            raise GlideOff(str(exc)) from exc
        if len(wps) < 2:
            raise GlideOff("nothing to move")
        pts, seg, T = smooth_path.time_path(wps, caps, v, a, dt)
        if gripper is not None:   # the gripper must be at its goal when the arm arrives
            g_speed = self.client.hello.get("grasp", {}).get("gripper_speed_raw", 50)
            g_now = here.get("gripper", gripper)
            first = sum(len(part[0]) for part in parts[:gripper_from])
            t_from = next((k for k in range(len(seg)) if seg[k] >= first), 0) * dt
            need = t_from + abs(gripper - g_now) / g_speed + 0.3
            if need > T:
                pts, seg, T = smooth_path.time_path(wps, caps, v, a, dt, hold_end_s=need - T)
        else:
            first = 0
        if (len(pts) - 1) * dt > s["max_duration_s"] or len(pts) > s["max_points"]:
            raise GlideOff(f"{T:.0f} s is longer than one trajectory may last")
        for k in range(0, len(pts), 2):    # the blended corners cut the path slightly: check it again
            q = self.model.q({j: pts[k][i] for i, j in enumerate(ARM)})
            tip = self.model.tip(q)
            if tip[2] < floors[seg[k]] - 0.001 or self.model.lowest_link(q) * 1000 < MIN_LINK_PATH_MM:
                raise GlideOff(f"blended path: jaw tips {tip[2] * 1000:.0f} mm up (floor {floors[seg[k]] * 1000:.0f})")
            if held is not None and np.linalg.norm(tip[:2] - held[0]) > 0.003 and tip[2] - held[1] < HELD_CLEAR:
                raise GlideOff(f"blended path: the held tile would move sideways {(tip[2] - held[1]) * 1000:.0f} mm up")
        slow = {}
        if slow_part is not None:
            # 2026-12-17: the parts from slow_part on run at the descent speed, contact checked by the server
            # (arm_server traj slow_from): from the first point after which no step is faster than that speed.
            v_slow = float(self.client.hello["grasp"]["descend_speed_raw_per_s"])
            n_fast = sum(len(part[0]) for part in parts[:slow_part])
            step = np.abs(np.diff(np.vstack([pts[:1], pts]), axis=0)).max(1) / dt     # speed into each point
            fast_after = np.maximum.accumulate((step > v_slow * (1 + 1e-6))[::-1])[::-1]
            k = next((i for i in range(1, len(pts)) if seg[i] >= n_fast and not fast_after[i]), None)
            if k is None or (len(pts) - 1 - k) * dt < SLOW_MIN_S:
                raise GlideOff("the slow contact checked part would be too short for the server's contact check")
            slow = dict(slow_from=int(k), contact=contact)
        avoid = getattr(self, "avoid", None) if other else None
        if avoid is not None:            # travel(): the blended path itself clear of the other arm, not only its corners
            qs, last = [], None
            for k, p in enumerate(pts):
                if last is None or np.abs(p - last).max() >= TRAVEL_CHECK_RAW or k == len(pts) - 1:
                    qs.append(self.model.q({j: p[i] for i, j in enumerate(ARM)}))
                    last = p
            try:
                avoid.check(qs, what)
            except ValueError as exc:
                raise GlideOff(str(exc)) from exc
        points = []
        for k, p in enumerate(pts):
            pt = {"q": {j: float(p[i]) for i, j in enumerate(ARM)}}
            if gripper is not None and seg[k] >= first:
                pt["g"] = int(gripper)
            points.append(pt)
        self.log({"glide": what, "points": len(points), "seconds": round(T, 2), "settle": bool(settle),
                  **({"slow_from": slow["slow_from"]} if slow else {})})
        call = dict(dt=dt, points=points, label=what.replace(" ", "_")[:40], settle=bool(settle),
                    log_dir=str(self.out), **{k: v for k, v in slow.items() if v is not None})
        if settle and not slow.get("contact"):
            r = self._settled("traj", points[-1]["q"], what, near_ok, points[-1].get("g"), **call)
        else:
            r = self.client.call("traj", **call)
        if not r.get("ok") and not r.get("stop") and not r.get("contact") \
                and str(r.get("error", "")).startswith("ValueError"):
            raise GlideOff(f"server refused: {r['error']}")
        r = self.check(r, what)
        if "gripper" in r:
            self.grip_raw = r["gripper"]["pos"]
        self.check_temps()
        return r

    def glide_or(self, plan_parts, what, fallback, **kw):
        """glide(plan_parts()) when available, else fallback() (the ordinary moves). Both plan before moving."""
        if self.glide_limits() is not None:
            try:
                return self.glide(plan_parts(), what, **kw)
            except GlideOff as exc:
                self.log({"glide_off": what, "why": str(exc)})
        return fallback()

    def travel_limits(self):
        """Streaming limits for travel() (high moves with nothing held, no contact): any run type, as long as this
        arm streams at least GLIDE_MIN_SPEED. None: the ordinary stop and go moves."""
        if getattr(getattr(self, "a", None), "no_stream", False) or getattr(self, "client", None) is None \
                or getattr(self, "arm", "left") not in GLIDE_ARMS:
            return None
        s = (self.client.hello or {}).get("streaming")
        return s if s and s.get("max_speed_raw_per_s", 0) >= GLIDE_MIN_SPEED else None

    def travel(self, goals, what, fallback, settle=True, gripper=None):
        """2026-12-17 (time per turn): the travel legs of a normal run (rest, hover_test, the default position, high
        above the work) as ONE trajectory through the same joint space waypoints, at the approved streaming limits,
        instead of one stop and go move per leg (a 470 count leg took 8 s, 59 counts/s on average). goals:
        [(raw, floor m, range margin)], each leg checked by the caller (path and other arm) before this. The
        blended path is checked again: jaw tips above each leg's floor, links up, and clear of the other arm when it
        is known (self.avoid). fallback() runs the ordinary moves when there is no fast streaming or a check fails;
        nothing has moved then. Stops and returns after a stop keep the plain moves."""
        s = self.travel_limits()
        if s is not None and getattr(self, "avoid", None) is None:
            # as direct_clear: where the other arm is is not known, so a blended corner could not be checked
            self.log({"glide_off": what, "why": "the other arm's position is not known"})
            s = None
        if s is not None:
            try:
                parts = [([self.model.q(raw)], None, floor) + (() if margin is None else (margin,))
                         for raw, floor, margin in goals]
                return self.glide(parts, what, settle=settle, gripper=gripper, limits=s, other=True)
            except GlideOff as exc:
                self.log({"glide_off": what, "why": str(exc)})
        return fallback()

    def direct_clear(self, qa, qb):
        """True if the joint path qa -> qb keeps the jaw tips DIRECT_TIP_MIN up (the hand and the wall stacks are at
        most 30 mm high) and the links clear, and misses the other arm when its pose is known (self.avoid)."""
        tip, link = self.model.path_minima(qa, qb)
        if tip < DIRECT_TIP_MIN or link * 1000 < MIN_LINK_PATH_MM:
            return False
        avoid = getattr(self, "avoid", None)
        if avoid is None:          # where the other arm is is not known: keep the hover_test way
            return False
        try:
            avoid.check_path(qa, qb, "direct")
        except ValueError:
            return False
        return True

    def way(self, qa, qb):
        """[(joint poses, cap, floor)] from qa to qb: straight in joint space when clear, else via hover_test."""
        if self.direct_clear(qa, qb):
            self.log({"route": "direct", "other_arm_checked": getattr(self, "avoid", None) is not None})
            return [([qb], None, DIRECT_TIP_MIN)]
        self.log({"route": "via hover_test"})
        q_ht = self.model.q(self.poses["hover_test"]["raw"])
        self.check_path(qa, q_ht)
        self.check_path(q_ht, qb)
        return [([q_ht], None, MIN_TIP_PATH_MM / 1000), ([qb], None, MIN_TIP_PATH_MM / 1000)]

    # Phases -------------------------------------------------------------------
    def find_tile(self):
        if self.layout:
            # Position from the ArUco-calibrated camera and the printed layout. The packed wall would
            # merge in the overhead detector; the wrist camera refines it at close range.
            g = self.selected["geometry"]
            t = dict(x_mm=g["center_mm"][0], y_mm=g["center_mm"][1],
                     yaw_deg=0.0 if g["yaw_deg"] is None else g["yaw_deg"], size_mm=[30.0, 22.0])
            self.log({"layout_target": dict(self.layout, center_mm=g["center_mm"], yaw_deg=g["yaw_deg"])})
            return t
        while True:
            frame = self.overhead.wait_newer(time.monotonic(), timeout=5)
            tiles, _ = detect(self.view.warp(frame))
            self.tiles_overhead = tiles
            if tiles:
                if self.selected:
                    geo=self.selected["geometry"]
                    try:
                        t=match_target(tiles,geo["center_mm"][:2],geo["yaw_deg"])
                    except ValueError as exc:
                        raise Halt(str(exc)) from exc
                    self.log({"target_id":self.selected["target_id"],"measured_top_mm":self.top_m*1000})
                elif len(tiles)==1:
                    t,=tiles
                else:
                    raise Halt("Ambiguous overhead detections")
                self.log({"overhead_tile": {k: t[k] for k in ("x_mm", "y_mm", "yaw_deg", "size_mm")}})
                return t
            self.gate("No tile found by the overhead camera. Place one on the table, then press c to look again.")

    def align(self, z, max_mm, iters, *, tile_size_mm=None):
        off = None
        for i in range(iters):
            time.sleep(0.4)
            for attempt in range(4):
                if self.stop_requested:
                    raise Halt("stop pressed")
                frame = self.wrist_frame(f"align{int(round(z * 1000))}")
                size = tile_size_mm or ((30.0, 22.0) if self.layout else None)
                if self.layout and getattr(self, "arm", "left") in WRIST_FIT_ARMS:
                    # 2026-12-15: right arm target sits against the jaw tips; fit the known size instead.
                    wall_yaw = self.selected["geometry"]["yaw_deg"] if self.layout.get("kind") == "wall" else None
                    tiles, _, _ = fit_tile_wrist(self.model, frame, self.q, z=self.top_m, tile_size_mm=size,
                                                 yaw_deg=wall_yaw)
                    if not tiles and self.layout.get("kind") == "free" and self.layout.get("layer") == "lower":
                        # 2026-12-17: a lamp reflection on a loose tile's back (one free tile only, never the wall)
                        tiles = fit_back_wrist(self.model, frame, self.q, self.selected["geometry"]["center_mm"])
                else:
                    tiles, _, _ = detect_tile_wrist(self.model, frame, self.q, z=self.top_m, tile_size_mm=size)
                if tiles or attempt == 3:
                    break
                time.sleep(0.2)
            self.log({"candidates": dict(seq=getattr(self, "frame_seq", None), z_mm=round(self.top_m * 1000, 1),
                                         tiles=[{k: t.get(k) for k in ("x_mm", "y_mm", "yaw_deg", "fill", "edge", "visible")}
                                                for t in tiles])})
            tip = self.tip_mm()
            if self.layout:
                tiles = self.layout_match(tiles, frame)
            elif self.selected:
                geo=self.selected["geometry"]
                try:
                    tiles=[match_target(tiles,geo["center_mm"][:2],geo["yaw_deg"])]
                except ValueError as exc:
                    raise Halt(str(exc)) from exc
            elif len(tiles)>1:
                raise Halt("Ambiguous wrist detections")
            self.wrist_tiles = tiles[:1]
            if not tiles:
                raise Halt("tile not detected in four fresh wrist frames")
            t = tiles[0]
            off = np.array([t["x_mm"] - tip[0], t["y_mm"] - tip[1]])
            self.offset_mm = float(np.linalg.norm(off))
            self.log({"align": i, "frame_seq": self.frame_seq, "tile_mm": [t["x_mm"], t["y_mm"]], "tip_mm": tip.round(1).tolist(),
                      "offset_mm": off.round(1).tolist(), "yaw_deg": t["yaw_deg"]})
            self.say(f"Wrist camera: tile is {self.offset_mm:.1f} mm from the jaw centre (dx {off[0]:+.1f}, dy {off[1]:+.1f})")
            if self.offset_mm <= ALIGN_TOL_MM:
                return t
            # After an operator-confirmed switch to the next slot, the first move may also cover that slot's
            # distance (the printed layout check identified the tile; plan() still checks reach and clearance).
            limit = max_mm + getattr(self, "retarget_extra_mm", 0.0)
            if self.offset_mm > limit:
                raise Halt(f"wrist camera says the tile is {self.offset_mm:.0f} mm away; more than the {limit:.0f} mm trusted here")
            qn, raw = self.plan([t["x_mm"] / 1000, t["y_mm"] / 1000, z])
            # the next round measures again, so only the final move has to settle exactly
            self.move(raw, "alignment move", near_ok="last" if i < iters - 1 else False)
            self.retarget_extra_mm = 0.0
        if self.offset_mm > ALIGN_TOL_MM + 2:
            raise Halt(f"alignment did not converge ({self.offset_mm:.1f} mm)")
        return self.wrist_tiles[0]

    def move_tip_z(self, z, what, slow=True, contact=True, xy=None, **extra):
        """xy: jaw tip position to hold (default: where the tip is now). extra: speed, settle."""
        tip = self.model.tip(self.q)
        x, y = tip[:2] if xy is None else xy
        q, raw = self.plan([x, y, z])
        self.check_path(self.q, q, low_ok_mm=min(z, tip[2]) * 1000)
        g = self.client.hello["grasp"]
        kw = {}
        if slow:
            kw["speed"] = g["descend_speed_raw_per_s"]
        if contact:
            kw["contact"] = {"joints": CONTACT_JOINTS, "delta": g["contact_lag_delta_raw"]}
        return self.move(raw, what, **dict(kw, **extra))

    def highest(self, z):
        """z, or the greatest height below it that the arm reaches straight above the jaw tips (5 mm steps). Over
        W01's top tile the fingers would lean too far at the usual height (2026-12-16)."""
        tip = self.model.tip(self.q)
        while z > tip[2] + 0.015:
            try:
                self.plan([tip[0], tip[1], z])
                return z
            except Halt:
                z -= 0.005
        return z

    def rise_to(self, z, what, settle=True):
        """Straight up from the table: the first NEAR_RISE at NEAR_SPEED_RAW, the rest at transit speed."""
        tip = self.model.tip(self.q)
        xy = tip[:2].copy()     # kept for both parts: the unsettled end of the first one is a few mm off
        if z - tip[2] > NEAR_RISE + 0.010:
            self.move_tip_z(tip[2] + NEAR_RISE, what, slow=False, contact=False, xy=xy, speed=NEAR_SPEED_RAW, settle=False)
        return self.move_tip_z(z, what, slow=False, contact=False, xy=xy, settle=settle)

    def descend_glide(self, z, fast_to=None):
        """2026-12-17 (speed): the same descent as ONE trajectory: to fast_to at transit speed (never into the contact
        zone), then straight down to z at the descent speed with the server's contact check (it takes its baseline
        CONTACT_BASELINE_S into the slow part, so the transit part has settled into a steady descent by then). The
        slow part runs at the descent speed throughout, where each stop and go step averaged two thirds of it and
        settled between steps. Returns the contact reply or None. GlideOff (nothing moved) when it can not be used."""
        tip = self.model.tip(self.q)
        if tip[2] <= z + 0.002:
            return None
        g = self.client.hello["grasp"]
        parts, q = [], self.q
        if fast_to is not None:
            nz = max(z, fast_to, self.top_m + CONTACT_ZONE)
            if tip[2] > nz + 0.005:
                fast = self.line(q, np.r_[tip[:2], nz])
                parts.append((fast, None, nz - 0.002))
                q = fast[-1]
            if nz <= z + 0.002:
                raise GlideOff("no slow part")
        down = self.line(q, np.r_[tip[:2], z])
        parts.append((down, g["descend_speed_raw_per_s"], z - 0.002))
        self.check_path(self.q, down[-1], low_ok_mm=z * 1000)
        r = self.glide(parts, f"descend to {z * 1000:.0f} mm", settle=True, slow_part=len(parts) - 1,
                       contact={"joints": CONTACT_JOINTS, "delta": g["contact_lag_delta_raw"]})
        if r.get("contact"):
            self.say(f"Contact detected at jaw-tip height {self.tip_mm()[2]:.0f} mm: {r.get('reason')}")
            return r
        return None

    def descend_to(self, z, fast_to=None):
        """Slow steps down to z, contact checked below the tile top + CONTACT_ZONE. fast_to: first one settled move
        at transit speed to that height, never into the contact zone (it ends settled, so the first contact
        baseline is taken on a still arm). With fast streaming: one trajectory (descend_glide)."""
        slow_part = fast_to is None or max(z, fast_to, self.top_m + CONTACT_ZONE) > z + 0.002
        if self.fast and slow_part and self.glide_limits() is not None:   # (a transit move alone stays a move)
            try:
                return self.descend_glide(z, fast_to)
            except GlideOff as exc:
                self.log({"glide_off": "descend", "why": str(exc)})
        if fast_to is not None:
            nz = max(z, fast_to, self.top_m + CONTACT_ZONE)
            if self.model.tip(self.q)[2] > nz + 0.005:
                self.move_tip_z(nz, f"lower to {nz * 1000:.0f} mm", slow=False, contact=False)
                if nz <= z:
                    return None
        while True:
            cur = self.model.tip(self.q)[2]
            if cur <= z + 0.002:
                return None
            nz = max(z, cur - DESCEND_STEP)
            if self.fast and nz - z < LAST_STEP:
                nz = z
            r = self.move_tip_z(nz, f"descend to {nz * 1000:.0f} mm", contact=nz < self.top_m + CONTACT_ZONE)
            if r.get("contact"):
                self.say(f"Contact detected at jaw-tip height {self.tip_mm()[2]:.0f} mm: {r.get('reason')}")
                return r

    def key_hint(self, keys):
        return "PRESS " + " or ".join(k.upper() for k in keys) + " in the window"

    def layout_match(self, tiles, frame=None):
        """The one wrist detection at the layout target. Never switch to a neighbour.

        Wall slots (2026-12-15): the right arm model is 13 to 16 mm off over its wall, more than half the
        22 mm pitch, so the first check lines up the printed layout in the wrist view instead of trusting
        absolute model coordinates (wall_slot_check). Later frames follow that same tile in the model frame,
        where the model error cancels. The returned tile is always in the model frame (align uses tile
        minus tip). Free tiles keep the absolute check against the overhead position."""
        g, m = self.selected["geometry"], self.layout["match"]
        if self.layout.get("kind") == "wall" and getattr(self, "arm", "left") in SLOT_CHECK_ARMS:
            return self.wall_match(tiles, frame)
        yaw = g["yaw_deg"]
        a = np.deg2rad(0.0 if yaw is None else yaw)
        along, across = np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)])
        ok = []
        for t in tiles:
            d = np.array([t["x_mm"], t["y_mm"]]) - g["center_mm"][:2]
            if abs(d @ across) > m["across_mm"] or abs(d @ along) > m["along_mm"]:
                continue
            if yaw is not None and abs((t["yaw_deg"] - yaw + 90) % 180 - 90) > 15:
                continue
            ok.append((float(np.linalg.norm(d)), t))
        ok.sort(key=lambda p: p[0])
        if not ok:
            where = self.layout["slot"] or "the clicked tile"
            raise Halt(f"wrist camera found no tile at {where} ({len(tiles)} detections nearby)")
        if len(ok) > 1 and ok[1][0] - ok[0][0] < 4:
            raise Halt("two wrist detections fit the target equally well")
        return [ok[0][1]]

    def wall_match(self, tiles, frame):
        where = self.layout["slot"]
        if self.slot_lock is None:
            tiles = self.check_layer(frame, tiles)
            g = self.selected["geometry"]
            prior = self.slot_prior()
            try:
                t, info = wall_slot_check(self.model, frame, self.q, tiles, np.asarray(g["center_mm"][:2], float),
                                          g["yaw_deg"], self.layout["match"], prior_mm=prior)
            except ValueError as exc:
                if frame is not None and getattr(self, "out", None) is not None:
                    cv2.imwrite(str(self.out / "slot_check_wrist.png"), frame)   # the frame actually checked
                self.slot_view = dict(ok=False, slot=where, text=str(exc), prior_mm=prior)
                self.log({"slot_check_refused": str(exc), "slot": where, "prior_mm": prior,
                          "frame_seq": getattr(self, "frame_seq", None),
                          "model_tiles_mm": [[t["x_mm"], t["y_mm"], t["yaw_deg"]] for t in tiles]})
                alt = self.neighbour_with_tile(frame, tiles, prior) if str(exc).startswith("after lining up") and \
                    "nothing on the slot" in str(exc) else None
                if alt is not None and not getattr(self, "retargeted", False):
                    k = self.gate(f"{where} looks EMPTY in the wrist camera. It sees a tile on {alt[0]} instead "
                                  f"(see the live wrist view). Press c to take {alt[0]}, or h to stop here.",
                                  keys=("c", "h"))
                    if k == "c":
                        self.retarget(alt)
                        return self.wall_match(tiles, frame)
                raise Halt(f"{where}: {exc}") from exc
            self.log({"slot_check": dict(info, slot=where, model_tile_mm=[t["x_mm"], t["y_mm"]],
                                         frame_seq=getattr(self, "frame_seq", None))})
            self.layout_shift = list(info["shift_mm"])
            self.remember_slot_shift(info, where)
            self.slot_view = dict(ok=True, slot=where, margin_mm=info.get("margin_mm"), shift_mm=info["shift_mm"],
                                  prior_mm=info.get("prior_mm"), row_drift_mm=info.get("row_drift_mm"))
            if info.get("row_drift_mm") is not None:
                self.say(f"Wall row {where}: the stacks sit {info['row_drift_mm']:+.0f} mm along the row from the "
                         f"printed cells (all {len(info['row_stacks'])} seen agree); taking the stack on {where}")
            self.say(f"Wrist camera: tile on {where} (printed layout lined up with a "
                     f"{np.hypot(*info['shift_mm']):.0f} mm correction)")
            self.slot_lock = (t["x_mm"], t["y_mm"])
            self.slot_anchor = dict(t)
            self.set_wall_target(t, info)
            return [t]
        return [self.wall_servo_target(frame, tiles)]

    def set_wall_target(self, t, info):
        """Fix the target stack in the TABLE frame once its identity is accepted: the printed slot plus the
        measured row drift, plus the accepted reading's offset from it (along the row at most WALL_FIT_ALONG_MM
        from the drift, across at most WALL_FIT_ACROSS_MM). Its angle in the table frame is kept too."""
        slot = self.layout["slot"]
        g = self.selected["geometry"]          # the slot centre and angle the click resolved from the print
        sxy, syaw = np.asarray(g["center_mm"][:2], float), float(g["yaw_deg"] or 0.0)
        a = np.deg2rad(syaw)
        along, across = np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)])
        d = np.asarray(info.get("table_mm") or sxy, float) - sxy
        base = float(info.get("row_drift_mm") or 0.0)
        r = base + float(np.clip(d @ across - base, -WALL_FIT_ALONG_MM, WALL_FIT_ALONG_MM))
        lat = float(np.clip(d @ along, -WALL_FIT_ACROSS_MM, WALL_FIT_ACROSS_MM))
        h_yaw = float(info.get("yaw_deg") or 0.0)
        self.wall_target = dict(xy=sxy + r * across + lat * along, yaw=float(t["yaw_deg"]) + h_yaw)
        self.wall_shift = (h_yaw, *map(float, info["shift_mm"]))
        self.wall_shift_reused = 0
        self.log({"wall_target": dict(slot=slot, table_mm=self.wall_target["xy"].round(1).tolist(),
                                      row_offset_mm=round(r, 1), lateral_mm=round(lat, 1),
                                      yaw_deg=round(self.wall_target["yaw"], 1), shift=self.wall_shift)})

    def wall_servo_target(self, frame, tiles):
        """2026-12-15 (real run 20261215-212437, W04: with the jaws over a touching row the box fit slid 21 -> 40
        mm while the print registration stayed at (-9, +2) +-1 mm): each fresh frame re-registers the print near
        the previous shift (it belongs to the arm and camera, so it cannot jump) and returns where the fixed table
        target is in the model frame now. The tile fit is only an occupancy check."""
        from scripts import layout_register as lr
        where = self.layout["slot"]
        tgt = self.wall_target["xy"]
        reg = lr.register(self.model, frame, self.q, tgt)
        y0, x0, v0 = self.wall_shift
        near = [h for h in reg["hypotheses"]
                if abs(h[1] - y0) <= WALL_SHIFT_YAW_DEG and np.hypot(h[2] - x0, h[3] - v0) <= WALL_SHIFT_STEP_MM]
        if near:
            h, source = near[0], "print"
            self.wall_shift_reused = 0
        else:
            self.wall_shift_reused += 1
            if self.wall_shift_reused > WALL_SHIFT_REUSE_MAX:
                raise Halt(f"{where}: the printed layout is not recognised near the last correction in "
                           f"{self.wall_shift_reused} frames; stopping rather than guessing")
            h, source = (None, y0, x0, v0, 0), "previous frame"
        c = np.asarray(reg["centre"], float)
        R = lr._rot(h[1])
        m_xy = R.T @ (tgt - c - np.array([h[2], h[3]])) + c
        yaw_m = (self.wall_target["yaw"] - h[1] + 90) % 180 - 90
        occ = self.wall_occupancy(frame, m_xy, yaw_m)
        self.wall_shift = (h[1], h[2], h[3])
        fit_mm = min((float(np.hypot(t["x_mm"] - m_xy[0], t["y_mm"] - m_xy[1])) for t in tiles), default=None)
        self.log({"wall_servo": dict(seq=getattr(self, "frame_seq", None), shift=[h[1], round(h[2], 1), round(h[3], 1)],
                                     source=source, model_mm=m_xy.round(1).tolist(), occupancy=occ,
                                     nearest_fit_mm=None if fit_mm is None else round(fit_mm, 1))})
        if occ["visible"] >= WALL_OCC_MIN_VISIBLE and occ["green"] < WALL_OCC_MIN_GREEN:
            raise Halt(f"{where}: no tile seen where the printed layout puts the stack "
                       f"({occ['green'] * 100:.0f}% green of the visible part)")
        return dict(x_mm=float(m_xy[0]), y_mm=float(m_xy[1]), yaw_deg=float(yaw_m), source="wall servo")

    def wall_occupancy(self, frame, m_xy, yaw_m):
        """Visible fraction and green fraction of the target stack's top (shrunk 3 mm) in this frame."""
        half = 25
        view, valid, _ = self.model.topdown(frame, self.q, np.asarray(m_xy, float) / 1000, self.top_m, half_mm=half)
        green = cv2.inRange(cv2.cvtColor(view, cv2.COLOR_BGR2HSV), (30, 40, 30), (90, 255, 255)) > 0
        vv, uu = np.mgrid[0:2 * half, 0:2 * half]
        dx, dy = half - vv, half - uu                     # model mm from the target (u = -y, v = -x)
        a = np.deg2rad(yaw_m)
        la, lb = dx * np.cos(a) + dy * np.sin(a), -dx * np.sin(a) + dy * np.cos(a)
        rect = (np.abs(la) <= 12) & (np.abs(lb) <= 8)
        vis = rect & valid
        frac = float(vis.sum()) / max(int(rect.sum()), 1)
        g = float((vis & green).sum()) / max(int(vis.sum()), 1)
        return dict(visible=round(frac, 2), green=round(g, 2))

    def check_layer(self, frame, tiles):
        """2026-12-16: the wrist camera's own count of the stack before anything is lowered (layout_register.
        stack_layers). One tile where the upper one was asked: offer that tile (same slot, operator confirms).
        Two where the bottom one was asked: refuse, the jaws would land on the upper tile. Unsure: no change."""
        if frame is None or getattr(self, "layer_checked", False) or getattr(self, "arm", "left") not in LAYER_CHECK_ARMS \
                or not getattr(self.model, "calibration_file", None):
            return tiles
        from scripts.layout_register import stack_layers
        g, slot = self.selected["geometry"], self.layout["slot"]
        try:
            n, info = stack_layers(self.model, frame, self.q, g["center_mm"][:2], self.slot_prior() or (0.0, 0.0))
        except ValueError as exc:
            n, info = None, dict(reason=str(exc))
        asked = 2 if self.top_m > 0.021 else 1
        self.log({"stack_layers": dict(info, slot=slot, seen=n, asked=asked)})
        if n is None or n == asked:
            return tiles
        self.layer_checked = True
        if n == 2:
            raise Halt(f"{slot} has two tiles; the bottom one cannot be taken first. Choose Top of a wall stack")
        self.slot_view = dict(ok=False, slot=slot, text="only one tile on this slot", prior_mm=None)
        if self.gate(f"{slot} has only ONE tile (there is no upper tile). Press c to take that tile, or h to stop here.",
                     keys=("c", "h")) != "c":
            raise Halt(f"{slot} has only one tile. Choose Single or bottom tile")
        self.say(f"Taking the single tile on {slot} (operator confirmed)")
        self.top_m = TILE_TOP
        g["center_mm"] = [g["center_mm"][0], g["center_mm"][1], TILE_TOP * 1000]
        self.layout["layer"] = "lower"
        return fit_tile_wrist(self.model, frame, self.q, z=self.top_m, tile_size_mm=(30.0, 22.0), yaw_deg=g["yaw_deg"])[0]

    def neighbour_with_tile(self, frame, tiles, prior):
        """2026-12-15 (real run 20261215-203846: W06 clicked, W06 empty, stacks from W07): when the slot check
        finds the slot empty, which other wall slot holds the detected tile? Uses the printed layout lined up
        near this arm's remembered model error (prior), never the arm model alone. (slot, xy, yaw) or None."""
        if prior is None or not tiles or frame is None:
            return None
        from scripts import layout_register as lr
        from scripts import layout_target as lt
        g, here = self.selected["geometry"], self.layout["slot"]
        target = np.asarray(g["center_mm"][:2], float)
        try:
            reg = lr.register(self.model, frame, self.q, target)
        except Exception as exc:   # noqa: BLE001  a failed look-up only means no offer
            self.log({"neighbour_lookup_failed": str(exc)})
            return None
        near = [h for h in reg["hypotheses"] if np.hypot(h[2] - prior[0], h[3] - prior[1]) <= lr.PRIOR_WINDOW_MM]
        if not near:
            return None
        h = near[0]
        found = []
        for t in tiles:
            xy = lr.to_table(h, np.asarray(reg["centre"], float), [t["x_mm"], t["y_mm"]])
            for k, (sxy, yaw) in lt.WALL.items():
                if k == here:
                    continue
                a = np.deg2rad(yaw)
                along, across = np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)])
                d = xy - np.asarray(sxy, float)
                if abs(d @ across) <= self.layout["match"]["across_mm"] and abs(d @ along) <= self.layout["match"]["along_mm"]:
                    found.append((float(np.linalg.norm(np.asarray(sxy) - target)), k, np.asarray(sxy, float), yaw))
        if not found:
            return None
        found.sort(key=lambda f: f[0])
        if found[0][0] > NEIGHBOUR_MAX_MM:
            return None          # only the slot right next to the clicked one
        _, k, sxy, yaw = found[0]
        self.log({"neighbour_offer": dict(empty=here, offer=k, shift_mm=[h[2], h[3]], score_mm=h[0])})
        return k, sxy, yaw

    def retarget(self, alt):
        k, sxy, yaw = alt
        g = self.selected["geometry"]
        self.log({"retarget": dict(from_slot=self.layout["slot"], to_slot=k)})
        self.say(f"Taking {k} instead of the empty {self.layout['slot']} (operator confirmed)")
        g["center_mm"] = [float(sxy[0]), float(sxy[1]), g["center_mm"][2]]
        g["yaw_deg"] = yaw
        self.layout["slot"] = k
        self.retargeted = True
        self.retarget_extra_mm = NEIGHBOUR_MAX_MM
        self.slot_lock = None

    def slot_prior_file(self):
        out = getattr(self, "out", None)
        return None if out is None else Path(out).parent / "slot_prior.json"

    def slot_prior(self):
        """Median model error (table minus model, mm) of this arm's last accepted wall slot checks, or None."""
        f = self.slot_prior_file()
        try:
            rows = json.loads(f.read_text()).get(getattr(self, "arm", "left"), []) if f and f.exists() else []
        except (OSError, ValueError):
            return None
        key = (getattr(self, "calibration", None) or {}).get("key")
        rows = [r for r in rows if key is not None and r.get("calibration") == key][-SLOT_PRIOR_KEEP:]
        if not rows:
            # 2026-12-16: an installed calibration was validated over the wall (within 4 to 5 mm), so before its first
            # accepted check its expected error is zero. Same use as a remembered one: it only breaks near ties.
            return [0.0, 0.0] if getattr(getattr(self, "model", None), "calibration_file", None) else None
        return [float(np.median([r["shift_mm"][i] for r in rows])) for i in (0, 1)]

    def remember_slot_shift(self, info, slot):
        f = self.slot_prior_file()
        if f is None:
            return
        try:
            d = json.loads(f.read_text()) if f.exists() else {}
            arm = getattr(self, "arm", "left")
            d.setdefault(arm, []).append(dict(calibration=(getattr(self, "calibration", None) or {}).get("key"),
                                              shift_mm=[round(float(v), 1) for v in info["shift_mm"]], slot=slot,
                                              margin_mm=info.get("margin_mm"), prior_used=info.get("prior_mm") is not None,
                                              run=str(self.out), time=time.strftime("%Y-%m-%d %H:%M:%S")))
            d[arm] = d[arm][-20:]
            f.write_text(json.dumps(d, indent=1) + "\n")
        except (OSError, ValueError) as exc:
            self.log({"slot_prior_not_saved": str(exc)})

    def choose_grip(self, yaw_deg):
        """(roll, residual deg) for the grip: wall tiles across their 30 mm length (neighbours touch the
        long sides), free tiles across 22 mm when the wrist can turn that far, else across 30 mm."""
        grip = (self.layout or {}).get("grip_mm")
        short = getattr(self.a, "tile_width", TILE_SHORT_MM)
        options = [(30.0, yaw_deg + 90.0)] if grip == 30.0 else [(short, yaw_deg)]
        if self.layout and grip is None:
            options.append((30.0, yaw_deg + 90.0))
        best = None
        for width, axis_yaw in options:  # roll_for_yaw closes the jaws across axis_yaw
            roll, resid = self.model.roll_for_yaw(self.q, axis_yaw)
            if best is None or resid < best[2] - 1:
                best = (width, roll, resid)
            if resid <= ROLL_RESID_MAX_DEG:
                break
        self.grip_width = best[0]
        self.log({"grip": dict(width_mm=best[0], roll_resid_deg=round(best[2], 1))})
        if self.layout:
            self.say(f"Gripping across the tile's {best[0]:.0f} mm side")
        return best[1], best[2]

    def plan_place(self, local, z_carry, lean=LEAN_MAX_DEG):
        """Pose (q, raw) that holds the tile centre above place_mm at z_carry, wrist roll unchanged."""
        dest = np.asarray(self.place_mm[:2], float) / 1000
        q = self.q.copy()
        roll = None
        want = getattr(getattr(self, "a", None), "place_yaw_deg", None)
        for _ in range(4):
            if want is not None:
                # 2026-12-15: set the tile down with its long side as close to place_yaw_deg as the wrist turns
                # (end grip: jaws close along the long side; width grip: across it). roll_for_yaw closes the jaws
                # across its argument + 90 deg.
                closing = want if self.grip_width >= 29 else want + 90.0
                roll, resid = self.model.roll_for_yaw(q, closing - 90.0)
            _, R = self.model.gripper_pose(q)
            q, raw = self.plan(np.r_[dest - (R @ local)[:2], z_carry], roll=roll, seed=q, lean=lean)
        if want is not None:
            c = self.model.closing_dir(q)
            got = float(np.degrees(np.arctan2(c[1], c[0]))) - (0.0 if self.grip_width >= 29 else 90.0)
            self.place_yaw_got = ((got - want + 90) % 180) - 90 + want
            self.log({"place_yaw": dict(want_deg=want, got_deg=round(self.place_yaw_got, 1))})
        _, R = self.model.gripper_pose(q)
        miss = np.linalg.norm(self.model.tip(q)[:2] + (R @ local)[:2] - dest) * 1000
        if miss > 4:
            raise Halt(f"tile centre would land {miss:.0f} mm from the destination")
        return q, raw

    def lift_tile(self, z_grip, xy_grip):
        near = {} if self.place_mm is None or not self.fast else dict(slow=False, speed=NEAR_SPEED_RAW, settle=False)
        self.move_tip_z(z_grip + LIFT, "lift", contact=False, xy=xy_grip, **near)
        self.snapshot("lifted")

    def lift_parts(self, z_grip, z_carry, xy, lean):
        """Straight up: 2 cm slowly, then to the carry height."""
        up1 = self.line(self.q, np.r_[xy, z_grip + LIFT], lean=lean)
        up2 = self.line(up1[-1], np.r_[xy, z_carry], lean=lean)
        return [(up1, NEAR_SPEED_RAW, z_grip - 0.002), (up2, None, z_grip - 0.002)]

    def across_parts(self, local, z_carry):
        """Straight across at the carry height from where the arm is to above the destination."""
        try:
            q_dest, _ = self.plan_place(local, z_carry)     # from the real (settled) top of the lift
            self.check_path(self.q, q_dest, low_ok_mm=z_carry * 1000 - 15)
        except Halt as exc:
            raise GlideOff(str(exc)) from exc
        return [(self.line(self.q, self.model.tip(q_dest), roll1=q_dest[4]), None, z_carry - 0.015)]

    def release_height(self, q_dest, z_low, spare=0.0):
        """Lowest jaw tip height from z_low up to z_low + RELEASE_RAISE_MAX at which the arm reaches straight below
        q_dest (its roll) with the fingers within LEAN_MAX - spare. Halt when none does."""
        xy = self.model.tip(q_dest)[:2]
        why = None
        for mm in range(round(RELEASE_RAISE_MAX * 1000) + 1):
            try:
                self.plan(np.r_[xy, z_low + mm / 1000], roll=q_dest[4], seed=q_dest, lean=LEAN_MAX_DEG - spare)
                return z_low + mm / 1000
            except Halt as exc:
                why = why or exc
        raise Halt(f"cannot set the tile down there ({why})")

    def plan_tile_carry(self, local, z_grip, xy, spare=0.0):
        """The whole carry of a tile held at local (gripper frame), gripped with the jaw tips at z_grip above xy:
        lift, carry height, destination and release. The one check used before the grip, after it and by the
        website (2026-12-16, run 20261216-221534 gave up holding the tile: the website had checked another pose).
        dict(lean, up, z_carry, z_low, q_lift, q_dest), or Halt with the first reason."""
        # Release with the tile bottom just above the table: the jaw tips sit (z_grip - tile bottom) above it.
        # A top-of-stack tile is gripped 14 mm higher than a single one but must still go down to the table.
        z_low = (z_grip - (self.top_m - TILE_TOP)) + PLACE_ABOVE
        why = None
        for lean, up in carry_lifts(self.top_m):   # the whole way is planned before the tile leaves its place
            z_carry = z_grip + up
            try:
                q_lift, _ = self.plan([xy[0], xy[1], z_carry], lean=lean - spare)
                q_dest, _ = self.plan_place(local, z_carry, lean=LEAN_MAX_DEG - spare)
                z_rel = self.release_height(q_dest, z_low, spare)
                self.check_path(q_lift, q_dest, low_ok_mm=z_carry * 1000 - 15)
                return dict(lean=lean, up=up, z_carry=z_carry, z_low=z_rel, q_lift=q_lift, q_dest=q_dest, why=why)
            except Halt as exc:
                why = why or exc
        raise Halt(str(why))

    def grip_prediction(self, tile_c, open_raw, dz=-GRIP_SAG):
        """(q, local, z_grip) of the grip to come, from the current pose and wrist roll: the fixed jaw beside the tile
        centre tile_c (m) as sequence() puts it, at the planned grip height plus dz."""
        z_grip = self.top_m - (TILE_TOP - GRASP_TIP_Z) + dz
        q = self.q
        for _ in range(2):           # the jaw direction at the grip pose itself
            fixed, moving = self.model.jaw_tips(q, open_raw)
            u = (moving - fixed)[:2]
            u = u / np.linalg.norm(u)
            side = np.asarray(tile_c, float) - u * (self.grip_width / 2 + JAW_CLEAR_MM) / 1000
            q, _ = self.plan([side[0], side[1], z_grip], seed=q)
        _, R = self.model.gripper_pose(q)
        return q, R.T @ np.r_[u * self.grip_width / 2000, 0.0], z_grip

    def carry_check(self, tile_c, open_raw, spare=PREGRIP_SPARE_DEG):
        """plan_tile_carry for the grip to come. Halt when the tile could be gripped but not set down at place_mm."""
        q0 = self.q
        try:
            for dz in (GRIP_HIGH, -GRIP_SAG):   # a lower grip releases lower, a higher one lifts higher: both must pass
                self.q = q0
                q, local, z_grip = self.grip_prediction(tile_c, open_raw, dz)
                self.q = q
                plan = self.plan_tile_carry(local, z_grip, self.model.tip(q)[:2], spare=spare)
            return plan
        finally:
            self.q = q0

    def refused_before_grip(self, tile_c, open_raw):
        """True (and the arm on its way home) when the carry to place_mm can not be planned for this grip. Checked
        before the jaws touch the tile, so a run never has to give up while holding it."""
        if self.place_mm is None or tile_c is None:
            return False
        try:
            plan = self.carry_check(tile_c, open_raw)
        except Halt as exc:
            self.log({"carry_check": "refused", "why": str(exc)})
            self.say(f"Destination not reachable with this grip: {exc}. The tile was not touched")
            self.go_home("destination not reachable")
            return True
        self.log({"carry_check": dict(up_mm=round(plan["up"] * 1000), release_mm=round(plan["z_low"] * 1000, 1))})
        return False

    def carry_and_place(self, local, z_grip, hi, xy=None, lifted=True):
        """Carry the held tile to place_mm and put it down. False (nothing moved) if it cannot be planned.
        lifted False: the tile is still at its grip height. Lift and carry go as one straight line motion then,
        or as the ordinary lift first when that can not be planned."""
        if xy is None:
            xy = self.model.tip(self.q)[:2].copy()
        try:
            plan = self.plan_tile_carry(local, z_grip, xy)
        except Halt as why:
            if not lifted:
                self.lift_tile(z_grip, xy)
            self.say(f"Destination not reachable: {why}")
            return False
        lean, up, z_carry, why = plan["lean"], plan["up"], plan["z_carry"], plan["why"]
        z_low = (z_grip - (self.top_m - TILE_TOP)) + PLACE_ABOVE  # the usual release; raised from the real pose if needed
        if up < CARRY_ABOVE - 1e-9:
            self.log({"carry_lift_mm": round(up * 1000), "full_lift_refused": str(why)})
        self.say(f"Carrying the tile to ({self.place_mm[0]:.0f}, {self.place_mm[1]:.0f}) mm")
        glided = False
        if not lifted:
            # Two motions with a settle between them (reviewed 2026-12-16): on the arm the shoulder and elbow lag
            # behind the base turn, so a blended corner would start the tile sideways lower than planned, into its
            # wall neighbours. Straight up and settled at the carry height first, then straight across.
            held = (np.asarray(xy, float), z_grip - (self.top_m - TILE_TOP))
            try:
                self.glide(self.lift_parts(z_grip, z_carry, xy, lean), "lift the tile", settle=True, held=held)
                lifted = True             # now at the carry height
                self.snapshot("lifted")
                self.glide(self.across_parts(local, z_carry), "carry the tile", settle=True, held=held)
                glided = True
            except GlideOff as exc:
                self.log({"glide_off": "lift the tile" if not lifted else "carry the tile", "why": str(exc)})
                if not lifted:
                    self.lift_tile(z_grip, xy)   # then the stepwise carry below goes up to the carry height
        if not glided:
            try:
                self.carry_stepwise(local, z_grip, z_carry, xy)
            except CarryRefused:
                return False
        return self.lower_and_release(local, z_carry, z_low, hi)

    def carry_stepwise(self, local, z_grip, z_carry, xy):
        self.move_tip_z(z_carry, "lift to carry height", contact=False,
                        xy=xy, **(dict(slow=False, settle=False) if self.fast else {}))
        try:
            try:
                q_dest, raw_dest = self.plan_place(local, z_carry)  # from the real carry pose
                self.check_path(self.q, q_dest, low_ok_mm=z_carry * 1000 - 15)
            except Halt:
                # The arm still sags a little without the settle: settle at the carry height and check once more.
                self.move_tip_z(z_carry, "settle at carry height", slow=False, contact=False, xy=xy)
                q_dest, raw_dest = self.plan_place(local, z_carry)
                self.check_path(self.q, q_dest, low_ok_mm=z_carry * 1000 - 15)
        except Halt as exc:
            if self.stop_requested:
                raise
            self.say(f"Carry path refused: {exc}")
            self.move_tip_z(z_grip + LIFT, "lower again", contact=False)
            raise CarryRefused() from exc
        self.move(raw_dest, "carry the tile to the destination")

    def lower_and_release(self, local, z_carry, z_low, hi):
        if self.arm in SLOT_CHECK_ARMS:
            self.correct_destination(local, z_carry)
        z_usual = z_low
        try:     # where the tile will be let go (after any correction), from the real pose above the destination
            q_to, _ = self.plan_place(local, z_carry)
            z_low = self.release_height(q_to, z_usual)
        except Halt as exc:
            planned = getattr(self, "place_table_mm", None)
            if planned is None or list(planned) == list(self.place_mm):
                raise
            # The corrected spot is a few mm off the one planned before the grip: never hold the tile in the air for it
            self.log({"place_correction_dropped": str(exc), "place_mm": list(self.place_mm)})
            self.say(f"The corrected spot is out of reach low down ({exc}). Setting the tile down at the planned spot")
            self.place_mm = list(planned)
            q_to, raw_to = self.plan_place(local, z_carry)
            z_low = self.release_height(q_to, z_usual)
            if self.fast:
                self.place_correction_pending = True   # the first lowering move plans to place_mm
            else:
                self.check_path(self.q, q_to, low_ok_mm=z_carry * 1000 - 15)
                self.move(raw_to, "back over the planned spot")
        if z_low > z_usual + 1e-4:
            self.log({"release_raised_mm": round((z_low - z_usual) * 1000)})
            self.say(f"Letting go {(z_low - z_usual) * 1000:.0f} mm higher than usual (the fingers would lean too far lower)")
        self.snapshot("above_destination")
        self.gate("Above the destination. Press c to lower the tile and let go.")
        z_fast = max(z_low, FAST_FLOOR_PLACE, self.top_m + CONTACT_ZONE)
        z_now = self.model.tip(self.q)[2]
        if self.fast and (z_now > z_fast + 0.005 or getattr(self, "place_correction_pending", False)):
            # One settled move at transit speed: the small destination correction and the first part of the lowering
            # (never into the contact zone; if already that low, the correction alone at this height).
            z_to = z_fast if z_now > z_fast + 0.005 else z_now
            q_fast, raw_fast = self.plan_place(local, z_to)
            self.check_path(self.q, q_fast, low_ok_mm=min(z_to, z_now) * 1000 - 2)
            self.move(raw_fast, f"lower the tile to {z_to * 1000:.0f} mm")
            self.place_correction_pending = False
        r = self.descend_to(z_low)
        if r is not None and self.model.tip(self.q)[2] > z_low + 0.010:
            raise Halt(f"contact {(self.model.tip(self.q)[2] - z_low) * 1000:.0f} mm above the expected table height "
                       "at the destination")
        self.gripper(self.release_goal(hi), "open gripper")
        self.log({"placed": dict(place_mm=list(self.place_mm), tip_mm=self.tip_mm().round(1).tolist())})
        self.holding = False
        z_up = self.highest(TILE_TOP + self.hover_above)
        if self.glide_limits() is not None:
            self.snapshot("placed")
            try:
                self.rise_and_home(z_up, "tile moved")
                return True
            except GlideOff as exc:
                self.log({"glide_off": "rise and return to rest", "why": str(exc)})
        if self.fast:  # the placed tile lies flat on the table
            self.rise_to(z_up, "rise", settle=False)
        else:
            self.move_tip_z(z_up, "rise", contact=False)
        self.snapshot("placed")
        self.go_home("tile moved", quick=self.fast)
        return True

    def rise_and_home(self, z_up, why):
        """Open jaws, nothing held: straight up (the first NEAR_RISE slowly) and on to rest in one motion, the
        gripper closing on the way. GlideOff before anything moves when it can not be planned."""
        tip = self.model.tip(self.q)
        parts, q = [], self.q
        if z_up - tip[2] > NEAR_RISE + 0.010:
            near = self.line(q, np.r_[tip[:2], tip[2] + NEAR_RISE])
            parts.append((near, NEAR_SPEED_RAW, tip[2] - 0.002))
            q = near[-1]
        if z_up > self.model.tip(q)[2] + 0.002:
            up = self.line(q, np.r_[tip[:2], z_up])
            parts.append((up, None, tip[2] - 0.002))
            q = up[-1]
        try:
            home = self.way(q, self.model.q(self.rest))
            home[-1] = (*home[-1][:3], 0)       # the measured rest pose itself
        except Halt as exc:
            raise GlideOff(str(exc)) from exc
        self.say("Returning to rest" + (f" ({why})" if why else "") + " in one motion")
        self.glide(parts + home, "rise and return to rest", settle=False,
                   gripper=self.client.hello["ranges"]["gripper"][0], gripper_from=len(parts))
        self.extended = False
        self.release()

    def release_goal(self, hi):
        """Gripper goal for letting go of a placed tile. Default: fully open (open_raw). With
        args.release_extra_mm (2026-12-15, opt-in): open only until the jaws are that much wider than the held
        tile, so the fingers stay clear of tiles next to a crowded destination (the moving jaw backs away; the
        fixed jaw stays at the tile's side)."""
        full = min(self.a.open_raw, hi)
        extra = getattr(self.a, "release_extra_mm", None)
        if extra is None:
            return full
        want = self.grip_width + float(extra)
        gap = lambda raw: float(np.linalg.norm(np.subtract(*self.model.jaw_tips(self.q, raw)))) * 1000
        lo = self.client.hello["ranges"]["gripper"][0]
        if gap(full) <= want:
            return full
        a, b = lo, full                      # gap(a) < want <= gap(b)
        while b - a > 1:
            m = (a + b) // 2
            a, b = (m, b) if gap(m) < want else (a, m)
        self.log({"release": dict(goal=int(b), gap_mm=round(gap(b), 1), want_mm=round(want, 1))})
        return int(b)

    def correct_destination(self, local, z_carry):
        """2026-12-15: line up the printed layout in the wrist view above the destination and move so the tile
        lands on the printed cell, not where the (about 11 mm off) arm model puts it. Refuses with the arm
        holding the tile if the layout is not clearly recognised."""
        frame = self.wrist.wait_newer(time.monotonic(), timeout=5)
        _, R = self.model.gripper_pose(self.q)
        c = self.model.tip(self.q) + R @ local
        corners = [c + R @ np.r_[sx * 0.017, sy * 0.017, dz] for sx in (-1, 1) for sy in (-1, 1) for dz in (-0.01, 0.01)]
        hide = cv2.convexHull(np.round(self.model.project(self.q, corners)).astype(np.int32)).reshape(-1, 2)
        dest = np.asarray(self.place_mm[:2], float)
        try:
            model_xy, info = destination_check(self.model, frame, self.q, dest, hide, self.layout_shift)
        except ValueError as exc:
            cv2.imwrite(str(self.out / "place_check_wrist.png"), frame)
            self.log({"place_check_refused": str(exc), "place_mm": dest.tolist()})
            raise Halt(f"destination check: {exc}. Holding the tile above the destination") from exc
        self.log({"place_check": info})
        d = float(np.linalg.norm(model_xy - dest))
        self.say(f"Wrist camera: destination lined up with the printed layout ({d:.0f} mm correction)")
        if d < 1.5:
            return
        self.place_table_mm = list(self.place_mm)
        self.place_mm = [float(model_xy[0]), float(model_xy[1])]
        if self.fast and d <= CORRECT_WHILE_LOWERING_MM:
            self.place_correction_pending = True
            return          # made by the first lowering move (carry_and_place), which plans to place_mm
        q_dest, raw_dest = self.plan_place(local, z_carry)
        self.check_path(self.q, q_dest, low_ok_mm=z_carry * 1000 - 15)
        self.move(raw_dest, "correct over the destination")

    def gripper(self, goal, what, torque_limit=None):
        kw = {} if torque_limit is None else {"torque_limit": int(torque_limit)}
        r = self.client.call("gripper", goal=int(goal), **kw)
        if not r.get("ok"):
            raise Halt(f"{what}: {r.get('reason') or r.get('error')}")
        return r

    def go_home(self, why="", quick=False):
        """quick (only after a normal place, jaws empty and high): the gripper closes during the first move and the
        moves do not wait to settle, torque goes off at rest anyway. Stops and automatic returns use the plain way."""
        self.say("Returning to rest" + (f" ({why})" if why else ""))
        lo = self.client.hello["ranges"]["gripper"][0]
        if quick and self.model.tip(self.q)[2] >= self.top_m + 0.05:
            self.move(self.poses["hover_test"]["raw"], "move to hover_test", settle=False, gripper=lo)
            self.move(self.rest, "move to rest", settle=False)
            self.extended = False
            self.release()
            return
        # 2026-12-16 sim batch: a stop with the open jaws around the tile, then h, closed the jaws on the tile first and
        # carried it away. Rise first (nothing is held: the jaws are open or empty), then close.
        tip = self.model.tip(self.q)
        if tip[2] < self.top_m + 0.05:
            z_up = self.highest(self.top_m + self.hover_above)
            if z_up < self.top_m + self.hover_above:   # lower than usual: the way on must still clear the table
                q_up, _ = self.plan([tip[0], tip[1], z_up])
                self.check_path(q_up, self.model.q(self.poses["hover_test"]["raw"]), low_ok_mm=z_up * 1000 - 5)
            self.move_tip_z(z_up, "rise", slow=True, contact=False)
        if getattr(self, "holding", False):
            self.say("The jaws still hold the tile. It comes along and drops when torque goes off at rest")
        else:
            try:
                self.gripper(lo, "close gripper")
            except Halt:
                pass
        self.move(self.poses["hover_test"]["raw"], "move to hover_test")
        self.move(self.rest, "move to rest")
        self.extended = False
        self.release()

    def release(self):
        try:
            r = self.client.call("release")
        except Halt as exc:
            # The connection is gone (window closed). The server then holds 15 s and releases torque itself.
            self.say(f"Could not send release ({exc}). The motor server holds 15 s after a disconnect, then "
                     "releases torque by itself: SUPPORT THE ARM.")
            return
        self.last_release = r
        if not r.get("ok"):
            self.say(f"RELEASE FAILED: {r}. Cut motor power.")
            return
        self.torque_on = False
        self.say("Torque released.")

    # Main sequence --------------------------------------------------------------
    def run(self):
        try:
            self.sequence()
        except AutoReturn as exc:
            try:
                self.go_home(str(exc))
            except Exception as exc2:
                self.halted(Halt(f"automatic return failed: {exc2}"))
        except Halt as exc:
            self.halted(exc)
        except Exception as exc:
            self.halted(Halt(f"{type(exc).__name__}: {exc}"))
        finally:
            self.snapshot("end")
            self.finished = True
            if self.client is not None and not self.torque_on:
                self.client.close()

    def halted(self, exc):
        self.say(f"STOPPED: {exc}")
        self.snapshot("stopped")
        if not self.torque_on:
            return
        self.stop_requested = False
        # 2026-11-25: the SPACE that caused this stop is still queued; it used to end this prompt at once and
        # release torque with the arm stretched out over the table. Drop stale stops; only r or h decides now.
        kept = []
        while True:
            try:
                k = self.keys.get_nowait()
            except queue.Empty:
                break
            if k != "stop":
                kept.append(k)
        for k in kept:
            self.keys.put(k)
        try:
            k = self.gate("STOPPED - arm is holding. Support it, then press r to release torque, or h to return to rest.",
                          keys=("r", "h"), hold_limit=False, stop_ends=False)
        except AutoReturn as exc:  # temperature limit while stopped
            k = "h"
            self.say(str(exc))
        except Halt:
            k = "r"
        if k == "h":
            try:
                self.go_home("after stop")
                return
            except Exception as exc2:
                self.say(f"Return failed: {exc2}")
                self.stop_requested = False
                try:
                    self.gate("Support the arm and press r to release torque.", keys=("r",), hold_limit=False,
                              stop_ends=False)
                except (Halt, AutoReturn):
                    pass
        self.release()

    def sequence(self):
        dry = self.a.dry_run
        tile = self.find_tile()
        self.say(f"Overhead camera: tile at ({tile['x_mm']:.0f}, {tile['y_mm']:.0f}) mm")
        self.snapshot("start")
        self.gate(f"Tile at ({tile['x_mm']:.0f}, {tile['y_mm']:.0f}) mm. Clear the table around it. "
                  f"Press c to switch torque on and move 80 mm above it ({'DRY RUN' if dry else 'GRASP'}).")
        self.calibration = calibration_identity(self.model, getattr(self, "survey_id", None))
        self.log({"calibration": self.calibration})
        self.client = self.motor_client()
        if not self.client.hello.get("ok"):
            raise Halt(f"motor server refused: {self.client.hello}")
        start = self.client.hello["pos"]
        q_rest = self.model.q(start)
        hover_test = self.poses["hover_test"]["raw"]
        q_ht = self.model.q(hover_test)
        self.q = q_rest
        for lean, above in HOVER_TRIES:
            goal = [tile["x_mm"] / 1000, tile["y_mm"] / 1000, self.top_m + above]
            try:
                q_h, raw_h = self.plan(goal, roll=q_rest[4], seed=q_ht, lean=lean)
            except Halt:
                if (lean, above) == HOVER_TRIES[-1]:
                    raise
                continue
            self.hover_above = above
            break
        if self.hover_above != HOVER_ABOVE:
            self.say(f"Hovering {self.hover_above * 1000:.0f} mm above the tile (higher would tilt the fingers past 30 deg)")
        self.check_path(q_rest, q_ht)  # before any torque: refuse a bad start pose while the arm is still limp
        self.check_path(q_ht, q_h)
        r = self.check(self.client.call("enable"), "torque on")
        self.torque_on = True
        self.rest = {j: r["pos"][j] for j in ARM}
        if r["pos"].get("gripper", self.jaws_touch) > self.jaws_touch + 30:
            self.say("Closing the gripper first (an open jaw would confuse the wrist camera)")
            self.gripper(self.client.hello["ranges"]["gripper"][0], "close gripper")
        self.extended = True

        def out_moves():
            self.say("Moving to hover_test")
            self.move(hover_test, "move to hover_test", settle=False)  # pass-through waypoint
            self.say("Moving above the tile")
            return self.move(raw_h, "move above the tile", near_ok=True)
        if self.glide_limits() is not None:
            self.say("Moving above the tile in one motion")
        # near_ok: align() below moves the jaw over the tile with the wrist camera, so a few counts off here are fine
        self.glide_or(lambda: self.way(self.q, q_h), "move above the tile", out_moves, settle=True, near_ok=True)
        self.snapshot("hover")

        z_h = self.top_m + self.hover_above
        t = self.align(z_h, ALIGN_MAX_MM, iters=4)
        roll, resid = self.choose_grip(t["yaw_deg"])
        if resid > ROLL_RESID_MAX_DEG:
            # 2026-12-14: the right arm's wrist roll covers only about 65 deg; never close the jaws at an angle.
            raise Halt(f"the wrist cannot turn far enough for this tile angle ({t['yaw_deg']:+.0f} deg, "
                       f"{resid:.0f} deg short). Turn the tile and start again")
        if abs(roll - self.q[4]) > np.deg2rad(3):
            self.say(f"Turning the wrist {np.degrees(roll - self.q[4]):+.0f} deg to match the tile angle ({t['yaw_deg']:+.0f} deg)")
            tip = self.model.tip(self.q)
            qn, raw = self.plan([tip[0], tip[1], z_h], roll=roll)
            self.move(raw, "wrist turn")
            t = self.align(z_h, ALIGN_MAX_MM, iters=3)
        self.snapshot("aligned_hover")
        lo, hi = self.client.hello["ranges"]["gripper"]
        if not dry and self.refused_before_grip(np.array([t["x_mm"], t["y_mm"]]) / 1000, min(self.a.open_raw, hi)):
            return
        self.gate(f"Aligned above the tile ({self.offset_mm:.1f} mm). Press c to descend slowly to "
                  f"{DRY_ABOVE * 1000:.0f} mm above it and align again.")
        r = self.descend_to(self.top_m + DRY_ABOVE, fast_to=self.top_m + DRY_ABOVE if self.fast else None)
        if r is not None:
            raise Halt(f"unexpected contact while still {DRY_ABOVE * 1000:.0f} mm above the tile")
        self.align(self.top_m + DRY_ABOVE, LOW_ALIGN_MAX_MM, iters=3)
        self.snapshot("low")
        if dry:
            self.gate(f"DRY RUN: jaws about {DRY_ABOVE * 1000:.0f} mm above the tile. Check by eye that the tile is "
                      "centred between the jaws, then press c to return to rest.")
            self.go_home("dry run complete")
            return
        tile_c = np.array([t["x_mm"], t["y_mm"]]) / 1000 if (t := (self.wrist_tiles or [None])[0]) else None
        if tile_c is None:
            raise Halt("lost the tile in the wrist camera")
        open_goal = min(self.a.open_raw, hi)
        if self.refused_before_grip(tile_c, open_goal):   # again with the tile as seen from close by
            return
        self.gate("Press c to open the gripper and move the fixed jaw beside the tile.")
        need = self.grip_width + 2 * JAW_CLEAR_MM + 8
        fixed, moving = self.model.jaw_tips(self.q, open_goal)
        u = (moving - fixed)[:2]
        u = u / np.linalg.norm(u)
        side = tile_c - u * (self.grip_width / 2 + JAW_CLEAR_MM) / 1000
        z_now = self.model.tip(self.q)[2]
        z_low = min(z_now, max(self.top_m + CONTACT_ZONE, FAST_FLOOR_PICK)) if self.fast else z_now
        self.say(f"Opening the gripper and moving the fixed jaw beside the tile: "
                 f"{np.round((side - self.model.tip(self.q)[:2]) * 1000, 1).tolist()} mm")
        q2, raw2 = self.plan([side[0], side[1], z_low])
        self.check_path(self.q, q2, low_ok_mm=z_low * 1000 - 2)
        # Nothing is at this height, so the jaws open during the move; their width is checked before going down.
        if self.fast:
            g = self.move(raw2, "move fixed jaw beside the tile", gripper=int(open_goal)).get("gripper") \
                or self.gripper(open_goal, "open gripper")
        else:
            g = self.gripper(open_goal, "open gripper")
            self.move(raw2, "move fixed jaw beside the tile")
        self.grip_raw = g["pos"]
        fixed, moving = self.model.jaw_tips(self.q, g["pos"])
        u = (moving - fixed)[:2]
        width = float(np.linalg.norm(u)) * 1000
        u = u / np.linalg.norm(u)
        self.say(f"Gripper open at {g['pos']}: jaws {width:.0f} mm apart (need {need:.0f})")
        if width < need:
            raise Halt(f"jaws only open {width:.0f} mm; need {need:.0f} mm for a {self.grip_width:.0f} mm grip")
        self.snapshot("jaws_open")
        self.gate("Check the wrist view: magenta = fixed jaw tip, orange = moving jaw tip. The tile should sit between "
                  "them, nearer the fixed jaw. If the moving jaw is on the wrong side, press SPACE. Else press c to descend.")

        r = self.descend_to(self.top_m - (TILE_TOP - GRASP_TIP_Z))
        if r is not None:
            self.move_tip_z(self.model.tip(self.q)[2] + 0.003, "back off 3 mm", contact=False)
        self.snapshot("grasp_height")
        self.gate(f"Jaw tips at about {self.tip_mm()[2]:.0f} mm above the table. Press c to close the gripper.")
        cap = round(self.a.grip_torque * 10)  # percent -> register units (1000 = 100%)
        g = self.gripper(lo, "close gripper", torque_limit=cap)
        holding = g["stalled"] and g["pos"] > self.jaws_touch + 25
        if holding:
            # Hold only `grip_squeeze` counts past the contact point: steady, gentle force.
            hold_goal = max(lo, g["pos"] - self.a.grip_squeeze)
            h = self.gripper(hold_goal, "set holding squeeze")
            self.say(f"Tile contact at {g['pos']}; holding with goal {hold_goal} "
                     f"({self.a.grip_squeeze} counts squeeze, torque cap {self.a.grip_torque:.0f}%) -> gripper at {h['pos']}")
            g = dict(g, hold_goal=hold_goal, hold_pos=h["pos"], torque_limit=cap)
        self.holding = holding
        self.log({"grip": g, "holding": holding})
        self.snapshot("closed")
        if not holding:
            self.say(f"Missed: the jaws closed to {g['pos']} (empty is about {self.jaws_touch}).")
            self.gripper(min(self.a.open_raw, hi), "open gripper")
            if self.fast:
                self.rise_to(self.highest(self.top_m + self.hover_above), "rise")
            else:
                self.move_tip_z(self.highest(self.top_m + self.hover_above), "rise", contact=False)
            self.gate("Missed the tile. Press c to return to rest.")
            self.go_home("missed")
            return
        self.say(f"Gripping the tile (gripper at {g['pos']}). Lifting 2 cm.")
        z_grip = self.model.tip(self.q)[2]
        xy_grip = self.model.tip(self.q)[:2].copy()
        _, R = self.model.gripper_pose(self.q)
        # The moving jaw pushes the tile against the fixed jaw: its centre sits half a tile from the fixed tip.
        hold_local = R.T @ np.r_[u * self.grip_width / 2000, 0.0]
        if self.place_mm is not None and self.glide_limits() is not None:
            # Lift, carry and stop above the destination in one motion (carry_and_place lifts first if it can't)
            if self.carry_and_place(hold_local, z_grip, hi, xy=xy_grip, lifted=False):
                return
            self.say("Putting the tile back where it was instead")
        else:
            self.lift_tile(z_grip, xy_grip)
            if self.place_mm is not None:
                if self.carry_and_place(hold_local, z_grip, hi, xy=xy_grip):
                    return
                self.say("Putting the tile back where it was instead")
        self.gate("Tile lifted 2 cm. Press c to put it back down.")
        # Back to the grip height itself: after an unsettled lift the measured height is not z_grip + LIFT.
        self.move_tip_z(z_grip + 0.002, "put down", xy=xy_grip)
        self.gripper(min(self.a.open_raw, hi), "open gripper")
        self.holding = False
        self.move_tip_z(self.highest(self.top_m + self.hover_above), "rise", contact=False)
        self.snapshot("put_back")
        self.go_home("grasp complete")


LIVE_LAYOUT_RADIUS_MM = 70   # printed lines drawn around the jaws in the live wrist view


def wrist_annotate(job, frame):
    """Live wrist view for the website (2026-12-15): what the wrist camera code currently believes.
    Magenta cross: under the jaw tips. Green box: the tile the wrist fit found (30 x 22 mm at its angle).
    Grey dots: printed layout where the arm model puts it. Cyan dots: the same lines after the slot check
    lined them up (the model error it measured). Top line: the slot check result. Display only."""
    model, q = getattr(job, "model", None), getattr(job, "q", None)
    out = frame.copy()
    if model is None or q is None:
        text(out, "wrist camera (arm pose not known yet)", (20, 40), col=(255, 255, 255))
        return out
    try:
        from scripts.layout_register import TEMPLATE_MM
        tip = model.tip(q)
        near = TEMPLATE_MM[np.hypot(*(TEMPLATE_MM - tip[:2] * 1000).T) < LIVE_LAYOUT_RADIUS_MM][::2]
        shift = getattr(job, "layout_shift", None)
        for sh, col in (([0.0, 0.0], (150, 150, 150)), (shift, (255, 255, 0))):
            if sh is None or not len(near):
                continue
            pts = np.c_[(near - np.asarray(sh, float)) / 1000, np.zeros(len(near))]   # model frame = table - shift
            for u, v in model.project(q, pts).round().astype(int):
                if 0 <= u < out.shape[1] and 0 <= v < out.shape[0]:
                    cv2.circle(out, (int(u), int(v)), 2, col, -1)
        top = float(getattr(job, "top_m", TILE_TOP))
        for t in getattr(job, "wrist_tiles", None) or []:
            a = np.deg2rad(t.get("yaw_deg") or 0.0)
            u, w = np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)])
            L, W = (np.asarray(t.get("size_mm") or [30.0, 22.0], float) / 2000)[:2]
            c = np.array([t["x_mm"], t["y_mm"]]) / 1000
            corners = [np.r_[c + sx * L * u + sy * W * w, top] for sx, sy in ((1, 1), (1, -1), (-1, -1), (-1, 1))]
            cv2.polylines(out, [model.project(q, corners).round().astype(np.int32)], True, (0, 255, 0), 3)
        p = model.project(q, [[tip[0], tip[1], top]])[0]
        cv2.drawMarker(out, (int(p[0]), int(p[1])), (255, 0, 255), cv2.MARKER_CROSS, 30, 3)
    except Exception as exc:          # a drawing problem must never affect the run
        text(out, f"overlay error: {exc}"[:80], (20, 80), col=(0, 0, 255))
    sv = getattr(job, "slot_view", None)
    if sv:
        if sv["ok"]:
            msg = (f"{sv['slot']}: layout lined up, correction {np.hypot(*sv['shift_mm']):.0f} mm, margin "
                   f"{sv['margin_mm']:.2f}" + (" (prior used)" if sv.get("prior_mm") else "") +
                   (f", row drift {sv['row_drift_mm']:+.0f} mm" if sv.get("row_drift_mm") is not None else ""))
        else:
            msg = f"{sv['slot']}: REFUSED: {sv['text']}"
        col = (0, 255, 0) if sv["ok"] else (0, 0, 255)
    else:
        msg, col = "slot check not run yet", (255, 255, 255)
    off = getattr(job, "offset_mm", None)
    cv2.rectangle(out, (0, 0), (out.shape[1], 64), (0, 0, 0), -1)
    text(out, msg[:110], (12, 26), col=col)
    text(out, f"status: {getattr(job, 'status', '')}"[:90] + ("" if off is None else f"   tile {off:.1f} mm from jaw centre"),
         (12, 54), col=(220, 220, 220))
    return out


def compose(job, view, model):
    ov, _ = job.overhead.get()
    wr, _ = job.wrist.get()
    q = job.q
    left = np.zeros((720, 1280, 3), np.uint8) if ov is None else overlay_overhead(
        ov, view, job.tiles_overhead, None if q is None else model.tip(q) * 1000)
    target = getattr(job, "target_world", None)  # e.g. where stand_tile.py wants the tile placed
    if ov is not None and target is not None:
        pts = np.int32([view.project(w) for w in target])
        cv2.polylines(left, [pts], True, (0, 255, 0), 3)
        text(left, "place tile here", tuple(pts[0] + [8, -10]), col=(0, 255, 0), scale=1.0, thick=2)
    mid = np.zeros((720, 1280, 3), np.uint8) if wr is None else overlay_wrist(wr, model, q, job.wrist_tiles)
    if wr is not None and q is not None and job.grip_raw and job.grip_raw > getattr(job, "jaws_touch", JAWS_TOUCH) + 30:
        fixed, moving = model.jaw_tips(q, job.grip_raw)
        for w, col in ((fixed, (255, 0, 255)), (moving, (0, 140, 255))):
            p = model.project(q, [w[0], w[1], job.top_m])[0]
            cv2.circle(mid, tuple(int(v) for v in p), 16, col, 4)
    right_feed = getattr(job, "wrist_right", None)
    if right_feed is None:
        top = np.hstack([cv2.resize(left, PANEL), cv2.resize(mid, PANEL)])
    else:
        # Left wrist (controls the arm) | overhead RGB-D camera in the centre | right wrist (view only).
        rw, _ = right_feed.get()
        right = np.zeros((720, 1280, 3), np.uint8) if rw is None else rw.copy()
        panels = []
        for img, label in ((mid, "LEFT wrist (arm camera)"), (left, "OVERHEAD RGB-D"), (right, "RIGHT wrist (view only)")):
            p = cv2.resize(img, PANEL)
            cv2.rectangle(p, (0, 0), (len(label) * 11 + 16, 28), (0, 0, 0), -1)
            text(p, label, (8, 20), 0.55, (255, 255, 255))
            panels.append(p)
        top = np.hstack(panels)
    W = top.shape[1]
    bar = np.zeros((190, W, 3), np.uint8)
    waiting = bool(job.prompt)
    stopped = waiting and "c" not in job.prompt_keys
    if waiting and not stopped:
        m = re.search(r"[Pp]ress c to ([^.]*)", job.prompt)
        banner, colour = "PRESS  C  " + (f"to {m.group(1)}" if m else "to continue"), (0, 200, 0)
    elif stopped:
        banner, colour = "PRESS  R = release torque (support the arm)    or    H = return to rest", (0, 0, 220)
    elif job.finished and not job.torque_on:
        banner, colour = "Finished. Torque is off. Press Q to close the window.", (180, 100, 0)
    else:
        banner, colour = "Working... no key needed.   SPACE = stop", (90, 90, 90)
    cv2.rectangle(bar, (0, 0), (W, 44), colour, -1)
    text(bar, banner[:95], (12, 31), 0.85, (255, 255, 255), 2)
    text(bar, job.status[:140], (10, 70), 0.55, (255, 255, 255))
    if waiting:
        for i, line in enumerate(textwrap.wrap(job.prompt, 130)[:3]):
            text(bar, line, (10, 96 + 22 * i), 0.52, (0, 255, 255))
    info = f"torque {'ON' if job.torque_on else 'off'}"
    if job.offset_mm is not None:
        info += f" | wrist offset {job.offset_mm:.1f} mm"
    if job.temps:
        info += " | temps " + " ".join(f"{k[:5]} {v}" for k, v in job.temps.items())
    if job.torque_on and job.extended and job.gate_started and waiting and job.hold_limit_active:
        info += f" | auto-return in {max(0, HOLD_LIMIT_S - (time.monotonic() - job.gate_started)):.0f} s"
    text(bar, info, (10, 172), 0.48, (200, 200, 200))
    text(bar, "c continue  SPACE stop  r release  h return  q quit", (W - 430, 186), 0.42, (150, 150, 150))
    out = np.vstack([top, bar])
    if waiting:
        cv2.rectangle(out, (0, 0), (out.shape[1] - 1, out.shape[0] - 1), colour, 10)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--inspect-target",action="store_true",help="Review a saved pin without opening cameras or motors")
    ap.add_argument("--target",required=True,type=Path)
    ap.add_argument("--survey",required=True,type=Path)
    ap.add_argument("--table-pose",required=True,type=Path)
    ap.add_argument("--arm",choices=("left","right"),default="left")
    mode.add_argument("--dry-run", action="store_true", help="Align and stop 30 mm above the tile; no grasp")
    mode.add_argument("--grasp", action="store_true", help="Pick the tile up 2 cm and put it back")
    ap.add_argument("--open-raw", type=int, default=2500, help="Gripper raw value for open jaws (2500 is about 56 mm)")
    ap.add_argument("--tile-width", type=float, default=TILE_SHORT_MM, help="Tile width across the jaws, mm")
    ap.add_argument("--grip-torque", type=float, default=15.0,
                    help="Gripper torque cap while gripping, percent of the motor's maximum (clamped by the server to the approved limit)")
    ap.add_argument("--auto", action="store_true",
                    help="Only the first prompt waits for c; the rest runs through (SPACE still stops)")
    ap.add_argument("--grip-squeeze", type=int, default=15,
                    help="How far past the contact point the gripper aims while holding, in counts (about 0.09 deg each)")
    a = ap.parse_args()
    if not 3 <= a.grip_torque <= 50:
        ap.error("--grip-torque must be between 3 and 50 percent (the server also clamps it to motion.json grasp.gripper_torque_limit_raw)")
    if not 0 <= a.grip_squeeze <= 60:
        ap.error("--grip-squeeze must be between 0 and 60 counts")
    import hashlib
    a.selected=json.loads(a.target.read_text())
    survey=json.loads(a.survey.read_text())
    if hashlib.sha256(a.table_pose.read_bytes()).hexdigest()!=survey["calibration"]:
        ap.error("Selected pose and survey differ")
    proposal=pickup_candidate(a.selected,survey,a.arm)
    print(json.dumps(proposal,indent=2))
    if a.inspect_target:
        return
    # A browser snapshot alone can never establish a live safety interlock.
    if proposal["blocks"] or not proposal["motion_allowed"]:
        ap.error("Motion blocked. " + ". ".join(proposal["blocks"]))
    if a.arm!="left" or os.environ.get("SO101_ARM","left")!="left":
        ap.error("Physical controller only supports the left arm")
    model = RealArmModel()
    view = TableView(a.table_pose,z_mm=a.selected["geometry"]["center_mm"][2])
    feeds = (overhead_feed(), wrist_feed())
    job = Grasp(a, model, view, feeds)
    job.start()
    gui_model = RealArmModel()  # separate MuJoCo scratch data for drawing (the planner uses `model`)
    win = "MahjongBot grasp (c continue, SPACE stop, r release, h return, q quit)"
    try:
        while True:
            cv2.imshow(win, compose(job, view, gui_model))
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
            if job.finished and not job.torque_on and k == ord("q"):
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
