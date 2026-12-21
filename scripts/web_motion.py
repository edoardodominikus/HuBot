"""Browser-driven supervised pick with a real SO-101, left or right (camera dashboard --web-motion).

The user decided on 2026-12-14 that the camera website must be able to move the arm.
This runs the existing grasp_tile.Grasp sequence (same step gates, approved motion.json
limits enforced by arm_server, contact stops, 2 minute stretched hold limit and 55 C
return) inside the dashboard, with the dashboard's own camera feeds. The browser
replaces the OpenCV window's keys:

  Go        starts one run on the tile selected in the RGB image (operator's go)
  Pick now  the same start with direct=true (user, 2026-12-16): the button and its countdown are the operator's go,
            so the run does not ask Continue again. Questions that need a decision (empty slot, after a stop) still ask.
  Continue  answers the prompt currently shown (must carry that prompt's id)
  Release   r after a stop (support the arm first)
  Return    h after a stop
  STOP      sends the motor server's stop at once (arm holds where it is)

Safety rules kept from the lab's hardware gate:
  * the browser names the arm on every start, arm_server is pinned with that SO101_ARM
    (right arm added 2026-12-14 after its recalibrated hover test passed)
  * the arm's motion.json grasp section must be approved (checked before any torque)
  * dry run only until one dry run of THAT arm on this camera survey completed and the
    operator confirmed in the browser that the tile was centred between the jaws
  * single flat tiles only (no stacks) in this first version
  * one run at a time, refused while another process may hold the serial bus or
    while --joint-feedback reads it
  * a lost browser heartbeat (no status poll for HEARTBEAT_S) while a run is active
    requests a stop; the arm then holds until Release or Return (or the 55 C return). While the
    computer itself is stalling the page has FREEZE_GRACE_S more (Stall)
  * the browser STOP is software. The power switch is the only hardware stop.
"""

import json
import os
import queue
import secrets
import subprocess
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from scripts import default_hold
from scripts import default_pose
from scripts import hu_sweep
from scripts import dry_reviews
from scripts import grasp_tile as gt
from scripts import hu_offline_plan
from scripts import hu_push
from scripts import layout_target
from scripts import motion_guide
from scripts import overhead_perception
from scripts import web_flip

ROOT = Path(__file__).resolve().parents[1]
STATE = ROOT / "outputs/integration/web_motion/state.json"
HU_PROGRESS = "hu_progress.json"   # next to STATE: hu slots already down, kept across dashboard restarts
HU_RESTORE_S = 3 * 3600            # ... for this long
REFUSALS = ROOT / "outputs/integration/web_motion/refusals.jsonl"
HEARTBEAT_S = 2.0
PATH_RUNS = 6            # runs whose arm paths the 3D table twin shows (the newest brightest)
# 2026-12-17 operator: "yes to both, the freeze grace and the settle retry" (asked: when the whole computer freezes, the
# page gets up to 2 more seconds to answer before the arms stop). Only while the computer itself is stalling, see Stall.
FREEZE_GRACE_S = 2.0
FREEZE_MEMORY_S = 0.3        # programs waited this long for memory within the last STALL_LOOK_S (normal: about 0.003)
FREEZE_LATE_S = 0.5          # or this process' own 0.2 s wait came back this much too late
STALL_LOOK_S = HEARTBEAT_S + FREEZE_GRACE_S
PRESSURE = Path("/proc/pressure/memory")
FRESH_TARGET_S = 60
FREE_GRID_MM = 20         # spacing of the free tile reach dots on the map
BASE_KEEPOUT_MM = 110     # no free tile spots this close to an arm base (covered)
REACH_CACHE_VERSION = 1   # bump when _reach_check or _compute_reach changes meaning
# what may not start while a full turn runs (the turn starts its own runs through the functions behind these)
TURN_BLOCKS = {"start", "flip_start", "hu_start", "hu_air", "hu_park", "hu_both_start", "hu_fold", "go_default",
               "go_default_both", "fold", "fold_both",
               "save_default", "take_push", "take_pick", "take_reset"}
DEST_CLEAR_MM = 35       # half side of the square that must be empty around a destination
DEST_MAX_HEIGHT_MM = 8.0
ARMS = ("left", "right")
HU_WAIT_TOL_RAW = 40      # the right arm counts as in its hu waiting pose (hu_push.park_raw) this close, every joint
OPEN_RAW = {"left": 2500, "right": 2300}  # both about 56 mm between the jaws in the model
MOTION_FILE = {"left": "configs/motion.json", "right": "configs/right/motion.json"}
BUSY = (
    "arm_server|grasp_tile|stand_tile|flip_tile|move_pose|stream_motion|stream_air_test"
    "|jog_panel|manual_joint_control|joint_stream|joint_monitor|lerobot-|motion_preflight"
    "|stream_timing|teleop|check_arm_start|commission_monitor|recover_right_map"
)


class Stall:
    """Is the computer itself freezing? A frozen browser looks like a closed page (real run 20261217-214825: memory was
    full, the page's polls did not come for 2 s, both arms stopped). Linux counts how long programs wait for memory."""

    def __init__(self):
        self.seen = []               # (time, memory wait in s, how late the last wait came back)

    @staticmethod
    def memory_s():
        try:
            return int(PRESSURE.read_text().split("total=", 1)[1].split()[0]) / 1e6      # the "some" line
        except (OSError, ValueError, IndexError):
            return None              # no such counter: no grace from it

    def sample(self, late_s=0.0):
        now = time.monotonic()
        self.seen = [x for x in self.seen if now - x[0] <= STALL_LOOK_S] + [(now, self.memory_s(), late_s)]

    def reason(self):
        waits = [w for _, w, _ in self.seen if w is not None]
        if waits and waits[-1] - waits[0] >= FREEZE_MEMORY_S:
            return f"programs waited {waits[-1] - waits[0]:.1f} s for memory"
        late = max((x[2] for x in self.seen), default=0.0)
        return f"the dashboard itself was late by {late:.1f} s" if late >= FREEZE_LATE_S else None


class _BrowserGate:
    """Gates answered from the browser (shared by WebGrasp and WebHuPush).

    Every gate gets a fresh id and drops keys queued for earlier prompts, so a
    double click or a retried request can never pass two confirmations.
    """

    prompt_id = None
    progress = None      # motion_guide.Progress: which step the run is in, for the page's countdown

    def say(self, s):
        if self.progress is not None:
            self.progress.note(s)
        return super().say(s)

    def gate(self, prompt, keys=("c",), hold_limit=True, stop_ends=True):
        if getattr(self.a, "direct", False) and keys == ("c",) and not self.torque_on:
            if self.stop_requested:
                raise gt.Halt("stop pressed")
            self.log({"auto_continue": prompt, "direct": True})
            return "c"
        while True:
            try:
                self.keys.get_nowait()
            except queue.Empty:
                break
        self.prompt_id = secrets.token_hex(6)
        try:
            return super().gate(prompt, keys, hold_limit, stop_ends)
        finally:
            self.prompt_id = None

    def key_hint(self, keys):
        names = {"c": "Continue", "r": "Release torque", "h": "Return to rest"}
        return ("In the website's red Arm motion panel press " + " or ".join(names[k] for k in keys)
                + " (there is no separate window)")


class WebGrasp(default_hold.Holds, _BrowserGate, gt.Grasp):
    """grasp_tile.Grasp whose gates are answered from the browser."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.prompt_id = None
        self.completed = False
        self.mode = "dry" if self.a.dry_run else "grasp"

    def sequence(self):
        super().sequence()
        self.completed = True


class WebParkArm(_BrowserGate, hu_push.ParkArm):
    """hu_push.ParkArm (2026-12-16) with its torque gate answered from the browser."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.prompt_id = None


class WebGoDefault(default_hold.Holds, _BrowserGate, default_pose.GoDefault):
    """default_pose.GoDefault (2026-12-16) answered from the browser."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.prompt_id = None


class WebAirSweep(default_hold.Holds, _BrowserGate, hu_sweep.AirSweep):
    """hu_sweep.AirSweep (2026-12-16): the fast hu zigzag far above the tiles, left arm, answered from the browser."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.prompt_id = None


class WebHuPush(_BrowserGate, hu_push.HuPush):
    """hu_push.HuPush (2026-12-15) whose gates are answered from the browser. mode 'hu-dry' visits and lines up
    above each slot without lowering; 'hu' pushes. HuPush sets completed itself."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.prompt_id = None


def web_mode(job):
    """What the website calls this run. flip_tile uses `mode` itself (arc or hang)."""
    return getattr(job, "web_mode", None) or job.mode


def jaw_side_obstruction(row):
    """Why the jaws can not go down beside this tile, or "" when nothing was seen there.

    pin_target labels every tile: "Adjacent surface at jaw height" when a depth probe
    11 mm beyond a long side reads at least (top - 7) mm, else "Finger clearance not
    verified" (it never claims verified). The jaws close across the 22 mm side, so the
    two neighbour probes and the 22 mm finger sweep tips decide. Unknown is allowed:
    the descent is contact checked and the operator checks the wrist view first.
    """
    g = row["geometry"]
    z = g["center_mm"][2]
    probes = g.get("neighbor_probes", [])
    if any(p["obstruction"] for p in probes):
        heights = ", ".join("unknown" if p["height_mm"] is None else f"{p['height_mm']:.1f}" for p in probes)
        return (f"something at jaw height beside the tile (depth {heights} mm on the two jaw sides, "
                f"limit {z - 7:.1f} mm)")
    sweep = next((s for s in g.get("finger_sweeps", []) if s["width_mm"] == 22), None)
    if sweep and any(tip["status"] == "obstruction" for tip in sweep["tips"]):
        return "depth sees an obstruction where a jaw tip goes down"
    return ""


def grasp_approved(arm):
    """(ok, reason): the arm's motion.json grasp section, read fresh before every start."""
    try:
        profile = json.loads((gt.WS / MOTION_FILE[arm]).read_text())
    except (OSError, ValueError) as exc:
        return False, f"Cannot read the {arm} arm's motion.json ({exc})"
    if (profile.get("grasp") or {}).get("approved") is not True:
        return False, (f"The {arm} arm's grasp section is not approved in {MOTION_FILE[arm]}. "
                       "Its descent and gripper need it, also for a dry run")
    if (profile.get("multi_joint") or {}).get("approved") is not True:
        return False, f"The {arm} arm's whole-arm motion is not approved"
    return True, ""


def other_arm_processes():
    out = subprocess.run(
        ["pgrep", "-af", BUSY], capture_output=True, text=True
    ).stdout.splitlines()
    me = str(os.getpid())
    return [line for line in out if line.split(" ", 1)[0] != me]


class _DualFactory:
    """Builds and starts the arm runs of the combined hu (scripts/web_dual_hu.py) with the website's run classes."""

    def __init__(self, m):
        self.m, self.co = m, m.co

    def hu(self, arm, slots, down, gate, dry):
        from scripts import dual_hu_plan, hu_fast
        m, s = self.m, self.m.server
        plan = m.hu
        model = m._model(arm)
        other = next(a for a in ARMS if a != arm)
        args = hu_push.args_for(arm, slots, hand=plan.get("slots") or hu_push.ALL_HAND_SLOTS, down=sorted(set(down)),
                                dry_run=dry, auto=True, order=list(slots))
        args.direct = True          # the combined run's one press is the go; halts still hold and ask r or h

        held = m.holds[arm].active
        if held:      # takes the held connection over: torque stays on, and the run ends held at its start pose
            class GatedWebHuPush(dual_hu_plan.GatedPush, hu_fast.FastPush, default_hold.Holds, WebHuPush):
                fast_push = hu_fast.enabled()
                gate_fn = staticmethod(gate) if gate is not None else None
        else:
            class GatedWebHuPush(dual_hu_plan.GatedPush, hu_fast.FastPush, WebHuPush):
                fast_push = hu_fast.enabled()
                gate_fn = staticmethod(gate) if gate is not None else None

        job = GatedWebHuPush(args, model, None, (s.feeds["rgb"], s.feeds[arm]))
        if held:
            job.holder = m.holds[arm]
        # planned with the other arm parked, as the plan was; the coordinator guards it where it really is
        job.avoid = hu_push.OtherArm(model, m._model(other), hu_push.park_raw(m._model(other)))
        job.other_place = "parked or working at the same time (two arm coordinator)"
        job.own_process = True
        job.survey_id = m.survey_id()
        return job

    def held(self, arm):
        """The motors hold this arm (its own motor server stays open): no park turn for it, that would need a second."""
        return self.m.holds[arm].active

    def park(self, arm, to, other_raw=None):
        m, s = self.m, self.m.server
        model = m._model(arm)
        other = next(a for a in ARMS if a != arm)
        args = SimpleNamespace(dry_run=False, grasp=False, arm=arm, to=to, auto=True, direct=True,
                               tile_width=gt.TILE_SHORT_MM, open_raw=None)
        job = WebParkArm(args, model, None, (s.feeds["rgb"], s.feeds[arm]))
        raw = other_raw or m.hu_parked.get(other) or hu_push.park_raw(m._model(other))
        job.avoid = hu_push.OtherArm(model, m._model(other), raw)

        def done(final):
            with m.lock:
                if to == "park":
                    m.hu_parked[arm] = dict(final)
                else:
                    m.hu_parked.pop(arm, None)
                    m.hu_folded.discard(arm)
        job.on_done = done
        return job

    def launch(self, sub, parent):
        self.m._launch_sub(sub, parent)


class WebMotion:
    def __init__(self, server, two_arm=False):
        self.server = server
        self.twin_feedback = getattr(server, "twin_feedback", None)
        self.lock = threading.Lock()
        self.job = None
        self.last_poll = 0.0
        self.heartbeat_stopped = False
        self.message = ""
        self.auto_default = None  # --start-at-default: "waiting" until the first page takes it, then "taken"
        self.closed = threading.Event()
        self.reach = {}          # arm -> {"state": computing|ready|error, ...}, filled once per dashboard
        self.reach_lock = threading.Lock()
        self.hu = {"state": "idle"}   # hu reveal plan (hu_push.plan_report), computed on request
        self.hu_done = set()          # slots earlier hu push runs on this plan laid down (the next arm's order)
        self.hu_restore_ok = True     # the first plan after a start may take hu_done back from HU_PROGRESS
        self.hu_parked = {}           # arm -> joint positions after its completed park (cleared by any other run)
        self.reach_since = {}         # arm -> when its map calculation started (the page's countdown)
        self.hu_folded = set()        # arms left in the hu waiting pose (the guide brings them back at the end)
        self.hu_process = None        # the running hu plan calculation (ended with the dashboard)
        self.reading = False          # an arm is being read for its default position
        self.reviews = dry_reviews.Reviews(Path(STATE).parent / "reviews.json")   # dry runs not answered yet
        self.holds = {a: default_hold.Hold(a) for a in ARMS}     # arms kept at their default position by the motors
        self.turn = None              # scripts/web_turn.py: one press plays a whole turn
        # --two-arm-coordinator (2026-12-17, off by default): every motion command of every run is checked against
        # the other arm by scripts/arm_coordinator.py (scripts/coordinated_client.py), and a stop on one arm stops
        # the other. Turning it on is not a go for any run.
        self.two_arm = bool(two_arm)
        self.co = None
        if self.two_arm:
            self._setup_two_arm()
        threading.Thread(target=self._watchdog, daemon=True).start()
        threading.Thread(target=self._hold_watch, daemon=True).start()

    def start_prefill(self):
        """Called by the dashboard (player_debug) once it is up: graspable maps in the background."""
        threading.Thread(target=self._prefill_reach, daemon=True).start()
        for arm in ARMS:      # the 3D path's arm models now, before any arm moves (load during a run has stopped runs)
            try:
                self._path_model(arm)
            except Exception as exc:
                print(f"Arm path model for {arm} not built: {type(exc).__name__}: {exc}", flush=True)

    # State --------------------------------------------------------------------
    def survey_id(self):
        return self.server.pickup_check.survey["calibration"]

    def _state(self):
        try:
            state = json.loads(STATE.read_text())
        except (OSError, ValueError):
            return {}
        if "survey" in state:  # first version: one flat record, left arm only
            state = {"left": state}
        return state

    def grasp_unlocked(self, arm="left"):
        state = self._state().get(arm) or {}
        return state.get("survey") == self.survey_id() and state.get("dry_run_ok") is True

    def hu_unlocked(self, arm):
        """Hu pushes only after a hu dry run of THAT arm on this survey was confirmed in the browser."""
        state = self._state().get(arm) or {}
        return state.get("hu_survey") == self.survey_id() and state.get("hu_dry_ok") is True

    def _retire_hu(self):
        """Needs self.lock. Before any run replaces a finished hu push run, its tiles go into hu_done and to the disk.
        2026-12-16: the left arm pushed 10 tiles, then 'left arm to default' replaced the run and the website forgot
        them, so every right arm step stayed greyed out."""
        j = self.job
        if j is None or getattr(j, "mode", "") not in ("hu", "hu-both") or not j.finished \
                or getattr(j, "hu_retired", False):
            return
        j.hu_retired = True
        new = set(j.pushed) | set(getattr(j, "empty", ()))
        if new - self.hu_done:
            self.hu_done |= new
            self._save_hu_done()

    def _save_hu_done(self):
        plan, file = self.hu, Path(STATE).parent / HU_PROGRESS
        rec = dict(survey=plan.get("survey"), left=list(plan.get("left") or []), right=list(plan.get("right") or []),
                   done=sorted(self.hu_done), saved=time.strftime("%Y-%m-%d %H:%M:%S"), saved_unix=time.time())
        try:
            file.parent.mkdir(parents=True, exist_ok=True)
            tmp = file.with_suffix(".tmp")
            tmp.write_text(json.dumps(rec, indent=1) + "\n")
            os.replace(tmp, file)
        except OSError:
            pass

    def _restored_hu_done(self, plan):
        """Slots recorded as down by hu runs before the dashboard started, for this survey and this same plan."""
        try:
            rec = json.loads((Path(STATE).parent / HU_PROGRESS).read_text())
        except (OSError, ValueError):
            return set(), None
        if rec.get("survey") != plan.get("survey") or rec.get("left") != list(plan.get("left") or []) \
                or rec.get("right") != list(plan.get("right") or []) \
                or not time.time() - float(rec.get("saved_unix", 0)) < HU_RESTORE_S:
            return set(), None
        return set(rec.get("done") or []) & set(plan.get("left", []) + plan.get("right", [])), rec.get("saved")

    def _keep_review(self):
        """Remember a finished dry run until the operator answers, whatever runs next. Needs self.lock held."""
        j = self.job
        if j is None or getattr(j, "review_kept", False) or getattr(j, "reviewed", False) \
                or web_mode(j) not in dry_reviews.KINDS or not (j.completed and j.finished) or j.torque_on:
            return
        j.review_kept = True
        sel = getattr(j, "selected", None) or {}
        lay = sel.get("layout") or {}
        tile = " ".join(v for v in (lay.get("slot"), {"upper": "top", "lower": "bottom"}.get(lay.get("layer"))) if v)
        try:
            self.reviews.keep(j.arm, web_mode(j), self.survey_id(), j.out, tile or None,
                              None if j.offset_mm is None else round(float(j.offset_mm), 1))
        except OSError as exc:     # still answerable while this dashboard runs
            print(f"Could not save the open dry run question: {exc}", flush=True)

    def _review_picture(self, body):
        if set(body) != {"action", "run"}:
            raise ValueError("Expected run")
        with self.lock:
            e = self.reviews.find(body["run"], self.survey_id())     # only a run this server kept, never a free path
        if e is None:
            raise ValueError("No open question for that run")
        img = dry_reviews.picture(e["run"], self._model(e["arm"]))
        return dict(run=e["run"], picture=None if img is None else motion_guide.jpeg(img))

    def flip_unlocked(self):
        """Flips without a question at every step only after the operator saw one succeed on this camera survey."""
        state = self._state().get(web_flip.ARM_NAME) or {}
        return state.get("flip_survey") == self.survey_id() and state.get("flip_ok") is True

    def wrist_view(self):
        """JPEG of the running (or last) job's wrist camera with what the detection code sees, or None."""
        with self.lock:
            j = self.job
        if j is None or getattr(j, "wrist", None) is None:
            return None
        frame, _ = j.wrist.get()
        if frame is None:
            return None
        ok, buf = cv2.imencode(".jpg", gt.wrist_annotate(j, frame), [cv2.IMWRITE_JPEG_QUALITY, 75])
        return buf.tobytes() if ok else None

    def status(self, heartbeat=True):
        if heartbeat:
            # on arrival, before the lock: status() reads files under it, and a poll that waits for a slow disk still
            # shows that the page is there
            self.last_poll = time.monotonic()
        with self.lock:
            if heartbeat:
                self.heartbeat_stopped = False
            j = self.job
            self._keep_review()
            out = dict(
                enabled=True,
                reviews=self.reviews.pending(self.survey_id()),
                arm=None if j is None else j.arm,
                grasp_unlocked=self.grasp_unlocked(),  # left, kept for older pages
                grasp_unlocked_by_arm={a: self.grasp_unlocked(a) for a in ARMS},
                flip_unlocked=self.flip_unlocked(),
                hu_unlocked_by_arm={a: self.hu_unlocked(a) for a in ARMS},
                hu_plan={k: v for k, v in self.hu.items() if k != "reach"},
                hu_parked={a: a in self.hu_parked for a in ARMS},
                default_saved={a: self._default_time(a) for a in ARMS},
                holding={a: h.view() for a, h in self.holds.items()},
                message=self.message,
                heartbeat_s=HEARTBEAT_S,
                job=None,
                two_arm=self._two_arm_view(),
                auto_default=self.auto_default,
            )
            try:        # its bookkeeping must never stop the status poll: a stale heartbeat stops running arms
                from scripts import web_take
                out["take"] = web_take.view(self)
            except Exception as exc:
                out["take"] = None
                print(f"Take a tile state unavailable: {type(exc).__name__}: {exc}", flush=True)
            try:
                from scripts import web_turn
                out["turn"] = web_turn.view(self)
            except Exception as exc:
                out["turn"] = None
                print(f"Full turn state unavailable: {type(exc).__name__}: {exc}", flush=True)
            try:        # drawing help only: it must never stop the status poll
                out["paths"] = self._paths_view(j)
            except Exception as exc:
                out["paths"] = []
                print(f"Arm paths unavailable: {type(exc).__name__}: {exc}", flush=True)
            if j is not None:
                out["job"] = dict(
                    arm=j.arm,
                    mode=web_mode(j),
                    status=j.status,
                    prompt=j.prompt,
                    prompt_id=j.prompt_id if j.prompt else None,
                    prompt_keys=list(j.prompt_keys) if j.prompt else [],
                    torque_on=bool(j.torque_on),
                    finished=bool(j.finished),
                    completed=bool(j.completed),
                    temps={k: int(v) for k, v in (j.temps or {}).items()},
                    offset_mm=None if j.offset_mm is None else round(float(j.offset_mm), 1),
                    run=str(j.out),
                    review_pending=bool(
                        web_mode(j) in dry_reviews.KINDS and j.completed and j.finished and not j.torque_on
                        and not getattr(j, "reviewed", False)
                    ),
                )
                if getattr(j, "progress", None) is not None:
                    out["job"]["progress"] = j.progress.view(j.finished)
                if j.mode in ("hu", "hu-dry", "hu-both", "hu-both-dry"):
                    out["job"].update(slots=list(j.slots), pushed=list(j.pushed), skipped=dict(j.skipped),
                                      empty=list(getattr(j, "empty", ())))
            return out

    # Commands -----------------------------------------------------------------
    def command(self, body):
        if not isinstance(body, dict) or not isinstance(body.get("action"), str):
            raise ValueError("Expected an action")
        action = body["action"]
        turn = self.turn
        if turn is not None and turn.active and action in TURN_BLOCKS:
            raise ValueError("A full turn is running. Press Stop, or End the turn, first")
        if action.startswith("turn_"):
            from scripts import web_turn
            return web_turn.command(self, body)
        if action in ("next_plan", "next_start", "next_note"):
            from scripts import next_action
            return next_action.command(self, body)
        if action == "stop":
            if turn is not None:
                turn.stop()
            with self.lock:
                j = self.job
            if j is not None and not j.finished:
                j.request_stop()
                j.say("STOP pressed in the browser")
            return self.status(heartbeat=False)
        if action == "key":
            return self._key(body)
        if action == "start":
            return self._start(body)
        if action == "review":
            return self._review(body)
        if action == "review_picture":
            return self._review_picture(body)
        if action == "locate":
            return self._locate(body)
        if action == "map":
            return self._map(body)
        if action == "hu_plan":
            return self._hu_plan(body)
        if action == "hu_start":
            return self._hu_start(body)
        if action == "hu_air":
            return self._hu_air(body)
        if action == "hu_park":
            return self._hu_park(body)
        if action == "hu_both_start":
            return self._hu_both_start(body)
        if action == "hu_both_review":
            return self._hu_both_review(body)
        if action == "hu_guide":
            return self._hu_guide(body)
        if action == "plan":
            return self._plan(body)
        if action == "ready":
            return self._ready(body)
        if action == "save_default":
            return self._save_default(body)
        if action == "go_default":
            return self._go_default(body)
        if action == "go_default_both":
            return self._both_to(body, "default")
        if action == "fold_both":
            return self._both_to(body, "fold")
        if action == "auto_default":       # the first page after the start takes it, every other page is told no
            if set(body) != {"action"}:
                raise ValueError("Expected only an action")
            with self.lock:
                go, self.auto_default = self.auto_default == "waiting", "taken" if self.auto_default else None
            return dict(go=go)
        if action == "fold":
            return self._fold(body)
        if action == "hu_fold":
            return self._hu_fold(body)
        if action == "flip_plan":
            return self._flip_plan(body)
        if action == "flip_start":
            return self._flip_start(body)
        if action.startswith("take_"):
            from scripts import web_take
            return web_take.command(self, body)
        raise ValueError("Unknown action")

    def _key(self, body):
        if set(body) != {"action", "key", "prompt_id"} or body["key"] not in ("c", "r", "h"):
            raise ValueError("Expected key and prompt_id")
        with self.lock:
            j = self.job
            if (
                j is None
                or not j.prompt
                or not body["prompt_id"]
                or body["prompt_id"] != j.prompt_id
                or body["key"] not in j.prompt_keys
            ):
                raise ValueError("That prompt is no longer open")
            j.log({"browser_key": body["key"], "prompt_id": body["prompt_id"]})
            if body["key"] == "h" and self.co is not None and self.co.stopped is not None:
                # after a stop, Return to start position is the operator's new go for that arm; its return moves
                # are still checked against the other arm where it really is
                self.co.clear_stop()
            j.keys.put(body["key"])
        return self.status(heartbeat=False)

    def _review(self, body):
        if set(body) != {"action", "run", "centred"} or type(body["centred"]) is not bool:
            raise ValueError("Expected run and centred")
        with self.lock:
            self._keep_review()
            survey, run, ok = self.survey_id(), body["run"], body["centred"]
            e = self.reviews.find(run, survey)
            if e is None:
                raise ValueError("No completed dry run to review")
            arm, kind = e["arm"], e["kind"]
            if ok:
                state = self._state()
                now = time.strftime("%Y-%m-%d %H:%M:%S")
                state[arm] = dict(state.get(arm) or {}, **{
                    "dry": dict(survey=survey, dry_run_ok=True, run=run, time=now),
                    "hu-dry": dict(hu_survey=survey, hu_dry_ok=True, hu_run=run, hu_time=now),
                    "flip": dict(flip_survey=survey, flip_ok=True, flip_run=run, flip_time=now)}[kind])
                STATE.parent.mkdir(parents=True, exist_ok=True)
                STATE.write_text(json.dumps(state, indent=1) + "\n")
            elif kind == "flip":
                state = self._state()
                state[arm] = dict(state.get(arm) or {}, flip_ok=False)
                STATE.write_text(json.dumps(state, indent=1) + "\n")
            self.reviews.drop(arm, kind)
            j = self.job
            if j is not None and str(j.out) == run:
                j.reviewed = True
                j.log({"operator_review": {"centred": ok}})
            else:                       # an earlier run: its folder still gets the answer
                try:
                    (Path(run) / "operator_review.json").write_text(json.dumps(
                        dict(kind=kind, ok=ok, time=time.strftime("%Y-%m-%d %H:%M:%S"))) + "\n")
                except OSError:
                    pass
            self.message = {
                ("dry", True): f"Dry run confirmed. The {arm} arm can pick now.",
                ("dry", False): f"Not centred. Picking stays locked for the {arm} arm. Check its wrist camera and base.",
                ("hu-dry", True): f"Hu dry run confirmed. Hu pushes unlocked for the {arm} arm.",
                ("hu-dry", False): "Hu dry run not confirmed. Hu pushes stay locked. Check the wrist view and the plan.",
                ("flip", True): "Flip confirmed. The next flips run without asking at every step.",
                ("flip", False): "Flip not confirmed. The next flip asks at every step again.",
            }[kind, ok]
        return self.status(heartbeat=False)

    def _start(self, body, place=None, place_yaw=None):
        """place: the full turn's own destination, place(row, model) -> [x, y] mm or ValueError, instead of a drop pixel."""
        need = {"action", "mode", "ack", "arm"}
        keys = set(body) - need
        if not need <= set(body) or body["ack"] is not True or not (
            {"target"} <= keys <= {"target", "drop", "auto"}
            or {"pin", "layer"} <= keys <= {"pin", "layer", "slot", "drop", "auto", "direct"}
        ):
            raise ValueError("Expected arm, target (or pin and layer), mode and acknowledged blocks")
        mode, arm = body["mode"], body["arm"]
        drop, auto = body.get("drop"), body.get("auto", False)
        if type(auto) is not bool or (auto and mode != "grasp"):
            raise ValueError("Running without pauses is only for grasp mode")
        direct = body.get("direct", False)
        if type(direct) is not bool or (direct and mode == "grasp" and not auto):
            raise ValueError("Pick now is only for a grasp without pauses")
        if drop is not None and not (
            isinstance(drop, list) and len(drop) == 2
            and all(type(v) is int and 0 <= v < lim for v, lim in zip(drop, (1280, 720)))
        ):
            raise ValueError("Destination must be an RGB pixel")
        if drop is not None and mode != "grasp":
            raise ValueError("A destination is only used in grasp mode. Clear it for the dry run")
        if arm not in ARMS:
            raise ValueError("Arm must be left or right")
        if mode not in ("dry", "grasp"):
            raise ValueError("Mode must be dry or grasp")
        if mode == "grasp" and not self.grasp_unlocked(arm):
            raise ValueError(f"Grasp is locked until a {arm} arm dry run on this survey is confirmed")
        if direct:
            state = self._readiness(arm)
            if not state["ready"]:
                raise ValueError("Not ready to pick: " + "; ".join(
                    f"{c['name']}: {c['text']}" for c in state["checks"] if c["state"] in ("wait", "bad")))
        s = self._free_arm(arm)
        model = self._model(arm)
        if "pin" in body:
            row = self._layout_row(body)
            self._reach_check(row, model)
            blocks = ["Layout target: ArUco pose and nominal base, refined by the wrist camera"]
        else:
            row = self._fresh_target(body["target"])
            blocks = gt.pickup_candidate(row, s.pickup_check.survey, arm)["blocks"]
        place_mm = place(row, model) if place else None if drop is None else self._check_destination(drop, row, model)
        args = SimpleNamespace(
            dry_run=mode == "dry", grasp=mode == "grasp", open_raw=OPEN_RAW[arm],
            tile_width=gt.TILE_SHORT_MM, grip_torque=15.0, grip_squeeze=15,
            auto=auto, direct=direct, selected=row, arm=arm, place_mm=place_mm,
            place_yaw_deg=place_yaw if place_mm is not None else None,   # grasp_tile.plan_place turns the wrist for it
        )
        view = gt.TableView(s.pickup_check.s.path, z_mm=row["geometry"]["center_mm"][2])
        job = WebGrasp(args, model, view, (s.feeds["rgb"], s.feeds[arm]))
        other = next(a for a in ARMS if a != arm)
        with self.lock:
            other_raw = self.hu_parked.get(other)
        # 2026-12-16 evening: the straight way to the tile and back (no hover_test detour) must miss the other arm
        job.avoid = hu_push.OtherArm(model, self._model(other), other_raw or default_pose.get(other))
        job.survey_id = self.survey_id()   # part of the calibration identity remembered corrections are keyed by
        job.progress = motion_guide.Progress(motion_guide.steps_for(mode, arm, place_mm is not None))
        job.log({"web_start": dict(arm=arm, mode=mode, target=row["target_id"], auto=auto, direct=direct,
                                   drop_px=drop, place_mm=place_mm, place_yaw_deg=args.place_yaw_deg,
                                   layout=row.get("layout"), acknowledged_blocks=blocks,
                                   base_m=model.base.tolist())})
        with self.lock:
            self._retire_hu()
            self.job = job
            self.message = ""
            self.heartbeat_stopped = False
            self.hu_parked.pop(arm, None)
        self._launch_job(job)
        return self.status(heartbeat=False)

    def _other_processes(self):
        held = {h.pid() for h in self.holds.values()}      # our own motor servers, waiting at a default position
        processes = [p for p in other_arm_processes() if p.split(" ", 1)[0] not in held]
        return self.twin_feedback.busy(processes) if self.twin_feedback else processes

    def _read_exclusively(self, arm, read):
        if self.twin_feedback is None:
            return read(arm)
        with self.twin_feedback.arms[arm].separate_read():
            return read(arm)

    def _launch_job(self, job):
        if self.two_arm:
            self._coordinate_launch(job)
        if self.twin_feedback is not None:
            job.twin_feed = self.twin_feedback.arms[job.arm]
        # every run needs this with live arm feedback (2026-12-17: it was set for the holding runs only, and a
        # push stopped with "no attribute 'twin_ready'" before torque)
        job.twin_ready = lambda: (not self.closed.is_set() and self.job is job
                                  and not job.stop_requested
                                  and time.monotonic() - self.last_poll <= HEARTBEAT_S)
        if isinstance(job, default_hold.Holds):
            job.holder = self.holds[job.arm]
        job.start()

    # Two arm coordination (--two-arm-coordinator, 2026-12-17) ------------------------------------------------------
    def _setup_two_arm(self):
        """Coordinator with both arms' models; every motor client this process builds asks it. Fails the dashboard
        start rather than running unchecked."""
        from scripts import coordinated_client as cc
        models = {a: self._model(a) for a in ARMS}
        self.co = cc.new_coordinator(models)
        cc.install(gt, self.co, lambda a: self.co.models[a])
        self.co.on_stop.append(self._stop_both)
        print("Two arm coordinator ON: every motion command is checked against the other arm, a stop on one arm "
              "stops the other. This is not a go for any run.", flush=True)

    def _still_raw(self, arm):
        """Where an arm without a run stands: parked, held at its default position by the motors, else folded at
        rest (torque off, an arm can stand nowhere else; it folds before torque goes off). Assuming its stretched
        out default position here refused moves near an arm that was really folded away."""
        with self.lock:
            raw = self.hu_parked.get(arm)
        if raw is None and self.holds[arm].active:
            raw = self.holds[arm].goal
        return raw or hu_push.rest_raw(arm)

    def _coordinate_launch(self, job):
        """Before a run starts with the coordinator on. Refuses (and ends the unstarted run) when the run would
        not go through it."""
        from scripts import coordinated_client as cc
        if not cc.installed(gt) or self.co is None or getattr(job, "client", None) is not None:
            job.finished = True
            job.status = "Refused: two arm coordination is on but this run would not use it"
            raise ValueError("Two arm coordination is on but this run would not go through it. Restart the dashboard")
        co, other = self.co, next(a for a in ARMS if a != job.arm)
        if co.state.get(other) != "active":          # no run on the other arm: it stands where it was left
            raw = self._still_raw(other)
            if co.last_q.get(other) is None and raw is not None:
                co.hold_pose(other, co.models[other].q(raw))
            if co.last_q.get(other) is None:
                job.finished = True
                job.status = f"Refused: the {other} arm's position is unknown"
                raise ValueError(f"Two arm coordination: the {other} arm's position is unknown. Save its default "
                                 "position or park it first")
            co.idle(other)
            if co.stopped is not None:
                co.clear_stop()                       # no other run: the operator has seen the stop
        co.activate(job.arm)

    def _stop_both(self, arm, reason):
        """Coordinator callback: the arm `arm` stopped, so every run on the other arm stops and holds too."""
        with self.lock:
            jobs = [j for j in (self.job,) if j is not None and j.arm != arm and not j.finished]
        for j in jobs:
            j.request_stop()
            try:
                j.say(f"The {arm} arm stopped ({str(reason)[:120]}). This arm stopped too and holds where it is.")
            except Exception:
                pass

    def _two_arm_view(self):
        """Needs self.lock (status)."""
        if self.co is None:
            return dict(on=False)
        co = self.co
        both = self.hu.get("both") if self.hu.get("state") == "ready" else None
        # Only shown on the page, so without the coordinator's lock: status() holds self.lock here, and waiting for a
        # path check made the heartbeat look lost and stopped a hu (real run 20261217-204114).
        stopped, events = co.stopped, co.events[-8:]
        return dict(on=True, state=dict(co.state), stopped=None if stopped is None else
                    dict(arm=stopped[0], reason=str(stopped[1])[:200]),
                    events=[dict(e) for e in events],
                    plan=None if both is None else dict(error=both.get("error"), orders=both.get("orders"),
                                                        door=both.get("door")),
                    both_unlocked=self._both_unlocked(), review=self.both_review)

    # Hu with both arms (scripts/web_dual_hu.py, 2026-12-17) ---------------------------------------------------------
    both_review = None        # {"run": folder} of a completed combined dry run waiting for the operator's answer

    def _both_unlocked(self):
        state = self._state().get("both") or {}
        return state.get("hu_both_survey") == self.survey_id() and state.get("hu_both_dry_ok") is True

    def _hu_both_start(self, body, claim=None):
        """Both arms at once: mode hu-both-dry (above the slots only, optional) or hu-both. Only with
        --two-arm-coordinator. The one press (with the page's countdown) is the go. 2026-12-17 operator: "can we not
        do dry run everytime? can we just test directly?": hu-both does not wait for a both arms dry run.
        2026-12-17 operator: "1 button to directly run hu movement. i dont think we need to do planning everytime
        since the positions of the tiles are fixed": the press means the full hand is set up again (tiles pushed by
        earlier runs are forgotten), and the plan comes from the disk cache (worked out again only after a limit,
        calibration or pose change, at the dashboard start). While it is being worked out the press is refused: a
        run never starts later by itself (each run needs its own go).
        2026-12-19 operator: "when we start hu, do we need to start from torgue off? and can the left and right arm move
        in parallel to the starting position of hu directly": with no door in the plan, arms the motors hold at their
        default positions start from there (their runs take the held connections over and end held there again), so
        nothing folds first. claim: dict(orders) of HuBot's claim tiles (web_turn.ClaimShow), the same run in its
        mode claim-both: the hu's record of pushed tiles stays as it is."""
        if set(body) != {"action", "mode", "ack", "direct"} or body["ack"] is not True or body["direct"] is not True:
            raise ValueError("Expected mode, acknowledged and direct")
        mode = body["mode"]
        if mode not in ("hu-both-dry", "hu-both"):
            raise ValueError("Mode must be hu-both-dry or hu-both")
        if not self.two_arm or self.co is None:
            raise ValueError("Hu with both arms needs the dashboard started with --two-arm-coordinator")
        with self.lock:
            plan = dict(self.hu)
            if self.job is not None and (not self.job.finished or self.job.torque_on):
                raise ValueError("A run is still active")
            self._retire_hu()
            if self.reading:
                raise ValueError("An arm is being read for its default position. Try again in a few seconds")
            if time.monotonic() - self.last_poll > 1.0:
                raise ValueError("Browser heartbeat is stale")
            parked = dict(self.hu_parked)
        if plan.get("state") in (None, "idle", "computing"):
            raise ValueError("The hu plan is still being worked out (only after a change). Press again when the "
                             "button turns on")
        if plan.get("state") != "ready" or plan.get("survey") != self.survey_id():
            raise ValueError("The hu plan is not ready: " + (plan.get("error") or "press Plan hu reveal"))
        both = plan.get("both") or {}
        if both.get("error") or not both.get("orders"):
            raise ValueError("No plan for both arms: " + (both.get("error") or "plan again with the coordinator on"))
        door = both.get("door")
        if claim is not None:
            if door:
                raise ValueError("The hu plan needs the right arm moved away first, so the claim is not for both arms")
            share = {a: set(both["orders"][a]) for a in ARMS}
            if any(k not in share[a] for a in ARMS for k in claim["orders"][a]):
                raise ValueError("A claim tile is not in that arm's share of the hu plan")
            both = dict(orders={a: [k for k in both["orders"][a] if k in claim["orders"][a]] for a in ARMS}, door=None,
                        door_block=[])
        if door:
            self._not_held("left")    # the door plan starts the left from its rest pan
        if "left" in parked:
            raise ValueError("Turn the left arm back first (it starts from its rest pan)")
        want = hu_push.park_raw(self._model("right"))
        if door:
            # 2026-12-17 13:27: the run's own park turned only the right arm's base and kept its real fold (lift 936,
            # elbow 3139). The plan assumes hu_push.park_raw (lift 839, elbow 2666); with the real fold the left arm
            # would have touched it above H03 (the coordinator refused at 12 mm). So the whole right arm must be in
            # the planned waiting pose first ("Move right arm away", hu_fold), as recorded when that move completed.
            wait = parked.get("right")
            off = None if wait is None else {j: abs(int(wait[j]) - int(want[j])) for j in gt.ARM}
            if off is None or max(off.values()) > HU_WAIT_TOL_RAW:
                worst = "" if off is None else " (it was parked with %s %d off)" % max(off.items(), key=lambda kv: kv[1])
                raise ValueError("Move the right arm away first: press 'Move right arm away' in the hu guide. The whole "
                                 "right arm must fold to the waiting pose the plan was made for" + worst)
        s = self.server
        if getattr(s, "feedback", None) is not None:
            raise ValueError("Restart the dashboard without --joint-feedback. It reads the same serial bus")
        busy = self._other_processes()
        if busy:
            raise ValueError("Another arm process is running: " + " | ".join(busy)[:300])
        for a in ARMS:
            if a not in s.feeds or "rgb" not in s.feeds:
                raise ValueError(f"Need the overhead RGB and the {a} wrist camera")
            ok, why = grasp_approved(a)
            if not ok:
                raise ValueError(why)
        hold = self.holds["right"]
        held_right = hold.active
        if door:
            # 2026-12-17: torque off the right arm sinks from its waiting pose to elbow 3139 (operator saw it), the
            # fold the left arm would hit. So "Move right arm away" keeps its motors on (self.holds), and the right arm
            # is read through that held connection now: it starts only if it is still in the waiting pose, and the
            # coordinator gets this reading. The right arm's own run takes the same connection over.
            if not hold.active:
                raise ValueError("The motors must hold the right arm in its waiting pose (it sinks with torque off): "
                                 "press 'Move right arm away' again")
            try:
                now = hold.positions()
            except Exception as exc:
                raise ValueError(f"The held right arm could not be read: {exc}") from exc
            off = {j: abs(int(now[j]) - int(want[j])) for j in gt.ARM}
            if max(off.values()) > HU_WAIT_TOL_RAW:
                j, d = max(off.items(), key=lambda kv: kv[1])
                raise ValueError(f"The right arm is no longer in its waiting pose: {j} is {d} counts off (it reads "
                                 f"{int(now[j])}, the plan needs {int(want[j])}). Not started")
        elif held_right:
            # one arm at each end, held at its default position: the coordinator gets the held arm's reading
            try:
                now = hold.positions()
            except Exception as exc:
                raise ValueError(f"The held right arm could not be read: {exc}") from exc
        else:
            # where the right arm really rests (torque off), for the coordinator while the left starts
            from scripts.check_rest_pose import read_arm
            with self.lock:
                if self.reading or (self.job is not None and (not self.job.finished or self.job.torque_on)):
                    raise ValueError("An arm is already being read or is running")
                self.reading = True
            try:
                try:
                    now = self._read_exclusively("right", read_arm)
                except RuntimeError as exc:
                    raise ValueError(f"The right arm could not be read: {exc}") from exc
            finally:
                with self.lock:
                    self.reading = False
        now = {j: int(now[j]) for j in gt.ARM}
        if door:
            with self.lock:
                self.hu_parked["right"] = dict(now)
        self.co.hold_pose("right", self.co.models["right"].q(now))
        if self.holds["left"].active:     # held at its default position: the coordinator gets where it really is
            try:
                lq = self.holds["left"].positions()
            except Exception as exc:
                raise ValueError(f"The held left arm could not be read: {exc}") from exc
            self.co.hold_pose("left", self.co.models["left"].q({j: int(lq[j]) for j in gt.ARM}))
        from scripts import web_dual_hu
        job = web_dual_hu.WebDualHu(_DualFactory(self), plan, both, mode == "hu-both-dry", "right" in parked,
                                    kind="hu" if claim is None else "claim")
        job.survey_id = self.survey_id()
        with self.lock:
            if self.job is not None and (not self.job.finished or self.job.torque_on) \
                    or (door and not hold.active) or (not door and hold.active != held_right):
                raise ValueError("Another run started meanwhile (or the right arm's hold changed). Not started")
            self._retire_hu()
            if self.hu_done and claim is None:  # the press means the full hand is set up again (operator 2026-12-17)
                self.hu_done = set()
                self._save_hu_done()
            self.job = job
            self.message = ""
            self.heartbeat_stopped = False
            self.both_review = None
        if self.co.stopped is not None:
            self.co.clear_stop()          # no run is active: the operator has seen the earlier stop
        job.start()
        return self.status(heartbeat=False)

    def _hu_both_review(self, body):
        if set(body) != {"action", "run", "ok"} or type(body["ok"]) is not bool:
            raise ValueError("Expected run and ok")
        with self.lock:
            if self.both_review is None or self.both_review.get("run") != body["run"]:
                raise ValueError("No completed both arms dry run to answer")
            if body["ok"]:
                state = self._state()
                state["both"] = dict(hu_both_survey=self.survey_id(), hu_both_dry_ok=True, hu_both_run=body["run"],
                                     hu_both_time=time.strftime("%Y-%m-%d %H:%M:%S"))
                STATE.parent.mkdir(parents=True, exist_ok=True)
                STATE.write_text(json.dumps(state, indent=1) + "\n")
            try:
                (Path(body["run"]) / "operator_review.json").write_text(json.dumps(
                    dict(kind="hu-both-dry", ok=body["ok"], time=time.strftime("%Y-%m-%d %H:%M:%S"))) + "\n")
            except OSError:
                pass
            self.both_review = None
            self.message = ("Both arms dry run confirmed. Hu with both arms unlocked." if body["ok"] else
                            "Both arms dry run not confirmed. Hu with both arms stays locked.")
        return self.status(heartbeat=False)

    def _launch_sub(self, sub, parent):
        """Start one arm's run inside the combined run: as _launch_job, but its control session is the combined
        run's (the website's one run)."""
        if self.two_arm:
            self._coordinate_launch(sub)
        if self.twin_feedback is not None:
            sub.twin_feed = self.twin_feedback.arms[sub.arm]
        sub.twin_ready = lambda: (not self.closed.is_set() and self.job is parent and not parent.stop_requested
                                  and not sub.stop_requested and time.monotonic() - self.last_poll <= HEARTBEAT_S)
        sub.start()

    def _both_finished(self, job):
        """Watchdog (self.lock held): a completed combined dry run waits for the operator's answer."""
        if getattr(job, "mode", "") == "hu-both-dry" and job.finished and job.completed \
                and not getattr(job, "review_kept", False):
            job.review_kept = True
            self.both_review = dict(run=str(job.out), time=time.strftime("%H:%M:%S"))

    def _not_held(self, arm):
        if self.holds[arm].active:
            raise ValueError(f"The motors hold the {arm} arm. Press Fold and torque off for it first")

    def _free_arm(self, arm, read_only=False, unattended=False):
        """The server, when this arm may start a run now. ValueError with the reason otherwise."""
        with self.lock:
            if self.job is not None and (not self.job.finished or self.job.torque_on):
                raise ValueError("A run is still active")
            if self.reading:
                raise ValueError("The arms are being read. Try again in a few seconds")
            if time.monotonic() - self.last_poll > 1.0 and not unattended:
                raise ValueError("Browser heartbeat is stale")
        s = self.server
        if getattr(s, "feedback", None) is not None:
            raise ValueError("Restart the dashboard without --joint-feedback. It reads the same serial bus")
        busy = self._other_processes()
        if busy:
            raise ValueError("Another arm process is running: " + " | ".join(busy)[:300])
        if read_only:
            return s
        if arm not in s.feeds or "rgb" not in s.feeds:
            raise ValueError(f"Need the overhead RGB and the {arm} wrist camera")
        ok, why = grasp_approved(arm)
        if not ok:
            raise ValueError(why)
        return s

    # Guide: readiness, plan picture, default position (2026-12-16) ---------------------
    def _readiness(self, arm):
        with self.reach_lock:
            reach = dict(self.reach.get(arm) or {})
            since = self.reach_since.get(arm)
        return motion_guide.readiness(self.server, arm, reach, self.grasp_unlocked(arm), since)

    def _ready(self, body):
        if set(body) != {"action", "arm"} or body["arm"] not in ARMS:
            raise ValueError("Expected arm")
        return self._readiness(body["arm"])

    @staticmethod
    def _default_time(arm):
        try:
            return None if default_pose.get(arm) is None else default_pose.load()[arm]["time"]
        except (OSError, ValueError, KeyError):
            return None

    def _plan(self, body):
        """Picture of one pick before it starts: the jaw path over the table, its height, steps and times."""
        need = {"action", "arm", "pin", "layer", "mode"}
        if not need <= set(body) <= need | {"slot", "drop"} or body["arm"] not in ARMS \
                or body["mode"] not in ("dry", "grasp"):
            raise ValueError("Expected arm, pin, layer and mode")
        arm, drop, dry = body["arm"], body.get("drop"), body["mode"] == "dry"
        if drop is not None and not (isinstance(drop, list) and len(drop) == 2 and all(type(v) is int for v in drop)
                                     and 0 <= drop[0] < 1280 and 0 <= drop[1] < 720):
            raise ValueError("Destination must be an RGB pixel")
        row, model = self._layout_row(body), self._model(arm)
        self._reach_check(row, model)
        place = None if drop is None or dry else self._check_destination(drop, row, model)
        hover = json.loads((gt.WS / gt.POSES_BY_ARM[arm]).read_text())["hover_test"]["raw"]
        path = motion_guide.pick_path(model, row, default_pose.get(arm), hover, place, dry)
        frames = self.server.feeds["rgb"].recent()
        if not frames:
            raise ValueError("No RGB frame")
        pts = motion_guide.trace(model, path)
        top, side = motion_guide.draw_pick(frames[-1][0], self.server.pickup_check.s, model, row, path, place, trace_mm=pts)
        steps = motion_guide.steps_for(body["mode"], arm, place is not None)
        return dict(slot=row["layout"]["slot"], layer=body["layer"], arm=arm, mode=body["mode"],
                    preview=dict(path_mm=[p.round(2).tolist() for _, p in pts],
                                 target_mm=list(row["geometry"]["center_mm"]),
                                 map_file=str(model.map_path),
                                 survey=self.server.pickup_check.s.version, arm=arm,
                                 stamp_ns=round(frames[-1][1] * 1e9)),
                    steps=[dict(label=s["label"], seconds=s["seconds"]) for s in steps],
                    total_s=sum(s["seconds"] for s in steps), stack=(row["layout"].get("stack") or {}).get("reason"),
                    picture=motion_guide.jpeg(top), side=motion_guide.jpeg(side, 90))

    def _save_default(self, body):
        """Where the arm stands now becomes its default position. Reads with torque off, moves nothing."""
        if set(body) != {"action", "arm"} or body["arm"] not in ARMS:
            raise ValueError("Expected arm")
        arm = body["arm"]
        self._not_held(arm)
        self._free_arm(arm, read_only=True)
        with self.lock:
            if self.reading or (self.job is not None and (not self.job.finished or self.job.torque_on)):
                raise ValueError("An arm is already being read or is running")
            self.reading = True
        try:
            try:
                self._read_exclusively(arm, default_pose.save)
            except RuntimeError as exc:
                raise ValueError(f"The {arm} arm could not be read: {exc}") from exc
        finally:
            with self.lock:
                self.reading = False
        with self.lock:
            self.message = f"Saved: this is now the {arm} arm's default position."
        return self.status(heartbeat=False)

    def _go_default(self, body):
        if set(body) != {"action", "arm", "ack"} or body["ack"] is not True or body["arm"] not in ARMS:
            raise ValueError("Expected arm and acknowledged")
        arm = body["arm"]
        goal = default_pose.get(arm)
        if goal is None:
            raise ValueError(f"No default position saved for the {arm} arm. Put it there and press Save first")
        return self._drive_to(arm, goal, "default position", hold=True)

    def _both_to(self, body, to):
        """Both arms at the same time to their saved default positions (to "default", held there; 2026-12-18 operator:
        "can both arms to saved position to be running together in parallel?") or to their folded positions, then
        torque off (to "fold"; "add both arm return torgue button that also run together"), with
        scripts/web_dual_hu.WebDualDefault. Only with the coordinator: each arm's own check sees the other arm standing
        at its goal, only the coordinator checks the two moving paths against each other. Without it the page moves
        one arm after the other."""
        if set(body) != {"action", "ack"} or body["ack"] is not True:
            raise ValueError("Expected acknowledged")
        if not self.two_arm or self.co is None:
            raise ValueError("Both arms at once needs the dashboard started with --two-arm-coordinator")
        hold = to == "default"
        if hold:
            goals = {a: default_pose.get(a) for a in ARMS}
            missing = [a for a in ARMS if goals[a] is None]
            if missing:
                raise ValueError(f"No default position saved for the {' and the '.join(missing)} arm. Put it there "
                                 "and press Save first")
        else:
            goals = {a: default_hold.folded(a) for a in ARMS}
        place = "default position" if hold else "folded position"
        s = None
        for arm in ARMS:
            s = self._free_arm(arm)
        subs = []
        for arm in ARMS:
            model, other = self._model(arm), next(a for a in ARMS if a != arm)
            args = SimpleNamespace(dry_run=False, grasp=False, arm=arm, auto=True, direct=True, default_raw=goals[arm],
                                   place_name=place, hold_there=hold, tile_width=gt.TILE_SHORT_MM, open_raw=None)
            job = WebGoDefault(args, model, None, (s.feeds["rgb"], s.feeds[arm]))
            job.avoid = hu_push.OtherArm(model, self._model(other), goals[other])
            job.ends_released, job.unattended = not hold, False
            job.holder = self.holds[arm]          # _launch_sub does not set it: takes a held arm over
            job.progress = motion_guide.Progress(motion_guide.steps_for("default", arm))
            job.log({"web_start": dict(arm=arm, mode="default", goal=goals[arm], place=place, hold=hold, both=True)})
            subs.append(job)
        from scripts import web_dual_hu
        parent = web_dual_hu.WebDualDefault(_DualFactory(self), subs, "default-both" if hold else "fold-both")
        with self.lock:
            if self.job is not None and (not self.job.finished or self.job.torque_on):
                raise ValueError("Another run started meanwhile. Not started")
            self._retire_hu()
            self.job = parent
            self.message = ""
            self.heartbeat_stopped = False
            for arm in ARMS:
                self.hu_folded.discard(arm)
                self.hu_parked.pop(arm, None)
        if self.co.stopped is not None:
            self.co.clear_stop()          # no run is active: the operator has seen the earlier stop
        parent.start()
        return self.status(heartbeat=False)

    def _fold(self, body):
        if set(body) != {"action", "arm", "ack"} or body["ack"] is not True or body["arm"] not in ARMS:
            raise ValueError("Expected arm and acknowledged")
        return self._drive_to(body["arm"], default_hold.folded(body["arm"]), "folded position")

    def _hold_watch(self):
        """Fold a held arm when it gets warm or the page has been closed for 2 minutes, like the 55 C return."""
        while not self.closed.wait(default_hold.POLL_S):
            for arm, hold in self.holds.items():
                try:
                    why = hold.due(self.last_poll)
                except Exception as exc:         # the motor server is gone: it lets go 15 s after a disconnect
                    if hold.active:
                        hold.client = None
                        with self.lock:
                            self.message = f"LOST THE {arm.upper()} ARM'S MOTOR SERVER ({exc}). Support the arm"
                    continue
                with self.lock:
                    job = self.job
                    busy = job is not None and (not job.finished or job.torque_on)
                if why is not None and busy and getattr(job, "mode", "") in ("hu-both", "hu-both-dry") \
                        and not job.finished and not job.stop_requested:
                    # 2026-12-17: the right arm is held in its waiting pose while the left arm works: the combined
                    # run stops (both arms hold), then this fold follows once nothing runs
                    hold.error = f"{why}: the run with both arms stops"
                    job.stop_reason = f"the held {arm} arm: {why}"
                    job.request_stop()
                    print(f"{arm} arm held: {why}. Stopping the run with both arms", flush=True)
                    continue
                if why is None or busy or time.monotonic() < hold.next_try:
                    continue
                hold.next_try = time.monotonic() + default_hold.RETRY_S
                try:
                    self._drive_to(arm, default_hold.folded(arm), "folded position", unattended=True, why=why)
                except Exception as exc:
                    hold.error = f"cannot fold by itself ({why}): {exc}. Support the arm"
                    print(f"{arm} arm {hold.error}", flush=True)

    def _hu_fold(self, body):
        """The whole arm to the pose the hu plan assumes for it (hu_push.park_raw). Parking with the base alone keeps
        the fold the arm rested in, and with the right arm's real one (elbow 3138, planned 2666) the left arm can
        not reach H01 to H05 past it (2026-12-16)."""
        if set(body) != {"action", "arm", "ack"} or body["ack"] is not True or body["arm"] not in ARMS:
            raise ValueError("Expected arm and acknowledged")
        arm = body["arm"]
        raw = hu_push.park_raw(self._model(arm))

        def done(final):
            with self.lock:
                self.hu_parked[arm] = dict(final)
                self.hu_folded.add(arm)
        # 2026-12-17 operator: the right arm sank there with torque off ("build the torque hold"). With the
        # coordinator on, the motors keep it there (default_hold: no time limit while the page is open, folds at
        # 50 C or 2 minutes after the page closed, and a run with both arms stops first)
        return self._drive_to(arm, raw, "waiting position for the hu", done, hold=self.two_arm)

    # Flip a loose tile with the left arm (2026-12-16) ------------------------------------
    def _flip_choice(self, pin, only=None):
        """(row, choice, around) for the clicked loose tile. ValueError with the reason."""
        arm = web_flip.ARM_NAME
        row = self._layout_row(dict(pin=pin, layer="lower"))
        if row["layout"]["slot"]:
            raise layout_target.LayerRefusal(f"{row['layout']['slot']} is a wall tile", row["layout"]["slot"], "lower", pin)
        from scripts.physical_session import synchronized
        pair = synchronized(self.server.feeds, ("rgb", "depth"), {})
        image, _ = pair.get("rgb", (None, 0))
        depth, t = pair.get("depth", (None, 0))
        if image is None or depth is None or not 0 <= time.monotonic() - t < 0.5:
            raise ValueError("No fresh depth picture to check the space around the tile")
        model, other = self._model(arm), next(a for a in ARMS if a != arm)
        g = row["geometry"]
        with self.lock:
            other_raw = self.hu_parked.get(other)
        around = web_flip.Around(
            web_flip.look(self.server.pickup_check, image, depth, np.asarray(g["center_mm"][:2], float),
                          keep=web_flip.hand_shadow(self.server.pickup_check)),
            web_flip.Gripper(model, web_flip.flip_module().st.OPEN_RAW),
            hu_push.OtherArm(model, self._model(other), other_raw or default_pose.get(other)))
        hover = json.loads((gt.WS / gt.POSES_BY_ARM[arm]).read_text())["hover_test"]["raw"]
        choice = web_flip.choose(model, around, g["center_mm"], g["yaw_deg"], hover, only)
        return row, choice, around, model, image

    def _flip_wall_tile(self, exc):
        """A wall tile can not be flipped in the wall. Name a free place, so the page can offer pick first, then flip."""
        out = dict(wall=exc.slot, layer=exc.top_layer, pin=exc.top_pixel, drop=None,
                   error=f"{exc.slot} is a wall tile. Pick it to a free place first, then flip it there")
        try:
            row = self._layout_row(dict(pin=exc.top_pixel, layer=exc.top_layer, slot=exc.slot))
            model = self._model(web_flip.ARM_NAME)
            self._reach_check(row, model)
            from scripts.physical_session import synchronized
            pair = synchronized(self.server.feeds, ("rgb", "depth"), {})
            h = web_flip.look(self.server.pickup_check, pair["rgb"][0], pair["depth"][0])
            for spot in web_flip.spots(h, row["geometry"]["center_mm"], limit=12, margin=24.0):
                px = self.server.pickup_check.s.project([[*spot, 0.0]])[0].round().astype(int).tolist()
                try:
                    self._check_destination(px, row, model)
                    out["drop"] = px
                    break
                except ValueError:
                    continue
            else:
                out["error"] += ". No free place in reach was found, clear some space on the left side"
        except (ValueError, KeyError, TypeError) as why:
            out["error"] = f"{exc.slot} is a wall tile and the left arm cannot take it out: {why}"
        return out

    @staticmethod
    def _flip_pin(pin):
        if not (isinstance(pin, list) and len(pin) == 2
                and all(type(v) is int and 0 <= v < lim for v, lim in zip(pin, (1280, 720)))):
            raise ValueError("Tile must be an RGB pixel")
        return pin

    def _flip_plan(self, body):
        """Can the left arm flip this tile, and where? Calculation only."""
        if set(body) != {"action", "pin"}:
            raise ValueError("Expected pin")
        try:
            row, choice, _, _, image = self._flip_choice(self._flip_pin(body["pin"]))
        except layout_target.LayerRefusal as exc:
            return self._flip_wall_tile(exc)
        steps = motion_guide.steps_for("flip", web_flip.ARM_NAME, choice["spot"] is not None)
        return dict(pin=row["pin"], why=choice["why"], tile_mm=row["geometry"]["center_mm"][:2],
                    spot=None if choice["spot"] is None else (choice["spot"] * 1000).round().astype(int).tolist(),
                    steps=[dict(label=s["label"], seconds=s["seconds"]) for s in steps],
                    total_s=sum(s["seconds"] for s in steps),
                    picture=motion_guide.jpeg(motion_guide.draw_flip(image, self.server.pickup_check.s, choice)))

    def _flip_start(self, body, only=None, auto=None):
        """only: the full turn's fixed flip spot (mm). There is no plan picture then, so nothing shown to compare.
        auto: None follows flip_unlocked() (the Flip tab). web_turn passes True: a turn's flip never waits for presses
        (operator 2026-12-19), its result is checked by the overhead camera instead."""
        if set(body) != {"action", "pin", "spot", "balls", "pause", "ack"} or body["ack"] is not True \
                or type(body["pause"]) is not bool:
            raise ValueError("Expected pin, spot, balls, pause and acknowledged")
        if body["balls"] is not True:
            raise ValueError("The flip needs the 4 mm balls on both left jaw tips. Fit them and tick the box")
        arm = web_flip.ARM_NAME                  # held at its default position is fine: the flip takes it over
        if not self.grasp_unlocked(arm):
            raise ValueError("Flip is locked until a left arm dry run on this camera survey is confirmed")
        pin = self._flip_pin(body["pin"])
        s = self._free_arm(arm)
        with self.lock:
            if self.reading:
                raise ValueError("The arms are being read. Try again in a few seconds")
            self.reading = True          # planning takes seconds: no second start meanwhile
        try:
            try:
                row, choice, around, model, _ = self._flip_choice(pin) if only is None else self._flip_choice(pin, only)
            except layout_target.LayerRefusal as exc:
                raise ValueError(f"{exc.slot} is a wall tile. Pick it to a free place first") from exc
            shown, now = body["spot"], None if choice["spot"] is None else choice["spot"] * 1000
            if only is None and (shown is None) != (now is None) or (only is None and now is not None and np.abs(np.subtract(shown, now)).max() > 2):
                raise ValueError("The table changed since the picture. Look at the new plan and press again")
            turn = auto is True and only is not None         # web_turn's full turn (see the docstring)
            auto = (self.flip_unlocked() if auto is None else bool(auto)) and not body["pause"]
            job = web_flip.flip_class(_BrowserGate)(web_flip.args_for(auto), model, None, (s.feeds["rgb"], s.feeds[arm]),
                                                    choice, around)
            job.never_ask = turn and auto
            job.survey_id = self.survey_id()
            job.progress = motion_guide.Progress(motion_guide.steps_for("flip", arm, now is not None))
            job.log({"web_start": dict(arm=arm, mode="flip", pin=pin, auto=auto, balls=True, why=choice["why"],
                                       spot_mm=None if now is None else now.tolist(), base_m=model.base.tolist())})
            with self.lock:
                if time.monotonic() - self.last_poll > 1.0:
                    raise ValueError("Browser heartbeat is stale")
                self._retire_hu()
                self.job = job
                self.message = ""
                self.heartbeat_stopped = False
                self.hu_parked.pop(arm, None)
                self.hu_folded.discard(arm)
        finally:
            with self.lock:
                self.reading = False
        self._launch_job(job)
        return self.status(heartbeat=False)

    def _drive_to(self, arm, goal, name, done=None, hold=False, unattended=False, why=None):
        """hold: the motors stay on there. Every other goal is a folded pose where the arm stays by itself."""
        s = self._free_arm(arm, unattended=unattended)
        model, other = self._model(arm), next(a for a in ARMS if a != arm)
        with self.lock:
            other_raw = self.hu_parked.get(other)
        args = SimpleNamespace(dry_run=False, grasp=False, arm=arm, auto=True, direct=True, default_raw=goal, place_name=name, hold_there=hold,
                               tile_width=gt.TILE_SHORT_MM, open_raw=None)
        job = WebGoDefault(args, model, None, (s.feeds["rgb"], s.feeds[arm]))
        job.avoid = hu_push.OtherArm(model, self._model(other), other_raw or default_pose.get(other))
        job.on_done = done
        job.ends_released, job.unattended = not hold, unattended
        job.progress = motion_guide.Progress(motion_guide.steps_for("default", arm))
        job.log({"web_start": dict(arm=arm, mode="default", goal=goal, place=name, hold=hold, why=why)})
        with self.lock:
            self._retire_hu()
            self.job = job
            self.hu_folded.discard(arm)
            self.message = ""
            self.heartbeat_stopped = False
            self.hu_parked.pop(arm, None)
        self._launch_job(job)
        return self.status(heartbeat=False)

    def _hu_air(self, body):
        """Air sweep of the fast hu with the left arm. No tile is touched, and it unlocks nothing."""
        if set(body) != {"action", "ack"} or body["ack"] is not True:
            raise ValueError("Expected acknowledged")
        arm, other = "left", "right"
        s = self._free_arm(arm)
        from scripts.check_rest_pose import read_arm
        args = SimpleNamespace(dry_run=True, grasp=False, arm=arm, auto=True, direct=True, tile_width=gt.TILE_SHORT_MM,
                               open_raw=None, other_model=self._model(other), read_other=lambda: self.holds[other].positions() if self.holds[other].active
                               else self._read_exclusively(other, read_arm))
        job = WebAirSweep(args, self._model(arm), None, (s.feeds["rgb"], s.feeds[arm]))
        job.log({"web_start": dict(arm=arm, mode="hu-air")})
        with self.lock:
            self._retire_hu()
            self.job = job
            self.message = ""
            self.heartbeat_stopped = False
            self.hu_parked.pop(arm, None)
        self._launch_job(job)
        return self.status(heartbeat=False)

    def _hu_guide(self, body):
        """The hu in order with one step marked as next, and a picture of which tile goes where."""
        if set(body) != {"action"}:
            raise ValueError("Expected no other fields")
        with self.lock:
            plan, parked, done = dict(self.hu), {a: a in self.hu_parked for a in ARMS}, set(self.hu_done)
            folded = self.hu_folded | set(self.hu_parked)
            j = self.job
            now = None
            if j is not None and getattr(j, "mode", "") == "hu":
                done |= set(j.pushed) | set(getattr(j, "empty", ()))     # empty: no tile stood there
                if not j.finished:
                    now = next((k for k in motion_guide.hu_order(plan, j.arm)
                                if k not in done and k not in j.skipped), None)
        out = dict(state=plan.get("state"), error=plan.get("error"), helper=plan.get("helper") or [],
                   message=plan.get("message") or "", since_s=None if "since" not in plan else
                   round(time.monotonic() - plan["since"]), typical_s=motion_guide.HU_PLAN_S,
                   steps=motion_guide.hu_guide(plan, parked, {a: self.hu_unlocked(a) for a in ARMS}, done, folded,
                                               {a for a in ARMS if default_pose.get(a) is not None}))
        if plan.get("state") == "ready":
            frames = self.server.feeds["rgb"].recent()
            if frames:
                out["picture"] = motion_guide.jpeg(motion_guide.draw_hu(
                    frames[-1][0], self.server.pickup_check.s, plan, done, now))
        return out

    # Hu reveal (2026-12-15) ------------------------------------------------------
    def _hu_plan(self, body):
        """Work out which hand slots each arm can push (arm models only, about 100 s, then from the disk cache)."""
        if set(body) - {"action", "slots"}:
            raise ValueError("Expected action and optional slots")
        # Every printed hand cell by default: a cell no arm reaches is named to the operator, never dropped.
        slots = body.get("slots") or list(hu_push.ALL_HAND_SLOTS)
        if not isinstance(slots, list) or not all(isinstance(k, str) and k in hu_push.ALL_HAND_SLOTS for k in slots):
            raise ValueError("Slots must be hand slots H01 to H17")
        with self.lock:
            if self.hu.get("state") == "computing":
                return self.status(heartbeat=False)
            self.hu = {"state": "computing", "slots": slots, "since": time.monotonic()}
            self.hu_done = set()
            restore, self.hu_restore_ok = self.hu_restore_ok, False
            if not restore:            # planned again on purpose: start over
                try:
                    (Path(STATE).parent / HU_PROGRESS).unlink()
                except OSError:
                    pass

        def work():
            try:
                models, file = {a: self._model(a) for a in ARMS}, Path(STATE).parent / "hu_plan_cache.json"
                key = hu_offline_plan.key([slots, *(self._reach_key(a, models[a]) for a in ARMS),
                                           *((gt.WS / gt.POSES_BY_ARM[a]).read_text() for a in ARMS)]
                                          + (["both"] if self.two_arm else []))
                plan = hu_offline_plan.cached(file, key)
                if plan is None:
                    t0 = time.monotonic()
                    plan = hu_offline_plan.run(slots, {a: models[a].base.tolist() for a in ARMS},
                                               lambda p: setattr(self, "hu_process", p), both=self.two_arm)
                    hu_offline_plan.store(file, key, plan, time.monotonic() - t0)
                result = dict(plan, state="ready", survey=self.survey_id(), slots=slots, time=time.strftime("%H:%M:%S"))
            except Exception as exc:   # shown in the panel
                result = dict(state="error", error=f"{type(exc).__name__}: {exc}")
            done, saved = self._restored_hu_done(result) if restore and result.get("state") == "ready" else (set(), None)
            if done:
                result["message"] = ((result.get("message") or "") + f" Already down from the runs before the "
                                     f"dashboard restarted ({saved}): {' '.join(sorted(done))}. If the hand was set up "
                                     "again, press Plan hu reveal again to start over.").strip()
            with self.lock:
                self.hu = result
                self.hu_done |= done

        threading.Thread(target=work, daemon=True).start()
        return self.status(heartbeat=False)

    def _hu_start(self, body):
        if set(body) - {"direct"} != {"action", "arm", "mode", "ack"} or body["ack"] is not True \
                or type(body.get("direct", False)) is not bool:
            raise ValueError("Expected arm, mode and acknowledged")
        arm, mode = body["arm"], body["mode"]
        if arm not in ARMS:
            raise ValueError("Arm must be left or right")
        if mode not in ("hu-dry", "hu"):
            raise ValueError("Mode must be hu-dry or hu")
        self._not_held(arm)
        if mode == "hu" and not self.hu_unlocked(arm):
            raise ValueError(f"Hu pushes are locked until a {arm} arm hu dry run on this survey is confirmed")
        with self.lock:
            plan = dict(self.hu)
            if self.job is not None and (not self.job.finished or self.job.torque_on):
                raise ValueError("A run is still active")
            self._retire_hu()
            if self.reading:
                raise ValueError("An arm is being read for its default position. Try again in a few seconds")
            if time.monotonic() - self.last_poll > 1.0:
                raise ValueError("Browser heartbeat is stale")
        if plan.get("state") != "ready" or plan.get("survey") != self.survey_id():
            raise ValueError("Plan the hu reveal first (Plan hu reveal)")
        slots = plan.get(arm) or []
        if not slots:
            raise ValueError(f"The plan gives the {arm} arm no slots")
        other = next(a for a in ARMS if a != arm)
        first = plan.get("first", "left")
        with self.lock:
            other_raw = self.hu_parked.get(other)
            done = set(self.hu_done)
        if mode == "hu" and arm != first and not set(plan.get(first) or []) <= done:
            raise ValueError(f"The {first} arm pushes first: its tiles must be down before the {arm} arm's pushes "
                             "plan the way they were checked")
        if other_raw is None:
            raise ValueError(f"Park the {other} arm first (Park). The plan assumes it is turned away from the hand")
        s = self.server
        if getattr(s, "feedback", None) is not None:
            raise ValueError("Restart the dashboard without --joint-feedback. It reads the same serial bus")
        busy = self._other_processes()
        if busy:
            raise ValueError("Another arm process is running: " + " | ".join(busy)[:300])
        if arm not in s.feeds or "rgb" not in s.feeds:
            raise ValueError(f"Need the overhead RGB and the {arm} wrist camera")
        ok, why = grasp_approved(arm)   # the hu uses the grasp section's descent speed and contact check
        if not ok:
            raise ValueError(why)
        model = self._model(arm)
        args = hu_push.args_for(arm, slots, hand=plan.get("slots") or hu_push.ALL_HAND_SLOTS,
                                # the confirm text asks the operator to turn the helper slots before the start
                                # a dry run of the second arm assumes the first arm's share is already down
                                down=sorted(done | set(plan.get("helper") or [])
                                            | (set(plan.get(first) or []) if mode == "hu-dry" and arm != first
                                               else set())), dry_run=mode == "hu-dry",
                                order=[k for k, _ in (plan.get("order") or {}).get(arm, [])] or None)
        args.direct = body.get("direct", False)      # the page's one press (with its countdown) is the go
        # 2026-12-17 operator: "go for whole hu push". With the one press, the push of every tile follows without a
        # Continue each (grasp_tile.Grasp.gate auto: only after torque on, SPACE still stops, every Halt still holds
        # the arm and waits for r or h). Without it (an old page), every tile still asks.
        args.auto = args.direct
        job = WebHuPush(args, model, None, (s.feeds["rgb"], s.feeds[arm]))
        job.status = "Checking every push with the arm model. Torque goes on after this, in about 35 s"
        job.avoid = hu_push.OtherArm(model, self._model(other), other_raw)   # the other arm where it was parked
        job.other_place = "parked (base turned away), torque off"
        job.own_process = True      # in this process the cameras and YOLO slow every push plan about 15 times
        job.survey_id = self.survey_id()
        job.log({"web_start": dict(arm=arm, mode=mode, slots=slots, plan_time=plan.get("time"),
                                   helper=plan.get("helper"), marginal=plan.get("marginal"),
                                   base_m=model.base.tolist())})
        with self.lock:
            self._retire_hu()
            self.job = job
            self.message = ""
            self.heartbeat_stopped = False
            self.hu_parked.pop(arm, None)     # this arm leaves its park pose
        self._launch_job(job)
        return self.status(heartbeat=False)

    def _hu_park(self, body):
        """Turn the selected folded arm's base away from the hand (to 'park') or back ('rest'), torque off after."""
        if set(body) - {"direct"} != {"action", "arm", "to", "ack"} or body["ack"] is not True \
                or type(body.get("direct", False)) is not bool:
            raise ValueError("Expected arm, to and acknowledged")
        arm, to = body["arm"], body["to"]
        if arm not in ARMS:
            raise ValueError("Arm must be left or right")
        if to not in ("park", "rest"):
            raise ValueError("To must be park or rest")
        self._not_held(arm)
        with self.lock:
            if self.job is not None and (not self.job.finished or self.job.torque_on):
                raise ValueError("A run is still active")
            if self.reading:
                raise ValueError("An arm is being read for its default position. Try again in a few seconds")
            if time.monotonic() - self.last_poll > 1.0:
                raise ValueError("Browser heartbeat is stale")
            other = next(a for a in ARMS if a != arm)
            other_raw = self.hu_parked.get(other)
        s = self.server
        if getattr(s, "feedback", None) is not None:
            raise ValueError("Restart the dashboard without --joint-feedback. It reads the same serial bus")
        busy = self._other_processes()
        if busy:
            raise ValueError("Another arm process is running: " + " | ".join(busy)[:300])
        if arm not in s.feeds or "rgb" not in s.feeds:
            raise ValueError(f"Need the overhead RGB and the {arm} wrist camera")
        ok, why = grasp_approved(arm)
        if not ok:
            raise ValueError(why)
        model = self._model(arm)
        args = SimpleNamespace(dry_run=False, grasp=False, arm=arm, to=to, auto=False,
                               direct=body.get("direct", False), tile_width=gt.TILE_SHORT_MM,
                               open_raw=None)
        job = WebParkArm(args, model, None, (s.feeds["rgb"], s.feeds[arm]))
        job.avoid = hu_push.OtherArm(model, self._model(other), other_raw)   # parked pose, else its rest

        def done(raw):
            with self.lock:
                if to == "park":
                    self.hu_parked[arm] = dict(raw)
                    self.message = f"{arm.capitalize()} arm parked."
                else:
                    self.hu_folded.discard(arm)
                    self.message = f"{arm.capitalize()} arm back at its rest pan."
        job.on_done = done
        job.log({"web_start": dict(arm=arm, mode=job.mode, other_parked=other_raw is not None)})
        with self.lock:
            self._retire_hu()
            self.job = job
            self.message = ""
            self.heartbeat_stopped = False
            self.hu_parked.pop(arm, None)
        self._launch_job(job)
        return self.status(heartbeat=False)

    def _model(self, arm):
        model = gt.RealArmModel(arm=arm)
        if model.calibration_file:
            return model   # a calibrated set: its fitted base belongs with its zeros and camera mount
        base = self.server.pickup_check.survey["arms"][arm]["nominal_table_from_base"]
        model.base = np.asarray(base, float)[:3, 3] / 1000  # replace, never add the old correction
        return model

    def _paths_view(self, j):
        """The jaw tip paths of the last PATH_RUNS runs in table mm, for the 3D table twin: every motion goal as it was
        sent to the arm (grasp_tile.note_goal), worked out with the dashboard's own arm model. leg: how many of the
        last points belong to the motion going now. Needs self.lock."""
        paths = self.__dict__.setdefault("_paths", {})
        if j is not None and j.arm in ARMS and getattr(j, "sent_total", 0):
            key = str(j.out)
            rec = paths.get(key)
            if rec is None:
                rec = paths[key] = dict(run=key, arm=j.arm, mode=web_mode(j), mm=[], n=0, leg=0)
                for old in list(paths)[:-PATH_RUNS]:
                    del paths[old]
            sent, total = list(getattr(j, "sent_goals", ())), j.sent_total
            new = sent[len(sent) - min(total - rec["n"], len(sent)):] if total > rec["n"] else []
            model = self._path_model(j.arm) if new else None
            if model is not None:
                rec["mm"] += [np.round(model.tip(model.q(g)) * 1000, 1).tolist() for g in new]
                del rec["mm"][:-gt.SENT_KEEP]
                rec.update(n=total, leg=min(getattr(j, "sent_leg", 1), len(rec["mm"])), map_file=str(model.map_path))
        survey = self.server.pickup_check.s.version if getattr(self.server, "pickup_check", None) else None
        return [dict(run=r["run"], arm=r["arm"], mode=r["mode"], path_mm=r["mm"], leg=r["leg"],
                     map_file=r.get("map_file"), survey=survey,
                     active=j is not None and r["run"] == str(j.out) and not j.finished)
                for r in paths.values() if r["mm"]]

    def _path_model(self, arm):
        """An arm model for the 3D path only, apart from the runs' own models, so drawing never waits on a plan. None
        while it is being built in the background (the status poll never waits for it): the points come a poll later."""
        models = self.__dict__.setdefault("_path_models", {})
        key = (arm, self.survey_id())
        if key not in models:
            models[key] = None

            def build():
                try:
                    models[key] = self._model(arm)
                except Exception as exc:
                    print(f"Arm path model for {arm}: {type(exc).__name__}: {exc}", flush=True)
            threading.Thread(target=build, daemon=True).start()
        return models[key]

    def _layout_row(self, body):
        pin, layer = body["pin"], body["layer"]
        if not (isinstance(pin, list) and len(pin) == 2
                and all(type(v) is int and 0 <= v < lim for v, lim in zip(pin, (1280, 720)))):
            raise ValueError("Tile must be an RGB pixel")
        if layer not in layout_target.LAYERS:
            raise ValueError("Layer must be upper or lower")
        slot = body.get("slot")     # optional: a map slot button names its slot
        if slot is not None and slot not in layout_target.WALL:
            raise ValueError("Slot must be a wall slot W01 to W40")
        from scripts.physical_session import synchronized
        pair = synchronized(self.server.feeds, ("rgb", "depth"), {})
        image, t_rgb = pair.get("rgb", (None, 0))
        depth, t_depth = pair.get("depth", (None, 0))
        if image is None or not 0 <= time.monotonic() - t_rgb < 0.5:
            raise ValueError("No fresh RGB frame")
        if depth is not None and not 0 <= time.monotonic() - t_depth < 0.5:
            depth = None  # depth is only a coarse interlock; without it the layer is the operator's
        try:
            return layout_target.locate(self.server.pickup_check, image, depth, pin, layer, slot=slot)
        except ValueError as exc:
            self._log_refusal(str(exc), dict(pin=pin, layer=layer, slot=slot))
            raise

    def _reach_check(self, row, model):
        """Refuse before torque when the arm can not reach the target at its hover, low and grip heights."""
        x, y, z = row["geometry"]["center_mm"]
        lim = model.limits()[4]
        roll = (lim[0] + lim[1]) / 2
        seed = np.r_[0.0, 0.0, 0.5, 1.0, roll]
        where = row["layout"]["slot"] or "this tile"
        for lean, above in gt.HOVER_TRIES:  # grasp_tile lowers the hover the same way
            q, err, tilt = model.ik(np.array([x / 1000, y / 1000, z / 1000 + above]), roll, seed)
            if err <= 0.004 and tilt <= lean:
                break
        else:
            raise ValueError(f"The {model.arm} arm cannot reach {where} at hover height "
                             f"({'IK error' if err > 0.004 else f'fingers {tilt:.0f} deg from vertical, limit {gt.LEAN_MAX_DEG}'})")
        seed = q
        for name, dz in (("low", gt.DRY_ABOVE), ("grip", -0.007)):
            q, err, tilt = model.ik(np.array([x / 1000, y / 1000, z / 1000 + dz]), roll, seed)
            if err > 0.004 or tilt > gt.LEAN_MAX_DEG:
                raise ValueError(f"The {model.arm} arm cannot reach {where} at {name} height "
                                 f"({'IK error' if err > 0.004 else f'fingers {tilt:.0f} deg from vertical, limit {gt.LEAN_MAX_DEG}'})")
            seed = q
        yaw = row["geometry"]["yaw_deg"]
        if yaw is not None:
            axes = [yaw + 90] if row["layout"]["grip_mm"] == 30.0 else [yaw, yaw + 90]
            resid = min(model.roll_for_yaw(q, a)[1] for a in axes)
            if resid > gt.ROLL_RESID_MAX_DEG:
                raise ValueError(f"The {model.arm} wrist cannot turn to this tile's angle ({resid:.0f} deg short)")

    def _locate(self, body):
        # slot is optional: a map slot button names its slot (2026-12-16); _layout_row checks it
        if not {"action", "arm", "pin", "layer"} <= set(body) <= {"action", "arm", "pin", "layer", "slot"} \
                or body["arm"] not in ARMS:
            raise ValueError("Expected arm, pin and layer")
        try:
            row = self._layout_row(body)
        except layout_target.LayerRefusal as exc:
            # 2026-12-16: tell the page what is really on the slot, so it can switch the layer
            out = self.status(heartbeat=False)
            out["located"] = dict(error=str(exc), layout=dict(slot=exc.slot, top_layer=exc.top_layer,
                                                              top_pixel=exc.top_pixel))
            return out
        reach = ""
        try:
            self._reach_check(row, self._model(body["arm"]))
        except ValueError as exc:
            reach = str(exc)
        out = self.status(heartbeat=False)
        out["located"] = dict(row, reach_problem=reach)
        return out

    # Graspable map ---------------------------------------------------------------
    def _prefill_reach(self):
        """2026-12-15: work the maps out at startup (from the disk cache when the arm model is unchanged), so
        the panel does not wait 20 to 35 s. Calculation only; never talks to an arm."""
        for arm in ARMS:
            with self.reach_lock:
                if arm in self.reach:
                    continue
                self.reach[arm] = dict(state="computing")
            self._compute_reach(arm)
        if not self.closed.is_set() and self.hu.get("state") == "idle":
            self._hu_plan(dict(action="hu_plan"))     # so the Hu tab is ready when it is needed

    def _reach_key(self, arm, model):
        """Fingerprint of everything the map depends on: model base, limits, joint map (tip at probe poses),
        the IK answer at a probe target, the start check constants, the layout and the other bases."""
        import hashlib
        lim = model.limits()
        probes = [np.r_[a, b, c, d, (lim[4, 0] + lim[4, 1]) / 2] for a, b, c, d in
                  ((0.0, 0.0, 0.5, 1.0), (0.3, 0.4, 0.2, 0.8), (-0.3, 0.6, -0.2, 1.2))]
        q, err, tilt = model.ik(np.array([-0.05, -0.15 if arm == "right" else 0.15, 0.06]), probes[0][4], probes[0])
        parts = dict(v=REACH_CACHE_VERSION, arm=arm, base=np.round(model.base, 5).tolist(),
                     lim=np.round(lim, 5).tolist(), tips=[np.round(model.tip(p), 5).tolist() for p in probes],
                     ik=[np.round(q, 4).tolist(), round(float(err), 5), round(float(tilt), 2)],
                     hover=list(gt.HOVER_CHOICES), lean=gt.LEAN_MAX_DEG, dry=gt.DRY_ABOVE, roll=gt.ROLL_RESID_MAX_DEG, grid=FREE_GRID_MM,
                     keep=BASE_KEEPOUT_MM, wall=sorted((k, np.round(xy, 2).tolist(), yaw) for k, (xy, yaw) in layout_target.WALL.items()),
                     layers=layout_target.LAYERS, tile=layout_target.TILE_MM,
                     bases=sorted(np.round(np.asarray(a["nominal_table_from_base"], float)[:3, 3], 3).tolist()
                                  for a in self.server.pickup_check.survey["arms"].values()))
        return hashlib.sha256(json.dumps(parts, sort_keys=True, default=float).encode()).hexdigest()

    def _compute_reach(self, arm):
        self.reach_since[arm] = time.monotonic()
        self._compute_reach_now(arm)

    def _compute_reach_now(self, arm):
        """Which wall slots (both layers) and which free tile spots the arm passes the start check for."""
        cache = Path(STATE).parent / f"reach_cache_{arm}.json"
        key = None
        try:
            model = self._model(arm)
            key = self._reach_key(arm, model)
            try:
                c = json.loads(cache.read_text())
                if c.get("key") == key:
                    result = dict(state="ready", slots={tuple(k.split("|")): v for k, v in c["slots"].items()},
                                  free=c["free"], cached=True)
                    with self.reach_lock:
                        self.reach[arm] = result
                    return
            except (OSError, ValueError, KeyError):
                pass
            slots = {}
            for k, (xy, yaw) in layout_target.WALL.items():
                for layer, z in layout_target.LAYERS.items():
                    row = {"geometry": {"center_mm": [*xy, z], "yaw_deg": yaw},
                           "layout": {"slot": k, "grip_mm": 30.0}}
                    try:
                        self._reach_check(row, model)
                        slots[(k, layer)] = ""
                    except ValueError as exc:
                        slots[(k, layer)] = str(exc)
            wall = [c for c, _ in layout_target.WALL.values()]
            bases = [np.asarray(a["nominal_table_from_base"], float)[:2, 3]
                     for a in self.server.pickup_check.survey["arms"].values()]
            free = []
            for x in range(-240, 241, FREE_GRID_MM):
                for y in range(-240, 241, FREE_GRID_MM):
                    if min(np.linalg.norm(c - [x, y]) for c in wall) < 25:
                        continue  # on the wall: those are slots
                    if min(np.linalg.norm(b - [x, y]) for b in bases) < BASE_KEEPOUT_MM:
                        continue  # under the arm bases and their covers
                    row = {"geometry": {"center_mm": [x, y, layout_target.TILE_MM], "yaw_deg": None},
                           "layout": {"slot": None, "grip_mm": None}}
                    try:
                        self._reach_check(row, model)
                        free.append([x, y])
                    except ValueError:
                        pass
            result = dict(state="ready", slots=slots, free=free)
            try:
                cache.write_text(json.dumps(dict(key=key, arm=arm, slots={"|".join(k): v for k, v in slots.items()},
                                                 free=free, time=time.strftime("%Y-%m-%d %H:%M:%S"))))
            except OSError:
                pass   # a full disk only costs the next startup the calculation
        except Exception as exc:  # noqa: BLE001  shown in the page, never fatal for the dashboard
            result = dict(state="error", error=f"{type(exc).__name__}: {exc}")
        with self.reach_lock:
            self.reach[arm] = result

    def _map(self, body):
        if set(body) != {"action", "arm", "layer"} or body["arm"] not in ARMS \
                or body["layer"] not in layout_target.LAYERS:
            raise ValueError("Expected arm and layer")
        arm, layer = body["arm"], body["layer"]
        with self.reach_lock:
            r = self.reach.get(arm)
            if r is None or r["state"] == "error":     # never computed, or a failed try: (re)start it
                self.reach[arm] = r = dict(state="computing")
                threading.Thread(target=self._compute_reach, args=(arm,), daemon=True).start()
        if r["state"] != "ready":
            return dict(state=r["state"], error=r.get("error"))
        import base64

        import cv2
        from scripts.physical_session import synchronized
        check = self.server.pickup_check
        pair = synchronized(self.server.feeds, ("rgb", "depth"), {})
        image, t_rgb = pair.get("rgb", (None, 0))
        depth, t_depth = pair.get("depth", (None, 0))
        if image is None:
            raise ValueError("No RGB frame")
        if depth is not None and not 0 <= time.monotonic() - t_depth < 1.0:
            depth = None
        z = layout_target.LAYERS[layer]
        try:   # 2026-12-16: one stack height answer per frame for every wall slot
            stack = overhead_perception.estimate(check, image, depth) if hasattr(check, "R") else {}
        except Exception as exc:  # noqa: BLE001  the map falls back to the old depth check
            stack = {k: dict(height=None, reason=f"{k} unsure: stack height failed ({exc})")
                     for k in layout_target.WALL}
        out, shade, rows = image.copy(), image.copy(), []
        for k, (xy, yaw) in layout_target.WALL.items():
            why = r["slots"][(k, layer)]
            a = np.deg2rad(yaw)
            along, across = np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)])
            corners = [[*(xy + i * 14 * along + j * 10 * across), z] for i, j in ((1, 1), (1, -1), (-1, -1), (-1, 1))]
            poly = check.s.project(corners).round().astype(np.int32)
            centre = check.s.project([[*xy, z]])[0].round().astype(int).tolist()
            if why:
                state, colour = "out of reach", (60, 60, 220)
                cv2.polylines(out, [poly], True, colour, 1)
            else:
                try:
                    now, _, _note = layout_target.slot_interlock(check, depth, k, layer, stack.get(k))
                except ValueError:
                    now = ""
                state, colour = ("graspable", (60, 220, 60)) if not now else ("not available now", (0, 200, 255))
                cv2.fillPoly(shade, [poly], colour)
                cv2.polylines(out, [poly], True, colour, 2)
                why = now
            cv2.putText(out, k, (centre[0] - 10, centre[1] - 9), 0, 0.33, colour, 1, cv2.LINE_AA)
            st = stack.get(k) or {}
            rows.append(dict(slot=k, state=state, reason=why, pixel=centre, height=st.get("height"),
                             top_layer=st.get("top_layer"), stack=st.get("reason")))
        if layer == "lower":
            for x, y in r["free"]:
                p = check.s.project([[x, y, z]])[0].round().astype(int)
                cv2.circle(out, tuple(p), 3, (255, 200, 60), -1)
        out = cv2.addWeighted(shade, 0.35, out, 0.65, 0)
        ok, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if not ok:
            raise ValueError("Could not draw the map")
        return dict(state="ready", arm=arm, layer=layer, slots=rows, free_spots=len(r["free"]),
                    depth=depth is not None, jpeg=base64.b64encode(buf).decode("ascii"))

    def _check_destination(self, drop, row, model):
        """Table x, y (mm) for the clicked destination, refused unless empty, on the table and reachable."""
        check = self.server.pickup_check
        dest = np.asarray(check.s.plane([drop], 0)[0], float)
        src = np.asarray(row["geometry"]["center_mm"], float)
        if max(abs(dest[:2])) > 250 or np.linalg.norm(dest[:2] - src[:2]) < 40:
            raise ValueError("Choose a destination on the table, at least 40 mm from the tile")
        from scripts.physical_session import synchronized
        frame, stamp = synchronized(self.server.feeds, ("rgb", "depth"), {}).get("depth", (None, 0))
        if frame is None or not 0 <= time.monotonic() - stamp < 0.5:
            raise ValueError("No fresh depth frame to check the destination")
        heights = []
        for dx in range(-DEST_CLEAR_MM, DEST_CLEAR_MM + 1, 7):
            for dy in range(-DEST_CLEAR_MM, DEST_CLEAR_MM + 1, 7):
                cam = np.array([dest[0] + dx, dest[1] + dy, 0.0]) @ check.s.R.T + check.s.t
                uv = cam @ check.s.K.T
                pts = check.points(frame, [int(round(uv[0] / uv[2])), int(round(uv[1] / uv[2]))], radius=4)
                heights.extend(pts[:, 2].tolist())
        if len(heights) < 200:
            raise ValueError("Too little depth data at the destination")
        top = float(np.percentile(heights, 98))
        if top > DEST_MAX_HEIGHT_MM:
            raise ValueError(f"Destination is not clear: something {top:.0f} mm tall within "
                             f"{DEST_CLEAR_MM} mm (the arm itself, a tile or a hand?)")
        try:   # 2026-12-16 (run 20261216-221534 gave up holding the tile): the run's own carry plan for the grip it
            # will make (lift, carry height, tile centre on the destination, release height), with WEB_SPARE_DEG spare
            gt.carry_plan_check(model, src, row["geometry"].get("yaw_deg"), row.get("layout"), dest[:2], OPEN_RAW[model.arm])
        except gt.Halt as exc:
            raise ValueError(f"The {model.arm} arm cannot carry the tile there: {exc}") from exc
        return [round(float(dest[0]), 1), round(float(dest[1]), 1)]

    def _log_refusal(self, why, row):
        try:
            REFUSALS.parent.mkdir(parents=True, exist_ok=True)
            keep = {k: v for k, v in row.items() if k != "jpeg"}
            with REFUSALS.open("a") as f:
                f.write(json.dumps(dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), why=why, row=keep),
                                   default=str) + "\n")
        except OSError:
            pass

    def _fresh_target(self, key):
        desk, check = self.server.grasp_desk, self.server.pickup_check
        if not isinstance(key, str):
            raise ValueError("Select a tile")
        with desk.lock:
            old = desk.cache.get(key)
        if not old or not 0 <= time.monotonic_ns() - old["rgb_ns"] < FRESH_TARGET_S * 1e9:
            raise ValueError("Select a fresh target")
        if old["expected_mm"] == 28:
            raise ValueError("Only single flat tiles in this version. Select with 'Single or lower'")
        row = check.live(self.server.feeds, tuple(old["pin"]), "lower")
        if "geometry" not in row:
            why = row.get("geometry_block", row.get("reason", "No tile geometry"))
            h, spread = row.get("height_mm"), row.get("spread_mm")
            if h is not None:
                why += f" (top face measured {h:.1f} mm, a single flat tile must read 10 to 18 mm"
                why += ")" if spread is None else f", depth spread {spread:.1f} mm)"
            self._log_refusal(why, row)
            raise ValueError(why)
        why = jaw_side_obstruction(row)
        if why:
            self._log_refusal(why, row)
            raise ValueError(f"Not an isolated tile: {why}. Use a tile with free space around it")
        before, after = old["geometry"], row["geometry"]
        if (
            row["pose"] != old["pose"]
            or np.linalg.norm(np.subtract(before["center_mm"], after["center_mm"])) > 5
            or abs((before["yaw_deg"] - after["yaw_deg"] + 90) % 180 - 90) > 12
        ):
            raise ValueError("Tile moved or geometry is unstable. Select again")
        if not 10 <= after["center_mm"][2] <= 20:
            raise ValueError(f"Top face at {after['center_mm'][2]:.1f} mm is not a single flat tile")
        return row

    def refused(self, body, why):
        """Keep why a press was refused (the page gets a 409): 2026-12-17 it could not be looked up afterwards."""
        action = body.get("action") if isinstance(body, dict) else None
        if not isinstance(action, str) or action in ("ready", "plan", "locate", "map", "hu_guide", "flip_plan"):
            return                       # the page asks these by itself, all the time
        print(f"Refused {action[:40]}: {why}", flush=True)
        try:
            REFUSALS.parent.mkdir(parents=True, exist_ok=True)
            with REFUSALS.open("a") as f:
                f.write(json.dumps(dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), action=action[:40], why=str(why))) + "\n")
        except OSError:
            pass

    # Watchdog -----------------------------------------------------------------
    def _watchdog(self):
        stall, graced, asleep = Stall(), False, time.monotonic()
        while not self.closed.wait(0.2):
            stall.sample(time.monotonic() - asleep - 0.2)
            with self.lock:
                asleep = time.monotonic()        # only the next wait counts as late, not the work below
                j = self.job
                if self.co is not None and j is not None and j.finished and self.co.state.get(j.arm) == "active":
                    self.co.idle(j.arm)      # the arm stands where its run left it (its last pose stays checked)
                if j is not None and getattr(j, "arm", None) == "both":
                    self._both_finished(j)
                self._keep_review()
                silent = time.monotonic() - self.last_poll
                stale = silent > HEARTBEAT_S
                graced = graced and stale
                if j is None or j.finished or self.heartbeat_stopped or not stale or getattr(j, "unattended", False):
                    continue
                if not (j.torque_on or j.client is not None):
                    continue
                why = stall.reason()
                wait = why is not None and silent <= HEARTBEAT_S + FREEZE_GRACE_S
                if not wait:
                    self.heartbeat_stopped = True
            if wait:
                if not graced:
                    graced = True
                    self._note(j, dict(heartbeat_grace=why, silent_s=round(silent, 2)))
                continue
            j.request_stop()
            self._note(j, dict(heartbeat_lost_s=round(silent, 2), computer_stalling=why))
            j.say("Browser heartbeat lost: stopped. The arm holds. Reopen the page, then Release or Return.")

    @staticmethod
    def _note(job, ev):
        """Log without ever ending the watchdog."""
        try:
            job.log(ev)
        except Exception as exc:
            print(f"Watchdog note not saved: {exc}", flush=True)

    def close(self):
        """Dashboard shutdown: stop and hand the arm to the motor server's 15 s hold."""
        self.closed.set()
        if self.hu_process is not None and self.hu_process.poll() is None:
            self.hu_process.kill()          # our own offline calculation, no motors
        j = self.job
        if j is not None and not j.finished:
            j.request_stop()
            if j.torque_on:
                print("Dashboard closing with torque on: stopped. SUPPORT THE ARM. "
                      "The motor server releases torque 15 s after the disconnect.", flush=True)
            if j.client is not None:
                j.client.close()
        for arm, hold in self.holds.items():
            if hold.active:
                print(f"Folding the {arm} arm before the dashboard closes. Keep hands clear and wait.", flush=True)
                try:
                    self._drive_to(arm, default_hold.folded(arm), "folded position", unattended=True,
                                   why="dashboard closing")
                    j = self.job
                    j.join(90)
                    if not j.finished and j.client is not None:
                        j.request_stop()
                        print(f"Not folded: {j.status}. SUPPORT THE ARM.", flush=True)
                        j.client.close()
                except Exception as exc:
                    print(f"Not folded: {exc}", flush=True)
            taken = hold.take(lambda ev: None) if hold.active else None
            if taken is not None:
                print(f"Dashboard closing while the motors hold the {arm} arm. SUPPORT THE ARM: "
                      "torque goes off in 15 s.", flush=True)
                taken.close()
