"""scripts/web_dual_hu.py, the website's combined hu with both arms (2026-12-17). Fake arm runs, no hardware."""
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import arm_coordinator as ac
from scripts import web_dual_hu as wdh

ORDERS = {"left": ["H03", "H02", "H01", "H04", "H05", "H06", "H17", "H16", "H15", "H14", "H13", "H12", "H11",
                   "H10"], "right": ["H07", "H08", "H09"]}
BOTH = dict(orders=ORDERS, door="H06", door_block=["H01", "H02", "H03", "H04", "H05", "H06"])


@pytest.fixture(autouse=True)
def runs_in_tmp(tmp_path, monkeypatch):
    """Run folders of these tests go to pytest's tmp folder, not the real runs folder."""
    monkeypatch.setattr(wdh.gt, "runs_dir", lambda: tmp_path)


class Line:
    def __init__(self, arm):
        self.arm = arm

    def q(self, raw):
        return np.array([float(raw["shoulder_pan"])])

    def tip(self, q):
        return np.array([q[0], 0.0, 50.0]) / 1000


class FakeRun:
    """An arm run: a hu push run pushes its slots (asking the gate first), a park run just ends."""

    def __init__(self, log, arm, kind, slots=(), gate=None, halt_at=None, prompt_at=None, step_s=0.005):
        self.log_, self.arm, self.kind, self.slots, self.gate = log, arm, kind, list(slots), gate
        self.halt_at, self.prompt_at, self.step_s = halt_at, prompt_at, step_s
        self.pushed, self.skipped, self.dry_down, self.empty = [], {}, set(), []
        self.finished = self.completed = self.torque_on = False
        self.stop_requested, self.client, self.status, self.temps = False, None, "", {}
        self.prompt, self.prompt_id, self.prompt_keys = None, None, ()
        self.keys = SimpleNamespace(got=[], put=lambda k: self.keys.got.append(k))
        self.pos_raw, self.ident = {"shoulder_pan": 0}, None
        self.out = f"run-{arm}-{kind}"
        self.mode = kind

    def start(self):
        self.log_.append(("start", self.arm, self.kind))
        self.ident = 1
        threading.Thread(target=self.run, daemon=True).start()

    def run(self):
        try:
            for k in self.slots:
                if self.stop_requested:
                    self.status = "STOPPED: stop pressed"
                    return
                if self.gate is not None:
                    self.gate(k)
                if k == self.halt_at:
                    self.status = f"STOPPED: {k}: contact while lowering"
                    return
                if k == self.prompt_at:
                    self.prompt, self.prompt_id, self.prompt_keys = "Hold or return?", "p1", ("r", "h")
                    while not self.keys.got:
                        time.sleep(0.005)
                    self.prompt = None
                time.sleep(self.step_s)
                self.pushed.append(k)
                self.log_.append(("pushed", self.arm, k))
            self.completed = True
        except Exception as exc:
            self.status = f"STOPPED: {exc}"
        finally:
            self.finished = True

    def request_stop(self):
        self.stop_requested = True


class Factory:
    def __init__(self, **kw):
        self.log, self.kw = [], kw
        self.co = ac.Coordinator({"left": Line("left"), "right": Line("right")}, pair=lambda me, o: None,
                                 clock_fn=time.monotonic)

    def hu(self, arm, slots, down, gate, dry):
        return FakeRun(self.log, arm, "hu", slots, gate, halt_at=self.kw.get("halt_at", {}).get(arm),
                       prompt_at=self.kw.get("prompt_at", {}).get(arm),
                       step_s=self.kw.get("step_s", {}).get(arm, 0.005))

    def park(self, arm, to, other_raw=None):
        return FakeRun(self.log, arm, to)

    def launch(self, sub, parent):
        self.co.activate(sub.arm)
        sub.start()


def run_job(f, right_parked=False, dry=False, timeout=10):
    job = wdh.WebDualHu(f, {"helper": [], "time": "t"}, BOTH, dry, right_parked)
    job.start()
    t0 = time.time()
    while not job.finished and time.time() - t0 < timeout:
        time.sleep(0.01)
    assert job.finished, job.status
    return job


def starts(f):
    return [(a, k) for e, a, k in f.log if e == "start"]


def test_the_order_is_park_right_left_block_then_both_then_parks_then_rest(tmp_path):
    f = Factory(step_s={"right": 0.05})
    job = run_job(f)
    assert job.completed, job.status
    s = starts(f)
    assert s[0] == ("right", "park") and s[1] == ("left", "hu")
    assert s[-2:] == [("left", "rest"), ("right", "rest")]
    pushed = [(a, k) for e, a, k in f.log if e == "pushed"]
    i_right = s.index(("right", "hu"))
    # the right starts only after the door H06 and the top slot H17 are down
    left_before = [k for a, k in pushed[:pushed.index(("right", "H07"))] if a == "left"]
    assert {"H06", "H17"} <= set(left_before) and i_right == 2
    # the left pushes nothing below H14 while the right still has H09 to do
    for a, k in pushed:
        if a == "left" and k in ("H13", "H12", "H11", "H10"):
            assert ("right", "H09") in pushed[:pushed.index((a, k))]
    assert sorted(job.pushed) == sorted(ORDERS["left"] + ORDERS["right"])


def test_a_right_arm_held_in_its_waiting_pose_gets_no_park_turns_and_stays_held():
    """2026-12-17: the right arm sinks with torque off, so its motors hold it; a park run would need a second
    motor server for it."""
    f = Factory(step_s={"right": 0.05})
    f.held = lambda arm: arm == "right"
    job = run_job(f, right_parked=True)
    assert job.completed, job.status
    s = starts(f)
    assert ("right", "park") not in s and ("right", "rest") not in s
    assert s[0] == ("left", "hu") and ("right", "hu") in s and s[-2:] == [("left", "park"), ("left", "rest")]
    assert sorted(job.pushed) == sorted(ORDERS["left"] + ORDERS["right"])
    assert job.right_held and "Fold and torque off" in job.status


ENDS = dict(orders={"left": ["H17", "H16", "H15", "H14", "H13", "H12", "H11", "H10", "H09", "H08", "H07"],
                    "right": ["H01", "H02", "H03", "H04", "H05", "H06"]}, door=None, door_block=[])


def test_one_arm_at_each_end_starts_at_once_and_nobody_parks():
    """Right wrist_flex top at its calibration end (2026-12-17): no door. Parked at its inner end the right arm
    would leave the left 14 mm at H07, so no park turns at all."""
    f = Factory(step_s={"right": 0.02})
    job = wdh.WebDualHu(f, {"helper": [], "time": "t"}, ENDS, False, False)
    job.start()
    t0 = time.time()
    while not job.finished and time.time() - t0 < 10:
        time.sleep(0.01)
    assert job.completed, job.status
    s = starts(f)
    assert sorted(s) == [("left", "hu"), ("right", "hu")] and job.no_parks
    assert sorted(job.pushed) == sorted(ENDS["orders"]["left"] + ENDS["orders"]["right"])
    pushed = [(a, k) for e, a, k in f.log if e == "pushed"]
    # both start together (until 2026-12-17 the right waited for H17); the left pushes nothing within 5 slots of the right
    from scripts import dual_hu_plan as dhp
    assert dhp.right_may_start(ENDS["orders"], None, [], [], False)
    for a, k in pushed:
        if a == "left" and k in ("H10", "H09", "H08", "H07"):
            assert ("right", "H06") in pushed[:pushed.index((a, k))]


SAME = dict(orders={"left": [f"H{i:02}" for i in range(10, 18)], "right": [f"H{i:02}" for i in range(1, 10)]},
            door=None, door_block=[])


def run_same_way(f):
    job = wdh.WebDualHu(f, {"helper": [], "time": "t"}, SAME, False, False)
    job.start()
    t0 = time.time()
    while not job.finished and time.time() - t0 < 10:
        time.sleep(0.01)
    return job


@pytest.mark.parametrize("steps", [{"right": 0.01, "left": 0.06}, {"right": 0.03, "left": 0.03}, {"right": 0.05, "left": 0.0}])
def test_both_arms_go_the_same_way_and_the_right_keeps_its_distance(steps):
    """Operator 2026-12-17: the left starts in the middle, the right at its end. However slow the left is, the right
    never pushes within 5 slots of one the left still has to do; the left never waits."""
    f = Factory(step_s=steps)
    job = run_same_way(f)
    assert job.completed, job.status
    assert sorted(starts(f)) == [("left", "hu"), ("right", "hu")]
    pushed = [(a, k) for e, a, k in f.log if e == "pushed"]
    assert len(pushed) == 17
    no = lambda k: int(k[1:])
    for n, (a, k) in enumerate(pushed):
        if a == "right":
            todo = [no(x) for x in SAME["orders"]["left"] if ("left", x) not in pushed[:n]]
            assert not todo or no(k) <= min(todo) - 5
    assert job.hu["right"].other_run is job.hu["left"] and job.hu["left"].other_run is job.hu["right"]


def test_the_right_stops_waiting_when_the_left_stops():
    f = Factory(step_s={"right": 0.0, "left": 0.05})
    real_hu = f.hu

    def hu(arm, slots, down, gate, dry):
        run = real_hu(arm, slots, down, gate, dry)
        if arm == "left":
            run.halt_at = "H12"
        return run
    f.hu = hu
    job = run_same_way(f)
    assert job.finished and not job.completed and f.co.stopped is not None
    right = job.hu["right"]
    assert right.finished and not right.completed
    assert right.pushed and int(right.pushed[-1][1:]) <= 12 - 5        # H12 still stands: nothing nearer than 5 slots


def test_an_already_parked_right_arm_is_not_parked_again():
    f = Factory()
    job = run_job(f, right_parked=True)
    assert job.completed and starts(f)[0] == ("left", "hu")


def test_a_halt_on_one_arm_stops_the_other_and_the_run_does_not_complete():
    f = Factory(halt_at={"right": "H08"}, step_s={"left": 0.02})
    job = run_job(f)
    assert not job.completed and job.status.startswith("STOPPED") and "right arm stopped" in job.status
    left = next(s for s in job.subs if s.arm == "left" and s.kind == "hu")
    assert left.finished and not left.completed and ("left", "rest") not in starts(f)
    assert f.co.stopped is not None and f.co.stopped[0] == "right"


def test_stop_stops_every_arm_run():
    f = Factory(step_s={"left": 0.05, "right": 0.05})
    job = wdh.WebDualHu(f, {"helper": []}, BOTH, False, True)
    job.start()
    while "right" not in job.hu and not job.finished:
        time.sleep(0.01)
    job.request_stop()
    t0 = time.time()
    while not job.finished and time.time() - t0 < 5:
        time.sleep(0.01)
    assert job.finished and not job.completed and all(s.stop_requested for s in job.subs if s.kind == "hu")


def test_the_open_prompt_and_its_keys_belong_to_the_arm_that_asks():
    f = Factory(prompt_at={"left": "H02"})
    job = wdh.WebDualHu(f, {"helper": []}, BOTH, False, True)
    job.start()
    t0 = time.time()
    while not job.prompt and time.time() - t0 < 5:
        time.sleep(0.01)
    assert job.prompt.startswith("LEFT ARM:") and job.prompt_id == "p1" and set(job.prompt_keys) == {"r", "h"}
    job.keys.put("h")
    left = job.hu["left"]
    assert left.keys.got == ["h"]
    t0 = time.time()
    while not job.finished and time.time() - t0 < 10:
        time.sleep(0.01)
    assert job.completed


def test_an_arm_whose_runs_ended_is_idle_in_the_coordinator():
    f = Factory()
    job = run_job(f)
    assert job.completed and f.co.state["left"] != "active" and f.co.state["right"] != "active"


# The website handler ------------------------------------------------------------------------------------------------
def web_motion(two_arm=False):
    from scripts import web_motion as wm
    server = SimpleNamespace(pickup_check=SimpleNamespace(survey={"calibration": "survey"}), feeds={})
    m = wm.WebMotion(server, two_arm=False)
    m.closed.set()
    return wm, m


def body(mode="hu-both"):
    return {"action": "hu_both_start", "mode": mode, "ack": True, "direct": True}


def test_the_combined_run_needs_the_coordinator_switch():
    wm, m = web_motion()
    m.last_poll = time.monotonic()
    with pytest.raises(ValueError, match="--two-arm-coordinator"):
        m.command(body())


def test_the_combined_run_refuses_without_a_both_arms_plan(monkeypatch):
    wm, m = web_motion()
    m.two_arm, m.co = True, SimpleNamespace(stopped=None)
    m.last_poll = time.monotonic()
    monkeypatch.setattr(m, "survey_id", lambda: "S")
    m.hu = dict(state="ready", survey="S", both=dict(error="no push order plans"), helper=[])
    with pytest.raises(ValueError, match="No plan for both arms"):
        m.command(body())


def _ready(m, monkeypatch):
    m.two_arm, m.co = True, SimpleNamespace(stopped=None)
    m.last_poll = time.monotonic()
    monkeypatch.setattr(m, "survey_id", lambda: "S")
    monkeypatch.setattr(m, "_other_processes", lambda: [])
    monkeypatch.setattr(m, "status", lambda heartbeat=True: None)     # the stand in coordinator has no view
    m.hu = dict(state="ready", survey="S", both=BOTH, helper=[])


def test_the_combined_run_refuses_until_the_right_arm_is_moved_away(monkeypatch):
    wm, m = web_motion()
    _ready(m, monkeypatch)
    with pytest.raises(ValueError, match="Move right arm away"):
        m.command(body())


def test_a_base_only_park_in_the_rested_fold_is_refused(monkeypatch):
    """13:27 real run: base turned to 966, fold kept (lift 936, elbow 3139); the left would have touched it."""
    wm, m = web_motion()
    _ready(m, monkeypatch)
    m.hu_parked["right"] = dict(shoulder_pan=966, shoulder_lift=936, elbow_flex=3139, wrist_flex=1983, wrist_roll=2125)
    with pytest.raises(ValueError, match="elbow_flex 473 off"):
        m.command(body())


def test_the_real_waiting_pose_from_move_right_arm_away_passes_the_check(monkeypatch):
    """Where 'Move right arm away' ended on the real arm (2026-12-16 21:15). The start then goes on to its next
    check (here: no cameras in the test server)."""
    wm, m = web_motion()
    _ready(m, monkeypatch)
    m.hu_parked["right"] = dict(shoulder_pan=965, shoulder_lift=834, elbow_flex=2664, wrist_flex=1993, wrist_roll=2166)
    monkeypatch.setattr(wm, "grasp_approved", lambda a: (True, ""))
    with pytest.raises(ValueError, match="wrist camera"):
        m.command(body())


WAIT = dict(shoulder_pan=965, shoulder_lift=834, elbow_flex=2664, wrist_flex=1993, wrist_roll=2166)


class FakeHold:
    def __init__(self, reading=None):
        self.reading, self.reads = reading, 0

    @property
    def active(self):
        return self.reading is not None

    def positions(self):
        self.reads += 1
        return dict(self.reading, gripper=1925)


def _past_cameras(wm, m, monkeypatch, reading):
    _ready(m, monkeypatch)
    m.hu_parked["right"] = dict(WAIT)
    monkeypatch.setattr(wm, "grasp_approved", lambda a: (True, ""))
    m.server.feeds = {"rgb": 1, "left": 1, "right": 1}
    m.holds["right"] = FakeHold(reading)
    return m.holds["right"]


def test_a_right_arm_not_held_by_its_motors_is_refused(monkeypatch):
    """It sinks with torque off (operator 2026-12-17), so a torque off right arm never starts the run."""
    wm, m = web_motion()
    _past_cameras(wm, m, monkeypatch, None)
    with pytest.raises(ValueError, match="must hold the right arm"):
        m.command(body())
    assert m.job is None


def test_a_held_right_arm_out_of_its_waiting_pose_is_refused(monkeypatch):
    wm, m = web_motion()
    hold = _past_cameras(wm, m, monkeypatch, dict(WAIT, shoulder_lift=936, elbow_flex=3139))
    m.co = SimpleNamespace(stopped=None, hold_pose=lambda *a: pytest.fail("must not reach the coordinator"))
    with pytest.raises(ValueError, match="no longer in its waiting pose: elbow_flex is 473"):
        m.command(body())
    assert hold.reads == 1 and m.job is None


def test_a_held_right_arm_in_its_waiting_pose_starts_and_the_coordinator_gets_its_reading(monkeypatch):
    wm, m = web_motion()
    now = dict(WAIT, elbow_flex=2680)
    hold = _past_cameras(wm, m, monkeypatch, now)
    held = {}
    m.co = SimpleNamespace(stopped=None, models={"right": SimpleNamespace(q=lambda raw: ("q", raw["elbow_flex"]))},
                           hold_pose=lambda arm, q: held.update({arm: q}))
    started = []
    import scripts.web_dual_hu as wdh
    monkeypatch.setattr(wdh.WebDualHu, "start", lambda self: started.append(self))
    monkeypatch.setattr(m, "status", lambda heartbeat=True: None)     # the stand in coordinator has no view
    m.command(body())
    assert hold.reads == 1 and held == {"right": ("q", 2680)}
    assert m.hu_parked["right"] == now and len(started) == 1 and started[0].right_parked


def test_a_held_left_arm_is_refused(monkeypatch):
    wm, m = web_motion()
    _past_cameras(wm, m, monkeypatch, WAIT)
    m.holds["left"] = FakeHold(dict(WAIT))
    with pytest.raises(ValueError, match="hold the left arm"):
        m.command(body())


def test_move_right_arm_away_keeps_the_motors_on_only_with_the_coordinator(monkeypatch):
    for two_arm in (True, False):
        wm, m = web_motion()
        m.two_arm = two_arm
        got = {}
        monkeypatch.setattr(m, "_drive_to", lambda arm, raw, name, done=None, hold=False, **kw: got.update(
            arm=arm, raw=raw, name=name, hold=hold))
        m.command({"action": "hu_fold", "arm": "right", "ack": True})
        assert got["hold"] is two_arm and got["name"] == "waiting position for the hu"
        assert got["raw"]["elbow_flex"] == 2666


def test_the_right_arm_run_takes_the_held_connection_over(monkeypatch):
    wm, m = web_motion()
    m.two_arm, m.co = True, SimpleNamespace(stopped=None)
    m.server.feeds = {"rgb": 1, "left": 1, "right": 1}
    m.hu = dict(slots=list(ORDERS["left"] + ORDERS["right"]))
    monkeypatch.setattr(wm, "WebHuPush", type("FakeWebHuPush", (), {"__init__": lambda self, *a: None}))
    f = wm._DualFactory(m)
    m.holds["right"] = FakeHold(dict(WAIT))
    right = f.hu("right", ORDERS["right"], [], None, False)
    left = f.hu("left", ORDERS["left"], [], None, False)
    assert isinstance(right, wm.default_hold.Holds) and right.holder is m.holds["right"]
    assert not isinstance(left, wm.default_hold.Holds) and f.held("right") and not f.held("left")


def test_a_warm_held_right_arm_stops_the_run_with_both_arms(monkeypatch):
    wm, m = web_motion()
    stopped = []
    job = SimpleNamespace(mode="hu-both", finished=False, torque_on=True, stop_requested=False,
                          request_stop=lambda: stopped.append(1))
    m.job = job
    hold = SimpleNamespace(active=True, error=None, next_try=0.0, due=lambda seen: "motor temperature elbow_flex 50 °C")
    m.holds = {"right": hold}
    m.closed = threading.Event()
    waits = iter([False, True])
    m.closed.wait = lambda s: next(waits)
    monkeypatch.setattr(m, "_drive_to", lambda *a, **kw: pytest.fail("no fold while the run is on"))
    m._hold_watch()
    assert stopped == [1] and "elbow_flex 50" in job.stop_reason and "stops" in hold.error


def test_a_press_while_the_plan_is_worked_out_is_refused_and_nothing_starts_later(monkeypatch):
    """Each run needs its own go: no run starts by itself after the plan is ready (advisor, 2026-12-17)."""
    wm, m = web_motion()
    _ready(m, monkeypatch)
    for state in ("computing", "idle"):
        m.hu = dict(state=state)
        with pytest.raises(ValueError, match="still being worked out"):
            m.command(body())
        assert m.job is None and m.hu["state"] == state
    assert not hasattr(m, "both_pending")


def _ends_held(monkeypatch, left=True):
    """No door in the plan, both arms held at their default positions (2026-12-19)."""
    wm, m = web_motion()
    _ready(m, monkeypatch)
    m.hu = dict(state="ready", survey="S", both=ENDS, helper=[])
    m.hu_done = {"H03", "H17"}
    monkeypatch.setattr(m, "_save_hu_done", lambda: None)
    monkeypatch.setattr(wm, "grasp_approved", lambda a: (True, ""))
    m.server.feeds = {"rgb": 1, "left": 1, "right": 1}
    m.holds["right"] = FakeHold(dict(WAIT))
    if left:
        m.holds["left"] = FakeHold(dict(WAIT, elbow_flex=1078))
    import scripts.check_rest_pose as crp
    monkeypatch.setattr(crp, "read_arm", lambda arm: pytest.fail("a held arm is read through its hold"))
    held = {}
    q = SimpleNamespace(q=lambda raw: ("q", raw["elbow_flex"]))
    m.co = SimpleNamespace(stopped=None, models={"right": q, "left": q}, hold_pose=lambda arm, x: held.update({arm: x}))
    started = []
    monkeypatch.setattr(wdh.WebDualHu, "start", lambda self: started.append(self))
    return m, held, started


def test_with_one_arm_at_each_end_held_arms_start_where_they_are_held(monkeypatch):
    """2026-12-19 operator: "when we start hu, do we need to start from torgue off? and can the left and right arm move
    in parallel to the starting position of hu directly to be faster". Nothing folds first: the coordinator gets both
    held readings, and the run takes the held connections over."""
    m, held, started = _ends_held(monkeypatch)
    m.command(body())
    assert held == {"right": ("q", WAIT["elbow_flex"]), "left": ("q", 1078)} and len(started) == 1
    assert started[0].mode == "hu-both" and m.hu_done == set() and "right" not in m.hu_parked


def test_a_claim_runs_only_its_slots_with_both_arms_and_keeps_the_hu_record(monkeypatch):
    """The same start for HuBot's claim tiles (web_turn.ClaimShow): orders cut to the claim slots, its own mode."""
    m, held, started = _ends_held(monkeypatch)
    with pytest.raises(ValueError, match="not in that arm's share"):
        m._hu_both_start(body(), claim=dict(orders={"left": ["H04"], "right": []}))
    m._hu_both_start(body(), claim=dict(orders={"left": ["H10"], "right": ["H04"]}))
    job, = started
    assert job.mode == "claim-both" and job.both["orders"] == {"left": ["H10"], "right": ["H04"]}
    assert m.hu_done == {"H03", "H17"}                     # the hu's own record stays


def test_a_claim_with_one_arm_runs_that_arm_only_and_the_other_stays_held():
    f = Factory()
    orders = {"left": ["H12", "H10"], "right": []}
    job = wdh.WebDualHu(f, {"helper": []}, dict(orders=orders, door=None, door_block=[]), False, False, kind="claim")
    job.start()
    t0 = time.time()
    while not job.finished and time.time() - t0 < 10:
        time.sleep(0.01)
    assert job.completed, job.status
    assert [s.arm for s in job.subs] == ["left"] and job.pushed == ["H12", "H10"]
    assert job.status.startswith("Claim tiles done: 2 of 2")
    orders = {"left": [], "right": ["H04"]}
    job = wdh.WebDualHu(f, {"helper": []}, dict(orders=orders, door=None, door_block=[]), False, False, kind="claim")
    job.start()
    t0 = time.time()
    while not job.finished and time.time() - t0 < 10:
        time.sleep(0.01)
    assert job.completed and [s.arm for s in job.subs] == ["right"], job.status


def test_with_one_arm_at_each_end_the_right_arm_is_read_torque_off_and_tiles_down_are_forgotten(monkeypatch):
    wm, m = web_motion()
    _ready(m, monkeypatch)
    m.hu = dict(state="ready", survey="S", both=ENDS, helper=[])
    m.hu_done = {"H03", "H17"}
    monkeypatch.setattr(m, "_save_hu_done", lambda: None)
    monkeypatch.setattr(wm, "grasp_approved", lambda a: (True, ""))
    m.server.feeds = {"rgb": 1, "left": 1, "right": 1}
    rest = dict(shoulder_pan=2019, shoulder_lift=888, elbow_flex=3139, wrist_flex=2049, wrist_roll=2131)
    import scripts.check_rest_pose as crp
    monkeypatch.setattr(crp, "read_arm", lambda arm: dict(rest, gripper=1925))
    held = {}
    m.co = SimpleNamespace(stopped=None, models={"right": SimpleNamespace(q=lambda raw: ("q", raw["elbow_flex"]))},
                           hold_pose=lambda arm, q: held.update({arm: q}))
    started = []
    monkeypatch.setattr(wdh.WebDualHu, "start", lambda self: started.append(self))
    monkeypatch.setattr(m, "status", lambda heartbeat=True: None)
    m.command(body())
    assert held == {"right": ("q", 3139)} and len(started) == 1 and m.hu_done == set()
    assert "right" not in m.hu_parked and not m.reading


def test_bad_modes_and_missing_acknowledgement_are_refused():
    wm, m = web_motion()
    with pytest.raises(ValueError):
        m.command(dict(body(), mode="hu"))
    with pytest.raises(ValueError):
        m.command(dict(body(), ack=False))


def test_stop_while_the_left_waits_for_the_right_ends_both_quickly():
    f = Factory(step_s={"right": 0.5})
    job = wdh.WebDualHu(f, {"helper": []}, BOTH, False, True)
    job.start()
    t0 = time.time()
    while not any(e["kind"] == "gate_wait" for e in f.co.events) and time.time() - t0 < 10:
        time.sleep(0.01)
    assert any(e["kind"] == "gate_wait" for e in f.co.events)
    job.request_stop()
    t0 = time.time()
    while not job.finished and time.time() - t0 < 3:
        time.sleep(0.01)
    assert job.finished and not job.completed


def test_return_to_start_after_a_stop_clears_it_for_that_new_go():
    from scripts import web_motion as wm
    m = wm.WebMotion(SimpleNamespace(pickup_check=SimpleNamespace(survey={"calibration": "survey"}), feeds={}))
    m.closed.set()
    m.co = SimpleNamespace(stopped=("right", "contact"), clear_stop=lambda: setattr(m.co, "stopped", None))
    m.status = lambda heartbeat=True: {}
    got = []
    m.job = SimpleNamespace(prompt="hold", prompt_id="p", prompt_keys=("r", "h"), log=lambda e: None,
                            keys=SimpleNamespace(put=got.append))
    m.command({"action": "key", "key": "r", "prompt_id": "p"})
    assert m.co.stopped is not None and got == ["r"]          # releasing torque is not a move: the stop stays
    m.command({"action": "key", "key": "h", "prompt_id": "p"})
    assert m.co.stopped is None and got == ["r", "h"]


def test_the_left_waiting_too_long_stretched_out_returns_and_both_stop(monkeypatch):
    """The wait for the right arm keeps the grasp gate's hold limit (HOLD_LIMIT_S at a stretched-out pose)."""
    monkeypatch.setattr(wdh.gt, "HOLD_LIMIT_S", 0.3)
    f = Factory(step_s={"right": 2.0})
    real_hu = f.hu

    def hu(arm, slots, down, gate, dry):
        run = real_hu(arm, slots, down, gate, dry)
        if arm == "left":
            run.torque_on, run.extended = True, True
            run.check_temps = lambda: None
        return run
    f.hu = hu
    job = wdh.WebDualHu(f, {"helper": []}, BOTH, False, True)
    job.start()
    t0 = time.time()
    while not job.finished and time.time() - t0 < 10:
        time.sleep(0.01)
    left = job.hu["left"]
    assert job.finished and not job.completed
    assert "stretched-out" in left.status and f.co.stopped is not None and f.co.stopped[0] == "left"


def test_the_left_reads_its_temperatures_while_it_waits(monkeypatch):
    from scripts import dual_hu_plan as dhp
    monkeypatch.setattr(dhp.LeftGate, "TEMPS_EVERY_S", 0.05)
    f = Factory(step_s={"right": 0.3})
    real_hu, reads = f.hu, []

    def hu(arm, slots, down, gate, dry):
        run = real_hu(arm, slots, down, gate, dry)
        if arm == "left":
            run.torque_on, run.extended = True, False
            run.check_temps = lambda: reads.append(1)
        return run
    f.hu = hu
    job = run_job(f)
    assert job.completed and reads


class HaltingRun(FakeRun):
    """Pushes its slots, then stops like a real run: motors hold, r or h is asked, h needs the coordinator."""

    def __init__(self, f, *a, refused=False, **kw):
        super().__init__(*a, **kw)
        self.f, self.refused, self.went_home = f, refused, False

    def run(self):
        self.torque_on = True
        try:
            for k in self.slots:
                self.gate and self.gate(k)
                if self.stop_requested or self.f.co.stopped is not None:
                    raise RuntimeError("the other arm stopped")
                time.sleep(self.step_s)
                self.pushed.append(k)
            if not self.refused:
                time.sleep(30 if self.arm == "left" else 0)
            raise RuntimeError("the way home was refused")
        except Exception as exc:
            self.status, self.stop_requested = f"STOPPED: {exc}", False
            self.prompt, self.prompt_keys = "STOPPED", ("r", "h")
            while not self.keys.got:
                time.sleep(0.005)
            self.prompt = None
            self.went_home = self.keys.got[0] == "h" and not self.stop_requested and self.f.co.stopped is None
            self.torque_on, self.finished = False, True


def test_a_halted_arm_stops_the_other_at_once_and_both_can_still_go_home():
    """2026-12-17 17:18: the right's way home was refused; it held and asked, and the left waited 120 s for it."""
    class F(Factory):
        def hu(self, arm, slots, down, gate, dry):
            return HaltingRun(self, self.log, arm, "hu", slots, gate, refused=arm == "right",
                              step_s=0.01 if arm == "right" else 0.05)
    f = F()
    job = wdh.WebDualHu(f, {"helper": []}, ENDS, False, False)
    job.start()
    t0 = time.time()
    while not (len(job.subs) == 2 and job.all_halted()) and time.time() - t0 < 5:
        time.sleep(0.01)
    assert time.time() - t0 < 3 and job.all_halted()            # the left does not go on or wait for the right
    time.sleep(0.2)
    assert job.prompt.startswith("LEFT ARM")
    job.keys.put("h")
    t0 = time.time()
    while not job.hu["left"].finished and time.time() - t0 < 2:
        time.sleep(0.01)
    assert job.hu["left"].went_home and job.prompt.startswith("RIGHT ARM")
    job.keys.put("h")
    while not job.finished and time.time() - t0 < 4:
        time.sleep(0.01)
    assert job.hu["right"].went_home and job.finished and not job.completed


def test_stop_reaches_the_arms_before_the_coordinator():
    """2026-12-17 20:42: a path check held the coordinator for 8 s; STOP must not wait for anything there."""
    seen = []
    arm = SimpleNamespace(finished=False, torque_on=True, prompt=None, prompt_keys=(),
                          request_stop=lambda: seen.append("arm"))
    job = wdh.WebDualHu.__new__(wdh.WebDualHu)
    job.subs = [arm]
    job.factory = SimpleNamespace(co=SimpleNamespace(stop_all=lambda *a: seen.append("coordinator")))
    job.request_stop()
    assert job.stop_requested and seen[0] == "arm" and "coordinator" in seen


def test_the_page_status_never_waits_for_the_coordinator():
    """The same stop: status() waited for the coordinator, so the heartbeat looked lost while the page was open."""
    from scripts import web_motion as wm
    cls = next(c for c in vars(wm).values() if isinstance(c, type) and hasattr(c, "_two_arm_view"))
    co = ac.Coordinator({a: Line(a) for a in ("left", "right")}, clock_fn=time.monotonic, pair=lambda me, o: None)
    page = SimpleNamespace(co=co, hu={}, _both_unlocked=lambda: True, both_review=None)
    held, done, got = threading.Event(), threading.Event(), []

    def hold():
        with co.cv:
            held.set()
            done.wait(10)
    threading.Thread(target=hold, daemon=True).start()
    assert held.wait(5)
    t = threading.Thread(target=lambda: got.append(cls._two_arm_view(page)), daemon=True)
    t.start()
    t.join(1.0)
    done.set()
    assert got and got[0]["on"] and got[0]["stopped"] is None
