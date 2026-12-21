"""scripts/coordinated_client.py and the dashboard's --two-arm-coordinator wiring (2026-12-17). No hardware: the motor
client underneath is a fake that records what would have been sent."""
import json
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import arm_coordinator as ac
from scripts import coordinated_client as cc
from scripts.real_arm_model import ARM


class Line:
    """A one joint 'arm': its jaw tip is at x = shoulder_pan raw (mm)."""
    def __init__(self, arm):
        self.arm = arm

    def q(self, raw):
        return np.array([float(raw["shoulder_pan"])])

    def tip(self, q):
        return np.array([q[0], 0.0, 50.0]) / 1000


class Gap:
    def gap_mm(self, q_me, q_other):
        return abs(q_me[0] - q_other[0])


def raw(x):
    return {j: (float(x) if j == "shoulder_pan" else 2048.0) for j in ARM}


class FakeClient:
    """Stands in for grasp_tile.ArmClient: records the commands that reach the 'motor server'."""
    sent = []

    def __init__(self, log, arm="left", **kw):
        self.log, self.arm_name = log, arm
        self.hello = {"ok": True, "pos": raw(-200 if arm == "left" else 200)}
        self.stopped = 0

    def call(self, cmd, **kw):
        FakeClient.sent.append((self.arm_name, cmd))
        if cmd == "move":
            return {"ok": True, "pos": dict(kw["goal"])}
        if cmd == "traj":
            return {"ok": True, "pos": dict(kw["points"][-1]["q"])}
        return {"ok": True, "pos": self.hello["pos"]}

    def stop(self):
        self.stopped += 1


@pytest.fixture
def setup(tmp_path):
    for name in ("left.json", "right.json"):
        (tmp_path / name).write_text(json.dumps({"multi_joint": {"max_speed_raw_per_s": 400}}))
    gt = SimpleNamespace(ArmClient=FakeClient, WS=tmp_path, MOTION_BY_ARM={"left": "left.json", "right": "right.json"})
    co = ac.Coordinator({"left": Line("left"), "right": Line("right")}, pair=lambda me, o: Gap(),
                        clock_fn=time.monotonic, wait_limit_s=0.6)
    FakeClient.sent = []
    cls = cc.install(gt, co, lambda a: co.models[a])
    yield SimpleNamespace(gt=gt, co=co, cls=cls)
    cc.Setup.co = None


def test_install_replaces_the_client_and_refuses_twice(setup):
    assert setup.gt.ArmClient is setup.cls and cc.installed(setup.gt)
    with pytest.raises(RuntimeError):
        cc.install(setup.gt, setup.co, lambda a: None)


def test_a_clear_move_is_sent_and_the_arm_is_known_where_it_ends(setup):
    c = setup.cls(lambda ev: None, "left")
    setup.co.hold_pose("right", [200.0])
    r = c.call("move", goal=raw(-150))
    assert r["ok"] and ("left", "move") in FakeClient.sent
    assert setup.co.last_q["left"][0] == -150.0 and setup.co.res["left"] is None


def test_a_move_too_close_to_a_standing_arm_is_refused_and_never_sent(setup):
    c = setup.cls(lambda ev: None, "left")
    setup.co.hold_pose("right", [0.0])
    setup.co.idle("right")
    r = c.call("move", goal=raw(-5))                      # 5 mm from the standing right arm (needs 15)
    assert not r["ok"] and r["error"].startswith("coordinator:")
    assert ("left", "move") not in FakeClient.sent


def test_a_move_through_the_other_arms_path_waits_and_is_refused_after_the_real_wait_limit(setup):
    co = setup.co
    co.hold_pose("right", [200.0])
    co.begin("right", [0.0, 1.0], [[200.0], [0.0]], "right moving in")     # reserved, still running (active)
    c = setup.cls(lambda ev: None, "left")
    t0 = time.monotonic()
    r = c.call("move", goal=raw(10))
    assert not r["ok"] and "waited" in r["error"] and time.monotonic() - t0 >= 0.5
    assert ("left", "move") not in FakeClient.sent


def test_the_whole_reserved_path_counts_on_real_arms_not_only_poses_at_the_same_time(setup):
    co = setup.co
    assert co.timed is False
    co.hold_pose("right", [200.0])
    # the right arm plans to pass x = 0 at its start; a real lag could put it there later, so the left's pose near
    # x = 0 at a later time is still refused
    co.begin("right", [0.0, 0.1, 30.0], [[200.0], [0.0], [200.0]], "right through 0")
    assert co.conflict("left", [20.0], [np.array([5.0])]) is not None


def test_live_streaming_is_refused(setup):
    c = setup.cls(lambda ev: None, "left")
    r = c.call("stream_start", dt=0.02)
    assert not r["ok"] and "streaming" in r["error"] and ("left", "stream_start") not in FakeClient.sent


def test_read_commands_pass_through(setup):
    c = setup.cls(lambda ev: None, "left")
    assert c.call("positions")["ok"] and c.call("temps")["ok"]
    assert FakeClient.sent == [("left", "positions"), ("left", "temps")]


def test_a_stop_reply_stops_the_other_arm_through_the_callbacks(setup):
    co = setup.co
    hits = []
    co.on_stop.append(lambda arm, reason: hits.append((arm, reason)))

    class Stopping(FakeClient):
        def call(self, cmd, **kw):
            if cmd == "move":
                return {"ok": False, "stop": True, "reason": "operator stop", "pos": raw(-180)}
            return super().call(cmd, **kw)

    cls = cc.make_client_class(Stopping)
    co.hold_pose("right", [200.0])
    c = cls(lambda ev: None, "left")
    r = c.call("move", goal=raw(-150))
    assert r["stop"] and hits == [("left", "operator stop")]
    right = setup.cls(lambda ev: None, "right")
    r2 = right.call("move", goal=raw(190))                 # the other arm may not start a new command
    assert r2.get("stop") and ("right", "move") not in FakeClient.sent
    co.clear_stop()
    assert right.call("move", goal=raw(190))["ok"]


def test_a_failing_check_refuses_rather_than_sending(setup):
    c = setup.cls(lambda ev: None, "left")
    setup.co.hold_pose("right", [200.0])
    r = c.call("move", goal={"shoulder_pan": 10})          # incomplete goal: the plan fails
    assert not r["ok"] and "check failed" in r["error"] and ("left", "move") not in FakeClient.sent


def test_traj_paths_are_checked_point_by_point(setup):
    c = setup.cls(lambda ev: None, "left")
    setup.co.hold_pose("right", [0.0])
    setup.co.idle("right")
    pts = [{"q": raw(x)} for x in (-150, -100, -8, -100)]   # passes 8 mm from the standing right arm
    r = c.call("traj", dt=0.05, points=pts)
    assert not r["ok"] and ("left", "traj") not in FakeClient.sent


def test_the_simulator_lockstep_is_refused_on_the_real_clock(setup):
    with pytest.raises(RuntimeError):
        setup.co.advance("left", 0.1)


# The dashboard wiring ---------------------------------------------------------------------------------------------
def web_motion(two_arm=False):
    from scripts import web_motion as wm
    server = SimpleNamespace(pickup_check=SimpleNamespace(survey={"calibration": "survey"}))
    return wm, wm.WebMotion(server, two_arm=two_arm)


def test_with_the_switch_off_nothing_is_installed_and_the_page_says_off(monkeypatch):
    import scripts.grasp_tile as gt
    before = gt.ArmClient
    wm, m = web_motion()
    assert m.co is None and gt.ArmClient is before and not getattr(gt.ArmClient, "coordinated", False)
    assert m._two_arm_view() == {"on": False}
    m.closed.set()


def test_a_run_that_would_not_use_the_coordinator_is_refused_and_ended(monkeypatch):
    wm, m = web_motion()
    m.closed.set()
    m.two_arm, m.co = True, None                           # flag on but nothing installed
    job = SimpleNamespace(arm="left", client=None, finished=False, status="")
    with pytest.raises(ValueError, match="would not go through it"):
        m._launch_job(job)
    assert job.finished and job.status.startswith("Refused")


def test_the_dashboard_stop_callback_stops_the_other_arms_run():
    wm, m = web_motion()
    m.closed.set()
    said, stopped = [], []
    m.job = SimpleNamespace(arm="right", finished=False, request_stop=lambda: stopped.append(1), say=said.append)
    m._stop_both("left", "contact")
    assert stopped == [1] and "left arm stopped" in said[0]
    m._stop_both("right", "its own stop")                 # a run is not stopped again by its own stop
    assert stopped == [1]


def test_the_fast_sphere_check_finds_the_same_first_conflict_as_the_exact_one():
    """arm_coordinator.Clearance.first_below (2026-12-17, 2.7 s became 0.05 s) against pose by pose gap_mm, with
    the real arm models on random paths that often meet."""
    from scripts import default_pose
    wm, m = web_motion()
    m.closed.set()
    L, R = m._model("left"), m._model("right")
    if default_pose.get("left") is None or default_pose.get("right") is None:
        pytest.skip("no saved default positions")
    c = ac.Clearance(L, R)
    rng = np.random.default_rng(2)
    ql, qr = L.q(default_pose.get("left")), R.q(default_pose.get("right"))
    hits = 0
    for _ in range(25):
        s = rng.uniform(0.8, 1.6)
        a, b, c0, d0 = (q + rng.normal(0, s, 5) for q in (ql, ql, qr, qr))
        mine = [a + (b - a) * t for t in np.linspace(0, 1, 8)]
        theirs = [c0 + (d0 - c0) * t for t in np.linspace(0, 1, 8)]
        for need in (15.0, 40.0):
            fast = c.first_below(mine, theirs, need)
            slow = next(((g, i) for i, q in enumerate(mine)
                         for g in [min(c.gap_mm(q, qo) for qo in theirs)] if g < need), None)
            assert (fast is None) == (slow is None) and (fast is None or fast[1] == slow[1])
            hits += slow is not None
    assert hits > 0                      # the test really met conflicts


def test_a_gripper_reply_with_a_bare_jaw_position_passes_through(setup):
    """arm_server answers "gripper" with {"pos": <jaw raw>} (an int). 2026-12-17: the client crashed on it."""
    class Jaws(FakeClient):
        def call(self, cmd, **kw):
            if cmd == "gripper":
                FakeClient.sent.append((self.arm_name, cmd))
                return {"ok": True, "pos": 2256, "reached": True}
            return super().call(cmd, **kw)

    cls = cc.make_client_class(Jaws)
    setup.co.hold_pose("right", [200.0])
    c = cls(lambda ev: None, "left")
    assert c.call("gripper", goal=2256)["ok"] and c.raw is not None      # the arm reading stays the last full one
    assert c.call("move", goal=raw(-150))["ok"]
    for bad in (None, {}, {"ok": True}, {"pos": None}, {"pos": [1, 2]}):
        c._remember(bad)


def miss(monkeypatch, n):
    """The right arm's next n moves end in a settle miss."""
    left, old = [n], FakeClient.call

    def call(self, cmd, **kw):
        r = old(self, cmd, **kw)
        if cmd == "move" and left[0] > 0:
            left[0] -= 1
            return {"ok": False, "stop": True, "reason": "did not settle within tolerance: shoulder_pan -5", "pos": r["pos"]}
        return r
    monkeypatch.setattr(FakeClient, "call", call)


def test_a_settle_miss_stops_the_other_arm_unless_its_recovery_is_running(setup, monkeypatch):
    setup.gt.SETTLE_MISS = "did not settle within tolerance"
    c = setup.cls(lambda ev: None, "left")
    setup.co.hold_pose("right", [200.0])
    miss(monkeypatch, 2)
    c.defer_settle = True
    assert c.call("move", goal=raw(-150))["stop"] and setup.co.stopped is None
    assert setup.co.last_q["left"][0] == -150.0 and setup.co.res["left"] is None   # the other arm sees it standing there
    c.defer_settle = False
    assert c.call("move", goal=raw(-140))["stop"] and setup.co.stopped[0] == "left"
    setup.co.clear_stop()
    c.stop_others("retries used")
    assert setup.co.stopped == ("left", "retries used")


def test_any_other_stop_reaches_the_other_arm_also_during_a_recovery(setup, monkeypatch):
    setup.gt.SETTLE_MISS = "did not settle within tolerance"
    c = setup.cls(lambda ev: None, "left")
    setup.co.hold_pose("right", [200.0])
    monkeypatch.setattr(FakeClient, "call", lambda self, cmd, **kw: {"ok": False, "stop": True, "pos": raw(-150),
                                                                    "reason": "operator pressed Enter"})
    c.raw, c.defer_settle = raw(-200), True
    assert c.call("move", goal=raw(-150))["stop"] and setup.co.stopped[0] == "left"
