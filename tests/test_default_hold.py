"""Default position held by the motors (2026-12-16). Fake motor server, nothing real is opened."""
import json
import time
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import default_hold as dh
from scripts import default_pose as dp
from scripts import grasp_tile as gt
from scripts import hu_push
from scripts import web_motion as wm
from scripts.real_arm_model import RealArmModel

DEFAULT = {"left": dict(shoulder_pan=1467, shoulder_lift=2189, elbow_flex=1741, wrist_flex=1977, wrist_roll=2976),
           "right": dict(shoulder_pan=2510, shoulder_lift=1638, elbow_flex=2490, wrist_flex=2052, wrist_roll=2125)}


class Server:
    """What arm_server does with torque, and it sinks (here: complains) when torque goes off away from the fold."""
    made = []

    def __init__(self, log, arm="left", twin_feed=None):
        self.log, self.arm, self.torque, self.closed, self.calls, self.temp = log, arm, False, False, [], 38
        self.pos = dict(Server.start[arm], gripper=2062 if arm == "left" else 1925)
        self.p = SimpleNamespace(pid=90000 + len(Server.made))
        self.hello = dict(ok=True, pos=dict(self.pos), ranges=dict(gripper=[2047, 3048]), streaming=None)
        self.off_at = None
        Server.made.append(self)

    def call(self, cmd, **kw):
        assert not self.closed
        self.calls.append(cmd)
        if cmd == "enable":
            assert not self.torque, "already has torque enabled"
            self.torque = True
        if cmd == "move":
            assert self.torque
            self.pos.update({j: v + (9 if j == "elbow_flex" else 0) for j, v in kw["goal"].items()})     # sag
        if cmd == "temps":
            return dict(ok=True, temps={j: self.temp for j in self.pos})
        if cmd == "release":
            self.torque, self.off_at = False, dict(self.pos)
            return dict(ok=True, released=True)
        return dict(ok=True, pos=dict(self.pos))

    def stop(self):
        pass

    def close(self):
        self.closed = True
        if self.torque:
            self.off_at = dict(self.pos)


@pytest.fixture
def web(tmp_path, monkeypatch):
    Server.made, Server.start = [], {a: dict(dh.FOLDED[a]) for a in dh.FOLDED}
    n = iter(range(1000))

    def runs_dir():
        d = tmp_path / f"r{next(n)}"
        d.mkdir()
        return d
    monkeypatch.setattr(gt, "ArmClient", Server)
    monkeypatch.setattr(gt, "runs_dir", runs_dir)
    monkeypatch.setattr(dp, "get", lambda arm: dict(DEFAULT[arm]))
    monkeypatch.setattr(wm, "other_arm_processes", lambda: [f"{s.p.pid} python arm_server.py" for s in Server.made if not s.closed])
    monkeypatch.setattr(wm, "STATE", tmp_path / "state.json")
    monkeypatch.setattr(wm.WebMotion, "_model", lambda self, arm: RealArmModel(arm=arm))
    monkeypatch.setattr(wm, "grasp_approved", lambda arm: (True, ""))
    monkeypatch.setattr(hu_push, "OtherArm", lambda *a: SimpleNamespace(check_path=lambda *a, **k: None, check=lambda *a, **k: None))
    feed = SimpleNamespace(get=lambda: (None, 0))
    m = wm.WebMotion(SimpleNamespace(feedback=None, feeds=dict(rgb=feed, left=feed, right=feed),
                                     pickup_check=SimpleNamespace(survey=dict(calibration="s"))))
    m.closed.set()                       # the test steps the watchers itself
    time.sleep(0.01)
    yield m


def go(m, action, arm):
    m.status()
    m.command(dict(action=action, arm=arm, ack=True))
    m.job.join(20)
    assert m.job.finished
    return m.job


def near(pos, goal):
    return max(abs(pos[j] - goal[j]) for j in gt.ARM) < 20


def test_the_default_position_is_held_then_folded_before_torque_goes_off(web):
    job = go(web, "go_default", "left")
    s, = Server.made
    assert job.completed and s.torque and not s.closed and near(s.pos, DEFAULT["left"])
    assert web.status()["holding"]["left"] and not web.status()["holding"]["right"]
    with pytest.raises(ValueError, match="Fold"):
        web.command(dict(action="save_default", arm="left"))
    go(web, "fold", "left")
    assert Server.made == [s] and s.closed and s.calls.count("enable") == 1
    assert near(s.off_at, dh.FOLDED["left"]) and web.status()["holding"]["left"] is None


def test_the_other_arm_still_runs_and_both_can_be_held(web):
    go(web, "go_default", "left")
    go(web, "go_default", "right")
    a, b = Server.made
    assert a.torque and b.torque and a.arm == "left" and b.arm == "right"


def test_going_again_and_again_does_not_drift_and_never_lets_go(web):
    for _ in range(6):
        go(web, "go_default", "left")
    s, = Server.made
    assert s.torque and near(s.pos, DEFAULT["left"]) and "release" not in s.calls


def test_a_run_that_ends_where_it_started_gives_the_arm_back_held(web):
    go(web, "go_default", "left")
    s, = Server.made

    class Trip(dh.Holds, wm._BrowserGate, gt.Grasp):
        fail = None

        def sequence(self):
            self.client = self.motor_client()
            if self.fail == "plan":
                raise gt.Halt("no path")
            r = self.check(self.client.call("enable"), "torque on")
            self.torque_on = True
            self.rest = {j: r["pos"][j] for j in gt.ARM}
            self.move(self.poses["hover_test"]["raw"], "out")
            if self.fail == "hot":
                raise gt.AutoReturn("warm")
            self.move(self.rest, "move to rest")
            self.release()
    for fail in (None, "plan", "hot", None, None):
        args = SimpleNamespace(dry_run=False, arm="left", selected=None, direct=True, auto=True)
        job = Trip(args, RealArmModel(arm="left"), None, (web.server.feeds["rgb"],) * 2)
        job.fail, web.job = fail, job
        web._launch_job(job)
        job.join(20)
        assert job.finished and not job.torque_on and s.torque and not s.closed, fail
        assert web.holds["left"].active and near(s.pos, DEFAULT["left"])
    assert s.calls.count("enable") == 1 and "release" not in s.calls


def test_it_folds_by_itself_when_warm_or_the_page_stays_closed(web, monkeypatch):
    for case in ("warm", "closed"):
        go(web, "go_default", "left")
        s = Server.made[-1]
        hold = web.holds["left"]
        hold.since -= 3600                     # an hour with the page open is fine
        assert hold.due(time.monotonic()) is None
        if case == "warm":
            s.temp = dh.HOT_C
            assert "temperature" in hold.due(time.monotonic())
        else:
            assert "page was closed" in hold.due(time.monotonic() - dh.AWAY_S - 1)
        web.last_poll = time.monotonic() - dh.AWAY_S - 1
        ticks = iter([False, True])
        web.closed = SimpleNamespace(wait=lambda s: next(ticks))
        web._hold_watch()
        web.job.join(20)
        assert s.closed and near(s.off_at, dh.FOLDED["left"]), case


def test_closing_the_website_folds_first(web):
    go(web, "go_default", "left")
    go(web, "go_default", "right")
    import threading
    web.closed = threading.Event()
    web.close()
    for s in Server.made:
        assert s.closed and near(s.off_at, dh.FOLDED[s.arm])


def test_release_by_the_operator_after_a_stop_is_still_a_real_release(web):
    go(web, "go_default", "left")
    s, = Server.made
    job = wm.WebGoDefault.__new__(wm.WebGoDefault)
    job.holder, job.arm, job.pos_raw, job.say = web.holds["left"], "left", DEFAULT["left"], lambda *a: None
    job.client, job.let_go, job.torque_on = web.holds["left"].take(lambda e: None), True, True
    job.release()
    assert not s.torque and not job.torque_on


def test_real_paths_between_the_fold_and_the_default_are_clear():
    for arm, other in (("left", "right"), ("right", "left")):
        m, o = RealArmModel(arm=arm), RealArmModel(arm=other)
        hover = json.loads((gt.WS / gt.POSES_BY_ARM[arm]).read_text())["hover_test"]["raw"]
        for theirs in (DEFAULT[other], dh.FOLDED[other]):
            avoid = hu_push.OtherArm(m, o, theirs)
            for a, b in ((dh.folded(arm), DEFAULT[arm]), (DEFAULT[arm], dh.folded(arm))):
                assert len(dp.route(m, a, b, hover, avoid)) == 1
        ranges = json.loads((gt.WS / gt.MOTION_BY_ARM[arm]).read_text())["validated_ranges_raw"]
        assert all(ranges[j][0] <= v <= ranges[j][1] for j, v in dh.folded(arm).items())


def test_an_arm_that_sank_low_rises_to_the_fold_first(web):
    """Left arm as it lay on 2026-12-16 23:29, jaws 41 mm up: both other ways were refused."""
    low = dict(shoulder_pan=1473, shoulder_lift=1653, elbow_flex=2817, wrist_flex=1985, wrist_roll=2977)
    m, o = RealArmModel(arm="left"), RealArmModel(arm="right")
    hover = json.loads((gt.WS / gt.POSES_BY_ARM["left"]).read_text())["hover_test"]["raw"]
    with pytest.raises(ValueError, match="No clear way"):
        dp.route(m, low, DEFAULT["left"], hover)
    legs = dp.route(m, low, DEFAULT["left"], hover, None, dh.folded("left"))
    assert [g for g, _ in legs] == [dh.folded("left"), DEFAULT["left"]]
    qs = [m.q({j: low[j] + (legs[0][0][j] - low[j]) * u for j in gt.ARM}) for u in np.linspace(0, 1, 20)]
    assert (np.diff([m.tip(q)[2] for q in qs]) > 0).all()
    Server.start = {"left": low}
    go(web, "go_default", "left")
    s, = Server.made
    assert s.torque and near(s.pos, DEFAULT["left"]) and web.status()["holding"]["left"]


def test_ctrl_c_does_not_reach_the_motor_server(tmp_path, monkeypatch):
    """Real drop 2026-12-17 00:06. A real child process, and SIGINT to the whole terminal group of its parent."""
    import os
    import signal
    import subprocess
    import sys
    import textwrap
    (tmp_path / "scripts").mkdir()
    run = tmp_path / "scripts/run.sh"
    run.write_text("#!/usr/bin/env bash\nexec " + sys.executable + " " + str(tmp_path / "server.py") + "\n")
    run.chmod(0o755)
    (tmp_path / "server.py").write_text(textwrap.dedent("""
        import json, sys
        print(json.dumps(dict(id=0, ok=True)), flush=True)
        for line in sys.stdin:
            print(json.dumps(dict(id=json.loads(line)["id"], ok=True)), flush=True)
    """))
    parent = textwrap.dedent(f"""
        import sys, time
        from pathlib import Path
        from scripts import grasp_tile as gt
        gt.WS = Path({str(tmp_path)!r})
        c = gt.ArmClient(lambda e: None, "left")
        print("up", flush=True)
        try:
            time.sleep(20)
        except KeyboardInterrupt:
            time.sleep(0.3)
            print("alive" if c.call("positions")["ok"] else "dead", flush=True)
        c.close()
    """)
    p = subprocess.Popen([sys.executable, "-c", parent], stdout=subprocess.PIPE, text=True, start_new_session=True,
                         cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    assert p.stdout.readline().strip() == "up"
    os.killpg(p.pid, signal.SIGINT)
    assert p.stdout.readline().strip() == "alive"
    assert p.wait(10) == 0


# Both arms to their saved positions at the same time (2026-12-18) ----------------------------------------------------
def coordinated(m, monkeypatch, slow_s=0.15):
    """The website with a real coordinator (real clock, the arms' models). The fake motor clients do not ask it, so
    the launch only activates the arm, as _coordinate_launch does once its checks pass. Each move takes slow_s."""
    from scripts import arm_coordinator as ac
    m.two_arm = True
    m.co = ac.Coordinator({a: RealArmModel(arm=a) for a in ("left", "right")}, clock_fn=time.monotonic)
    monkeypatch.setattr(m, "_coordinate_launch", lambda job: m.co.activate(job.arm))
    moves = []
    real_call = Server.call

    def call(self, cmd, **kw):
        if cmd == "move":
            t0 = time.monotonic()
            time.sleep(slow_s)
            moves.append((self.arm, t0, time.monotonic()))
        return real_call(self, cmd, **kw)
    monkeypatch.setattr(Server, "call", call)
    return moves


def go_both(m, action="go_default_both"):
    m.status()
    m.command(dict(action=action, ack=True))
    m.job.join(20)
    assert m.job.finished
    return m.job


def test_both_arms_move_at_the_same_time_and_end_held(web, monkeypatch):
    moves = coordinated(web, monkeypatch)
    job = go_both(web)
    assert job.completed and job.mode == "default-both" and job.arm == "both"
    a, b = sorted(Server.made, key=lambda s: s.arm)
    assert a.arm == "left" and b.arm == "right"
    assert a.torque and b.torque and near(a.pos, DEFAULT["left"]) and near(b.pos, DEFAULT["right"])
    st = web.status()
    assert st["holding"]["left"] and st["holding"]["right"] and st["job"]["completed"] and not st["job"]["torque_on"]
    left = [(t0, t1) for arm, t0, t1 in moves if arm == "left"]
    right = [(t0, t1) for arm, t0, t1 in moves if arm == "right"]
    assert left and right
    spans = [(min(t0 for t0, _ in x), max(t1 for _, t1 in x)) for x in (left, right)]
    assert max(a for a, _ in spans) < min(b for _, b in spans), f"the two arms move at the same time: {spans}"
    assert web.co.state.get("left") != "active" and web.co.state.get("right") != "active"


def test_held_arms_are_taken_over_and_stay_held(web, monkeypatch):
    go(web, "go_default", "left")
    go(web, "go_default", "right")
    made = list(Server.made)
    coordinated(web, monkeypatch)
    job = go_both(web)
    assert job.completed and Server.made == made                   # no new motor server: the held ones were taken
    assert all(s.torque and s.calls.count("enable") == 1 and "release" not in s.calls for s in made)
    st = web.status()
    assert st["holding"]["left"] and st["holding"]["right"]


def test_both_at_once_needs_the_coordinator_and_both_saved_positions(web, monkeypatch):
    web.status()
    with pytest.raises(ValueError, match="two-arm-coordinator"):
        web.command(dict(action="go_default_both", ack=True))
    coordinated(web, monkeypatch)
    monkeypatch.setattr(dp, "get", lambda arm: dict(DEFAULT[arm]) if arm == "left" else None)
    with pytest.raises(ValueError, match="right arm"):
        web.command(dict(action="go_default_both", ack=True))
    with pytest.raises(ValueError, match="acknowledged"):
        web.command(dict(action="go_default_both"))
    assert Server.made == [] and web.job is None


def test_a_stop_stops_both_arms(web, monkeypatch):
    coordinated(web, monkeypatch, slow_s=0.4)
    web.status()
    web.command(dict(action="go_default_both", ack=True))
    job = web.job
    deadline = time.monotonic() + 10
    while len([s for s in job.subs if s.torque_on]) < 2 and time.monotonic() < deadline:
        web.status()
        time.sleep(0.02)
    job.request_stop()
    deadline = time.monotonic() + 10
    while not all(s.prompt for s in job.subs if not s.finished) and time.monotonic() < deadline:
        web.status()
        time.sleep(0.02)
    assert len(job.subs) == 2 and not job.completed
    assert all(job.halted(s) for s in job.subs), "both arms hold where they are and ask r or h"
    for s in job.subs:                       # the operator answers each held arm
        if not s.finished:
            s.keys.put("r")
    job.join(20)
    assert job.finished and not job.completed


def test_the_coordinator_checks_both_moving_paths_and_lets_them_run_together(web, monkeypatch):
    """The real coordinated client over the fake motor server: every move of both arms is checked by the coordinator
    (the arms' real models and collision shapes) against the other arm's reserved path. From the folded arms to the
    saved defaults neither waits and nothing is refused."""
    from scripts import arm_coordinator as ac
    from scripts import coordinated_client as cc
    real = next(v for o, n, v in monkeypatch._setattr if o is hu_push and n == "OtherArm")
    monkeypatch.setattr(hu_push, "OtherArm", real)                   # real collision shapes, not the fixture's stub
    for k in ("co", "model_of", "real_client", "gt"):
        monkeypatch.setattr(cc.Setup, k, getattr(cc.Setup, k))      # put back after the test
    co = ac.Coordinator({a: RealArmModel(arm=a) for a in ("left", "right")}, clock_fn=time.monotonic)
    cc.install(gt, co, lambda a: co.models[a])                        # gt.ArmClient is put back by the fixture
    web.two_arm, web.co = True, co
    checked = []
    begin = co.begin

    def counted(arm, times, qs, what=""):
        checked.append((arm, what))
        return begin(arm, times, qs, what)
    monkeypatch.setattr(co, "begin", counted)
    job = go_both(web)
    assert job.completed, job.status
    assert {a for a, _ in checked} == {"left", "right"}
    assert not [e for e in co.events if e.get("kind") in ("wait", "refused")], co.events
    st = web.status()
    assert st["holding"]["left"] and st["holding"]["right"]
    checked.clear()
    job = go_both(web, "fold_both")                                   # and folding back from there, also together
    assert job.completed, job.status
    assert {a for a, _ in checked} == {"left", "right"}
    assert not [e for e in co.events if e.get("kind") in ("wait", "refused")], co.events
    assert all(not s.torque and near(s.off_at, dh.FOLDED[s.arm]) for s in Server.made)


def test_both_held_arms_fold_together_and_torque_goes_off(web, monkeypatch):
    """2026-12-18 operator: "add both arm return torgue button that also run together"."""
    go(web, "go_default", "left")
    go(web, "go_default", "right")
    made = list(Server.made)
    moves = coordinated(web, monkeypatch)
    job = go_both(web, "fold_both")
    assert job.completed and job.mode == "fold-both" and job.arm == "both"
    assert Server.made == made                                       # the held connections were taken over
    for s in made:
        assert not s.torque and near(s.off_at, dh.FOLDED[s.arm]), s.arm
    st = web.status()
    assert st["holding"]["left"] is None and st["holding"]["right"] is None and not st["job"]["torque_on"]
    spans = [(min(t0 for a, t0, _ in moves if a == arm), max(t1 for a, _, t1 in moves if a == arm)) for arm in ("left", "right")]
    assert max(a for a, _ in spans) < min(b for _, b in spans), f"the two arms fold at the same time: {spans}"


def test_fold_both_needs_the_coordinator(web):
    web.status()
    with pytest.raises(ValueError, match="two-arm-coordinator"):
        web.command(dict(action="fold_both", ack=True))
    assert Server.made == [] and web.job is None
