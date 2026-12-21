"""Offline checks of the website's guide: default position, Pick now, readiness, hu steps. No motors, no serial."""

import json
import time
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import default_pose as dp
from scripts import grasp_tile as gt
from scripts import hu_push
from scripts import motion_guide as mg
from scripts import web_motion as wm
from tests.test_web_motion import bare_job, motion

REST = {"left": dict(zip(gt.ARM, (2079, 1201, 2830, 1977, 2914))),
        "right": dict(zip(gt.ARM, (2138, 969, 3138, 1898, 2048)))}


@pytest.fixture
def files(tmp_path, monkeypatch):
    monkeypatch.setattr(dp, "FILE", tmp_path / "default_pose.json")
    monkeypatch.setattr(wm, "STATE", tmp_path / "state.json")
    monkeypatch.setattr(wm, "other_arm_processes", lambda: [])
    monkeypatch.setattr(wm, "grasp_approved", lambda arm: (True, ""))
    monkeypatch.setattr(gt, "runs_dir", lambda: tmp_path)
    return tmp_path


def test_default_is_saved_only_inside_the_approved_range(files):
    dp.save("right", read=lambda arm: dict(REST["right"], gripper=1925))
    assert dp.get("right") == REST["right"] and dp.get("left") is None
    hi = gt.RealArmModel(arm="right").ranges["elbow_flex"][1]
    with pytest.raises(ValueError, match="outside its approved range.*elbow_flex"):
        dp.save("right", read=lambda arm: dict(REST["right"], elbow_flex=hi + 20, gripper=1925))
    assert dp.get("right") == REST["right"]


def test_default_is_dropped_after_a_recalibration(files, monkeypatch):
    dp.save("left", read=lambda arm: dict(REST["left"], gripper=2062))
    monkeypatch.setattr(dp, "calibration_key", lambda arm: {"shoulder_pan": [0, 1, 2]})
    assert dp.get("left") is None


def test_route_is_empty_at_the_goal_and_refuses_the_table():
    m = gt.RealArmModel(arm="right")
    hover = json.loads((gt.WS / gt.POSES_BY_ARM["right"]).read_text())["hover_test"]["raw"]
    assert dp.route(m, REST["right"], REST["right"], hover) == []
    legs = dp.route(m, hover, REST["right"], hover)
    assert legs[-1][0] == REST["right"]
    low = SimpleNamespace(q=lambda r: r, path_minima=lambda a, b: (0.010, 0.010))
    with pytest.raises(ValueError, match="No clear way"):
        dp.route(low, REST["right"], hover, hover)


def test_default_moves_are_refused_while_something_runs(files):
    m = motion(bare_job(files))      # an unfinished run
    for body in (dict(action="save_default", arm="left"), dict(action="go_default", arm="left", ack=True),
                 dict(action="hu_fold", arm="left", ack=True)):
        dp.FILE.write_text(json.dumps({"left": dict(raw=REST["left"], time="t",
                                                    calibration=dp.calibration_key("left"))}))
        m.server.survey = None
        m._model = lambda arm: gt.RealArmModel(arm=arm)
        with pytest.raises(ValueError, match="still active"):
            m.command(body)
    for bad in (dict(action="go_default", arm="left"), dict(action="go_default", arm="both", ack=True),
                dict(action="save_default", arm="left", raw=1), dict(action="hu_fold", arm="left", ack=1)):
        with pytest.raises(ValueError, match="Expected arm"):
            m.command(bad)
    m.closed.set()


def test_go_default_needs_a_saved_position(files):
    m = motion(None)
    with pytest.raises(ValueError, match="No default position saved"):
        m.command(dict(action="go_default", arm="left", ack=True))
    m.closed.set()


class FakeArm:
    def __init__(self, log, arm):
        self.pos, self.sent = dict(START, gripper=1925), []
        self.hello = dict(ok=True, pos=dict(self.pos), ranges={"gripper": [1918, 2567]})
        self.p = SimpleNamespace(pid=1)

    def call(self, cmd, **kw):
        self.sent.append(cmd)
        if cmd == "move":
            self.pos.update(kw["goal"])
        return dict(ok=True, pos=dict(self.pos), temps={}, released=True)

    def stop(self):
        pass

    close = stop


START = {}


@pytest.mark.parametrize("action", ["go_default", "hu_fold"])
def test_one_press_drives_the_arm_and_only_the_default_position_stays_held(files, monkeypatch, action):
    START.update(REST["right"])
    dp.FILE.write_text(json.dumps({"right": dict(raw=dict(REST["right"], shoulder_pan=1800), time="t",
                                                 calibration=dp.calibration_key("right"))}))
    monkeypatch.setattr(gt, "ArmClient", FakeArm)
    m = motion(None)
    feed = SimpleNamespace(get=lambda: (None, 0), recent=lambda: ())
    m.server.feeds = dict(rgb=feed, right=feed, left=feed)
    m._model = lambda arm: gt.RealArmModel(arm=arm)
    m.command(dict(action=action, arm="right", ack=True))
    for _ in range(400):
        m.status()                       # the page keeps polling
        if m.job.finished:
            break
        time.sleep(0.05)
    assert m.job.completed and not m.job.torque_on, m.job.status
    want = dp.get("right") if action == "go_default" else hu_push.park_raw(gt.RealArmModel(arm="right"))
    held = m.holds["right"].client           # 2026-12-16: the motors stay on at the default position
    assert (held is not None) == (action == "go_default")
    arm = held or m.job.client
    assert all(abs(arm.pos[j] - want[j]) <= 1 for j in gt.ARM)
    assert ("release" in arm.sent) == (action == "hu_fold") and ("right" in m.hu_parked) == (action == "hu_fold")
    m.closed.set()


def test_pick_now_skips_only_the_first_continue(tmp_path):
    j = bare_job(tmp_path)
    j.a.direct, j.log = True, lambda e: None
    assert j.gate("Press c to switch torque on") == "c"
    j.stop_requested = True
    with pytest.raises(gt.Halt):
        j.gate("Press c to switch torque on")


def test_pick_now_is_refused_until_planning_is_ready(files, monkeypatch):
    m = motion(None)
    monkeypatch.setattr(m, "grasp_unlocked", lambda arm="left": True)
    monkeypatch.setattr(m, "_readiness", lambda arm: dict(ready=False, checks=[
        dict(name="Depth and tile check", state="wait", text="Loading")]))
    body = dict(action="start", arm="right", pin=[1, 1], layer="upper", mode="grasp", ack=True, auto=True, direct=True)
    with pytest.raises(ValueError, match="Not ready to pick: Depth and tile check"):
        m.command(body)
    with pytest.raises(ValueError, match="without pauses"):
        m.command(dict(body, auto=False))
    m.closed.set()


def test_progress_follows_the_run():
    p = mg.Progress(mg.steps_for("grasp", "right"))
    assert p.view()["step"] == -1
    p.note("Moving to hover_test")
    p.note("Moving above the tile")
    v = p.view()
    assert v["step"] == 1 and 0 < v["left_s"] <= sum(s["seconds"] for s in v["steps"][1:])
    p.note("Moving to hover_test")       # never backwards
    assert p.view()["step"] == 1 and p.view(finished=True)["left_s"] == 0


def test_readiness_counts_down_and_names_what_is_missing():
    frame = np.zeros((2, 2, 3), np.uint8)
    feed = SimpleNamespace(recent=lambda: ((frame, time.monotonic()),))
    now = time.monotonic()
    hub = SimpleNamespace(latest=dict(stamp=time.monotonic_ns()), first_row=now - 6, perception_status=None)
    ov = SimpleNamespace(worker_status=dict(moge="loading", sam="loading"), latest=None, error=None, fresh=lambda: None)
    s = SimpleNamespace(feeds=dict(rgb=feed, depth=feed, right=feed), live_yolo=SimpleNamespace(server=hub), overhead=ov)
    r = mg.readiness(s, "right", dict(state="ready"), True)
    assert not r["ready"] and 12 <= r["eta_s"] <= 15
    ov.worker_status, ov.latest, ov.fresh = dict(moge="ready", sam="ready"), dict(time=now), lambda: (1, 1)
    assert mg.readiness(s, "right", dict(state="ready"), True)["ready"]
    s.feeds.pop("depth")
    r = mg.readiness(s, "right", dict(state="ready"), True)
    assert not r["ready"] and "overhead depth" in r["checks"][0]["text"]


def test_hu_guide_walks_through_both_arms():
    plan = dict(state="ready", time="t", first="left", left=["H01"], right=["H07"], order={})
    now = lambda **k: next(r for r in mg.hu_guide(plan, k.get("parked", {}), k.get("unlocked", {}), k.get("done", ()),
                                                  k.get("folded", ()), k.get("saved", ())) if r["state"] == "now")
    assert now()["body"] == dict(action="hu_fold", arm="right", ack=True)
    assert now(parked={"right": True})["body"]["mode"] == "hu-dry"
    assert now(parked={"right": True}, unlocked={"left": True})["body"]["mode"] == "hu"
    assert now(done={"H01"}, unlocked={"left": True})["body"] == dict(action="hu_fold", arm="left", ack=True)
    end = dict(done={"H01", "H07"}, folded={"left", "right"})
    assert now(**end, saved={"right"})["body"] == dict(action="go_default", arm="right", ack=True)
    assert now(**end)["body"]["action"] == "hu_park"
    assert all(r["state"] == "done" for r in mg.hu_guide(plan, {}, {}, {"H01", "H07"}))
