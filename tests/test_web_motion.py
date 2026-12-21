"""Offline checks of the browser motion bridge. No cameras, serial ports or motors."""

import json
import queue
import threading
import time
from types import SimpleNamespace
from unittest import mock

import pytest

from scripts import grasp_tile as gt
from scripts import web_motion as wm


@pytest.fixture(autouse=True)
def own_state(tmp_path, monkeypatch):
    """Never the operator's real unlock state or open questions."""
    monkeypatch.setattr(wm, "STATE", tmp_path / "state.json")


def bare_job(tmp_path):
    """A WebGrasp without cameras or a motor server, waiting at gates."""
    j = wm.WebGrasp.__new__(wm.WebGrasp)
    j.a = SimpleNamespace(auto=False, dry_run=True)
    j.keys = queue.Queue()
    j.stop_requested = False
    j.torque_on = False
    j.extended = False
    j.prompt = None
    j.prompt_keys = ()
    j.prompt_id = None
    j.gate_started = None
    j.hold_limit_active = False
    j.client = None
    j.finished = False
    j.completed = False
    j.mode = "dry"
    j.arm = "left"
    j.status = "test"
    j.temps = {}
    j.offset_mm = None
    j.out = tmp_path
    j.events = []
    return j


def motion(job=None, poll_age=0.0):
    server = SimpleNamespace(pickup_check=SimpleNamespace(survey={"calibration": "survey"}))
    m = wm.WebMotion(server)
    m.job = job
    m.last_poll = time.monotonic() - poll_age
    return m


def open_gate(job):
    result = {}
    t = threading.Thread(target=lambda: result.setdefault("key", job.gate("Press c")), daemon=True)
    t.start()
    for _ in range(100):
        if job.prompt and job.prompt_id:
            break
        time.sleep(0.01)
    return t, result


def test_queued_presses_never_pass_a_new_prompt(tmp_path):
    j = bare_job(tmp_path)
    j.keys.put("c")
    j.keys.put("c")
    t, result = open_gate(j)
    t.join(0.3)
    assert t.is_alive() and "key" not in result
    j.keys.put("c")
    t.join(1)
    assert result["key"] == "c"


def test_browser_key_needs_the_open_prompt_id(tmp_path):
    j = bare_job(tmp_path)
    m = motion(j)
    with pytest.raises(ValueError):
        m.command(dict(action="key", key="c", prompt_id="old"))
    t, result = open_gate(j)
    first = j.prompt_id
    with pytest.raises(ValueError):
        m.command(dict(action="key", key="c", prompt_id="stale"))
    with pytest.raises(ValueError):
        m.command(dict(action="key", key="r", prompt_id=first))  # not offered at this prompt
    m.command(dict(action="key", key="c", prompt_id=first))
    t.join(1)
    assert result["key"] == "c"
    # A retry of the same press can not answer the next prompt.
    t2, result2 = open_gate(j)
    with pytest.raises(ValueError):
        m.command(dict(action="key", key="c", prompt_id=first))
    t2.join(0.3)
    assert t2.is_alive()
    j.keys.put("c")
    t2.join(1)
    m.closed.set()


def test_stop_reaches_the_motor_server_at_once(tmp_path):
    j = bare_job(tmp_path)
    j.client = mock.Mock()
    j.torque_on = True
    j.say = mock.Mock()
    m = motion(j)
    m.command({"action": "stop"})
    j.client.stop.assert_called_once()
    assert j.stop_requested
    m.closed.set()


def test_lost_heartbeat_stops_an_active_run(tmp_path):
    j = bare_job(tmp_path)
    j.client = mock.Mock()
    j.torque_on = True
    j.say = mock.Mock()
    m = motion(j, poll_age=wm.HEARTBEAT_S + 1)
    for _ in range(50):
        if j.client.stop.called:
            break
        time.sleep(0.05)
    j.client.stop.assert_called_once()
    time.sleep(0.5)
    j.client.stop.assert_called_once()  # once per loss, not repeatedly
    m.status()  # page back: next loss stops again
    m.closed.set()


def test_idle_page_without_a_run_never_stops_anything(tmp_path):
    j = bare_job(tmp_path)
    j.finished = True
    j.client = mock.Mock()
    m = motion(j, poll_age=10)
    time.sleep(0.5)
    j.client.stop.assert_not_called()
    m.closed.set()


def finished_dry(m, out, arm="left", mode="dry"):
    out.mkdir(exist_ok=True)
    j = bare_job(out)
    j.arm, j.mode, j.finished, j.completed = arm, mode, True, True
    m.job = j
    return j


def test_dry_run_question_survives_another_run_and_a_restart(tmp_path, monkeypatch):
    """2026-12-16: the left dry run's question vanished when the next job started, so the left arm stayed locked."""
    monkeypatch.setattr(wm, "STATE", tmp_path / "state.json")
    m = motion(None)
    finished_dry(m, tmp_path / "a")
    m.status()
    other = bare_job(tmp_path)          # another run takes over the dashboard's one job
    other.arm, other.mode = "right", "default"
    m.job = other
    assert [e["run"] for e in m.status()["reviews"]] == [str(tmp_path / "a")]
    m.closed.set()
    m = motion(None)                    # the dashboard was restarted
    assert [(e["arm"], e["kind"]) for e in m.status()["reviews"]] == [("left", "dry")]
    with pytest.raises(ValueError, match="No completed dry run"):
        m.command(dict(action="review", run=str(tmp_path / "b"), centred=True))
    with pytest.raises(ValueError, match="No open question"):
        m.command(dict(action="review_picture", run="/etc"))
    assert not m.grasp_unlocked("left")
    m.command(dict(action="review", run=str(tmp_path / "a"), centred=True))
    assert m.grasp_unlocked("left") and m.status()["reviews"] == []
    assert json.loads((tmp_path / "a/operator_review.json").read_text())["ok"] is True
    m.closed.set()


def test_dry_run_answer_no_and_another_survey_do_not_unlock(tmp_path, monkeypatch):
    monkeypatch.setattr(wm, "STATE", tmp_path / "state.json")
    m = motion(None)
    finished_dry(m, tmp_path / "a")
    m.status()
    m.server.pickup_check.survey["calibration"] = "moved camera"
    assert m.status()["reviews"] == []
    with pytest.raises(ValueError, match="No completed dry run"):
        m.command(dict(action="review", run=str(tmp_path / "a"), centred=True))
    m.server.pickup_check.survey["calibration"] = "survey"
    m.command(dict(action="review", run=str(tmp_path / "a"), centred=False))
    assert not m.grasp_unlocked("left") and m.status()["reviews"] == []
    m.closed.set()


def test_unfinished_dry_run_asks_nothing(tmp_path, monkeypatch):
    monkeypatch.setattr(wm, "STATE", tmp_path / "state.json")
    m = motion(None)
    for name, v in (("completed", False), ("finished", False), ("torque_on", True)):
        j = finished_dry(m, tmp_path / name)
        setattr(j, name, v)
        assert m.status()["reviews"] == []
    m.closed.set()


def test_second_run_and_locked_grasp_are_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(wm, "STATE", tmp_path / "state.json")
    j = bare_job(tmp_path)
    m = motion(j)
    with pytest.raises(ValueError, match="locked"):
        m.command(dict(action="start", arm="left", target="t", mode="grasp", ack=True))
    with pytest.raises(ValueError, match="still active"):
        m.command(dict(action="start", arm="left", target="t", mode="dry", ack=True))
    with pytest.raises(ValueError, match="acknowledged"):
        m.command(dict(action="start", arm="left", target="t", mode="dry", ack=False))
    with pytest.raises(ValueError, match="acknowledged"):  # the arm must be named
        m.command(dict(action="start", target="t", mode="dry", ack=True))
    with pytest.raises(ValueError, match="left or right"):
        m.command(dict(action="start", arm="both", target="t", mode="dry", ack=True))
    m.closed.set()


def test_confirmed_dry_run_unlocks_grasp_for_that_survey_only(tmp_path, monkeypatch):
    monkeypatch.setattr(wm, "STATE", tmp_path / "state.json")
    j = bare_job(tmp_path)
    j.finished = True
    j.completed = True
    m = motion(j)
    assert m.status()["job"]["review_pending"]
    m.command(dict(action="review", run=str(tmp_path), centred=True))
    assert m.grasp_unlocked()
    assert not m.status()["job"]["review_pending"]
    m.server.pickup_check.survey["calibration"] = "moved camera"
    assert not m.grasp_unlocked()
    m.closed.set()


@pytest.mark.parametrize("arm", ["left", "right"])
def test_motor_server_is_the_named_arm_never_the_shell_one(monkeypatch, arm):
    seen = {}

    class FakePopen:
        def __init__(self, cmd, **kw):
            seen.update(kw)
            self.stdin = mock.Mock()
            self.stdout = mock.Mock()
            self.stdout.readline.return_value = json.dumps({"id": 0, "ok": True}) + "\n"

    monkeypatch.setenv("SO101_ARM", "left" if arm == "right" else "right")
    monkeypatch.setattr(gt.subprocess, "Popen", FakePopen)
    gt.ArmClient(lambda ev: None, arm)
    assert seen["env"]["SO101_ARM"] == arm
    with pytest.raises(ValueError):
        gt.ArmClient(lambda ev: None, "both")


def test_start_after_a_confirm_dialog_needs_a_fresh_poll_first(tmp_path):
    m = motion(None, poll_age=3.0)  # the confirm() dialog paused polling
    with pytest.raises(ValueError, match="stale"):
        m.command(dict(action="start", arm="left", target="t", mode="dry", ack=True))
    m.status()  # what the page now does right after the dialog
    m.server.feedback = object()  # stop at the next check: the heartbeat passed
    with pytest.raises(ValueError, match="joint-feedback"):
        m.command(dict(action="start", arm="left", target="t", mode="dry", ack=True))
    m.closed.set()


def test_unlock_is_per_arm_and_old_state_counts_as_left(tmp_path, monkeypatch):
    monkeypatch.setattr(wm, "STATE", tmp_path / "state.json")
    (tmp_path / "state.json").write_text(json.dumps({"survey": "survey", "dry_run_ok": True}))
    j = bare_job(tmp_path)
    j.arm = "right"
    j.finished = True
    j.completed = True
    m = motion(j)
    assert m.grasp_unlocked("left") and not m.grasp_unlocked("right")
    with pytest.raises(ValueError, match="right arm dry run"):
        m.command(dict(action="start", arm="right", target="t", mode="grasp", ack=True))
    m.command(dict(action="review", run=str(tmp_path), centred=True))
    assert m.grasp_unlocked("right") and m.grasp_unlocked("left")
    assert m.status()["grasp_unlocked_by_arm"] == {"left": True, "right": True}
    m.closed.set()


def test_unapproved_grasp_section_is_refused_before_any_target_work(tmp_path, monkeypatch):
    ws = tmp_path / "ws"
    (ws / "configs/right").mkdir(parents=True)
    (ws / "configs/right/motion.json").write_text(json.dumps(
        {"multi_joint": {"approved": True}, "grasp": {"approved": False}}))
    monkeypatch.setattr(gt, "WS", ws)
    ok, why = wm.grasp_approved("right")
    assert not ok and "grasp section is not approved" in why
    m = motion(None)
    m.server.feedback = None
    m.server.feeds = {"rgb": object(), "right": object()}
    monkeypatch.setattr(wm, "other_arm_processes", lambda: [])
    with pytest.raises(ValueError, match="grasp section is not approved"):
        m.command(dict(action="start", arm="right", target="t", mode="dry", ack=True))
    (ws / "configs/right/motion.json").write_text(json.dumps(
        {"multi_joint": {"approved": True}, "grasp": {"approved": True}}))
    assert wm.grasp_approved("right") == (True, "")
    m.closed.set()


def test_grasp_reads_the_right_arm_poses_and_gripper(tmp_path, monkeypatch):
    ws = tmp_path / "ws"
    for rel in ("configs/poses.json", "configs/right/poses.json"):
        (ws / rel).parent.mkdir(parents=True, exist_ok=True)
        (ws / rel).write_text(json.dumps({"hover_test": {"raw": {"which": rel}}}))
    for rel, mm in (("configs/motion.json", 800), ("configs/right/motion.json", 400)):
        (ws / rel).write_text(json.dumps({"multi_joint": {"max_move_raw": mm}}))
    monkeypatch.setattr(gt, "WS", ws)
    monkeypatch.setattr(gt, "runs_dir", lambda: tmp_path)
    args = SimpleNamespace(dry_run=True, arm="right", selected=None)
    g = gt.Grasp(args, SimpleNamespace(arm="right"), None, (None, None))
    assert g.poses["hover_test"]["raw"]["which"] == "configs/right/poses.json"
    assert g.jaws_touch == gt.JAWS_TOUCH_BY_ARM["right"] != gt.JAWS_TOUCH
    assert g.max_move == 400
    with pytest.raises(ValueError, match="model is for the left arm"):
        gt.Grasp(args, SimpleNamespace(arm="left"), None, (None, None))


def test_long_moves_are_split_along_the_same_straight_path(tmp_path):
    g = gt.Grasp.__new__(gt.Grasp)
    g.stop_requested = False
    g.max_move = 400
    g.model = SimpleNamespace(q=lambda pos: pos)
    g.check_temps = lambda: None
    start = dict(shoulder_pan=1955, shoulder_lift=1211, elbow_flex=2603, wrist_flex=1855, wrist_roll=2195)
    goal = dict(shoulder_pan=1993, shoulder_lift=1493, elbow_flex=2589, wrist_flex=2686, wrist_roll=2049)
    g.pos_raw = dict(start)
    sent = []

    def call(cmd, goal, **kw):
        sent.append((dict(goal), kw))
        return {"ok": True, "pos": dict(goal)}

    g.client = SimpleNamespace(call=call)
    g.move(goal, "test")
    assert sent[-1] == (goal, {})
    assert all(kw == {"settle": False} for _, kw in sent[:-1])
    prev = start
    for wp, _ in sent:
        assert max(abs(wp[j] - prev[j]) for j in gt.ARM) <= 400 - gt.MOVE_SPLIT_MARGIN + 1
        s = (wp["wrist_flex"] - start["wrist_flex"]) / (goal["wrist_flex"] - start["wrist_flex"])
        for j in gt.ARM:  # on the straight joint path
            assert abs(wp[j] - (start[j] + s * (goal[j] - start[j]))) <= 1
        prev = wp
    sent.clear()
    g.move(goal, "contact descent", contact={"joints": [], "delta": 20})
    assert len(sent) == 1  # contact-checked moves are never split


def test_moves_within_the_limit_are_never_split():
    g = gt.Grasp.__new__(gt.Grasp)
    g.stop_requested = False
    g.max_move = 800
    g.model = SimpleNamespace(q=lambda pos: pos)
    g.check_temps = lambda: None
    g.pos_raw = {j: 2000 for j in gt.ARM}
    sent = []
    g.client = SimpleNamespace(call=lambda cmd, goal, **kw: sent.append(goal) or {"ok": True, "pos": dict(goal)})
    g.move({j: 2000 + 800 - gt.MOVE_SLACK for j in gt.ARM}, "710 counts")
    assert len(sent) == 1


def test_moves_the_server_could_still_refuse_are_split():
    """Left dry run 20261216-162211: 799 counts from the reading, 801 from the server's corrected goal, refused."""
    g = gt.Grasp.__new__(gt.Grasp)
    g.stop_requested = False
    g.max_move = 800
    g.model = SimpleNamespace(q=lambda pos: pos)
    g.check_temps = lambda: None
    g.pos_raw = {j: 2000 for j in gt.ARM}
    server_goal, sent = {j: 1910 for j in gt.ARM}, []      # the worst a settle correction can leave

    def call(cmd, goal, **kw):
        assert max(abs(goal[j] - server_goal[j]) for j in gt.ARM) <= 800
        server_goal.update(goal)
        sent.append(goal)
        return {"ok": True, "pos": dict(goal)}
    g.client = SimpleNamespace(call=call)
    for far in (2710, 2799, 3500):
        g.pos_raw = {j: 2000 for j in gt.ARM}
        server_goal.update({j: 1910 for j in gt.ARM})
        g.move({j: far for j in gt.ARM}, "far")
        assert sent[-1] == {j: far for j in gt.ARM}


def test_destination_and_no_pause_options_are_checked(tmp_path, monkeypatch):
    monkeypatch.setattr(wm, "STATE", tmp_path / "state.json")
    m = motion(None)
    base = dict(action="start", arm="right", target="t", ack=True)
    with pytest.raises(ValueError, match="only for grasp"):
        m.command(dict(base, mode="dry", auto=True))
    with pytest.raises(ValueError, match="only for grasp"):
        m.command(dict(base, mode="dry", auto="yes"))
    with pytest.raises(ValueError, match="RGB pixel"):
        m.command(dict(base, mode="grasp", drop=[2000, 10]))
    with pytest.raises(ValueError, match="RGB pixel"):
        m.command(dict(base, mode="grasp", drop=[1.5, 10]))
    with pytest.raises(ValueError, match="only used in grasp"):
        m.command(dict(base, mode="dry", drop=[100, 100]))
    with pytest.raises(ValueError, match="acknowledged"):
        m.command(dict(base, mode="grasp", speed=5))
    with pytest.raises(ValueError, match="right arm dry run"):  # options are fine, the lock still holds
        m.command(dict(base, mode="grasp", drop=[100, 100], auto=True))
    m.closed.set()


def test_right_arm_place_lands_the_tile_centre_on_the_destination():
    import numpy as np
    model = gt.RealArmModel(arm="right")
    model.base = np.array([-252.635, -185.0, 2.4]) / 1000
    g = gt.Grasp.__new__(gt.Grasp)
    q0, err, tilt = model.ik(np.array([0.010, -0.160, 0.007]), model.limits()[4].mean(), np.r_[0, 0, 0.5, 1.0, -1.6])
    assert err < 0.002 and tilt <= 30
    g.model, g.q, g.place_mm = model, q0, [20.0, -100.0]
    _, R = model.gripper_pose(q0)
    local = R.T @ np.array([0.011, 0.0, 0.0])
    q, raw = g.plan_place(local, 0.067)
    _, R = model.gripper_pose(q)
    centre = model.tip(q) + R @ local
    assert np.hypot(*(centre[:2] * 1000 - [20.0, -100.0])) < 4
    assert abs(model.tip(q)[2] - 0.067) < 0.004


def test_destination_must_be_empty_in_depth(monkeypatch):
    import numpy as np

    from scripts import physical_session

    tall = {"mm": 0.0}

    class Check:
        s = SimpleNamespace(R=np.eye(3), t=np.array([0.0, 0.0, 1000.0]), K=np.eye(3),
                            plane=lambda uv, z: [np.array([30.0, -120.0, 0.0])])

        def points(self, frame, uv, radius):
            return np.column_stack([np.zeros(5), np.zeros(5), np.full(5, tall["mm"])])

    server = SimpleNamespace(pickup_check=Check(), feeds={})
    monkeypatch.setattr(physical_session, "synchronized",
                        lambda feeds, keys, prev: {"depth": (object(), time.monotonic())})
    m = wm.WebMotion(server)
    model = gt.RealArmModel(arm="right")
    model.base = np.array([-252.635, -185.0, 2.4]) / 1000
    row = {"geometry": {"center_mm": [0.0, -160.0, 14.0]}}
    assert m._check_destination([10, 10], row, model) == [30.0, -120.0]
    tall["mm"] = 14.0
    with pytest.raises(ValueError, match="not clear"):
        m._check_destination([10, 10], row, model)
    tall["mm"] = 0.0
    with pytest.raises(ValueError, match="40 mm"):
        m._check_destination([10, 10], {"geometry": {"center_mm": [20.0, -110.0, 14.0]}}, model)
    Check.s.plane = lambda uv, z: [np.array([-200.0, 200.0, 0.0])]  # far side of the table
    with pytest.raises(ValueError, match="cannot reach"):
        m._check_destination([10, 10], row, model)
    m.closed.set()


def test_dashboard_queues_live_yolo_through_the_shared_wrapper(tmp_path, monkeypatch):
    from pathlib import Path

    from scripts import player_debug as pd

    log = tmp_path / "calls.txt"
    for name in ("tspgpu", "tsp0"):
        w = tmp_path / name
        w.write_text(f'#!/bin/sh\necho "{name} $*" >> {log}\necho 412\necho "Submitted job 412"\n')
        w.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}:/usr/bin:/bin")
    opts = SimpleNamespace(pickup_check=[Path("pose.json"), Path("reg.json")], yolo_gpu="any", yolo_seconds=600)
    assert "Submitted job 412" in pd.submit_live_yolo(Path("/tmp/hubot-live-x/rgb.sock"), opts)
    assert log.read_text().split() == ["tspgpu", "--ram-gib", "10", "-L", "hubot-live-rgb", "bash",
                                      "jobs/live_yolo.sh", "/tmp/hubot-live-x/rgb.sock", "pose.json",
                                      "--seconds", "600"]
    assert pd.submit_live_yolo(Path("s"), SimpleNamespace(pickup_check=None)) is None  # no pose: not queued
    (tmp_path / "tsp0").write_text("#!/bin/sh\necho refused >&2\nexit 3\n")
    assert pd.submit_live_yolo(Path("s"), SimpleNamespace(pickup_check=[Path("p"), Path("r")], yolo_gpu="0")) is None


def test_jaw_side_rule_uses_what_depth_saw():
    def row(probes, tips, block="Finger clearance not verified"):
        return {"geometry_block": block, "geometry": {
            "center_mm": [0, 0, 14.0],
            "neighbor_probes": [dict(height_mm=h, obstruction=h is not None and h >= 7) for h in probes],
            "finger_sweeps": [dict(width_mm=22, tips=[dict(status=s) for s in tips]),
                              dict(width_mm=30, tips=[dict(status="obstruction")] * 2)]}}
    # Free on both jaw sides: allowed although pin_target never says "verified".
    assert wm.jaw_side_obstruction(row([1.0, 0.5], ["lower surface observed", "unknown"])) == ""
    why = wm.jaw_side_obstruction(row([9.3, 0.4], ["unknown", "unknown"], "Adjacent surface at jaw height"))
    assert "9.3, 0.4" in why and "limit 7.0" in why
    assert "jaw tip" in wm.jaw_side_obstruction(row([1.0, None], ["obstruction", "unknown"]))


def test_layer_refusal_reports_the_measured_height(tmp_path, monkeypatch):
    monkeypatch.setattr(wm, "REFUSALS", tmp_path / "refusals.jsonl")
    old = dict(rgb_ns=time.monotonic_ns(), expected_mm=14, pin=[10, 20])
    desk = SimpleNamespace(lock=threading.Lock(), cache={"k": old})
    check = SimpleNamespace(live=lambda feeds, pin, layer: dict(
        reason="Height disagrees with selected layer", height_mm=8.7, spread_mm=2.1, jpeg="x"))
    m = wm.WebMotion(SimpleNamespace(grasp_desk=desk, pickup_check=check, feeds={}))
    with pytest.raises(ValueError, match="measured 8.7 mm.*10 to 18 mm, depth spread 2.1"):
        m._fresh_target("k")
    logged = json.loads((tmp_path / "refusals.jsonl").read_text())
    assert logged["row"]["height_mm"] == 8.7 and "jpeg" not in logged["row"]
    m.closed.set()


def test_layout_start_takes_a_pixel_and_layer(tmp_path, monkeypatch):
    monkeypatch.setattr(wm, "STATE", tmp_path / "state.json")
    m = motion(None)
    base = dict(action="start", arm="right", mode="grasp", ack=True)
    with pytest.raises(ValueError, match="right arm dry run"):        # accepted shape, the lock still holds
        m.command(dict(base, pin=[978, 390], layer="upper"))
    with pytest.raises(ValueError, match="pin and layer"):            # both forms at once
        m.command(dict(base, pin=[978, 390], layer="upper", target="t"))
    with pytest.raises(ValueError, match="pin and layer"):
        m.command(dict(base, pin=[978, 390]))
    with pytest.raises(ValueError, match="pin and layer"):
        m.command(dict(action="locate", arm="right", pin=[1, 2]))
    m.closed.set()


def test_terminal_hint_points_to_the_website_buttons(tmp_path, capsys):
    j = bare_job(tmp_path)
    t, result = open_gate(j)
    j.keys.put("c")
    t.join(1)
    out = capsys.readouterr().out
    assert "Continue" in out and "Arm motion panel" in out and "in the window" not in out


# Freeze grace (2026-12-17, approved) and the poll that counts on arrival -------------------------------------------
def running(tmp_path, poll_age):
    j = bare_job(tmp_path)
    j.client, j.torque_on, j.say = mock.Mock(), True, mock.Mock()
    return j, motion(j, poll_age=poll_age)


def stopped_after(j, seconds):
    t0 = time.monotonic()
    while time.monotonic() - t0 < seconds:
        if j.client.stop.called:
            return time.monotonic() - t0
        time.sleep(0.02)
    return None


def test_a_stalling_computer_gives_the_page_two_more_seconds_and_no_more(tmp_path, monkeypatch):
    wait = iter(range(100000))                                        # 1 s more memory wait at every look
    monkeypatch.setattr(wm.Stall, "memory_s", staticmethod(lambda: float(next(wait))))
    j, m = running(tmp_path, 1.0)
    took = stopped_after(j, 5)
    m.closed.set()
    assert took is not None and 2.8 <= took <= 3.6                     # 4 s since the last poll
    assert any("heartbeat_grace" in e for e in j.events)


def test_a_page_back_within_the_grace_keeps_the_arm_working(tmp_path, monkeypatch):
    wait = iter(range(100000))
    monkeypatch.setattr(wm.Stall, "memory_s", staticmethod(lambda: float(next(wait))))
    j, m = running(tmp_path, 1.5)
    time.sleep(1.2)                                                   # 2.7 s silent: past the normal limit
    m.last_poll = time.monotonic()
    assert stopped_after(j, 1.0) is None
    m.closed.set()


@pytest.mark.parametrize("memory", [None, 5.0])
def test_a_closed_page_on_a_healthy_computer_still_stops_after_two_seconds(tmp_path, monkeypatch, memory):
    monkeypatch.setattr(wm, "FREEZE_LATE_S", 60.0)                    # a busy test computer is not the question here
    monkeypatch.setattr(wm.Stall, "memory_s", staticmethod(lambda: memory))
    j, m = running(tmp_path, 1.0)
    took = stopped_after(j, 3)
    m.closed.set()
    assert took is not None and took <= 1.6
    assert not any("heartbeat_grace" in e for e in j.events)


def test_a_poll_counts_when_it_arrives_not_when_the_lock_is_free(tmp_path):
    j, m = running(tmp_path, 1.9)
    with m.lock:                                                      # a slow disk read inside another request
        t = threading.Thread(target=m.status, daemon=True)
        t.start()
        time.sleep(0.5)
        assert time.monotonic() - m.last_poll < 0.6
    assert stopped_after(j, 0.8) is None
    m.closed.set()


def test_the_kernel_counter_is_read_in_seconds(tmp_path, monkeypatch):
    p = tmp_path / "memory"
    p.write_text("some avg10=0.00 avg60=0.00 avg300=0.00 total=1500000\nfull avg10=0.00 avg60=0.00 avg300=0.00 total=9\n")
    monkeypatch.setattr(wm, "PRESSURE", p)
    assert wm.Stall.memory_s() == 1.5
    monkeypatch.setattr(wm, "PRESSURE", tmp_path / "none")
    assert wm.Stall.memory_s() is None
