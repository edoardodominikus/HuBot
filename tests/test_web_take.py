"""The website's "Take a tile" tab: locks, the two click mark, and the flat take on a fake motor server."""

import json
import time
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from scripts import hand_pick, hu_push, web_take
from scripts import web_motion as wm
from scripts.commission_table import Survey
from scripts.transfer_zone import DISCARD_CELLS
from tests.test_hu_push import web

SURVEY = "outputs/lack_d435i/table_20261214_170338_034161/marker_pose.json"


def take_web(tmp_path, monkeypatch):
    m = web(tmp_path, monkeypatch)
    m.server.pickup_check.s = Survey(SURVEY)
    m.server.feeds = {}
    return m


def clicks(m, centre, yaw=0.0, length=30.0):
    u = np.array([np.cos(np.radians(yaw)), np.sin(np.radians(yaw))]) * length / 2
    ends = [np.r_[centre - u, hand_pick.THICK_MM], np.r_[centre + u, hand_pick.THICK_MM]]
    return m.server.pickup_check.s.project(ends).tolist()


def test_two_clicks_give_the_tile_pose(tmp_path, monkeypatch):
    m = take_web(tmp_path, monkeypatch)
    centre = hu_push.slot_xy("H09") + [32, 2]
    s = m.command(dict(action="take_mark", slot="H09", points=clicks(m, centre, 12)))
    mk = s["take"]["mark"]
    assert np.allclose(mk["centre"], centre, atol=0.5) and abs(mk["yaw"] - 12) < 1
    for bad, why in ((clicks(m, centre, 0, 50), "apart"), (clicks(m, centre, 80), "turned"),
                     (clicks(m, hu_push.slot_xy("H09"), 0), "behind")):
        with pytest.raises(ValueError, match=why):
            m.command(dict(action="take_mark", slot="H09", points=bad))
    with pytest.raises(ValueError, match="Slot"):
        m.command(dict(action="take_mark", slot="H01", points=clicks(m, centre)))
    m.closed.set()


def test_real_steps_are_locked_and_answers_unlock_them(tmp_path, monkeypatch):
    m = take_web(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match="locked"):
        m.command(dict(action="take_push", slot="H09", mode="real", ack=True))
    with pytest.raises(ValueError, match="locked"):
        m.command(dict(action="take_pick", slot="H09", cell="DH01", mode="real", ack=True))
    with pytest.raises(ValueError, match="Mark the face up tile"):
        m.command(dict(action="take_pick", slot="H09", cell="DH01", mode="dry", ack=True))
    m.job = SimpleNamespace(take=dict(step="push", slot="H09", cell=None, dry=True), finished=True, torque_on=False,
                            completed=True, out=tmp_path, mode="hu-dry", arm="left", web_mode="take-push-dry",
                            status="", prompt=None, prompt_keys=(), prompt_id=None, temps={}, offset_mm=None,
                            slots=["H09"], pushed=[], skipped={}, hu_retired=True)
    s = m.status()
    assert s["take"]["pending"]["step"] == "push" and not s["job"]["review_pending"] and not s["reviews"]
    s = m.command(dict(action="take_review", run=str(tmp_path), ok=True))
    assert s["take"]["push_ok"] and not s["take"]["pick_ok"] and s["take"]["pending"] is None
    assert not m.hu_done
    # a new camera survey locks everything again
    m.server.pickup_check.survey = {"calibration": "moved"}
    assert not m.status()["take"]["push_ok"]
    m.closed.set()


def test_a_finished_pick_takes_the_slot_until_reset(tmp_path, monkeypatch):
    m = take_web(tmp_path, monkeypatch)
    m.job = SimpleNamespace(take=dict(step="pick", slot="H09", cell="DH01", dry=False), finished=True,
                            torque_on=False, completed=True, out=tmp_path, mode="take", arm="left",
                            web_mode="take-pick", status="", prompt=None, prompt_keys=(), prompt_id=None, temps={},
                            offset_mm=None)
    assert m.status()["take"]["gone"] == ["H09"]
    with pytest.raises(ValueError, match="already taken"):
        m.command(dict(action="take_push", slot="H09", mode="dry", ack=True))
    assert m.command(dict(action="take_reset"))["take"]["gone"] == []
    m.closed.set()


@pytest.mark.parametrize("dry", [True, False])
def test_the_flat_take_runs_on_a_fake_motor_server(tmp_path, monkeypatch, dry):
    from tests.test_hand_move import FakeServer
    monkeypatch.setenv("MAHJONG_RUNS_DIR", str(tmp_path))
    m = take_web(tmp_path, monkeypatch)
    model = hand_pick.RealArmModel(arm="left")
    other = hu_push.OtherArm(model, hand_pick.RealArmModel(arm="right"), None)
    feed = SimpleNamespace(get=lambda: (None, 0.0), wait_newer=lambda t, timeout=5: np.zeros((720, 1280, 3), np.uint8))
    s = SimpleNamespace(feeds={"rgb": feed, "left": feed})
    centre = hu_push.slot_xy("H09") + [32, 0]
    rec = dict(mark=dict(slot="H09", centre=centre.tolist(), yaw=5.0, unix=time.time()), gone=[])
    job = web_take.build(m, s, model, other, "pick", "H09", "DH01", dry, rec)
    seen, held_checks = [], []

    def check(model_, frame, q, dest, hide, prior):
        seen.append(np.asarray(dest, float))
        if job.holding:        # the four top corners of the tile, against the fixed ball, stay hidden while carried
            close = next(i for i, c in enumerate(server.calls) if c[0] == "gripper" and c[1].get("torque_limit"))
            grip = model.q([c for c in server.calls[:close] if c[0] == "move"][-1][1]["goal"])
            fixed, moving = model.jaw_tips(grip, 2256)
            u = np.r_[(moving - fixed)[:2], 0]
            u /= np.linalg.norm(u)
            v, mid = np.array([-u[1], u[0], 0]), np.r_[(fixed + u * 0.015)[:2], 0.014]
            _, Rg = model.gripper_pose(grip)
            local = (np.array([mid + u * a * 0.011 + v * b * 0.015 for a in (-1, 1) for b in (-1, 1)])
                     - model.tip(grip)) @ Rg
            _, R = model.gripper_pose(q)
            for px in model.project(q, model.tip(q) + local @ R.T):
                assert any(cv2.pointPolygonTest(p.astype(np.float32), (float(px[0]), float(px[1])), False) >= 0
                           for p in hide), "the held tile is not hidden"
            held_checks.append(q)
        return np.asarray(dest, float) - [3.0, -2.0], dict(shift_mm=[0, 0], margin_mm=1.0)     # model 3, -2 mm off
    monkeypatch.setattr("scripts.grasp_tile.destination_check", check)
    server = FakeServer(hu_push.rest_raw("left"))
    job.motor_client = lambda: server
    job.wrist_frame = lambda name: np.zeros((720, 1280, 3), np.uint8)
    job.gate = lambda prompt, keys=("c",), **kw: "c"
    job.run()
    assert job.completed and not job.torque_on, job.status
    assert bool(held_checks) is not dry
    assert np.allclose(seen[0], centre) and np.allclose(seen[1], DISCARD_CELLS["DH01"])
    grips = [c for c in server.calls if c[0] == "gripper"]
    if dry:
        assert min(model.tip(model.q(c[1]["goal"]))[2] for c in server.calls if c[0] == "move"
                   and c[1]["goal"] != job.rest) > 0.02
        assert all(c[1]["goal"] >= 2080 for c in grips)           # only go_home's close, short of the balls
    else:
        closes = [c[1] for c in grips if c[1].get("torque_limit")]
        assert min(c[1]["goal"] for c in grips) >= 2080
        assert closes and all(c["goal"] >= 2256 and c["torque_limit"] == 200 for c in closes)           # as the flip pinch
    m.closed.set()


def test_a_broken_take_record_does_not_stop_the_status_poll(tmp_path, monkeypatch):
    m = take_web(tmp_path, monkeypatch)
    monkeypatch.setattr(web_take, "view", lambda m: (_ for _ in ()).throw(OSError("disk full")))
    assert m.status()["take"] is None
    m.closed.set()


def test_every_web_run_can_start_with_live_arm_feedback(tmp_path, monkeypatch):
    """2026-12-17, real dashboard: a push stopped with "'WebHuPush' object has no attribute 'twin_ready'"."""
    m = take_web(tmp_path, monkeypatch)
    m.twin_feedback = SimpleNamespace(arms=dict(left=object(), right=object()))
    for cls in (wm.WebHuPush, wm.WebParkArm, wm.WebGrasp):
        job = cls.__new__(cls)
        job.arm, job.stop_requested, job.start = "left", False, lambda: None
        m.job = job
        m._launch_job(job)
        assert job.twin_ready(), cls.__name__
    m.closed.set()


def test_take_runs_can_take_over_a_held_left_arm(tmp_path, monkeypatch):
    """2026-12-17: both arms stay held at the default position, and the tab refused to start at all."""
    from scripts import default_hold
    monkeypatch.setenv("MAHJONG_RUNS_DIR", str(tmp_path))
    m = take_web(tmp_path, monkeypatch)
    model = hand_pick.RealArmModel(arm="left")
    other = hu_push.OtherArm(model, hand_pick.RealArmModel(arm="right"), None)
    feed = SimpleNamespace(get=lambda: (None, 0.0))
    s = SimpleNamespace(feeds={"rgb": feed, "left": feed})
    mark = dict(slot="H09", centre=(hu_push.slot_xy("H09") + [32, 0]).tolist(), yaw=0.0, unix=time.time())
    for step in ("push", "pick"):
        job = web_take.build(m, s, model, other, step, "H09", "DH01", True, dict(mark=mark))
        assert isinstance(job, default_hold.Holds)
    m.closed.set()
