"""The website's left arm flip with a fake motor client and fake wrist readings. No hardware, no cameras."""
import json
import queue
import sys
import tempfile
import threading
import time
from pathlib import Path
from unittest import mock

import numpy as np
import pytest

from scripts import default_pose, hu_push
from scripts import grasp_tile as gt
from scripts import web_flip as wf
from scripts import web_motion as wm

if sys.modules.get("grasp_tile", gt) is not gt:
    pytest.skip("another test loaded a second copy of grasp_tile first, run this file on its own", allow_module_level=True)
ft = wf.flip_module()
st = ft.st
sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_grasp_flow import FakeClient  # noqa: E402

MODEL = gt.RealArmModel(arm="left")
HOVER = json.loads((gt.WS / gt.POSES_BY_ARM["left"]).read_text())["hover_test"]["raw"]
REST = dict(shoulder_pan=2079, shoulder_lift=1201, elbow_flex=2830, wrist_flex=1977, wrist_roll=2914)
GRIP = wf.Gripper(MODEL, st.OPEN_RAW)


def open_table():
    h = wf.Heights()
    h.seen[:] = True
    return h


def around(h=None):
    return wf.Around((h or open_table()).done(), GRIP)


def test_one_motor_client_for_the_website_and_the_flip():
    assert ft.gt is gt and st.gt is gt
    assert issubclass(ft.Flip, gt.Grasp)
    with mock.patch.dict(sys.modules, {"grasp_tile": object()}), pytest.raises(ValueError, match="second copy"):
        wf.flip_module()


def test_straight_tile_with_space_is_flipped_where_it_lies():
    c = wf.choose(MODEL, around(), (-30.0, 110.0), 4.0, HOVER)
    assert c["spot"] is None and c["yaw"] == 4.0


def test_turned_tile_is_carried_to_a_free_place():
    c = wf.choose(MODEL, around(), (-30.0, 120.0), 30.0, HOVER)
    assert c["spot"] is not None and "turned 30" in c["why"]


def test_tile_between_neighbours_is_not_flipped_there():
    h = open_table()
    for dy in (-25, 25):
        h.box((-30.0, 120.0 + dy), np.array([15.0, 11.0]), 14.0)
    c = None
    try:
        c = wf.choose(MODEL, around(h), (-30.0, 120.0), 0.0, HOVER)
    except ValueError as exc:
        assert "touch something" in str(exc)
    assert c is None or c["spot"] is not None


def test_flip_spot_is_never_beside_a_tile_or_on_unseen_table():
    h = open_table()
    h.box((-53.0, 185.0), np.array([14.0, 18.0]), 28.0)
    for p in wf.spots(h.done(), (-53.0, 185.0)):
        assert abs(p[0] + 53) >= 14 + 15 + 5 or abs(p[1] - 185) >= 18 + 11 + 5
    h = open_table()
    h.seen[:] = False
    assert wf.spots(h.done(), (0, 100)) == []


def test_an_arm_over_the_table_hides_it_instead_of_blocking_it():
    h = wf.Heights()
    h.points([[x, y, 190.0] for x in range(0, 30) for y in range(100, 130)])
    assert not h.raw.any() and not h.seen.any()


def run(choice, auto=False, grip=2330, back=0.92, stop_at=None, streaming=None, hook=None, hold=None, start=None):
    """Runs a flip, answering every question with Continue (Return after a stop). Returns (job, client, questions)."""
    feed = mock.Mock()
    feed.wait_newer.return_value = feed.frame = np.zeros((720, 1280, 3), np.uint8)
    feed.get.side_effect = lambda: (feed.frame, time.monotonic())
    runs = Path(tempfile.mkdtemp(prefix="mahjong_web_flip_"))
    asked, holder = [], {}

    def client(log, arm="left"):
        holder["c"] = FakeClient(log, model=MODEL, grip_on_tile=grip, streaming=streaming)
        holder["c"].pos = dict(REST, gripper=2062)
        holder["c"].hello["pos"] = dict(REST, gripper=2062)
        if hook:
            hook(holder["c"])
        return holder["c"]

    with mock.patch.object(gt, "runs_dir", lambda: runs), mock.patch.object(gt, "ArmClient", client):
        job = wf.flip_class(wm._BrowserGate)(wf.args_for(auto), MODEL, None, (feed, feed), choice, around())
        if hold is not None:
            job.holder = hold
            holder["c"] = hold.client
        if start:
            start(job)
        where = lambda: (choice["xy"], choice["yaw"]) if job.fetch_from is not None or choice["spot"] is None \
            else (choice["spot"], 0.0)

        def seen(*a, **k):
            xy, yaw = where()
            return [dict(x_mm=xy[0] * 1000, y_mm=xy[1] * 1000, yaw_deg=yaw, size_mm=[30.0, 22.0], fill=0.9)], None, None
        done = threading.Event()

        def operator():
            last = None
            while not done.is_set():
                pid, prompt, keys = job.prompt_id, job.prompt, job.prompt_keys
                if pid and prompt and pid != last:
                    last = pid
                    asked.append(prompt)
                    if stop_at and stop_at in prompt:
                        job.request_stop()
                    else:
                        job.keys.put("h" if "h" in keys else "c")
                real_sleep(0.002)
        real_sleep = time.sleep
        t = threading.Thread(target=operator, daemon=True)
        t.start()
        with mock.patch.object(gt, "fit_tile_wrist", side_effect=seen), mock.patch.object(st, "fit_tile_wrist", side_effect=seen), \
                mock.patch.object(gt.time, "sleep", lambda s: real_sleep(0.001)), mock.patch("builtins.print"), \
                mock.patch.object(ft, "back_fraction", side_effect=lambda *a, **k: (back, 420)):
            job.run()
        done.set()
        t.join(1)
    return job, holder.get("c"), asked


def statuses(job):
    return " | ".join(e["status"] for e in job.events if "status" in e)


def test_flip_in_place_asks_at_every_step_and_ends_at_rest():
    c = wf.choose(MODEL, around(), (-30.0, 110.0), 4.0, HOVER)
    job, client, asked = run(c)
    assert job.completed and not client.torque, statuses(job)
    assert not any(p.startswith("Plan:") for p in asked)         # the website's button was that go
    for step in ("Aligned (", "Jaws either side", "Pinching (", "Lifted ", "Tile on its end", "Look at the tile"):
        assert any(step in p for p in asked), (step, asked)
    assert max(abs(client.pos[j] - REST[j]) for j in REST) <= 2


def test_turned_tile_is_carried_then_flipped():
    c = wf.choose(MODEL, around(), (-30.0, 120.0), 30.0, HOVER)
    job, client, asked = run(c)
    assert job.completed and not client.torque, statuses(job)
    assert any("drag it to the green outline" in p for p in asked)
    places = [kw["goal"] for cmd, kw in client.calls if cmd == "move"]
    assert min(np.linalg.norm(MODEL.tip(MODEL.q(g))[:2] - c["spot"]) for g in places) < 0.03


def test_confirmed_flips_run_without_questions_but_doubt_still_asks():
    c = wf.choose(MODEL, around(), (-30.0, 110.0), 0.0, HOVER)
    job, client, asked = run(c, auto=True)
    assert job.completed and asked == [], (asked, statuses(job))
    job, _, asked = run(c, auto=True, back=0.1)                  # looks face up
    assert len(asked) == 1 and asked[0].startswith("Aligned (") and "FACE DOWN" in statuses(job)
    job, _, asked = run(c, auto=True, grip=None)                 # jaws reached their limit: maybe empty
    assert any(p.startswith("Pinching (") for p in asked)


def test_stop_then_return_goes_home():
    c = wf.choose(MODEL, around(), (-30.0, 110.0), 0.0, HOVER)
    job, client, asked = run(c, stop_at="Pinching (")
    assert not job.completed and not client.torque and "STOPPED" in statuses(job)
    assert max(abs(client.pos[j] - REST[j]) for j in REST) <= 2


def test_progress_follows_the_flip():
    from scripts import motion_guide as mg
    p = mg.Progress(mg.steps_for("flip", "left", True))
    for text, i in (("Relocate: tile at (1, 2) mm", 0), ("Lining up above the tile for the flip", 1), ("Aligned (1.0 mm). Press c", 2),
                    ("Lifting the end of the tile so it swings upright", 3), ("Returning to rest (hang attempt complete)", 4)):
        p.note(text)
        assert p.i == i, text


def test_start_needs_the_balls_the_left_dry_run_and_the_shown_plan(tmp_path, monkeypatch):
    from types import SimpleNamespace
    monkeypatch.setattr(wm, "STATE", tmp_path / "state.json")
    m = wm.WebMotion(SimpleNamespace(pickup_check=SimpleNamespace(survey={"calibration": "s"}), feeds={"rgb": 1, "left": 1}))
    body = dict(action="flip_start", pin=[1, 2], spot=None, balls=True, pause=False, ack=True)
    with pytest.raises(ValueError, match="4 mm balls"):
        m.command(dict(body, balls=False))
    with pytest.raises(ValueError, match="dry run"):
        m.command(body)
    (tmp_path / "state.json").write_text(json.dumps({"left": dict(survey="s", dry_run_ok=True)}))
    monkeypatch.setattr(wm, "other_arm_processes", lambda: [])
    monkeypatch.setattr(wm, "grasp_approved", lambda arm: (True, ""))
    choice = dict(xy=np.array([-0.03, 0.11]), yaw=0.0, spot=np.array([-0.05, 0.1]), why="")
    monkeypatch.setattr(m, "_flip_choice", lambda pin: (None, choice, None, MODEL, None))
    m.status()
    with pytest.raises(ValueError, match="table changed"):
        m.command(body)
    assert m.job is None and m.reading is False
    assert not m.flip_unlocked()
    m.closed.set()


def test_carried_flip_moves_the_tile_in_one_motion_then_goes_straight_above_it():
    """2026-12-16 evening: the loaded lift stays a settled move, then the carry as one trajectory (since 2026-12-18 the
    drag along the table), then the rise and the move to the flip's hover as one more (the jaws close on the way)."""
    from test_stand_flow import STREAMING
    c = wf.choose(MODEL, around(), (-30.0, 120.0), 30.0, HOVER)
    job, client, asked = run(c, auto=True, streaming=dict(STREAMING))
    assert job.completed and not client.torque, statuses(job)
    labels = [kw["label"] for cmd, kw in client.calls if cmd == "traj"]
    assert "drag_along_the_table" in labels and "rise_and_move_above_it" in labels, labels
    assert labels.index("drag_along_the_table") < labels.index("rise_and_move_above_it")
    rise = next(kw for cmd, kw in client.calls if cmd == "traj" and kw["label"] == "rise_and_move_above_it")
    assert rise["points"][-1]["g"] == client.hello["ranges"]["gripper"][0] and "g" not in rise["points"][0]
    # the next motion is already the flip itself (above the robot side end), not another move to the hover
    first = next(kw for cmd, kw in client.calls[client.calls.index(("traj", rise)) + 1:] if cmd in ("move", "traj"))
    assert first.get("label", "") != "move_above_the_tile", first.get("label")


# 2026-12-17, run 20261217-161848: the tile was between the jaws, the motor server said "reached" at 2266 (its tolerance
# is 10 counts, and empty jaws also stop 7 to 10 counts short), and the flip called that a miss and went home.
def stops_short(client, by=10):
    call = client.call

    def short(cmd, **kw):
        r = call(cmd, **kw)
        if cmd == "gripper" and kw.get("torque_limit") and client.pos["gripper"] > kw["goal"] - 1 and kw["goal"] < 2400:
            client.pos["gripper"] = r["pos"] = kw["goal"] + by
            r.update(reached=True, stalled=False)
        return r
    client.call = short


@pytest.mark.parametrize("by", [5, 6, 10])
def test_jaws_that_reach_their_limit_are_a_question_not_a_miss(by):
    c = wf.choose(MODEL, around(), (-30.0, 110.0), 0.0, HOVER)
    job, _, asked = run(c, grip=None, hook=lambda cl: stops_short(cl, by))
    assert job.completed and "Missed" not in statuses(job), statuses(job)
    assert any(p.startswith("Pinching (") and "between the balls" in p for p in asked), asked
    job, _, asked = run(c, auto=True, grip=None, hook=lambda cl: stops_short(cl, by))      # by itself: still asks
    assert len(asked) == 1 and asked[0].startswith("Pinching (")


def test_a_carried_tile_at_the_jaw_limit_is_a_question_too():
    c = wf.choose(MODEL, around(), (-30.0, 120.0), 30.0, HOVER)
    job, _, asked = run(c, grip=None, hook=stops_short)
    assert job.completed and "Missed" not in statuses(job), statuses(job)


def test_a_full_turns_flip_never_waits_for_a_press_but_logs_the_doubt():
    """2026-12-19 20:00 operator: "for flip movement in the next action we dont need to press action to let him
    continue". The turn checks the result with the overhead camera (web_turn.Turn.stood)."""
    turn = lambda job: setattr(job, "never_ask", True)                                     # noqa: E731
    c = wf.choose(MODEL, around(), (-30.0, 110.0), 0.0, HOVER)
    for kw in (dict(grip=None), dict(back=0.1), dict(grip=None, hook=lambda cl: stops_short(cl, 10))):
        job, _, asked = run(c, auto=True, start=turn, **kw)
        assert job.completed and asked == [], (kw, asked, statuses(job))
        assert any("not_asked" in e for e in job.events), kw
    c = wf.choose(MODEL, around(), (-30.0, 120.0), 30.0, HOVER)                             # carried to the spot
    job, _, asked = run(c, auto=True, start=turn, grip=None, hook=stops_short)
    assert job.completed and asked == [], (asked, statuses(job))
    job, _, asked = run(c, auto=True, grip=None, hook=stops_short)                         # the Flip tab still asks
    assert asked, statuses(job)


# The left arm held at its default position (user, 2026-12-17: "let the flip take over the held left arm")
DEFAULT = dict(shoulder_pan=1467, shoulder_lift=2189, elbow_flex=1741, wrist_flex=1977, wrist_roll=2976)


def held(grip=2330, streaming=None, tmp=None):
    from types import SimpleNamespace
    from scripts import default_hold
    c = FakeClient(lambda ev: None, model=MODEL, grip_on_tile=grip, streaming=streaming)
    c.pos = dict(DEFAULT, gripper=2077)
    c.hello["pos"] = dict(c.pos)
    c.torque, c.closed = True, False
    c.p = SimpleNamespace(pid=1)
    close = c.close

    def closing():
        c.closed = True
        close()
    c.close = closing
    h = default_hold.Hold("left")
    h.give(c, DEFAULT, Path(tempfile.mkdtemp(prefix="mahjong_hold_")))
    return h, c


def check_still_held(h, c):
    assert h.active and h.client is c and c.torque and not c.closed
    assert not {"release", "enable"} & {cmd for cmd, _ in c.calls}              # torque never went off, or on twice
    assert c.hello["ranges"]["gripper"] == [2047, 2998]                          # later runs keep their own limits


@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("tile", [((-30.0, 110.0), 4.0), ((-30.0, 120.0), 30.0)])
def test_the_flip_takes_over_the_held_arm_and_gives_it_back(monkeypatch, tile, streaming):
    from test_stand_flow import STREAMING
    monkeypatch.setattr(default_pose, "get", lambda arm: dict(DEFAULT))
    h, c = held(streaming=dict(STREAMING) if streaming else None)
    job, _, asked = run(wf.choose(MODEL, around(), *tile, HOVER), hold=h)
    assert job.completed and not job.torque_on, statuses(job)
    assert not any(p.startswith("Plan:") for p in asked)                        # the button was the go, as from rest
    check_still_held(h, c)
    assert max(abs(c.pos[j] - DEFAULT[j]) for j in DEFAULT) <= 2


def test_a_blocked_start_keeps_the_held_arm_held(monkeypatch):
    """The plain flip closes the motor connection there (its arm lies folded). A held arm would fall."""
    monkeypatch.setattr(default_pose, "get", lambda arm: dict(DEFAULT))
    h, c = held()

    def blocked(job):
        def check_path(*a, **k):
            raise gt.Halt("test: in the way")
        job.check_path = check_path
    job, _, asked = run(wf.choose(MODEL, around(), (-30.0, 110.0), 4.0, HOVER), hold=h, start=blocked)
    assert job.finished and not job.completed and "in the way" in statuses(job) and asked == []
    check_still_held(h, c)
    assert not [1 for cmd, _ in c.calls if cmd in ("move", "traj", "gripper")]


def test_a_stop_over_the_table_is_never_taken_for_an_arm_that_did_not_move(monkeypatch):
    monkeypatch.setattr(default_pose, "get", lambda arm: dict(DEFAULT))
    h, c = held()
    job, _, asked = run(wf.choose(MODEL, around(), (-30.0, 110.0), 4.0, HOVER), hold=h, stop_at="Jaws either side")
    assert not job.completed and any(p.startswith("STOPPED") for p in asked), (asked, statuses(job))
    check_still_held(h, c)
    assert max(abs(c.pos[j] - DEFAULT[j]) for j in DEFAULT) <= 2                 # "h" brought it back there


# 2026-12-18, real runs 20261218-160457-flip and 20261218-163159-flip: lifted 6 cm at the jaws' width limit, the tile
# turned in the jaws, and once rolled over and landed face up, its face shown to the table. Now it is dragged.
B_MM, F_MM = np.array([-40.0, 16.0]), np.array([-48.0, 85.0])


def drag_job(h=None):
    job = wf.flip_class(wf._NoGate).__new__(wf.flip_class(wf._NoGate))
    return wf.planner(job, MODEL, around(h))


def test_the_tile_is_dragged_just_above_the_table_from_the_buffer_to_the_flip_spot():
    job = drag_job()
    for yaw in (-40.0, -33.0, -15.0, 0.0):
        p = job.plan_fetch(B_MM / 1000, yaw, F_MM / 1000, MODEL.q(HOVER))
        assert len(p["path"]) >= 8 and p["carry"] is p["path"][-1]
        job.held = p["held"]
        try:
            for q in [p["lift"]] + p["path"]:
                assert 0.003 <= job.tile_lowest(q) <= 0.007, (yaw, job.tile_lowest(q))
                assert job.elevation(q) < 5.0
            centre = lambda q: (MODEL.gripper_pose(q)[0] + MODEL.gripper_pose(q)[1] @ job.held[0])[:2]
            ends = [centre(q) for q in (p["lift"], p["path"][-1])]
            assert np.linalg.norm(ends[0] - B_MM / 1000) < 0.02 and np.linalg.norm(ends[1] - F_MM / 1000) < 0.02
        finally:
            job.held = None


def test_without_the_drag_the_old_carry_lifts_6_cm():
    job = drag_job()
    job.drag = False
    p = job.plan_fetch(B_MM / 1000, -33.0, F_MM / 1000, MODEL.q(HOVER))
    job.held = p["held"]
    assert p["path"] == [] and job.tile_lowest(p["carry"]) > 0.05
    job.held = None


def test_a_tile_lying_in_the_way_of_the_drag_refuses_it():
    h = open_table()
    h.box(((B_MM + F_MM) / 2 + [12.0, 0.0]), np.array([11.0, 15.0]), 14.0)   # beside the line, under the held tile's end
    with pytest.raises(gt.Halt, match="dragging the tile|carrying the tile"):
        drag_job(h).plan_fetch(B_MM / 1000, -33.0, F_MM / 1000, MODEL.q(HOVER))


def test_a_short_grab_raises_the_lift_and_the_whole_drag():
    job = drag_job()
    job.say = job.log = lambda *a, **k: None
    p = job.plan_fetch(B_MM / 1000, -33.0, F_MM / 1000, MODEL.q(HOVER))
    # the grab stopped 3 mm above its goal (as 2026-11-30): the tile, still on the table, hangs 3 mm lower in the jaws
    job.jaw_half = job.W / 2
    job.q = job.topdown(B_MM / 1000, p["drag"]["close_pick"], job.fetch_tip_z + 0.003, p["grab"],
                        job.W / 2 + st.JAW_CLEAR + job.jaw_pin_m)[0]
    job.held = job.held_flat(job.q, B_MM / 1000, p["axis"])
    assert job.tile_lowest(p["lift"]) < 0.0015                 # the planned 4 mm lift would barely clear it
    new = job.replan_set_down(p, F_MM / 1000)
    assert new is not p and len(new["path"]) == len(p["path"])
    for q in [new["lift"]] + new["path"]:
        assert job.tile_lowest(q) >= 0.003, job.tile_lowest(q)
    assert abs(job.tile_lowest(new["place"]) - job.fetch_drop) < 0.0007
