"""One press full turn: the order of the runs, the questions, the camera votes, and the push of the flipped tile on a
fake motor server. No serial ports, cameras or motors."""

import time
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import default_hold, hand_pick, hu_push, web_flip, web_turn
from scripts import web_motion as wm
from scripts.commission_table import Survey
from scripts.transfer_zone import DISCARD_CELLS, heights
from tests.test_hand_move import FakeServer
from tests.test_hu_push import web

SURVEY = Survey("outputs/lack_d435i/table_20261214_170338_034161/marker_pose.json")


@pytest.fixture(autouse=True)
def arm_moves_dh01(monkeypatch):
    """Most tests here check the move on machinery (FlatTake to the river), which still carries hand push discards out
    of B's way. Since 2026-12-19 23:30 a discard on DH01 stays (KEEP_ON_PUSH_CELL), test_a_discard_on_dh01_stays."""
    monkeypatch.setattr(web_turn, "KEEP_ON_PUSH_CELL", False)
HAND = "1m 2m 3m 4m 5m 6m 7p 8p 9p 2s 3s 4s 6s 7s 5z 1z".split()      # waiting once 1z is gone
STAND = np.array(web_turn.FLIP_MM) + web_turn.STAND_OFF_MM


def standing_box(xy):
    """A box around the face of a tile standing at xy, as the detector draws it."""
    p = SURVEY.project([[xy[0] - 7, xy[1] + dy, z] for dy in (-11, 11) for z in (0, 30)])
    return [*p.min(0), *p.max(0)]


def lying_box(xy):
    p = SURVEY.project([[xy[0] + dx, xy[1] + dy, 14] for dy in (-11, 11) for dx in (-15, 15)])
    return [*p.min(0), *p.max(0)]


class Table:
    """What the cameras see, changed by the fake runs."""

    def __init__(self, drawn="9m", reads=None):
        self.drawn, self.reads = drawn, reads or [drawn]
        self.rack, self.back, self.stands, self.lies, self.n = [*HAND, None], None, None, {}, 0
        self.conf, self.shift = 0.8, np.zeros(2)       # the standing tile's confidence, and how far off it stands

    def read(self):
        self.n += 1
        boxes = [dict(tile=t, confidence=0.9, box=lying_box(xy)) for t, xy in self.lies.values()]
        if self.stands is not None:
            boxes.append(dict(tile=self.reads[self.n % len(self.reads)], confidence=self.conf,
                              box=standing_box(self.stands + self.shift)))
        return dict(stamp=time.monotonic_ns(), boxes=boxes, rack=list(self.rack))


def setup(tmp_path, monkeypatch, table, push_ok=False, move_ok=True):
    monkeypatch.setenv("MAHJONG_RUNS_DIR", str(tmp_path))
    m = web(tmp_path, monkeypatch)
    m.server.pickup_check.s = SURVEY
    m.server.live_yolo = SimpleNamespace(read=table.read)
    m.server.hand_watch = SimpleNamespace(view=lambda: dict(rack=list(table.rack), shaky=[]))
    runs = []

    def job(name, effect, ok=True):
        def go(*a, **kw):
            runs.append(name)
            if ok is not True:
                ok_now = ok.pop(0) if ok else True
            else:
                ok_now = True
            returned = ok_now == "returned"         # refused while hovering, went back by itself (ReturnsOnRefusal)
            ok_now = ok_now is True
            if ok_now:
                effect()
            m.job = SimpleNamespace(out=tmp_path / name, mode=name, completed=ok_now, finished=True, torque_on=False, arm="left",
                                    why_stopped="the wrist camera could not line up the printed layout" if returned else None,
                                    returned_by_itself=returned,
                                    log=lambda ev: None, status="done" if ok_now else "STOPPED: contact", prompt=None,
                                    prompt_keys=(), prompt_id=None, temps={}, offset_mm=None, stop_requested=False)
        return go

    def drew(): table.back = np.array(web_turn.SHARED_MM if m.turn.plan["arm"] == "right" else web_turn.FLIP_MM)
    def flipped(): table.back, table.stands = None, STAND + [1, -1]
    def pushed(): table.lies["drawn"] = (table.drawn, table.stands + [web_turn.LAND_MM, 0]); table.stands = None
    def moved(cell):
        def go():
            k = min(table.lies, key=lambda k: np.hypot(*(table.lies[k][1] - DISCARD_CELLS["DH01"])))
            table.lies[k] = (table.lies[k][0], web_turn.cell_xy(cell) + [1.0, -1.0])
        return go
    m.fail = dict(draw=[], flip=[], push=[], move=[])
    monkeypatch.setattr(m, "_start", job("draw", drew, m.fail["draw"]))
    monkeypatch.setattr(m, "_flip_start", job("flip", flipped, m.fail["flip"]))
    monkeypatch.setattr(web_turn, "start_push", lambda m_, stand, auto: (runs.append(f"auto {auto}"), job("push", pushed, m.fail["push"])()))
    def pushed_hand(slot):
        def go():
            i = int(slot[1:]) - 1
            face, table.rack[i] = table.rack[i], None
            if m.hand_lands:
                table.lies["hand"] = (face, np.asarray(hu_push.slot_xy(slot), float) + [web_turn.LAND_MM + 1.0, -1.0])
        return go
    m.fail["hand"], m.hand_lands, m.hand_pushes = [], True, []
    monkeypatch.setattr(web_turn, "start_hand_push", lambda m_, slot, standing, auto: (
        m.hand_pushes.append((slot, tuple(standing), auto)), job("hand-push", pushed_hand(slot), m.fail["hand"])()))
    monkeypatch.setattr(web_turn, "twist_of", lambda m_, at: 4.0)
    monkeypatch.setattr(web_turn, "start_move", lambda m_, source, yaw, cell, dry, lying, auto=False: job(
        "move-dry" if dry else "move", (lambda: None) if dry else moved(cell), [] if dry else m.fail["move"])())
    monkeypatch.setattr(web_turn, "flip_spot_problem", lambda m_: None)
    monkeypatch.setattr(web_turn, "find_back", lambda m_, near, *a, **k: None if table.back is None
                        or np.hypot(*(table.back - near)) > 10 else dict(x_mm=float(table.back[0]), y_mm=float(table.back[1]), yaw_deg=0.0))
    m.waits = []                          # readiness answers to give before "ready", for the wait test
    monkeypatch.setattr(m, "_readiness", lambda arm: m.waits.pop(0) if m.waits else dict(ready=True, checks=[]))
    if push_ok or move_ok:
        web_turn.save(m, dict(survey="survey", push_ok=push_ok, move_ok=move_ok))
    return m, runs


def start(m, slot="W39", ask=False, from_spot=False):
    hand = web_turn.hand_now(m)
    plan = dict(slot=slot, layer="upper", arm="right" if int(slot[1:]) <= 20 else "left", pin=[1, 1], drop=[2, 2], hand=hand)
    m.turn = web_turn.Turn(m, plan, hand, web_turn.tracker_for(hand), ask=ask, from_spot=from_spot)
    m.turn.start()
    return m.turn


def wait_need(m, kind=None, limit=15):
    end = time.monotonic() + limit
    while time.monotonic() < end:
        m.last_poll = time.monotonic()
        t = m.turn
        if t.need is not None or not t.active:
            assert kind is None or (t.need or {}).get("kind") == kind, (t.need, t.outcome, t.note, t.cycle.log[-1:])
            return t.need
        time.sleep(0.02)
    raise AssertionError((m.turn.note, m.turn.cycle.status))


def say(m, **kw):
    m.command(dict(action="turn_answer", id=m.turn.need["id"], **kw))


def over(m, limit=15):
    assert wait_need(m, limit=limit) is None
    m.turn.join(5)
    m.closed.set()
    return m.turn


def test_one_press_plays_the_drawn_tile_and_the_camera_confirms_it(tmp_path, monkeypatch):
    table = Table("9m")
    m, runs = setup(tmp_path, monkeypatch, table, push_ok=True)
    start(m)
    t = over(m)
    assert t.outcome == "done" and runs == ["draw", "flip", "auto True", "push", "move"], (t.outcome, t.note, t.cycle.log)
    assert t.cycle.choice["source"] == "drawn" and "lies on DH07" in t.note and web_turn.load(m)["river"] == ["DH07"]
    assert m.status()["turn"]["run"]["outcome"] == "done"


def test_the_first_push_asks_and_the_operators_yes_unlocks_the_next(tmp_path, monkeypatch):
    m, runs = setup(tmp_path, monkeypatch, Table("9m"))
    start(m)
    wait_need(m, "review")
    assert "auto False" in runs
    say(m, say="yes")
    assert over(m).outcome == "done" and web_turn.load(m)["push_ok"] is True
    m.server.pickup_check.survey = {"calibration": "moved"}         # a new camera survey locks it again
    assert not web_turn.load(m).get("push_ok")


def test_ask_before_each_motion(tmp_path, monkeypatch):
    m, runs = setup(tmp_path, monkeypatch, Table("9m"), push_ok=True)
    start(m, slot="W01", ask=True)
    for n in range(4):                                       # the move on to DH07 asks too
        need = wait_need(m, "go")
        assert len([r for r in runs if r in ("draw", "flip", "push", "move")]) == n, need
        say(m, say="go")
    t = over(m)
    assert t.outcome == "done" and "auto False" in runs      # asking also covers the questions inside the push


def test_a_split_reading_asks_for_the_tile(tmp_path, monkeypatch):
    """2026-12-17, real flip: a 7 bamboo read as 7s in 284 and as 9s in 61 pictures (82 %, now taken: READ_MAJORITY).
    A 60 % split still asks."""
    table = Table("7s", reads=["7s"] * 3 + ["9s"] * 2)
    m, runs = setup(tmp_path, monkeypatch, table, push_ok=True)
    start(m)
    need = wait_need(m, "face")
    assert set(need["guesses"]) == {"7s", "9s"} and runs == ["draw", "flip"]
    with pytest.raises(ValueError, match="Choose the tile"):
        say(m, say="face", face="0x")
    table.drawn = "9m"
    say(m, say="face", face="9m")                # whatever the operator says is what counts
    assert over(m).cycle.drawn == "9m"


def test_a_hand_tile_is_moved_by_hand_and_still_checked(tmp_path, monkeypatch):
    """H16 and H17 are out of the arm's reach (hand_insert.CELLS): a person stands the new tile in, then lays the discard."""
    monkeypatch.setattr(web_turn, "HAND_PUSH", False)          # the old removal: hand_insert carry to the flip spot
    table = Table("5s")                          # 1z goes
    m, runs = setup(tmp_path, monkeypatch, table, push_ok=True)
    start(m)
    need = wait_need(m, "hand")                  # first the new tile goes into the free cell next to the discard
    assert "5s" in need["text"] and "H17" in need["text"] and runs == ["draw", "flip"]
    table.rack[16], table.stands = "5s", None
    say(m, say="done")
    need = wait_need(m, "hand")                  # then the discard comes out of the hand
    assert "1z" in need["text"] and "H16" in need["text"] and "DH01" in need["text"]
    say(m, say="done")
    need = wait_need(m, "fix")                   # nothing lies on DH01: "done" alone never ends the turn
    assert "done" not in need["answers"]
    table.lies["hand"] = ("1z", np.array(DISCARD_CELLS["DH01"]) + [3, -2])
    say(m, say="retry")
    wait_need(m, "fix")                          # the old cell still shows 1z
    table.rack[15] = None
    say(m, say="retry")
    t = over(m)
    assert t.outcome == "done" and t.cycle.hand_map["H17"] == "5s" and "H16" not in t.cycle.hand_map
    assert "push" not in runs and runs[-1] == "move"


def test_the_arm_carries_hand_tiles_inside_its_cells(tmp_path, monkeypatch):
    """1z in H10 and the free cell H12, both in hand_insert.CELLS: the arm stands the new tile into H12, takes 1z out to
    the flip spot, and the push lays it on DH01. Each kind has one dry run and the operator's yes first."""
    monkeypatch.setattr(web_turn, "HAND_PUSH", False)          # the old removal: hand_insert carry to the flip spot
    monkeypatch.setattr(web_turn, "INSERT_BY_PERSON", False)
    table = Table("5s")
    table.rack = [*HAND[:9], "1z", "2s", None, *HAND[10:15]]      # H10 1z, H12 free, 16 tiles
    m, runs = setup(tmp_path, monkeypatch, table, push_ok=True)
    carried = []

    def fake_start(m_, kind, source, target, others, lying, dry, auto=False):
        carried.append((kind, dry, np.round(source).tolist(), np.round(target).tolist(), sorted(others)))
        if not dry and kind == "insert":
            table.rack[11], table.stands = "5s", None
        if not dry and kind == "remove":
            table.rack[9], table.drawn, table.reads, table.stands = None, "1z", ["1z"], STAND + [1, 1]
        m_.job = SimpleNamespace(out=tmp_path / kind, mode=kind, completed=True, finished=True, torque_on=False, arm="left",
                                 log=lambda ev: None, status="done", prompt=None, prompt_keys=(), prompt_id=None, temps={},
                                 offset_mm=None, stop_requested=False)

    monkeypatch.setattr(web_turn, "start_carry", fake_start)
    start(m)
    need = wait_need(m, "review")
    assert "standing the new tile into" in need["text"] and carried[-1][:2] == ("insert", True)
    say(m, say="yes")
    need = wait_need(m, "review")
    assert "taking a tile out" in need["text"] and carried[-1][:2] == ("remove", True)
    say(m, say="yes")
    t = over(m)
    assert t.outcome == "done", (t.note, t.cycle.log[-1:])
    ins, rem = carried[1], carried[3]
    assert ins[:2] == ("insert", False) and rem[:2] == ("remove", False)
    assert np.allclose(ins[3], hu_push.slot_xy("H12"), atol=1) and np.allclose(rem[2], hu_push.slot_xy("H10"), atol=1)
    assert np.allclose(rem[3], STAND, atol=1) and "H10" in ins[4] and "H12" not in ins[4] and "H12" in rem[4] and "H10" not in rem[4]
    assert t.cycle.hand_map["H12"] == "5s" and "H10" not in t.cycle.hand_map and runs[-1] == "move"
    assert web_turn.load(m)["carry_ok_insert"] is True and web_turn.load(m)["carry_ok_remove"] is True


def test_a_carry_dry_run_answered_no_goes_to_a_person(tmp_path, monkeypatch):
    monkeypatch.setattr(web_turn, "HAND_PUSH", False)          # the old removal: hand_insert carry to the flip spot
    monkeypatch.setattr(web_turn, "INSERT_BY_PERSON", False)
    table = Table("5s")
    table.rack = [*HAND[:9], "1z", "2s", None, *HAND[10:15]]
    m, runs = setup(tmp_path, monkeypatch, table, push_ok=True)
    carried = []
    monkeypatch.setattr(web_turn, "start_carry", lambda m_, kind, *a, **k: (carried.append((kind, a[-1])), setattr(
        m_, "job", SimpleNamespace(out=tmp_path / kind, mode=kind, completed=True, finished=True, torque_on=False, arm="left",
                                   log=lambda ev: None, status="done", prompt=None, prompt_keys=(), prompt_id=None,
                                   temps={}, offset_mm=None, stop_requested=False))))
    start(m)
    wait_need(m, "review")
    say(m, say="no")
    need = wait_need(m, "hand")
    assert "H12" in need["text"] and carried == [("insert", True)]
    m.turn.stop()
    over(m)


def test_a_failed_run_pauses_and_can_be_repeated_or_done_by_hand(tmp_path, monkeypatch):
    table = Table("9m")
    m, runs = setup(tmp_path, monkeypatch, table, push_ok=True)
    m.fail["draw"][:] = [False]
    m.fail["flip"][:] = [False]
    start(m, slot="W01")
    assert "STOPPED: contact" in wait_need(m, "fix")["text"]
    say(m, say="retry")
    wait_need(m, "fix")
    table.back, table.stands = None, STAND       # the operator flipped it
    say(m, say="done")
    assert over(m).outcome == "done" and runs == ["draw", "draw", "flip", "auto True", "push", "move"]


def test_a_push_that_refused_and_went_back_is_tried_once_more_by_itself(tmp_path, monkeypatch):
    m, runs = setup(tmp_path, monkeypatch, Table("9m"), push_ok=True)
    m.fail["push"][:] = ["returned"]
    start(m)
    assert over(m).outcome == "done" and runs == ["draw", "flip", "auto True", "push", "auto True", "push", "move"]


def test_a_push_that_refused_twice_asks_a_person_with_the_by_hand_way(tmp_path, monkeypatch):
    table = Table("9m")
    m, runs = setup(tmp_path, monkeypatch, table, push_ok=True)
    m.fail["push"][:] = ["returned", "returned"]
    start(m)
    need = wait_need(m, "fix")
    assert "could not line up" in need["text"] and "9m from the flip spot face up on DH01 by hand" in need["text"], need
    assert need["answers"] == ["retry", "done", "end"] and runs.count("push") == 2
    table.lies["drawn"], table.stands = (table.drawn, np.array(DISCARD_CELLS["DH01"]) + [1.0, 0.0]), None   # by hand
    say(m, say="done")
    assert over(m).outcome == "done" and runs.count("push") == 2


def test_the_draw_waits_for_checks_that_wait_and_pauses_on_a_bad_one(tmp_path, monkeypatch):
    """2026-12-17 mock walk: the reach map was still being worked out, so the draw failed at once each time."""
    wait = dict(ready=False, checks=[dict(name="Arm reach", state="wait", text="Working out what the left arm can reach")])
    bad = dict(ready=False, checks=[dict(name="Depth and tile check", state="bad", text="The GPU job stopped")])
    m, runs = setup(tmp_path, monkeypatch, Table("9m"), push_ok=True)
    m.waits[:] = [wait, wait, bad]
    start(m)
    need = wait_need(m, "fix")
    assert "The GPU job stopped" in need["text"] and runs == [] and not m.waits
    m.waits[:] = [wait]
    say(m, say="retry")
    assert over(m).outcome == "done" and runs == ["draw", "flip", "auto True", "push", "move"]


def test_stop_ends_the_turn_and_other_runs_wait_for_it(tmp_path, monkeypatch):
    m, runs = setup(tmp_path, monkeypatch, Table("9m"), push_ok=True)
    start(m, ask=True)
    wait_need(m, "go")
    for action in ("start", "flip_start", "go_default", "go_default_both", "fold_both", "hu_both_start", "take_push"):
        with pytest.raises(ValueError, match="full turn is running"):
            m.command(dict(action=action))
    with pytest.raises(ValueError, match="already running"):
        m.command(dict(action="turn_start", slot="W39", layer="upper", from_spot=False, ask=True, balls=True, ack=True))
    m.command(dict(action="stop"))
    assert over(m).outcome == "stopped" and runs == []


def test_stop_reaches_the_run_that_is_moving(tmp_path, monkeypatch):
    m, runs = setup(tmp_path, monkeypatch, Table("9m"), push_ok=True)
    j = SimpleNamespace(out=tmp_path, completed=False, finished=False, torque_on=True, stop_requested=False, arm="left", mode="grasp",
                        status="moving", prompt=None, prompt_keys=(), prompt_id=None, temps={}, offset_mm=None,
                        client=object(), say=lambda s: None, log=lambda ev: None)
    def request_stop(): j.stop_requested = j.finished = True; j.torque_on = False
    j.request_stop = request_stop
    monkeypatch.setattr(m, "_start", lambda body, place=None, place_yaw=None: setattr(m, "job", j))
    start(m)
    time.sleep(0.3)
    m.last_poll = time.monotonic()
    assert m.turn.active and not j.stop_requested
    m.command(dict(action="stop"))
    assert over(m).outcome == "stopped" and j.stop_requested


def test_a_tile_that_stands_too_far_is_not_pushed(tmp_path, monkeypatch):
    table = Table("9m")
    m, runs = setup(tmp_path, monkeypatch, table, push_ok=True)
    start(m, ask=True)
    wait_need(m); say(m, say="go")
    wait_need(m); say(m, say="go")
    wait_need(m, "go")
    m.turn.stand = STAND + [14, 0]
    say(m, say="go")
    assert "would end" in wait_need(m, "fix")["text"] and "push" not in runs
    m.command(dict(action="stop"))
    over(m)


def test_the_hand_must_be_sixteen_sure_tiles(tmp_path, monkeypatch):
    table = Table()
    m, _ = setup(tmp_path, monkeypatch, table)
    assert len(web_turn.hand_now(m)) == 16
    table.rack[16] = "3p"
    with pytest.raises(ValueError, match="16 tiles"):
        web_turn.hand_now(m)
    table.rack[16] = None
    m.server.hand_watch = SimpleNamespace(view=lambda: dict(rack=list(table.rack), shaky=["H04"]))
    with pytest.raises(ValueError, match="H04"):
        web_turn.hand_now(m)
    table.lies["x"] = ("3p", np.array(DISCARD_CELLS["DH01"]) + [8, 0])
    with pytest.raises(ValueError, match="must be free"):
        web_turn.cell_clear(m)
    m.closed.set()


def test_box_places_match_the_real_flipped_tile():
    """The detector's box on run 20261217-171354, whose face edge was measured by hand at (-40.4, 85.6)."""
    assert np.hypot(*(web_turn.standing_xy(SURVEY, [526, 329, 568, 366]) - [-33.4, 85.6])) < 4
    for xy in (STAND, STAND + [5, -4]):
        assert np.hypot(*(web_turn.standing_xy(SURVEY, standing_box(xy)) - xy)) < 2.5
        assert np.hypot(*(web_turn.lying_xy(SURVEY, lying_box(xy)) - xy)) < 2


@pytest.fixture(scope="module")
def left():
    models, others = hand_pick.arm_models(default_pose=False)
    return models["left"], others["left"]


def test_the_flip_happens_only_on_the_turns_spot(left):
    model, other = left
    import json

    from scripts import grasp_tile as gt
    hover = json.loads((gt.WS / gt.POSES_BY_ARM["left"]).read_text())["hover_test"]["raw"]
    around = web_flip.Around(heights(), web_flip.Gripper(model, web_flip.args_for().open_raw), other)
    f = np.array(web_turn.FLIP_MM)
    c = web_flip.choose(model, around, [*(f + [2, -3]), 14.0], 4.0, hover, f)
    assert c["spot"] is None                               # where it lies
    for xy, yaw in (([-26.0, 83.0], 0.0), (web_turn.SHARED_MM, -32.0)):
        c = web_flip.choose(model, around, [*xy, 14.0], yaw, hover, f)
        assert np.allclose(c["spot"] * 1000, f)
    assert web_flip.choose(model, around, [-26.0, 83.0, 14.0], 0.0, hover)["spot"] is None     # the flip tab as before


@pytest.mark.parametrize("contact", [False, True])
def test_the_push_of_the_flipped_tile_on_a_fake_motor_server(tmp_path, monkeypatch, left, contact):
    model, other = left
    monkeypatch.setenv("MAHJONG_RUNS_DIR", str(tmp_path))
    m = web(tmp_path, monkeypatch)
    feed = SimpleNamespace(get=lambda: (None, 0.0))
    around = web_flip.Around(heights(), web_flip.Gripper(model, hu_push.closed_grip_raw("left")))
    monkeypatch.setattr(web_turn, "look_around", lambda *a: around)
    job = web_turn.push_job(m, SimpleNamespace(feeds={"rgb": feed, "left": feed}), STAND, False)
    assert isinstance(job, default_hold.Holds)
    job.own_process, job.avoid = False, other
    off = np.array([3.0, -2.0])
    job.first_registration = lambda frame, xy: (np.asarray(xy) - off, dict(shift_mm=[0, 0], margin_mm=1.0))
    job.wrist_frame = lambda name: np.zeros((720, 1280, 3), np.uint8)
    server = FakeServer(hu_push.rest_raw("left"))
    ranges = json_ranges("left")
    server.hello["ranges"] = ranges
    server.contact_on = (lambda: model.tip(model.q(server.pos))[0] * 1000 > STAND[0] - 12) if contact else None
    asked = []
    job.motor_client = lambda: server
    job.gate = lambda prompt, keys=("c",), **kw: asked.append(prompt) or ("r" if "r" in keys else "c")
    job.run()
    tips = np.array([model.tip(model.q(c[1]["goal"])) * 1000 for c in server.calls if c[0] == "move"])
    assert len(asked) >= 2                                 # before torque, and before the tile is touched
    if contact:
        assert not job.completed and job.pushed == []
        # a stop in contact is no refusal: it still waits for the operator, and the turn keeps its reason
        assert not job.returned_by_itself and job.why_stopped and any("STOPPED - arm is holding" in a for a in asked)
    else:
        assert job.completed and job.pushed == ["drawn"] and not job.torque_on, job.status
        tips = tips + [*off, 0]                             # where the arm really goes
        low = tips[tips[:, 2] < 40]
        assert low[:, 0].max() > STAND[0] - 7 + hu_push.PUSH_PAST_MM - 6       # through the face
        assert low[:, 0].min() > hu_push.slot_xy("H13")[0] + 12                        # and never back into the hand
    m.closed.set()


def test_a_line_up_refusal_goes_back_by_itself_and_never_waits_on_a_key(tmp_path, monkeypatch, left):
    # 2026-12-19 16:50: the push stopped above the tile with "two corrections both fit" and held the arm for r or h, so
    # the turn waited. Now two pictures are tried, then the arm goes back the way h does and the turn decides.
    model, other = left
    monkeypatch.setenv("MAHJONG_RUNS_DIR", str(tmp_path))
    m = web(tmp_path, monkeypatch)
    feed = SimpleNamespace(get=lambda: (None, 0.0))
    around = web_flip.Around(heights(), web_flip.Gripper(model, hu_push.closed_grip_raw("left")))
    monkeypatch.setattr(web_turn, "look_around", lambda *a: around)
    job = web_turn.push_job(m, SimpleNamespace(feeds={"rgb": feed, "left": feed}), STAND, True)
    job.own_process, job.avoid = False, other
    pictures = []

    def refuse(frame, xy):
        raise ValueError("two corrections both fit the printed layout: -5, +2 and -6, +5")
    job.first_registration = refuse
    job.wrist_frame = lambda name: pictures.append(name) or np.zeros((720, 1280, 3), np.uint8)
    server = FakeServer(hu_push.rest_raw("left"))
    server.hello["ranges"] = json_ranges("left")
    asked = []
    job.motor_client = lambda: server
    job.gate = lambda prompt, keys=("c",), **kw: asked.append(prompt) or ("r" if "r" in keys else "c")
    job.run()
    assert pictures == ["drawn_register"] * web_turn.REG_PICTURES
    assert not job.completed and not job.torque_on and job.finished
    assert "two corrections" in job.why_stopped and job.returned_by_itself
    assert not any("STOPPED - arm is holding" in a for a in asked), asked
    rest = hu_push.rest_raw("left")
    assert all(abs(server.pos[j] - rest[j]) <= 3 for j in rest), server.pos      # back where it started
    m.closed.set()


def test_a_hand_clearance_refusal_after_the_line_up_also_goes_back_by_itself(tmp_path, monkeypatch, left):
    from scripts import grasp_tile as gt
    model, other = left
    monkeypatch.setenv("MAHJONG_RUNS_DIR", str(tmp_path))
    m = web(tmp_path, monkeypatch)
    feed = SimpleNamespace(get=lambda: (None, 0.0))
    around = web_flip.Around(heights(), web_flip.Gripper(model, hu_push.closed_grip_raw("left")))
    checks = []

    def hand_check(grip, qs, what):       # fine before torque, refuses after the correction
        checks.append(what)
        if len(checks) > 1:
            raise gt.Halt(f"{what}: the gripper would come 3.0 mm from HuBot's hand")
    around.hand = SimpleNamespace(check=hand_check)
    monkeypatch.setattr(web_turn, "look_around", lambda *a: around)
    job = web_turn.push_job(m, SimpleNamespace(feeds={"rgb": feed, "left": feed}), STAND, True)
    job.own_process, job.avoid = False, other
    job.first_registration = lambda frame, xy: (np.asarray(xy) - [3.0, -2.0], dict(shift_mm=[3, -2], margin_mm=1.0))
    job.wrist_frame = lambda name: np.zeros((720, 1280, 3), np.uint8)
    server = FakeServer(hu_push.rest_raw("left"))
    server.hello["ranges"] = json_ranges("left")
    asked = []
    job.motor_client = lambda: server
    job.gate = lambda prompt, keys=("c",), **kw: asked.append(prompt) or ("r" if "r" in keys else "c")
    job.run()
    assert len(checks) == 2 and not job.completed and not job.torque_on
    assert job.returned_by_itself and "HuBot's hand" in job.why_stopped
    assert not any("STOPPED - arm is holding" in a for a in asked), asked
    m.closed.set()


def json_ranges(arm):
    import json

    from scripts import grasp_tile as gt
    return json.loads((gt.WS / gt.MOTION_BY_ARM[arm]).read_text())["validated_ranges_raw"]


def test_the_push_is_refused_when_the_hand_is_too_close(left):
    model, other = left
    grip = web_flip.Gripper(model, hu_push.closed_grip_raw("left"))
    q = [hu_push.plan_slot(model, STAND + [-8, 0], model.q(hu_push.rest_raw("left")))["q"]]
    from scripts import grasp_tile as gt
    with pytest.raises(gt.Halt, match="touch"):
        web_flip.Around(heights(), grip).check(q[0], "push")
    web_flip.Around(heights(), web_turn.Shifted(grip, [10.0, 0.0])).check(q[0], "push")      # it really stands 10 mm further out


def test_the_first_move_on_is_a_dry_run_the_operator_confirms(tmp_path, monkeypatch):
    m, runs = setup(tmp_path, monkeypatch, Table("9m"), push_ok=True, move_ok=False)
    start(m)
    need = wait_need(m, "review")
    assert "DH07" in need["text"] and runs[-1] == "move-dry"
    say(m, say="yes")
    t = over(m)
    assert t.outcome == "done" and runs[-2:] == ["move-dry", "move"] and web_turn.load(m)["move_ok"] is True


def test_a_dry_run_that_was_not_right_leaves_the_discard_on_dh01(tmp_path, monkeypatch):
    m, runs = setup(tmp_path, monkeypatch, Table("9m"), push_ok=True, move_ok=False)
    start(m)
    wait_need(m, "review")
    say(m, say="no")
    need = wait_need(m, "fix")
    assert "dry run was not right" in need["text"] and "move" not in runs
    say(m, say="end")
    t = over(m)
    assert t.outcome == "done" and "still lies on DH01" in t.note and not web_turn.load(m).get("river")


def test_a_hidden_cell_is_confirmed_by_the_operator(tmp_path, monkeypatch):
    m, runs = setup(tmp_path, monkeypatch, Table("9m"), push_ok=True)
    web_turn.save(m, dict(web_turn.load(m), river=["DH07"]))
    start(m)
    assert "Is DH14 empty" in wait_need(m, "check")["text"] and "move" not in runs
    say(m, say="no")                              # the record said free, the operator sees a tile
    assert "DH14 is not empty" in wait_need(m, "fix")["text"] and "move" not in runs
    say(m, say="retry")
    wait_need(m, "check")
    say(m, say="yes")
    need = wait_need(m, "check")
    assert "lie face up on DH14" in need["text"] and runs[-1] == "move"
    say(m, say="yes")
    assert over(m).outcome == "done" and web_turn.load(m)["river"] == ["DH07", "DH14"]


def test_a_full_river_leaves_the_discard_and_says_so(tmp_path, monkeypatch):
    m, runs = setup(tmp_path, monkeypatch, Table("9m"), push_ok=True)
    web_turn.save(m, dict(web_turn.load(m), river=list(web_turn.RIVER)))
    start(m)
    t = over(m)
    assert t.outcome == "done" and "move" not in runs and "by hand before the next turn" in t.note
    m.closed.clear()
    m.command(dict(action="turn_river", clear=True))
    assert web_turn.load(m)["river"] == [] and m.status()["turn"]["river_next"] == "DH07"


def test_a_discard_on_dh01_stays(tmp_path, monkeypatch):
    """2026-12-19 23:30, operator: "leave it on dh01, ask a person only when needed". No arm moves it after the turn."""
    monkeypatch.setattr(web_turn, "KEEP_ON_PUSH_CELL", True)
    m, runs = setup(tmp_path, monkeypatch, Table("9m"), push_ok=True)
    start(m)
    t = over(m)
    assert t.outcome == "done" and "move" not in runs and "move-dry" not in runs and "stays there" in t.note, t.note
    assert not web_turn.load(m).get("river")


def test_a_failed_move_can_be_finished_by_hand(tmp_path, monkeypatch):
    m, runs = setup(tmp_path, monkeypatch, Table("9m"), push_ok=True)
    m.fail["move"][:] = [False]
    start(m)
    need = wait_need(m, "fix")
    assert "Moving the discard to DH07" in need["text"] and "STOPPED: contact" in need["text"]
    say(m, say="done")
    assert over(m).outcome == "done" and web_turn.load(m)["river"] == ["DH07"]


def test_the_move_keeps_the_open_jaws_off_lying_tiles(left):
    """The model check behind TurnMove: setting down on DH08 next to a discard on DH07 is refused, alone it plans."""
    model, other = left
    put = hand_pick.plan_flat(model, web_turn.cell_xy("DH08"), 0.0, list(hand_pick.hand_positions().values()), None,
                              held=True)
    assert put.ok, put.reason
    qa, qg = model.q(put.raw_above), model.q(put.raw_grip)
    steps = [(1 - t) * qa + t * qg for t in np.linspace(0, 1, 8)]
    assert min(web_turn.lying_gap(model, q, put.open_raw, [web_turn.cell_xy("DH07")]) for q in steps) < 0
    assert min(web_turn.lying_gap(model, q, put.open_raw, []) for q in steps) == 99.0


def test_stop_during_the_move_says_where_to_look(tmp_path, monkeypatch):
    m, runs = setup(tmp_path, monkeypatch, Table("9m"), push_ok=True)
    m.fail["move"][:] = [False]
    start(m)
    wait_need(m, "fix")
    m.command(dict(action="stop"))
    t = over(m)
    assert "was stopped" in t.note and "DH01 must be empty" in t.note and not web_turn.load(m).get("river")


def test_a_new_camera_survey_keeps_the_river_but_locks_the_move(tmp_path, monkeypatch):
    m, _ = setup(tmp_path, monkeypatch, Table("9m"), push_ok=True)
    web_turn.save(m, dict(web_turn.load(m), river=["DH07"]))
    m.server.pickup_check.survey = {"calibration": "moved"}
    rec = web_turn.load(m)
    assert rec["river"] == ["DH07"] and not rec.get("move_ok") and not rec.get("push_ok")
    m.closed.set()


@pytest.mark.parametrize("yaw", [-9.0, 0.0, 9.0])
def test_the_strip_fit_measures_a_drawn_discard(yaw):
    import cv2

    from scripts.tile_back_fit import fit_face_up
    at, a = np.array([-24.0, 88.0]), np.radians(yaw)
    box = np.array([[x, y, z] for x in (-15, 15) for y in (-11, 11) for z in (0, 5, 14)], float)
    px = box.copy()
    px[:, :2] = box[:, :2] @ np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]]) + at
    uv = np.round(SURVEY.project(px) * 16).astype(np.int32)
    im = np.full((720, 1280, 3), 200, np.uint8)
    for rows, colour in ((box[:, 2] <= 5, (60, 130, 90)), (box[:, 2] >= 5, (225, 235, 235))):
        cv2.fillPoly(im, [cv2.convexHull(uv[rows])], colour, cv2.LINE_AA, 4)
    t = fit_face_up(im, SURVEY.project, at + [3, -3])
    assert t and abs(t["yaw_deg"] - yaw) < 3 and np.hypot(t["x_mm"] - at[0], t["y_mm"] - at[1]) < 2, t


def run_gates(job, auto, asked):
    """auto: the job's real gates (they must go through by themselves, or the run hangs), else every gate answers c."""
    import threading
    if not auto:
        job.gate = lambda prompt, keys=("c",), **kw: asked.append(prompt) or "c"
        job.run()
        return
    real = job.gate
    job.gate = lambda prompt, keys=("c",), **kw: asked.append(prompt) or real(prompt, keys, **kw)
    t = threading.Thread(target=job.run, daemon=True)
    t.start()
    t.join(60)
    assert not t.is_alive(), f"a gate waited for a press: {asked[-1:]}"
    assert sum("auto_continue" in e for e in job.events) == len(asked)


@pytest.mark.parametrize("cell", web_turn.RIVER)
@pytest.mark.parametrize("dry,auto", [(True, False), (False, False), (False, True)])
@pytest.mark.parametrize("yaw", [0.0, 9.0])
def test_the_move_runs_on_a_fake_motor_server(tmp_path, monkeypatch, left, cell, dry, yaw, auto):
    """The real TurnMove: plans with the neighbours' first discards lying, arm model 3, -2 mm off, all steps in order."""
    from tests.test_web_take import take_web
    model, other = left
    monkeypatch.setenv("MAHJONG_RUNS_DIR", str(tmp_path))
    m = take_web(tmp_path, monkeypatch)
    feed = SimpleNamespace(get=lambda: (None, 0.0), wait_newer=lambda t, timeout=5: np.zeros((720, 1280, 3), np.uint8))
    lying = [web_turn.cell_xy(k) for k in ("DL01", "DL09", "DR01", "DR02", "DF01")]
    lying += [web_turn.cell_xy(k) for k in web_turn.RIVER[:web_turn.RIVER.index(cell)]]
    source = STAND + [web_turn.LAND_MM, 0]
    job = web_turn.move_job(m, SimpleNamespace(feeds={"rgb": feed, "left": feed}), model, other, source, yaw, cell, dry, lying,
                            auto)
    assert isinstance(job, default_hold.Holds)
    off, seen, asked = np.array([3.0, -2.0]), [], []
    def line_up(model_, frame, q, dest, hide, prior):
        seen.append(np.asarray(dest, float))
        return np.asarray(dest, float) - off, dict(shift_mm=[0, 0], margin_mm=1.0)
    monkeypatch.setattr("scripts.grasp_tile.destination_check", line_up)
    server = FakeServer(hu_push.rest_raw("left"))
    job.motor_client = lambda: server
    job.wrist_frame = lambda name: np.zeros((720, 1280, 3), np.uint8)
    run_gates(job, auto, asked)
    assert job.completed and not job.torque_on, job.status
    assert np.allclose(seen[0], source) and np.allclose(seen[-1], web_turn.cell_xy(cell))
    moves = [c[1]["goal"] for c in server.calls if c[0] == "move" and c[1]["goal"] != job.rest]
    tips = np.array([model.tip(model.q(g)) * 1000 for g in moves])
    if dry:
        assert tips[:, 2].min() > 20 and len(asked) == 3
    else:
        assert len(asked) == 4                  # before torque, before going down, before the carry, before the set down
        low = tips[tips[:, 2] < 12] + [*off, 0]
        ends = [np.hypot(*(low[:, :2] - p).T).min() for p in (source, web_turn.cell_xy(cell))]
        assert max(ends) < 20, ends             # the jaws went down at both places and nowhere else
        assert all(min(np.hypot(*(p[:2] - e)) for e in (source, web_turn.cell_xy(cell))) < 20 for p in low)
    m.closed.set()


@pytest.mark.parametrize("cell, yaw, lies", [("DH07", 0.0, "DH08"), ("DH07", -9.0, "DL01")])
def test_the_move_is_refused_next_to_a_lying_tile(tmp_path, monkeypatch, left, cell, yaw, lies):
    from scripts import grasp_tile as gt
    from tests.test_web_take import take_web
    model, other = left
    monkeypatch.setenv("MAHJONG_RUNS_DIR", str(tmp_path))
    m = take_web(tmp_path, monkeypatch)
    feed = SimpleNamespace(get=lambda: (None, 0.0))
    job = web_turn.move_job(m, SimpleNamespace(feeds={"rgb": feed, "left": feed}), model, other, STAND + [32, 0], yaw, cell,
                            True, [web_turn.cell_xy(lies)])
    with pytest.raises(gt.Halt, match="lying tile"):
        job.plans()
    m.closed.set()


@pytest.mark.parametrize("action", ["turn_plan", "turn_start"])
def test_a_practice_turn_is_refused_while_a_hand_is_recorded(tmp_path, monkeypatch, action):
    m, runs = setup(tmp_path, monkeypatch, Table("9m"), push_ok=True)
    monkeypatch.setattr("scripts.next_action.game_of", lambda m_: (None, [], dict(phase="awaiting_discard")))
    body = dict(action=action, slot="W39", layer="upper", from_spot=False)
    with pytest.raises(ValueError, match="Next action button"):
        m.command(dict(body, ask=True, balls=True, ack=True) if action == "turn_start" else body)
    assert m.turn is None and runs == []
    m.closed.set()


@pytest.mark.parametrize("kind", ["insert", "remove"])
@pytest.mark.parametrize("dry,auto", [(True, False), (False, False), (False, True), (True, True)])
def test_the_hand_carry_built_by_the_turn_runs_on_a_fake_motor_server(tmp_path, monkeypatch, left, kind, dry, auto):
    """carry_job's own TurnCarry (Holds, browser gate, HandCarry): built as start_carry builds it, run against a fake
    motor server. Only the wrist looks are replaced. The dry run stays high and never opens the jaws."""
    from tests.test_hand_insert import TileServer
    from tests.test_web_take import take_web
    model, other = left
    monkeypatch.setenv("MAHJONG_RUNS_DIR", str(tmp_path))
    m = take_web(tmp_path, monkeypatch)
    feed = SimpleNamespace(get=lambda: (None, 0.0), wait_newer=lambda t, timeout=5: np.zeros((720, 1280, 3), np.uint8))
    fresh = lambda feeds, names, _: {k: (np.zeros((4, 4, 3)), time.monotonic()) for k in names}
    monkeypatch.setattr("scripts.physical_session.synchronized", fresh)
    looked = []
    monkeypatch.setattr(web_flip, "look", lambda check, image, depth, own=None, keep=None: looked.append(own) or heights())
    cell = hu_push.slot_xy("H10")
    source, target = (STAND, cell) if kind == "insert" else (cell, STAND)
    others = {f"H{n:02}": hu_push.slot_xy(f"H{n:02}") for n in range(1, 17) if n != 10}
    job = web_turn.carry_job(m, SimpleNamespace(feeds={"rgb": feed, "left": feed}), model, other, kind, source, target,
                             others, [web_turn.cell_xy("DH07")], dry, auto)
    assert job.a.auto is job.a.direct is (auto and not dry)        # a dry run always waits at its checks
    assert isinstance(job, default_hold.Holds) and job.kind == kind and np.allclose(looked[0], source)
    assert job.out.name.endswith(f"-hand-{kind}" + ("-dry" if dry else "")) and job.web_mode == job.mode
    server = TileServer(hu_push.rest_raw("left"))
    server.hello["ranges"] = dict(json_ranges("left"), gripper=server.hello["ranges"]["gripper"])
    asked = []
    job.motor_client = lambda: server
    job.wrist_frame = lambda name: np.zeros((720, 1280, 3), np.uint8)
    job.dwell = lambda: None

    def look(name, centre_mm, roll, what, hole):
        c = np.asarray(centre_mm, float)
        w = 31.0 if hole else hand_pick.WIDE_MM
        job.edges = (c[1] - w / 2, c[1] + w / 2)
        return c.copy(), w
    job.look = look
    run_gates(job, auto and not dry, asked)
    assert job.completed and not job.torque_on, job.status
    tips = np.array([model.tip(model.q(c[1]["goal"])) * 1000 for c in server.calls if c[0] == "move"])
    grips = [kw["goal"] for c, kw in server.calls if c == "gripper"]
    if dry:
        assert tips[:, 2].min() > hand_pick.ABOVE_Z_MM - 5 and max(grips, default=0) <= job.closed + 5
        assert len(asked) == 3                  # before torque, over the tile, over the target
    else:
        assert tips[:, 2].min() < hand_pick.PINCH_Z_MM + 3 and len(asked) == 4      # torque, down, carry, set down
    m.closed.set()


# 2026-12-18 ------------------------------------------------------------------------------------------------------------
class Pictures:
    """An rgb feed that hands out these pictures one after the other, each with a new stamp."""

    def __init__(self, frames):
        self.frames, self.n = list(frames), 0

    def get(self):
        f = self.frames[min(self.n, len(self.frames) - 1)]
        self.n += 1
        return f, float(self.n)


def test_find_back_tries_new_pictures_before_it_says_no(monkeypatch):
    """17:56 (turn bdd1fab00c60): one picture missed the drawn tile twice and the turn stopped. A miss followed by a
    picture that shows it is a find now. Without limit_s it is one picture, as before."""
    from scripts import tile_back_fit
    hit = dict(x_mm=-47.8, y_mm=15.0, yaw_deg=-32.0)
    monkeypatch.setattr(tile_back_fit, "fit_back", lambda frame, project, near, **kw: hit if frame == "good" else None)
    m = SimpleNamespace(server=SimpleNamespace(feeds={"rgb": Pictures([None, "bad", "good"])},
                                               pickup_check=SimpleNamespace(s=SimpleNamespace(project=None))))
    assert web_turn.find_back(m, np.array(web_turn.SHARED_MM)) is None              # no picture at all: no
    seen = []
    assert web_turn.find_back(m, np.array(web_turn.SHARED_MM), 2.0, seen) == hit
    assert seen == ["good"]
    m.server.feeds["rgb"] = Pictures(["bad"])
    t0 = time.monotonic()
    assert web_turn.find_back(m, np.array(web_turn.SHARED_MM), 0.5, seen) is None
    assert 0.4 < time.monotonic() - t0 < 1.5 and seen == ["bad"]
    far = dict(hit, x_mm=-40.0 + web_turn.PLACED_NEAR_MM + 3)                      # a tile, but not the drawn one
    monkeypatch.setattr(tile_back_fit, "fit_back", lambda *a, **k: far)
    assert web_turn.find_back(m, np.array(web_turn.SHARED_MM), 0.3) is None


def test_a_missed_tile_leaves_its_picture(tmp_path, monkeypatch):
    monkeypatch.setenv("MAHJONG_RUNS_DIR", str(tmp_path))
    path = web_turn.keep_miss([np.zeros((8, 8, 3), np.uint8)], "abc-flip")
    assert path.endswith("-abc-flip.jpg") and (tmp_path / "turn_pictures").is_dir()
    assert web_turn.keep_miss([], "x") == ""


def test_the_flip_spot_problem_says_what_lies_there():
    """17:07: "The flip spot of the turn is not empty" alone; a face down tile from an earlier try lay there."""
    h = web_flip.Heights()
    h.seen[:] = True
    f = np.array(web_turn.FLIP_MM)
    half = np.array([15.0, 11.0]) + 4
    assert web_flip.spot_problem(h.done(), f, half, "the flip spot") is None
    h.box(f + [10.0, -8.0], np.array([11.0, 15.0]), 14.0)
    why = web_flip.spot_problem(h.done(), f, half, "the flip spot")
    assert why.startswith("the flip spot is not empty: something 14 mm high lies at (") and "Clear it" in why
    h = web_flip.Heights()
    assert "does not see the flip spot" in web_flip.spot_problem(h.done(), f, half, "the flip spot")
    # free() and spot_problem() agree
    for hh in (h, web_flip.Heights()):
        assert (web_flip.spot_problem(hh.done(), f, half, "x") is None) == hh.free(f, half)


def test_a_turn_with_something_on_the_flip_spot_stops_before_the_draw(tmp_path, monkeypatch):
    """The right arm's draw (97 s) is not started when the flip after it could not happen."""
    m, runs = setup(tmp_path, monkeypatch, Table("9m"))
    monkeypatch.setattr(web_turn, "flip_spot_problem", lambda m_: "the flip spot is not empty: something 16 mm high "
                        "lies at (-30, 78) mm. Clear it")
    monkeypatch.setattr(web_turn, "hand_now", lambda m_, want=16: {})
    monkeypatch.setattr(web_turn, "cell_clear", lambda m_: None)
    monkeypatch.setattr(m, "grasp_unlocked", lambda arm="left": True)
    monkeypatch.setattr(m, "flip_unlocked", lambda: True)
    with pytest.raises(ValueError, match=r"Before the turn: the flip spot is not empty: something 16 mm high"):
        web_turn.plan_turn(m, "W01", "upper")
    assert runs == []
    m.closed.set()


def test_the_hand_row_check_keeps_5_mm_exactly():
    """18:56: the 4 mm map refused a push 6.6 mm from the hand boxes. HandRow measures it exactly, same 5 mm."""
    row = web_turn.HandRow([[-104.0, 0.0]], np.zeros((0, 3)))
    face = -104.0 + 9.0                                   # the box's front edge (tile half 7 + 2)
    assert row.gap(np.array([[face + 6.6, 0.0, 20.0]]))[0] == pytest.approx(6.6)
    assert row.gap(np.array([[face + 6.6, 0.0, 40.0]]))[0] == 99.0        # well above the tops: no matter
    q = [np.zeros(5), np.ones(5)]

    class G:
        def __init__(self, x):
            self.x = x

        def points(self, q, below_mm=1e9):
            return np.array([[self.x, 0.0, 20.0]])
    row.check(G(face + 5.5), q, "push")
    with pytest.raises(Exception, match=r"4\.0 mm from HuBot's hand"):
        row.check(G(face + 4.0), q, "push")
    seen = web_turn.HandRow([], np.array([[-90.0, 50.0, 26.0]]))     # a depth point in front of the hand
    assert seen.gap(np.array([[-86.0, 50.0, 25.0]]))[0] == pytest.approx(4.0)
    assert seen.gap(np.array([[-86.0, 50.0, 31.0]]))[0] == 99.0      # passes more than 4 mm above it


def test_a_face_in_the_hand_twice_is_taken_where_the_arm_reaches():
    """19:24: 8p stood in H09 and H16. The lowest numbered copy used to win; now a copy in H07..H15 does."""
    from xlerobot_mahjong.predictive_discard import choose_physical
    d = dict(action="discard", tile="8p", ranked=[])
    hand = {"H03": "8p", "H09": "1p", "H12": "8p", "H16": "8p"}
    assert choose_physical(d, hand, "7s", web_turn.arm_for_slot)["slot"] == "H12"
    assert choose_physical(d, {"H03": "8p", "H16": "8p"}, "7s", web_turn.arm_for_slot)["slot"] == "H03"   # none in reach
    assert choose_physical(d, hand, "7s", lambda s: "left")["slot"] == "H03"                            # no rank: as before


def test_a_person_stands_the_new_tile_in_and_the_arm_discards_the_hand_tile(tmp_path, monkeypatch):
    """19:35, operator: a person always puts the kept tile into the row. The arm takes the hand tile out (its own dry
    run first, as before) and pushes it. No "go" question and no arm run for the insert."""
    monkeypatch.setattr(web_turn, "HAND_PUSH", False)          # the old removal: hand_insert carry to the flip spot
    table = Table("5s")
    table.rack = [*HAND[:9], "1z", "2s", None, *HAND[10:15]]      # H10 1z, H12 free
    m, runs = setup(tmp_path, monkeypatch, table, push_ok=True)
    carried = []

    def fake_start(m_, kind, source, target, others, lying, dry, auto=False):
        carried.append((kind, dry))
        if not dry and kind == "remove":
            table.rack[9], table.drawn, table.reads, table.stands = None, "1z", ["1z"], STAND + [1, 1]
        m_.job = SimpleNamespace(out=tmp_path / kind, mode=kind, completed=True, finished=True, torque_on=False, arm="left",
                                 log=lambda ev: None, status="done", prompt=None, prompt_keys=(), prompt_id=None, temps={},
                                 offset_mm=None, stop_requested=False)
    monkeypatch.setattr(web_turn, "start_carry", fake_start)
    start(m, ask=True)
    asked = []
    while True:
        need = wait_need(m)
        if need is None:
            break
        asked.append((need["kind"], need["text"][:60]))
        if need["kind"] == "hand":
            assert "Please stand the new 5s" in need["text"] and "H12" in need["text"] and "takes 1z out of H10" in need["text"]
            assert need["move"] == dict(tile="5s", src="F", dst="H12")          # the 3D twin's arrow
            assert web_turn.view(m)["run"]["free"] == "H12"                      # the 3D twin's route
            assert carried == []
            table.rack[11], table.stands = "5s", None          # the person did it
            say(m, say="done")
        elif need["kind"] == "go":
            assert "stands the new" not in need["text"], need["text"]
            say(m, say="go")
        else:
            say(m, say="yes")
    assert [k for k, _ in asked].count("hand") == 1, asked
    t = over(m)
    assert t.outcome == "done", (t.note, t.cycle.log[-1:])
    assert carried == [("remove", True), ("remove", False)]
    assert t.cycle.hand_map["H12"] == "5s" and "H10" not in t.cycle.hand_map


# 2026-12-19: reads that stopped on the real table although the camera was right, and a person step without a press ------
@pytest.mark.parametrize("reads,conf", [(["9m"] * 21 + ["8m"] * 4, 0.8),      # as 12-18 19:23: 84 % at a good confidence
                                        (["9m"], 0.40)])                     # as 12-18 18:55: all pictures, low confidence
def test_a_clear_reading_goes_on_without_a_question(tmp_path, monkeypatch, reads, conf):
    table = Table(reads[0], reads)
    table.conf = conf
    m, runs = setup(tmp_path, monkeypatch, table, push_ok=True)
    start(m)
    t = over(m)
    assert t.outcome == "done", (t.note, t.cycle.log[-2:])
    assert t.cycle.drawn == reads[0] and runs[-2:] == ["push", "move"]


def test_an_unclear_reading_still_asks(tmp_path, monkeypatch):
    table = Table("7s", ["7s"] * 21 + ["9s"] * 4)
    table.conf = 0.4                       # 84 % at a low confidence: not enough
    m, runs = setup(tmp_path, monkeypatch, table, push_ok=True)
    start(m)
    need = wait_need(m, "face")
    assert "7s" in need["text"] and need["guesses"][0] == "7s"
    say(m, say="end")


def test_the_flipped_tile_is_found_14_mm_off(tmp_path, monkeypatch):
    """12-19 14:06: the tile stood 14.5 mm from where the turn looked, and 193 pictures were thrown away."""
    table = Table("9m")
    table.shift = np.array([-4.0, 13.5])        # 14.1 mm, plus the 1.4 mm of the flip fake
    m, runs = setup(tmp_path, monkeypatch, table, push_ok=True)
    start(m)
    need = wait_need(m, "fix")              # read fine; a push from that far off would miss DH01, so it still asks
    t = m.turn
    assert t.cycle.drawn == "9m", (t.note, t.cycle.log[-2:])
    read = next(e for e in t.cycle.log if e["step"]["name"] == "IDENTIFY_TILE")
    assert read["ok"] and read["evidence"]["share"] == 1.0
    assert "the push would end" in need["text"]
    say(m, say="end")


def test_the_camera_says_done_when_the_person_put_the_tile_in(tmp_path, monkeypatch):
    """Operator 12-19: no presses during the trial. The person stands the new tile in, the camera sees it in the free cell
    and the flip spot empty, and the turn goes on after AUTO_GO_S with words the page says."""
    monkeypatch.setattr(web_turn, "HAND_PUSH", False)          # the old removal: hand_insert carry to the flip spot
    monkeypatch.setattr(web_turn, "AUTO_GO_S", 0.2)
    table = Table("5s")
    table.rack = [*HAND[:9], "1z", "2s", None, *HAND[10:15]]      # H10 1z, H12 free
    m, runs = setup(tmp_path, monkeypatch, table, push_ok=True)
    web_turn.save(m, dict(web_turn.load(m), carry_ok_remove=True))
    carried = []

    def fake_start(m_, kind, source, target, others, lying, dry, auto=False):
        carried.append((kind, dry, auto))
        if not dry and kind == "remove":
            table.rack[9], table.drawn, table.reads, table.stands = None, "1z", ["1z"], STAND + [1, 1]
        m_.job = SimpleNamespace(out=tmp_path / kind, mode=kind, completed=True, finished=True, torque_on=False, arm="left",
                                 log=lambda ev: None, status="done", prompt=None, prompt_keys=(), prompt_id=None, temps={},
                                 offset_mm=None, stop_requested=False)
    monkeypatch.setattr(web_turn, "start_carry", fake_start)
    start(m, ask=False)
    need = wait_need(m, "hand")
    assert "goes on by itself" in need["text"]
    time.sleep(0.5)
    assert m.turn.need is not None and m.turn.need["id"] == need["id"]     # nothing changed yet: it keeps waiting
    table.rack[11], table.stands = "5s", None                             # the person did it, nobody presses
    end = time.monotonic() + 40
    while m.turn.need is not None and m.turn.need["id"] == need["id"] and time.monotonic() < end:
        m.last_poll = time.monotonic()
        time.sleep(0.05)
    assert m.turn.need is None or m.turn.need["id"] != need["id"], "the camera never said Done"
    t = over(m, limit=40)
    assert t.outcome == "done", (t.note, t.cycle.log[-2:])
    assert carried == [("remove", False, True)]                           # no dry run, and the arm's checks go by themselves
    assert web_turn.view(m)["run"]["say"]["text"].startswith("Thank you. The left arm starts")
    log = (tmp_path / "turns.jsonl").read_text()
    assert '"watch_done"' in log and '"done_by_operator": "INSERT_HAND_TILE"' in log


def test_a_hand_over_the_rack_never_counts_as_done(tmp_path, monkeypatch):
    monkeypatch.setattr(web_turn, "HAND_PUSH", False)          # the old removal: hand_insert carry to the flip spot
    table = Table("5s")
    table.rack = [*HAND[:9], "1z", "2s", None, *HAND[10:15]]
    m, runs = setup(tmp_path, monkeypatch, table, push_ok=True)
    monkeypatch.setattr(web_turn, "start_carry", lambda *a, **k: None)
    start(m, ask=False)
    need = wait_need(m, "hand")
    table.stands = None
    table.rack[11] = "5s"                          # the new tile is in, but a hand still covers H09 (where the arm goes)
    table.rack[8] = None
    time.sleep(8)
    assert m.turn.need is not None and m.turn.need["id"] == need["id"]
    say(m, say="end")


def test_real_carry_and_move_runs_pass_their_checks_by_themselves_only_when_asked_to():
    import inspect
    src = inspect.getsource(web_turn.move_job)
    assert "auto = bool(auto) and not dry" in src and "auto=auto, direct=auto" in src
    src = inspect.getsource(web_turn.carry_job)
    assert "auto = bool(auto) and not dry" in src and "args.dry_run, args.direct, args.auto = dry, auto, auto" in src


# 2026-12-19: the hand tile goes by the hu push of its own slot, and the flip is checked by the camera -------------------
def hand_turn(tmp_path, monkeypatch, discard_slot):
    """A turn where 5s is drawn and kept, 1z (moved from H16 to discard_slot) is thrown out, and the person stands 5s
    into the free H17."""
    table = Table("5s")
    i = int(discard_slot[1:]) - 1
    table.rack[i], table.rack[15] = table.rack[15], table.rack[i]
    assert table.rack[i] == "1z"
    m, runs = setup(tmp_path, monkeypatch, table, push_ok=True)
    return table, m, runs


def play_hand_turn(m, table, free_slot="H17", answers=None):
    """Run the turn: the person's insert is answered as done, other questions from answers (kind -> say)."""
    start(m, ask=False)
    asked = []
    while True:
        need = wait_need(m)
        if need is None:
            break
        asked.append((need["kind"], need["text"]))
        if need["kind"] == "hand" and "stand the new" in need["text"]:
            table.rack[int(free_slot[1:]) - 1], table.stands = "5s", None
            say(m, say="done")
        else:
            say(m, say=(answers or {}).get(need["kind"], "end"))
    return over(m), asked


def test_a_hand_tile_far_from_the_next_turn_is_pushed_over_and_stays(tmp_path, monkeypatch):
    table, m, runs = hand_turn(tmp_path, monkeypatch, "H06")
    t, asked = play_hand_turn(m, table)
    assert t.outcome == "done", (t.note, t.cycle.log[-1:], asked)
    assert [k for k, _ in asked] == ["hand"], asked             # only the person's insert, no other question
    assert runs == ["draw", "flip", "hand-push"] and m.hand_pushes[0][0] == "H06" and m.hand_pushes[0][2] is True
    assert "H17" in m.hand_pushes[0][1] and "H06" in m.hand_pushes[0][1]
    assert t.cycle.hand_map["H17"] == "5s" and "H06" not in t.cycle.hand_map
    assert "stays" not in t.note and "in front of H06" in t.note and "move" not in runs


def test_a_pushed_discard_in_the_next_turns_way_is_moved_to_the_river(tmp_path, monkeypatch):
    """H10 lands about 28 mm from the drag from B to F: the river move takes it on."""
    table, m, runs = hand_turn(tmp_path, monkeypatch, "H10")
    t, asked = play_hand_turn(m, table)
    assert t.outcome == "done", (t.note, t.cycle.log[-1:], asked)
    assert runs == ["draw", "flip", "hand-push", "move"], runs
    assert np.hypot(*(table.lies["hand"][1] - web_turn.cell_xy("DH07"))) < 3
    assert web_turn.load(m)["river"] == ["DH07"]
    log = (tmp_path / "turns.jsonl").read_text()
    assert '"hand_discard_stays": false' in log and "drag from the shared spot" in log


def test_a_pushed_tile_the_camera_cannot_see_is_confirmed_by_the_operator(tmp_path, monkeypatch):
    table, m, runs = hand_turn(tmp_path, monkeypatch, "H06")
    m.hand_lands = False                                    # behind the rack: the camera does not see it
    t, asked = play_hand_turn(m, table, answers=dict(check="yes"))
    assert [k for k, _ in asked] == ["hand", "check"], asked
    assert "does not see a tile in front of H06" in asked[1][1]
    assert t.outcome == "done", (t.note, t.cycle.log[-1:])


def test_a_pushed_tile_the_operator_does_not_see_pauses_the_turn(tmp_path, monkeypatch):
    table, m, runs = hand_turn(tmp_path, monkeypatch, "H06")
    m.hand_lands = False
    t, asked = play_hand_turn(m, table, answers=dict(check="no", fix="end"))
    assert [k for k, _ in asked] == ["hand", "check", "fix"], asked
    assert "1z does not lie face up in front of H06" in asked[2][1] and "face up on DH01 by hand" in asked[2][1]
    assert t.outcome == "stopped"


def test_no_push_onto_a_tile_that_already_lies_there(tmp_path, monkeypatch):
    table, m, runs = hand_turn(tmp_path, monkeypatch, "H06")
    table.lies["old"] = ("3p", np.asarray(hu_push.slot_xy("H06"), float) + [web_turn.LAND_MM, 4.0])
    start(m, ask=False)
    need = wait_need(m, "hand")
    table.rack[16], table.stands = "5s", None
    say(m, say="done")
    need = wait_need(m, "hand")
    assert "A tile already lies where the push would lay 1z" in need["text"] and "DH01" in need["text"]
    assert "hand-push" not in runs
    say(m, say="end")


def test_a_slot_outside_the_push_goes_by_hand(tmp_path, monkeypatch):
    table, m, runs = hand_turn(tmp_path, monkeypatch, "H03")
    start(m, ask=False)
    need = wait_need(m, "hand")
    table.rack[16], table.stands = "5s", None
    say(m, say="done")
    need = wait_need(m, "hand")
    assert "reaches H05 to H15 only" in need["text"] and "hand-push" not in runs
    say(m, say="end")


def test_a_failed_hand_push_done_by_a_person_is_checked_on_dh01(tmp_path, monkeypatch):
    table, m, runs = hand_turn(tmp_path, monkeypatch, "H06")
    m.fail["hand"].append(False)
    start(m, ask=False)
    wait_need(m, "hand")
    table.rack[16], table.stands = "5s", None
    say(m, say="done")
    need = wait_need(m, "fix")
    assert "face up on DH01 by hand" in need["text"]
    table.rack[5] = None
    table.lies["hand"] = ("1z", np.array(DISCARD_CELLS["DH01"]) + [2.0, 1.0])
    say(m, say="done")
    t = over(m)
    assert t.outcome == "done", (t.note, t.cycle.log[-1:])
    assert t.cycle.log[-1]["step"]["source"] == "DH01" and runs[-1] == "move"


@pytest.mark.parametrize("slot,blocks", [("H05", False), ("H06", False), ("H07", False), ("H08", False), ("H09", True),
                                         ("H10", True), ("H11", True), ("H12", True), ("H13", True), ("H14", True),
                                         ("H15", False), ("H16", False), ("H17", False)])
def test_which_pushed_discards_are_in_the_next_turns_way(slot, blocks):
    land = np.asarray(hu_push.slot_xy(slot), float) + [web_turn.LAND_MM, 0.0]
    assert (web_turn.blocks_next_turn(land) is not None) == blocks


def test_a_flip_that_fell_back_is_not_read_and_try_again_flips_once_more(tmp_path, monkeypatch):
    table = Table("9m")
    m, runs = setup(tmp_path, monkeypatch, table, push_ok=True)
    falls = [True]
    flip_ok = m._flip_start

    def flip(*a, **kw):
        if falls and falls.pop(0):            # the jaws opened and the tile lay down again, face down near F
            runs.append("flip")
            table.back, table.stands = np.array(web_turn.FLIP_MM) + [3.0, -2.0], None
            m.job = SimpleNamespace(out=tmp_path / "flip", mode="flip", completed=True, finished=True, torque_on=False,
                                    arm="left", log=lambda ev: None, status="done", prompt=None, prompt_keys=(),
                                    prompt_id=None, temps={}, offset_mm=None, stop_requested=False)
            return None
        return flip_ok(*a, **kw)
    monkeypatch.setattr(m, "_flip_start", flip)
    monkeypatch.setattr(web_turn, "STOOD_S", 1.0)
    start(m)
    need = wait_need(m, "fix")
    assert "fell back face down" in need["text"] and runs == ["draw", "flip"]
    assert m.turn.cycle.queue[0].name == "FLIP_TILE"
    say(m, say="retry")
    t = over(m)
    assert t.outcome == "done", (t.note, t.cycle.log[-1:])
    assert runs[:3] == ["draw", "flip", "flip"]
    assert '"flip_not_standing"' in (tmp_path / "turns.jsonl").read_text()


def test_a_flip_the_camera_does_not_see_standing_asks_a_person(tmp_path, monkeypatch):
    table = Table("9m")
    m, runs = setup(tmp_path, monkeypatch, table, push_ok=True)
    monkeypatch.setattr(m, "_flip_start", lambda *a, **kw: (runs.append("flip"), setattr(table, "back", None), setattr(
        m, "job", SimpleNamespace(out=tmp_path / "flip", mode="flip", completed=True, finished=True, torque_on=False,
                                  arm="left", log=lambda ev: None, status="done", prompt=None, prompt_keys=(),
                                  prompt_id=None, temps={}, offset_mm=None, stop_requested=False)))[0])
    monkeypatch.setattr(web_turn, "STOOD_S", 1.0)
    start(m)
    need = wait_need(m, "fix")
    assert "does not see the tile standing" in need["text"] and "Done" in need["text"]
    table.stands = STAND + [1, -1]                # a person stood it up
    say(m, say="done")
    t = over(m)
    assert t.outcome == "done", (t.note, t.cycle.log[-1:])


def test_next_action_does_not_lock_the_flip_and_the_turns_flip_never_waits(tmp_path, monkeypatch):
    """2026-12-19, operator: "dont lock flip in next action button". A "no" on a flip review used to stop every turn."""
    m, runs = setup(tmp_path, monkeypatch, Table("9m"))
    monkeypatch.setattr(web_turn, "hand_now", lambda m_, want=16: {})
    monkeypatch.setattr(web_turn, "cell_clear", lambda m_: None)
    monkeypatch.setattr(m, "grasp_unlocked", lambda arm="left": True)
    monkeypatch.setattr(m, "flip_unlocked", lambda: False)
    monkeypatch.setattr(web_turn, "flip_spot_problem", lambda m_: "stop here")
    with pytest.raises(ValueError, match="stop here"):      # past the old flip lock, on to the later checks
        web_turn.plan_turn(m, "W01", "upper")
    import inspect
    assert "only=FLIP_MM, auto=True" in inspect.getsource(web_turn.Turn.flip)
    assert "self.flip_unlocked() if auto is None else bool(auto)" in inspect.getsource(wm.WebMotion._flip_start)
    m.closed.set()


def test_only_the_right_arms_draw_to_b_asks_for_a_straight_tile():
    """2026-12-19 22:16: the left arm's flip needs the drawn tile on B nearly straight (BUFFER_YAW_DEG)."""
    to_b = SimpleNamespace(plan=dict(spot_mm=list(web_turn.SHARED_MM)))
    to_f = SimpleNamespace(plan=dict(spot_mm=list(web_turn.FLIP_MM)))
    assert web_turn.Turn.place_yaw(to_b, "right") == web_turn.BUFFER_YAW_DEG == 0.0
    assert web_turn.Turn.place_yaw(to_b, "left") is None and web_turn.Turn.place_yaw(to_f, "right") is None
