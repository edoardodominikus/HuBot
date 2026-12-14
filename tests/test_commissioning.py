import json
import time
from types import SimpleNamespace

import numpy as np
import pytest

from demos.game_state import OPENING_HAND
from scripts.commission_table import ROOT, Survey, checkpoints
from scripts.physical_session import Session, dashboard
from scripts.session_scan import analyze, save_result
from scripts.sync_feedback import align
from scripts.turn_evidence import publish
from xlerobot_mahjong.commissioning import Coordinator, DiscardEvidence, replay

POSE = (
    ROOT
    / json.loads((ROOT / "configs/stand_setup.json").read_text())["table_calibration"]
)


def event(n, kind, seat, **kw):
    return dict(
        event=dict(sequence=n, event_id=str(n), event_type=kind, seat=seat, **kw),
        observation=str(n),
        drawable=60 - n,
        confirmed_by="operator",
    )


def test_game():
    start = event(1, "HAND_STARTED", 0, robot_seat=0, robot_hand=OPENING_HAND)
    draw = event(2, "DRAW_CONFIRMED", 0, tile_type="8p")
    result = replay([start, draw, draw])
    d = result["decision"]
    assert d["action"] == "DISCARD" and d["ranking"][0]["tile"] == d["tile"]
    assert len(result["robot_hand"]) == 17
    with pytest.raises(ValueError):
        replay([start, draw, event(3, "DISCARD_CONFIRMED", 0, tile_type="8z")])
    discard = event(3, "DISCARD_CONFIRMED", 0, tile_type=d["tile"])
    with pytest.raises(ValueError):
        replay([start, draw, discard, event(4, "DRAW_CONFIRMED", 1)])
    passed = event(4, "NO_CLAIM_CONFIRMED", 0, source_event_id="3")
    with pytest.raises(ValueError):
        replay(
            [
                start,
                draw,
                discard,
                passed,
                event(5, "DRAW_CONFIRMED", 1, tile_type="5s"),
            ]
        )
    assert replay([start, draw, discard, passed])["current_seat"] == 1


def test_opponent_response():
    game = [
        event(1, "HAND_STARTED", 3, robot_seat=0, robot_hand=OPENING_HAND),
        event(2, "DRAW_CONFIRMED", 3),
        event(3, "DISCARD_CONFIRMED", 3, tile_type="4s"),
    ]
    answer = replay(game)["decision"]
    assert "PASS" in [a["action"] for a in answer["candidates"]]
    assert "CHI_LOW" in [a["action"] for a in answer["candidates"]]
    assert answer["response_scores"][0]["action"] == "pass"
    assert any(s["action"] == "chi" for s in answer["response_scores"])


def test_owner():
    checks = dict.fromkeys(
        [
            "calibrated",
            "authorized",
            "both_available",
            "both_parked",
            "workspace_clear",
            "swept_clear",
            "fresh",
        ],
        True,
    )
    c = Coordinator()
    for actor, flags in [
        ("left", checks),
        ("right", {}),
        ("right", dict(checks, authorized=False)),
    ]:
        with pytest.raises(ValueError):
            c.begin(1, actor, flags, "cmd")
    c.begin(1, "right", checks, "cmd")
    with pytest.raises(ValueError):
        c.begin(2, "left", checks, "cmd2")
    with pytest.raises(ValueError):
        c.finish(1, "cmd", {})
    assert not c.finish(3, "cmd", {})
    assert c.fault and c.owner == "right"
    with pytest.raises(ValueError):
        c.begin(4, "left", checks, "cmd2")
    c = Coordinator()
    for n, task in enumerate(c.view()["plan"]):
        c.begin(2 * n, task["arm"], checks, str(n), dict(action="DISCARD", tile="1s"))
        assert c.finish(
            2 * n + 1,
            str(n),
            dict(parked=True, feedback_ok=True, fresh=True, **{task["requires"]: True}),
        )
    assert c.step == 5 and not c.view()["motion_allowed"]


def test_discard():
    d = DiscardEvidence()
    tile = dict(tile="5s", seat=2, confidence=0.7, flat_xy_mm=[12, 25])
    assert not d.observe(1, 2, [tile], [], False)
    assert not d.observe(2, 2, [tile], [], True)
    assert not d.observe(3, 2, [tile], [], True)
    assert d.observe(4, 2, [tile], [], True)["face"] == "5s"
    assert not d.observe(5, 2, [tile], [], True)
    with pytest.raises(ValueError):
        d.observe(5, 2, [tile], [], True)


def test_survey(tmp_path):
    s = Survey(POSE)
    xy = np.array([[x, y, 14] for x in (-120, 0, 120) for y in (-180, 0, 180)])
    uv = s.project(xy)
    np.testing.assert_allclose(s.plane(uv), xy, atol=0.001)
    p = tmp_path / "points.csv"
    p.write_text(
        "x,y,z,u,v\n"
        + "".join(",".join(map(str, [*a, *b])) + "\n" for a, b in zip(xy, uv))
    )
    r = checkpoints(s, p)
    assert r["optical_xy"]["max_mm"] < 0.001 and r["with_old_offset_xy"]["rmse_mm"] > 25
    x, y = s.rack()[0]
    box = dict(box=[x - 5, y - 5, x + 5, y + 5], tile="5s", confidence=0.8)
    assert analyze(s, [box, box])["rack"][0] is None
    assert analyze(s, [box])["boxes"][0]["flat_xy_mm"] is None


def test_bundle(tmp_path):
    path = tmp_path / "session"
    s = Session(path, POSE, device_map={})
    now = time.monotonic()
    image = np.zeros((720, 1280, 3), np.uint8)
    feeds = {
        k: SimpleNamespace(get=lambda: (image, now), error=None)
        for k in ("rgb", "left", "right")
    }
    depth = np.full((480, 848), 1234, np.uint16)
    feeds["depth"] = SimpleNamespace(get=lambda: (depth, now - 0.18), error=None)
    s.collect(feeds)
    assert s.status["state"] == "unsynchronized"
    feeds["depth"].get = lambda: (depth, now - 0.012)
    s.collect(feeds)
    m = dashboard(path)["observation"]
    assert m["skew_ms"] == pytest.approx(12, abs=0.01)
    import cv2

    assert (
        cv2.imread(str(path / "frames" / m["bundle"] / "depth.png"), -1)[0, 0] == 1234
    )
    boxes = [
        dict(box=[x - 4, y - 4, x + 4, y + 4], tile=tile, confidence=0.8)
        for (x, y), tile in zip(s.survey.rack(), OPENING_HAND)
    ]
    save_result(path, m, image, boxes, 30, "fixture")
    s.collect(feeds)
    assert s.status["state"] == "blocked"
    rec = event(1, "HAND_STARTED", 0, robot_seat=0, robot_hand=list(OPENING_HAND))
    rec.update(observation=m["bundle"], rack=list(OPENING_HAND))
    publish(path, [rec])
    assert dashboard(path)["turn"]["state"]["current_seat"] == 0
    with pytest.raises(ValueError):
        publish(path, [])
    with pytest.raises(FileExistsError):
        Session(path, POSE, device_map={})


def test_feedback():
    a = dict(
        clock="time.monotonic",
        joints=["a", "b", "c", "d", "e", "gripper"],
        columns=["t", "src", "pos", "goal"],
        rows=[[1, "move", [1] * 6, [2] * 6]],
    )
    before, ok, old = align(a, [0.99, 1.03, 1.2])
    assert before is None and old is None
    assert ok["command_raw"]["gripper"] == 2 and ok["position_raw"]["gripper"] == 1


@pytest.mark.parametrize("rows", [False, True])
def test_reviewed_discard(tmp_path, rows):
    from scripts.physical_session import atomic
    from scripts.public_discard import propose

    path = tmp_path / "capture"
    s = Session(path, POSE, device_map={})
    image = np.zeros((720, 1280, 3), np.uint8)
    depth = np.full((480, 848), 500, np.uint16)
    t = time.monotonic() - 0.75
    feeds = {
        k: SimpleNamespace(error=None, get=lambda: (image, t))
        for k in ("rgb", "left", "right")
    }
    feeds["depth"] = SimpleNamespace(error=None, get=lambda: (depth, t))
    keys = []
    for i in range(5):
        s.collect(feeds)
        m = dashboard(path)["observation"]
        keys.append(m["bundle"])
        boxes = [
            dict(box=[x - 4, y - 4, x + 4, y + 4], tile=tile, confidence=0.8)
            for (x, y), tile in zip(s.survey.rack(), OPENING_HAND)
        ]
        if i >= 2:
            x, y = s.survey.project([[-1, 120, 14] if rows else [80, 25, 14]])[0]
            boxes.append(
                dict(box=[x - 4, y - 4, x + 4, y + 4], tile="4s", confidence=0.8)
            )
        save_result(path, m, image, boxes, 20, "fixture")
        t += 0.14
    start = event(1, "HAND_STARTED", 3, robot_hand=list(OPENING_HAND), robot_seat=0)
    start.update(observation=keys[0], rack=list(OPENING_HAND))
    draw = event(2, "DRAW_CONFIRMED", 3)
    draw.update(observation=keys[1])
    publish(path, [start, draw])
    zone = None if rows else [55, 10, 100, 40]
    candidate = propose(path, keys[1], keys[2:], zone)
    if rows:
        assert candidate["slot"] == "DL01"
    assert candidate["face"] == "4s" and candidate["requires_confirmation"]
    atomic(path / "discard_candidate.json", candidate)
    assert dashboard(path)["turn"]["state"]["unconfirmed_discard"] == candidate
    with pytest.raises(ValueError):
        propose(path, keys[1], keys[2:], [100, 100, 120, 120])
    with pytest.raises(ValueError):
        propose(path, keys[1], [keys[2]] * 3, zone)
    discard = event(3, "DISCARD_CONFIRMED", 3, tile_type="4s")
    discard.update(observation=keys[-1])
    publish(path, [start, draw, discard])
    assert "unconfirmed_discard" not in dashboard(path)["turn"]["state"]


def test_accumulating_discards():
    from scripts.discard_layout import check, positions
    from scripts.public_discard import check_row, slot_items

    assert check()[0] >= 2
    marks = {key: [y - 275, 275 - x] for key, x, y, _, _ in positions()}

    def tile(k):
        return dict(tile="4s", confidence=0.8, flat_xy_mm=marks[k])

    for seat, code in enumerate("HRFL"):
        old = {}
        for n in range(1, 17):
            key = f"D{code}{n:02}"
            current = slot_items([tile(k) for k in [*old, key]], seat)
            assert check_row(old, current, seat) == key
            old = current
        overflow = slot_items([tile(k) for k in [*old, "DX01"]], seat)
        assert check_row(old, overflow, seat) == "DX01"
        with pytest.raises(ValueError):
            check_row(overflow, old, seat)
    with pytest.raises(ValueError):
        check_row({}, slot_items([tile("DR01")], 3), 3)
    with pytest.raises(ValueError):
        slot_items([tile("DL02")] * 2, 3)


def test_rack_overlap_requires_unique_assignment():
    from scripts.session_scan import resolve_rack_overlap

    centers = [(100, 10), (60, 10), (20, 10)]

    def box(x, slots):
        return dict(box=[x - 24, 0, x + 24, 20], slots=slots, confidence=0.92)

    row = [box(80, [1, 2]), box(40, [2, 3])]
    resolve_rack_overlap(row, centers)
    assert row[0]["slots"] == [1, 2]
    row.append(box(0, [3]))
    resolve_rack_overlap(row, centers)
    assert [b["slots"] for b in row] == [[1], [2], [3]]
    assert row[0]["candidate_slots"] == [1, 2]
    for x in (78,):
        duplicate = [box(80, [1, 2]), box(x, [2])]
        resolve_rack_overlap(duplicate, centers)
        assert duplicate[0]["slots"] == [1, 2]
