import json
from dataclasses import asdict

from demos.game_state import OPENING_HAND, replay_log
from scripts.dashboard import events
from xlerobot_mahjong.game_state import EventType, GameEvent


def test_mixed_telemetry_replays_the_same_game_events(tmp_path):
    start = asdict(
        GameEvent(
            "start", 1, EventType.HAND_STARTED, 0, robot_seat=0, robot_hand=OPENING_HAND
        )
    )
    rows = [
        {"n": 1, "type": "tracker_event", "output": start},
        {"n": 2, "type": "allocation", "output": {"arm": "right"}},
    ]
    run = tmp_path / "events.jsonl"
    run.write_text("".join(json.dumps(row) + "\n" for row in rows))
    plain = tmp_path / "game.jsonl"
    plain.write_text(json.dumps(start) + "\n")
    assert replay_log(run).snapshot() == replay_log(plain).snapshot()
    with run.open("a") as stream:
        stream.write('{"n":3')
    assert events(tmp_path) == json.loads(json.dumps(rows))


def test_repacking_keeps_the_draw_even_when_another_face_was_discarded():
    from demos.live_table import repack_slots

    slots = {1: "1z", 2: "9s", 17: "7z"}
    repack_slots(slots, 1)
    assert slots == {1: "7z", 2: "9s"}
    slots[17] = "9p"
    repack_slots(slots, 17)
    assert slots == {1: "7z", 2: "9s"}


def test_fetch_requires_depth_evidence_for_the_current_turn(tmp_path):
    import pytest

    from demos.live_table import BUFFER, LiveTable, TurnFailed

    table = LiveTable(tmp_path, None)
    table.turn_number = 1
    try:
        with pytest.raises(TurnFailed, match="Buffer observation"):
            table.stage("left", "Fetch", "awaiting_draw", requires_buffer=True)
        with pytest.raises(TurnFailed, match="Overhead depth"):
            table.verify_transfer()
        table.scene.set_tile_pose(table.wall[0], [*BUFFER, 0.0072, 0, 1, 0, 0])
        table.verify_transfer()
        table.stage("left", "Fetch", "awaiting_draw", requires_buffer=True)
        with pytest.raises(TurnFailed, match="Duplicate"):
            table.stage("left", "Fetch", "awaiting_draw", requires_buffer=True)
        assert table.tracker.snapshot().sequence == 1
    finally:
        table.scene.close()
