"""The turn sequence and the predictive discard, with a scripted backend (no motors, no cameras)."""

import pytest

from xlerobot_mahjong import predictive_discard as pd
from xlerobot_mahjong.game_state import EventType, GameEvent, GameStateTracker
from xlerobot_mahjong.turn_cycle import Result, TurnCycle

# waiting on 5s and 8s once 1z is gone
HAND = "1m 2m 3m 4m 5m 6m 7p 8p 9p 2s 3s 4s 6s 7s 5z 1z".split()
SLOTS = {f"H{i:02}": face for i, face in enumerate(HAND, start=2)}     # H02 .. H17


def started(hand=HAND):
    t = GameStateTracker()
    t.apply_event(GameEvent("start", 1, EventType.HAND_STARTED, 0, robot_seat=0, robot_hand=tuple(hand)))
    return t


class Scripted:
    def __init__(self, face, fail=None, confidence=0.99):
        self.face, self.fail, self.confidence, self.ran = face, fail, confidence, []

    def run(self, step):
        self.ran.append((step.name, step.arm, step.source, step.target))
        if step.name == self.fail:
            self.fail = None
            return Result(False, "jaws closed on nothing")
        if step.name == "IDENTIFY_TILE":
            return Result(True, face=self.face, confidence=self.confidence)
        return Result(True)


def cycle(face, reachable=lambda s: "left", **kw):
    hand_map = kw.pop("hand_map", SLOTS)
    backend = Scripted(face, **kw)
    c = TurnCycle(started(), backend, hand_map, reachable, wall_slot=("W01", "upper"), discard_cell="DH07")
    c.start()
    return c, backend


def test_prediction_covers_the_draws_and_names_the_discard():
    p = pd.predict(started().snapshot())
    assert p["by_draw"]["9m"]["tile"] == "9m" and p["by_draw"]["5z"]["tile"] == "1z"
    assert abs(sum(pd.draw_distribution(started().snapshot()).values()) - 1) < 1e-9
    assert 0 < p["p_shanten_improves"] <= 1


def test_drawn_tile_discard_touches_no_hand_tile():
    c, backend = cycle("9m")
    assert c.run() == "done"
    assert [r[0] for r in backend.ran] == ["DRAW_TILE", "PLACE_IN_BUFFER", "FLIP_TILE", "IDENTIFY_TILE",
                                            "PICK_HAND_TILE", "DISCARD_TILE", "VERIFY_STATE"]
    assert c.choice["source"] == "drawn" and c.hand_map == SLOTS and len(c.tracker.snapshot().robot_hand) == 16


def test_drawn_tile_on_a_push_cell_is_only_pushed_over():
    backend = Scripted("9m")
    c = TurnCycle(started(), backend, SLOTS, lambda s: "left", wall_slot=("W01", "upper"), discard_cell="DH01")
    c.start()
    assert c.run() == "done"
    assert [r[0] for r in backend.ran][4:] == ["DISCARD_TILE", "VERIFY_STATE"]


def test_replacement_discards_from_the_hand_and_refills_that_slot():
    c, backend = cycle("5z")        # pairs 5z: the lone 1z goes and the hand waits on 5s 8s
    assert c.run() == "done"
    assert c.choice == dict(ok=True, source="hand", slot="H17", arm="left", tile="1z")
    # the new tile first goes into the free cell (H01 here), then the hand tile out to the flip spot and over
    assert [r[:4] for r in backend.ran][4:] == [("INSERT_HAND_TILE", "left", "F", "H01"), ("PICK_HAND_TILE", "left", "H17", "F"),
                                                ("DISCARD_TILE", "left", "F", "DH07"), ("VERIFY_STATE", None, "DH07", "H01")]
    assert c.hand_map["H01"] == "5z" and "H17" not in c.hand_map
    assert sorted(c.hand_map.values()) == sorted(c.tracker.snapshot().robot_hand)


def test_the_free_cell_nearest_the_discard_takes_the_new_tile():
    c, _ = cycle("5z")
    c.hand_map = {k: v for k, v in c.hand_map.items()}
    c.hand_map["H01"] = c.hand_map.pop("H09")       # free cell H09 now
    assert c.free_cell("H17") == "H09"
    c.hand_map["H09"] = "1m"
    with pytest.raises(ValueError, match="no free cell"):
        c.free_cell("H17")


def test_a_winning_draw_stops_before_any_discard():
    hu = "1m 2m 3m 4m 5m 6m 7p 8p 9p 2s 3s 4s 6s 7s 5z 5z".split()
    backend = Scripted("8s")
    c = TurnCycle(started(hu), backend, {f"H{i:02}": f for i, f in enumerate(hu, 2)}, lambda s: "left",
                  wall_slot=("W01", "upper"), discard_cell="DH07")
    c.start()
    assert c.run() == "hu" and backend.ran[-1][0] == "IDENTIFY_TILE"


def test_an_unreachable_discard_is_never_swapped_silently():
    c, backend = cycle("5z", reachable=lambda s: None if s == "H17" else "left")
    assert c.run() == "paused" and "no arm can take 1z" in c.paused_reason
    fallback = c.choice["fallback"]
    assert fallback["tile"] != "1z" and set(fallback["cost"]) == {"shanten", "ukeire"}
    assert not any(r[0] == "PICK_HAND_TILE" for r in backend.ran)
    assert len(c.tracker.snapshot().robot_hand) == 17       # drawn, nothing discarded


def test_failure_pauses_without_advancing_the_game_and_retry_resumes():
    c, backend = cycle("5z", fail="FLIP_TILE")
    assert c.run() == "paused" and c.tracker.snapshot().phase == "awaiting_draw"
    c.retry()
    assert c.run() == "done"


def test_unsure_face_waits_for_the_operator():
    c, _ = cycle("5z", confidence=0.4)
    assert c.run() == "paused" and c.tracker.snapshot().phase == "awaiting_draw"
    c.operator_done(face="5z")
    assert c.run() == "done"


def test_verification_can_not_be_skipped():
    c, _ = cycle("5z", fail="VERIFY_STATE")
    assert c.run() == "paused"
    with pytest.raises(ValueError):
        c.operator_done()
    assert c.tracker.snapshot().phase == "awaiting_discard"


def test_flower_asks_for_the_replacement():
    c, backend = cycle("3f")
    assert c.run() == "paused" and "flower" in c.paused_reason
    backend.face = "5z"
    c.replacement("W40", "upper")
    assert c.run() == "done" and c.tracker.snapshot().robot_flowers == ("3f",)
