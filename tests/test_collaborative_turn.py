"""Synthetic evidence only, no arms or hidden wall identities."""

from copy import deepcopy

import pytest

from scripts.collaborative_turn import CollaborativeTurn
from scripts.table_advisor import marks_for

HAND = "1m 1m 3m 4m 5m 6s 7s 8s 1p 2p 3p 7p 8p 1z 1z 2z".split()
CHECKS = dict.fromkeys(
    (
        "calibrated",
        "authorized",
        "both_available",
        "both_parked",
        "workspace_clear",
        "swept_clear",
        "fresh",
        "human_access_closed",
    ),
    True,
)
FEEDBACK = dict.fromkeys(
    ("parked", "feedback_ok", "fresh", "human_access_closed"), True
)


class Rig:
    def __init__(self):
        start = dict(
            event=dict(
                event_id="open",
                sequence=1,
                event_type="HAND_STARTED",
                seat=0,
                robot_seat=0,
                robot_hand=HAND,
            ),
            drawable=64,
            observation="100",
        )
        self.turn = CollaborativeTurn([start], "demo", "pose")
        self.rack = HAND + [None]
        self.slots = {}
        self.n = 100
        self.cmd = 0

    def begin(self):
        self.n += 1
        self.cmd += 1
        task = self.turn.task()
        self.turn.begin(self.n, str(self.cmd), task["arm"], CHECKS)
        return task

    def views(self, **station):
        boxes = [
            dict(tile=t, confidence=0.99, slots=[n], flat_xy_mm=None)
            for n, t in enumerate(self.rack, 1)
            if t
        ]
        for k, x, y in marks_for("slide"):
            if k in self.slots:
                boxes.append(
                    dict(
                        tile=self.slots[k], slots=[], flat_xy_mm=[x, y], confidence=0.98
                    )
                )
        row = dict(
            session="demo",
            calibration="pose",
            buffer=None,
            upright=None,
            rack=self.rack,
            boxes=boxes,
        )
        row.update(station)
        self.n += 3
        return [dict(deepcopy(row), bundle=str(self.n + i)) for i in (-2, -1, 0)]

    def finish(self, **station):
        views = self.views(**station)
        return self.turn.finish(self.n, str(self.cmd), FEEDBACK, views)

    def draw(self, source, face, arm):
        task = self.begin()
        assert task["arm"] == arm and task["source"] == source and "tile" not in task
        track = f"buffer-{self.cmd}"
        self.finish(buffer=track, wall_removed=source)
        assert self.begin()["arm"] != arm
        self.finish(upright=dict(tile=face, track=track, confidence=0.95))
        task = self.begin()
        if face.endswith("f"):
            self.slots[task["destination"]] = face
        else:
            self.rack[-1] = face
        self.finish()


@pytest.mark.parametrize("flowers", [False, True])
def test_public_collaborative_turn(flowers):
    rig = Rig()
    if flowers:
        rig.draw("W01 upper", "1f", "right")
        assert rig.turn.state["phase"] == "awaiting_replacement_draw"
        rig.draw("W40 upper", "2f", "left")
        rig.draw("W40 lower", "8p", "left")
        assert list(rig.turn.state["robot_flowers"]) == ["1f", "2f"]
    else:
        rig.draw("W01 upper", "8p", "right")
    goal = rig.begin()
    assert rig.turn.state["decision"]["ranking"][0]["tile"] == goal["tile"]
    index = int(goal["source"][1:]) - 1
    rig.slots["DH01"] = rig.rack[index]
    rig.rack[index] = None
    rig.finish()
    assert rig.begin()["task"] == "refill"
    rig.rack = [x for x in rig.rack if x] + [None]
    result = rig.finish()
    assert (
        result["complete"] and not result["motion_allowed"] and not result["reserved"]
    )
    assert result["state"]["phase"] == "awaiting_response"
    assert len(result["state"]["robot_hand"]) == 16
    assert {entry["task"]["arm"] for entry in result["log"]} == {"left", "right"}
    views = rig.views()
    with pytest.raises(ValueError, match="review"):
        rig.turn.review_response(rig.n, views, dict(action="All players passed"))
    state = rig.turn.review_response(
        rig.n,
        views,
        dict(
            action="All players passed",
            reviewed=True,
            discard=rig.turn.state["last_discard"]["event_id"],
            responses={"1": "PASS", "2": "PASS", "3": "PASS"},
        ),
    )["state"]
    assert state["phase"] == "awaiting_draw" and state["current_seat"] == 1


def test_transfer_requires_ownership_and_verified_postcondition():
    rig = Rig()
    with pytest.raises(ValueError, match="Human"):
        rig.turn.begin(101, "start", "right", dict(CHECKS, human_access_closed=False))
    rig.begin()
    with pytest.raises(ValueError, match="Wrong arm"):
        rig.turn.begin(102, "transfer", "left", CHECKS)
    rig.finish(buffer="one", wall_removed="W01 upper")
    rig.begin()
    with pytest.raises(ValueError, match="reservation held"):
        rig.finish(upright=dict(tile="8p", track="wrong", confidence=0.99))
    assert rig.turn.view()["owner"] == "left" and rig.turn.view()["fault"]
    assert rig.turn.state["phase"] == "awaiting_draw"
    with pytest.raises(ValueError, match="fault"):
        rig.finish(upright=dict(tile="8p", track="one", confidence=0.99))


def test_missing_feedback_blocks_transition():
    rig = Rig()
    rig.begin()
    views = rig.views(buffer="tile", wall_removed="W01 upper")
    with pytest.raises(ValueError, match="feedback"):
        rig.turn.finish(rig.n, "1", dict(FEEDBACK, feedback_ok=False), views)
    assert not rig.turn.view()["log"][0]["success"]


def test_duplicate_evidence_blocks_transition():
    rig = Rig()
    rig.begin()
    views = rig.views(buffer="tile", wall_removed="W01 upper")
    with pytest.raises(ValueError, match="duplicate"):
        rig.turn.finish(rig.n, "1", FEEDBACK, [views[0]] * 3)
