import pytest

from xlerobot_mahjong.claim_review import resolve, verify_result


def state():
    return dict(
        phase="awaiting_response",
        current_seat=3,
        last_discard=dict(event_id="d3", seat=3, tile_type="3m"),
        decision=dict(
            action="CHI_HIGH", candidates=[dict(action=k) for k in ["PASS", "CHI_HIGH"]]
        ),
    )


def test_priority_and_explicit_evidence():
    s = state()
    choices = {"0": "CHI", "1": "PON", "2": "HU"}
    a = resolve(s, 50, "d3", choices)
    assert a["seat"] == 2 and a["action"] == "HU"
    with pytest.raises(ValueError, match="priority"):
        verify_result(
            a, dict(event_type="PONG_CONFIRMED", seat=1, source_event_id="d3")
        )
    assert resolve(s, 50, "d3", dict(choices, **{"2": "PASS"}))["seat"] == 1
    assert resolve(s, 50, "d3", dict(choices, **{"1": "HU"}))["seat"] == 1
    with pytest.raises(ValueError, match="discard"):
        resolve(s, 50, "d1", choices)
    for bad in [
        {"0": "PASS"},
        {"0": "KONG", "1": "PASS", "2": "PASS"},
        {"0": "PASS", "1": "CHI", "2": "PASS"},
        {"0": "PASS", "1": "PON", "2": "KONG"},
    ]:
        with pytest.raises(ValueError):
            resolve(s, 50, "d3", bad)


def test_discard_transitions_and_ambiguity():
    from scripts.turn_watch import TurnWatch

    watcher = TurnWatch()
    game = dict(
        phase="awaiting_discard", sequence=2, current_seat=1, discards=[[], [], [], []]
    )
    row = dict(
        zone="DR01",
        face="2s",
        confidence=0.95,
        point_mm=[20, 10, 14],
        depth=dict(spread_mm=2),
    )
    for i in range(1, 7):
        result = watcher.observe(
            i, [row] if i > 3 else [], {"DR01": int(i > 3)}, {}, game, [], "v"
        )
        if i < 6:
            assert result is None
    assert result["seat"] == 1 and result["compatible"] and not result["confirmed"]
    assert watcher.observe(7, [row], {"DR01": 1}, {}, game, [], "v") is None
    for problem in (
        "gap",
        "duplicate",
        "moved",
        "changed",
        "occluded",
        "weights",
        "stale",
        "repeated",
        "shared",
        "wrong",
    ):
        w = TurnWatch()
        k = "DX01" if problem == "shared" else "DL01" if problem == "wrong" else "DR01"
        for i in range(6):
            item = dict(row, zone=k)
            if i == 4 and problem == "changed":
                item["face"] = "3s"
            if i == 4 and problem == "moved":
                item["point_mm"] = [40, 30, 14]
            surface = {k: int(i >= 3)}
            if problem == "occluded" and i == 4:
                surface = {}
            frame = i + (2_000_000_000 if i >= 3 and problem == "gap" else 0)
            if problem == "repeated" and i == 5:
                frame = 4
            if problem == "stale" and i == 5:
                frame = 2
            result = w.observe(
                frame,
                [item] * (2 if problem == "duplicate" else 1),
                surface,
                {},
                game,
                [],
                "w" if problem == "weights" and i >= 4 else "v",
            )
        if problem in ("shared", "wrong"):
            assert not result["compatible"] and not result["confirmed"]
        else:
            assert result is None


def test_draw_and_claim_have_no_invented_actor():
    from scripts.turn_watch import TurnWatch

    watch = TurnWatch()
    game = dict(phase="awaiting_draw", sequence=1, current_seat=2)
    records = [
        dict(drawable=64, event=dict(event_id="open", event_type="HAND_STARTED"))
    ]
    for i in range(6):
        event = watch.observe(
            i, [], {}, dict(W01=dict(height=2 - int(i >= 3))), game, records, "v"
        )
    assert (
        event["source"] == "W01 upper"
        and event["seat"] is None
        and event["face"] is None
    )
    game.update(
        phase="awaiting_response", sequence=3, last_discard=dict(event_id="last")
    )
    records.append(dict(event=dict(event_id="last"), target=dict(slot="DF02")))
    for i in range(6, 12):
        event = watch.observe(i, [], dict(DF02=int(i < 9)), {}, game, records, "v")
    assert event["event"] == "possible claim" and event["seat"] is None


def test_occlusion_needs_clear_support_and_unchanged_neighbors():
    from scripts.turn_watch import TurnWatch

    row = dict(
        zone="DR01",
        face="2s",
        confidence=0.95,
        point_mm=[20, 10, 14],
        depth=dict(spread_mm=2),
    )
    for moved in (True, False):
        watch = TurnWatch()
        for i in range(8):
            surfaces = dict(DL01=int(not moved or i < 3))
            if i not in (3, 4):
                surfaces["DR01"] = int(i >= 5)
            event = watch.observe(
                i, [row] if i >= 5 else [], surfaces, {}, None, [], "v"
            )
            if i < 7 or moved:
                assert event is None
        if not moved:
            assert event["occluded"] == [3, 4] and event["support"] == [5, 6, 7]


def test_human_can_claim_hubot_discard():
    from scripts.turn_watch import TurnWatch

    watch = TurnWatch()
    game = dict(
        phase="awaiting_response",
        sequence=4,
        current_seat=0,
        last_discard=dict(event_id="d4"),
    )
    records = [dict(event=dict(event_id="d4"), target=dict(slot="DH01"))]
    for i in range(6):
        event = watch.observe(i, [], dict(DH01=int(i < 3)), {}, game, records, "v")
    assert event["event"] == "possible claim" and event["seat"] is None


def test_all_printed_discard_owners_are_independent_of_turn():
    from scripts.discard_layout import DISCARD_SEATS, positions
    from scripts.public_discard import slot_items

    assert set(DISCARD_SEATS) == {k for k, *_ in positions()}
    for k, x, y, *_ in positions():
        actual = "HRFLX".index(k[1])
        item = dict(tile="3m", confidence=0.9, flat_xy_mm=[y - 275, 275 - x])
        observed = slot_items([item], (actual + 1) % 4)[k]
        assert observed["seat"] == (actual if actual < 4 else None)
