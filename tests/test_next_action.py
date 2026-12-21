"""The Next action button: which action it works out, and what it refuses. Fake runs, no cameras, no motors."""

import json
import time
from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import hu_push, web_turn
from scripts import next_action as na
from scripts.transfer_zone import DISCARD_CELLS
from tests.test_web_turn import STAND, Table, over, say, setup, wait_need

FULL = {f"W{i:02}": 2 for i in range(1, 41)}


@pytest.fixture(autouse=True)
def press_log(tmp_path, monkeypatch):
    """Tests never write the dashboard's own press log."""
    monkeypatch.setattr(na, "LOG", tmp_path / "next_action.jsonl")
    return na.LOG


def logged():
    return [json.loads(x) for x in na.LOG.read_text().splitlines()] if na.LOG.exists() else []


def ready(tmp_path, monkeypatch, heights=None, table=None, push_ok=True, plan=None):
    """A web_motion on the fake table whose wall reads `heights`, with web_turn's own arm checks replaced."""
    m, runs = setup(tmp_path, monkeypatch, table or Table("9m"), push_ok=push_ok)
    wall = dict(FULL, **(heights or {}))
    monkeypatch.setattr(na, "wall_now", lambda m_: (wall, {k: f"{k} unclear" for k, v in wall.items() if v is None}))
    monkeypatch.setattr(m, "_free_arm", lambda arm: None)
    monkeypatch.setattr(na, "reachable", lambda m_, slot, layer, arm: None)
    monkeypatch.setattr(na, "model_off", lambda m_, arm: None)

    def planned(m_, slot, layer, from_spot=False, want=16):
        if plan:
            raise ValueError(plan)
        web_turn.cell_clear(m_)
        return dict(slot=slot, layer=layer, arm="right" if int(slot[1:]) <= 20 else "left", pin=[1, 1], spot_mm=[2, 2],
                    hand=web_turn.hand_now(m_, want), from_spot=from_spot)
    monkeypatch.setattr(web_turn, "plan_turn", planned)
    return m, runs, wall


def nxt(m):
    return m.command(dict(action="next_plan"))["next"]


def press(m, n, ask=False, **kw):
    m.last_poll = time.monotonic()
    return m.command(dict(dict(action="next_start", slot=n["slot"], layer=n["layer"], from_spot=n["from_spot"], ask=ask,
                               balls=True, ack=True), **kw))


@pytest.mark.parametrize("change,want", [({}, ("W01", "upper")), ({"W01": 1}, ("W01", "lower")), ({"W01": 0}, ("W02", "upper")),
                                         ({f"W{i:02}": 0 for i in range(1, 25)}, ("W25", "upper"))])
def test_the_next_wall_tile(change, want):
    assert na.first_tile(dict(FULL, **change)) == want


def test_an_unsure_stack_is_never_skipped():
    with pytest.raises(na.Blocked, match="not sure .* W02"):
        na.first_tile(dict(FULL, W01=0, W02=None))
    with pytest.raises(na.Blocked, match="W01"):
        na.first_tile({"W02": 2})
    assert na.first_tile(dict(FULL, W02=None)) == ("W01", "upper")       # only the stack that is next matters
    with pytest.raises(na.Blocked, match="empty"):
        na.first_tile({k: 0 for k in FULL})


def test_it_is_the_games_own_wall_order():
    from scripts.table_advisor import wall_tile
    h = dict(FULL)
    for used in range(80):
        slot, layer = na.first_tile(h)
        assert (slot, layer) == wall_tile(used, "head")
        h[slot] -= 1


@pytest.mark.parametrize("river_full", [False, True])
def test_one_press_plays_the_turn_and_the_next_one_needs_a_free_cell(tmp_path, monkeypatch, river_full):
    """2026-12-19 23:30, operator: "leave it on dh01, ask a person only when needed". The discard stays on DH01, and the
    next turn asks a person to put it on a free cell clear of B and F."""
    table = Table("9m")
    m, runs, wall = ready(tmp_path, monkeypatch, table=table)
    if river_full:
        web_turn.save(m, dict(web_turn.load(m), river=list(web_turn.RIVER)))
    n = nxt(m)
    assert n["ready"] and (n["slot"], n["layer"], n["arm"]) == ("W01", "upper", "right") and runs == []
    press(m, n)
    end = time.monotonic() + 15
    while m.turn.active and time.monotonic() < end:
        m.last_poll = time.monotonic()
        time.sleep(0.02)
    assert m.turn.outcome == "done", m.turn.note
    assert runs == ["draw", "flip", "auto True", "push"]
    assert "stays there" in m.turn.note
    n = nxt(m)
    assert not n["ready"] and "take the 9m off DH01" in n["why"] and ("on DH06" if river_full else "on DH07") in n["why"], n
    table.lies.clear()
    wall["W01"] = 1
    n = nxt(m)
    assert n["ready"] and (n["slot"], n["layer"]) == ("W01", "lower")
    m.closed.set()


def test_one_motion_per_press(tmp_path, monkeypatch):
    m, runs, _ = ready(tmp_path, monkeypatch)
    press(m, nxt(m), ask=True)                   # the press itself is the go for the draw it named
    for done in (["draw"], ["draw", "flip"]):
        assert wait_need(m, "go") and runs == done
        say(m, say="go")
    assert over(m).outcome == "done" and runs == ["draw", "flip", "auto False", "push"]   # no move: DH01 keeps it


def test_a_changed_table_refuses_the_old_press(tmp_path, monkeypatch):
    m, runs, wall = ready(tmp_path, monkeypatch)
    n = nxt(m)
    wall["W01"] = 1
    with pytest.raises(ValueError, match="table changed.*bottom tile of W01"):
        press(m, n)
    assert m.turn is None and runs == []
    m.closed.set()


def test_the_balls_and_the_acknowledgement_stay_the_operators(tmp_path, monkeypatch):
    m, runs, _ = ready(tmp_path, monkeypatch)
    n = nxt(m)
    for kw, why in ((dict(balls=False), "4 mm balls"), (dict(ack=False), "acknowledged")):
        with pytest.raises(ValueError, match=why):
            press(m, n, **kw)
    with pytest.raises(ValueError, match="Expected the action"):
        m.command(dict(action="next_start"))
    assert m.turn is None and runs == []
    m.closed.set()


def test_every_press_is_kept_with_its_answer(tmp_path, monkeypatch):
    """2026-12-17 22:09 and 22:33: presses that "did nothing" left no trace. Now each one leaves a line."""
    m, runs, wall = ready(tmp_path, monkeypatch)
    n = nxt(m)
    assert logged()[-1] == dict(logged()[-1], action="next_plan", mode="practice", slot="W01", layer="upper", ready=True)
    m.command(dict(action="next_note", what="balls not ticked", text=n["text"]))
    m.command(dict(action="next_note", what="cancelled", text=n["text"]))
    assert [x.get("what") for x in logged()[1:]] == ["balls not ticked", "cancelled"]
    for bad in (dict(what="anything", text="x"), dict(what="cancelled"), dict(what="cancelled", text=3)):
        with pytest.raises(ValueError, match="Expected what and text"):
            m.command(dict(action="next_note", **bad))
    wall["W01"] = 1
    with pytest.raises(ValueError, match="table changed"):
        press(m, n)
    assert logged()[-1]["action"] == "next_start" and "table changed" in logged()[-1]["refused"]
    press(m, nxt(m))
    assert logged()[-1] == dict(logged()[-1], action="next_start", started=True, slot="W01", layer="lower", ask=False)
    assert over(m).outcome == "done"
    assert all("time" in x for x in logged()) and len(logged()) == 6


def test_a_refusal_before_the_plan_is_kept_too(tmp_path, monkeypatch):
    m, runs, _ = ready(tmp_path, monkeypatch, plan="W01 is out of the right arm's reach")
    n = nxt(m)
    assert not n["ready"] and n["text"] and "out of the right arm's reach" in n["why"]
    assert logged()[-1]["ready"] is False and "reach" in logged()[-1]["why"]
    m.closed.set()


def test_a_tile_behind_the_hand_comes_first(tmp_path, monkeypatch):
    table = Table("9m")
    m, _, _ = ready(tmp_path, monkeypatch, table=table)
    table.stands = STAND
    assert "flipped 9m still stands" in nxt(m)["why"]
    table.stands = None
    for spot, arm in ((web_turn.SHARED_MM, "right"), (web_turn.FLIP_MM, "left")):
        table.back = np.array(spot)
        n = nxt(m)
        assert n["ready"] and n["from_spot"] and n["arm"] == arm
    press(m, n)
    wait_need(m)
    assert m.turn.outcome == "done" and "draw" not in [e["step"]["name"] for e in m.turn.cycle.log]
    m.closed.set()


def test_the_action_is_named_even_when_the_arm_may_not(tmp_path, monkeypatch):
    m, _, _ = ready(tmp_path, monkeypatch, {f"W{i:02}": 0 for i in range(1, 9)}, plan="The right arm cannot reach W09")
    n = nxt(m)
    assert not n["ready"] and "top tile of W09" in n["text"] and "cannot reach" in n["why"]
    m.closed.set()


# A hand is being recorded: the arms play into it --------------------------------------------------------------------------
class Live:
    """The real TurnFlow on the fake table: one detector result every 20 ms, as table_twin's consumer gives them."""

    def __init__(self, tmp_path, m, table, wall, first=0):
        import threading

        from scripts import simulate_turns as sim
        from scripts import turn_flow
        self.m, self.table, self.wall, self.sim = m, table, wall, sim
        self.a = sim.FakeAdvisor(tmp_path / "session")
        self.flow = self.a.flow = turn_flow.TurnFlow(self.a, sim.CELLS)
        m.server.advisor = self.a
        self.flowers, self.stopped = [], False
        self.seen_cells = set()                  # back row cells the overhead camera sees after all (a pushed hand tile)
        threading.Thread(target=self.feed, daemon=True).start()
        self.until(lambda: self.flow.view().get("start"))
        self.flow.command(dict(say="start", dealer=first, drawable=64))
        self.until(lambda: self.flow.game()[1])

    def feed(self):
        from scripts.commission_table import digest as digest_of
        from scripts.physical_session import atomic
        while not self.stopped:
            key = str(time.monotonic_ns())
            on = {}
            for t, xy in self.table.lies.values():
                on[min(self.sim.CELLS, key=lambda k: np.hypot(*(np.array(self.sim.CELLS[k]) - xy)))] = t
            if self.table.stands is not None:
                on["DH10"] = self.table.drawn              # how a standing tile reads from above
            hidden = {f"DH{i:02}" for i in range(9, 17)} - ({"DH10"} if "DH10" in on else set()) - self.seen_cells
            boxes = [dict(tile=t, confidence=0.9, slots=[], flat_xy_mm=list(self.sim.CELLS[k]), box=[0, 0, 1, 1])
                     for k, t in on.items() if k not in hidden]
            boxes += [dict(tile=f, confidence=0.9, slots=[], flat_xy_mm=list(self.sim.FLOWER_XY[f"FL{i}"]), box=[0, 0, 1, 1])
                      for i, f in enumerate(self.flowers, 1)]
            frame = self.a.path / "frames" / key
            frame.mkdir()
            (frame / "rgb.png").write_bytes(key.encode())
            sha = digest_of(frame / "rgb.png")
            scan = dict(bundle=key, boxes=boxes, rack=list(self.table.rack), weights=self.sim.CHECKPOINT, session="sim",
                        calibration="cal", rgb_sha256=sha)
            atomic(frame / "bundle.json", dict(bundle=key, session="sim", calibration="cal", source="live", rgb_sha256=sha,
                                               arrival_monotonic_ns=dict(rgb=int(key))))
            atomic(self.a.path / "detections" / f"{key}.json", scan)
            self.a.memory[key] = scan
            self.flow.step(dict(mode="live", session="sim", version="twin", weights=self.sim.CHECKPOINT, stamp_ns=int(key),
                                marker=None, surfaces={k: int(k in on) for k in self.sim.CELLS if k not in hidden},
                                walls={k: dict(height=h) for k, h in self.wall.items()}))
            time.sleep(0.02)

    def until(self, test, limit=20):
        end = time.monotonic() + limit
        while time.monotonic() < end:
            self.m.last_poll = time.monotonic()
            if test():
                return
            time.sleep(0.02)
        raise AssertionError((self.flow.view()["text"], self.flow.problem, self.kinds()[-4:], self.m.turn and self.m.turn.note))

    def kinds(self):
        return [(r["event"]["event_type"].replace("_CONFIRMED", ""), r["event"]["seat"], r["event"].get("tile_type"))
                for r in self.flow.game()[0]]

    def nobody(self):
        """A person says that nobody claims the open discard."""
        v = self.flow.view()
        self.flow.command(dict(say="responses", discard=v["discard"], sequence=v["sequence"],
                               responses={s: "PASS" for s in v["options"] if s != "0"}))

    def human(self, seat, face, slot, stack):
        """Draws and discards. Then a person answers the claim question."""
        self.until(lambda: self.flow.game()[1]["current_seat"] in (seat, (seat - 1) % 4))
        self.wall[stack] -= 1
        self.table.lies[slot] = (face, np.array(self.sim.CELLS[slot], float))
        self.until(lambda: self.kinds()[-1][1:] == (seat, face))
        self.until(lambda: self.flow.view().get("missing"))
        self.nobody()


def live(tmp_path, monkeypatch, table=None, first=0, **kw):
    if table is None:                            # a ready hand: the lone honor it draws goes out again
        table = Table("6z")
        table.rack[15] = "5z"
    m, runs, wall = ready(tmp_path, monkeypatch, table=table, **kw)
    draw = m._start

    def drew(*a, **k):                           # the wall tile leaves the wall
        draw(*a, **k)
        if m.job.completed:
            wall[m.turn.plan["slot"]] -= 1
    monkeypatch.setattr(m, "_start", drew)
    return m, runs, table, wall, Live(tmp_path, m, table, wall, first)


def go(m, n, **kw):
    return press(m, n, **{**{k: n[k] for k in ("kind", "sequence")}, **kw})


def finish(m, g):
    g.until(lambda: not m.turn.active)
    return m.turn


def test_the_arms_play_into_a_recorded_hand(tmp_path, monkeypatch):
    """HuBot's turn, three humans, then a person moves the old discard off DH01 and HuBot draws again. Only people answer
    claims."""
    m, runs, table, wall, g = live(tmp_path, monkeypatch)
    g.until(lambda: g.flow.view().get("robot") == "draw")
    n = nxt(m)
    assert n["ready"] and n["mode"] == "game" and (n["slot"], n["layer"], n["arm"]) == ("W01", "upper", "right"), n
    go(m, n)
    g.until(lambda: g.flow.arm is None and not m.turn.active)
    assert m.turn.outcome == "done" and runs == ["draw", "flip", "auto True", "push"], (runs, m.turn.note)   # no move yet
    out = m.turn.cycle.choice["tile"]
    assert g.kinds()[1:] == [("DRAW", 0, "6z"), ("DISCARD", 0, out)]
    draw = g.flow.game()[0][1]
    assert draw["held"] == "6z" and len(draw["rack"]) == 16 and "pictures" in draw["flow_evidence"]["basis"]
    # on offer: nothing moves, and silence is not a pass (the flow reads the discard on its next camera step)
    g.until(lambda: "claim" in (nxt(m).get("why") or "").lower())
    n = nxt(m)
    assert not n["ready"] and "claim" in n["why"].lower(), n
    g.nobody()
    for seat, face, slot, stack in ((1, "1z", "DR01", "W01"), (2, "2z", "DF01", "W02"), (3, "3z", "DL01", "W02")):
        g.human(seat, face, slot, stack)
    g.until(lambda: g.flow.game()[1]["current_seat"] == 0 and g.flow.game()[1]["phase"] == "awaiting_draw")
    g.until(lambda: g.flow.view().get("robot") == "draw")
    n = nxt(m)
    assert not n["ready"] and f"take the {out} off DH01" in n["why"] and "on DH07" in n["why"], n     # no arm moves it
    assert "move" not in runs
    k = min(table.lies, key=lambda k: np.hypot(*(table.lies[k][1] - DISCARD_CELLS["DH01"])))
    table.lies[k] = (out, np.array(g.sim.CELLS["DH07"], float))                    # a person puts it there
    g.until(lambda: "DH07" in g.flow.prior(*g.flow.game()))
    assert g.flow.moves["table-3"]["slot"] == "DH07"
    n = nxt(m)
    assert n["ready"] and (n["kind"], n["slot"], n["layer"]) == ("draw", "W03", "upper"), n
    table.drawn, table.reads = "7z", ["7z"]
    go(m, n)
    assert finish(m, g).outcome == "done", m.turn.note
    assert g.kinds()[-2:] == [("DRAW", 0, "7z"), ("DISCARD", 0, "7z")] and g.flow.problem is None
    g.stopped = True
    m.closed.set()


def test_a_river_left_from_an_earlier_hand_is_dropped_at_hubots_first_turn(tmp_path, monkeypatch):
    """2026-12-19 21:06: DH07 and DH14 from the 17:25 hand blocked the first hand push of a new hand."""
    m, runs, table, wall, g = live(tmp_path, monkeypatch)
    web_turn.save(m, dict(web_turn.load(m), river=list(web_turn.RIVER)))
    g.until(lambda: g.flow.view().get("robot") == "draw")
    go(m, nxt(m))
    assert web_turn.load(m)["river"] == []
    g.until(lambda: g.flow.arm is None and not m.turn.active)
    assert m.turn.outcome == "done", m.turn.note
    web_turn.save(m, dict(web_turn.load(m), river=["DH07"]))     # once HuBot has discarded, the record is kept
    na.fresh_river(m)
    assert web_turn.load(m)["river"] == ["DH07"]
    g.stopped = True
    m.closed.set()


def test_a_stopped_arm_turn_records_nothing_more_and_a_person_finishes(tmp_path, monkeypatch):
    m, runs, table, wall, g = live(tmp_path, monkeypatch)
    m.fail["push"].append(False)
    g.until(lambda: g.flow.view().get("robot") == "draw")
    go(m, nxt(m))
    wait_need(m, "fix")
    with pytest.raises(ValueError, match="still playing"):
        g.flow.command(dict(say="next hand", unfinished=True, sequence=g.flow.view()["sequence"]))
    say(m, say="end")
    assert finish(m, g).outcome == "stopped" and g.flow.arm is None
    g.until(lambda: g.flow.view().get("suggest"))                      # the standing tile reads as DH10
    time.sleep(0.5)
    assert g.kinds()[-1] == ("DRAW", 0, "6z")                          # but it is no discard
    n = nxt(m)
    assert not n["ready"] and runs[-1] == "push"
    table.stands, table.lies["x"] = None, ("6z", np.array(DISCARD_CELLS["DH01"]))
    g.until(lambda: g.kinds()[-1] == ("DISCARD", 0, "6z"))
    g.stopped = True
    m.closed.set()


def test_a_hand_tile_discard_by_a_person_is_recorded_too(tmp_path, monkeypatch):
    monkeypatch.setattr(web_turn, "HAND_PUSH", False)      # the old removal, by hand outside hand_insert.CELLS
    m, runs, table, wall, g = live(tmp_path, monkeypatch, Table("5s"))    # 1z goes
    g.until(lambda: g.flow.view().get("robot") == "draw")
    go(m, nxt(m))
    need = wait_need(m, "hand")                  # H17, next to the discard in H16, is out of the arm's reach
    assert "5s" in need["text"] and "H17" in need["text"] and g.kinds()[-1] == ("DRAW", 0, "5s")
    table.stands, table.rack[16] = None, "5s"
    say(m, say="done")
    need = wait_need(m, "hand")
    assert "1z" in need["text"] and "H16" in need["text"]
    table.lies["x"], table.rack[15] = ("1z", np.array(DISCARD_CELLS["DH01"])), None
    say(m, say="done")
    assert finish(m, g).outcome == "done" and g.kinds()[-1] == ("DISCARD", 0, "1z"), m.turn.note
    g.stopped = True
    m.closed.set()


def test_a_flower_goes_to_a_person_and_the_arm_draws_its_replacement(tmp_path, monkeypatch):
    m, runs, table, wall, g = live(tmp_path, monkeypatch)
    table.drawn, table.reads = "3f", ["3f"]
    g.until(lambda: g.flow.view().get("robot") == "draw")
    go(m, nxt(m))
    assert "flower row" in wait_need(m, "end")["text"] and g.kinds()[-1][0] == "HAND_STARTED"
    say(m, say="end")
    finish(m, g)
    table.stands = None
    g.flowers.append("3f")                       # a person lays it in the flower row
    g.until(lambda: g.kinds()[-1] == ("FLOWER", 0, "3f"))
    g.until(lambda: g.flow.view().get("robot") == "draw")
    n = nxt(m)
    assert n["ready"] and (n["slot"], n["layer"], n["arm"]) == ("W40", "upper", "left"), n
    table.drawn, table.reads = "6z", ["6z"]
    go(m, n)
    assert finish(m, g).outcome == "done", m.turn.note
    assert g.kinds()[-2:] == [("REPLACEMENT_DRAW", 0, "6z"), ("DISCARD", 0, "6z")]
    g.stopped = True
    m.closed.set()


@pytest.mark.parametrize("put_in", [False, True])
def test_a_win_with_the_tile_the_arm_holds_out_is_a_persons_word(tmp_path, monkeypatch, put_in):
    table = Table("5s")
    table.rack = "1m 2m 3m 4m 5m 6m 7p 8p 9p 2s 3s 4s 6s 7s 5z 5z".split() + [None]
    m, runs, table, wall, g = live(tmp_path, monkeypatch, table)
    g.until(lambda: g.flow.view().get("robot") == "draw")
    go(m, nxt(m))
    assert finish(m, g).outcome == "hu" and runs == ["draw", "flip"], m.turn.note
    g.until(lambda: g.flow.view().get("choice") == "hubot self draw")
    time.sleep(0.3)
    assert g.kinds()[-1] == ("DRAW", 0, "5s") and not nxt(m)["ready"]
    call = g.flow.view()["call"]           # the page plays "Hu!" now, before anybody checked the hand
    assert call["kind"] == "HU" and call["tile"] == "5s" and call["source"]
    if put_in:                                   # a person stood the winning tile in the hand first
        table.stands, table.rack[16] = None, "5s"
        time.sleep(0.4)
    g.flow.command(dict(say="self draw", seat=0, sequence=g.flow.view()["sequence"]))
    g.until(lambda: g.kinds()[-1][0] == "HU")
    hu_calls = lambda: [c for x in g.flow.view()["saved"] for c in x["calls"] if c["kind"] == "HU"]   # noqa: E731
    g.until(hu_calls)                      # the file is written a moment before the saved list
    saved = hu_calls()
    assert [(c["seat"], c["source"]) for c in saved] == [(0, call["source"])]    # same key: the page plays it once
    g.stopped = True
    m.closed.set()


def test_the_game_must_agree_before_an_arm_starts(tmp_path, monkeypatch):
    m, runs, table, wall, g = live(tmp_path, monkeypatch)
    g.until(lambda: g.flow.view().get("robot") == "draw")
    good = nxt(m)
    table.rack[0] = "9s"
    g.until(lambda: "rack" in g.flow.view()["text"] or "hand" in g.flow.view()["text"])
    assert not nxt(m)["ready"]
    table.rack[0] = "1m"
    g.until(lambda: g.flow.view().get("robot") == "draw")
    wall["W01"] = 1                              # somebody already took HuBot's tile
    n = nxt(m)
    assert not n["ready"] and "W01" in n["why"], n
    with pytest.raises(ValueError):
        go(m, good)
    wall["W01"] = None
    assert "not sure" in nxt(m)["why"]
    wall["W01"] = 2
    with pytest.raises(ValueError, match="changed"):
        press(m, good)                           # a practice press never starts a game turn
    assert runs == [] and g.flow.arm is None
    g.stopped = True
    m.closed.set()


def test_other_players_turns_are_only_words(tmp_path, monkeypatch):
    m, runs, table, wall, g = live(tmp_path, monkeypatch, first=1)
    g.until(lambda: g.flow.view()["text"].startswith("Right draws"))
    n = nxt(m)
    assert not n["ready"] and n["text"] == "HuBot waits" and "Right draws" in n["why"]
    g.stopped = True
    m.closed.set()


def test_a_hand_without_the_flow_stays_closed_to_the_arms(tmp_path, monkeypatch):
    import json
    m, runs, _ = ready(tmp_path, monkeypatch)
    n = nxt(m)
    (tmp_path / "turn.json").write_text(json.dumps(dict(state=dict(phase="awaiting_draw", current_seat=0))))
    m.server.advisor = SimpleNamespace(flow=None, path=tmp_path)
    assert "--auto-turns" in nxt(m)["why"]
    with pytest.raises(ValueError):
        press(m, n)
    (tmp_path / "turn.json").unlink()
    assert nxt(m)["mode"] == "practice" and runs == []
    m.closed.set()


def test_no_second_turn_while_one_runs(tmp_path, monkeypatch):
    m, _, _ = ready(tmp_path, monkeypatch)
    n = nxt(m)
    press(m, n, ask=True)
    wait_need(m, "go")
    assert "still playing" in nxt(m)["why"]
    with pytest.raises(ValueError, match="still playing"):
        press(m, n)
    m.command(dict(action="stop"))
    assert over(m).outcome == "stopped"


def test_one_wrong_picture_does_not_block(tmp_path, monkeypatch):
    table = Table("9m")
    m, _, _ = ready(tmp_path, monkeypatch, table=table)
    real, n = table.read, [0]

    def flicker():
        n[0] += 1
        table.stands = STAND if n[0] % 5 == 0 else None
        return real()
    m.server.live_yolo.read = flicker
    assert na.choose(m)["slot"] == "W01"
    m.server.live_yolo.read = lambda: dict(error="Waiting for queued live YOLO")
    monkeypatch.setattr(na, "LOOK_S", 0.2)
    assert "detector is not running" in nxt(m)["why"]
    m.closed.set()


def test_a_stack_no_arm_reaches_is_handed_over_and_then_flipped(tmp_path, monkeypatch):
    table = Table("9m")
    m, runs, wall = ready(tmp_path, monkeypatch, {f"W{i:02}": 0 for i in range(1, 7)}, table=table)
    monkeypatch.setattr(na, "reachable", lambda m_, slot, layer, arm: None if int(slot[1:]) <= 6 or int(slot[1:]) >= 32
                        else f"The {arm} arm cannot reach {slot} at hover height (IK error)")
    n = nxt(m)
    assert not n["ready"] and "top tile of W07" in n["why"] and "cannot reach W07" in n["why"] and "flip spot" in n["why"]
    with pytest.raises(ValueError, match="W07"):
        press(m, dict(slot="W07", layer="upper", from_spot=False))
    table.back = np.array(web_turn.FLIP_MM)          # the person put it there
    n = nxt(m)
    assert n["ready"] and n["from_spot"] and n["arm"] == "left"
    press(m, n)
    wait_need(m)
    assert m.turn.outcome == "done" and runs[:1] == ["flip"]
    m.closed.set()


def test_the_right_arm_is_not_sent_while_its_model_is_off(tmp_path, monkeypatch):
    m, runs, _ = ready(tmp_path, monkeypatch)
    monkeypatch.setattr(na, "model_off", lambda m_, arm: 21.2 if arm == "right" else 2.0)
    n = nxt(m)
    assert not n["ready"] and "21 mm" in n["why"] and "Recalibrate the right arm" in n["why"] and "W01" in n["why"]
    monkeypatch.setattr(na, "model_off", lambda m_, arm: 3.0)
    assert nxt(m)["ready"]
    m.closed.set()


def test_model_off_reads_the_runs_of_this_calibration_only(tmp_path, monkeypatch):
    import json

    from scripts import grasp_tile as gt
    monkeypatch.setenv("MAHJONG_RUNS_DIR", str(tmp_path))
    ident = dict(arm="right", base_mm=[1.0, 2.0, 3.0], joint_map="j", lens="l", survey="s", motion="a", key="k1")
    m = SimpleNamespace(_model=lambda arm: arm, survey_id=lambda: "s")
    monkeypatch.setattr(gt, "calibration_identity", lambda model, survey: dict(ident, motion="b", key="k2"))

    def run(name, cal, shifts):
        (tmp_path / name).mkdir()
        (tmp_path / name / "events.json").write_text(json.dumps(
            [dict(calibration=cal)] + [dict(hu_register=dict(slot="H01", shift_mm=s)) for s in shifts]))
    run("20261216-224006-grasp", dict(ident, base_mm=[9.0, 9.0, 9.0]), [[0, 30]] * 9)    # an older calibration
    assert na.model_off(m, "right") is None
    run("20261217-145532-hu-right", ident, [[3.9, 16.3], [2.9, 13.3]])
    run("20261217-193417-grasp", ident, [[2.5, 21.2]])
    assert na.model_off(m, "right") == pytest.approx(16.8, abs=0.1)
    run("20261218-090000-grasp", ident, [[1, 1], [2, 0], [0, 2], [1, 2], [2, 2], [1, 0]])
    assert na.model_off(m, "right") < 3
    (tmp_path / "20261218-090000-grasp" / "events.json").unlink()
    (tmp_path / "20261218-080000-dry").mkdir()           # a finished sweep: what came before no longer counts
    (tmp_path / "20261218-080000-dry" / "events.json").write_text(json.dumps(
        [dict(calibration=ident), dict(status="Calibration sweep complete: returning to rest")]))
    assert na.model_off(m, "right") is None
    run("20261218-100000-grasp", ident, [[0, 20], [0, 19], [1, 21]])
    assert na.model_off(m, "right") == pytest.approx(20, abs=0.1)


def test_the_real_reach_of_both_arms():
    """Arm models of 2026-12-17: the right arm takes W01 to W06 to its spot, the left W32 to W40, nobody W07 to W31."""
    from scripts import web_motion as wm
    m = SimpleNamespace(_model=lambda arm: wm.WebMotion._model(m, arm), survey_id=lambda: "x",
                        server=SimpleNamespace(pickup_check=SimpleNamespace(survey={})))
    m._reach_check = lambda row, model: wm.WebMotion._reach_check(m, row, model)
    for slot, arm, ok in (("W01", "right", True), ("W06", "right", True), ("W07", "right", False), ("W20", "right", False),
                          ("W25", "left", False), ("W31", "left", False), ("W32", "left", True), ("W40", "left", True)):
        assert (na.reachable(m, slot, "upper", arm) is None) == ok, (slot, arm)


def test_start_at_default_is_taken_once(tmp_path, monkeypatch):
    from tests.test_hu_push import web
    m = web(tmp_path, monkeypatch)
    assert m.status()["auto_default"] is None and m.command(dict(action="auto_default")) == dict(go=False)
    m.auto_default = "waiting"                    # --start-at-default
    assert m.status()["auto_default"] == "waiting"
    assert m.command(dict(action="auto_default")) == dict(go=True)
    assert m.command(dict(action="auto_default")) == dict(go=False) and m.status()["auto_default"] == "taken"
    with pytest.raises(ValueError, match="only an action"):
        m.command(dict(action="auto_default", arm="left"))
    m.closed.set()


@pytest.mark.parametrize("spot, moves", [([-71.3, -47.6], False), ([-71.0, 60.0], True)])
def test_a_hand_push_discard_stays_where_it_lies_unless_in_the_way(spot, moves):
    """2026-12-19 23:14 operator: "this movement is not needed". A discard the hand push laid in front of H07 is clear of
    the next turn and stays. One laid in front of H11 lies in the drag from B to F and still moves on."""
    records = [dict(drawable=40)]
    state = dict(phase="awaiting_draw", current_seat=1, sequence=60, last_discard=dict(event_id="e9"))
    flow = SimpleNamespace(prior=lambda r, s: {"DH15": dict(id="e7", seat=0, tile="5z", flat_xy_mm=spot)})
    assert (na.settled(flow, records, state) is not None) == moves


@pytest.mark.parametrize("view_over", [False, True])
def test_no_arm_tidies_dh01_once_the_wall_is_finished(view_over):
    """2026-12-18 simulation, hand 301: the wall ran out with HuBot's old discard still on DH01. Nobody draws any more,
    so no arm moves it, even while the page's view still shows the step before."""
    records = [dict(drawable=0)]
    state = dict(phase="awaiting_draw", current_seat=0, sequence=120, last_discard=dict(event_id="e9"))
    view = dict(text="The wall is finished. Nobody won this hand" if view_over else "Nobody claimed 1z", need="wait",
                over=view_over)
    flow = SimpleNamespace(game=lambda: (records, state), view=lambda: dict(view),
                           prior=lambda r, s: {"DH01": dict(id="e7", seat=0, tile="6p")})
    m = SimpleNamespace(server=SimpleNamespace(advisor=SimpleNamespace(flow=flow)))
    with pytest.raises(na.Blocked, match="The hand is over"):
        na.recorded(m)
    records[0]["drawable"] = 1                   # one tile left: still no arm move (2026-12-19 23:30, a person moves it)
    view.update(text="Nobody claimed 1z", over=False)
    assert na.settled(flow, records, state) is None


@pytest.mark.parametrize("seat, words", [(1, "Right won"), (None, "nobody won")])
def test_an_ended_hand_is_named_and_no_practice_turn_follows_it(seat, words):
    """2026-12-19 18:00: HuBot won on Right's 6s, and Next action asked to take the 1p off DH01 for a practice draw."""
    records = [dict(event=dict(event_type="DISCARD", seat=1))]
    if seat is not None:
        records.append(dict(event=dict(event_type="HU_CONFIRMED", seat=seat)))
    state = dict(phase="ended", current_seat=1, sequence=15)
    flow = SimpleNamespace(game=lambda: (records, state), view=lambda: dict(text="The hand is over", over=True))
    m = SimpleNamespace(server=SimpleNamespace(advisor=SimpleNamespace(flow=flow)))
    assert na.game_of(m) is None                 # a practice turn from the Full turn tab stays open, as before
    with pytest.raises(na.Blocked, match=words + ".*Next hand"):
        na.choice(m)
    records.append(dict(event=dict(event_type="HU_CONFIRMED", seat=0)))
    assert na.ended(m)["won"] is True             # HuBot's own win is the hu reveal's (tests below)
    state["phase"] = "awaiting_draw"
    assert na.ended(m) is None
    assert na.ended(SimpleNamespace(server=SimpleNamespace(advisor=None))) is None


def test_a_hand_tile_the_arm_pushes_over_is_recorded_and_moved_out_of_bs_way(tmp_path, monkeypatch):
    """2026-12-19 15:47 real: the hand push laid 8p from H09 face up at (-72, 3), the game recorded it on DH13 (the
    overhead camera reads it there). 15:56 operator: it blocks the shared spot B for the next draw. Once nobody claims
    it, Next action moves it from DH13 to DH07 with the left arm, before HuBot draws again."""
    table = Table("5s")
    table.rack[9], table.rack[15] = table.rack[15], table.rack[9]      # 1z, the tile that goes, now stands in H10
    m, runs, table, wall, g = live(tmp_path, monkeypatch, table)
    g.seen_cells = {"DH12", "DH13"}

    def push(m_, slot, standing, auto):
        i = int(slot[1:]) - 1
        table.lies["x"], table.rack[i] = (table.rack[i], np.asarray(hu_push.slot_xy(slot), float) + [web_turn.LAND_MM, 0]), None
        runs.append("hand-push")
        m_.job = SimpleNamespace(out=tmp_path / "hp", mode="hand-push", completed=True, finished=True, torque_on=False, arm="left",
                                 log=lambda ev: None, status="done", prompt=None, prompt_keys=(), prompt_id=None, temps={},
                                 offset_mm=None, stop_requested=False)
    moves = []

    def move(m_, source, yaw, cell, dry, lying, auto=False):
        moves.append((np.round(source, 0).tolist(), cell, dry))
        if not dry:
            table.lies["x"] = (table.lies["x"][0], web_turn.cell_xy(cell) + [1.0, -1.0])
        runs.append("move-dry" if dry else "move")
        m_.job = SimpleNamespace(out=tmp_path / "mv", mode="take", completed=True, finished=True, torque_on=False, arm="left",
                                 log=lambda ev: None, status="done", prompt=None, prompt_keys=(), prompt_id=None, temps={},
                                 offset_mm=None, stop_requested=False)
    monkeypatch.setattr(web_turn, "start_hand_push", push)
    monkeypatch.setattr(web_turn, "start_move", move)
    try:
        g.until(lambda: g.flow.view().get("robot") == "draw")
        go(m, nxt(m))
        wait_need(m, "hand")
        table.stands, table.rack[16] = None, "5s"
        say(m, say="done")
        g.until(lambda: not m.turn.active)
        assert m.turn.outcome == "done" and "hand-push" in runs and "move" not in runs, (m.turn.note, runs)
        g.until(lambda: g.kinds()[-1] == ("DISCARD", 0, "1z"))
        assert g.flow.prior(*g.flow.game())["DH13"]["tile"] == "1z"     # (-72, 23) is nearest DH13 (-70, 13)
        g.until(lambda: g.flow.view().get("need") == "person" and g.flow.view().get("options"))
        g.nobody()
        for seat, face, slot, stack in ((1, "1z", "DR01", "W01"), (2, "2z", "DF01", "W02"), (3, "3z", "DL01", "W02")):
            g.human(seat, face, slot, stack)
        g.until(lambda: g.flow.game()[1]["current_seat"] == 0 and g.flow.game()[1]["phase"] == "awaiting_draw")
        g.until(lambda: g.flow.view().get("robot") == "draw")
        n = nxt(m)
        assert n["ready"] and n["kind"] == "move" and (n["slot"], n["layer"]) == ("DH13", "DH07"), n
        go(m, n)
        g.until(lambda: not m.turn.active)
        assert m.turn.outcome == "done", m.turn.note
        assert moves == [([-72.0, 23.0], "DH07", False)] and "shared spot B is free" in m.turn.note
        g.until(lambda: g.flow.moves.get("table-3", {}).get("slot") == "DH07")
        g.until(lambda: g.flow.arm is None and g.flow.view().get("robot") == "draw")
        n = nxt(m)
        assert n["ready"] and n["kind"] == "draw", n                  # nothing in B's way any more: HuBot draws
    finally:
        if m.turn is not None:
            m.turn.stop()
            m.turn.join(10)
        g.stopped = True
        m.closed.set()


def claim_hand(tmp_path, monkeypatch, at):
    """HuBot's real hand of 2026-12-19 17:20 (turn flow hand 20261219_162021): Far's 6s makes a Pong, then HuBot discards
    (here) 8s, which stands in `at`. Returns (m, runs, table, g, pushes) once the Pong is recorded and the discard is HuBot's."""
    table = Table("6z")
    rack = "6s 5s 5s 6s 4p 4p 9p 1p 3p 2p 3m 2m 8p 4m 7p".split()
    rack.insert(int(at[1:]) - 1, "8s")
    table.rack = rack + [None]
    m, runs, table, wall, g = live(tmp_path, monkeypatch, table, first=2)
    g.seen_cells = {"DH11", "DH12", "DH13", "DH14"}
    pushes = []

    def push(m_, slot, standing, auto):
        i = int(slot[1:]) - 1
        pushes.append((slot, tuple(standing), auto))
        table.lies["x"], table.rack[i] = (table.rack[i], np.asarray(hu_push.slot_xy(slot), float) + [web_turn.LAND_MM, 0]), None
        runs.append("hand-push")
        m_.job = SimpleNamespace(out=tmp_path / "hp", mode="hand-push", completed=True, finished=True, torque_on=False, arm="left",
                                 log=lambda ev: None, status="done", prompt=None, prompt_keys=(), prompt_id=None, temps={},
                                 offset_mm=None, stop_requested=False)
    monkeypatch.setattr(web_turn, "start_hand_push", push)
    g.human(2, "6s", "DF01", "W01")               # nobody else claims: HuBot's own answer is the engine's Pong
    g.until(lambda: g.flow.view().get("robot") == "claim")
    assert "Pong" in g.flow.view()["text"], g.flow.view()["text"]
    n = nxt(m)
    assert not n["ready"] and "by hand" in n["why"] and "6s" in n["why"], n      # the claim itself stays a person's
    del table.lies[next(k for k, v in table.lies.items() if v[0] == "6s")]    # a person takes 6s and two from the rack
    for i in [i for i, t in enumerate(table.rack) if t == "6s"][:2]:
        table.rack[i] = None
    g.until(lambda: g.kinds()[-1][:2] == ("PONG", 0))
    g.until(lambda: g.flow.view().get("robot") == "discard")
    assert g.flow.game()[1]["decision"]["tile"] == "8s"     # the engine's choice with this record
    return m, runs, table, g, pushes


def test_the_discard_after_hubots_own_pong_is_the_arms(tmp_path, monkeypatch):
    """User 2026-12-19: "build the discard after a claim turn, since we did this movement in hu movement". No draw, the
    left arm pushes the chosen hand tile over as in the hu, the flow records it from its own view."""
    m, runs, table, g, pushes = claim_hand(tmp_path, monkeypatch, "H10")
    try:
        n = nxt(m)
        assert n["ready"] and n["kind"] == "discard" and (n["slot"], n["arm"]) == ("H10", "left"), n
        assert "pushes it over from H10" in n["text"]
        go(m, n)
        g.until(lambda: not m.turn.active)
        assert m.turn.outcome == "done" and "flip" not in runs and "draw" not in runs, (m.turn.note, runs)
        slot, standing, auto = pushes[0]
        assert slot == "H10" and len(standing) == 14 and "H10" in standing and auto is True
        g.until(lambda: g.kinds()[-1] == ("DISCARD", 0, "8s"))
        assert "8s is recorded" in m.turn.note, m.turn.note
        assert g.flow.prior(*g.flow.game())["DH13"]["tile"] == "8s"
        assert g.flow.arm is None
        log = [json.loads(x) for x in (tmp_path / "turns.jsonl").read_text().splitlines()]
        assert any(r.get("step", {}).get("step", {}).get("name") == "PICK_HAND_TILE" and r["step"]["ok"] for r in log)
    finally:
        if m.turn is not None:
            m.turn.stop()
            m.turn.join(10)
        g.stopped = True
        m.closed.set()


def test_a_claim_discard_out_of_the_pushs_reach_stays_a_persons(tmp_path, monkeypatch):
    """As the real case: the discard (1p there) stood in H16, where a pushed tile would land next to wall stack W40."""
    m, runs, table, g, pushes = claim_hand(tmp_path, monkeypatch, "H16")
    try:
        n = nxt(m)
        assert not n["ready"] and "by hand" in n["why"] and "H16" in n["why"] and "H05 to H15 only" in n["why"], n
        assert pushes == []
    finally:
        g.stopped = True
        m.closed.set()


def test_a_failed_claim_discard_asks_and_a_person_finishes_it(tmp_path, monkeypatch):
    m, runs, table, g, pushes = claim_hand(tmp_path, monkeypatch, "H10")

    def refused(m_, slot, standing, auto):
        runs.append("hand-push")
        m_.job = SimpleNamespace(out=tmp_path / "hp", mode="hand-push", completed=False, finished=True, torque_on=False,
                                 arm="left", log=lambda ev: None, status="STOPPED: no line up", prompt=None, prompt_keys=(),
                                 prompt_id=None, temps={}, offset_mm=None, stop_requested=False,
                                 why_stopped="H10: wrist camera could not line up the printed layout", returned_by_itself=True)
    monkeypatch.setattr(web_turn, "start_hand_push", refused)
    try:
        n = nxt(m)
        go(m, n)
        need = wait_need(m, "fix")
        assert "could not line up" in need["text"] and "put 8s from H10 face up on" in need["text"], need
        assert need["answers"] == ["retry", "done", "end"]
        cell = need["move"]["dst"]
        table.lies["x"], table.rack[9] = ("8s", np.array(DISCARD_CELLS[cell] if cell in DISCARD_CELLS else web_turn.cell_xy(cell))), None
        say(m, say="done")
        g.until(lambda: not m.turn.active)
        assert m.turn.outcome == "done", m.turn.note
        g.until(lambda: g.kinds()[-1] == ("DISCARD", 0, "8s"))
    finally:
        if m.turn is not None:
            m.turn.stop()
            m.turn.join(10)
        g.stopped = True
        m.closed.set()


# HuBot's own claim: the left arm shows the claim tiles (2026-12-19) ------------------------------------------------------
def test_hubots_pong_tiles_are_pushed_over_and_a_person_melds_them(tmp_path, monkeypatch):
    """Operator 2026-12-19: "during chi or pong or gang is it possible to push which tiles that is needed to be a group?
    and then human will help him put it on the inner hubot m side". The same hand as claim_hand, with both 6s where the
    push reaches (side by side, as a sorted rack has them). The laid tiles are no discards for the flow."""
    table = Table("6z")
    table.rack = "5s 5s 4p 4p 9p 1p 3p 2p 6s 6s 3m 8s 2m 8p 4m 7p".split() + [None]
    m, runs, table, wall, g = live(tmp_path, monkeypatch, table, first=2)
    g.seen_cells = {"DH11", "DH12", "DH13", "DH14"}
    pushes = []

    def push(m_, slot, standing, auto):
        i = int(slot[1:]) - 1
        pushes.append((slot, tuple(sorted(standing))))
        table.lies[f"x{slot}"], table.rack[i] = (table.rack[i], np.asarray(hu_push.slot_xy(slot), float) + [web_turn.LAND_MM, 0]), None
        m_.job = SimpleNamespace(out=tmp_path / "hp", mode="hand-push", completed=True, finished=True, torque_on=False, arm="left",
                                 log=lambda ev: None, status="done", prompt=None, prompt_keys=(), prompt_id=None, temps={},
                                 offset_mm=None, stop_requested=False)
    monkeypatch.setattr(web_turn, "start_hand_push", push)
    try:
        g.human(2, "6s", "DF01", "W01")
        g.until(lambda: g.flow.view().get("robot") == "claim")
        n = nxt(m)
        assert n["ready"] and n["kind"] == "claim" and (n["slot"], n["arm"]) == ("H10", "left"), n
        assert "pushes 6s from H10 and 6s from H09 over" in n["text"], n["text"]
        go(m, n)
        g.until(lambda: not m.turn.active)
        assert m.turn.outcome == "done", m.turn.note
        assert [p[0] for p in pushes] == ["H10", "H09"]
        assert "H10" in pushes[0][1] and "H10" not in pushes[1][1]       # the second push plans without the first tile
        assert "Now a person: take 6s from DF01 and the 6s 6s lying face up" in m.turn.note, m.turn.note
        assert [s["face"] for s in g.flow.shown] == ["6s", "6s"] and g.flow.arm is None
        time.sleep(0.5)                          # the laid tiles lie on DH13 and DH14 in view: no discard, no check
        v = g.flow.view()
        assert v["need"] != "check" and v.get("robot") == "claim", v["text"]
        assert g.kinds()[-1][0] == "DISCARD"
        n = nxt(m)
        assert not n["ready"] and "the 6s 6s lying face up in front of HuBot's hand" in n["why"], n
        g.seen_cells = set()                     # a person's hand over the row hides both for longer than 5 s
        time.sleep(7)
        assert len(g.flow.shown) == 2
        g.seen_cells = {"DH11", "DH12", "DH13", "DH14"}
        time.sleep(0.5)
        assert g.flow.view()["need"] != "check" and g.kinds()[-1][0] == "DISCARD", g.flow.view()["text"]
        del table.lies["DF01"]                   # a person takes the claimed 6s
        g.until(lambda: g.kinds()[-1][:2] == ("PONG", 0))
        g.until(lambda: g.flow.view().get("robot") == "discard")
        n = nxt(m)                               # no discard push while the laid tiles still lie there
        assert not n["ready"] and "first: put the 6s 6s lying face up" in n["why"], n
        for k in ("xH09", "xH10"):               # a person takes them to the meld cells
            del table.lies[k]
        g.until(lambda: not g.flow.shown, limit=30)
        g.until(lambda: g.flow.view().get("robot") == "discard")
        n = nxt(m)
        assert n["ready"] and n["kind"] == "discard" and n["slot"] == "H12", n       # then its discard, as before
    finally:
        if m.turn is not None:
            m.turn.stop()
            m.turn.join(10)
        g.stopped = True
        m.closed.set()


def test_claim_tiles_out_of_the_pushs_reach_go_to_the_person(monkeypatch):
    """A Chi 3s 4s 5s on Left's 4s: 3s stands in H03, out of reach. The arm pushes 5s, the person takes 3s."""
    hand = {f"H{i:02}": f for i, f in enumerate("1m 2m 3s 5p 6p 7p 9p 9p 1s 2s 5s 7s 8s 9s 4z 4z".split(), 1)}
    monkeypatch.setattr(web_turn, "hand_now", lambda m_, want, fewer=0: dict(hand))
    c = dict(face="4s", offered="DL03", meld=["3s", "4s", "5s"], own=["3s", "5s"], cells=["M21", "M22", "M23"], want=16,
             hand=Counter(hand.values()), name="Chi")
    pushes, rest, _, arms = na.claim_slots(None, c)
    assert pushes == [("H11", "5s")] and rest == [("H03", "3s")] and arms == {"H11": "left"}
    words = na.claim_words(c, ["5s"], rest)
    assert words == ("take 4s from DL03, the 5s lying face up in front of HuBot's hand and 3s from the rack at H03, put all 3 "
                     "face up on M21 to M23. Then HuBot discards"), words
    hand["H11"] = None                           # after the push the camera misses 5s: the person's words
    del hand["H11"]
    with pytest.raises(na.Blocked, match="the 5s lying face up .* and 3s from the rack at H03"):
        na.claim_slots(None, c)
    hand.update(H11="5s", H03="6s")              # 3s gone and 6s new: the hand differs
    with pytest.raises(na.Blocked, match="differs"):
        na.claim_slots(None, c)


def test_a_kong_names_the_replacement_and_nothing_in_reach_stays_a_persons(monkeypatch):
    hand = {f"H{i:02}": f for i, f in enumerate("9m 9m 9m 2p 3p 4p 5p 6p 7p 1s 1s 2s 3s 4z 4z 4z".split(), 1)}
    monkeypatch.setattr(web_turn, "hand_now", lambda m_, want, fewer=0: dict(hand))
    c = dict(face="9m", offered="DR02", meld=["9m"] * 4, own=["9m"] * 3, cells=["M11", "M12", "M13", "M14"], want=16,
             hand=Counter(hand.values()), name="Kong")
    with pytest.raises(na.Blocked, match="from the rack at H01 H02 H03, put all 4 face up on M11 to M14. Then take a "
                                         "replacement from the end of the wall. .*reaches H05 to H15 only"):
        na.claim_slots(None, c)


# HuBot won: one press for the hu with both arms ---------------------------------------------------------------------------
def won(monkeypatch, stands=None):
    records = [dict(event=dict(event_type="DISCARD_CONFIRMED", seat=1, event_id="table-14")),
               dict(event=dict(event_type="HU_CONFIRMED", seat=0, event_id="table-15"))]
    flow = SimpleNamespace(game=lambda: (records, dict(phase="ended", current_seat=1, sequence=15)))
    import threading
    started = []

    def start(body):
        started.append(body)
        m.job = SimpleNamespace(finished=False, completed=False, torque_on=True, mode="hu-both")
        return dict(started=True)
    m = SimpleNamespace(server=SimpleNamespace(advisor=SimpleNamespace(flow=flow, path="/x")), turn=None, job=None,
                        lock=threading.Lock(), two_arm=True, co=object(), hu=dict(state="ready"), _hu_both_start=start)
    monkeypatch.setattr(na, "pictures", lambda m_: [])
    monkeypatch.setattr(na, "lies_there", lambda *a: stands)
    monkeypatch.setattr(na, "REVEALS", {})
    return m, started


def test_hubots_win_offers_the_hu_with_both_arms_in_one_press(monkeypatch):
    m, started = won(monkeypatch)
    n = na.plan(m)
    assert n["ready"] and n["kind"] == "hu" and n["mode"] == "game" and n["sequence"] == 15, n
    assert "both arms push its hand face up" in n["text"]
    na.start(m, dict(action="next_start", slot="", layer="", from_spot=False, kind="hu", sequence=15, ask=False, balls=True,
                     ack=True))
    assert started == [dict(action="hu_both_start", mode="hu-both", ack=True, direct=True)]
    n = na.plan(m)
    assert not n["ready"] and "still moving" in n["why"]
    m.job.finished, m.job.torque_on, m.job.completed = True, False, False        # stopped: offered again
    assert "again" in na.plan(m)["text"]
    m.job.completed = True
    n = na.plan(m)
    assert not n["ready"] and "HuBot's hand is shown. Press Next hand" in n["why"], n


def test_the_hu_waits_for_the_plan_and_for_the_winning_tile_in_the_hand(monkeypatch):
    m, started = won(monkeypatch, stands="6s")
    n = na.plan(m)
    assert not n["ready"] and "stand the winning 6s from the flip spot" in n["why"], n
    m, started = won(monkeypatch)
    m.hu = dict(state="computing")
    n = na.plan(m)
    assert not n["ready"] and n["kind"] == "hu" and "not ready yet" in n["why"], n
    with pytest.raises(ValueError, match="not ready yet"):
        na.start(m, dict(action="next_start", slot="", layer="", from_spot=False, kind="hu", sequence=15, ask=False,
                         balls=True, ack=True))
    assert started == []


PLAN = dict(state="ready", both=dict(orders=dict(left=[f"H{i:02}" for i in range(7, 18)], right=[f"H{i:02}" for i in range(1, 7)]),
                                     door=None, door_block=[]))


def test_claim_tiles_stay_with_the_left_arm_even_with_both_arms_ready(monkeypatch):
    """2026-12-19 plan check: the right arm cannot push one hand tile while its neighbours stand. A Chi with 3s in H03:
    the left arm pushes 5s from H11, 3s in H03 is a person's, even with both arms and a ready hu plan."""
    hand = {f"H{i:02}": f for i, f in enumerate("1m 2m 3s 5p 6p 7p 9p 9p 1s 2s 5s 7s 8s 9s 4z 4z".split(), 1)}
    monkeypatch.setattr(web_turn, "hand_now", lambda m_, want, fewer=0: dict(hand))
    monkeypatch.setattr(na, "model_off", lambda m_, arm: None)
    m = SimpleNamespace(two_arm=True, co=object(), hu=PLAN)
    c = dict(face="4s", offered="DL03", meld=["3s", "4s", "5s"], own=["3s", "5s"], cells=["M21", "M22", "M23"], want=16,
             hand=Counter(hand.values()), name="Chi")
    assert na.claim_arms(m) == {k: "left" for k in web_turn.HAND_PUSH_SLOTS} and "H05" in na.claim_arms(m)
    pushes, rest, _, arms = na.claim_slots(m, c)
    assert pushes == [("H11", "5s")] and rest == [("H03", "3s")] and set(arms.values()) == {"left"}


def both_arm_claims(monkeypatch):
    """The two arm claim machinery, switched on for its tests (off in play: CLAIM_BOTH_ARMS)."""
    monkeypatch.setattr(na, "CLAIM_BOTH_ARMS", True)
    monkeypatch.setattr(web_turn, "RIGHT_PUSH_SLOTS", ("H03", "H04", "H05", "H06"))


def test_claim_tiles_go_to_the_arm_whose_share_holds_them(monkeypatch):
    """Machinery only (CLAIM_BOTH_ARMS off in play). The same Chi as above: with both arms 3s in H03 is the right
    arm's, H01 and H02 stay a person's."""
    both_arm_claims(monkeypatch)
    hand = {f"H{i:02}": f for i, f in enumerate("1m 2m 3s 5p 6p 7p 9p 9p 1s 2s 5s 7s 8s 9s 4z 4z".split(), 1)}
    monkeypatch.setattr(web_turn, "hand_now", lambda m_, want, fewer=0: dict(hand))
    monkeypatch.setattr(na, "model_off", lambda m_, arm: None)
    m = SimpleNamespace(two_arm=True, co=object(), hu=PLAN)
    c = dict(face="4s", offered="DL03", meld=["3s", "4s", "5s"], own=["3s", "5s"], cells=["M21", "M22", "M23"], want=16,
             hand=Counter(hand.values()), name="Chi")
    assert na.claim_arms(m) == {**{f"H{i:02}": "right" for i in range(3, 7)}, **{f"H{i:02}": "left" for i in range(7, 16)}}
    pushes, rest, _, arms = na.claim_slots(m, c)
    assert pushes == [("H11", "5s"), ("H03", "3s")] and rest == [] and arms == {"H11": "left", "H03": "right"}
    monkeypatch.setattr(na, "model_off", lambda m_, arm: 14.0)          # the right arm's model is off: the left alone
    pushes, rest, _, arms = na.claim_slots(m, c)
    assert pushes == [("H11", "5s")] and rest == [("H03", "3s")] and set(arms.values()) == {"left"}
    monkeypatch.setattr(na, "model_off", lambda m_, arm: None)
    hand.update(H03="6p", H01="3s")                                     # 3s in H01: a person's
    c["hand"] = Counter(hand.values())
    pushes, rest, _, arms = na.claim_slots(m, c)
    assert rest == [("H01", "3s")]
    assert na.claim_arms(SimpleNamespace(two_arm=True, co=object(), hu=dict(PLAN, both=dict(PLAN["both"], door="H06")))) \
        == {k: "left" for k in web_turn.HAND_PUSH_SLOTS}


def test_a_pong_split_over_both_arms_is_one_run_of_both(tmp_path, monkeypatch):
    """One 6s in the right arm's share (H04), one in the left's (H10): one press, one run of both arms in the claim mode
    of the hu with both arms, then the camera finds both laid tiles and the flow leaves them out of the discards.
    Machinery only (CLAIM_BOTH_ARMS off in play)."""
    both_arm_claims(monkeypatch)
    table = Table("6z")
    table.rack = "5s 5s 4p 6s 9p 1p 3p 2p 4p 6s 3m 8s 2m 8p 4m 7p".split() + [None]
    m, runs, table, wall, g = live(tmp_path, monkeypatch, table, first=2)
    g.seen_cells = {"DH11", "DH12", "DH13", "DH14", "DH15", "DH16"}
    m.two_arm, m.hu = True, PLAN
    m.co = SimpleNamespace(stopped=None, events=[], state={}, clock={}, min_gap=(float("inf"), None))
    started = []

    def both(body, claim=None):
        started.append((body, claim))
        for arm, slots in claim["orders"].items():
            for k in slots:
                i = int(k[1:]) - 1
                table.lies[f"x{k}"], table.rack[i] = (table.rack[i], np.asarray(hu_push.slot_xy(k), float) + [web_turn.LAND_MM, 0]), None
        m.job = SimpleNamespace(out=tmp_path / "cb", mode="claim-both", completed=True, finished=True, torque_on=False,
                                arm="both", pushed=[k for a in ("left", "right") for k in claim["orders"][a]], log=lambda ev: None,
                                status="done", prompt=None, prompt_keys=(), prompt_id=None, temps={}, offset_mm=None,
                                stop_requested=False)
    monkeypatch.setattr(m, "_hu_both_start", both, raising=False)
    monkeypatch.setattr(web_turn, "start_hand_push", lambda *a: pytest.fail("no single arm push"))
    try:
        g.human(2, "6s", "DF01", "W01")
        g.until(lambda: g.flow.view().get("robot") == "claim")
        n = nxt(m)
        assert n["ready"] and n["kind"] == "claim" and n["arm"] == "both", n
        assert "both arms push 6s from H10 (left) and 6s from H04 (right) over" in n["text"], n["text"]
        go(m, n)
        g.until(lambda: not m.turn.active)
        assert m.turn.outcome == "done", m.turn.note
        assert len(started) == 1 and started[0][1] == dict(orders=dict(left=["H10"], right=["H04"]))
        assert started[0][0] == dict(action="hu_both_start", mode="hu-both", ack=True, direct=True)
        assert sorted(s["face"] for s in g.flow.shown) == ["6s", "6s"]
        time.sleep(0.5)
        assert g.flow.view()["need"] != "check", g.flow.view()["text"]
    finally:
        if m.turn is not None:
            m.turn.stop()
            m.turn.join(10)
        g.stopped = True
        m.closed.set()
