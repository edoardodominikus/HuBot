"""Automatic turn following: rules on hand made tables, whole simulated hands, and real recorded frames played as live."""

import json
import shutil
import threading
import time
import urllib.error
import urllib.request
from types import SimpleNamespace

import pytest

from scripts import turn_bridge, turn_flow
from scripts.discard_layout import DISCARD_SEATS
from scripts.physical_session import Session, atomic
from scripts.replay_live import RECORDED, Player, build
from scripts.simulate_turns import CELLS, play
from scripts.table_advisor import Advisor, active, wall_position
from scripts.turn_flow import Reader, derive, expected_heights, wall_reading
from xlerobot_mahjong.commissioning import replay

HAND = "1m 1m 3m 4m 5m 6s 7s 8s 1p 2p 3p 7p 8p 1z 1z 2z".split()


class Game:
    """Confirmed records plus the table as the voted reader would report it."""

    def __init__(self, first=1, hand=HAND):
        self.records, self.drawable = [], 64
        self.hand = list(hand)
        self.on = {}
        self.hidden, self.empty_now = set(), set()
        self.heights = expected_heights(0, 0)
        self.add("HAND_STARTED", first, robot_seat=0, robot_hand=self.hand, opening_flowers=[])

    def add(self, kind, seat, slot=None, **kw):
        n = len(self.records) + 1
        if "DRAW" in kind or "TAKEN" in kind:
            self.drawable -= 1
        rec = dict(observation=str(n), layout="slide", drawable=self.drawable,
                   event=dict(event_type=kind, seat=seat, event_id=f"table-{n}", sequence=n, **kw))
        if slot:
            rec["target"] = dict(slot=slot)
            self.on[slot] = kw["tile_type"]
        self.records.append(rec)
        self.state = replay(self.records)

    def last(self):
        return self.state["last_discard"]["event_id"]

    def see(self, told=None, tiles=None, gone=(), changing=(), rack=None, heights=None, flowers=()):
        shown = {**self.on, **(tiles or {})}
        for k in gone:
            shown.pop(k)
        table = dict(
            tiles={k: dict(tile=t, slot=k, flat_xy_mm=CELLS[k], confidence=0.9, votes=6) for k, t in shown.items() if k not in self.hidden},
            empty=set(CELLS) - set(shown) - self.hidden - set(changing), changing=set(changing), hidden=self.hidden,
            rack=sorted(self.state["robot_hand"] if rack is None else rack) + [None], flowers=list(flowers), walls={}, unclear=False)
        head, tail = wall_position(self.records)
        return derive(self.records, self.state, table,
                      wall_reading(self.records, expected_heights(head, tail), heights or expected_heights(head, tail)), told or {})


def offer(seat=1, face="5p", slot="DR01"):
    g = Game(seat)
    g.add("DRAW_CONFIRMED", seat)
    g.add("DISCARD_CONFIRMED", seat, slot, tile_type=face)
    return g


def kinds(plan):
    return [(k, s) for k, s, _ in plan["steps"]]


def test_a_draw_and_a_discard_in_the_own_row_are_recorded():
    g = Game(1)
    assert g.see()["need"] == "wait"
    assert kinds(g.see(heights=expected_heights(1, 0))) == [("DRAW_CONFIRMED", 1)]
    p = g.see(tiles={"DR01": "5p"}, heights=expected_heights(1, 0))
    assert kinds(p) == [("DRAW_CONFIRMED", 1), ("DISCARD_CONFIRMED", 1)] and p["basis"] == "wall and row"
    # the draw stack is visibly untouched: somebody has to look
    assert g.see(tiles={"DR01": "5p"})["need"] == "check"


def test_a_human_flower_is_a_tail_tile():
    g = Game(1)
    p = g.see(heights=expected_heights(1, 1))
    assert kinds(p) == [("DRAW_CONFIRMED", 1), ("REPLACEMENT_TAKEN_CONFIRMED", 1)]


@pytest.mark.parametrize("slot", ["DL01", "DF03", "DH02"])
def test_a_tile_in_another_row_is_never_recorded(slot):
    g = Game(1)
    p = g.see(tiles={slot: "5p"}, heights=expected_heights(1, 0))
    assert p["need"] == "check" and slot in p["text"]


def test_a_shared_cell_needs_a_name():
    g = Game(1)
    p = g.see(tiles={"DX01": "5p"}, heights=expected_heights(1, 0))
    assert p["need"] == "person" and p["owners"] == [1, 2, 3]
    p = g.see(dict(owner={"DX01": 1}), tiles={"DX01": "5p"}, heights=expected_heights(1, 0))
    assert kinds(p)[-1] == ("DISCARD_CONFIRMED", 1)


def test_nobody_is_ever_assumed_to_pass():
    g = offer()
    # silence, the next draw, and even the next discard only lead to the question
    for kw in ({}, dict(heights=expected_heights(2, 0)), dict(tiles={"DF01": "9m"}, heights=expected_heights(2, 0))):
        p = g.see(**kw)
        assert p["need"] == "person" and p["missing"] == [2, 3] and "steps" not in p
        assert g.see(dict(responses={"2": "PASS"}), **kw)["need"] == "person"
    p = g.see(dict(responses={"2": "PASS", "3": "PASS"}), tiles={"DF01": "9m"}, heights=expected_heights(2, 0))
    assert kinds(p) == [("NO_CLAIM_CONFIRMED", 1), ("DRAW_CONFIRMED", 2), ("DISCARD_CONFIRMED", 2)]


def test_a_pass_stays_open_until_the_next_human_draws():
    g = offer()
    said = dict(responses={"2": "PASS", "3": "PASS"})
    assert g.see(said)["need"] == "wait"
    late = g.see(dict(responses={"2": "PASS", "3": "PON"}), gone=["DR01"])
    assert kinds(late) == [("PONG_CONFIRMED", 3)]


def test_competing_claims_follow_the_rules():
    g = offer()
    p = g.see(dict(responses={"2": "CHI", "3": "PON"}))
    assert p["result"] == dict(seat=3, action="PON")
    p = g.see(dict(responses={"2": "HU", "3": "HU"}))
    assert kinds(p) == [("HU_CONFIRMED", 2)]          # the closest winner


def test_a_taken_tile_asks_who_and_chi_needs_its_tiles():
    g = offer()
    p = g.see(gone=["DR01"])
    assert p["need"] == "person" and p["text"] == "Who took 5p?" and {c["seat"] for c in p["claims"]} == {2, 3}
    p = g.see(dict(responses={"2": "CHI", "3": "PASS"}), gone=["DR01"])
    assert p["need"] == "person" and "Which tiles" in p["text"]
    p = g.see(dict(responses={"2": "CHI", "3": "PASS"}, tiles=["4p", "5p", "6p"]), gone=["DR01"], tiles={"DF01": "9m"})
    assert kinds(p) == [("CHI_CONFIRMED", 2), ("DISCARD_CONFIRMED", 2)]
    # the discard of another player contradicts the declared claim
    assert g.see(dict(responses={"2": "PASS", "3": "PON"}), gone=["DR01"], tiles={"DF01": "9m"})["need"] == "check"


def test_one_claim_answer_is_enough_once_the_tile_is_gone():
    """16:40 real: Left's Kong of Right's 9m was answered for Left only, Far's answer was missing and the game asked on."""
    g = offer()
    p = g.see(dict(responses={"3": "PON"}), gone=["DR01"], tiles={"DL01": "9m"})
    assert kinds(p) == [("PONG_CONFIRMED", 3), ("DISCARD_CONFIRMED", 3)], p
    p = g.see(dict(responses={"3": "KONG"}), gone=["DR01"], tiles={"DL01": "9m"})
    assert kinds(p) == [("KONG_CONFIRMED", 3), ("REPLACEMENT_DRAW_CONFIRMED", 3), ("DISCARD_CONFIRMED", 3)], p
    # the next discard is Far's: the named claim does not fit, a person looks again
    assert g.see(dict(responses={"3": "PON"}), gone=["DR01"], tiles={"DF01": "9m"})["need"] == "check"
    # still on its cell: every player answers, as before
    assert g.see(dict(responses={"3": "PON"}))["need"] == "person"


def test_hubot_pong_needs_the_table_and_the_answers():
    g = offer(face="1z")
    assert g.state["decision"]["action"] == "PON"
    p = g.see(dict(responses={"2": "PASS", "3": "PASS"}))
    assert p["need"] == "wait" and p["robot"] == "claim"
    rack = [t for t in HAND if t != "1z"]
    assert g.see(gone=["DR01"], rack=rack)["need"] == "person"
    p = g.see(dict(responses={"2": "PASS", "3": "PASS"}), gone=["DR01"], rack=rack)
    assert p["steps"][0][2]["meld_tiles"] == ["1z"] * 3


def test_hubot_turn_follows_its_rack():
    g = Game(0)
    assert g.see()["robot"] == "draw"
    p = g.see(rack=[*HAND, "9s"], heights=expected_heights(1, 0))
    assert p["steps"] == [("DRAW_CONFIRMED", 0, dict(tile_type="9s"))]
    assert g.see(rack=[*HAND, "9s"])["need"] == "check"       # nothing left the wall
    assert kinds(g.see(flowers=["3f"], heights=expected_heights(1, 0))) == [("FLOWER_CONFIRMED", 0)]
    p = g.see(tiles={"DH02": "9s"}, heights=expected_heights(1, 0))      # being turned over, not a discard
    assert p["need"] == "wait"
    g.add("DRAW_CONFIRMED", 0, tile_type="9s")
    out = g.state["decision"]["tile"]
    p = g.see()
    assert p["robot"] == "discard" and p["cell"] == "DH01"
    left = list(g.state["robot_hand"])
    left.remove(out)
    assert kinds(g.see(tiles={"DH01": out}, rack=left)) == [("DISCARD_CONFIRMED", 0)]
    other = next(t for t in left if t != out)
    assert g.see(tiles={"DH01": other})["need"] == "check"
    g.hidden = {"DH09"}
    p = g.see(rack=left)
    assert p["need"] == "person" and p["suggest"] == dict(slot="DH09", tile=out)


def test_a_corrected_face_stays_in_the_history():
    g = offer()
    p = g.see(tiles={"DR01": "6p"})
    assert p["need"] == "check" and p["reads"] == "6p"
    g.add("DISCARD_CORRECTED", 1, tile_type="6p", source_event_id=g.last())
    assert g.state["last_discard"]["tile_type"] == "6p" and g.state["phase"] == "awaiting_response"
    assert g.state["discards"][1][0]["tile_type"] == "6p" and g.records[2]["event"]["tile_type"] == "5p"
    with pytest.raises(ValueError):
        g.add("DISCARD_CORRECTED", 2, tile_type="7p", source_event_id=g.last())


def test_the_hubot_choice_is_always_something_the_hand_can_record():
    g = Game(0, "1m 1m 1m 2p 3p 4p 5s 6s 7s 8s 9s 9s 2z 2z 3z 4z".split())
    g.add("DRAW_CONFIRMED", 0, tile_type="1m")
    assert g.state["decision"]["action"] == "DISCARD"       # a hidden Kong has no event and no arm task


def test_reader_votes():
    def row(i, face=None, level=0, rack=None):
        tiles = {"DR01": dict(tile=face, confidence=0.9, flat_xy_mm=list(CELLS["DR01"]))} if face else {}
        return dict(stamp=i * 200_000_000, tiles=tiles, unclear=[], surfaces={**dict.fromkeys(CELLS, 0), "DR01": level},
                    walls={"W01": 2}, rack=rack or [*HAND, None], flowers=[], boxes=[])

    def feed(rows):
        r = Reader(CELLS)
        for x in rows:
            r.add(x, "w")
        return r.read()

    assert feed([row(i) for i in range(1, 6)]) is None
    assert "DR01" in feed([row(i) for i in range(1, 7)])["empty"]
    t = feed([row(i, "5p" if i != 3 else "6p", 1) for i in range(1, 7)])
    assert t["tiles"]["DR01"]["tile"] == "5p" and t["tiles"]["DR01"]["votes"] == 5
    t = feed([row(i, "5p" if i % 2 else "6p", 1) for i in range(1, 7)])
    assert not t["tiles"] and "DR01" in t["changing"]
    # a hand over a tile does not empty its cell
    t = feed([row(i, None, None) for i in range(1, 7)])
    assert "DR01" in t["hidden"] and "DR01" not in t["empty"]
    # a gap in time starts a new window
    r = Reader(CELLS)
    for i in (1, 2, 3, 4, 5, 60):
        r.add(row(i), "w")
    assert r.read() is None


def test_a_meld_lying_in_front_of_the_hand_covers_those_slots():
    """2026-12-19 21:27, the live positions: the Chi 3s 4s 5s on M11 to M13 lie in front of H16, H15 and H14. A tile the
    claim push laid behind its slot (away from the camera) and a standing hand tile cover nothing."""
    from scripts.turn_flow import covered
    lying = [dict(tile=t, confidence=0.93, slots=[], flat_xy_mm=xy)
             for t, xy in (("5s", [-136.5, 113.0]), ("4s", [-138.0, 137.2]), ("3s", [-137.4, 162.8]))]
    assert covered(lying) == [13, 14, 15]
    behind = dict(tile="5s", confidence=0.9, slots=[], flat_xy_mm=[-72.0, 115.0])
    standing = dict(tile="3p", confidence=0.6, slots=[14], flat_xy_mm=None)
    assert covered([behind, standing]) == []


def test_a_covered_slot_keeps_its_last_clear_face():
    from scripts.turn_flow import covered_names, seen_rack
    clear = [*HAND, None]

    def row(i, rack, cover=()):
        return dict(stamp=i * 200_000_000, tiles={}, unclear=[], surfaces=dict.fromkeys(CELLS, 0), walls={},
                    rack=rack, flowers=[], boxes=[], covered=list(cover))

    r = Reader(CELLS)
    for i in range(1, 7):
        r.add(row(i, clear), "w")
    assert r.read()["rack"] == clear and r.read()["covered"] == {}
    # the meld goes down in front of index 10 (3p): its half face reads 7p, sometimes 3p or nothing
    for i, face in enumerate(("7p", "7p", "3p", None, "7p", "7p"), 7):
        r.add(row(i, [*clear[:10], face, *clear[11:]], cover=[10]), "w")
    t = r.read()
    assert t["rack"] == clear and t["covered"] == {10: "3p"}
    # what publish and shows compare: the single scan with the kept face put in
    assert seen_rack([*clear[:10], "7p", *clear[11:]], covered_names(t)) == clear
    # a covered slot the camera reads empty is empty (the tile left the hand)
    for i in range(13, 19):
        r.add(row(i, [*clear[:10], None, *clear[11:]], cover=[10]), "w")
    t = r.read()
    assert t["rack"][10] is None and t["covered"] == {}
    # an empty slot keeps nothing: a covered index 16 that reads a face is voted as usual
    for i in range(19, 25):
        r.add(row(i, [*clear[:10], None, *clear[11:16], "5s"], cover=[10, 16]), "w")
    t = r.read()
    assert t["rack"][16] == "5s" and 16 not in t["covered"]
    # an unclear covered slot with no clear read yet still waits
    fresh = Reader(CELLS)
    for i in range(1, 7):
        fresh.add(row(i, [*clear[:10], "7p" if i % 2 else "3p", *clear[11:]], cover=[10]), "w")
    assert fresh.read()["rack"] is None


@pytest.mark.parametrize("seed,noise,pace,operator_s", [(5, "none", 1, 1.5), (6, "real", 1, 1.5), (2003, "real", 0.5, 4)])
def test_whole_simulated_hands(seed, noise, pace, operator_s):
    r = play(seed, noise, operator_s, pace=pace)
    assert r["true"] > 20 and r["wrong"] == r["missing"] == 0 and r["wall_ok"], r


def test_pruning_keeps_the_evidence_of_the_game(tmp_path):
    s = Session(tmp_path / "s", RECORDED / "pose.json", device_map={}, keep_s=90) if RECORDED.exists() else pytest.skip("no recording")
    (s.path / "detections").mkdir()
    for k in (1_000_000_000, 2_000_000_000, 500_000_000_000):
        (s.path / "frames" / str(k)).mkdir()
        (s.path / "frames" / str(k) / "rgb.png").write_bytes(b"x")
        for end in (".json", ".jpg"):
            (s.path / "detections" / (str(k) + end)).write_text("{}")
    atomic(s.path / "turn.json", dict(records=[dict(observation="2000000000")]))
    s.prune(now_ns=510_000_000_000)
    assert sorted(p.name for p in (s.path / "frames").iterdir()) == ["2000000000", "500000000000"]
    assert not list((s.path / "detections").glob("1000000000.*")) and len(list((s.path / "detections").iterdir())) == 4


def test_the_mode_needs_live_evidence(tmp_path):
    with pytest.raises(ValueError, match="live capture"):
        Advisor(tmp_path, False, "slide", auto_turns=True)


# ---- Real frames through the recorder, twin, flow, bridge and server -------------------------------------------------
real = pytest.mark.skipif(not (RECORDED / "frames").exists(), reason="recorded session not on this machine")


def until(test, seconds=40):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if (v := test()):
            return v
        time.sleep(0.03)
    raise AssertionError("Timed out")


@pytest.fixture
def live(tmp_path):
    srv = build(tmp_path / "s")
    player = Player(srv).start()
    web = threading.Thread(target=srv.serve_forever, daemon=True)
    web.start()
    yield SimpleNamespace(srv=srv, flow=srv.advisor.flow, player=player, root=f"http://127.0.0.1:{srv.server_port}")
    player.stop.set()
    player.thread.join()
    srv.twin.close()
    srv.shutdown()
    srv.server_close()
    shutil.rmtree(tmp_path / "s", ignore_errors=True)


def post(live, body, origin=None):
    q = urllib.request.Request(live.root + "/r/confirm-observation", json.dumps(dict(bundle="0", flow=body)).encode(),
                               {"Origin": origin or live.root, "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(q, timeout=10) as r:
            return r.status, json.load(r)
    except urllib.error.HTTPError as e:
        return e.code, None


@real
def test_real_frames_to_claims_and_to_hubots_plan(live):
    flow, srv = live.flow, live.srv
    until(lambda: flow.view().get("start"))
    assert post(live, dict(say="start", dealer=1, drawable=64), origin="http://evil.example")[0] == 403
    assert post(live, dict(say="start", dealer=1, drawable=64))[0] == 200
    # this table only had its right wall: the missing stacks must be noticed, not guessed
    v = until(lambda: (lambda v: v.get("wall_ok") and v)(flow.view()))
    assert flow.game()[1]["sequence"] == 1
    assert post(live, dict(say="wall", sequence=v["sequence"]))[0] == 200
    live.player.part, live.player.i = "tile", 0
    v = until(lambda: (lambda v: v.get("missing") and v)(flow.view()))
    last = flow.game()[1]["last_discard"]
    assert (last["seat"], last["tile_type"], v["offered"]) == (1, "4p", "DR08")
    rec = flow.game()[0][-1]
    assert rec["confirmed_by"] == "automatic turn flow" and rec["target"]["attribution"] == "assigned row"
    time.sleep(3)
    assert flow.game()[1]["phase"] == "awaiting_response"                       # silence is not a pass
    assert post(live, dict(say="responses", sequence=99, discard=v["discard"], responses={"2": "PASS"}))[0] == 409
    assert post(live, dict(say="responses", sequence=v["sequence"], discard="table-1", responses={"2": "PASS"}))[0] == 409
    assert post(live, dict(say="responses", sequence=v["sequence"], discard=v["discard"], responses={"2": "KONG"}))[0] == 409
    assert post(live, dict(say="responses", sequence=v["sequence"], discard=v["discard"], responses={"2": "PASS", "3": "PASS"}))[0] == 200
    until(lambda: flow.view()["text"].startswith("Nobody claimed 4p"))
    with urllib.request.urlopen(live.root + "/r/diagnostics", timeout=10) as r:
        page = json.load(r)
    assert page["motion_allowed"] is False and page["advice"]["flow"]["need"] == "wait" and page["advice"]["history"][0]["slot"] == "DR08"
    seq = flow.game()[1]["sequence"]
    assert post(live, dict(say="next hand", sequence=seq))[0] == 409                # not over yet
    assert post(live, dict(say="next hand", sequence=seq, unfinished=True))[0] == 200
    live.player.part, live.player.i = "empty", 10
    until(lambda: flow.view().get("start"))
    assert (srv.debug_path / "hands/hand_01.json").exists()
    assert post(live, dict(say="start", dealer=2, drawable=64))[0] == 200
    until(lambda: flow.game()[1])
    assert rec["observation"] in turn_flow.referenced(srv.debug_path)
    assert live.player.error is None and srv.twin.problem is None


@real
@pytest.mark.parametrize("px", [None, 4.2, 30.0])
def test_the_saved_camera_position_is_enough(live, monkeypatch, px):
    """The marker may be covered, or misread because tiles touch it. The game is read from the saved survey."""
    from scripts import table_twin

    shown = table_twin.marker
    monkeypatch.setattr(table_twin, "marker", lambda *a: dict(shown(*a), rms_px=px, survey_rms_px=px))
    live.flow.reader.clear()
    until(lambda: live.flow.view().get("start"))
    assert post(live, dict(say="start", dealer=1, drawable=64))[0] == 200
    v = until(lambda: (lambda v: v.get("wall_ok") and v)(live.flow.view()))
    assert post(live, dict(say="wall", sequence=v["sequence"]))[0] == 200
    live.player.part, live.player.i = "tile", 0
    v = until(lambda: (lambda v: v.get("missing") and v)(live.flow.view()))
    assert (v["offered"], v["face"], v["problem"]) == ("DR08", "4p", None)
    assert ("bumped" in (v.get("hint") or "")) == (px == 30.0)


@real
def test_hubots_turn_reaches_the_supervised_coordinator_without_motion(live):
    flow, srv = live.flow, live.srv
    until(lambda: flow.view().get("start"))
    assert post(live, dict(say="start", dealer=0, drawable=64))[0] == 200
    turn = until(lambda: getattr(srv, "supervised_turn", None))
    task = until(lambda: flow.view().get("task"))
    assert task["source"] == "W01 upper" and task["arm"] == "right" and task["motion_allowed"] is False
    assert turn.turn.task()["source"] == "W01 upper" and turn.pending is None and turn.view()["motion_allowed"] is False
    # an attached task is never replaced
    turn.pending = dict(command="x")
    assert turn_bridge.refresh(srv, turn.version) is turn
    turn.pending = None
    assert turn_bridge.refresh(srv, turn.version) is turn
    assert srv.supervisor.status()["state"] != "ready" and srv.supervisor.plan is None


def test_claim_task_names_tile_group_and_cells():
    g = offer(face="1z")
    p = g.see(dict(responses={"2": "PASS", "3": "PASS"}))
    pose = SimpleNamespace(project=lambda p: __import__("numpy").zeros((1, 2)))
    t = turn_bridge.task(p, g.records, g.state, dict(rack=[*HAND, None]), pose, "slide")
    assert t["source"] == "DR01" and t["arm"] == "right" and t["rack"] == ["H15", "H14"] and t["destination"] == ["M11", "M12", "M13"]
    assert all(k in DISCARD_SEATS for k in turn_flow.HUBOT_CELLS) and len(set(turn_flow.HUBOT_CELLS)) == 16


# HuBot's arms play the turn: the drawn tile never enters the rack (2026-12-17) ------------------------------------------
def arms(g, **kw):
    return dict(dict(kind="turn", id="t", sequence=g.state["sequence"], face=None, how=None, landed=False), **kw)


def look(g, arm=None, moves=None, tiles=None, gone=(), rack=None, heights=None, told=None):
    shown = {**g.on, **(tiles or {})}
    for k in gone:
        shown.pop(k)
    table = dict(tiles={k: dict(tile=t, slot=k, flat_xy_mm=CELLS[k], confidence=0.9, votes=6) for k, t in shown.items() if k not in g.hidden},
                 empty=set(CELLS) - set(shown) - g.hidden, changing=set(), hidden=g.hidden,
                 rack=sorted(rack) + [None], flowers=[], walls={}, unclear=False)
    table["tiles"].update(told.pop("tiles") if told and "tiles" in told else {})
    head, tail = wall_position(g.records)
    walls = wall_reading(g.records, expected_heights(head, tail), heights or expected_heights(head, tail))
    return derive(g.records, g.state, table, walls, told or {}, arm, moves)


READY = "1m 2m 3m 4m 5m 6m 7p 8p 9p 2s 3s 4s 6s 7s 5z 5z".split()      # any lone honor drawn goes out again


def drawn(face="9s", hand=HAND):
    g = Game(0, hand)
    n = len(g.records) + 1
    g.drawable -= 1
    g.records.append(dict(observation=str(n), layout="slide", drawable=g.drawable, rack=list(hand), held=face,
                          event=dict(event_type="DRAW_CONFIRMED", seat=0, event_id=f"table-{n}", sequence=n, tile_type=face)))
    g.state = replay(g.records)
    return g


def test_an_arm_draw_is_recorded_with_the_tile_outside_the_rack():
    g = Game(0)
    one = expected_heights(1, 0)
    assert look(g, arms(g), rack=HAND)["need"] == "wait"                                  # nothing read yet
    assert look(g, arms(g), rack=HAND, heights=one, tiles={"DH10": "9s"})["need"] == "wait"
    p = look(g, arms(g, face="9s", how="vote"), rack=HAND, heights=one, tiles={"DH10": "9s"})   # it stands by the flip spot
    assert p["need"] == "record" and p["steps"] == [("DRAW_CONFIRMED", 0, dict(tile_type="9s", held="9s"))]
    assert look(g, arms(g, face="9s"), rack=HAND)["need"] == "check"                      # nothing left the wall
    assert look(g, arms(g, face="9s", sequence=99), rack=HAND, heights=one)["need"] == "wait"      # another moment's answer
    assert look(g, arms(g, face="9s"), rack=HAND, heights=one, tiles={"DR01": "5p"})["need"] == "check"
    g = drawn()
    assert sorted(g.state["robot_hand"]) == sorted([*HAND, "9s"]) and g.state["decision"]["action"] == "DISCARD"


@pytest.mark.parametrize("change", [dict(held="1m"), dict(rack=[*HAND, "9s"]), dict(rack=HAND[1:])])
def test_a_held_tile_can_not_hide_a_wrong_rack(change):
    g = drawn()
    with pytest.raises(ValueError):
        replay([g.records[0], dict(g.records[1], **change)])
    with pytest.raises(ValueError, match="outside its rack"):
        replay([dict(g.records[0], held="1m")])


def test_no_discard_is_recorded_or_asked_while_the_tile_still_stands():
    face = "1z"
    g = drawn(face, READY)
    assert g.state["decision"]["tile"] == face
    for tiles in (None, {"DH10": face}, {"DH01": face}):
        assert look(g, arms(g), rack=READY, tiles=tiles)["need"] == "wait"
    assert kinds(look(g, arms(g, landed=True), rack=READY, tiles={"DH01": face})) == [("DISCARD_CONFIRMED", 0)]
    # the turn was stopped: a person finishes it. The standing tile reads as DH10 and is never taken for a discard
    g.hidden = {"DH09"}
    p = look(g, rack=READY)
    assert p["need"] == "wait" and p["robot"] == "discard" and "DH01" in p["text"] and not p.get("suggest")
    p = look(g, rack=READY, tiles={"DH10": face})
    assert p["need"] == "person" and p["suggest"] == dict(slot="DH10", tile=face)
    assert kinds(look(g, rack=READY, tiles={"DH01": face})) == [("DISCARD_CONFIRMED", 0)]


def test_a_hand_tile_for_a_drawn_one():
    g = drawn("2m")
    out, held = g.state["decision"]["tile"], "2m"
    assert out != held
    left = list(HAND)
    left.remove(out)
    assert held in look(g, rack=HAND)["text"] and out in look(g, rack=HAND)["text"]
    p = look(g, rack=left, tiles={"DH01": out})
    assert p["need"] == "check" and held in p["text"]                     # its place in the hand is still empty
    assert kinds(look(g, rack=[*left, held], tiles={"DH01": out})) == [("DISCARD_CONFIRMED", 0)]


def test_the_new_tile_may_go_into_the_hand_before_the_discard_leaves_it():
    g = drawn("2m")
    out, held = g.state["decision"]["tile"], "2m"
    full = [*HAND, held]
    left = list(full)
    left.remove(out)
    for rack, tiles in ((full, None), (left, None), (left, {"DH10": out})):            # put in, carried out, standing
        assert look(g, arms(g), rack=rack, tiles=tiles)["need"] == "wait"
    g.hidden = {"DH09"}                                                                # stopped at each of these moments
    assert look(g, rack=full)["robot"] == "discard"
    p = look(g, rack=left)
    assert p["need"] == "wait" and out in p["text"] and held not in p["text"]
    assert look(g, rack=left, tiles={"DH10": out})["need"] == "person"
    assert kinds(look(g, arms(g, landed=True), rack=left, tiles={"DH01": out})) == [("DISCARD_CONFIRMED", 0)]


def laid(g, arm, table):
    """TurnFlow.laid_by_arm without a whole TurnFlow: the prior record and the cell table of the fake game."""
    me = SimpleNamespace(arm=arm, prior=lambda r, s: active(r, s, None), reader=SimpleNamespace(cells=CELLS))
    return turn_flow.TurnFlow.laid_by_arm(me, g.records, g.state, table)


def test_a_hand_push_discard_is_recorded_where_the_arm_laid_it():
    """2026-12-19 23:14: the hand push laid 5z face up in front of H07 (-71.3, -47.6), seen by the wrist camera. The
    overhead camera can not see there, so the game asked a person to put it on DH01, and Next action then wanted to carry
    it on to DH07. Operator: "this movement is not needed". The record keeps the real spot and a free cell near it."""
    g = drawn("2m")
    out, held = g.state["decision"]["tile"], "2m"
    left = [*HAND, held]
    left.remove(out)
    spot = [-71.3, -47.6]
    table = dict(tiles={}, changing=set(), empty=set())
    assert laid(g, arms(g, landed=True), table) is None                       # the drawn tile pushed to DH01: as before
    assert laid(g, arms(g, landed=True, xy=spot, laid="9z"), table) is None   # not the tile the game chose
    assert laid(g, arms(g, xy=spot, laid=out), table) is None                 # not yet checked by the turn
    seen = dict(tiles={"DH13": dict(tile=out, slot="DH13")}, changing=set(), empty=set())
    assert laid(g, arms(g, landed=True, xy=spot, laid=out), seen) is None   # the overhead camera sees it itself
    k, box = laid(g, arms(g, landed=True, xy=spot, laid=out), table)
    assert k == "DH15" and box["flat_xy_mm"] == spot and box["by_arm"]
    p = look(g, arms(g, landed=True, xy=spot, laid=out), rack=left, told=dict(tiles={k: box}))
    assert kinds(p) == [("DISCARD_CONFIRMED", 0)]
    fields = p["steps"][0][2]
    assert fields["box"]["flat_xy_mm"] == spot and "wrist camera" in fields["attribution"]
    # without the arm's spot (a stopped turn) a person still puts it down, as before
    assert "DH01" in look(g, rack=left)["text"]


def test_hubots_old_discard_can_move_but_not_the_one_on_offer():
    g = drawn()
    out = g.state["decision"]["tile"]
    g.add("DISCARD_CONFIRMED", 0, "DH01", tile_type=out)
    rack = list(g.state["robot_hand"])
    assert "taken" in look(g, gone=["DH01"], rack=rack)                   # on offer: somebody claimed it
    last = g.last()
    g.add("NO_CLAIM_CONFIRMED", 0, source_event_id=last)
    g.add("DRAW_CONFIRMED", 1)
    # people play on while it is being moved, and when it lies on its new cell
    for tiles, moves in ((None, None), ({"DH07": out}, None), ({"DH07": out}, {last: dict(slot="DH07", flat_xy_mm=CELLS["DH07"])}),
                         (None, {last: dict(slot=None, flat_xy_mm=None)})):
        p = look(g, gone=["DH01"], rack=rack, moves=moves, tiles={**(tiles or {}), "DR01": "5p"})
        assert kinds(p) == [("DISCARD_CONFIRMED", 1)], (tiles, moves, p)
    g.add("DISCARD_CONFIRMED", 1, "DR01", tile_type="5p")
    g.add("NO_CLAIM_CONFIRMED", 1, source_event_id=g.last())
    for seat in (2, 3):
        g.add("DRAW_CONFIRMED", seat)
        g.add("DISCARD_CONFIRMED", seat, {2: "DF01", 3: "DL01"}[seat], tile_type="6p")
        g.add("NO_CLAIM_CONFIRMED", seat, source_event_id=g.last())
    g.hidden = {"DH14"}
    p = look(g, gone=["DH01"], rack=rack)                                 # HuBot's turn needs to know where it is
    assert p["need"] == "person" and p["off"] == dict(slot="DH01", tile=out) and p["suggest"]["slot"] == "DH14"
    assert look(g, arms(g, kind="move"), gone=["DH01"], rack=rack)["need"] == "wait"
    assert look(g, gone=["DH01"], rack=rack, moves={last: dict(slot="DH14", flat_xy_mm=CELLS["DH14"])})["robot"] == "draw"


def test_every_reader_follows_a_second_discard_on_the_same_cell(monkeypatch):
    """The arm pushes every discard onto DH01. Once the first one moved on, the strict page check must not call the second
    one a duplicate on every status poll."""
    from scripts import table_advisor as ta
    g = Game(0)
    for n in (1, 2):
        for seat, row in enumerate("HRFL"):
            g.add("DRAW_CONFIRMED", seat, **({"tile_type": ("9s", "9p")[n - 1]} if seat == 0 else {}))
            face = g.state["decision"]["tile"] if seat == 0 else f"{seat + 3}z"
            slot = "DH01" if seat == 0 else f"D{row}{n:02}"
            g.add("DISCARD_CONFIRMED", seat, slot, tile_type=face)
            g.records[-1]["target"]["flat_xy_mm"] = list(CELLS[slot])
            g.add("NO_CLAIM_CONFIRMED", seat, source_event_id=g.last())
    first = next(r["event"] for r in g.records if r["event"]["event_type"] == "DISCARD_CONFIRMED")
    with pytest.raises(ValueError, match="duplicate"):
        ta.active(g.records, g.state)
    moves = {first["event_id"]: dict(slot="DH07", flat_xy_mm=list(CELLS["DH07"]))}
    now = ta.active(g.records, g.state, moves)
    assert now["DH07"]["tile"] == first["tile_type"] and now["DH01"]["id"] != first["event_id"] and len(now) == 8
    assert len(ta.active(g.records, g.state, {first["event_id"]: dict(slot=None, flat_xy_mm=None)})) == 7
    items = {k: dict(tile=b["tile"], flat_xy_mm=b["flat_xy_mm"], slot=k) for k, b in now.items()}
    monkeypatch.setattr(ta, "stable", lambda scans, layout: ([*g.state["robot_hand"], "2p"], items))
    monkeypatch.setattr(ta, "flowers", lambda scan, layout: [])
    assert "options" in ta.evaluate(g.records, g.state, [dict(bundle="999")], layout="slide", moves=moves)


def test_a_stale_wall_base_that_the_camera_corrects_is_no_unexpected_change():
    """2026-12-19 hand 20261219_162021: the base was read with W02 still one high just after Far's draw from W02
    lower was recorded. HuBot then drew W03 lower: only that draw may fit, and W02 empty is what the record counts."""
    from scripts.table_advisor import wall_position
    recs = [dict(drawable=64, event=dict(event_type="HAND_STARTED"))]
    recs += [dict(drawable=64, event=dict(event_type="DRAW_CONFIRMED"))] * 5      # W01 upper ... W03 upper gone
    head, tail = wall_position(recs)
    assert (head, tail) == (5, 0)
    count = expected_heights(head, tail)
    base = dict(count, W02=1)                         # the stale read: one tile still on W02
    now = dict(count, W02=0, W03=0)                   # the camera caught up, and HuBot took W03 lower
    w = wall_reading(recs, base, now)
    assert w["note"] is None and (1, 0) in w["fits"] and (0, 0) not in w["fits"], w
    assert w["head"] == "W03 lower"
    # a tile that really left a stack the record still counts full stays unexpected
    w = wall_reading(recs, count, dict(count, W10=1))
    assert w["note"] and "W10" in w["note"]


def test_hubots_win_names_the_hu_reveal_before_next_hand():
    """2026-12-19 20:16: Next hand was pressed 10 s after HuBot's Hu, so Next action never offered the hu reveal."""
    from scripts.turn_flow import derive
    state = dict(phase="ended", current_seat=1, sequence=15)
    won = [dict(event=dict(event_type="HU_CONFIRMED", seat=0))]
    v = derive(won, state, {}, {}, {})
    assert v["over"] and v["hubot_won"] and "show its hand by themselves" in v["text"], v
    v = derive([dict(event=dict(event_type="HU_CONFIRMED", seat=2))], state, {}, {}, {})
    assert v == dict(need="wait", text="The hand is over", over=True)
