"""Play whole hands in memory and let the turn flow follow them. SYNTHETIC: no camera, no detector, no arm.

The true game is dealt and played by simple human policies. Each 0.2 s the simulator shows the flow what the detector
would report: discards, rack, flower row, wall heights, with hands in the way, missed and wrong readings, and cells the
camera can not see. The flow runs its real code and writes a real turn.json. A model operator answers what the page
asks, after a delay, while the humans keep playing. At the end the recorded events are compared with the true ones.

    PYTHONPATH=src:. python scripts/simulate_turns.py --hands 50 --noise real --out outputs/integration/turn_sim
"""

import argparse
import json
import random
import tempfile
import threading
import time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

from scripts import turn_flow
from scripts.discard_layout import DISCARD_SEATS
from scripts.physical_session import atomic
from scripts.session_scan import CHECKPOINT
from scripts.table_advisor import marks_for, wall_position
from engine.hu import is_complete
from engine.tiles import to_counts
from scripts.commission_table import digest
from xlerobot_mahjong.commissioning import replay
from xlerobot_mahjong.engine_player import ENGINE_FACES
from xlerobot_mahjong.turn_cycle import TurnCycle

STEP_NS = 200_000_000
CELLS = {k: (x, y) for k, x, y in marks_for("slide") if k in DISCARD_SEATS}
FLOWER_XY = {k: (x, y) for k, x, y in marks_for("slide") if k.startswith("FL")}
NOISE = {
    # miss: a lying tile not detected, wrong: another face, rack: one rack slot unread, wall: a height unknown,
    # bad: a height off by one, hand: share of time a hand hides a row, ghost: a printed cell read as a tile
    "none": dict(miss=0, wrong=0, rack=0, wall=0, bad=0, hand=0, ghost=0),
    # Near the recorded session: 29% of side wall scans had an unknown slot, 14% of rack votes were incomplete
    "real": dict(miss=0.05, wrong=0.01, rack=0.05, wall=0.03, bad=0.005, hand=0.15, ghost=0.002),
    "hard": dict(miss=0.15, wrong=0.04, rack=0.15, wall=0.10, bad=0.02, hand=0.3, ghost=0.005),
}


class FakeAdvisor:
    """Only what TurnFlow uses. turn.json is written by the real publish()."""

    def __init__(self, path):
        self.path, self.layout, self.paper = path, "slide", None
        self.lock = threading.Lock()
        self.session = dict(id="sim", source="live", calibration="cal", twin_version="twin")
        self.memory = {}
        (path / "frames").mkdir(parents=True)
        (path / "detections").mkdir()
        atomic(path / "session.json", self.session)

    def scan(self, key):
        return self.memory[key]


class Table:
    """The true game and its physical state. Time is simulated."""

    def __init__(self, rng, noise, people):
        self.rng, self.noise, self.people = rng, noise, people
        tiles = [f for f in ENGINE_FACES[:34] for _ in range(4)] + [f"{i}f" for i in range(1, 9)]
        rng.shuffle(tiles)
        self.hands = [[], [], [], []]
        self.flowers = []
        self.pool = tiles
        self.head = self.tail = 0
        for s in range(4):
            while len(self.hands[s]) < 16:
                t = self.pool.pop()
                if t.endswith("f"):
                    self.tail += 1
                    if s == 0:
                        self.flowers.append(t)
                else:
                    self.hands[s].append(t)
        self.on = {}                     # cell -> [face, seat]
        self.used = Counter()
        self.true = []                   # (kind, seat, tile or sorted meld)
        self.rack = [*sorted(self.hands[0]), None]
        self.hand_over = None            # (row letter, until)
        self.standing = None             # the tile HuBot's arm flipped, it reads as lying on DH10
        self.held = None                 # drawn by the arm and not in the rack

    def left(self):
        return 64 - self.start_tail - (self.head + self.tail - self.start_tail) - self.kongs

    def cell(self, seat):
        """Next free cell of the row. People fill rows in order, HuBot uses the cells its camera sees first."""
        order = [f"D{'HRFL'[seat]}{i:02}" for i in range(1, 17)]
        if seat == 0:
            order = turn_flow.HUBOT_CELLS
        free = [k for k in order if k not in self.on]
        if seat and (not free or self.rng.random() < self.people["overflow"]):
            extra = [f"DX{i:02}" for i in range(1, 9) if f"DX{i:02}" not in self.on]
            if extra:
                return extra[0]
        return free[0] if free else None


def play(seed, noise="real", operator_s=1.5, keep=None, blind=("DR09",), overflow=0.02, pace=1.0, arms=False):
    """One hand. Returns the true events, the recorded ones and what the operator had to do. arms: HuBot's arms play its
    turns as scripts/robot_turn.py does, and its old discards move off DH01 before its next draw."""
    rng = random.Random(seed)
    n = NOISE[noise]
    folder = Path(keep) if keep else Path(tempfile.mkdtemp(prefix="turnsim_"))
    a = FakeAdvisor(folder / "session")
    t = Table(rng, n, dict(overflow=overflow))
    t.start_tail, t.kongs = t.tail, 0
    flow = turn_flow.TurnFlow(a, CELLS)
    a.flow = flow
    now = [1_000_000_000_000]
    old_clock, turn_flow.clock = turn_flow.clock, lambda: now[0]
    clicks, asked, waits, log = Counter(), None, [], []
    stall = 0
    seen_at = {}

    def scan():
        """One detector result with noise."""
        now[0] += STEP_NS
        key = str(now[0])
        if t.hand_over and now[0] > t.hand_over[1]:
            t.hand_over = None
        if not t.hand_over and rng.random() < n["hand"] * 0.2:
            t.hand_over = rng.choice("HRFL"), now[0] + rng.randint(2, 6) * STEP_NS
        row = t.hand_over and t.hand_over[0]
        boxes, surfaces = [], {}
        for k, xy in CELLS.items():
            hidden = k in blind or k[1] == row or k[1] == "H" and int(k[2:]) >= 9
            if hidden:
                if k[1] == row and rng.random() < 0.3:
                    surfaces[k] = 1
                continue
            on = t.on.get(k)
            if rng.random() > 0.02:
                surfaces[k] = int(bool(on))
            if on and rng.random() >= n["miss"]:
                face = rng.choice(ENGINE_FACES[:34]) if rng.random() < n["wrong"] else on[0]
                boxes.append(dict(tile=face, confidence=rng.uniform(0.6, 0.97), slots=[],
                                  flat_xy_mm=[xy[0] + rng.gauss(0, 0.8), xy[1] + rng.gauss(0, 0.8)], box=[0, 0, 1, 1]))
            elif not on and rng.random() < n["ghost"]:
                surfaces[k] = 1
                boxes.append(dict(tile=rng.choice(ENGINE_FACES[:34]), confidence=0.55, slots=[], flat_xy_mm=list(xy), box=[0, 0, 1, 1]))
        if t.standing:
            surfaces["DH10"] = 1
            boxes.append(dict(tile=t.standing, confidence=0.9, slots=[], box=[0, 0, 1, 1],
                              flat_xy_mm=[CELLS["DH10"][0] + rng.gauss(0, 0.8), CELLS["DH10"][1] + rng.gauss(0, 0.8)]))
        for i, f in enumerate(t.flowers, 1):
            boxes.append(dict(tile=f, confidence=0.9, slots=[], flat_xy_mm=list(FLOWER_XY[f"FL{i}"]), box=[0, 0, 1, 1]))
        rack = list(t.rack)
        if rng.random() < n["rack"]:
            rack[rng.randrange(16)] = None
        heights = turn_flow.expected_heights(t.head, t.tail)
        side = {"R": range(1, 13), "F": range(13, 29), "L": range(29, 41)}.get(row, ())
        walls = {}
        for k, h in heights.items():
            if int(k[1:]) in side and rng.random() < 0.7 or rng.random() < n["wall"]:
                h = None
            elif rng.random() < n["bad"]:
                h = max(0, min(2, h + rng.choice((-1, 1))))
            walls[k] = dict(height=h)
        s = dict(bundle=key, boxes=boxes, rack=rack, weights=CHECKPOINT, session="sim", calibration="cal", rgb_sha256=None)
        f = a.path / "frames" / key
        f.mkdir()
        (f / "rgb.png").write_bytes(key.encode())
        sha = digest(f / "rgb.png")
        s["rgb_sha256"] = sha
        atomic(f / "bundle.json", dict(bundle=key, session="sim", calibration="cal", source="live", rgb_sha256=sha,
                                       arrival_monotonic_ns=dict(rgb=now[0])))
        atomic(a.path / "detections" / f"{key}.json", s)
        a.memory[key] = s
        if len(a.memory) > 60:
            a.memory.pop(next(iter(a.memory)))
        before = flow.stats["recorded"]
        flow.step(dict(mode="live", session="sim", version="twin", weights=CHECKPOINT, stamp_ns=now[0],
                       marker=dict(rms_px=0.3, survey_rms_px=0.3), surfaces=surfaces, walls=walls))
        if flow.stats["recorded"] > before:
            log.append((now[0], flow.saved[-1]["text"]))

    last_kind = [None, 0]

    def operator():
        """Answers the question on the page truthfully, operator_s after it appears. One call per scan."""
        nonlocal asked
        unseen_discards()
        v = flow.view()
        q = (v["need"], v["text"])
        if v["need"] not in ("person", "check"):
            asked = None
            return
        # A check gets 3 s to clear by itself, a question operator_s
        if asked is None or asked[0] != q:
            asked = q, now[0]
            return
        if now[0] - asked[1] < (operator_s if v["need"] == "person" else 3.0) * 1e9:
            return
        body = answer(v)
        if body is None:
            return
        try:
            flow.command(dict(body, sequence=v["sequence"]))
            clicks[body["say"]] += 1
        except ValueError as exc:
            clicks["refused"] += 1
            log.append((now[0], f"refused {exc}"))
        asked = None

    def answer(v):
        done = thrown(records())                 # everything here counts discards, a late replacement shifts event numbers
        downs = [e for e in t.true if e[0] == "DISCARD_CONFIRMED"]
        future = downs[done:]
        if v.get("reads") or v.get("slot") in DISCARD_SEATS and v["phase"] == "awaiting_response" and v.get("offered") == v.get("slot"):
            d = downs[done - 1]
            if d[2] != v["face"]:
                return dict(say="correct", tile=d[2])
        if v.get("owners"):
            # whose tile: the operator watched
            who = t.owner_of[v["slot"]]
            return dict(say="owner", slot=v["slot"], seat=who)
        if v.get("off"):
            k = next((k for k in t.on if t.moved_to == k), None)        # a person sees where the old discard went
            if k is None and t.moved_to == "off":
                return dict(say="taken off", slot=v["off"]["slot"])
            return k and dict(say="typed", slot=k, tile=v["off"]["tile"])
        if v.get("suggest"):
            e = future[0] if future and future[0][1] == 0 else None     # a person sees where it lies
            return e and dict(say="typed", slot=e[3], tile=e[2])
        if v.get("wall_ok"):
            return dict(say="wall")
        if v.get("missing_from") is not None:
            e = next((e for e in future if e[1] == v["missing_from"]), None)
            if e:
                return dict(say="typed", slot=e[3], tile=e[2])
        if v.get("choice") == "hubot self draw":
            return dict(say="self draw", seat=0)
        if v.get("choice") == "hubot hu":
            return dict(say="checked")
        if v["phase"] == "awaiting_response" and (v.get("missing") or v.get("undo")):
            # What did people say about this discard?
            nxt = t.claims.get(done)
            r = {str(s): "PASS" for s in v["options"] if s != "0"}
            body = dict(say="responses", discard=v["discard"], responses=r)
            if nxt and nxt[0] != 0:
                r[str(nxt[0])] = nxt[1]
                if nxt[2]:
                    body["tiles"] = nxt[2]
            return body
        return None

    def records():
        p = a.path / "turn.json"
        return json.loads(p.read_text())["records"] if p.exists() else []

    def spend(seconds):
        for _ in range(max(1, round(seconds / 0.2))):
            scan()
            operator()

    def until(test, limit):
        """Scans until the flow reaches a point. HuBot waits for its own flow, people do not."""
        nonlocal stall
        for i in range(round(limit / 0.2)):
            if test():
                return True
            scan()
            operator()
        stall += 1
        return False

    t.owner_of, t.claims, t.put_at, t.moved_to = {}, {}, {}, None

    def hubot_out(face, stop):
        """HuBot's discard while its new tile stands on the flip spot, in web_turn's order (2026-12-18). The new tile itself
        is pushed over from the flip spot. A hand tile: the new tile goes into the free cell nearest it first
        (TurnCycle.free_cell), then the hand tile goes out to the flip spot, where it stands and reads as DH10, and is
        pushed over. The arm does hand_insert.CELLS only, a person the other cells (web_turn's "hand" question). stop: the
        step (0 insert, 1 take out, 2 push) from which a person finishes the turn. The rack keeps its places, like the
        real one: nothing is sorted."""
        from scripts.hand_insert import CELLS as ARM_CELLS

        steps = [] if t.held == face else ["insert", "take out"]
        if steps:
            slot = rng.choice([i for i, x in enumerate(t.rack) if x == face])
            cells = {f"H{i + 1:02}": x for i, x in enumerate(t.rack) if x}
            vacant = int(TurnCycle.free_cell(SimpleNamespace(hand_map=cells), f"H{slot + 1:02}")[1:]) - 1
        for i, step in enumerate([*steps, "push"]):
            if stop == i:
                flow.arm_end("t")
                clicks["finished by hand"] += 1
                spend(rng.uniform(1, 6))
            if step == "push":
                return
            cell = vacant if step == "insert" else slot
            if stop is not None and i >= stop:
                spend(rng.uniform(2, 5))                    # the person who took over
            elif f"H{cell + 1:02}" in ARM_CELLS:
                clicks[step + " by arm"] += 1
                spend(2)
            else:
                clicks[step + " by hand"] += 1              # the turn asks a person for this cell, then goes on
                spend(operator_s + rng.uniform(2, 5))
            if step == "insert":
                t.rack[vacant], t.standing = t.held, None
            else:
                t.rack[slot], t.standing = None, face

    def move_on():
        """HuBot's old discard leaves DH01: the arm's two cells first, then a person's, then off the table."""
        from scripts.next_action import BY_HAND_CELLS, over
        from scripts.web_turn import RIVER

        records_, state = flow.game()
        old = flow.prior(records_, state).get("DH01")
        if not old or flow.view().get("over") or over(records_, state):     # the view follows one scan later
            return True
        assert old["seat"] == 0 and t.on["DH01"][0] == old["tile"]
        to = next((k for k in (*RIVER, *BY_HAND_CELLS) if k not in t.on), "off")
        arm = to in RIVER
        if arm:
            flow.arm_begin("move", state["sequence"], "m")
        tile = t.on.pop("DH01")
        spend(rng.uniform(1, 4))
        t.moved_to = to
        if to != "off":
            t.on[to] = tile
        spend(1)
        if arm:
            flow.arm_moved("m", old["id"], to)
            flow.arm_end("m")
        clicks["moved by arm" if arm else "moved by hand"] += 1
        return until(lambda: "DH01" not in flow.prior(*flow.game()), 40)

    def unseen_discards():
        """People look whether their tile lies in a cell the camera can not see, and the operator types it."""
        v = flow.view()
        for e in t.true:
            if e[0] == "DISCARD_CONFIRMED" and now[0] - t.put_at[e[3]] > operator_s * 1e9 and e[3] in blind and id(e) not in typed and v["need"] == "wait" and \
                    (v["seat"] == e[1] or v["phase"] == "awaiting_response" and (v["seat"] + 1) % 4 == e[1]):
                if e in [x for x in t.true if x[0] == "DISCARD_CONFIRMED"][thrown(records()):]:
                    flow.command(dict(say="typed", slot=e[3], tile=e[2], sequence=v["sequence"]))
                    typed.add(id(e))
                    clicks["typed"] += 1

    typed = set()
    try:
        dealer = rng.randrange(4)
        until(lambda: flow.view().get("start"), 20)
        flow.command(dict(say="start", dealer=dealer, drawable=64 - t.start_tail))
        clicks["start"] += 1
        start_rack = sorted(t.hands[0])
        seat, need_draw, replacement = dealer, True, False
        result = "wall finished"
        count = 0

        def take(tail):
            if t.left() <= 0:
                return None
            if tail:
                t.tail += 1
            else:
                t.head += 1
            return t.pool.pop()

        while True:
            count += 1
            if seat == 0:
                # HuBot acts only when its flow is at its turn, as the real coordinator does
                if not until(lambda: (lambda s: s and s["current_seat"] == 0 and s["phase"] != "awaiting_response"
                                      and s["phase"] != "ended")(flow.game()[1])
                             and thrown(flow.game()[0]) == sum(e[0] == "DISCARD_CONFIRMED" for e in t.true), 60):
                    result = "stalled"
                    break
                if need_draw:
                    tile, tail, ok = None, replacement, True
                    while True:
                        if arms:
                            if not move_on() or not until(lambda: flow.view().get("robot") == "draw" or flow.view().get("over"), 40):
                                ok = False
                                break
                            if not flow.view().get("over"):
                                flow.arm_begin("turn", flow.game()[1]["sequence"], "t")
                        tile = take(tail)
                        if tile is None:
                            break
                        spend(2)
                        if arms:
                            t.standing = tile if not tile.endswith("f") else None
                            spend(3)
                            if tile.endswith("f"):
                                flow.arm_end("t")
                            else:
                                flow.arm_drew("t", tile, "simulated")
                        if tile.endswith("f"):
                            t.flowers.append(tile)
                            t.true.append(("FLOWER_CONFIRMED", 0, tile))
                            if not until(lambda: len(flow.game()[1]["robot_flowers"]) >= len(t.flowers), 40):
                                ok = False
                                break
                            tail = True
                            continue
                        break
                    if not ok:
                        result = "stalled"
                        break
                    if tile is None:
                        break
                    t.hands[0].append(tile)
                    t.held = tile if arms else None
                    if not arms:
                        t.rack = pad(t.hands[0])
                    t.true.append(("REPLACEMENT_DRAW_CONFIRMED" if tail else "DRAW_CONFIRMED", 0, tile))
                if not until(lambda: (lambda s: s and s["current_seat"] == 0 and s["phase"] == "awaiting_discard" and s["decision"])(flow.game()[1]), 40):
                    result = "stalled"
                    break
                d = flow.game()[1]["decision"]
                if d["action"] == "HU":
                    t.true.append(("HU_CONFIRMED", 0, None))
                    until(lambda: flow.game()[1]["phase"] == "ended", 20)
                    result = "HuBot won"
                    break
                face = d["tile"]
                spend(2)
                stop = None
                if t.held and rng.random() < 0.15:          # the turn is stopped and a person finishes it, from this step on
                    stop = rng.randrange(1 if t.held == face else 3)
            else:
                spend(rng.uniform(0.6, 2.0) * pace)
                if need_draw:
                    tail = replacement
                    tile = take(tail)
                    if tile is None:
                        break
                    t.true.append(("REPLACEMENT_DRAW_CONFIRMED" if tail else "DRAW_CONFIRMED", seat, None))
                    while tile and tile.endswith("f"):
                        spend(rng.uniform(1.0, 2.0) * pace)
                        tile = take(True)
                        if tile:
                            t.true.append(("REPLACEMENT_TAKEN_CONFIRMED", seat, None))
                    if tile is None:
                        break
                    t.hands[seat].append(tile)
                    if count > 30 and rng.random() < 0.02:
                        t.true.append(("HU_CONFIRMED", seat, None))
                        # the winner shows the hand. The operator presses the player's own draw button
                        until(lambda: flow.view().get("self_draw") == seat, 30)
                        v = flow.view()
                        flow.command(dict(say="self draw", seat=seat, sequence=v["sequence"]))
                        clicks["self draw"] += 1
                        until(lambda: flow.game()[1]["phase"] == "ended", 20)
                        result = "human won"
                        break
                spend(rng.uniform(0.8, 3.0) * pace)
                face = rng.choice(t.hands[seat])
            # put the tile down
            t.hands[seat].remove(face)
            if seat == 0 and t.held:
                hubot_out(face, stop)                       # the arm's own order, the rack keeps its places
            elif seat == 0:
                t.rack = pad(t.hands[0])
            k = t.cell(seat)
            if k is None:
                result = "row full"
                break
            if seat == 0:
                t.standing = None                           # pushed over from the flip spot onto its cell
            t.on[k] = [face, seat]
            t.owner_of[k] = seat
            t.put_at[k] = now[0]
            t.true.append(("DISCARD_CONFIRMED", seat, face, k))
            at = sum(e[0] == "DISCARD_CONFIRMED" for e in t.true)
            seen_at[at] = now[0]
            if seat == 0 and t.held:
                assert Counter(x for x in t.rack if x) == Counter(t.hands[0]), "the rack must hold the hand"
                t.held = None
                spend(1)
                flow.arm_landed("t")                        # nothing after a stop: the flow records what people did
                if not until(lambda: thrown(flow.game()[0]) >= at, 40):
                    result = "stalled"
                    break
                flow.arm_end("t")
            # who claims, by the real priority
            claim = None
            if t.left() > 3:
                for i in (1, 2, 3):
                    s = (seat + i) % 4
                    if s and count > 25 and rng.random() < 0.01:
                        claim = s, "HU", None
                        break
                if not claim:
                    for i in (1, 2, 3):
                        s = (seat + i) % 4
                        c = Counter(t.hands[s])[face]
                        if s and c >= 2 and rng.random() < 0.5:
                            kong = c == 3 and i != 1 and t.left() >= 5 and rng.random() < 0.5
                            claim = s, "KONG" if kong else "PON", [face] * (4 if kong else 3)
                            break
            robot = None
            if seat != 0:
                # HuBot's answer needs its flow to know this discard. People wait for HuBot only when it says so.
                if not claim or claim[1] != "HU":
                    if until(lambda: thrown(flow.game()[0]) >= at and flow.game()[1]["phase"] == "awaiting_response"
                             or now[0] - seen_at[at] > 2.5e9 * pace and not hubot_can(t, seat, face), 40):
                        s = flow.game()[1]
                        if s["phase"] == "awaiting_response" and s["last_discard"]["tile_type"] == face and s["decision"]:
                            act = s["decision"]["action"].split("_")[0]
                            if act == "HU" or act in ("PON", "KONG") and not claim or act == "CHI" and not claim:
                                robot = act, list(s["decision"].get("selected_meld") or ())
                    else:
                        result = "stalled"
                        break
            if not claim and not robot and t.left() > 3 and (seat + 1) % 4 and face[1] in "mps" and rng.random() < 0.35:
                s, v = (seat + 1) % 4, int(face[0])
                for low in range(max(1, v - 2), min(7, v) + 1):
                    g = [f"{low + i}{face[1]}" for i in range(3)]
                    if all(x in t.hands[s] for x in g if x != face):
                        claim = s, "CHI", g
                        break
            if robot:
                t.claims[at] = (0, robot[0], robot[1])
                if robot[0] == "HU":
                    t.true.append(("HU_CONFIRMED", 0, None))
                    until(lambda: flow.game()[1]["phase"] == "ended", 40)
                    result = "HuBot won"
                    break
                if not until(lambda: flow.view().get("robot") == "claim", 40):
                    result = "stalled"
                    break
                seat2, kind, group = 0, robot[0], robot[1]
            elif claim:
                t.claims[at] = claim
                seat2, kind, group = claim
                if kind == "HU":
                    # Two winners: the seat closest after the discard takes it, and HuBot always claims its win
                    held = to_counts([ENGINE_FACES.index(x) for x in [*t.hands[0], face]])
                    if seat and (0 - seat) % 4 < (seat2 - seat) % 4 and is_complete(held, (17 - sum(held)) // 3):
                        seat2 = 0
                    t.true.append(("HU_CONFIRMED", seat2, None))
                    until(lambda: flow.game()[1]["phase"] == "ended", 40)
                    result = "human won"
                    break
            else:
                t.true.append(("NO_CLAIM_CONFIRMED", seat, None))
                seat, need_draw, replacement = (seat + 1) % 4, True, False
                continue
            spend(rng.uniform(0.5, 1.5) * pace)
            del t.on[k]
            left = Counter(group) - Counter([face])
            for x in left.elements():
                t.hands[seat2].remove(x)
            if seat2 == 0:
                t.rack = pad(t.hands[0])
            t.true.append(({"PON": "PONG", "KONG": "KONG", "CHI": "CHI"}[kind] + "_CONFIRMED", seat2, sorted(group)))
            if kind == "KONG":
                t.kongs += 1
            seat, need_draw, replacement = seat2, kind == "KONG", kind == "KONG"
        # let the flow catch up
        for _ in range(60):
            scan()
            operator()
            if core(r["event"]["event_type"] for r in records()[1:]) >= core(e[0] for e in t.true):
                break
        recs = records()
        state = replay(recs)
        got = []
        for r in recs[1:]:
            e = r["event"]
            if e["event_type"] == "DISCARD_CORRECTED":
                i = max(i for i, g in enumerate(got) if g[0] == "DISCARD_CONFIRMED")
                got[i] = (*got[i][:2], e["tile_type"])
                continue
            got.append((e["event_type"], e["seat"], sorted(e["meld_tiles"]) if e.get("meld_tiles") else e.get("tile_type")))
        # A human replacement may be noticed one event late. Then it is counted, not attributed: compare the count.
        got = [e for e in got if e[0] != "REPLACEMENT_TAKEN_CONFIRMED"]
        true = [e[:3] for e in t.true if e[0] != "REPLACEMENT_TAKEN_CONFIRMED"]
        assert sorted(start_rack) == sorted(recs[0]["rack"])
        same = next((i for i, (x, y) in enumerate(zip(got, true)) if x != y), min(len(got), len(true)))
        auto = sum(r["confirmed_by"] == "automatic turn flow" for r in recs)
        delays = []
        index = 0
        put = [seen_at[i] for i in sorted(seen_at)]
        for r in recs[1:]:
            if r["event"]["event_type"] == "DISCARD_CONFIRMED" and index < len(put):
                delays.append((int(r["evidence_frames"][-1]) - put[index]) / 1e9)
                index += 1
        return dict(
            seed=seed, noise=noise, result=result, wall_ok=wall_position(recs) == (t.head, t.tail), true=len(true), recorded=len(got), matching=same,
            wrong=len(got) - same, missing=len(true) - same, automatic=auto, clicks=dict(clicks), discards=sum(e[0] == "DISCARD_CONFIRMED" for e in true),
            stalls=stall, seconds=round((now[0] - 1_000_000_000_000) / 1e9), discard_delay_s=delays, phase=state["phase"],
            first_wrong=(got[same:same + 1], true[same:same + 1]), last=flow.view()["text"], problem=flow.problem,
            step_ms=flow.view()["step_ms"], log=[(round((x - 1e12) / 1e9, 1), y) for x, y in log[-12:]],
        )
    finally:
        turn_flow.clock = old_clock
        if not keep:
            import shutil

            shutil.rmtree(folder, ignore_errors=True)


def thrown(recs):
    return sum(r["event"]["event_type"] == "DISCARD_CONFIRMED" for r in recs)


def core(kinds):
    return sum(k not in ("DISCARD_CORRECTED", "REPLACEMENT_TAKEN_CONFIRMED") for k in kinds)


def pad(hand):
    h = sorted(hand)
    return h + [None] * (17 - len(h))


def hubot_can(t, seat, face):
    """HuBot might claim this tile, so a fair table gives it time to say so."""
    c = Counter(t.hands[0])
    if c[face] >= 2:
        return True
    if seat == 3 and face[1] in "mps":
        v = int(face[0])
        return any(c[f"{v + i}{face[1]}"] and c[f"{v + j}{face[1]}"] for i, j in ((-2, -1), (-1, 1), (1, 2)))
    return True      # a win is also possible


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--hands", type=int, default=20)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--noise", choices=NOISE, default="real")
    p.add_argument("--operator-s", type=float, default=1.5, help="Seconds before the operator answers")
    p.add_argument("--pace", type=float, default=1.0, help="Below 1 the people play faster")
    p.add_argument("--arms", action="store_true", help="HuBot's arms play its turns")
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    rows, t0 = [], time.time()
    for i in range(args.hands):
        print(f"progress {i + 1}/{args.hands}", flush=True)
        r = play(args.seed + i, args.noise, args.operator_s, pace=args.pace, arms=args.arms)
        rows.append(r)
        if r["wrong"] or r["missing"]:
            print("  ", {k: v for k, v in r.items() if k not in ("discard_delay_s", "clicks")}, flush=True)
    delays = sorted(d for r in rows for d in r["discard_delay_s"])
    clicks = sum((Counter(r["clicks"]) for r in rows), Counter())
    discards = sum(r["discards"] for r in rows)
    summary = dict(
        synthetic=True, hands=len(rows), noise=args.noise, operator_s=args.operator_s, pace=args.pace,
        complete=sum(not r["wrong"] and not r["missing"] for r in rows), wall_count_right=sum(r["wall_ok"] for r in rows), events=sum(r["true"] for r in rows),
        matching=sum(r["matching"] for r in rows), wrong_events=sum(r["wrong"] for r in rows),
        hands_with_wrong=sum(bool(r["wrong"]) for r in rows), automatic=sum(r["automatic"] for r in rows), discards=discards,
        clicks=dict(clicks), clicks_per_discard=round(sum(clicks.values()) / max(1, discards), 2),
        discard_delay_s=dict(median=delays[len(delays) // 2], p95=delays[int(len(delays) * 0.95)]) if delays else None,
        results=dict(Counter(r["result"] for r in rows)), step_ms=max(r["step_ms"] or 0 for r in rows), run_s=round(time.time() - t0),
    )
    print(json.dumps(summary, indent=1))
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / f"{args.noise}_{args.seed}_{args.hands}_{args.operator_s}_{args.pace}{'_arms' if args.arms else ''}.json").write_text(json.dumps(dict(summary=summary, hands=rows)))


if __name__ == "__main__":
    main()
