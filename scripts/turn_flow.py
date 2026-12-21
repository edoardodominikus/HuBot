"""Follow a whole hand from the camera: human draws, discards, claims and HuBot's own turn. Never moves an arm.

2026-12-16. Codex's --auto-human-discards looks for ONE clear change and needs every tile on the table read perfectly
in three scans in a row. On the recorded table that strict check passed 55 of 898 times, and a missed moment never
came back. Here the whole table is compared with the confirmed game instead:

  Reader    votes over the last scans what lies in each discard cell, in the rack, the flower row and the wall
  derive()  which legal events turn the confirmed game into the table seen now (pure function, no files)
  TurnFlow  repeats derive() at every detector result, records the events once they are stable, keeps the spoken
            answers of the players, and tells the page what it needs

What is recorded without a click: draws, discards in the player's own row, replacements, HuBot's own tiles.
HuBot's arms may play its turn (scripts/robot_turn.py, 2026-12-17). Then the drawn tile never enters the rack: the arm turn
says which face it read, and that draw is recorded with `held`. Everything else is still seen by the camera here.
What always needs a person: everything a player SAYS. "Nobody claimed", a claim, a win, a tile in the shared cells.
A timeout, or the next player drawing, never counts as a pass. It only becomes a one click question.
"""

import re
import threading
import time
from collections import Counter, deque
from math import dist

from scripts.discard_layout import DISCARD_SEATS, SEATS
from scripts.flower_row import flowers
from scripts.physical_session import atomic, log, read_json
from xlerobot_mahjong.claim_review import bind, resolve, window
from xlerobot_mahjong.commissioning import replay
from xlerobot_mahjong.engine_player import ENGINE_FACES
from xlerobot_mahjong.game_state import classify_claim

WINDOW = 6                 # scans voted over (about 1.2 s at 5 Hz)
NEED = 4                   # of those, how many must agree
SPAN_NS = 4_000_000_000    # the whole window must be at most this long
STEADY = 2                 # the same conclusion this many detector results in a row before it is recorded
# HuBot's claim tiles its left arm pushed over face up (TurnFlow.hide_shown): a tile this close to where one landed is
# that tile. It is gone once the camera has not seen it there for SHOWN_GONE_S and reads the cells around it empty, or
# for SHOWN_HIDDEN_S when it can not see those cells at all. A hand over the row (a person carrying the tiles) is
# neither: then the tile stays known
SHOWN_MM, SHOWN_CELLS_MM, SHOWN_GONE_S, SHOWN_HIDDEN_S = 20.0, 25.0, 5.0, 20.0
CELL_MM, CELL_LEAD_MM = 11.0, 4.0   # a tile belongs to the nearest cell within 11 mm when it is 4 mm clearer than the next
MIN_CONFIDENCE = 0.5
# Measured on combined_1713 (2026-12-16): paper -3.1 to 2.3 mm, the real 14 mm tile at DR08 8.1 to 14.4 mm.
TILE_HEIGHT_MM = (7.0, 19.0)
TILE_INK_MAX = 0.6         # printed_grid: the picture no longer looks like the empty printed cell
FRESH_NS = 2_000_000_000
BLIND_NS = 3_000_000_000
PUBLIC = ENGINE_FACES[:34]
# HuBot's discard cells, best first. Measured on combined_1713: the overhead camera reads DH01, 02, 07 and 08. HuBot's own
# rack hides DH09 to DH16 (the operator confirms those). A tile on DH03 to DH06 covers the table marker, so they come last.
# DH02 after 07 and 08: the flip spot of the manipulation work covers it while a tile is turned there.
HUBOT_CELLS = [f"DH{i:02}" for i in (1, 7, 8, 2, *range(9, 17), 3, 4, 5, 6)]
# A tile the arm flipped stands between these cells. Seen from above it reads as a tile lying on DH10 (real flip 20261217
# 17:13, 3p at -60, 85), so right after an arm's draw only a person can say that a discard lies there.
BESIDE_FLIP = ("DH02", "DH09", "DH10", "DH11")
NAMES = {"PON": "Pong", "KONG": "Kong", "CHI": "Chi", "HU": "Hu", "PASS": "no claim"}
# The game is read with the saved survey: the overhead camera is fixed (operator, 17 December). The marker is never
# required. Tiles at its edge shifted its reading by 4 px while the printed grid had not moved at all. Only a large
# offset gives a hint, 12 px is about 8 mm on the table. Arm checks (stack_height.MARKER_MOVED_PX) are separate.
MARKER_HINT_PX = 12.0
MOVES = "moves.json"
# 2026-12-19 21:27: HuBot's first meld lay on M11 to M13, right in front of H14 to H17. The overhead camera looks from
# HuBot's side, so the lying tiles hid the lower half of those faces: H14 (3p) read 7p at about 0.55 and the Chi waited
# for a clear rack. A hand slot with a lying tile this close in front of it (along the row, and toward HuBot) is covered.
# A covered slot that still shows a tile keeps the face it last read clearly. One that reads empty is empty.
COVER_ALONG_MM, COVER_FRONT_MM, COVER_MIN_CONFIDENCE = 17.0, (8.0, 75.0), 0.4
CALLS = ("CHI_CONFIRMED", "PONG_CONFIRMED", "KONG_CONFIRMED", "HU_CONFIRMED")


def clock():
    return time.monotonic_ns()          # the simulator replaces this


def covered_names(table):
    """{"H14": "3p"}: the covered slots whose face the rack keeps (Reader.read)."""
    return {f"H{i + 1:02}": t for i, t in sorted((table.get("covered") or {}).items())}


def seen_rack(rack, kept):
    """One scan's rack with the kept faces of its covered slots put in. turn_evidence.publish does the same."""
    rack = list(rack)
    for k, t in (kept or {}).items():
        rack[int(k[1:]) - 1] = t
    return rack


_HAND = []


def hand_xy():
    """Table mm of H01 to H17 (rack index 0 to 16), None where the layout has no such slot."""
    if not _HAND:
        from scripts.connected_wall import marks
        at = {k: (from_hubot - 275.0, 275.0 - from_left) for k, from_left, from_hubot, *_ in marks()}
        _HAND.extend(at.get(f"H{i:02}") for i in range(1, 18))
    return _HAND


def covered(boxes):
    """Rack indexes whose standing tile a lying tile partly hides from the overhead camera."""
    out = set()
    for b in boxes:
        xy = b.get("flat_xy_mm")
        if b.get("slots") or not xy or b.get("confidence", 0) < COVER_MIN_CONFIDENCE:
            continue
        for i, s in enumerate(hand_xy()):
            if s and abs(xy[1] - s[1]) <= COVER_ALONG_MM and COVER_FRONT_MM[0] <= s[0] - xy[0] <= COVER_FRONT_MM[1]:
                out.add(i)
    return sorted(out)


class Reader:
    """Votes over the last detector results. A single missed or wrong detection changes nothing."""

    def __init__(self, cells):
        self.cells = cells                       # discard cell -> (x, y) table mm
        self.rows = deque(maxlen=WINDOW)
        self.weights = None
        self.clear_rack = {}                     # rack index -> the face last voted there while nothing covered it

    def clear(self):
        self.rows.clear()

    def cell_of(self, xy):
        near = sorted((dist(xy, c), k) for k, c in self.cells.items())[:2]
        if near[0][0] <= CELL_MM and near[1][0] - near[0][0] >= CELL_LEAD_MM:
            return near[0][1]
        return None

    def one(self, scan, surfaces, walls, flower_row):
        """What one scan shows. scan carries printed_grid's paper_checks when a reference picture is loaded."""
        checks = {c["index"]: c for c in scan.get("paper_checks", [])}
        kept = [b for b in scan["boxes"]]
        # printed_grid drops the paper boxes, so its indexes refer to the original list
        original = scan.get("raw_boxes", kept)
        tiles, unclear = {}, []
        for i, b in enumerate(original):
            xy = b.get("flat_xy_mm")
            if b["slots"] or not xy or b["tile"] not in PUBLIC:
                continue
            c = checks.get(i)
            if c is not None and c["kind"] == "paper":
                continue
            k = self.cell_of(xy)
            solid = (
                surfaces.get(k) == 1
                if c is None
                else c["kind"] == "raised"
                or c.get("ink_match", 1) < TILE_INK_MAX
                and TILE_HEIGHT_MM[0] <= c.get("height_mm", -99) <= TILE_HEIGHT_MM[1]
            )
            if b["confidence"] < MIN_CONFIDENCE or not solid:
                continue
            if k is None:
                if max(abs(xy[0]), abs(xy[1])) < 172:       # between cells, inside the walls
                    unclear.append(b)
                continue
            if k in tiles:
                tiles[k] = None                             # two tiles on one cell: no answer
            else:
                tiles[k] = dict(b, slot=k)
        return dict(
            stamp=int(scan["bundle"]), tiles=tiles, unclear=unclear, surfaces=surfaces,
            walls={k: r.get("height") for k, r in walls.items() if not r.get("conflict")},
            rack=scan["rack"], flowers=flower_row, boxes=original, covered=covered(original),
        )

    def add(self, row, weights):
        if self.rows and (
            row["stamp"] <= self.rows[-1]["stamp"]
            or row["stamp"] - self.rows[-1]["stamp"] > 1_500_000_000
            or weights != self.weights
        ):
            self.clear()
        self.weights = weights
        self.rows.append(row)

    @staticmethod
    def vote(values, need=NEED):
        """(answer, True) when at least `need` agree and nothing else was seen twice."""
        n = Counter(values).most_common(2)
        if n and n[0][1] >= need and (len(n) < 2 or n[1][1] < 2):
            return n[0][0], True
        return None, False

    def read(self):
        """The table now, or None while the view is too short. Unknown things are left out, never guessed."""
        rows = list(self.rows)
        if len(rows) < WINDOW or rows[-1]["stamp"] - rows[0]["stamp"] > SPAN_NS:
            return None
        tiles, empty, changing, hidden = {}, set(), set(), set()
        for k in self.cells:
            faces = [r["tiles"][k]["tile"] for r in rows if r["tiles"].get(k)]
            level = [r["surfaces"].get(k) for r in rows]
            if faces:
                face, sure = self.vote(faces)
                last = next((r["tiles"][k] for r in reversed(rows[-2:]) if r["tiles"].get(k)), None)
                if sure and last and last["tile"] == face:
                    spots = [r["tiles"][k]["flat_xy_mm"] for r in rows if (r["tiles"].get(k) or {}).get("tile") == face]
                    if max(dist(a, last["flat_xy_mm"]) for a in spots[-NEED:]) <= 6:
                        tiles[k] = dict(last, confidence=min(r["tiles"][k]["confidence"] for r in rows
                                                             if (r["tiles"].get(k) or {}).get("tile") == face),
                                        votes=faces.count(face))
                        continue
                changing.add(k)
            elif level.count(0) >= NEED and 1 not in level and level[-1] in (0, None):
                empty.add(k)
            elif not any(v is not None for v in level):
                hidden.add(k)
            elif level.count(1) >= 2:
                changing.add(k)          # something raised there without a readable face
        walls = {}
        for k in {k for r in rows for k in r["walls"]}:
            h, sure = self.vote([r["walls"].get(k) for r in rows if r["walls"].get(k) is not None], NEED)
            if sure:
                walls[k] = h
        rack, kept = [], {}
        for i in range(17):
            face, sure = self.vote([r["rack"][i] for r in rows])
            if not any(i in r.get("covered", ()) for r in rows):
                if sure:
                    self.clear_rack[i] = face
            elif self.clear_rack.get(i) and not (sure and face is None):
                face, sure = self.clear_rack[i], True
                kept[i] = face
            rack.append(face if sure else "?")
        seen = [tuple(r["flowers"]) for r in rows if r["flowers"] is not None]
        row, sure = self.vote(seen) if seen else (None, False)
        return dict(
            stamps=[r["stamp"] for r in rows], tiles=tiles, empty=empty, changing=changing, hidden=hidden, walls=walls,
            rack=None if "?" in rack else rack, flowers=list(row) if sure else None,
            unclear=sum(bool(r["unclear"]) for r in rows) >= NEED, last=rows[-1], covered=kept,
        )


def expected_heights(head, tail):
    """Tiles per stack when `head` tiles left from W01 and `tail` from W40."""
    from scripts.table_advisor import wall_tile

    full = {f"W{i:02}": 2 for i in range(1, 41)}
    for used, end in ((head, "head"), (tail, "tail")):
        for i in range(used):
            full[wall_tile(i, end)[0]] -= 1
    return full


def wall_reading(records, base, now):
    """Which draws since the last confirmed event fit the wall: [(from the head, from the tail)], and a note.
    base: heights that belong to the confirmed events. Stacks the camera can not see fit anything."""
    from scripts.table_advisor import wall_position, wall_tile

    head, tail = wall_position(records)
    gone = {k: base[k] - h for k, h in now.items() if base.get(k) is not None and base[k] != h}
    fits = []
    for dh in range(5):
        for dt in range(4):
            if head + tail + dh + dt > 80:
                continue
            want = Counter(wall_tile(head + i, "head")[0] for i in range(dh))
            want.update(wall_tile(tail + i, "tail")[0] for i in range(dt))
            known = {k for k in {*want, *gone} if base.get(k) is not None and now.get(k) is not None}
            # 2026-12-19 (hand 20261219_162021): after "the wall is fine" the base was read just as Far's draw from
            # W02 was recorded, while the camera still saw W02 one tile high. Once it read W02 empty, every check
            # called W02 an unexpected change, also HuBot's own draw of 7p from W03. A stack that now holds exactly
            # what the record counts after these draws agrees with the game: only a stale base differs from it.
            count = expected_heights(head + dh, tail + dt)
            if all(gone.get(k, 0) == want.get(k, 0) or now[k] == count[k] for k in known):
                fits.append((dh, dt))
    odd = sorted(gone)
    places = ", ".join(odd[:5]) + (f" and {len(odd) - 5} more" if len(odd) > 5 else "")
    note = None if fits else f"The wall changed in an unexpected place ({places})"
    return dict(fits=fits, head=" ".join(wall_tile(head, "head")), tail=" ".join(wall_tile(tail, "tail")), gone=gone, note=note)


def ask(text, **kw):
    return dict(need="person", text=text, **kw)


def wait(text, **kw):
    return dict(need="wait", text=text, **kw)


def check(text, **kw):
    return dict(need="check", text=text, **kw)


def legal_melds(face, kind, seat, state):
    """Exposed groups the claim could be, from public counts only."""
    if kind in ("PON", "KONG"):
        return [[face] * (3 if kind == "PON" else 4)]
    n, suit = int(face[0]), face[1]
    if suit not in "mps":
        return []
    known = Counter(state["robot_hand"])
    known.update(e["tile_type"] for pile in state["discards"] for e in pile)
    known.update(t for pile in state["melds"] for e in pile for t in e["meld_tiles"])
    out = []
    for low in range(max(1, n - 2), min(7, n) + 1):
        group = [f"{low + i}{suit}" for i in range(3)]
        if all(known[t] < 4 for t in group if t != face):
            out.append(group)
    return out


def passed_up(decision):
    """HuBot's legal calls the engine turned down, with the reason in words. Empty when nothing was legal."""
    rows = decision.get("response_scores") or []
    base = next((r for r in rows if r["action"] == "pass"), None)
    out = []
    for r in rows:
        if r["action"] == "pass" or not base:
            continue
        if r["shanten"] > base["shanten"]:
            why = "it would move HuBot further from winning"
        elif r["unseen_improving"] >= base["unseen_improving"]:
            why = "the call is no better than passing"
        else:
            why = f"HuBot keeps more useful tiles without it ({int(base['unseen_improving'])} against {int(r['unseen_improving'])})"
        out.append(dict(action=r["action"].capitalize(), tiles=list(r.get("meld_tiles") or ()), why=why))
    return out


def far(shanten):
    """Engine shanten in words. 0 means one tile from a win."""
    s = round(float(shanten), 1)
    if s < 0:
        return "a winning hand"
    if s == 0:
        return "ready, one tile from winning"
    return f"{s:g} tile{'s' if s != 1 else ''} from ready"


def thinking(state):
    """HuBot's last engine decision for the page: every option it weighed, its scores and what it chose."""
    d = state and state.get("decision")
    if not d:
        return None
    phase, act = state["phase"], d.get("action")
    score = lambda r: f"{far(r['shanten'])}, {round(float(r['unseen_improving']), 1):g} useful tiles left"
    if phase == "awaiting_response":
        last = state["last_discard"] or {}
        if last.get("seat") in (None, 0):
            return None
        face, rows = last["tile_type"], d.get("response_scores") or []
        title = f"{SEATS[last['seat']]} discarded {face}"
        if act == "HU":
            return dict(title=title, options=[dict(text=f"Hu with {face}", chosen=True)], why="A legal win is always taken.")
        base = next((r for r in rows if r["action"] == "pass"), None)
        calls = [r for r in rows if r["action"] != "pass"]
        if not calls:
            return dict(title=title, options=[dict(text="Pass", chosen=True)], why=f"HuBot can not Chi, Pong or Kong {face}.")
        meld = sorted(d.get("selected_meld") or ())
        options = [dict(text="Pass: " + score(base), chosen=act == "PASS")] if base else []
        options += [dict(text=f"{r['action'].capitalize()} {' '.join(r['meld_tiles'])}: " + score(r),
                         chosen=act != "PASS" and sorted(r["meld_tiles"]) == meld) for r in calls]
        if act == "PASS":
            why = "Passing scores best: " + passed_up(d)[0]["why"] + "."
        else:
            pick = next(r for r in calls if sorted(r["meld_tiles"]) == meld)
            why = ("The call brings HuBot closer to winning." if base and pick["shanten"] < base["shanten"]
                   else "The call keeps more useful tiles than passing.")
        return dict(title=title, options=options, why=why)
    if phase in ("awaiting_discard", "awaiting_replacement_draw") and state["current_seat"] == 0:
        if act == "HU":
            return dict(title="HuBot's own draw", options=[dict(text="Hu: the hand is complete", chosen=True)],
                        why="A legal win is always taken.")
        if act == "KONG":
            return dict(title="HuBot's own draw", options=[dict(text="Kong", chosen=True)], why=d.get("rule", ""))
        rank = d.get("ranking") or []
        if not rank:
            return None
        top = rank[:4] + [r for r in rank[4:] if r["tile"] == d.get("tile")]
        return dict(title=f"HuBot discards {d.get('tile')}",
                    options=[dict(text=f"Discard {r['tile']}: " + score(r), chosen=r["tile"] == d.get("tile")) for r in top],
                    why=f"{len(rank)} discards compared. Lowest distance from ready first, then the most useful tiles left.")
    return None


def strays(prior, offered, table, state):
    """HuBot's own settled discards that left their cell: ({slot: tile}, {event id: the new tile in HuBot's row}).
    They are moved on purpose, because the next flip needs DH01 empty. The tile on offer is never one of them."""
    lost = {k: b for k, b in prior.items() if b["seat"] == 0 and k != offered and k in table["empty"]}
    faces = Counter(b["tile"] for b in lost.values())
    due = (state["decision"] or {}).get("tile") if state["phase"] == "awaiting_discard" and state["current_seat"] == 0 else None
    to = {}
    for b in lost.values():
        hits = [t for k, t in table["tiles"].items() if k not in prior and DISCARD_SEATS[k] == 0 and t["tile"] == b["tile"]]
        if len(hits) == 1 and faces[b["tile"]] == 1 and b["tile"] != due:
            to[b["id"]] = hits[0]
    return lost, to


def derive(records, state, table, walls, told, arm=None, moves=None):
    """Which events explain the table. Pure: no files, no clock.

    told: what people said about the open discard or the current tile: {"responses": {seat: action}, "tiles": [...],
    "owner": {slot: seat}, "self_draw": seat, "checked": True}. arm: HuBot's arms are playing this turn, see
    TurnFlow.arm. moves: where HuBot's settled discards were put, see table_advisor.active(). Returns dict(need=...): "record" with steps
    [(event_type, seat, fields)], "person" when somebody has to answer, "wait" when nothing happened yet, "check" when
    the table disagrees with the game."""
    from scripts.table_advisor import active

    phase, seat = state["phase"], state["current_seat"]
    if phase == "ended":
        last = records[-1]["event"] if records else {}
        if last.get("event_type") == "HU_CONFIRMED" and last.get("seat") == 0:
            # 2026-12-19 20:16: Next hand was pressed 10 s after HuBot's Hu, before the hu reveal (next_action kind "hu")
            # 2026-12-19 21:56 operator: "after hu it should be more direct and just do the dual arm hu directly". The
            # page starts Hu with both arms by itself on this (cameras.html, huAuto); Next action stays as the fallback
            return wait("HuBot won. Both arms now show its hand by themselves. Then press Next hand", over=True,
                        hubot_won=True)
        return wait("The hand is over", over=True)
    if phase == "awaiting_draw" and records[-1]["drawable"] <= 0:
        return wait("The wall is finished. Nobody won this hand", over=True)
    if arm and arm["kind"] == "claim":       # HuBot's left arm pushes its claim tiles over (next_action kind "claim")
        return wait("HuBot's left arm pushes its claim tiles over")
    prior = active(records, state, moves)
    on_offer = state["last_discard"]["event_id"] if phase == "awaiting_response" else None
    lost, to = strays(prior, next((k for k, b in prior.items() if b["id"] == on_offer), None), table, state)
    gone = [k for k in prior if k in table["empty"] and k not in lost]
    new = {k: b for k, b in table["tiles"].items() if k not in prior and k not in {t["slot"] for t in to.values()}}
    unread = sorted(k for k in table["changing"] if k not in prior)
    name = SEATS[seat]
    hand = Counter(state["robot_hand"])
    rack = None if table["rack"] is None else Counter(t for t in table["rack"] if t)
    owners = {k: (told.get("owner") or {}).get(k) if DISCARD_SEATS[k] is None else DISCARD_SEATS[k] for k in new}
    # Who is expected to put a tile down now. People may be several turns ahead of the answers.
    expected = (seat + 1) % 4 if phase == "awaiting_response" else seat
    unread = [k for k in unread if DISCARD_SEATS[k] in (expected, None)]
    mine = [k for k in new if owners[k] == expected]
    shared = [k for k in new if owners[k] is None]
    offered = face = None
    if phase == "awaiting_response":
        last = state["last_discard"]
        offered = next((k for k, b in prior.items() if b["id"] == last["event_id"]), None)
        face = last["tile_type"]
    if shared:
        k = shared[0]
        return ask(f"Whose tile is {new[k]['tile']} in the shared cell {k}?", slot=k, owners=[1, 2, 3], expected=expected)
    if len(mine) > 1:
        return check(f"{SEATS[expected]} has two new tiles: " + ", ".join(sorted(mine)))
    slot = mine[0] if mine else None
    tile = new.get(slot)
    others = sorted((k for k in new if k != slot), key=lambda k: (owners[k] - expected) % 4)
    taken = offered is not None and offered in table["empty"]

    def out_of_turn():
        """Tiles of later players are fine when every player before them is accounted for. HuBot never runs ahead."""
        if slot and (tile.get("typed") or tile.get("by_arm")):
            return None         # typed because somebody claimed it at once. The rest follows in the next step
        for i, k in enumerate(others):
            if slot is None or owners[k] == 0 or owners[k] != (expected + 1 + i) % 4:
                return check(f"{new[k]['tile']} lies in {SEATS[owners[k]]}'s row ({k}), but it is {SEATS[expected]}'s turn",
                             slot=k, missing_from=expected if expected else None)

    def discard(who, k=None):
        k = k or slot
        return ("DISCARD_CONFIRMED", who, dict(tile_type=new[k]["tile"], box=new[k],
                attribution="typed by the operator" if new[k].get("typed") else
                "laid by HuBot's arm, seen by its wrist camera" if new[k].get("by_arm") else
                "assigned row" if DISCARD_SEATS[k] is not None else "named by the operator"))

    def possible(n):
        return any(h >= n for h, _ in walls["fits"])

    def certain(n):
        return bool(walls["fits"]) and all(h >= n for h, _ in walls["fits"])

    def tail(n=0):
        """Replacements that certainly left the wall, given at least n draws from the head."""
        return min((t for h, t in walls["fits"] if h >= n), default=0)

    def late(i):
        """HuBot drew from the tail (i) or the head. Anything more at the tail belongs to an earlier player."""
        return max(0, min((t - i for h, t in walls["fits"] if h >= (not i) and t >= i), default=0))

    def replacements(who, n):
        return [("REPLACEMENT_TAKEN_CONFIRMED", who, {})] * tail(n)

    if phase != "awaiting_response" and gone:
        return check(f"{prior[gone[0]]['tile']} left {gone[0]}", slot=gone[0])
    if phase == "awaiting_response" and (lost := [k for k in gone if k != offered]):
        return check(f"{prior[lost[0]]['tile']} left {lost[0]}", slot=lost[0])

    # ---- HuBot's own turn: the rack shows the tile, the engine already chose the discard
    if seat == 0 and phase != "awaiting_response" and lost:
        k, b = next(iter(lost.items()))
        if to or arm and arm["kind"] == "move":
            return wait(f"HuBot's {b['tile']} moves from {k} to another cell")
        free = next((x for x in HUBOT_CELLS if x not in prior and x in table["hidden"]), None)
        return ask(f"HuBot's old {b['tile']} left {k}. Where is it now?", off=dict(slot=k, tile=b["tile"]),
                   suggest=free and dict(slot=free, tile=b["tile"]))
    if seat == 0 and phase in ("awaiting_draw", "awaiting_replacement_draw"):
        if arm and arm["kind"] == "turn" and arm["face"] and arm["sequence"] == state["sequence"] and rack in (None, hand):
            i = phase == "awaiting_replacement_draw"
            if far_off := [k for k in new if owners[k] != 0]:
                return check(f"New tile at {far_off[0]} during HuBot's draw", slot=far_off[0])
            if rack is None:
                return wait("HuBot drew. Waiting for a clear view of its rack")
            if not any(f[i] >= 1 for f in walls["fits"]):
                return check(walls["note"] or f"HuBot's arm drew {arm['face']}, but {walls['tail' if i else 'head']} is still on the wall", wall_ok=True)
            return dict(need="record", late=late(i), text=f"HuBot's arms drew {arm['face']}", basis=arm["how"], steps=[(
                "REPLACEMENT_DRAW_CONFIRMED" if i else "DRAW_CONFIRMED", 0, dict(tile_type=arm["face"], held=arm["face"]))])
        if new:
            k = slot or others[0]
            if all(owners[x] == 0 for x in new):      # the flip spot lies next to DH02
                return wait(f"HuBot handles its tile near {k}")
            return check(f"New tile at {k} before HuBot's draw", slot=k)
        row = table["flowers"]
        before = list(state["robot_flowers"])
        if row is not None and len(row) == len(before) + 1 and row[:-1] == before and rack in (None, hand):
            i = phase == "awaiting_replacement_draw"
            if records[-1]["drawable"] <= 1:
                return wait("HuBot's last tile is a flower and no tile is left. Nobody won this hand", over=True)
            return dict(need="record", late=late(i), steps=[("FLOWER_CONFIRMED", 0, dict(tile_type=row[-1]))], text=f"HuBot shows flower {row[-1]}")
        if rack is None:
            return wait("HuBot draws. Waiting for a clear view of its rack")
        extra = list((rack - hand).elements())
        if len(extra) == 1 and not hand - rack:
            i = phase == "awaiting_replacement_draw"
            if not any(f[i] >= 1 for f in walls["fits"]):
                return check(walls["note"] or f"HuBot's rack has a new {extra[0]}, but {walls['tail' if i else 'head']} is still on the wall", wall_ok=True)
            return dict(need="record", late=late(i), text=f"HuBot drew {extra[0]}", steps=[(
                "REPLACEMENT_DRAW_CONFIRMED" if i else "DRAW_CONFIRMED", 0, dict(tile_type=extra[0]))])
        if rack != hand:
            return check("HuBot's rack differs from the recorded hand")
        if arm:
            return wait("HuBot's arms play this turn")
        return wait("HuBot draws " + walls["tail" if phase == "awaiting_replacement_draw" else "head"], robot="draw")
    if seat == 0 and phase == "awaiting_discard":
        d = state["decision"]
        # call: what the page announces with its sound as soon as HuBot sees it (2026-12-18 operator: "play the audio
        # when our system notice it"). source is the draw: the HU_CONFIRMED recorded later names the same event, so
        # the page plays the call once
        drew = state["last_draw"] or records[-1]["event"]
        call = dict(kind=d["action"], source=drew["event_id"], tile=drew.get("tile_type"))
        if d["action"] == "HU":
            return ask("HuBot can win with its own draw. Check the hand", choice="hubot self draw", call=call)
        if d["action"] != "DISCARD":
            return check(f"HuBot's choice is {d['action']}. The camera flow can not record that",
                         **(dict(call=call) if d["action"] == "KONG" else {}))
        if arm and arm["kind"] in ("turn", "discard") and not arm["landed"]:     # its tile still stands beside DH01 and DH02, or
            # the arm still pushes it over (a discard after HuBot's own claim)
            return wait(f"HuBot's arms discard {d['tile']}")
        held = records[-1].get("held")          # the arms drew it and it never was in the rack
        # A stopped turn: the new tile is still outside the hand, or the discard left the hand and stands by the flip spot
        if held and not slot and rack is not None and rack in (hand - Counter([held]), hand - Counter([d["tile"]])):
            cell = next((k for k in HUBOT_CELLS if k not in prior and k not in table["changing"]), None)
            text = f"Put HuBot's new {held} face up on {cell}" if held == d["tile"] else \
                f"Put {d['tile']} face up on {cell}" if rack == hand - Counter([d["tile"]]) else \
                f"Stand the new {held} in the free place of HuBot's hand, and put {d['tile']} from the hand face up on {cell}"
            return wait(text, robot="discard", cell=cell, type_slot=cell)
        if not slot and rack is not None and rack == hand - Counter([d["tile"]]):
            if unread:
                return wait(f"HuBot's tile on {unread[0]} is not readable yet", unread=unread)
            # Hidden behind the rack, or somebody already claimed it before the camera read it
            unseen = [k for k in HUBOT_CELLS if k not in prior and (k in table["hidden"] or others and k in table["empty"])]
            if unseen:
                return ask(f"{d['tile']} left HuBot's rack and the camera can not see it. Was it put on {unseen[0]}?",
                           suggest=dict(slot=unseen[0], tile=d["tile"]))
        if problem := out_of_turn():
            return problem
        if held and slot in BESIDE_FLIP and not (tile.get("typed") or tile.get("by_arm")):
            return ask(f"HuBot's new {held} still stands by the flip spot, or does {tile['tile']} lie flat on {slot}? "
                       f"HuBot discards {d['tile']}", suggest=dict(slot=slot, tile=d["tile"]))
        if slot:
            if tile["tile"] != d["tile"]:
                return check(f"HuBot chose {d['tile']}, but {tile['tile']} lies at {slot}", slot=slot)
            if rack is None:
                return wait("Waiting for a clear view of HuBot's rack")
            if rack != hand - Counter([d["tile"]]):
                return check(f"The new {held} must stand in HuBot's hand" if held and held != tile["tile"] and rack[held] < hand[held]
                             else "HuBot's rack does not match its discard")
            return dict(need="record", late=tail(), steps=[discard(0)], text=f"HuBot discarded {tile['tile']} at {slot}")
        free = next((k for k in HUBOT_CELLS if k not in prior and k not in table["changing"]), None)
        return wait(f"HuBot discards {d['tile']} to {free}", robot="discard", cell=free)

    # ---- A human's turn
    if phase != "awaiting_response":
        if problem := out_of_turn():
            return problem
        wins = told.get("self_draw") == seat
        if phase == "awaiting_draw":
            if not walls["fits"]:
                return check(walls["note"], wall_ok=True)
            if not possible(1) and (slot or wins):
                return check(f"{name} " + (f"discarded {tile['tile']}" if slot else "won") + f", but {walls['head']} is still on the wall", slot=slot, wall_ok=True)
            start = [("DRAW_CONFIRMED", seat, {}), *replacements(seat, 1)]
            if wins:
                return dict(need="record", told=True, text=f"{name} wins with their own draw", steps=[*start, ("HU_CONFIRMED", seat, dict(own_draw=True))])
            if slot:
                return dict(need="record", text=f"{name} drew and discarded {tile['tile']} at {slot}", steps=[*start, discard(seat)],
                            basis="wall and row" if certain(1) else "draw implied by the player's own discard")
            if certain(1):
                return dict(need="record", text=f"{name} drew {walls['head']}", basis="wall", steps=start)
            if unread:
                return wait(f"A tile at {unread[0]} is not readable yet", unread=unread)
            return wait(f"{name} draws {walls['head']}", self_draw=seat)
        if phase == "awaiting_replacement_draw":
            start = [("REPLACEMENT_DRAW_CONFIRMED", seat, {})]
            if wins:
                return dict(need="record", told=True, text=f"{name} wins with the replacement", steps=[*start, ("HU_CONFIRMED", seat, dict(own_draw=True))])
            if slot:
                return dict(need="record", text=f"{name} took a replacement and discarded {tile['tile']} at {slot}",
                            basis="draw implied by the player's own discard", steps=[*start, discard(seat)])
            if tail():
                return dict(need="record", text=f"{name} took the replacement {walls['tail']}", basis="wall", steps=start)
            return wait(f"{name} takes a replacement from {walls['tail']}", self_draw=seat)
        if wins and state["last_draw"]:
            return dict(need="record", told=True, text=f"{name} wins with their own draw",
                        steps=[("HU_CONFIRMED", seat, dict(source_event_id=state["last_draw"]["event_id"]))])
        if slot:
            return dict(need="record", text=f"{name} discarded {tile['tile']} at {slot}", basis="row",
                        steps=[*replacements(seat, 0), discard(seat)])
        if unread:
            return wait(f"A tile at {unread[0]} is not readable yet", unread=unread)
        if tail():
            return dict(need="record", text=f"{name} took a replacement (flower or Kong)", basis="wall", steps=replacements(seat, 0))
        if certain(1):
            return check(f"The next player already drew {walls['head']}. {name}'s discard was not seen", missing_from=seat)
        if not walls["fits"]:
            return check(walls["note"], wall_ok=True)
        return wait(f"{name} discards", self_draw=seat if state["last_draw"] else None)

    # ---- A discard is on offer
    nxt = expected
    win = window(state, records[-1]["drawable"])
    said = {k: v for k, v in (told.get("responses") or {}).items() if v in win["options"].get(k, ())}
    if "0" in win["options"]:
        said.setdefault("0", win["options"]["0"][-1])       # the engine's answer, PASS when it claims nothing
    # 2026-12-19 16:40, operator answered "Left Kong 9m" (11 times) and the game still asked, because Far had no answer
    # ("Nobody else claimed" is a second button). Once the tile has left its cell, a person who names one player's claim
    # has seen the claim happen: the others did not claim. A later discard by someone else still stops it (check below).
    if offered in table["empty"] and any(k != "0" and v != "PASS" for k, v in said.items()):
        said.update({k: "PASS" for k in win["options"] if k not in said})
    missing = [int(k) for k in win["options"] if k not in said]
    extra = dict(offered=offered, face=face, origin=seat, responses=said, missing=missing, options=win["options"])
    if (state["decision"] or {}).get("action") == "PASS" and (could := passed_up(state["decision"])):
        extra["could"] = could      # calls HuBot was allowed but chose not to make, for the page's quiet notice
    now = table["tiles"].get(offered)
    if now and now["tile"] != face:
        return check(f"{offered} was recorded as {face} and now reads {now['tile']}", slot=offered, reads=now["tile"], **extra)
    result = None
    if not missing:
        try:
            result = resolve(state, records[-1]["drawable"], last["event_id"], said)
        except ValueError as exc:
            return check(str(exc), undo=True, **extra)
    extra["result"] = result and dict(seat=result["seat"], action=result["action"])
    who = result and SEATS[result["seat"]]
    if result and result["action"] == "HU":
        if result["seat"] == 0 and not told.get("checked"):
            return ask(f"HuBot wins with {face}. Check the hand", choice="hubot hu", **extra)
        return dict(need="record", told=True, text=f"{who} wins with {face}", **extra,
                    steps=[("HU_CONFIRMED", result["seat"], dict(source_event_id=last["event_id"]))])

    if offered in table["hidden"] and (result and result["action"] != "PASS" or rack is not None and rack != hand
                                       or new and (not mine or not possible(1))):
        taken = True        # the camera can not see this cell: the spoken claim, or HuBot's rack, decides
    if not taken:
        if problem := out_of_turn():
            return dict(problem, **{**extra, "slot": problem["slot"]})
        if nxt == 0 and slot:
            return check(f"New tile at {slot} while {face} is still on offer", slot=slot, **extra)
        # The next player went on: their draw, and maybe already their discard
        went_on, then = None, []
        if slot and not possible(1):
            return check(f"{SEATS[nxt]} discarded {tile['tile']}, but {walls['head']} is still on the wall", slot=slot, wall_ok=True, **extra)
        if slot:
            then = [("DRAW_CONFIRMED", nxt, {}), *replacements(nxt, 1), discard(nxt)]
            went_on = f"{SEATS[nxt]} already discarded {tile['tile']}"
        elif nxt and certain(1):
            then = [("DRAW_CONFIRMED", nxt, {}), *replacements(nxt, 1)]
            went_on = f"{SEATS[nxt]} already drew {walls['head']}"
        extra["went_on"] = went_on
        if result is None:
            return ask(f"Did anyone claim {face}?" + (f" {went_on}" if went_on else ""), **extra)
        if result["action"] == "PASS":
            # Before a human's draw the answer can still change (a late Pong), so it is recorded with their draw.
            if then or nxt == 0 or records[-1]["drawable"] <= 0:
                return dict(need="record", told=True, late=0 if then else tail(), basis="declared", **extra,
                            text=f"Nobody claimed {face}" + (f". {went_on}" if went_on else ""),
                            steps=[("NO_CLAIM_CONFIRMED", seat, dict(source_event_id=last["event_id"])), *then])
            if not walls["fits"]:
                return check(walls["note"], wall_ok=True, undo=True, **extra)
            return wait(f"Nobody claimed {face}. {SEATS[nxt]} draws {walls['head']}", undo=True, unread=unread, **extra)
        if went_on:
            return check(f"{who} claimed {face}, but {went_on}", undo=True, **extra)
        return wait(f"{who} takes {face} from {offered} ({NAMES[result['action']]})", undo=True,
                    robot="claim" if result["seat"] == 0 else None, **extra)

    # ---- The offered tile was taken
    decision = state["decision"] or {}
    meld = list(decision.get("selected_meld") or ())
    if rack is None:
        return wait(f"{face} left {offered}. Waiting for a clear view of HuBot's rack", **extra)
    if rack != hand:
        if not meld or rack != hand - (Counter(meld) - Counter([face])):
            return check("HuBot's rack does not match its claim", **extra)
        if not result:
            return ask(f"HuBot took {face}. Did anyone else claim it?", **extra)
        if result["seat"] != 0:
            return check(f"{who} has priority over HuBot for {face}", undo=True, **extra)
        return dict(need="record", told=True, text=f"HuBot's {NAMES[result['action']]} {' '.join(meld)}", **extra,
                    steps=[(classify_claim(face, tuple(meld)).value, 0, dict(source_event_id=last["event_id"], meld_tiles=meld))])
    # A tile in another human's row: that player claimed, and already discarded
    later = sorted(new)
    guess = owners[later[0]] if len(later) == 1 and owners[later[0]] not in (0, seat) else None
    claims = [
        dict(seat=int(k), action=a, tiles=g)
        for k, acts in win["options"].items() if k != "0" and (guess is None or int(k) == guess)
        for a in acts if a not in ("PASS", "HU") for g in legal_melds(face, a, int(k), state)
    ]
    extra.update(claims=claims, guess=guess, taken=True)
    if later and guess is None:
        return check(f"{face} was taken and {new[later[0]]['tile']} appeared at {later[0]}", slot=later[0], **extra)
    if result is None or result["action"] == "PASS":
        return ask(f"{SEATS[guess]} probably took {face}, they discarded next" if guess is not None else f"Who took {face}?", undo=bool(result), **extra)
    if result["seat"] == 0:
        if later:
            return check(f"HuBot claims {face}, but {SEATS[guess]} discarded next", undo=True, **extra)
        return wait(f"HuBot's {NAMES[result['action']]}: {face} is taken, waiting for its rack tiles", robot="claim", undo=True, **extra)
    if guess not in (None, result["seat"]):
        return check(f"{who} claimed {face}, but {SEATS[guess]} discarded next", undo=True, **extra)
    melds = [c["tiles"] for c in claims if c["seat"] == result["seat"] and c["action"] == result["action"]]
    tiles = told.get("tiles") or (melds[0] if len(melds) == 1 else None)
    if tiles is None or sorted(tiles) not in [sorted(m) for m in melds]:
        return ask(f"Which tiles did {who} show for the {NAMES[result['action']]}?", undo=True, **extra)
    steps = [(classify_claim(face, tuple(tiles)).value, result["seat"], dict(source_event_id=last["event_id"], meld_tiles=sorted(tiles)))]
    if later:
        if result["action"] == "KONG":
            steps.append(("REPLACEMENT_DRAW_CONFIRMED", result["seat"], {}))
        steps.append(discard(result["seat"], later[0]))
    return dict(need="record", told=True, steps=steps, basis="declared, and the tile left its cell", **extra,
                text=f"{who}'s {NAMES[result['action']]} {' '.join(sorted(tiles))}")


class TurnFlow:
    """One per advisor. step() runs in the detector consumer thread, command() in an HTTP thread."""

    def __init__(self, advisor, cells):
        self.advisor = advisor
        self.reader = Reader(cells)
        self.lock = threading.RLock()
        self.told = {}                  # answers for self.told_for only
        self.told_for = None
        self.plan = wait("Waiting for the detector")
        self.streak = (None, 0)
        self.base = {}                  # wall heights that belong to the confirmed events
        self.base_at = None             # (head, tail) of those events
        self.rebase = False             # the operator checked the wall: read it again after the next event
        self.stamps = deque(maxlen=60)
        self.saved = deque(maxlen=8)
        self.timing = deque(maxlen=200)
        self.stats = Counter()
        self.problem = None
        self.blind = None, 0            # (cell, since)
        self.starting = None            # a pressed "Start the hand", tried on every scan until this moment
        # HuBot's arms play: dict(kind "turn" or "move", id, sequence, face and how it was read, landed). Set by arm_*
        self.arm = None
        self.moves = read_json(advisor.path / MOVES, {}) or {}     # HuBot's settled discards that lie on another cell now
        self.following = (None, 0)
        self.shown = []                 # HuBot's claim tiles lying face up in front of its hand: dict(face, xy, seen)

    # ---- game file
    def game(self):
        turn = read_json(self.advisor.path / "turn.json", {}) or {}
        return turn.get("records", []), turn.get("state")

    def key(self, state):
        """Answers belong to one discard, or to one tile in the shared cells. They never carry over."""
        return None if not state else (state["sequence"], state["phase"])

    def sync(self, records, state):
        k = self.key(state)
        if k != self.told_for:
            self.told, self.told_for = {}, k
            self.streak = (None, 0)
        if not records:
            return
        from scripts.table_advisor import wall_position, wall_tile

        at = wall_position(records)
        if self.base_at is None:
            self.base_at = at
        for end, was, now in (("head", self.base_at[0], at[0]), ("tail", self.base_at[1], at[1])):
            for i in range(was, now):
                k = wall_tile(i, end)[0]
                if k in self.base:
                    self.base[k] -= 1
        if self.rebase and at != self.base_at:
            self.base, self.rebase = {}, "read"
        self.base_at = at

    def heights(self, records, seen):
        """Wall heights before anything new happened. A stack seen for the first time uses the counted height, so a
        tile missing there is noticed. After "the wall is fine" the wall is taken as it lies."""
        if self.rebase == "read" and len(seen) >= 12:
            self.base, self.rebase = dict(seen), False
        want = expected_heights(*self.base_at)
        for k, h in seen.items():
            self.base.setdefault(k, max(h, want[k]))
        return self.base

    # ---- camera side
    def step(self, scene):
        """Called after each detector result. Records what is certain, and returns the saved event ids."""
        start = time.monotonic()
        with self.advisor.lock, self.lock:
            try:
                saved = self._step(scene)
                self.problem = None
                return saved
            except (ValueError, KeyError, TypeError, OSError, AttributeError) as exc:
                self.problem = str(exc) or type(exc).__name__
                self.stats["refused"] += 1
                return None
            finally:
                self.timing.append((time.monotonic() - start) * 1000)

    def verified(self, scene):
        """The scene comes from this recording, this calibration and this detector."""
        from scripts.session_scan import CHECKPOINT

        session = self.advisor.session
        if scene["mode"] != "live" or scene["session"] != session["id"]:
            raise ValueError("Not this live recording")
        if not scene["version"] or scene["version"] != session.get("twin_version"):
            raise ValueError("Calibration changed")
        if scene["weights"] != CHECKPOINT:
            raise ValueError("Another detector checkpoint is running")

    def _step(self, scene):
        a = self.advisor
        self.verified(scene)
        key = str(scene["stamp_ns"])
        if self.reader.rows and self.reader.rows[-1]["stamp"] == int(key):
            return None
        scan = a.scan(key)
        try:
            row = flowers(scan, a.layout)
        except ValueError:
            row = None
        self.reader.add(self.reader.one(scan, scene["surfaces"], scene["walls"], row), scan["weights"])
        self.stamps.append(int(key))
        records, state = self.game()
        table = self.reader.read()
        self.sync(records, state)
        if table is None:
            self.plan = wait("Looking at the table")
            return None
        if not state:
            self.plan = self.opening(table)
            if self.starting:
                body, until = self.starting
                if clock() > until:
                    self.starting = None
                    raise ValueError("Not started, the rack was not in clear view. Press start again")
                self.begin(body)
                self.starting = None
                self.plan = wait("Hand started")
            return None
        for k, t in (self.told.get("typed") or {}).items():
            table["tiles"][k] = dict(tile=t, slot=k, flat_xy_mm=list(self.reader.cells[k]), confidence=1.0, votes=0, typed=True)
            table["changing"].discard(k)
            table["empty"].discard(k)
        if laid := self.laid_by_arm(records, state, table):
            k, box = laid
            table["tiles"][k] = box
            table["empty"].discard(k)
        self.hide_shown(table)
        # While the operator vouches for the wall, or after that until it is read again, it proves nothing
        skip = self.told.get("wall") or self.rebase
        walls = wall_reading(records, *(({}, {}) if skip else (self.heights(records, table["walls"]), table["walls"])))
        if self.rebase == "read":
            self.heights(records, table["walls"])
        self.follow(records, state, table)
        plan = derive(records, state, table, walls, self.told, self.arm, self.moves)
        plan["wall"] = {k: walls[k] for k in ("head", "tail", "note", "gone")}
        prior = [k for k, b in self.prior(records, state).items()
                 if table["tiles"].get(k) and table["tiles"][k]["tile"] != b["tile"] and k != plan.get("offered")]
        if prior:
            plan["hint"] = f"{prior[0]} now reads {table['tiles'][prior[0]]['tile']}, not the recorded tile. Check it was not swapped"
        elif blind := self.blind_cell(state, table):
            plan["hint"] = f"The camera can not see {blind}. Use the next cell, or type the tile here"
            plan["type_slot"] = blind
        elif lost := [k for k, b in self.prior(records, state).items() if b["seat"] == 0 and k in table["empty"] and k != plan.get("offered")]:
            plan.setdefault("hint", f"HuBot's old discard left {lost[0]}. Put it on a free cell of HuBot's row")
        elif odd := sorted(k for k in table["changing"] if k not in self.prior(records, state) and k not in plan.get("unread", ())):
            plan["hint"] = f"Something lies on {odd[0]} that the camera can not read"
        elif table["unclear"] and plan["need"] in ("wait", "person"):
            plan["hint"] = "A tile lies between two printed cells. Please put it on its cell"
        elif ((scene.get("marker") or {}).get("survey_rms_px") or 0) > MARKER_HINT_PX:
            plan["hint"] = "The table marker looks shifted. Was the camera or the table bumped?"
        elif table.get("covered"):
            plan.setdefault("hint", "A lying tile hides part of " + ", ".join(
                f"H{i + 1:02}" for i in sorted(table["covered"])) + ". The rack keeps " + ", ".join(
                table["covered"][i] for i in sorted(table["covered"])) + ", as last read clearly")
        if plan.get("robot") and getattr(a, "pose", None):
            from scripts.turn_bridge import task

            plan["task"] = task(plan, records, state, table, a.pose, a.layout)
        self.plan = plan
        if plan["need"] != "record":
            self.streak = (None, 0)
            return None
        sign = repr([(t, s, f.get("tile_type"), f.get("meld_tiles"), (f.get("box") or {}).get("slot")) for t, s, f in plan["steps"]])
        self.streak = (sign, self.streak[1] + 1 if self.streak[0] == sign else 1)
        if self.streak[1] < STEADY:
            return None
        return self.commit(records, state, table, plan)

    def blind_cell(self, state, table):
        """The cell the next human would use, when the camera can not see it (DR09 in the recordings)."""
        seat = (state["current_seat"] + (state["phase"] == "awaiting_response")) % 4
        if seat == 0 or state["phase"] == "ended":
            return None
        row = [k for k, s in DISCARD_SEATS.items() if s == seat]
        free = next((k for k in row if k in table["empty"] or k in table["hidden"]), None)
        if free not in table["hidden"]:
            self.blind = None, 0        # a hand passing over the row is not worth a message
            return None
        if self.blind[0] != free:
            self.blind = free, table["stamps"][-1]
        return free if table["stamps"][-1] - self.blind[1] >= BLIND_NS else None

    def prior(self, records, state):
        from scripts.table_advisor import active

        return active(records, state, self.moves)

    # ---- HuBot's discards that were moved on
    def follow(self, records, state, table):
        """Notice where HuBot's settled discard lies after the arm or a person moved it. Seen twice in a row."""
        if self.arm and self.arm["kind"] in ("turn", "discard", "claim"):
            return                  # the flipped tile stands close to these cells, or the arm pushes a hand tile over
        prior = self.prior(records, state)
        offer = state["last_discard"]["event_id"] if state["phase"] == "awaiting_response" else None
        _, to = strays(prior, next((k for k, b in prior.items() if b["id"] == offer), None), table, state)
        sign = repr(sorted((i, t["slot"]) for i, t in to.items()))
        self.following = (sign, self.following[1] + 1 if self.following[0] == sign else 1)
        if to and self.following[1] >= STEADY:
            for i, t in to.items():
                self.put(i, t["slot"], "typed by the operator" if t.get("typed") else "seen by the camera")

    def put(self, event_id, slot, by):
        """Remember the cell of one settled HuBot discard. The event itself never changes."""
        row = dict(slot=slot, flat_xy_mm=None if slot is None else list(self.reader.cells[slot]), by=by,
                   time=time.strftime("%H:%M:%S"))
        if (self.moves.get(event_id) or {}).get("slot", "") == slot:
            return
        self.moves = {**self.moves, event_id: row}
        atomic(self.advisor.path / MOVES, self.moves)
        log(self.advisor.path / "events.jsonl", event="HuBot discard moved", discard=event_id, **row)

    # ---- HuBot's arms, called by scripts/robot_turn.py only. Never from a request of the page
    def arm_begin(self, kind, sequence, turn):
        with self.advisor.lock, self.lock:
            _, state = self.game()
            if self.arm:
                raise ValueError("HuBot's arms are already playing")
            if not state or state["sequence"] != sequence:
                raise ValueError("The game moved on. Look at the next action again")
            self.arm = dict(kind=kind, id=turn, sequence=sequence, face=None, how=None, landed=False)

    def arm_drew(self, turn, face, how):
        """The face of the drawn tile, from the turn's own vote or the operator. step() records it when all fits."""
        with self.advisor.lock, self.lock:
            if not self.arm or self.arm["id"] != turn:
                raise ValueError("This turn does not belong to the recorded hand")
            if face not in PUBLIC:
                raise ValueError(f"{face} is not a tile of the hand")
            self.arm = dict(self.arm, face=face, how=how)

    def arm_landed(self, turn, xy=None, face=None):
        """The turn's own camera check saw the discard on its cell. Only now may step() record it. xy, face: where the
        hand push laid a hand tile and its face, both from the wrist camera check (web_turn hand_landed). The overhead
        camera can not see that spot behind the rack, so step() records the discard there (laid_by_arm)."""
        with self.advisor.lock, self.lock:
            if self.arm and self.arm["id"] == turn:
                self.arm = dict(self.arm, landed=True, xy=None if xy is None else [float(v) for v in list(xy)[:2]],
                                laid=face)

    def laid_by_arm(self, records, state, table):
        """(cell, box) of the hand tile the arm's hand push just laid face up, or None. 2026-12-19 23:14: the push laid
        5z in front of H07, checked by the wrist camera, but the game asked a person to put it on DH01 (the overhead
        camera can not see behind the rack), and Next action then wanted it carried on to DH07. Operator: "this
        movement is not needed". The tile stays where it lies: the record names the nearest free cell of HuBot's and
        keeps the real spot, so Next action only moves it when it is in the next turn's way."""
        a = self.arm
        if not a or a["kind"] not in ("turn", "discard") or not a.get("landed") or not a.get("xy"):
            return None
        if state["phase"] != "awaiting_discard" or state["current_seat"] != 0:
            return None
        d = state["decision"]
        if d["action"] != "DISCARD" or a.get("laid") != d["tile"]:
            return None
        prior = self.prior(records, state)
        if any(t["tile"] == d["tile"] for k, t in table["tiles"].items() if k not in prior):
            return None             # the overhead camera sees it on a cell itself
        free = [k for k in HUBOT_CELLS[1:] if k not in prior and k not in table["tiles"] and k not in table["changing"]]
        if not free:
            return None
        k = min(free, key=lambda c: dist(self.reader.cells[c], a["xy"]))
        return k, dict(tile=d["tile"], slot=k, flat_xy_mm=list(a["xy"]), confidence=1.0, votes=0, by_arm=True)

    def arm_moved(self, turn, event_id, cell):
        with self.advisor.lock, self.lock:
            if not self.arm or self.arm["id"] != turn or self.arm["kind"] != "move":
                raise ValueError("This move does not belong to the recorded hand")
            self.put(event_id, cell, "HuBot's left arm")

    def arm_shown(self, turn, face, xy):
        """One of HuBot's claim tiles lies face up where the claim run's camera check saw it (next_action kind "claim")."""
        with self.advisor.lock, self.lock:
            if not self.arm or self.arm["id"] != turn or self.arm["kind"] != "claim":
                raise ValueError("This claim run does not belong to the recorded hand")
            self.shown.append(dict(face=face, xy=[float(v) for v in xy[:2]], seen=time.monotonic()))

    def hide_shown(self, table):
        """2026-12-19 operator: "during chi or pong or gang is it possible to push which tiles that is needed to be a
        group? and then human will help him put it on the inner hubot m side". HuBot's claim tiles the left arm pushed
        over lie face up in front of its hand, in its back discard row, but they are no discards. The table leaves them
        out until a person has taken them to the meld cells (see SHOWN_GONE_S): never only because no picture showed
        them for a while, since a person's hand over the row hides them too."""
        if not self.shown:
            return
        now = time.monotonic()
        for s in self.shown:
            if any(b.get("tile") == s["face"] and b.get("flat_xy_mm") and dist(b["flat_xy_mm"][:2], s["xy"]) <= SHOWN_MM
                   for b in table["last"].get("boxes") or ()):
                s["seen"] = now
        def gone(s):
            near = [k for k, c in self.reader.cells.items() if dist(c, s["xy"]) <= SHOWN_CELLS_MM]
            if all(k in table["empty"] for k in near):
                return now - s["seen"] > SHOWN_GONE_S
            return all(k in table["empty"] or k in table["hidden"] for k in near) and now - s["seen"] > SHOWN_HIDDEN_S
        if not (self.arm and self.arm["kind"] == "claim"):
            self.shown = [s for s in self.shown if not gone(s)]
        for s in self.shown:
            for k, t in list(table["tiles"].items()):
                if t["tile"] == s["face"] and dist(t["flat_xy_mm"][:2], s["xy"]) <= SHOWN_MM:
                    del table["tiles"][k]
            table["changing"] -= {k for k in table["changing"] if dist(self.reader.cells[k], s["xy"]) <= SHOWN_MM}

    def arm_end(self, turn):
        with self.advisor.lock, self.lock:
            if self.arm and self.arm["id"] == turn:
                self.arm = None

    def opening(self, table):
        if table["tiles"]:
            return check("Clear the discard cells before the hand starts: " + ", ".join(sorted(table["tiles"])))
        rack = table["rack"]
        if rack is None or sum(t is not None for t in rack) != 16 or any(t in ENGINE_FACES[34:] for t in rack):
            return wait("Set up HuBot's 16 tiles, flowers replaced")
        if table["flowers"] is None:
            return wait("Waiting for a clear view of HuBot's flower row")
        return ask("Ready. Who draws first?", start=dict(rack=[t for t in rack if t], flowers=table["flowers"]))

    def record(self, records, kind, seat, key, table, fields, plan):
        """One event in the advisor's record format."""
        n = len(records) + 1
        drawable = records[-1]["drawable"]
        if kind in ("DRAW_CONFIRMED", "REPLACEMENT_DRAW_CONFIRMED", "REPLACEMENT_TAKEN_CONFIRMED", "FLOWER_CONFIRMED"):
            if drawable <= 0:
                raise ValueError("No drawable tiles left. Review the end of the hand")
            drawable -= 1
        if kind == "KONG_CONFIRMED":
            if drawable < 2:
                raise ValueError("Need room for the Kong reserve and replacement")
            drawable -= 1
        fields = dict(fields)
        if fields.pop("own_draw", False):
            fields["source_event_id"] = records[-1]["event"]["event_id"]
        box, how = fields.pop("box", None), fields.pop("attribution", None)
        held = fields.pop("held", None)
        rec = dict(
            layout=self.advisor.layout, observation=key, drawable=drawable,
            confirmed_by="local operator" if plan.get("told") else "automatic turn flow",
            evidence_frames=[str(s) for s in table["stamps"]],
            event=dict(event_type=kind, seat=seat, event_id=f"table-{n}", sequence=n, **fields),
            flow_evidence=dict(text=plan["text"], basis=plan.get("basis"), wall=plan["wall"]),
        )
        if held:
            rec["held"] = held
        if box:
            rec["target"] = dict(box, seat=seat, id=f"table-{n}", attribution=how)
            rec["row_evidence"] = dict(slot=box["slot"], face=box["tile"], confidence=box["confidence"], votes=box["votes"],
                                       window=len(table["stamps"]))
        return rec

    def commit(self, records, state, table, plan):
        from scripts.turn_evidence import publish

        a = self.advisor
        steps = plan["steps"]
        last = int(records[-1]["observation"])
        fresh = [s for s in self.stamps if s > last and (a.path / "detections" / f"{s}.json").is_file()]
        robot = any(s == 0 and t in ("DRAW_CONFIRMED", "REPLACEMENT_DRAW_CONFIRMED", "FLOWER_CONFIRMED") for t, s, _ in steps)
        if robot:     # publish() compares the rack with that very scan: use one that shows the voted rack
            fresh = [s for s in fresh if s in table["stamps"] and self.shows(str(s), table, steps[0][0] == "FLOWER_CONFIRMED")]
        if len(fresh) < len(steps):
            return None       # events need their own frames, the next scans bring them
        keys = [str(s) for s in fresh[-len(steps):]]
        if clock() - int(table["stamps"][-1]) > FRESH_NS or (a.path / "finished.json").exists():
            raise ValueError("The picture is too old to record from")
        out = list(records)
        for (kind, seat, fields), key in zip(steps, keys):
            rec = self.record(out, kind, seat, key, table, fields, plan)
            if len(out) == len(records) and plan.get("late"):
                rec["wall_late"] = plan["late"]
                rec["drawable"] = max(0, rec["drawable"] - plan["late"])
            if robot:
                rec["rack"] = [t for t in table["rack"] if t]
                if table.get("covered"):
                    rec["rack_covered"] = covered_names(table)
                if kind == "FLOWER_CONFIRMED" and a.paper:
                    scan = a.scan(key)
                    rec.update(paper_reference=scan["paper_reference"], paper_registration=scan["paper_registration"],
                               paper_checks=[scan["paper_checks"]])
            now = replay(out)
            if now["phase"] == "awaiting_response" and kind != "DISCARD_CORRECTED":
                bind(now, out[-1]["drawable"], dict(discard=now["last_discard"]["event_id"], responses=plan["responses"]), rec)
            out.append(rec)
            replay(out)
        publish(a.path, out, paper=a.paper)
        ids = [r["event"]["event_id"] for r in out[len(records):]]
        calls = [dict(kind=e["event_type"].split("_")[0], seat=e["seat"], tile=e.get("tile_type") or plan.get("face"), tiles=list(e.get("meld_tiles") or ()), source=e.get("source_event_id"))
                 for e in (r["event"] for r in out[len(records):]) if e["event_type"] in CALLS]   # for the page's popup and sound
        self.saved.append(dict(text=plan["text"], ids=ids, calls=calls, by=out[-1]["confirmed_by"], basis=plan.get("basis"),
                               frames=[str(table["stamps"][0]), str(table["stamps"][-1])],
                               time=time.strftime("%H:%M:%S")))
        self.stats["recorded"] += len(ids)
        self.sync(out, replay(out))
        self.plan = wait("Recorded. " + plan["text"])
        return ids

    def shows(self, key, table, flower):
        scan = self.advisor.scan(key)
        if seen_rack(scan["rack"], covered_names(table)) != table["rack"]:
            return False
        try:
            return not flower or flowers(scan, self.advisor.layout) == table["flowers"]
        except ValueError:
            return False

    # ---- people side
    def command(self, body):
        """An answer from the page. It is stored with its discard and used as soon as the camera agrees."""
        with self.advisor.lock, self.lock:
            records, state = self.game()
            self.sync(records, state)
            kind = body.get("say")
            if kind == "start":
                return self.start(body)
            if kind == "next hand":
                return self.next_hand(state, body)
            if not state or body.get("sequence") != state["sequence"]:
                raise ValueError("The game moved on. Look at the new question")
            if kind == "undo":
                self.told = {}
            elif kind == "responses":
                w = window(state, records[-1]["drawable"])
                if not w or body.get("discard") != w["discard"]:
                    raise ValueError("That discard is no longer on offer")
                given = body.get("responses")
                if not isinstance(given, dict) or not given:
                    raise ValueError("No answer given")
                for k, v in given.items():
                    if k not in w["options"] or v not in w["options"][k]:
                        raise ValueError(f"{SEATS[int(k)] if k in ('0', '1', '2', '3') else k} can not answer {v}")
                tiles = body.get("tiles")
                if tiles is not None and (not isinstance(tiles, list) or classify_claim(w["tile"], tuple(tiles)) is None):
                    raise ValueError("Those tiles are not a group with the discard")
                told = dict(self.told.get("responses") or {}, **given)
                self.told = dict(self.told, responses=told)
                self.told.pop("tiles", None)
                if tiles is not None:
                    self.told["tiles"] = tiles
            elif kind == "owner":
                slot, seat = body.get("slot"), body.get("seat")
                if DISCARD_SEATS.get(slot, 0) is not None or type(seat) is not int or seat not in (1, 2, 3):
                    raise ValueError("Name the player for a shared cell")
                self.told = dict(self.told, owner={slot: seat})
            elif kind == "typed":
                slot, tile = body.get("slot"), body.get("tile")
                if slot not in self.reader.cells or tile not in PUBLIC or slot in self.prior(records, state):
                    raise ValueError("Type a tile for an empty discard cell, for example DR09 and 5p")
                self.told = dict(self.told, typed={**(self.told.get("typed") or {}), slot: tile})
            elif kind == "taken off":
                slot, b = body.get("slot"), self.prior(records, state).get(body.get("slot"))
                if not b or b["seat"] != 0 or not self.plan.get("off") or self.plan["off"]["slot"] != slot:
                    raise ValueError("Only HuBot's own old discard can be taken off the table")
                self.put(b["id"], None, "taken off the table by the operator")
            elif kind == "correct":
                return self.correct(records, state, body)
            elif kind == "wall":
                self.told = dict(self.told, wall=True)
                self.rebase = True
            elif kind == "self draw":
                if body.get("seat") != state["current_seat"] or state["phase"] not in (
                        "awaiting_draw", "awaiting_replacement_draw", "awaiting_discard"):
                    raise ValueError("Only the player whose turn it is can win with their own draw")
                if state["phase"] == "awaiting_discard" and not state["last_draw"]:
                    raise ValueError("This player claimed a tile and did not draw")
                if state["current_seat"] == 0:
                    if (state["decision"] or {}).get("action") != "HU":
                        raise ValueError("HuBot's hand is not complete")
                    return self.robot_win(records, state)
                self.told = dict(self.told, self_draw=state["current_seat"])
            elif kind == "checked":
                self.told = dict(self.told, checked=True)
            else:
                raise ValueError("Unknown answer")
            log(self.advisor.path / "events.jsonl", event="answer", sequence=state["sequence"], said=body)
            self.stats["answers"] += 1
            self.plan = wait("Answer noted. Checking the table")
            return dict(noted=kind)

    def correct(self, records, state, body):
        """The face of the tile on offer was read wrong. A new event says so, the old one stays in the history."""
        from scripts.turn_evidence import publish

        tile = body.get("tile")
        if state["phase"] != "awaiting_response" or state["current_seat"] == 0 or tile not in PUBLIC:
            raise ValueError("Only the face of a human tile on offer can be corrected")
        key = next((s for s in reversed(self.stamps) if s > int(records[-1]["observation"])), None)
        table = self.reader.read()
        if key is None or table is None or clock() - key > FRESH_NS:
            raise ValueError("Waiting for the camera")
        plan = dict(told=True, text=f"Corrected {state['last_discard']['tile_type']} to {tile}", wall={})
        rec = self.record(records, "DISCARD_CORRECTED", state["current_seat"], str(key), table,
                          dict(source_event_id=state["last_discard"]["event_id"], tile_type=tile), plan)
        publish(self.advisor.path, [*records, rec], paper=self.advisor.paper)
        self.stats["answers"] += 1
        self.sync([*records, rec], replay([*records, rec]))
        return dict(noted="corrected")

    def robot_win(self, records, state):
        from scripts.turn_evidence import publish

        key = next((s for s in reversed(self.stamps) if s > int(records[-1]["observation"])), None)
        table = self.reader.read()
        if key is None or table is None or table["rack"] is None or clock() - key > FRESH_NS \
                or Counter(state["robot_hand"]) - Counter(t for t in table["rack"] if t) \
                not in (Counter(), Counter([records[-1].get("held")])) \
                or Counter(t for t in table["rack"] if t) - Counter(state["robot_hand"]):
            self.told = {}
            raise ValueError("HuBot's rack must be in clear view to record its win")
        plan = dict(told=True, text="HuBot wins with its own draw", wall={})
        rec = self.record(records, "HU_CONFIRMED", 0, str(key), table, dict(source_event_id=state["last_draw"]["event_id"]), plan)
        publish(self.advisor.path, [*records, rec], paper=self.advisor.paper)
        # 2026-12-18: into the page's list too, as every other recorded call (it was missing, so HuBot's own draw win
        # never played its sound). Same source as the call derive() showed first: the page plays it once
        self.saved.append(dict(text=plan["text"], ids=[rec["event"]["event_id"]], by="local operator", basis=None,
                               calls=[dict(kind="HU", seat=0, tile=state["last_draw"].get("tile_type"), tiles=[],
                                           source=state["last_draw"]["event_id"])],
                               frames=[str(key), str(key)], time=time.strftime("%H:%M:%S")))
        self.stats["answers"] += 1
        return dict(noted="HuBot wins")

    def start(self, body):
        """Start of a hand. One unclear frame is no reason to refuse the press: it is tried for three seconds."""
        records, state = self.game()
        if state:
            raise ValueError("This recording already has a hand")
        dealer, drawable = body.get("dealer"), body.get("drawable")
        if type(dealer) is not int or dealer not in range(4) or type(drawable) is not int or not 1 <= drawable <= 64:
            raise ValueError("Check who draws first and the number of drawable tiles")
        if not self.plan.get("start"):
            raise ValueError("Not ready: " + self.plan["text"])
        if drawable > 64 - len(self.plan["start"]["flowers"]):
            raise ValueError("Subtract every opening replacement from the 64 drawable tiles")
        try:
            return self.begin(body)
        except ValueError:
            self.starting = body, clock() + 3_000_000_000
            return dict(noted="start")

    def next_hand(self, state, body):
        """Put the finished hand aside (nothing is deleted) and wait for a new start."""
        if not state or body.get("sequence") != state["sequence"]:
            raise ValueError("The game moved on. Look again")
        if self.arm:
            raise ValueError("HuBot's arms are still playing. End that turn first")
        if not self.plan.get("over") and body.get("unfinished") is not True:
            raise ValueError("This hand is not over")
        if body.get("unfinished") and not self.plan.get("over"):
            log(self.advisor.path / "events.jsonl", event="hand abandoned", sequence=state["sequence"])
        folder = self.advisor.path / "hands"
        folder.mkdir(exist_ok=True)
        n = len(list(folder.glob("hand_*.json"))) + 1
        (self.advisor.path / "turn.json").rename(folder / f"hand_{n:02}.json")
        if (self.advisor.path / MOVES).exists():
            (self.advisor.path / MOVES).rename(folder / f"moves_{n:02}.json")
        self.moves, self.following = {}, (None, 0)
        self.told, self.told_for, self.streak = {}, None, (None, 0)
        self.base, self.base_at, self.rebase, self.starting = {}, None, False, None
        self.saved.clear()
        self.plan = wait("Looking at the table")
        return dict(noted="next hand", kept=f"hands/hand_{n:02}.json")

    def begin(self, body):
        """16 tiles voted over the last scans, empty rows, the first player from the operator."""
        from scripts.turn_evidence import publish

        dealer, drawable = body["dealer"], body["drawable"]
        table = self.reader.read()
        ready = table and self.opening(table).get("start")
        if not ready or clock() - table["stamps"][-1] > FRESH_NS:
            raise ValueError("Not ready: " + (self.opening(table)["text"] if table else "waiting for the camera"))
        key = next((str(s) for s in reversed(table["stamps"]) if self.shows(str(s), table, True)), None)
        if key is None:
            raise ValueError("Waiting for a clear view of the rack and flower row")
        rec = dict(
            layout=self.advisor.layout, observation=key, confirmed_by="local operator", rack=ready["rack"], drawable=drawable,
            evidence_frames=[str(s) for s in table["stamps"]],
            event=dict(event_type="HAND_STARTED", seat=dealer, event_id="table-1", sequence=1, robot_seat=0,
                       robot_hand=ready["rack"], opening_flowers=ready["flowers"]),
            flow_evidence=dict(text="Hand started", basis="operator", wall={}),
        )
        if self.advisor.paper:
            scan = self.advisor.scan(key)
            rec.update(paper_reference=scan["paper_reference"], paper_registration=scan["paper_registration"],
                       paper_checks=[scan["paper_checks"]])
        publish(self.advisor.path, [rec], paper=self.advisor.paper)
        self.shown = []
        self.sync([rec], replay([rec]))
        self.stats["answers"] += 1
        return dict(noted="start")

    def table(self):
        """The confirmed game and the voted rack, for the lists on the page."""
        from scripts.table_advisor import draw_hint

        with self.lock:
            records, state = self.game()
            if not state:
                return {}
            seen = self.reader.read()
            return dict(
                observed=[t for t in (seen or {}).get("rack") or state["robot_hand"] if t],
                history=list(self.prior(records, state).values()), flowers=list(state["robot_flowers"]),
                draw_hint=draw_hint(records, state["phase"]), decision=state["decision"], phase=state["phase"],
                seat=state["current_seat"], ownership=[dict(slot=k, tile=b["tile"], seat=b["seat"], confirmed=True)
                                                       for k, b in sorted(self.prior(records, state).items())],
            )

    def view(self):
        """For the page and the twin. JSON only."""
        with self.lock:
            records, state = self.game()
            p = {k: v for k, v in self.plan.items() if k != "steps"}
            t = sorted(self.timing)
            return dict(
                p, **({"text": "Paused: " + self.problem} if self.problem and p.get("text") == "Waiting for the detector" else {}),
                problem=self.problem, sequence=state and state["sequence"], phase=state and state["phase"],
                seat=state and state["current_seat"],
                discard=state and state["phase"] == "awaiting_response" and state["last_discard"]["event_id"] or None,
                saved=list(self.saved), stats=dict(self.stats), thinking=thinking(state),
                step_ms=round(t[len(t) // 2], 1) if t else None,
            )


def referenced(path):
    """Frame ids the confirmed history needs. The recorder keeps these when it drops old frames."""
    files = [path / "turn.json", *(path / "hands").glob("hand_*.json")]
    return {k for f in files if f.exists() for k in re.findall(r"\b\d{9,25}\b", f.read_text())}


__all__ = ["Reader", "TurnFlow", "derive", "wall_reading", "referenced", "atomic"]
