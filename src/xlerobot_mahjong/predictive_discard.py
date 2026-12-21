"""What to discard for every tile HuBot could draw, and the final choice once the draw is read.

Built on the project's own solver (practice_strategy) and the confirmed game (GameSnapshot) only. Nothing here moves an
arm. Three questions are kept apart:

    legal      what the rules allow now (hu, concealed or added kong, any discard)
    preferred  the discard with the fewest tiles to go, then the most unseen improving tiles, then the safest
    possible   which physical copy an arm can actually take (choose_physical)

A draw is weighted by the copies HuBot has not seen. The wall and the other hands can not be told apart from HuBot's
seat, so that is the estimate the public game state supports. Opponents' hidden tiles are never guessed.
"""

from collections import Counter
from dataclasses import dataclass

from .game_state import GameSnapshot, Phase
from .practice_strategy import FACES, _counts, _hand_score, _shanten, can_hu

FLOWERS = tuple(f"{n}f" for n in range(1, 9))


@dataclass(frozen=True)
class Discard:
    tile: str
    shanten: int            # tiles still to be exchanged before the hand is waiting (0: waiting)
    ukeire: int             # unseen copies that would lower shanten
    seen_by_table: int      # copies visible in discards and melds (safer when higher, ties only)
    waits: tuple = ()       # ((face, unseen copies), ...) when the hand is waiting


def unseen(state: GameSnapshot, extra=()) -> Counter:
    """Copies of each regular face HuBot has not seen."""
    known = state.visible_tile_counts() + Counter(extra)
    return Counter({face: max(0, 4 - known[face]) for face in FACES})


def draw_distribution(state: GameSnapshot) -> dict:
    """{face or 'flower': probability} of the next tile. Flowers others have revealed are not tracked by the game
    record, so only HuBot's own are removed: the flower share is an upper bound."""
    left = unseen(state)
    weights = {face: n for face, n in left.items() if n}
    flowers = len(FLOWERS) - len(state.robot_flowers)
    if flowers:
        weights["flower"] = flowers
    total = sum(weights.values())
    return {k: n / total for k, n in weights.items()}


def _waits(counts, exposed, left):
    out = []
    for i, face in enumerate(FACES):
        if left[face] > 0:
            with_it = list(counts)
            with_it[i] += 1
            if _shanten(tuple(with_it), exposed) == -1:
                out.append((face, left[face]))
    return tuple(out)


def rank(hand, known: Counter, exposed: int = 0, public: Counter = None) -> list:
    """All discards of a hand (17 - 3 * melds tiles), best first. known: every copy HuBot can see, its own included."""
    public = Counter() if public is None else public
    rows = []
    for tile in sorted(set(hand)):
        rest = list(hand)
        rest.remove(tile)
        counts = _counts(tuple(rest))
        shanten, negative = _hand_score(counts, known, exposed)
        waits = ()
        if shanten == 0:
            waits = _waits(counts, exposed, {f: 4 - known[f] for f in FACES})
        rows.append(Discard(tile, shanten, -negative, public[tile], waits))
    # seen_by_table only breaks ties between hands of equal speed, it never costs speed
    return sorted(rows, key=lambda d: (d.shanten, -d.ukeire, -d.seen_by_table, d.tile))


def _prefer(ranked, drawn):
    """The drawn tile goes first when it is exactly as good as the best: no hand tile has to move."""
    top = ranked[0]
    for d in ranked:
        if d.tile == drawn and (d.shanten, d.ukeire, d.seen_by_table) == (top.shanten, top.ukeire, top.seen_by_table):
            return [d, *(x for x in ranked if x is not d)]
    return ranked


def _public(state: GameSnapshot) -> Counter:
    return state.visible_tile_counts() - Counter(state.robot_hand)


def predict(state: GameSnapshot) -> dict:
    """Before HuBot draws: the best discard for every possible tile, and how likely each tile is to leave."""
    if state.phase not in (Phase.AWAITING_DRAW, Phase.AWAITING_REPLACEMENT_DRAW):
        raise ValueError("Predict before HuBot's draw")
    hand, exposed = state.robot_hand, len(state.melds[state.robot_seat])
    known, public = state.visible_tile_counts(), _public(state)
    shanten_now, negative = _hand_score(_counts(hand), known, exposed)
    by_draw, likely, expected, p_win, p_better = {}, Counter(), 0.0, 0.0, 0.0
    for face, p in draw_distribution(state).items():
        if face == "flower":            # set aside and drawn again: the hand does not change
            expected += p * shanten_now
            continue
        full = (*hand, face)
        if _shanten(_counts(full), exposed) == -1:
            by_draw[face] = dict(action="hu", p=p)
            p_win += p
            expected += p * -1
            continue
        best = _prefer(rank(full, known + Counter({face: 1}), exposed, public), face)[0]
        by_draw[face] = dict(action="discard", tile=best.tile, shanten=best.shanten, ukeire=best.ukeire, p=p)
        likely[best.tile] += p
        expected += p * best.shanten
        p_better += p * (best.shanten < shanten_now)
    return dict(shanten_now=shanten_now, ukeire_now=-negative, p_win_on_draw=p_win,
                p_shanten_improves=p_better + p_win, expected_shanten_after=expected, by_draw=by_draw,
                likely_discards=likely.most_common())


def decide(state: GameSnapshot) -> dict:
    """After the drawn tile has been read and confirmed: hu first, then the ranked discards."""
    if state.phase != Phase.AWAITING_DISCARD or state.current_seat != state.robot_seat:
        raise ValueError("HuBot is not to discard")
    hand, exposed = state.robot_hand, len(state.melds[state.robot_seat])
    drawn = None if state.last_draw is None else state.last_draw.tile_type
    kongs = [face for face, n in Counter(hand).items() if n == 4]
    kongs += [e.meld_tiles[0] for e in state.melds[state.robot_seat]
              if len(e.meld_tiles) == 3 and len(set(e.meld_tiles)) == 1 and e.meld_tiles[0] in hand]
    legal = dict(hu=can_hu(state), kong=sorted(set(kongs)))
    if legal["hu"]:
        return dict(action="hu", legal=legal, drawn=drawn, ranked=[])
    ranked = _prefer(rank(hand, state.visible_tile_counts(), exposed, _public(state)), drawn)
    return dict(action="discard", tile=ranked[0].tile, legal=legal, drawn=drawn, ranked=ranked)


def choose_physical(decision: dict, hand_map: dict, drawn_face: str, reachable) -> dict:
    """Which physical tile carries out the decision.

    hand_map: {slot: face} of the standing hand. drawn_face: the tile on the flip spot. reachable(slot) -> arm name or
    None. The drawn tile is used when it has the chosen face (no hand tile is touched). Otherwise any reachable copy of
    the SAME face will do. Another face is never substituted: it is offered as a fallback with its cost, and needs the
    operator's yes."""
    if decision["action"] != "discard":
        raise ValueError("Nothing to discard")
    tile = decision["tile"]
    if drawn_face == tile:
        return dict(ok=True, source="drawn", slot=None, tile=tile)
    # reachable.rank(slot), when given: lower first among copies of the same face (2026-12-18: an arm that only does
    # some cells takes a copy there rather than the lowest numbered one)
    order = lambda s: (getattr(reachable, "rank", lambda _: 0)(s), s)
    for slot, face in sorted(hand_map.items(), key=lambda kv: order(kv[0])):
        if face == tile and reachable(slot):
            return dict(ok=True, source="hand", slot=slot, arm=reachable(slot), tile=tile)
    best = decision["ranked"][0]
    for d in decision["ranked"][1:]:
        slots = [s for s, f in sorted(hand_map.items()) if f == d.tile and reachable(s)]
        if d.tile == drawn_face or slots:
            fallback = dict(source="drawn" if d.tile == drawn_face else "hand",
                            slot=None if d.tile == drawn_face else slots[0], tile=d.tile,
                            cost=dict(shanten=d.shanten - best.shanten, ukeire=best.ukeire - d.ukeire))
            return dict(ok=False, tile=tile, reason=f"no arm can take {tile}", fallback=fallback,
                        needs_operator_approval=True)
    return dict(ok=False, tile=tile, reason=f"no arm can take {tile} and there is no other choice", fallback=None,
                needs_operator_approval=True)
