"""Deterministic hand-shape decisions for the practice simulator."""

from collections import Counter
from collections.abc import Set
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from typing import Literal

from .game_state import EventType, GameSnapshot, Phase, classify_claim

FACES = tuple(
    f"{rank}{suit}" for suit in "mpsz" for rank in range(1, 8 if suit == "z" else 10)
)


@dataclass(frozen=True)
class ResponseDecision:
    """A proposed response to one opponent discard."""

    action: Literal["pass", "hu", "chi", "pong", "kong"]
    source_event_id: str
    meld_tiles: tuple[str, ...] = ()
    next_discard: str | None = None


def _counts(hand: tuple[str, ...]) -> tuple[int, ...]:
    counts = Counter(hand)
    return tuple(counts[tile] for tile in FACES)


@lru_cache(maxsize=100_000)
def _shanten(counts: tuple[int, ...], melds=0, pair=0, partials=0) -> int:
    """Minimum shanten over disjoint blocks for a five-meld, one-pair hand."""
    first = next((i for i, n in enumerate(counts) if n), None)
    if first is None:
        return 10 - 2 * melds - pair - min(partials, 5 - melds)

    def remove(*indices):
        remaining = list(counts)
        for index in indices:
            remaining[index] -= 1
        return tuple(remaining)

    best = _shanten(remove(first), melds, pair, partials)
    if counts[first] >= 2:
        rest = remove(first, first)
        if not pair:
            best = min(best, _shanten(rest, melds, 1, partials))
        if partials < 5:
            best = min(best, _shanten(rest, melds, pair, partials + 1))
    if melds < 5 and counts[first] >= 3:
        best = min(
            best, _shanten(remove(first, first, first), melds + 1, pair, partials)
        )
    if first < 27:
        rank = first % 9
        adjacent = rank < 8 and counts[first + 1]
        gap = rank < 7 and counts[first + 2]
        if adjacent and gap and melds < 5:
            rest = remove(first, first + 1, first + 2)
            best = min(best, _shanten(rest, melds + 1, pair, partials))
        if partials < 5:
            for offset, available in ((1, adjacent), (2, gap)):
                if available:
                    rest = remove(first, first + offset)
                    best = min(best, _shanten(rest, melds, pair, partials + 1))
    return best


def can_hu(state: GameSnapshot) -> bool:
    """Check the robot's standard hand shape on its draw or a rival discard."""
    hand = state.robot_hand
    if state.phase == Phase.AWAITING_RESPONSE:
        discard = state.last_discard
        if discard is None or discard.seat == state.robot_seat:
            return False
        hand = (*hand, discard.tile_type)
    elif (
        state.phase != Phase.AWAITING_DISCARD
        or state.current_seat != state.robot_seat
        or state.last_draw is None
    ):
        return False
    counts = _counts(hand)
    exposed = len(state.melds[state.robot_seat])
    return (
        sum(counts) == 17 - 3 * exposed
        and max(counts) <= 4
        and _shanten(counts, exposed) == -1
    )


def rank_discards(state: GameSnapshot, candidates: list[str]) -> list[dict]:
    """Prefer fewer steps to Hu, then more unseen tiles that improve the hand."""
    return _rank_discards(
        state.robot_hand,
        candidates,
        state.visible_tile_counts(),
        len(state.melds[state.robot_seat]),
    )


def _hand_score(counts, known, exposed):
    shanten = _shanten(counts, exposed)
    improving = 0
    for index, face in enumerate(FACES):
        available = 4 - known[face]
        if available > 0:
            after_draw = list(counts)
            after_draw[index] += 1
            if _shanten(tuple(after_draw), exposed) < shanten:
                improving += available
    return shanten, -improving


def _rank_discards(hand, candidates, known, exposed):
    scores = []
    for tile in sorted(set(candidates) & set(hand)):
        remaining = list(hand)
        remaining.remove(tile)
        shanten, negative_improving = _hand_score(_counts(remaining), known, exposed)
        scores.append(
            {"tile": tile, "shanten": shanten, "unseen_improving": -negative_improving}
        )
    return sorted(
        scores,
        key=lambda score: (
            score["shanten"],
            -score["unseen_improving"],
            score["tile"],
        ),
    )


def choose_response(
    state: GameSnapshot,
    *,
    replacement_available: bool = True,
    replacement_can_hu: bool = True,
    allow_hu: bool = True,
    scores: list | None = None,
    allowed_melds: Set[tuple[str, ...]] | None = None,
) -> ResponseDecision | None:
    """Prefer Hu, then a useful discard claim. Prefer passing on a tie."""
    discard = state.last_discard
    if (
        state.phase != Phase.AWAITING_RESPONSE
        or discard is None
        or discard.seat == state.robot_seat
    ):
        return None
    source = discard.event_id
    if allow_hu and can_hu(state):
        return ResponseDecision("hu", source)

    best = ResponseDecision("pass", source)
    exposed = len(state.melds[state.robot_seat])
    if exposed == 5:
        return best
    hand = Counter(state.robot_hand)
    known = state.visible_tile_counts()
    best_score = _hand_score(_counts(state.robot_hand), known, exposed)
    if scores is not None:
        scores.append(
            dict(action="pass", shanten=best_score[0], unseen_improving=-best_score[1])
        )
    face = discard.tile_type

    groups = [(face,) * 3]
    if replacement_available:
        groups.append((face,) * 4)
    if (discard.seat + 1) % 4 == state.robot_seat and face[1] != "z":
        rank = int(face[0])
        for start in range(max(1, rank - 2), min(rank, 7) + 1):
            groups.append(tuple(f"{n}{face[1]}" for n in range(start, start + 3)))

    for tiles in groups:
        if allowed_melds is not None and tiles not in allowed_melds:
            continue
        contributed = Counter(tiles)
        contributed[face] -= 1
        if not contributed <= hand:
            continue
        remaining = tuple((hand - contributed).elements())
        kind = classify_claim(face, tiles)
        if kind == EventType.KONG_CONFIRMED:
            score = _replacement_score(
                remaining, known, exposed + 1, can_win=replacement_can_hu
            )
            decision = ResponseDecision("kong", source, tiles)
        else:
            ranked = _rank_discards(remaining, remaining, known, exposed + 1)[0]
            score = (ranked["shanten"], -ranked["unseen_improving"])
            action = "chi" if kind == EventType.CHI_CONFIRMED else "pong"
            decision = ResponseDecision(action, source, tiles, ranked["tile"])
        if scores is not None and score is not None:
            scores.append(
                dict(
                    action=decision.action,
                    meld_tiles=list(tiles),
                    shanten=float(score[0]),
                    unseen_improving=float(-score[1]),
                )
            )
        if score is not None and score < best_score:
            best_score, best = score, decision
    return best


def _replacement_score(hand, known, exposed, *, can_win):
    """Average the post-draw hand value over unseen regular tile copies."""
    total = shanten_sum = improving_sum = 0
    for face in FACES:
        available = 4 - known[face]
        if available <= 0:
            continue
        with_draw = (*hand, face)
        if can_win and _shanten(_counts(with_draw), exposed) == -1:
            shanten, improving = -1, 0
        else:
            ranked = _rank_discards(
                with_draw, with_draw, known + Counter({face: 1}), exposed
            )[0]
            shanten, improving = ranked["shanten"], ranked["unseen_improving"]
        total += available
        shanten_sum += available * shanten
        improving_sum += available * improving
    if total:
        return Fraction(shanten_sum, total), Fraction(-improving_sum, total)
    return None
