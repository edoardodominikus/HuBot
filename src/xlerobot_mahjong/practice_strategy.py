"""Deterministic hand-shape decisions for the closed-hand practice simulator."""

from collections import Counter
from functools import lru_cache

from .game_state import GameSnapshot, Phase

FACES = tuple(
    f"{rank}{suit}" for suit in "mpsz" for rank in range(1, 8 if suit == "z" else 10)
)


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
    """Check the robot's standard closed-hand shape on its draw or a rival discard."""
    hand = state.robot_hand
    if state.phase == Phase.AWAITING_RESPONSE:
        discard = state.last_discard
        if discard is None or discard.seat == state.robot_seat:
            return False
        hand = (*hand, discard.tile_type)
    elif (
        state.phase != Phase.AWAITING_DISCARD or state.current_seat != state.robot_seat
    ):
        return False
    counts = _counts(hand)
    return sum(counts) == 17 and max(counts) <= 4 and _shanten(counts) == -1


def rank_discards(state: GameSnapshot, candidates: list[str]) -> list[dict]:
    """Prefer fewer steps to Hu, then more unseen tiles that improve the hand."""
    known = Counter(state.robot_hand)
    known.update(event.tile_type for pile in state.discards for event in pile)
    scores = []
    for tile in sorted(set(candidates) & set(state.robot_hand)):
        hand = list(state.robot_hand)
        hand.remove(tile)
        counts = _counts(tuple(hand))
        shanten = _shanten(counts)
        improving = 0
        for index, face in enumerate(FACES):
            available = 4 - known[face]
            if available > 0:
                after_draw = list(counts)
                after_draw[index] += 1
                if _shanten(tuple(after_draw)) < shanten:
                    improving += available
        scores.append({"tile": tile, "shanten": shanten, "unseen_improving": improving})
    return sorted(
        scores,
        key=lambda score: (
            score["shanten"],
            -score["unseen_improving"],
            score["tile"],
        ),
    )
