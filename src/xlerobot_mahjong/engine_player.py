"""Map the pinned Taiwanese rules engine to HuBot's public-information strategy."""

from engine.actions import ActionType
from engine.hand import MeldType

from .game_state import EventType, GameEvent, GameSnapshot, Phase
from .practice_strategy import choose_response, rank_discards

ENGINE_FACES = tuple(
    [f"{r}{s}" for s in "msp" for r in range(1, 10)]
    + ["1z", "2z", "3z", "4z", "7z", "6z", "5z"]
    + [f"{r}f" for r in range(1, 9)]
)


def _public_snapshot(state, phase, player):
    """Give the strategy its own hand and the visible table only."""
    discards = tuple(
        tuple(
            GameEvent(
                f"river-{seat}-{index}",
                1,
                EventType.DISCARD_CONFIRMED,
                seat,
                ENGINE_FACES[tile],
            )
            for index, tile in enumerate(pile)
        )
        for seat, pile in enumerate(state.discards)
    )
    melds = tuple(
        tuple(
            GameEvent(
                f"meld-{seat}-{index}",
                1,
                {
                    MeldType.CHI: EventType.CHI_CONFIRMED,
                    MeldType.PON: EventType.PONG_CONFIRMED,
                }.get(meld.type, EventType.KONG_CONFIRMED),
                seat,
                meld_tiles=tuple(ENGINE_FACES[tile] for tile in meld.tiles),
            )
            for index, meld in enumerate(pile)
            if seat == player or meld.is_exposed
        )
        for seat, pile in enumerate(state.melds)
    )
    source = None
    if phase == Phase.AWAITING_RESPONSE and state.last_discard is not None:
        source_seat, _ = state.last_discard
        if discards[source_seat]:
            source = discards[source_seat][-1]
    return GameSnapshot(
        player,
        tuple(ENGINE_FACES[tile] for tile in state.hands[player]),
        state.turn,
        phase=phase,
        discards=discards,
        last_discard=source,
        melds=melds,
    )


def robot_action(state, choices, player=0, *, report=None):
    def select(action, reason, ranking=()):
        if report is not None:
            report.update(
                action=action.type.value,
                tile=ENGINE_FACES[action.tile] if action.tile is not None else None,
                rule=reason,
                ranking=list(ranking),
            )
        return action

    for action in choices:
        if action.type == ActionType.HU:
            return select(action, "The referee offers a legal win.")
    discards = {
        ENGINE_FACES[action.tile]: action
        for action in choices
        if action.type == ActionType.DISCARD
    }
    if discards:
        kong = next((a for a in choices if a.type == ActionType.KONG), None)
        if kong is not None:
            return select(
                kong, "The policy gives a legal Kang priority over discarding."
            )
        ranking = rank_discards(
            _public_snapshot(state, Phase.AWAITING_DISCARD, player), list(discards)
        )
        return select(
            discards[ranking[0]["tile"]],
            "Discards are ranked by lowest shanten, then most unseen improving tiles, then tile code.",
            ranking,
        )

    passing = next(action for action in choices if action.type == ActionType.PASS)
    snapshot = _public_snapshot(state, Phase.AWAITING_RESPONSE, player)
    if snapshot.last_discard is None:
        return select(passing, "There is no discard to claim.")
    _, face = state.last_discard
    chi_offsets = {
        ActionType.CHI_LOW: (-2, -1),
        ActionType.CHI_MID: (-1, 1),
        ActionType.CHI_HIGH: (1, 2),
    }
    meld_actions = {}
    for action in choices:
        if action.type in chi_offsets:
            numbers = sorted(
                [face, *(face + offset for offset in chi_offsets[action.type])]
            )
        elif action.type in (ActionType.PON, ActionType.KONG):
            numbers = [face] * (3 if action.type == ActionType.PON else 4)
        else:
            continue
        meld_actions[tuple(ENGINE_FACES[number] for number in numbers)] = action
    if not meld_actions:
        return select(passing, "No legal meld is available.")
    decision = choose_response(
        snapshot,
        allowed_melds=meld_actions.keys(),
        scores=report.setdefault("response_scores", []) if report is not None else None,
        replacement_can_hu=False,
        allow_hu=False,
    )
    chosen = meld_actions.get(decision.meld_tiles, passing)
    if report is not None:
        report["selected_meld"] = list(decision.meld_tiles)
    return select(
        chosen,
        "The claim scored better than passing."
        if chosen != passing
        else "No legal claim scored better than passing.",
    )
