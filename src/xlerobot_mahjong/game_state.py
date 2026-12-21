"""Replay confirmed turns and discard claims without camera or robot dependencies."""

import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, replace
from enum import StrEnum


class EventType(StrEnum):
    HAND_STARTED = "HAND_STARTED"
    FLOWER_CONFIRMED = "FLOWER_CONFIRMED"
    DRAW_CONFIRMED = "DRAW_CONFIRMED"
    DISCARD_CONFIRMED = "DISCARD_CONFIRMED"
    NO_CLAIM_CONFIRMED = "NO_CLAIM_CONFIRMED"
    HU_CONFIRMED = "HU_CONFIRMED"
    CHI_CONFIRMED = "CHI_CONFIRMED"
    PONG_CONFIRMED = "PONG_CONFIRMED"
    KONG_CONFIRMED = "KONG_CONFIRMED"
    REPLACEMENT_DRAW_CONFIRMED = "REPLACEMENT_DRAW_CONFIRMED"
    # 2026-12-16: a human took one more tile from the wall tail during their own turn. The camera sees the tile
    # leave, not why (an exposed flower or a Kong from the hand), so neither a face nor a meld is recorded.
    REPLACEMENT_TAKEN_CONFIRMED = "REPLACEMENT_TAKEN_CONFIRMED"
    # The operator corrects the face of a human's tile while it is still on offer. The wrong event stays in the history.
    DISCARD_CORRECTED = "DISCARD_CORRECTED"


CLAIM_TYPES = (
    EventType.CHI_CONFIRMED,
    EventType.PONG_CONFIRMED,
    EventType.KONG_CONFIRMED,
)


class Phase(StrEnum):
    AWAITING_DRAW = "awaiting_draw"
    AWAITING_REPLACEMENT_DRAW = "awaiting_replacement_draw"
    AWAITING_DISCARD = "awaiting_discard"
    AWAITING_RESPONSE = "awaiting_response"
    ENDED = "ended"


@dataclass(frozen=True)
class GameEvent:
    """One confirmed event. On HAND_STARTED, seat is the next seat to draw."""

    event_id: str
    sequence: int
    event_type: EventType
    seat: int
    tile_type: str | None = None
    robot_seat: int | None = None
    robot_hand: tuple[str, ...] = ()
    source_event_id: str | None = None
    meld_tiles: tuple[str, ...] = ()
    opening_flowers: tuple[str, ...] = ()


@dataclass(frozen=True)
class GameSnapshot:
    robot_seat: int
    robot_hand: tuple[str, ...]
    current_seat: int
    phase: Phase = Phase.AWAITING_DRAW
    discards: tuple[tuple[GameEvent, ...], ...] = ((), (), (), ())
    last_discard: GameEvent | None = None
    sequence: int = 1
    last_draw: GameEvent | None = None
    win: GameEvent | None = None
    melds: tuple[tuple[GameEvent, ...], ...] = ((), (), (), ())

    robot_flowers: tuple[str, ...] = ()

    def visible_tile_counts(self) -> Counter[str]:
        known = Counter(self.robot_hand)
        known.update(event.tile_type for pile in self.discards for event in pile)
        known.update(
            face for pile in self.melds for event in pile for face in event.meld_tiles
        )
        return known


def _check_seat(seat: int | None) -> None:
    if type(seat) is not int or not 0 <= seat < 4:
        raise ValueError("Seat must be an integer from 0 to 3")


def _require_face(face: str | None) -> str:
    if not isinstance(face, str) or not re.fullmatch(r"[1-9][mps]|[1-7]z", face):
        raise ValueError("Expected a regular tile face, such as 5p or 1z")
    return face


def classify_claim(discard: str, tiles: tuple[str, ...]) -> EventType | None:
    """Identify the shape of a group containing the pending discard."""
    faces = tuple(_require_face(face) for face in tiles)
    if discard not in faces:
        return None
    if all(face == discard for face in faces):
        return {3: EventType.PONG_CONFIRMED, 4: EventType.KONG_CONFIRMED}.get(
            len(faces)
        )
    if (
        len(faces) == 3
        and discard[1] in "mps"
        and all(face[1] == discard[1] for face in faces)
    ):
        ranks = sorted(int(face[0]) for face in faces)
        if ranks == list(range(ranks[0], ranks[0] + 3)):
            return EventType.CHI_CONFIRMED
    return None


class GameStateTracker:
    """Track one hand segment, including claims that change the turn order."""

    def __init__(self) -> None:
        self._events: dict[str, GameEvent] = {}
        self._snapshot: GameSnapshot | None = None

    def snapshot(self) -> GameSnapshot:
        if self._snapshot is None:
            raise ValueError("The hand has not started")
        return self._snapshot

    def event_history(self) -> tuple[GameEvent, ...]:
        return tuple(self._events.values())

    @classmethod
    def replay(cls, events: Iterable[GameEvent]) -> "GameStateTracker":
        """Reconstruct state from the start event and confirmed events in order."""
        tracker = cls()
        for event in events:
            tracker.apply_event(event)
        return tracker

    def apply_event(self, event: GameEvent) -> bool:
        """Apply a confirmation atomically. Return False for an identical retry."""
        if not isinstance(event.event_id, str) or not event.event_id.strip():
            raise ValueError("A nonempty event ID is required")
        if type(event.sequence) is not int or event.sequence < 1:
            raise ValueError("Sequence must be a positive integer")
        _check_seat(event.seat)
        if not isinstance(event.robot_hand, tuple):
            raise ValueError("The opening hand must be a tuple of tile faces")
        if not isinstance(event.meld_tiles, tuple):
            raise ValueError("Meld tiles must be a tuple of tile faces")
        if event.meld_tiles and event.event_type not in CLAIM_TYPES:
            raise ValueError("Meld tiles belong on a discard claim")

        previous = self._events.get(event.event_id)
        if previous is not None:
            if previous != event:
                raise ValueError(f"Conflicting confirmation ID: {event.event_id}")
            return False
        expected_sequence = len(self._events) + 1
        if event.sequence != expected_sequence:
            raise ValueError(
                f"Expected sequence {expected_sequence}, got {event.sequence}"
            )

        if self._snapshot is None:
            updated = self._start(event)
        else:
            updated = self._advance(self._snapshot, event)

        if any(count > 4 for count in updated.visible_tile_counts().values()):
            raise ValueError("More than four known copies of a regular tile")

        self._events[event.event_id] = event
        self._snapshot = updated
        return True

    @staticmethod
    def _start(event: GameEvent) -> GameSnapshot:
        if event.event_type != EventType.HAND_STARTED:
            raise ValueError("First event must be HAND_STARTED")
        if event.robot_seat is None:
            raise ValueError("HAND_STARTED requires the robot seat")
        _check_seat(event.robot_seat)
        if event.tile_type is not None or len(event.robot_hand) != 16:
            raise ValueError("HAND_STARTED requires a known 16-tile robot hand")
        if event.source_event_id is not None:
            raise ValueError("HAND_STARTED has no source event")
        for face in event.robot_hand:
            _require_face(face)
        flowers = event.opening_flowers
        if (
            not isinstance(flowers, tuple)
            or any(
                not isinstance(t, str) or not re.fullmatch(r"[1-8]f", t)
                for t in flowers
            )
            or len(set(flowers)) != len(flowers)
        ):
            raise ValueError("Invalid opening flowers")
        return GameSnapshot(
            event.robot_seat, event.robot_hand, event.seat, robot_flowers=flowers
        )

    @staticmethod
    def _advance(state: GameSnapshot, event: GameEvent) -> GameSnapshot:
        if event.robot_seat is not None or event.robot_hand or event.opening_flowers:
            raise ValueError("Opening hand and robot seat belong on HAND_STARTED")
        if state.phase == Phase.ENDED:
            raise ValueError("The hand has ended")
        if (
            state.phase == Phase.AWAITING_RESPONSE
            or event.event_type == EventType.HU_CONFIRMED
        ):
            return GameStateTracker._resolve(state, event)
        if event.source_event_id is not None:
            raise ValueError("Only a response or Hu confirmation has a source event")

        if event.event_type == EventType.FLOWER_CONFIRMED:
            face = event.tile_type
            if (
                event.seat != state.current_seat
                or event.seat != state.robot_seat
                or state.phase
                not in (Phase.AWAITING_DRAW, Phase.AWAITING_REPLACEMENT_DRAW)
                or not isinstance(face, str)
                or not re.fullmatch(r"[1-8]f", face)
                or face in state.robot_flowers
            ):
                raise ValueError("Invalid or repeated HuBot flower")
            return replace(
                state,
                robot_flowers=(*state.robot_flowers, face),
                phase=Phase.AWAITING_REPLACEMENT_DRAW,
                last_draw=None,
                sequence=event.sequence,
            )

        if event.event_type == EventType.REPLACEMENT_TAKEN_CONFIRMED:
            if (
                event.seat != state.current_seat
                or event.seat == state.robot_seat
                or state.phase != Phase.AWAITING_DISCARD
                or event.tile_type is not None
            ):
                raise ValueError("Only a human about to discard can take a replacement")
            return replace(state, last_draw=event, sequence=event.sequence)

        expected = {
            Phase.AWAITING_DRAW: EventType.DRAW_CONFIRMED,
            Phase.AWAITING_REPLACEMENT_DRAW: EventType.REPLACEMENT_DRAW_CONFIRMED,
            Phase.AWAITING_DISCARD: EventType.DISCARD_CONFIRMED,
        }[state.phase]
        if event.event_type != expected or event.seat != state.current_seat:
            raise ValueError(f"Expected {expected} from seat {state.current_seat}")
        is_robot = event.seat == state.robot_seat
        hand = state.robot_hand

        if expected != EventType.DISCARD_CONFIRMED:
            if is_robot:
                hand = (*hand, _require_face(event.tile_type))
            elif event.tile_type is not None:
                raise ValueError("Human draws must have an unknown face")
            return replace(
                state,
                robot_hand=hand,
                phase=Phase.AWAITING_DISCARD,
                last_draw=event,
                sequence=event.sequence,
            )

        face = _require_face(event.tile_type)
        if is_robot:
            if face not in hand:
                raise ValueError("Confirmed discard is absent from the robot hand")
            index = hand.index(face)
            hand = hand[:index] + hand[index + 1 :]
        discards = list(state.discards)
        discards[event.seat] += (event,)
        return replace(
            state,
            robot_hand=hand,
            phase=Phase.AWAITING_RESPONSE,
            discards=tuple(discards),
            last_discard=event,
            last_draw=None,
            sequence=event.sequence,
        )

    @staticmethod
    def _resolve(state: GameSnapshot, event: GameEvent) -> GameSnapshot:
        if state.phase == Phase.AWAITING_RESPONSE:
            source = state.last_discard
            if event.event_type == EventType.DISCARD_CORRECTED:
                if event.seat != state.current_seat or event.seat == state.robot_seat:
                    raise ValueError("Only a human discard on offer can be corrected")
                if event.source_event_id != source.event_id:
                    raise ValueError("The correction must reference the tile on offer")
                fixed = replace(source, tile_type=_require_face(event.tile_type))
                discards = list(state.discards)
                discards[event.seat] = (*discards[event.seat][:-1], fixed)
                return replace(state, discards=tuple(discards), last_discard=fixed, sequence=event.sequence)
            if event.event_type == EventType.NO_CLAIM_CONFIRMED:
                if event.seat != state.current_seat:
                    raise ValueError(
                        "No-claim confirmation must identify the discarding seat"
                    )
                GameStateTracker._check_source(event, source)
                return replace(
                    state,
                    current_seat=(event.seat + 1) % 4,
                    phase=Phase.AWAITING_DRAW,
                    sequence=event.sequence,
                )
            if event.event_type in CLAIM_TYPES:
                GameStateTracker._check_source(event, source)
                return GameStateTracker._claim(state, event, source)
            if event.event_type != EventType.HU_CONFIRMED:
                raise ValueError("Resolve the discard response before the next turn")
            if event.seat == state.current_seat:
                raise ValueError("A seat cannot claim Hu on its own discard")
        elif state.phase == Phase.AWAITING_DISCARD:
            source = state.last_draw
            if event.seat != state.current_seat:
                raise ValueError("Only the drawing seat can confirm self-draw Hu")
        else:
            raise ValueError("Hu requires a confirmed draw or a pending discard")

        GameStateTracker._check_source(event, source)
        return replace(state, phase=Phase.ENDED, win=event, sequence=event.sequence)

    @staticmethod
    def _claim(
        state: GameSnapshot, event: GameEvent, discard: GameEvent
    ) -> GameSnapshot:
        seat = event.seat
        if seat == discard.seat:
            raise ValueError("A seat cannot claim its own discard")
        if (
            event.event_type == EventType.CHI_CONFIRMED
            and seat != (discard.seat + 1) % 4
        ):
            raise ValueError("Only the next seat can claim Chi")
        if len(state.melds[seat]) >= 5:
            raise ValueError("A seat cannot have more than five melds")
        if classify_claim(discard.tile_type, event.meld_tiles) != event.event_type:
            raise ValueError("Exposed tiles do not form the declared claim")

        hand = list(state.robot_hand)
        if seat == state.robot_seat:
            contributed = list(event.meld_tiles)
            contributed.remove(discard.tile_type)
            for face in contributed:
                if face not in hand:
                    raise ValueError("Claim uses a tile absent from the robot hand")
                hand.remove(face)

        discards = list(state.discards)
        discards[discard.seat] = discards[discard.seat][:-1]
        melds = list(state.melds)
        melds[seat] += (event,)
        return replace(
            state,
            current_seat=seat,
            phase=(
                Phase.AWAITING_REPLACEMENT_DRAW
                if event.event_type == EventType.KONG_CONFIRMED
                else Phase.AWAITING_DISCARD
            ),
            robot_hand=tuple(hand),
            discards=tuple(discards),
            melds=tuple(melds),
            sequence=event.sequence,
        )

    @staticmethod
    def _check_source(event: GameEvent, source: GameEvent | None) -> None:
        if source is None or event.source_event_id != source.event_id:
            raise ValueError(
                "Confirmation must reference the current draw or discard event"
            )
        if event.tile_type is not None:
            raise ValueError("Use the tile face on the referenced event")
