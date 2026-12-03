"""Turn stable public tile detections into a candidate discard claim."""

import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from math import isfinite
from typing import TYPE_CHECKING

from .game_state import EventType, GameEvent, GameSnapshot, Phase, classify_claim

if TYPE_CHECKING:
    from .yolo import Detection


@dataclass(frozen=True)
class TableZone:
    """A seat's discard or meld area in pixels of the fixed overhead image."""

    seat: int
    kind: str
    box: tuple[float, float, float, float]

    def __post_init__(self) -> None:
        if type(self.seat) is not int or not 0 <= self.seat < 4:
            raise ValueError("A zone seat must be an integer from 0 to 3")
        if self.kind not in ("discard", "meld"):
            raise ValueError("Zone kind must be discard or meld")
        if len(self.box) != 4 or not all(isfinite(value) for value in self.box):
            raise ValueError("A zone requires four finite pixel coordinates")
        left, top, right, bottom = self.box
        if not (0 <= left < right and 0 <= top < bottom):
            raise ValueError("A zone needs nonnegative pixels and positive area")

    def contains(self, x: float, y: float) -> bool:
        left, top, right, bottom = self.box
        return left <= x < right and top <= y < bottom


class ClaimObserver:
    """Propose a claim after observing the discard and a stable table change."""

    def __init__(self, zones: Iterable[TableZone], stable_frames: int = 3):
        if type(stable_frames) is not int or stable_frames < 2:
            raise ValueError("At least two consecutive frames are required")
        self.zones = tuple(zones)
        if {(zone.seat, zone.kind) for zone in self.zones} != {
            (seat, kind) for seat in range(4) for kind in ("discard", "meld")
        }:
            raise ValueError(
                "Configure valid discard and meld areas for all four seats"
            )
        self.stable_frames = stable_frames
        self._discard: GameEvent | None = None
        self._baseline_frames = 0
        self._candidate: GameEvent | None = None
        self._candidate_frames = 0

    def observe(
        self,
        state: GameSnapshot,
        detections: Iterable["Detection"],
        *,
        confidence: float = 0.6,
    ) -> GameEvent | None:
        """Read one frame and return evidence for a claim, leaving state untouched."""
        discard = state.last_discard if state.phase == Phase.AWAITING_RESPONSE else None
        if discard != self._discard:
            self._discard = discard
            self._baseline_frames = 0
            self._candidate = None
            self._candidate_frames = 0
        if discard is None:
            return None

        rivers = [Counter() for _ in range(4)]
        groups = [Counter() for _ in range(4)]
        for detection in detections:
            if detection.confidence < confidence or not re.fullmatch(
                r"[1-9][mps]|[1-7]z", detection.tile_type
            ):
                continue
            left, top, right, bottom = detection.box
            matches = [
                zone
                for zone in self.zones
                if zone.contains((left + right) / 2, (top + bottom) / 2)
            ]
            if len(matches) == 1:
                zone = matches[0]
                piles = rivers if zone.kind == "discard" else groups
                piles[zone.seat][detection.tile_type] += 1

        expected_rivers = [
            Counter(event.tile_type for event in pile) for pile in state.discards
        ]
        expected_groups = [
            Counter(face for event in pile for face in event.meld_tiles)
            for pile in state.melds
        ]
        if self._baseline_frames < self.stable_frames:
            if rivers == expected_rivers and groups == expected_groups:
                self._baseline_frames += 1
            else:
                self._baseline_frames = 0
            return None

        expected_rivers[discard.seat][discard.tile_type] -= 1
        candidate = None
        if rivers == expected_rivers and all(
            old <= new for old, new in zip(expected_groups, groups)
        ):
            changes = [
                (seat, tuple(sorted((new - old).elements())))
                for seat, (old, new) in enumerate(zip(expected_groups, groups))
                if old != new
            ]
            if len(changes) == 1:
                seat, tiles = changes[0]
                candidate = self._propose(state, discard, seat, tiles)

        if candidate is None:
            self._candidate_frames = 0
        elif candidate == self._candidate:
            self._candidate_frames += 1
        else:
            self._candidate_frames = 1
        self._candidate = candidate
        return candidate if self._candidate_frames >= self.stable_frames else None

    @staticmethod
    def _propose(state, discard, seat, tiles):
        kind = classify_claim(discard.tile_type, tiles)
        if kind is None or seat == discard.seat or len(state.melds[seat]) >= 5:
            return None
        if kind == EventType.CHI_CONFIRMED and seat != (discard.seat + 1) % 4:
            return None

        contributed = Counter(tiles)
        contributed[discard.tile_type] -= 1
        if seat == state.robot_seat:
            if not contributed <= Counter(state.robot_hand):
                return None
        elif any(
            count > 4 for count in (state.visible_tile_counts() + contributed).values()
        ):
            return None

        return GameEvent(
            f"camera-claim-{discard.event_id}",
            state.sequence + 1,
            kind,
            seat,
            source_event_id=discard.event_id,
            meld_tiles=tiles,
        )
