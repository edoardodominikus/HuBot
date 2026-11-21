"""Minimal transactional draw and discard bookkeeping, independent of MuJoCo."""

from dataclasses import dataclass, field


@dataclass
class PlayerTurn:
    hand: set[int]
    incoming: int
    phase: str = field(default="ready", init=False)
    discards: list[int] = field(default_factory=list, init=False)
    history: list[dict] = field(default_factory=list, init=False)

    def __post_init__(self):
        self.hand = set(self.hand)
        self.initial_size = len(self.hand)
        if self.initial_size not in (13, 16) or self.incoming in self.hand:
            raise ValueError("Expected a 13 or 16 tile hand and a distinct draw tile")
        self._record("ready")

    def _record(self, event):
        self.history.append(
            {
                "event": event,
                "hand_count": len(self.hand),
                "hand_instances": sorted(self.hand),
                "discard_instances": self.discards.copy(),
            }
        )

    def confirm_draw(self, instance):
        if self.phase != "ready" or instance != self.incoming:
            raise ValueError("Draw is out of order or has the wrong physical instance")
        self.hand.add(instance)
        self.phase = "drawn"
        self._record("draw_confirmed")

    def confirm_discard(self, instance):
        if self.phase != "drawn" or instance not in self.hand:
            raise ValueError(
                "Discard requires a confirmed draw and a tile from the hand"
            )
        self.hand.remove(instance)
        self.discards.append(instance)
        self.phase = "discarded"
        self._record("discard_confirmed")

    def finish(self):
        if self.phase != "discarded" or len(self.hand) != self.initial_size:
            raise ValueError("Turn cannot complete with an invalid hand count or phase")
        self.phase = "complete"
        self._record("complete")
