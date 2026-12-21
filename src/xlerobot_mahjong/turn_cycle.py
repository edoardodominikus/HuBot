"""HuBot's own turn as a sequence of checked steps: draw, flip, read, decide, discard, refill, verify.

This owns execution state only. GameStateTracker stays the record of the game, and an event is applied to it only after
a step that LOOKED at the table succeeded. A motor command finishing never advances the game.

The motion lives in a backend: `backend.run(step) -> Result`. This module opens no port, camera or file. The plan per
step names the arm, so a dashboard or an operator can follow it. Failure and timeout pause the turn where it is: the
game does not advance, and the turn resumes by retrying the step or by the operator confirming it was done by hand.
"""

import time
from dataclasses import asdict, dataclass, field

from . import predictive_discard as pd
from .game_state import EventType, GameEvent, GameStateTracker

# seconds. Motion steps: about twice the longest real run of that kind (wall pick and place took 222 s on 12-16).
TIMEOUT_S = dict(DRAW_TILE=300, PLACE_IN_BUFFER=200, FLIP_TILE=400, IDENTIFY_TILE=20, DECIDE=60, PICK_HAND_TILE=200,
                 DISCARD_TILE=200, INSERT_HAND_TILE=200, VERIFY_STATE=30)
HAND_SLOTS = tuple(f"H{i:02}" for i in range(1, 18))


@dataclass(frozen=True)
class Step:
    name: str                       # a TIMEOUT_S key
    arm: str = None                 # "left", "right" or None (cameras and software)
    source: str = None              # a named place: wall slot, "B", "F", hand slot, discard cell
    target: str = None
    face: str = None                # expected tile face, when known


@dataclass
class Result:
    ok: bool
    reason: str = ""
    evidence: dict = field(default_factory=dict)    # pictures, readings, measured places
    face: str = None                                # IDENTIFY_TILE only
    confidence: float = None


class TurnCycle:
    def __init__(self, tracker: GameStateTracker, backend, hand_map: dict, reachable, *, wall_slot, discard_cell,
                 min_confidence=0.8, clock=time.monotonic, push_cells=("DH01",), draw_arm="right", hand_cell=None,
                 decide=None, timeouts=None):
        """hand_map: {slot: face} matching the tracker's hand. reachable(slot) -> arm or None (the validated reach,
        scripts/hand_pick). wall_slot: (slot, layer) to draw next. discard_cell: the free cell for this discard.
        push_cells: cells a tip over push alone reaches from where the flip leaves the tile.
        draw_arm: "left" sets the tile down on the flip spot F itself, "right" on the shared spot B.
        hand_cell: where a hand tile is discarded (default discard_cell). decide: replaces predictive_discard.decide,
        so a running game record keeps the last word on the discard. timeouts: seconds per step name (default
        TIMEOUT_S). A step that waits for an operator can not have one: done late is still done, and must not run twice."""
        state = tracker.snapshot()
        if sorted(hand_map.values()) != sorted(state.robot_hand):
            raise ValueError("The hand map does not match the confirmed hand")
        if not set(hand_map) <= set(HAND_SLOTS):
            raise ValueError("Unknown hand slot")
        self.tracker, self.backend, self.reachable = tracker, backend, reachable
        self.hand_map = dict(hand_map)
        self.wall_slot, self.discard_cell = wall_slot, discard_cell
        self.push_cells = set(push_cells)
        self.draw_arm, self.hand_cell = draw_arm, hand_cell or discard_cell
        self.decide = decide or pd.decide
        self.timeouts = dict(TIMEOUT_S if timeouts is None else timeouts)
        self.min_confidence, self.clock = min_confidence, clock
        self.log, self.queue = [], []
        self.status, self.paused_reason, self.current = "ready", "", None
        self.drawn = self.decision = self.choice = self.prediction = None
        self.vacant = None

    # Plan ------------------------------------------------------------------------------------------------------------
    def start(self):
        state = self.tracker.snapshot()
        if state.current_seat != state.robot_seat or state.phase not in ("awaiting_draw", "awaiting_replacement_draw"):
            raise ValueError("HuBot may not draw now")
        self.prediction = pd.predict(state)
        self.queue = self._draw_steps(*self.wall_slot)
        self.status = "running"

    def _draw_steps(self, slot, layer):
        source = f"{slot}/{layer}"
        if self.draw_arm == "left":
            return [Step("DRAW_TILE", "left", source, "F"), Step("FLIP_TILE", "left", "F", "F"),
                    Step("IDENTIFY_TILE", None, "F"), Step("DECIDE")]
        return [Step("DRAW_TILE", "right", source, "B"), Step("PLACE_IN_BUFFER", "right", source, "B"),
                Step("FLIP_TILE", "left", "B", "F"), Step("IDENTIFY_TILE", None, "F"), Step("DECIDE")]

    def _discard_steps(self):
        cell, c = self.discard_cell, self.choice
        if c["source"] == "drawn" and cell in self.push_cells:     # one tip over push, nothing is picked up
            return [Step("DISCARD_TILE", "left", "F", cell, c["tile"]), Step("VERIFY_STATE", None, cell, None, c["tile"])]
        if c["source"] == "drawn":
            return [Step("PICK_HAND_TILE", "left", "F", None, c["tile"]),
                    Step("DISCARD_TILE", "left", "F", cell, c["tile"]),
                    Step("VERIFY_STATE", None, cell, None, c["tile"])]
        # 2026-12-17: the new tile goes into the free cell first, so that the flip spot is free for the hand tile, which
        # then goes over onto the discard cell like a drawn one. Its old cell is the free cell of the next turn.
        arm, slot, cell = c["arm"], c["slot"], self.hand_cell
        self.vacant = self.free_cell(slot)
        return [Step("INSERT_HAND_TILE", "left", "F", self.vacant, self.drawn),
                Step("PICK_HAND_TILE", arm, slot, "F", c["tile"]),
                Step("DISCARD_TILE", "left", "F", cell, c["tile"]),
                Step("VERIFY_STATE", None, cell, self.vacant, c["tile"])]

    def free_cell(self, slot):
        """The empty hand cell nearest the discarded one (16 tiles stand in 17 cells)."""
        free = [k for k in HAND_SLOTS if k not in self.hand_map]
        if not free:
            raise ValueError("The hand has no free cell for the new tile")
        return min(free, key=lambda k: (abs(int(k[1:]) - int(slot[1:])), k))

    # Events ------------------------------------------------------------------------------------------------------------
    def _event(self, kind, **kw):
        state = self.tracker.snapshot()
        seq = state.sequence + 1
        self.tracker.apply_event(GameEvent(f"turn-{seq}", seq, kind, state.robot_seat, **kw))

    # Running -------------------------------------------------------------------------------------------------------------
    def step(self):
        """Run one step. Returns the status: running, paused, hu or done."""
        if self.status != "running":
            return self.status
        s = self.current = self.queue[0]
        t0 = self.clock()
        if s.name == "DECIDE":
            try:
                result = self._decide()
            except Exception as exc:     # a decide= from a running game may wait for its record in vain
                result = Result(False, str(exc) or type(exc).__name__)
        else:
            try:
                result = self.backend.run(s)
            except TimeoutError as exc:
                result = Result(False, f"timeout: {exc}")
            except Exception as exc:     # a step that blew up has an unknown physical outcome: stop and ask
                result = Result(False, f"{type(exc).__name__}: {exc}")
        duration = self.clock() - t0
        if result.ok and duration > self.timeouts.get(s.name, float("inf")):
            result = Result(False, f"took {duration:.0f} s, limit {self.timeouts[s.name]} s", result.evidence)
        if result.ok and s.name == "IDENTIFY_TILE":
            result = self._identified(result)
        self.log.append(dict(step=asdict(s), ok=result.ok, reason=result.reason, seconds=round(duration, 2),
                             evidence=result.evidence))
        if not result.ok:
            return self._pause(f"{s.name}: {result.reason}")
        self.queue.pop(0)
        self._after(s)
        return self.status

    def run(self):
        while self.step() == "running":
            pass
        return self.status

    def _pause(self, why):
        self.status, self.paused_reason = "paused", why
        return self.status

    def _identified(self, result):
        face = result.face
        if face is None or result.confidence is None or result.confidence < self.min_confidence:
            return Result(False, f"tile face not certain ({face}, {result.confidence}): confirm it by hand",
                          result.evidence)
        state = self.tracker.snapshot()
        replacement = state.phase == "awaiting_replacement_draw"
        try:
            if face.endswith("f"):
                self._event(EventType.FLOWER_CONFIRMED, tile_type=face)
            else:
                self._event(EventType.REPLACEMENT_DRAW_CONFIRMED if replacement else EventType.DRAW_CONFIRMED,
                            tile_type=face)
        except ValueError as exc:       # a fifth copy, a repeated flower: the reading is wrong
            return Result(False, f"{face} contradicts the game record: {exc}", result.evidence)
        self.drawn = face
        return result

    def _decide(self):
        self.decision = self.decide(self.tracker.snapshot())
        if self.decision["action"] == "hu":
            return Result(True, "HuBot can win", dict(action="hu"))
        self.choice = pd.choose_physical(self.decision, self.hand_map, self.drawn, self.reachable)
        evidence = dict(preferred=self.decision["tile"], legal=self.decision["legal"], choice=self.choice)
        if self.decision["legal"]["kong"]:
            return Result(False, f"a kong is possible ({self.decision['legal']['kong']}): the operator decides", evidence)
        if not self.choice["ok"]:
            return Result(False, self.choice["reason"], evidence)
        return Result(True, "", evidence)

    def _after(self, s):
        if s.name == "IDENTIFY_TILE" and self.drawn.endswith("f"):
            # The flower goes aside by hand for now, then the replacement comes from the wall tail.
            self.queue = []
            self._pause(f"flower {self.drawn}: move it to the flower row and give the tail tile to replace it")
        elif s.name == "DECIDE":
            if self.decision["action"] == "hu":
                self.queue, self.status = [], "hu"     # the hu reveal is a separate, operator confirmed run
            else:
                self.queue = self._discard_steps()
        elif s.name == "VERIFY_STATE":
            self._commit()

    def _commit(self):
        c = self.choice
        self._event(EventType.DISCARD_CONFIRMED, tile_type=c["tile"])
        if c["source"] == "hand":
            del self.hand_map[c["slot"]]                # its cell is free now
            self.hand_map[self.vacant] = self.drawn       # the drawn tile stands in the cell that was free
        self.status, self.current = "done", None

    # Recovery ------------------------------------------------------------------------------------------------------------
    def replacement(self, slot, layer):
        """After a flower: draw the replacement tile from the given tail slot."""
        if self.status != "paused" or self.tracker.snapshot().phase != "awaiting_replacement_draw":
            raise ValueError("No replacement is due")
        self.queue, self.status, self.paused_reason = self._draw_steps(slot, layer), "running", ""

    def retry(self):
        if self.status != "paused" or not self.queue:
            raise ValueError("Nothing to retry")
        self.status, self.paused_reason = "running", ""

    def operator_done(self, *, face=None):
        """The operator did the paused step by hand, or read the face. VERIFY_STATE can never be skipped: it is the
        look at the table that lets the game advance."""
        if self.status != "paused" or not self.queue:
            raise ValueError("Nothing is waiting for the operator")
        s = self.queue[0]
        if s.name in ("VERIFY_STATE", "DECIDE"):
            raise ValueError(f"{s.name} can not be skipped")
        if s.name == "IDENTIFY_TILE":
            result = self._identified(Result(True, "read by the operator", face=face, confidence=1.0))
            if not result.ok:
                raise ValueError(result.reason)
        self.log.append(dict(step=asdict(s), ok=True, reason="done by the operator", seconds=None, evidence={}))
        self.queue.pop(0)
        self.status, self.paused_reason = "running", ""
        self._after(s)

    def view(self):
        """Everything a dashboard needs, as plain values."""
        state = self.tracker.snapshot()
        return dict(status=self.status, paused=self.paused_reason, phase=str(state.phase),
                    step=None if self.current is None else asdict(self.current),
                    next_steps=[asdict(s) for s in self.queue], drawn=self.drawn, hand=self.hand_map,
                    preferred=None if not self.decision else self.decision.get("tile"), choice=self.choice,
                    likely_discards=None if not self.prediction else self.prediction["likely_discards"][:5],
                    log=self.log)
