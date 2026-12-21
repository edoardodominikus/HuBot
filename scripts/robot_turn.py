"""HuBot's arms play into the recorded hand (2026-12-17). Links one arm turn (web_turn.Turn) with the game (turn_flow).

The flow stays the only writer of the record. This file only tells it what the cameras on the arm's side found out:

    draw      the face the turn read (or the operator named). The flow records the draw when its own view fits: the rack
              is unchanged and the right tile left the wall. The tile is recorded as `held`: it is not in the rack
    decide    waits for that record and returns the engine's decision from it. No second opinion
    discard   the turn's camera check saw the tile on DH01. Only then may the flow record it, again from its own view
    move on   not in the same turn: people may still claim the tile. Once their answers are recorded it is a press of its
              own, and the flow remembers the new cell

A claim, a flower, a Hu and "nobody claimed" always come from a person, and a turn that stops records nothing more.
Nothing here opens a port, a camera or a motor."""

import time
from types import SimpleNamespace

from xlerobot_mahjong.commissioning import Replay

RECORD_S = 30.0           # the flow needs about 2 s once it sees the rack. After this the operator is asked
DRAWS = ("awaiting_draw", "awaiting_replacement_draw")


class Game:
    """One arm action inside the recorded hand. kind: "turn", "move", "discard" (after HuBot's own claim: no draw, so
    its discard is the next event, not the one after) or "claim" (HuBot's claim tiles pushed over face up for a person
    to take to the meld cells: the run records nothing, a person's move does)."""

    def __init__(self, flow, kind, sequence, event_id=None):
        self.flow, self.kind, self.sequence, self.event_id = flow, kind, sequence, event_id
        self.turn = None

    # Before the arms start --------------------------------------------------------------------------------------------
    def tracker(self):
        """The recorded game as TurnCycle's own copy. What the cycle adds to it is never written anywhere."""
        records, state = self.flow.game()
        if not state or state["sequence"] != self.sequence or state["current_seat"] != 0 or state["phase"] not in DRAWS:
            raise ValueError("The game moved on. It is not HuBot's draw")
        run = Replay()
        for r in records:
            run.step(r)
        return run.tracker

    def begin(self, turn):
        self.flow.arm_begin(self.kind, self.sequence, turn.id)
        self.turn = turn

    def end(self):
        if self.turn is not None:
            self.flow.arm_end(self.turn.id)

    # While they play ----------------------------------------------------------------------------------------------------
    def wait(self, test, limit_s=RECORD_S):
        """True once test(records, state). False when the turn ends or the time is over."""
        end = time.monotonic() + limit_s
        while time.monotonic() < end and not self.turn.stopping and not self.turn.m.closed.is_set():
            if test(*self.flow.game()):
                return True
            time.sleep(0.05)
        return False

    def decide(self, snapshot):
        """TurnCycle's decide: the drawn tile goes into the record, then the record's own decision comes back."""
        face, seen = snapshot.last_draw.tile_type, self.turn.reading or {}
        by_person = any(e["step"]["name"] == "IDENTIFY_TILE" and e["reason"].startswith("done by") for e in self.turn.cycle.log)
        n = (seen.get("faces") or {}).get(face, 0)
        self.flow.arm_drew(self.turn.id, face, "named by the operator" if by_person else
                           f"read by the arm turn in {n} of {seen.get('pictures', '?')} pictures")
        self.turn.note = f"Writing the draw of {face} into the game"

        def recorded(records, state):
            e = records[-1]["event"] if records else {}
            return bool(state) and state["sequence"] == self.sequence + 1 and state["phase"] == "awaiting_discard" \
                and e.get("seat") == 0 and e.get("tile_type") == face
        if not self.wait(recorded):
            raise ValueError(f"the draw of {face} is not in the game record yet. The game says: {self.flow.view()['text']}")
        d = self.flow.game()[1]["decision"]
        if d["action"] == "HU":
            return dict(action="hu", legal=dict(hu=True, kong=[]), ranked=[])
        if d["action"] != "DISCARD":
            raise ValueError(f"the game chose {d['action']}, the arms can only discard")
        ranked = [SimpleNamespace(tile=r["tile"], shanten=r["shanten"], ukeire=r["unseen_improving"]) for r in d.get("ranking") or ()]
        return dict(action="discard", tile=d["tile"], legal=dict(hu=False, kong=[]), ranked=ranked)

    def landed(self, xy=None):
        """After the turn's own check: let the flow record the discard. xy: where the hand push laid it (table mm), the
        flow records it there. Returns what to tell the operator."""
        self.flow.arm_landed(self.turn.id, xy, self.turn.cycle.choice["tile"] if xy is not None else None)
        tile = self.turn.cycle.choice["tile"]
        if self.wait(lambda records, state: bool(state) and any(
                r["event"]["event_type"] == "DISCARD_CONFIRMED" and r["event"]["sequence"] == self.sequence + (1 if self.kind == "discard" else 2)
                for r in records)):
            return f"{tile} is recorded. Answer who claims it"
        return f"The discard of {tile} is not in the game record yet. The game says: {self.flow.view()['text']}"

    def shown(self, face, xy):
        """A claim tile lies face up where the run's camera check saw it: the flow leaves it out of the discards."""
        self.flow.arm_shown(self.turn.id, face, xy)

    def moved(self, cell):
        self.flow.arm_moved(self.turn.id, self.event_id, cell)
