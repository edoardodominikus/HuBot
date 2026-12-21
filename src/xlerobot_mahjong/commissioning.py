"""Observable turn replay and sequential task validation. No motor interface."""

from collections import Counter
from dataclasses import asdict

from engine.actions import Action, ActionType
from engine.game import GameState, get_legal_actions
from engine.game import Phase as EnginePhase
from engine.hand import Meld, MeldType
from engine.hu import is_complete
from engine.tiles import to_counts

from .engine_player import ENGINE_FACES, robot_action
from .game_state import EventType as E
from .game_state import GameEvent, GameStateTracker, Phase


class VisibleState(GameState):
    """Only a public count of remaining drawable tiles is available."""

    def drawable(self):
        return self.remaining


def decision(tracker, remaining, *, passed_hu=False, passed_pon=False):
    state = tracker.snapshot()
    if state.robot_seat != 0 or type(remaining) is not int or not 0 <= remaining <= 80:
        raise ValueError("Need HuBot seat zero and a confirmed drawable count")
    response = state.phase == Phase.AWAITING_RESPONSE and state.current_seat != 0
    if not response and (
        state.phase != Phase.AWAITING_DISCARD or state.current_seat != 0
    ):
        return None
    ids = ENGINE_FACES.index
    meld_types = {
        E.PONG_CONFIRMED: MeldType.PON,
        E.CHI_CONFIRMED: MeldType.CHI,
        E.KONG_CONFIRMED: MeldType.MING_KONG,
    }
    hands = [[ids(t) for t in state.robot_hand], [], [], []]
    melds = [
        [
            Meld(meld_types[e.event_type], tuple(sorted(map(ids, e.meld_tiles))))
            for e in row
        ]
        for row in state.melds
    ]
    history = tracker.event_history()
    s = VisibleState(
        game_id=history[0].event_id,
        round_wind=0,
        dealer=history[0].seat,
        dealer_streak=0,
        turn=state.current_seat,
        phase=EnginePhase.RESPONSE if response else EnginePhase.DISCARD,
        hands=hands,
        melds=melds,
        flowers=[list(map(ids, state.robot_flowers)), [], [], []],
        discards=[[ids(e.tile_type) for e in row] for row in state.discards],
        scores=[0] * 4,
        declared_ting=[False] * 4,
        pass_lock=[passed_hu, False, False, False],
        pon_lock=[passed_pon, False, False, False],
        wall=[],
        reserve=0,
    )
    s.remaining = remaining
    if len(hands[0]) + 3 * len(melds[0]) != (16 if response else 17):
        raise ValueError("Incomplete observed hand")
    # Public confirmed history only. No hidden wall, opponent hand or deal seed.
    if response:
        p = state.current_seat
        face = ids(state.last_discard.tile_type)
        s.last_discard = (p, face)
        counts = to_counts(hands[0])
        acts = [Action(ActionType.PASS)]
        win = list(counts)
        win[face] += 1
        if not passed_hu and is_complete(win, len(melds[0])):
            acts.append(Action(ActionType.HU))
        if remaining > 3:
            if not passed_pon and counts[face] >= 2:
                acts.append(Action(ActionType.PON))
            if counts[face] == 3 and p != 3:
                acts.append(Action(ActionType.KONG, face))
            if p == 3 and face < 27:
                for act, offsets in (
                    (ActionType.CHI_LOW, (-2, -1)),
                    (ActionType.CHI_MID, (-1, 1)),
                    (ActionType.CHI_HIGH, (1, 2)),
                ):
                    if all(
                        (face + i) // 9 == face // 9 and counts[face + i]
                        for i in offsets
                    ):
                        acts.append(Action(act))
        s.pending_responses = {0: acts}
    else:
        if state.last_draw:
            s.last_draw = ids(state.last_draw.tile_type)
            s.no_self_win = (
                state.last_draw.event_type == E.REPLACEMENT_DRAW_CONFIRMED
                and next(
                    e
                    for e in reversed(history[:-1])
                    if e.event_type != E.FLOWER_CONFIRMED
                ).event_type
                == E.KONG_CONFIRMED
            )
        elif history[-1].event_type in (E.PONG_CONFIRMED, E.CHI_CONFIRMED):
            called = ids(history[-2].tile_type)
            kind = (
                "PON"
                if history[-1].event_type == E.PONG_CONFIRMED
                else ("CHI_HIGH", "CHI_MID", "CHI_LOW")[
                    sorted(map(ids, history[-1].meld_tiles)).index(called)
                ]
            )
            s.after_call = (kind, called)
    choices = get_legal_actions(s, 0)
    if not response:
        # 2026-12-16: a Kong from HuBot's own hand is optional and has no recorded event or arm task. Offering it
        # would stop the hand, so HuBot keeps the four tiles and discards.
        choices = [a for a in choices if a.type != ActionType.KONG]
    if not choices:
        raise ValueError("No legal action")
    report = dict(
        candidates=[
            dict(
                action=a.type.value,
                tile=ENGINE_FACES[a.tile] if a.tile is not None else None,
            )
            for a in choices
        ],
        source="confirmed public events",
        drawable=remaining,
    )
    selected = robot_action(s, choices, 0, report=report)
    if selected not in choices:
        raise ValueError("Nonlegal choice")
    return report


class Replay:
    """The same checks as replay(), one record at a time. Saving a hand would otherwise replay it once per record."""

    def __init__(self):
        self.tracker = GameStateTracker()
        self.seen = {}
        self.answer = None
        self.passed_hu = self.passed_pon = False

    def state(self):
        return dict(**asdict(self.tracker.snapshot()), decision=self.answer)

    def add(self, record):
        self.step(record)
        return self.state()

    def step(self, record):
        raw = record["event"]
        event = GameEvent(
            **{
                **raw,
                "opening_flowers": tuple(raw.get("opening_flowers", ())),
                "robot_hand": tuple(raw.get("robot_hand", ())),
                "meld_tiles": tuple(raw.get("meld_tiles", ())),
                "event_type": E(raw["event_type"]),
            }
        )
        if event.event_id in self.seen:
            if self.seen[event.event_id] != record:
                raise ValueError("Conflicting observation retry")
            return
        if not record.get("observation"):
            raise ValueError("An observation reference is required")
        if event.seat == 0 and event.event_type in (
            E.DISCARD_CONFIRMED,
            E.HU_CONFIRMED,
            E.PONG_CONFIRMED,
            E.KONG_CONFIRMED,
            E.CHI_CONFIRMED,
        ):
            if not self.answer:
                raise ValueError("No pending decision")
            allowed = {
                E.DISCARD_CONFIRMED: ["DISCARD"],
                E.HU_CONFIRMED: ["HU"],
                E.PONG_CONFIRMED: ["PON"],
                E.KONG_CONFIRMED: ["KONG"],
                E.CHI_CONFIRMED: ["CHI_LOW", "CHI_MID", "CHI_HIGH"],
            }[event.event_type]
            if event.meld_tiles and sorted(event.meld_tiles) != sorted(
                self.answer.get("selected_meld", [])
            ):
                raise ValueError("Meld differs from selected action")
            if self.answer["action"] not in allowed or (
                event.event_type == E.DISCARD_CONFIRMED
                and event.tile_type != self.answer["tile"]
            ):
                raise ValueError("Confirmation differs from selected action")
        if (
            self.answer
            and self.tracker.snapshot().phase == Phase.AWAITING_RESPONSE
            and event.event_type != E.DISCARD_CORRECTED
        ):
            offered = {row["action"] for row in self.answer["candidates"]}
            self.passed_hu |= "HU" in offered and event.event_type != E.HU_CONFIRMED
            self.passed_pon |= "PON" in offered and (
                event.seat != 0 or event.event_type == E.NO_CLAIM_CONFIRMED
            )
        if event.seat == 0:
            if event.event_type == E.FLOWER_CONFIRMED and record["drawable"] <= 0:
                raise ValueError("Last drawable flower requires end of hand review")
            if event.event_type in (E.DRAW_CONFIRMED, E.FLOWER_CONFIRMED):
                self.passed_pon = False
            if event.event_type == E.DISCARD_CONFIRMED:
                self.passed_hu = False
        # 2026-12-17: a tile HuBot's arms drew stands behind the hand, not in the rack, until it is discarded
        held = record.get("held")
        if held is not None and (
            "rack" not in record
            or event.seat != 0
            or event.event_type not in (E.DRAW_CONFIRMED, E.REPLACEMENT_DRAW_CONFIRMED)
            or held != event.tile_type
        ):
            raise ValueError("Only the tile HuBot just drew can be outside its rack")
        self.tracker.apply_event(event)
        if "rack" in record and Counter(self.tracker.snapshot().robot_hand) != Counter(
            record["rack"]
        ) + Counter([held] if held else []):
            raise ValueError("Observed rack disagrees with confirmed history")
        self.seen[event.event_id] = record
        self.answer = decision(
            self.tracker, record["drawable"], passed_hu=self.passed_hu, passed_pon=self.passed_pon
        )


def replay(records):
    run = Replay()
    for record in records:
        run.step(record)
    return run.state()


class DiscardEvidence:
    """Require a new, stationary public tile in an explicitly assigned discard area."""

    def __init__(self):
        self.track = None
        self.count = 0
        self.last = -1
        self.used = set()

    def observe(self, seq, seat, items, prior, clear):
        if seq <= self.last:
            raise ValueError("Duplicate or reversed observation")
        self.last = seq

        def near(a, b):
            return sum((x - y) ** 2 for x, y in zip(a, b)) <= 6**2

        new = [
            b
            for b in items
            if b["confidence"] >= 0.4
            and b.get("flat_xy_mm")
            and b.get("seat") == seat
            and not any(near(b["flat_xy_mm"], p) for p in prior)
        ]
        if not clear or len(new) != 1:
            self.track = None
            self.count = 0
            return None
        b = new[0]
        t = (seat, b["tile"], tuple(b["flat_xy_mm"]))
        if any(t[0] == old[0] and near(t[2], old[2]) for old in self.used):
            return None
        self.count = (
            self.count + 1
            if self.track and self.track[:2] == t[:2] and near(self.track[2], t[2])
            else 1
        )
        self.track = t
        if self.count >= 3:
            self.used.add(t)
            return dict(seat=seat, face=t[1], xy_mm=t[2], observation=seq)
        return None


STEPS = (
    ("right", "draw to buffer", "buffer_occupied"),
    ("left", "flip from buffer", "upright_verified"),
    ("left", "insert draw", "rack_verified"),
    ("left", "discard", "discard_verified"),
    ("left", "refill", "refill_verified"),
)


class Coordinator:
    """Validate planned ownership and replay action evidence, never dispatch."""

    def __init__(self):
        self.step = 0
        self.owner = None
        self.fault = None
        self.last = -1
        self.command = None

    def view(self):
        return dict(
            plan=[dict(arm=a, task=t, requires=v) for a, t, v in STEPS],
            next_index=self.step,
            owner=self.owner,
            reserved="entire table" if self.owner else None,
            fault=self.fault,
            command=self.command,
            motion_allowed=False,
            reason="Evidence validation only. No physical transport.",
        )

    def begin(self, stamp, arm, checks, command_id, choice=None):
        if self.owner or self.fault or self.step >= len(STEPS):
            raise ValueError("Workspace unavailable")
        if not command_id or stamp <= self.last or arm != STEPS[self.step][0]:
            raise ValueError("Invalid ownership or sequence")
        if not all(
            checks.get(x) is True
            for x in (
                "calibrated",
                "authorized",
                "both_available",
                "both_parked",
                "workspace_clear",
                "swept_clear",
                "fresh",
            )
        ):
            raise ValueError("Missing preflight evidence")
        if self.step == 3 and (
            not choice or choice["action"] != "DISCARD" or not choice.get("tile")
        ):
            raise ValueError("Need discard decision")
        self.last = stamp
        self.owner = arm
        self.command = command_id

    def finish(self, stamp, command_id, evidence):
        if not self.owner or command_id != self.command or stamp <= self.last:
            raise ValueError("Wrong completion")
        self.last = stamp
        if not all(
            evidence.get(k) is True
            for k in ("parked", "feedback_ok", "fresh", STEPS[self.step][2])
        ):
            self.fault = "Hold reservation. Reobserve and reconcile before recovery."
            return False
        self.owner = None
        self.command = None
        self.step += 1
        return True
