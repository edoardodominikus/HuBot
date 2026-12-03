"""Rehearse a four-seat game from helper confirmations or a recorded log."""

import argparse
import json
from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path

from xlerobot_mahjong.game_state import (
    EventType,
    GameEvent,
    GameSnapshot,
    GameStateTracker,
    Phase,
)

OPENING_HAND = (
    "1m",
    "2m",
    "3m",
    "4m",
    "5m",
    "6m",
    "7p",
    "8p",
    "9p",
    "1s",
    "2s",
    "3s",
    "6s",
    "7s",
    "8s",
    "1z",
)


def confirm(tracker, event_type, seat, tile=None, source=None) -> GameEvent:
    sequence = tracker.snapshot().sequence + 1
    event = GameEvent(
        f"event-{sequence}",
        sequence,
        event_type,
        seat,
        tile,
        source_event_id=source,
    )
    tracker.apply_event(event)
    return event


def run_fixture() -> None:
    tracker = GameStateTracker.replay(
        [
            GameEvent(
                "start",
                1,
                EventType.HAND_STARTED,
                1,
                robot_seat=0,
                robot_hand=OPENING_HAND,
            ),
        ]
    )
    hand_counts = [len(tracker.snapshot().robot_hand)]

    for seat, draw, discard in [
        (1, None, "9m"),
        (2, None, "9m"),
        (3, None, "4s"),
        (0, "5p", "1m"),
    ]:
        confirm(tracker, EventType.DRAW_CONFIRMED, seat, draw)
        if seat == 0:
            hand_counts.append(len(tracker.snapshot().robot_hand))
        discarded = confirm(tracker, EventType.DISCARD_CONFIRMED, seat, discard)
        confirm(tracker, EventType.NO_CLAIM_CONFIRMED, seat, source=discarded.event_id)

    snapshot = tracker.snapshot()
    hand_counts.append(len(snapshot.robot_hand))
    duplicate_applied = tracker.apply_event(discarded)
    replay_matches = (
        GameStateTracker.replay(tracker.event_history()).snapshot() == snapshot
    )
    print(
        json.dumps(
            {
                "robot_hand_counts": hand_counts,
                "duplicate_applied": duplicate_applied,
                "replay_matches": replay_matches,
                "snapshot": asdict(snapshot),
            },
            indent=2,
        )
    )


def _show_turn(state, check_hu, choose_discard) -> None:
    print(f"\nSeat {state.current_seat} | {state.phase}")
    print(f"Robot hand ({len(state.robot_hand)}): {' '.join(state.robot_hand)}")
    if state.phase == Phase.AWAITING_DRAW:
        command = "draw TILE" if state.current_seat == state.robot_seat else "draw"
        print(f"Confirm with: {command}")
        return

    if state.phase == Phase.AWAITING_RESPONSE:
        discard = state.last_discard
        print(
            f"Seat {discard.seat} discarded {discard.tile_type}. Confirm with: pass or hu SEAT"
        )
        robot_can_check = discard.seat != state.robot_seat
    else:
        print("Confirm with: discard TILE or hu SEAT")
        robot_can_check = state.current_seat == state.robot_seat

    if not robot_can_check:
        return
    hu = check_hu(state) if check_hu is not None else None
    result = {True: "available", False: "unavailable", None: "helper decides"}[hu]
    print(f"Robot Hu check: {result}")
    if (
        state.phase == Phase.AWAITING_DISCARD
        and hu is not True
        and choose_discard is not None
    ):
        suggestion = choose_discard(state)
        if suggestion in state.robot_hand:
            print(
                f"Suggested discard: {suggestion}. Confirm the tile that actually moved."
            )


def _handle_command(tracker, command) -> GameEvent | None:
    state = tracker.snapshot()
    match command:
        case ["draw", *tiles] if len(tiles) <= 1:
            return confirm(
                tracker,
                EventType.DRAW_CONFIRMED,
                state.current_seat,
                next(iter(tiles), None),
            )
        case ["discard", tile]:
            return confirm(
                tracker, EventType.DISCARD_CONFIRMED, state.current_seat, tile
            )
        case ["pass"] if state.phase == Phase.AWAITING_RESPONSE:
            return confirm(
                tracker,
                EventType.NO_CLAIM_CONFIRMED,
                state.current_seat,
                source=state.last_discard.event_id,
            )
        case ["hu", winner]:
            source = (
                state.last_discard
                if state.phase == Phase.AWAITING_RESPONSE
                else state.last_draw
            )
            return confirm(
                tracker,
                EventType.HU_CONFIRMED,
                int(winner),
                source=source.event_id if source else None,
            )
        case ["failed"] if (
            state.phase == Phase.AWAITING_DISCARD
            and state.current_seat == state.robot_seat
        ):
            print("No discard confirmed. Resolve the push before continuing.")
            return None
        case _:
            raise ValueError(
                "Use the confirmation shown above, 'failed' for a failed robot push, or 'quit'"
            )


def run_console(
    tracker: GameStateTracker,
    *,
    check_hu: Callable[[GameSnapshot], bool | None] | None = None,
    choose_discard: Callable[[GameSnapshot], str | None] | None = None,
    on_confirmation: Callable[[GameEvent], None] | None = None,
) -> None:
    """Decision callbacks read the snapshot. Only helper confirmations apply events."""
    print(
        "Seats follow 0 → 1 → 2 → 3 → 0. 'pass' confirms all seats declined the discard."
    )
    while tracker.snapshot().phase != Phase.ENDED:
        _show_turn(tracker.snapshot(), check_hu, choose_discard)
        while True:
            try:
                command = input("> ").strip().lower().split()
            except (EOFError, KeyboardInterrupt):
                print()
                return
            if command == ["quit"]:
                return
            try:
                event = _handle_command(tracker, command)
            except ValueError as exc:
                print(f"Event rejected: {exc}")
                continue
            if event is None:
                continue
            if on_confirmation is not None:
                on_confirmation(event)
            break
    print(f"Hand ended. Seat {tracker.snapshot().win.seat} confirmed Hu.")


def replay_log(path: Path) -> GameStateTracker:
    tracker = GameStateTracker()
    with path.open(encoding="utf-8") as log:
        for sequence, line in enumerate(log, start=1):
            try:
                fields = json.loads(line)
                fields["robot_hand"] = tuple(fields.get("robot_hand", ()))
                fields["event_type"] = EventType(fields["event_type"])
                tracker.apply_event(GameEvent(**fields))
            except (ValueError, TypeError, KeyError, AttributeError) as exc:
                raise ValueError(f"{path}, line {sequence}: {exc}") from exc
    return tracker


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--interactive", action="store_true", help="Enter confirmed events manually"
    )
    mode.add_argument(
        "--replay", type=Path, help="Print the final snapshot from a JSONL log"
    )
    parser.add_argument(
        "--log", type=Path, help="Write confirmed events to a new JSONL file"
    )
    parser.add_argument("--robot-seat", type=int, default=0, choices=range(4))
    parser.add_argument("--first-seat", type=int, default=1, choices=range(4))
    parser.add_argument("--hand", nargs=16, default=OPENING_HAND, metavar="TILE")
    args = parser.parse_args()
    if args.log is not None and not args.interactive:
        parser.error("--log requires --interactive")

    if not args.interactive and args.replay is None:
        run_fixture()
        return

    try:
        if args.replay is not None:
            print(json.dumps(asdict(replay_log(args.replay).snapshot()), indent=2))
            return
        start = GameEvent(
            "start",
            1,
            EventType.HAND_STARTED,
            args.first_seat,
            robot_seat=args.robot_seat,
            robot_hand=tuple(args.hand),
        )
        tracker = GameStateTracker.replay([start])
        with args.log.open("x", encoding="utf-8") if args.log else nullcontext() as log:

            def record(event):
                if log is not None:
                    print(json.dumps(asdict(event)), file=log, flush=True)

            record(start)
            print(
                "Rehearsal suggestion: discard the drawn tile. The helper confirms Hu and the actual discard."
            )
            run_console(
                tracker,
                choose_discard=lambda state: state.last_draw.tile_type,
                on_confirmation=record,
            )
    except (ValueError, OSError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
