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
from xlerobot_mahjong.practice_strategy import (
    ResponseDecision,
    can_hu,
    choose_response,
    rank_discards,
)

DEFAULT_WEIGHTS = (
    Path(__file__).resolve().parents[1] / "projects/vision/weights/hubot_with_real3_1280.pt"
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


CLAIM_COMMANDS = {
    "chi": EventType.CHI_CONFIRMED,
    "pong": EventType.PONG_CONFIRMED,
    "kong": EventType.KONG_CONFIRMED,
}


def confirm(
    tracker, event_type, seat, tile=None, source=None, *, meld_tiles=()
) -> GameEvent:
    sequence = tracker.snapshot().sequence + 1
    event = GameEvent(
        f"event-{sequence}",
        sequence,
        event_type,
        seat,
        tile,
        source_event_id=source,
        meld_tiles=meld_tiles,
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


def run_claim_fixture() -> None:
    from xlerobot_mahjong.claim_observation import ClaimObserver, TableZone
    from xlerobot_mahjong.yolo import Detection

    zones = [
        TableZone(seat, kind, (seat * 100, row, (seat + 1) * 100, row + 50))
        for seat in range(4)
        for kind, row in (("discard", 0), ("meld", 50))
    ]
    observer = ClaimObserver(zones)
    tracker = GameStateTracker.replay(
        [
            GameEvent(
                "start",
                1,
                EventType.HAND_STARTED,
                1,
                robot_seat=0,
                robot_hand=OPENING_HAND,
            )
        ]
    )

    def detections(piles, kind):
        for zone in zones:
            if zone.kind == kind:
                x, y, _, _ = zone.box
                for i, face in enumerate(piles[zone.seat]):
                    left = x + 2 + i * 4
                    yield Detection(face, 0.99, [left, y + 2, left + 2, y + 4])

    confirm(tracker, EventType.DRAW_CONFIRMED, 1)
    for face, claimant, exposed in (
        ("3m", 2, ("2m", "3m", "4m")),
        ("7z", 1, ("7z", "7z", "7z")),
        ("2p", 3, ("2p", "2p", "2p", "2p")),
    ):
        discard = confirm(
            tracker, EventType.DISCARD_CONFIRMED, tracker.snapshot().current_seat, face
        )
        state = tracker.snapshot()
        rivers = [[event.tile_type for event in pile] for pile in state.discards]
        groups = [
            [tile for event in pile for tile in event.meld_tiles]
            for pile in state.melds
        ]
        for _ in range(observer.stable_frames):
            observer.observe(
                state, [*detections(rivers, "discard"), *detections(groups, "meld")]
            )
        rivers[discard.seat].pop()
        groups[claimant].extend(exposed)
        for _ in range(observer.stable_frames):
            claim = observer.observe(
                state, [*detections(rivers, "discard"), *detections(groups, "meld")]
            )
        if claim is None:
            raise RuntimeError("Expected the scripted detections to produce a claim")
        tracker.apply_event(claim)
        updated = tracker.snapshot()
        print(
            f"Seat {discard.seat} discarded {face}. Seat {claim.seat} {claim.event_type}."
        )
        print(f"Next action: seat {updated.current_seat} | {updated.phase}")

    confirm(tracker, EventType.REPLACEMENT_DRAW_CONFIRMED, 3)
    discard = confirm(tracker, EventType.DISCARD_CONFIRMED, 3, "9s")
    confirm(tracker, EventType.NO_CLAIM_CONFIRMED, 3, source=discard.event_id)
    state = tracker.snapshot()
    print(
        f"After the replacement draw, discard and pass: seat {state.current_seat} | {state.phase}"
    )
    print(
        f"Replay matches: {GameStateTracker.replay(tracker.event_history()).snapshot() == state}"
    )


def observe_video(tracker, video, zone_path, weights, device):
    import cv2

    from xlerobot_mahjong.claim_observation import ClaimObserver, TableZone
    from xlerobot_mahjong.yolo import YoloPerception

    state = tracker.snapshot()
    if state.phase != Phase.AWAITING_RESPONSE:
        raise ValueError("The replay log must end with the discard shown in the clip")
    with zone_path.open(encoding="utf-8") as file:
        try:
            observer = ClaimObserver(TableZone(**zone) for zone in json.load(file))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid zone file {zone_path}: {exc}") from exc
    detector = YoloPerception(
        weights, device=device, confidence=0.6, image_size=1280, agnostic_nms=True
    )
    capture = cv2.VideoCapture(str(video))
    try:
        if not capture.isOpened():
            raise ValueError(f"Could not open {video}")
        while True:
            ok, frame = capture.read()
            if not ok:
                print("No stable claim identified in the clip.")
                return
            detections = detector.observe(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            claim = observer.observe(state, detections)
            if claim is not None:
                preview = GameStateTracker.replay(tracker.event_history())
                preview.apply_event(claim)
                result = preview.snapshot()
                print(
                    json.dumps(
                        {
                            "proposed_claim": asdict(claim),
                            "next_seat_if_confirmed": result.current_seat,
                            "next_phase_if_confirmed": result.phase,
                        },
                        indent=2,
                    )
                )
                return
    finally:
        capture.release()


def run_robot_claim_fixture() -> None:
    base_hand = "1p 2p 3p 4p 5p 6p 1s 2s 3s 7s 8s 9s"
    cases = (
        (3, "3m", "5z 7z 2m 4m"),
        (2, "1z", "1z 1z 5z 7z"),
        (2, "1z", "1z 1z 1z 5z"),
        (3, "1m", "5z 2m 3m 4m"),
    )
    for seat, face, additional in cases:
        opening = tuple(f"{base_hand} {additional}".split())
        tracker = GameStateTracker.replay(
            [
                GameEvent(
                    "start",
                    1,
                    EventType.HAND_STARTED,
                    seat,
                    robot_seat=0,
                    robot_hand=opening,
                )
            ]
        )
        confirm(tracker, EventType.DRAW_CONFIRMED, seat)
        discard = confirm(tracker, EventType.DISCARD_CONFIRMED, seat, face)
        decision = choose_response(tracker.snapshot())
        print(f"Seat {seat} discards {face}. Seat 0 chooses {decision.action.upper()}.")
        if decision.action == "pass":
            confirm(
                tracker, EventType.NO_CLAIM_CONFIRMED, seat, source=discard.event_id
            )
        else:
            confirm(
                tracker,
                CLAIM_COMMANDS[decision.action],
                0,
                source=decision.source_event_id,
                meld_tiles=decision.meld_tiles,
            )
            print(f"  Simulated placement confirmed: {' '.join(decision.meld_tiles)}")
            if decision.next_discard:
                print(f"  Suggested next discard: {decision.next_discard}")
        state = tracker.snapshot()
        print(f"  Next: seat {state.current_seat} | {state.phase}")
        if state.phase == Phase.AWAITING_REPLACEMENT_DRAW:
            confirm(tracker, EventType.REPLACEMENT_DRAW_CONFIRMED, 0, "5z")
            if can_hu(tracker.snapshot()):
                print(
                    "  The simulated replacement 5z completes the hand. Seat 0 can Hu."
                )


def _show_turn(state, check_hu, choose_discard, respond_to_discard) -> None:
    print(f"\nSeat {state.current_seat} | {state.phase}")
    print(f"Robot hand ({len(state.robot_hand)}): {' '.join(state.robot_hand)}")
    if state.phase in (Phase.AWAITING_DRAW, Phase.AWAITING_REPLACEMENT_DRAW):
        if state.phase == Phase.AWAITING_REPLACEMENT_DRAW:
            print("Draw a replacement tile for the Kong.")
        command = "draw TILE" if state.current_seat == state.robot_seat else "draw"
        print(f"Confirm with: {command}")
        return

    if state.phase == Phase.AWAITING_RESPONSE:
        discard = state.last_discard
        print(
            f"Seat {discard.seat} discarded {discard.tile_type}. Confirm with: pass or hu SEAT"
        )
        print(
            "For a claim, enter chi, pong, or kong followed by SEAT and all exposed tiles."
        )
        robot_can_check = discard.seat != state.robot_seat
    else:
        action = "discard TILE or hu SEAT" if state.last_draw else "discard TILE"
        print(f"Confirm with: {action}")
        robot_can_check = state.current_seat == state.robot_seat

    if not robot_can_check:
        return
    hu = None
    if state.phase == Phase.AWAITING_RESPONSE or state.last_draw is not None:
        hu = check_hu(state) if check_hu is not None else None
        result = {True: "available", False: "unavailable", None: "helper decides"}[hu]
        print(f"Robot Hu check: {result}")
    if state.phase == Phase.AWAITING_RESPONSE and hu is not True and respond_to_discard:
        decision = respond_to_discard(state)
        if decision is not None:
            tiles = (
                f" with {' '.join(decision.meld_tiles)}" if decision.meld_tiles else ""
            )
            print(f"Robot proposes {decision.action.upper()}{tiles}.")
            if decision.next_discard:
                print(
                    f"Suggested discard if the claim is accepted: {decision.next_discard}."
                )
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
            kind = (
                EventType.REPLACEMENT_DRAW_CONFIRMED
                if state.phase == Phase.AWAITING_REPLACEMENT_DRAW
                else EventType.DRAW_CONFIRMED
            )
            return confirm(
                tracker,
                kind,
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
        case [claim, seat, *tiles] if (
            claim in CLAIM_COMMANDS and state.phase == Phase.AWAITING_RESPONSE
        ):
            return confirm(
                tracker,
                CLAIM_COMMANDS[claim],
                int(seat),
                source=state.last_discard.event_id,
                meld_tiles=tuple(tiles),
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
    respond_to_discard: Callable[[GameSnapshot], ResponseDecision | None] | None = None,
    on_confirmation: Callable[[GameEvent], None] | None = None,
) -> None:
    """Decision callbacks read the snapshot. Only helper confirmations apply events."""
    print(
        "Seats follow 0 → 1 → 2 → 3 → 0 after a pass. A confirmed claim hands play to the claimant."
    )
    while tracker.snapshot().phase != Phase.ENDED:
        _show_turn(tracker.snapshot(), check_hu, choose_discard, respond_to_discard)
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
                if "n" in fields and "type" in fields and "output" in fields:
                    if fields["type"] != "tracker_event":
                        continue
                    fields = fields["output"]
                fields["robot_hand"] = tuple(fields.get("robot_hand", ()))
                fields["meld_tiles"] = tuple(fields.get("meld_tiles", ()))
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
    mode.add_argument(
        "--claim-demo", action="store_true", help="Run scripted claim detections"
    )
    mode.add_argument(
        "--robot-claim-demo",
        action="store_true",
        help="Try the robot's choice to claim or pass",
    )
    parser.add_argument(
        "--observe-video", type=Path, help="Propose a claim from an overhead clip"
    )
    parser.add_argument("--zones", type=Path, help="JSON seat areas in video pixels")
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--log", type=Path, help="Write confirmed events to a new JSONL file"
    )
    parser.add_argument("--robot-seat", type=int, default=0, choices=range(4))
    parser.add_argument("--first-seat", type=int, default=1, choices=range(4))
    parser.add_argument("--hand", nargs=16, default=OPENING_HAND, metavar="TILE")
    args = parser.parse_args()
    if args.log is not None and not args.interactive:
        parser.error("--log requires --interactive")
    if args.observe_video is not None and (args.replay is None or args.zones is None):
        parser.error("--observe-video requires --replay and --zones")
    if args.claim_demo:
        run_claim_fixture()
        return
    if args.robot_claim_demo:
        run_robot_claim_fixture()
        return

    if not args.interactive and args.replay is None:
        run_fixture()
        return

    try:
        if args.replay is not None:
            tracker = replay_log(args.replay)
            if args.observe_video is not None:
                observe_video(
                    tracker, args.observe_video, args.zones, args.weights, args.device
                )
            else:
                print(json.dumps(asdict(tracker.snapshot()), indent=2))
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

            def choose_discard(state):
                scores = rank_discards(state, list(state.robot_hand))
                return scores[0]["tile"] if scores else None

            run_console(
                tracker,
                check_hu=can_hu,
                choose_discard=choose_discard,
                respond_to_discard=choose_response,
                on_confirmation=record,
            )
    except (ImportError, ValueError, OSError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
