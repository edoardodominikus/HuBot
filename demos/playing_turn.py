"""One ordinary draw then discard turn, with physically verified tile replacement."""

import argparse
import json
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np
import yaml

from xlerobot_mahjong.game_state import EventType, GameEvent, GameStateTracker
from xlerobot_mahjong.manipulation import MujocoRobotBackend, OraclePerception
from xlerobot_mahjong.planning import TaskCoordinator, TileSelectionError
from xlerobot_mahjong.practice_strategy import can_hu, rank_discards
from xlerobot_mahjong.scene import ROOT, Scene
from xlerobot_mahjong.turns import PlayerTurn


def fixture(hand_size=16, seed=21):
    if hand_size not in (13, 16):
        raise ValueError("Hand size must be 13 or 16")
    settings = yaml.safe_load((ROOT / "configs/playing_turn.yaml").read_text())
    cfg = yaml.safe_load((ROOT / "configs/simulation.yaml").read_text())
    reserve_types = [
        "2m",
        "3m",
        "4m",
        "6m",
        "7m",
        "8m",
        "9m",
        "2p",
        "3p",
        "4p",
        "6p",
        "8p",
        "9p",
        "1z",
    ][: hand_size - 2]
    cfg.update(
        count=hand_size + 1,
        mahjong_faces=True,
        show_sorting_regions=False,
        table_size=[0.7, 0.72, 0.03],
        tile_identities=[
            *settings["active_types"],
            settings["draw_type"],
            *reserve_types,
        ],
        tile_poses=[],
    )
    rng = np.random.default_rng(seed)
    for xy in settings["hand_slots"]:
        xy = np.array(xy) + rng.uniform(-0.001, 0.001, 2)
        cfg["tile_poses"].append([*xy, 0.008, 1, 0, 0, 0])
    source = np.array(settings["draw_source"], float)
    source[:2] += rng.uniform(-0.001, 0.001, 2)
    yaw = np.arctan2(source[1] + 0.14, source[0] + 0.26)
    cfg["tile_poses"].append(
        [*source[:2], 0.008, np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
    )
    for i in range(hand_size - 2):
        x = -0.015 + (i - (hand_size - 3) / 2) * 0.025
        cfg["tile_poses"].append(
            [x, settings["reserve_row_y"], 0.0152, np.sqrt(0.5), np.sqrt(0.5), 0, 0]
        )
    cfg["region_sites"] = {
        "draw_source": {
            "pos": settings["draw_source"][:2] + [0.001],
            "size": [0.027, 0.023, 0.001],
            "rgba": [0.3, 0.5, 0.8, 0.25],
        },
        "draw_staging": {
            "pos": settings["draw_staging"][:2] + [0.001],
            "size": [0.027, 0.023, 0.001],
            "rgba": [0.7, 0.7, 0.2, 0.25],
        },
        "discard": {
            "pos": settings["discard_target"][:2] + [0.001],
            "size": [0.035, 0.025, 0.001],
            "rgba": [0.8, 0.3, 0.2, 0.25],
        },
    }
    return cfg, settings


def run_turn(
    hand_size=16,
    discard_type="1m",
    seed=21,
    output_dir="outputs/playing_turn",
    video=False,
    headless=True,
    expect_refusal=False,
    *,
    auto=False,
    render=True,
):
    if auto and hand_size != 16:
        raise ValueError("Automatic play uses the Taiwanese 16-tile fixture")
    if not render and (video or not headless):
        raise ValueError("Video and live preview require rendering")
    cfg, settings = fixture(hand_size, seed)
    scene = Scene(cfg, arms=1)
    scene.step(1.0)
    state = PlayerTurn({0, 1, *range(3, hand_size + 1)}, 2)
    initial_hand = state.hand.copy()
    initial_poses = np.array([scene.tile_pose(i) for i in range(cfg["count"])])
    baseline_qpos = scene.data.qpos.copy()
    baseline_ctrl = scene.data.ctrl.copy()
    baseline_time = scene.data.time
    initial_counts = Counter(cfg["tile_identities"][i] for i in initial_hand)
    tracker = None
    if auto:
        tracker = GameStateTracker.replay(
            [
                GameEvent(
                    "start",
                    1,
                    EventType.HAND_STARTED,
                    0,
                    robot_seat=0,
                    robot_hand=tuple(initial_counts.elements()),
                ),
            ]
        )
        discard_type = None
    output = Path(output_dir) / (
        "auto" if auto else f"hand{hand_size}_discard_{discard_type}"
    )
    output.mkdir(parents=True, exist_ok=True)
    backend = MujocoRobotBackend(scene)
    coordinator = TaskCoordinator({"left": backend})
    report = {
        "perception": "oracle",
        "hand_size": hand_size,
        "seed": seed,
        "draw_type": settings["draw_type"],
        "discard_request": discard_type,
        "operations": [],
        "expected_refusal": expect_refusal,
        "fixture_note": "Two reachable face up hand tiles, remaining hand tiles upright in a reserve row. Draw is presented face up, not extracted or flipped from a wall.",
    }
    phase = "ready"
    active = None
    last_frame = -1.0
    writer = None
    other_reference = initial_poses.copy()
    max_bystander = 0.0
    rendering_failed = False
    width, height = 960, 720

    def confirm(event_type, tile_type=None, source_event_id=None):
        sequence = tracker.snapshot().sequence + 1
        tracker.apply_event(
            GameEvent(
                f"event-{sequence}",
                sequence,
                event_type,
                0,
                tile_type,
                source_event_id=source_event_id,
            )
        )

    def image(camera="front"):
        nonlocal rendering_failed
        try:
            rgb = scene.rgb(camera, width=width, height=height)
        except Exception:
            rendering_failed = True
            raise
        frame = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        hand_count = len(state.hand)
        if tracker is not None:
            snapshot = tracker.snapshot()
            hand_count = len(snapshot.robot_hand)
            mode = f"AUTO / {snapshot.phase}"
        else:
            mode = "ORACLE"
        discard_label = discard_type or "deciding"
        text = f"{mode} | {phase} | Hand {hand_count} | Draw {settings['draw_type']} | Discard {discard_label}"
        cv2.putText(
            frame,
            text,
            (12, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (245, 245, 245),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            "Practice hand: two face up work slots, upright reserve row",
            (12, height - 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (245, 245, 245),
            1,
            cv2.LINE_AA,
        )
        return frame

    def capture(name):
        if render:
            cv2.imwrite(str(output / f"{name}.png"), image("overhead"))

    def tick():
        nonlocal max_bystander, last_frame
        for i in range(cfg["count"]):
            if i != active:
                max_bystander = max(
                    max_bystander,
                    float(
                        np.linalg.norm(scene.tile_pose(i)[:3] - other_reference[i, :3])
                    ),
                )
        if scene.data.time - last_frame < 1 / 20:
            return
        last_frame = scene.data.time
        if writer is not None or not headless:
            frame = image()
            if writer is not None:
                writer.write(frame)
            if not headless:
                cv2.imshow("Mahjong draw and discard turn", frame)
                if cv2.waitKey(1) & 255 in (ord("q"), 27):
                    raise KeyboardInterrupt
                time.sleep(1 / 20)

    backend.record_frame = tick

    def move(instance, target, label):
        nonlocal active, phase, other_reference
        active = instance
        phase = label
        other_reference = np.array([scene.tile_pose(i) for i in range(cfg["count"])])
        tile = next(
            t for t in OraclePerception(scene).observe() if t.identity == instance
        )
        result = backend.pick_place(tile, target)
        report["operations"].append(
            {
                "phase": label,
                "instance": instance,
                "tile_type": tile.tile_type,
                "target": list(target),
                **result,
            }
        )
        if not (
            result["grasp_success"]
            and result["placement_success"]
            and result["forbidden_collision_steps"] == 0
            and result["joint_limit_violation_steps"] == 0
            and max_bystander < 0.002
        ):
            raise RuntimeError(f"{label} failed physical verification")
        active = None

    start = time.perf_counter()
    try:
        # Validate the user's request in the reachable work slots before drawing.
        eligible = [
            t for t in OraclePerception(scene).observe() if t.identity in {0, 1, 2}
        ]
        if not auto:
            coordinator.select_tile(
                eligible, discard_type, settings["discard_target"], "left"
            )
        draw = next(t for t in eligible if t.identity == 2)
        if not backend.can_pick_place(draw, settings["draw_staging"]):
            raise TileSelectionError("Draw tile is not reachable")
        capture("before")
        if video:
            writer = cv2.VideoWriter(
                str(output / "turn.mp4"),
                cv2.VideoWriter_fourcc(*"mp4v"),
                20,
                (width, height),
            )
            if not writer.isOpened():
                raise RuntimeError("Video encoder unavailable")
        move(2, settings["draw_staging"], "draw")
        state.confirm_draw(2)
        if auto:
            confirm(EventType.DRAW_CONFIRMED, draw.tile_type)
            snapshot = tracker.snapshot()
            report["self_draw_hu"] = can_hu(snapshot)
            if report["self_draw_hu"]:
                confirm(
                    EventType.HU_CONFIRMED, source_event_id=snapshot.last_draw.event_id
                )
                phase = "self-draw Hu"
                capture("draw")
                report.update(success=True, outcome="self_draw_hu")
                return report
        capture("draw")
        eligible = [
            t
            for t in OraclePerception(scene).observe()
            if t.identity in state.hand and t.identity in {0, 1, 2}
        ]
        if auto:
            reachable = {}
            for tile_type in sorted({tile.tile_type for tile in eligible}):
                try:
                    tile, _ = coordinator.select_tile(
                        eligible, tile_type, settings["discard_target"], "left"
                    )
                except TileSelectionError:
                    continue
                if tile.identity != 2 and not backend.can_pick_place(
                    next(tile for tile in eligible if tile.identity == 2),
                    initial_poses[tile.identity, :3],
                ):
                    continue
                reachable[tile_type] = tile
            scores = rank_discards(tracker.snapshot(), list(reachable))
            if not scores:
                raise TileSelectionError("No reachable discard in the practice slots")
            discard_type = scores[0]["tile"]
            report["decision"] = {"discard": discard_type, "ranked_candidates": scores}
            selected = reachable[discard_type]
        else:
            selected, _ = coordinator.select_tile(
                eligible, discard_type, settings["discard_target"], "left"
            )
        move(selected.identity, settings["discard_target"], "discard")
        state.confirm_discard(selected.identity)
        if auto:
            confirm(EventType.DISCARD_CONFIRMED, selected.tile_type)
        capture("discard")
        if selected.identity != 2:
            move(2, initial_poses[selected.identity, :3], "insert_drawn_tile")
            capture("insert_drawn_tile")
        state.finish()
        phase = "complete"
        final_counts = Counter(cfg["tile_identities"][i] for i in state.hand)
        expected = initial_counts.copy()
        expected[settings["draw_type"]] += 1
        expected[discard_type] -= 1
        final_poses = np.array([scene.tile_pose(i) for i in range(cfg["count"])])
        discard_error = float(
            np.linalg.norm(
                final_poses[selected.identity, :2]
                - np.array(settings["discard_target"][:2])
            )
        )
        if selected.identity != 2:
            hand_error = float(
                np.linalg.norm(
                    final_poses[2, :2] - initial_poses[selected.identity, :2]
                )
            )
        else:
            hand_error = 0.0
        retained = initial_hand - {selected.identity}
        retained_errors = {
            i: float(np.linalg.norm(final_poses[i, :3] - initial_poses[i, :3]))
            for i in retained
        }
        report.update(
            success=bool(
                not expect_refusal
                and final_counts == +expected
                and len(state.hand) == hand_size
                and discard_error < 0.015
                and hand_error < 0.015
                and max_bystander < 0.002
                and max(retained_errors.values(), default=0) < 0.002
            ),
            discarded_instance=selected.identity,
            discard_error_m=discard_error,
            drawn_hand_slot_error_m=hand_error,
            hand_types_before=dict(initial_counts),
            hand_types_after=dict(final_counts),
            retained_tile_errors_m=retained_errors,
            max_nonselected_displacement_m=max_bystander,
        )
        if auto and report["success"]:
            # The practice fixture plays one seat with no responding opponents.
            confirm(
                EventType.NO_CLAIM_CONFIRMED,
                source_event_id=tracker.snapshot().last_discard.event_id,
            )
    except TileSelectionError as exc:
        unchanged = bool(
            scene.data.time == baseline_time
            and np.array_equal(scene.data.qpos, baseline_qpos)
            and np.array_equal(scene.data.ctrl, baseline_ctrl)
        )
        report.update(
            success=bool(expect_refusal and unchanged),
            refused=True,
            reason=str(exc),
            robot_state_unchanged=unchanged,
        )
    except (ValueError, RuntimeError) as exc:
        report.update(success=False, error=str(exc))
    finally:
        report.update(
            phase=state.phase,
            hand_history=state.history,
            final_hand_instances=sorted(state.hand),
            discard_instances=state.discards,
            physical_tile_count=cfg["count"],
            wall_seconds=time.perf_counter() - start,
            simulation_seconds=scene.data.time - baseline_time,
        )
        if auto:
            events = tracker.event_history()
            report.update(
                outcome=report.get(
                    "outcome", "discard" if report.get("success") else "incomplete"
                ),
                events=[asdict(event) for event in events],
                game_state=asdict(tracker.snapshot()),
                replay_matches=GameStateTracker.replay(events).snapshot()
                == tracker.snapshot(),
            )
            (output / "events.jsonl").write_text(
                "".join(json.dumps(event) + "\n" for event in report["events"])
            )
        (output / "result.json").write_text(json.dumps(report, indent=2) + "\n")
        try:
            if not rendering_failed:
                capture("after")
            if auto and not rendering_failed and (writer is not None or not headless):
                frame = image()
                if writer is not None and writer.isOpened():
                    for _ in range(30):
                        writer.write(frame)
                if not headless:
                    cv2.imshow("Mahjong draw and discard turn", frame)
                    cv2.waitKey(1500)
        finally:
            if writer is not None:
                writer.release()
            if not headless:
                cv2.destroyAllWindows()
            scene.close()
        print(json.dumps(report, indent=2), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--hand-size", type=int, choices=[13, 16], default=16)
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument("--discard")
    choice.add_argument(
        "--auto",
        action="store_true",
        help="Check Hu and choose a discard automatically",
    )
    parser.add_argument("--seed", type=int, default=21)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--video", action="store_true")
    parser.add_argument(
        "--physics-only", action="store_true", help="Run without rendering or video"
    )
    parser.add_argument("--output-dir", default="outputs/playing_turn")
    args = parser.parse_args()
    if args.auto and args.hand_size != 16:
        parser.error("--auto requires --hand-size 16")
    if args.physics_only and args.video:
        parser.error("--physics-only cannot be combined with --video")
    result = run_turn(
        args.hand_size,
        args.discard or "1m",
        args.seed,
        args.output_dir,
        args.video,
        args.headless or args.physics_only,
        auto=args.auto,
        render=not args.physics_only,
    )
    if not result["success"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
