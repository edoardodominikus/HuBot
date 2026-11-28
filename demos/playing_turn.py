"""One ordinary draw then discard turn, with physically verified tile replacement."""

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import yaml

from xlerobot_mahjong.manipulation import MujocoRobotBackend, OraclePerception
from xlerobot_mahjong.planning import TaskCoordinator, TileSelectionError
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
):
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
    output = Path(output_dir) / f"hand{hand_size}_discard_{discard_type}"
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
    width, height = 960, 720

    def image(camera="front"):
        frame = cv2.cvtColor(
            scene.rgb(camera, width=width, height=height), cv2.COLOR_RGB2BGR
        )
        text = f"ORACLE | {phase} | hand {len(state.hand)} | draw {settings['draw_type']} | discard {discard_type}"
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
            result["placement_success"]
            and result["forbidden_collision_steps"] == 0
            and result["joint_limit_violation_steps"] == 0
        ):
            raise RuntimeError(f"{label} failed physical verification")
        active = None

    start = time.perf_counter()
    try:
        # Validate the user's request in the reachable work slots before drawing.
        eligible = [
            t for t in OraclePerception(scene).observe() if t.identity in {0, 1, 2}
        ]
        coordinator.select_tile(
            eligible, discard_type, settings["discard_target"], "left"
        )
        draw = next(t for t in eligible if t.identity == 2)
        if not backend.can_pick_place(draw, settings["draw_staging"]):
            raise TileSelectionError("Draw tile is not reachable")
        cv2.imwrite(str(output / "before.png"), image("overhead"))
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
        cv2.imwrite(str(output / "draw.png"), image("overhead"))
        eligible = [
            t
            for t in OraclePerception(scene).observe()
            if t.identity in state.hand and t.identity in {0, 1, 2}
        ]
        selected, _ = coordinator.select_tile(
            eligible, discard_type, settings["discard_target"], "left"
        )
        move(selected.identity, settings["discard_target"], "discard")
        state.confirm_discard(selected.identity)
        cv2.imwrite(str(output / "discard.png"), image("overhead"))
        if selected.identity != 2:
            move(2, initial_poses[selected.identity, :3], "insert_drawn_tile")
            cv2.imwrite(str(output / "insert_drawn_tile.png"), image("overhead"))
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
        cv2.imwrite(str(output / "after.png"), image("overhead"))
        (output / "result.json").write_text(json.dumps(report, indent=2))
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
    parser.add_argument("--discard", default="1m")
    parser.add_argument("--seed", type=int, default=21)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--video", action="store_true")
    parser.add_argument("--output-dir", default="outputs/playing_turn")
    args = parser.parse_args()
    result = run_turn(
        args.hand_size,
        args.discard,
        args.seed,
        args.output_dir,
        args.video,
        args.headless,
    )
    if not result["success"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
