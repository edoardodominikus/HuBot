"""Requested Mahjong faces selected with oracle observations, then physically moved."""

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import yaml

from xlerobot_mahjong.manipulation import MujocoRobotBackend, OraclePerception
from xlerobot_mahjong.perception import CameraCalibration
from xlerobot_mahjong.planning import TaskCoordinator, TileSelectionError
from xlerobot_mahjong.scene import ROOT, Scene


def definitions():
    return yaml.safe_load((ROOT / "configs/tile_selection.yaml").read_text())


def run_case(name, case, output_dir, seed=21, video=False, headless=True):
    cfg = yaml.safe_load((ROOT / "configs/simulation.yaml").read_text())
    cfg.update(mahjong_faces=True, tile_identities=case["tile_types"])
    cfg["tile_poses"] = []
    rng = np.random.default_rng(seed)
    for i, xy in enumerate(definitions()["slots"]):
        xy = case.get("xy_overrides", {}).get(i, xy)
        xy = np.array(xy) + rng.uniform(-0.001, 0.001, 2)
        cfg["tile_poses"].append([*xy, 0.009, 1, 0, 0, 0])
    scene = Scene(cfg, arms=2)
    scene.step(0.7)
    initial = np.array([scene.tile_pose(i) for i in range(cfg["count"])])
    initial_qpos = scene.data.qpos.copy()
    initial_ctrl = scene.data.ctrl.copy()
    initial_time = scene.data.time
    folder = Path(output_dir) / name
    folder.mkdir(parents=True, exist_ok=True)
    backends = {side: MujocoRobotBackend(scene, side) for side in ["left", "right"]}
    coordinator = TaskCoordinator(backends)
    side = case["arm"]
    target = [-0.04, -0.205 if side == "left" else 0.205, 0.008]
    report = {
        "case": name,
        "perception": "oracle",
        "request": case["request"],
        "requested_arm": side,
        "seed": seed,
        "tile_types": case["tile_types"],
        "target": target,
        "expected_refusal": bool(case.get("expected_refusal", False)),
    }
    selected = None
    writer = None
    max_bystander = 0.0
    last_frame = -1.0
    width, height = 960, 720

    def annotated(camera="front"):
        rgb = scene.rgb(camera, width=width, height=height)
        image = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        caption = f"ORACLE | request {case['request']} | {side} arm | selected " + (
            "none" if selected is None else f"tile_{selected.identity}"
        )
        cv2.putText(
            image,
            caption,
            (12, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (240, 240, 240),
            2,
            cv2.LINE_AA,
        )
        calibration = CameraCalibration.from_mujoco(
            scene.model, scene.data, camera, width, height
        )
        for i, tile_type in enumerate(case["tile_types"]):
            world = scene.tile_pose(i)[:3] + [0, 0, 0.012]
            uv = np.rint(calibration.world_to_pixel([world])[0]).astype(int)
            color = (
                (40, 220, 255)
                if selected is not None and i == selected.identity
                else (220, 220, 220)
            )
            if 0 <= uv[0] < width and 35 <= uv[1] < height:
                cv2.circle(image, tuple(uv), 10, color, 2)
                cv2.putText(
                    image,
                    f"{i}:{tile_type}",
                    tuple(uv + [12, -5]),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    color,
                    1,
                    cv2.LINE_AA,
                )
        return image

    def on_step():
        nonlocal max_bystander, last_frame
        if selected is not None:
            for i in range(cfg["count"]):
                if i != selected.identity:
                    max_bystander = max(
                        max_bystander,
                        float(np.linalg.norm(scene.tile_pose(i)[:3] - initial[i, :3])),
                    )
        if scene.data.time - last_frame < 1 / 20:
            return
        last_frame = scene.data.time
        if writer is not None or not headless:
            image = annotated()
            if writer is not None:
                writer.write(image)
            if not headless:
                cv2.imshow("Requested Mahjong tile, oracle selection", image)
                if cv2.waitKey(1) & 255 in (ord("q"), 27):
                    raise KeyboardInterrupt
                time.sleep(1 / 20)

    for backend in backends.values():
        backend.record_frame = on_step
    start = time.perf_counter()
    try:
        try:
            selected, assigned = coordinator.select_tile(
                OraclePerception(scene).observe(), case["request"], target, side
            )
            report.update(
                selected_instance=selected.identity, selected_type=selected.tile_type
            )
            cv2.imwrite(str(folder / "before.png"), annotated("overhead"))
            if video:
                writer = cv2.VideoWriter(
                    str(folder / "selection.mp4"),
                    cv2.VideoWriter_fourcc(*"mp4v"),
                    20,
                    (width, height),
                )
                if not writer.isOpened():
                    raise RuntimeError("Video encoder could not open output")
            result = coordinator.select_and_execute(
                OraclePerception(scene).observe(), case["request"], target, side
            )
            report["manipulation"] = result
            final = scene.tile_pose(selected.identity)
            expected = case.get("expected_instance")
            matching_selection = selected.tile_type == case["request"] and (
                expected is None or selected.identity == expected
            )
            error = float(np.linalg.norm(final[:2] - np.array(target)[:2]))
            report.update(
                max_nonselected_displacement_m=max_bystander,
                final_selected_pose=final.tolist(),
                final_error_m=error,
            )
            report["success"] = bool(
                not report["expected_refusal"]
                and matching_selection
                and result["grasp_success"]
                and result["placement_success"]
                and error < 0.015
                and max_bystander < 0.002
                and result["forbidden_collision_steps"] == 0
                and result["joint_limit_violation_steps"] == 0
            )
        except TileSelectionError as exc:
            unchanged = bool(
                scene.data.time == initial_time
                and np.array_equal(scene.data.qpos, initial_qpos)
                and np.array_equal(scene.data.ctrl, initial_ctrl)
            )
            report.update(
                selected_instance=None,
                refused=True,
                reason=str(exc),
                robot_state_unchanged=unchanged,
                success=bool(report["expected_refusal"] and unchanged),
            )
        except ValueError as exc:
            report.update(success=False, error=str(exc))
        cv2.imwrite(str(folder / "after.png"), annotated("overhead"))
        report.update(
            wall_seconds=time.perf_counter() - start,
            simulation_seconds=scene.data.time - initial_time,
        )
        (folder / "result.json").write_text(json.dumps(report, indent=2))
        print(json.dumps(report, indent=2), flush=True)
    finally:
        if writer is not None:
            writer.release()
        if not headless:
            cv2.destroyAllWindows()
        scene.close()
    return report


def main():
    cases = definitions()["cases"]
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", choices=["all", *cases], default="all")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--video", action="store_true")
    parser.add_argument("--seed", type=int, default=21)
    parser.add_argument("--output-dir", default="outputs/tile_selection")
    args = parser.parse_args()
    results = [
        run_case(name, case, args.output_dir, args.seed, args.video, args.headless)
        for name, case in cases.items()
        if args.case in ["all", name]
    ]
    summary = {
        "perception": "oracle",
        "cases": len(results),
        "passed": sum(r["success"] for r in results),
        "physical_placements": sum(
            r.get("manipulation", {}).get("placement_success", False) for r in results
        ),
        "expected_refusals_passed": sum(
            r.get("refused", False) and r["success"] for r in results
        ),
        "results": results,
    }
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    if summary["passed"] != summary["cases"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
