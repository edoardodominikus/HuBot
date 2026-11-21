import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import yaml

from xlerobot_mahjong.manipulation import MujocoRobotBackend, OraclePerception
from xlerobot_mahjong.perception import CameraCalibration, VisionPerception
from xlerobot_mahjong.planning import TaskCoordinator
from xlerobot_mahjong.scene import ROOT, Scene


def run(dual=False, argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--output-dir", default="outputs")
    p.add_argument("--headless", action="store_true")
    p.add_argument("--video", action="store_true")
    p.add_argument("--seed", type=int, default=21)
    p.add_argument("--mode", choices=["oracle", "vision"], default="oracle")
    p.add_argument(
        "--task",
        choices=["relocate", "dual_sort", "row"],
        default="dual_sort" if dual else "relocate",
    )
    args = p.parse_args(argv)
    task = yaml.safe_load((ROOT / "configs/tasks.yaml").read_text())[args.task]
    dual = task["arms"] == 2
    s = Scene(arms=task["arms"])
    # Configured initial scene, set only before the first physics step.
    locations = task["initial_xy"]
    rng = np.random.default_rng(args.seed)
    for i, xy in enumerate(locations):
        jitter = rng.uniform(-0.001, 0.001, 2)
        yaw = (
            np.arctan2(xy[1] + 0.14, xy[0] + 0.26)
            if task.get("align_radial") and i < 2
            else 0.0
        )
        s.set_tile_pose(
            i, [*(np.array(xy) + jitter), 0.009, np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        )
    s.step(0.5)
    stem = (
        "dual_arm_sort"
        if dual
        else "row"
        if args.task == "row"
        else "single_arm_pick_place"
    ) + ("_vision" if args.mode == "vision" else "")
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    writer = (
        cv2.VideoWriter(
            str(out / (stem + ".mp4")), cv2.VideoWriter_fourcc(*"mp4v"), 30, (640, 480)
        )
        if args.video
        else None
    )
    viewer = not args.headless
    last = [-1.0]

    def record():
        if s.data.time - last[0] < 1 / 30:
            return
        last[0] = s.data.time
        if writer:
            writer.write(cv2.cvtColor(s.rgb("front"), cv2.COLOR_RGB2BGR))
        if viewer:
            from xlerobot_mahjong.viewer import TITLE

            cv2.imshow(TITLE, cv2.cvtColor(s.rgb("front"), cv2.COLOR_RGB2BGR))
            if cv2.waitKey(1) & 255 in (ord("q"), 27):
                raise KeyboardInterrupt
            time.sleep(1 / 30)

    backends = {
        name: MujocoRobotBackend(s, name)
        for name in (["left", "right"] if dual else ["left"])
    }
    for b in backends.values():
        b.record_frame = record
    coordinator = TaskCoordinator(backends)
    if args.mode == "vision":
        for name, b in backends.items():
            b.arm.move_joints(
                [0.8 if name == "left" else -0.8, -0.6, 0.8, 0.9, 0, 1.2], 1.5
            )
    start = time.perf_counter()
    results = []
    observations = (
        OraclePerception(s).observe()
        if args.mode == "oracle"
        else VisionPerception(CameraCalibration.from_mujoco(s.model, s.data)).observe(
            s.rgb()
        )
    )
    observed = {tile.identity: tile for tile in observations}
    try:
        for move in task["moves"]:
            i = move["tile"]
            side = move["arm"]
            target = move["target"]
            try:
                if i not in observed:
                    raise ValueError("Tile not detected in selected perception mode")
                result = coordinator.execute(observed[i], target, side)
            except ValueError as e:
                result = {
                    "tile": i,
                    "arm": side,
                    "grasp_success": False,
                    "placement_success": False,
                    "error": str(e),
                }
            print(json.dumps(result), flush=True)
            results.append(result)
        for result in results:
            if "final_pose" in result:
                final = s.tile_pose(result["tile"])
                target = next(
                    m["target"] for m in task["moves"] if m["tile"] == result["tile"]
                )
                error = float(np.linalg.norm(final[:2] - np.array(target)[:2]))
                result.update(
                    final_pose=final.tolist(),
                    position_error_m=error,
                    placement_success=bool(
                        result["grasp_success"]
                        and error < 0.015
                        and abs(final[2] - 0.008) < 0.003
                    ),
                )
                if args.task == "row":
                    yaw = 2 * np.arctan2(final[6], final[3])
                    result["yaw_error_rad"] = float(abs(yaw))
                    result["placement_success"] = bool(
                        result["placement_success"] and abs(yaw) < np.deg2rad(5)
                    )
        cv2.imwrite(
            str(out / (stem + ".png")), cv2.cvtColor(s.rgb("front"), cv2.COLOR_RGB2BGR)
        )
        report = {
            "mode": args.mode,
            "task": args.task,
            "seed": args.seed,
            "success": all(
                r["placement_success"] and r.get("forbidden_collision_steps", 0) == 0
                for r in results
            ),
            "results": results,
            "simulation_seconds": s.data.time,
            "wall_seconds": time.perf_counter() - start,
        }
        (out / (stem + ".json")).write_text(json.dumps(report, indent=2))
        print(json.dumps(report, indent=2))
    finally:
        if viewer:
            cv2.destroyAllWindows()
        if writer:
            writer.release()
        s.close()
    return report


if __name__ == "__main__":
    if not run()["success"]:
        raise SystemExit(1)
