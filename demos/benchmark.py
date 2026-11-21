"""Deterministic small-workspace benchmark. Not a general grasp robustness estimate."""

import contextlib
import io
import json
import os
import resource
import subprocess
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from demos.single_arm_pick_place import run
from xlerobot_mahjong.perception import CameraCalibration, VisionPerception
from xlerobot_mahjong.scene import Scene


def main():
    output = Path("outputs/benchmark")
    output.mkdir(parents=True, exist_ok=True)
    samples = []
    stop = threading.Event()

    def sample_gpu():
        while not stop.is_set():
            p = subprocess.run(
                [
                    "nvidia-smi",
                    "-i",
                    os.environ.get("MUJOCO_EGL_DEVICE_ID", "0"),
                    "--query-gpu=utilization.gpu,memory.used",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
            )
            try:
                samples.append(list(map(float, p.stdout.strip().split(","))))
            except ValueError:
                pass
            stop.wait(0.2)

    thread = threading.Thread(target=sample_gpu)
    thread.start()
    wall = time.perf_counter()
    cpu = time.process_time()
    report = {"physics": [], "trials": []}
    try:
        for arms in [0, 1, 2]:
            s = Scene(arms=arms)
            t = time.perf_counter()
            s.step(10)
            dt = time.perf_counter() - t
            report["physics"].append(
                {
                    "arms": arms,
                    "sim_seconds": 10,
                    "wall_seconds": dt,
                    "steps_per_second": 5000 / dt,
                }
            )
            if arms == 0:
                times = []
                for _ in range(31):
                    t = time.perf_counter()
                    s.rgb()
                    times.append(time.perf_counter() - t)
                first = s.data.time
                begin = time.perf_counter()
                for _ in range(90):
                    s.step(1 / 30)
                    s.rgb()
                report["physics_with_rgb"] = {
                    "simulation_seconds": s.data.time - first,
                    "wall_seconds": time.perf_counter() - begin,
                    "frames": 90,
                }
                report["rgb"] = {
                    "width": 640,
                    "height": 480,
                    "first_frame_seconds": times[0],
                    "mean_warm_frame_seconds": float(np.mean(times[1:])),
                }
                cal = CameraCalibration.from_mujoco(s.model, s.data)
                detected = VisionPerception(cal).observe(s.rgb())
                report["vision"] = {
                    "detected": len(detected),
                    "errors_m": {
                        d.identity: float(
                            np.linalg.norm(d.position[:2] - s.tile_pose(d.identity)[:2])
                        )
                        for d in detected
                    },
                    "yaw_errors_rad": {
                        d.identity: float(
                            abs(
                                (
                                    2 * np.arctan2(d.quaternion[3], d.quaternion[0])
                                    - 2
                                    * np.arctan2(
                                        s.tile_pose(d.identity)[6],
                                        s.tile_pose(d.identity)[3],
                                    )
                                    + np.pi / 2
                                )
                                % np.pi
                                - np.pi / 2
                            )
                        )
                        for d in detected
                    },
                }
                for camera in ["front", "overhead"]:
                    cv2.imwrite(
                        str(output / (camera + ".png")),
                        cv2.cvtColor(s.rgb(camera), cv2.COLOR_RGB2BGR),
                    )
            if arms == 2:
                for side in ["left", "right"]:
                    cv2.imwrite(
                        str(output / (side + "_wrist.png")),
                        cv2.cvtColor(s.rgb(side + "_wrist_cam"), cv2.COLOR_RGB2BGR),
                    )
            s.close()
        for task, mode, seeds in [
            ("relocate", "oracle", range(21, 26)),
            ("dual_sort", "oracle", range(21, 24)),
            ("relocate", "vision", range(21, 24)),
            ("row", "oracle", range(21, 24)),
        ]:
            for seed in seeds:
                trial_dir = output / f"{task}_{mode}_{seed}"
                t = time.perf_counter()
                with contextlib.redirect_stdout(io.StringIO()):
                    result = run(
                        argv=[
                            "--headless",
                            "--task",
                            task,
                            "--mode",
                            mode,
                            "--seed",
                            str(seed),
                            "--output-dir",
                            str(trial_dir),
                        ]
                    )
                result["whole_trial_wall_seconds"] = time.perf_counter() - t
                report["trials"].append(result)
                print(task, mode, seed, result["success"], flush=True)
        results = [r for trial in report["trials"] for r in trial["results"]]
        report["summary"] = {
            "trials": len(report["trials"]),
            "successful_trials": sum(t["success"] for t in report["trials"]),
            "attempts": len(results),
            "grasp_successes": sum(r["grasp_success"] for r in results),
            "placement_successes": sum(r["placement_success"] for r in results),
            "max_placement_error_m": max(
                r.get("position_error_m", float("inf")) for r in results
            ),
            "forbidden_collision_steps": sum(
                r.get("forbidden_collision_steps", 0) for r in results
            ),
            "joint_limit_violation_steps": sum(
                r.get("joint_limit_violation_steps", 0) for r in results
            ),
        }
    finally:
        stop.set()
        thread.join()
        elapsed = time.perf_counter() - wall
        report["resources"] = {
            "wall_seconds": elapsed,
            "process_cpu_seconds": time.process_time() - cpu,
            "process_cpu_percent_one_core": 100 * (time.process_time() - cpu) / elapsed,
            "peak_process_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            / 1024,
            "gpu_samples": samples,
            "gpu_peak_total_memory_mib": max((s[1] for s in samples), default=None),
            "gpu_peak_utilization_percent": max((s[0] for s in samples), default=None),
            "note": "GPU memory is whole-device usage including desktop. Sampling interval 0.2 s, short peaks can be missed. CPU percent refers to one logical core.",
        }
        (output / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report["summary"], indent=2))
    if report["summary"]["successful_trials"] != report["summary"]["trials"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
