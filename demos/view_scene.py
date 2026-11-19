import argparse
import json
import time
from pathlib import Path

import cv2

from xlerobot_mahjong.scene import Scene


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--headless", action="store_true")
    p.add_argument("--seconds", type=float, default=3)
    p.add_argument("--arms", type=int, default=0, choices=[0, 1, 2])
    p.add_argument("--output", default="outputs/checkpoint1.png")
    args = p.parse_args()
    s = Scene(arms=args.arms)
    start = time.perf_counter()
    s.step(args.seconds)
    physics = time.perf_counter() - start
    poses = [s.tile_pose(i).tolist() for i in range(s.config["count"])]
    expected = s.config["tile_size"][2] / 2
    assert all(abs(q[2] - expected) < 0.002 for q in poses), poses
    t = time.perf_counter()
    rgb = s.rgb()
    render = time.perf_counter() - t
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    assert cv2.imwrite(str(out), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    report = {
        "success": True,
        "tile_poses": poses,
        "simulation_seconds": s.data.time,
        "physics_wall_seconds": physics,
        "first_render_seconds": render,
        "contacts": s.data.ncon,
        "rgb_shape": rgb.shape,
        "mujoco_version": __import__("mujoco").__version__,
    }
    out.with_suffix(".json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    if not args.headless:
        from xlerobot_mahjong.viewer import preview

        preview(s, args.seconds)
    s.close()


if __name__ == "__main__":
    main()
