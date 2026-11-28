"""Render and settle normal Mahjong table arrangements, with no manipulation claims."""

import argparse
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from xlerobot_mahjong.layouts import table_config
from xlerobot_mahjong.scene import Scene


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--variant", choices=["taiwanese", "riichi"], default="taiwanese"
    )
    parser.add_argument(
        "--stage", choices=["walls", "dealt", "playing"], default="playing"
    )
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--seed", type=int, default=21)
    parser.add_argument(
        "--seconds", type=float, default=10, help="How long the preview window stays open"
    )
    args = parser.parse_args()
    cfg = table_config(args.variant, args.stage, args.seed)
    scene = Scene(cfg)
    initial = np.array([scene.tile_pose(i)[:3] for i in range(cfg["count"])])
    scene.step(3)
    final = np.array([scene.tile_pose(i)[:3] for i in range(cfg["count"])])
    delta = np.linalg.norm(final - initial, axis=1)
    outside = scene.outside_workspace()
    if outside or delta.max() > 0.003:
        raise RuntimeError(
            f"Layout unstable or outside table: max displacement {delta.max()}, outside {outside}"
        )
    out = Path("outputs/table_layouts") / f"{args.variant}_{args.stage}"
    out.mkdir(parents=True, exist_ok=True)
    for camera in ["overhead", "front", "player"]:
        rgb = scene.rgb(camera, width=900, height=900 if camera == "overhead" else 675)
        if not cv2.imwrite(
            str(out / (camera + ".png")), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        ):
            raise RuntimeError("Image write failed")
    placements = cfg["table_fixture"]["placements"]
    result = {
        "success": True,
        "variant": args.variant,
        "stage": args.stage,
        "physical_tiles": cfg["count"],
        "zones": dict(Counter(p["zone"] for p in placements)),
        "max_settling_displacement_m": float(delta.max()),
        "max_final_joint_speed": float(np.max(np.abs(scene.data.qvel))),
        "outside_workspace": outside,
        "note": cfg["table_fixture"]["note"],
        "placements": [
            {**p, "final_pose": scene.tile_pose(i).tolist()}
            for i, p in enumerate(placements)
        ],
    }
    (out / "scene.json").write_text(json.dumps(result, indent=2))
    print(
        json.dumps({k: v for k, v in result.items() if k != "placements"}, indent=2),
        flush=True,
    )
    if not args.headless:
        from xlerobot_mahjong.viewer import preview

        preview(scene, args.seconds)
    scene.close()


if __name__ == "__main__":
    main()
