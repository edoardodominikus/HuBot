"""Compare how a cube settles from two heights on the empty LACK rig."""

import json
from pathlib import Path
from xml.etree.ElementTree import SubElement

import mujoco
import numpy as np

from demos.lack_d435i import create_scene
from demos.lack_setup import save_rgb

HALF_SIZE_M = 0.02
CENTRE_XY_M = (0.0, 0.0)
DROP_GAPS_M = (0.005, 0.050)
SETTLE_SECONDS = 0.75
OUTPUT_DIR = Path("outputs/block_drop")


def add_block(worldbody):
    x, y = CENTRE_XY_M
    block = SubElement(
        worldbody, "body", name="block", pos=f"{x} {y} {HALF_SIZE_M + 0.002}"
    )
    SubElement(block, "freejoint", name="block_free")
    SubElement(
        block,
        "geom",
        name="block_collision",
        type="box",
        size=f"{HALF_SIZE_M} {HALF_SIZE_M} {HALF_SIZE_M}",
        mass="0.035",
        rgba="0.15 0.47 0.90 1",
    )


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    scene, _, _ = create_scene(empty=True, add_objects=add_block)
    try:
        joint = scene.model.joint("block_free")
        pose_addr = joint.qposadr.item()
        speed_addr = joint.dofadr.item()
        parked_state = scene.data.qpos.copy()
        parked_controls = scene.data.ctrl.copy()
        results = []
        for trial, gap in enumerate(DROP_GAPS_M, start=1):
            mujoco.mj_resetData(scene.model, scene.data)
            scene.data.qpos[:] = parked_state
            scene.data.ctrl[:] = parked_controls
            initial_xyz = [*CENTRE_XY_M, HALF_SIZE_M + gap]
            scene.data.qpos[pose_addr : pose_addr + 7] = [*initial_xyz, 1, 0, 0, 0]
            mujoco.mj_forward(scene.model, scene.data)
            scene.step(SETTLE_SECONDS)
            final_xyz = scene.data.body("block").xpos.copy()
            speed = np.linalg.norm(scene.data.qvel[speed_addr : speed_addr + 3])
            results.append(
                {
                    "trial": trial,
                    "release_gap_m": gap,
                    "initial_xyz_m": initial_xyz,
                    "final_xyz_m": final_xyz.tolist(),
                    "final_speed_m_s": float(speed),
                }
            )

            rgb, depth = scene.rgbd("rgbd", width=848, height=480)
            save_rgb(OUTPUT_DIR / f"trial_{trial}_rgb.png", rgb)
            np.save(OUTPUT_DIR / f"trial_{trial}_depth_m.npy", depth)
        report = json.dumps(results, indent=2)
        (OUTPUT_DIR / "report.json").write_text(report + "\n")
        print(report)
    finally:
        scene.close()


if __name__ == "__main__":
    main()
