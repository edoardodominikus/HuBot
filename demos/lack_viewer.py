"""Interactive MuJoCo viewer of the dual-arm LACK table with the D435i rig.

Default: the Taiwanese 144-tile table (configs/lack_taiwanese.yaml). With
--layout lack13: the earlier 13-tile, 136-tile layout from configs/lack_d435i.yaml.
Both SO-101 arms parked, the scanned 22 x 30 x 14 mm tiles, and a live
simulated D435i RGB + depth window.

Viewer controls (MuJoCo native window):
  left drag: orbit · right drag: pan · scroll: zoom
  double-click a body to select it, then Ctrl + right drag to push it
  (Ctrl + left drag to rotate it). Right panel "Control" sliders move the arms.
  Tab / Shift-Tab hide the panels.
D435i window: q or Esc closes everything.
"""

import argparse
import time

import cv2
import mujoco
import mujoco.viewer
import numpy as np
import yaml

from demos.lack_d435i import configure_rig
from demos.lack_upright_grip import trial_scene
from xlerobot_mahjong.scene import ROOT

RGBD_TITLE = "Simulated D435i: RGB | depth (q to quit)"


def depth_colour(depth, near, far):
    scaled = np.clip((depth - near) / (far - near), 0, 1)
    colour = cv2.applyColorMap((255 * (1 - scaled)).astype(np.uint8), cv2.COLORMAP_TURBO)
    colour[(depth <= 0) | (depth > far)] = 0
    return colour


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--no-rgbd", action="store_true", help="Skip the D435i window")
    parser.add_argument("--rgbd-fps", type=float, default=10)
    parser.add_argument("--layout", choices=("taiwanese", "lack13"), default="taiwanese")
    args = parser.parse_args()

    rig = yaml.safe_load((ROOT / "configs/lack_d435i.yaml").read_text())
    if args.layout == "taiwanese":
        from demos.lack_taiwanese import taiwanese_scene

        scene, _ = taiwanese_scene(rig=rig)
    else:
        scene, _, _ = trial_scene(
            rig["hand_row_inward_cm"],
            0,
            dual=True,
            configure=lambda cfg: configure_rig(cfg, rig),
            near_wall_shift_cm=rig["near_wall_shift_cm"],
            right_wall_shift_cm=rig["right_wall_shift_cm"],
        )
    model, data = scene.model, scene.data
    width, height = rig["rgb"]["resolution"]
    near, far = rig["depth"]["min_z_m"], 0.9
    renderer = None if args.no_rgbd else mujoco.Renderer(model, height, width)

    viewer = mujoco.viewer.launch_passive(model, data)
    with viewer.lock():
        viewer.cam.lookat[:] = [-0.05, 0, 0.02]
        viewer.cam.distance = 0.95
        viewer.cam.azimuth = 180
        viewer.cam.elevation = -38
    print(__doc__, flush=True)
    wall_start, sim_start = time.monotonic(), data.time
    next_rgbd = 0.0
    try:
        while viewer.is_running():
            target = sim_start + (time.monotonic() - wall_start)
            with viewer.lock():
                # Real-time stepping.
                while data.time < target:
                    mujoco.mj_step(model, data)
                    if time.monotonic() - wall_start > target - sim_start + 0.05:
                        break  # fall behind gracefully instead of freezing the UI
            viewer.sync()
            if renderer is not None and time.monotonic() >= next_rgbd:
                next_rgbd = time.monotonic() + 1 / args.rgbd_fps
                with viewer.lock():
                    renderer.update_scene(data, camera="rgbd")
                    rgb = renderer.render().copy()
                    renderer.enable_depth_rendering()
                    renderer.update_scene(data, camera="rgbd")
                    depth = renderer.render().copy()
                    renderer.disable_depth_rendering()
                panel = np.hstack(
                    [cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), depth_colour(depth, near, far)]
                )
                cv2.imshow(RGBD_TITLE, panel)
                if cv2.waitKey(1) & 255 in (ord("q"), 27):
                    break
            else:
                time.sleep(0.002)
            if data.time < target - 0.5:  # resync after a pause or slow frame
                wall_start, sim_start = time.monotonic(), data.time
    finally:
        viewer.close()
        if renderer is not None:
            renderer.close()
            cv2.destroyAllWindows()
        scene.close()


if __name__ == "__main__":
    main()
