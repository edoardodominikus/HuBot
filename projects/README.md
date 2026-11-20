# Simulation experiment handoff

Use the empty IKEA LACK rig to test objects, camera views, and motion with two virtual SO-101 arms. Run the commands in this guide from the root of the testbed checkout.

## Set up the rig

```bash
bash scripts/setup.sh
bash jobs/lack_d435i.sh --empty
```

Open `outputs/lack_empty/rig_overview.png` to see both arms and the D435i. The same folder contains `rgb.png`, `depth_aligned.png`, and `report.json` with the camera calibration. Run `bash jobs/lack_d435i.sh` for the original Mahjong layout.

For a machine without a display, install OSMesa with `sudo apt install libosmesa6` and run the preview on the CPU with `env -u DISPLAY -u CUDA_VISIBLE_DEVICES bash jobs/lack_d435i.sh --empty`.

## Put an object on the table

Start with [the block example](block_drop.py). Its `add_block` function adds a MuJoCo body before the scene is compiled. Pass your own function to `create_scene(empty=True, add_objects=your_function)` to build a scene for your experiment.

1. Pick the position in metres. The origin is the centre of the tabletop at its surface. Positive X points away from the edge with the arms, positive Y points toward the left arm, and positive Z points up.
2. Set the shape and size. MuJoCo box sizes are half lengths. The example cube is 4 cm across, so its half lengths are `0.02 0.02 0.02`. To place it at the centre with a 2 mm gap, use `pos="0 0 0.022"`.
3. Give the body, joint, and geometry unique names. The `freejoint` lets gravity and contacts move the cube. Set a mass in kilograms and add the geometry to the body. To place several items, add one named body per item in your function.
4. Check the footprint in the overview and the RGB view. The tabletop extends from `-0.275` to `0.275` m on both X and Y. Leave enough room for the whole item and check that it starts clear of the arms and other objects.

## Run the example experiment

```bash
.venv/bin/python -m projects.block_drop
```

For headless CPU rendering with OSMesa:

```bash
env -u DISPLAY -u CUDA_VISIBLE_DEVICES MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa \
  .venv/bin/python -m projects.block_drop
```

The example releases the cube from 5 mm and 50 mm above the tabletop. It starts each trial with the same parked arm poses and zero object velocity, then advances the simulation for 0.75 seconds. Compare the final centre height and remaining speed in `outputs/block_drop/report.json`. A cube resting flat should have its centre close to 20 mm above the table and speed close to zero. The same folder contains an RGB image and a depth array in metres for each trial.

Change `DROP_GAPS_M` to compare release heights. To compare placements under the D435i, change `CENTRE_XY_M`, rerun, and compare the RGB images and depth arrays. Set a different `OUTPUT_DIR` for each run you want to retain. The example uses MuJoCo depth from the RGB camera viewpoint. The rig preview also saves the simulated stereo depth aligned to RGB.

## Build your own experiment

1. Create a branch and a folder under `projects/` for your experiment code, object definitions, and notes. Run Python modules from the repository root so they can import the simulator and demos.
2. Pick one input to vary, such as object position, size, friction, or the selected arm. Record the starting state and use the same reset and measurement procedure for each trial.
3. Use the `left` and `right` controllers returned by `create_scene` for simulated motion. For example, this moves the left shoulder pan by 0.05 radians from its parked target.

   ```python
   arm = arms["left"]
   target = scene.data.ctrl[arm.aids].copy()
   target[0] += 0.05
   arm.move_joints(target, duration=1.0)
   ```

   Call `scene.rgbd("rgbd")` for the D435i view, or use `left_wrist_cam` and `right_wrist_cam` for wrist views. Close the scene with `scene.close()` when finished.
4. Record the command, commit, object dimensions and pose, trial settings, and success metric so another teammate can repeat the run. Save generated runs under `outputs/`. Run `bash jobs/tests.sh` before proposing a shared rig change and use a pull request so both projects can review it.

For fixture measurements and the physical frame, see [LACK setup](../docs/lack-setup.md). For work on the physical arms, see the [hardware README](../hardware/README.md). The example and commands in this handoff run in simulation.
