# SO-101 LACK testbed

A shared robot setup for experiments: an IKEA LACK side table, two SO-101 follower arms and an Intel RealSense D435i RGB-D camera, plus a matching MuJoCo simulation of the same rig. Try ideas in simulation first, then move to the real arms.

![Simulated rig: LACK table, two clamped SO-101 arms, D435i on a tripod](docs/media/rig_overview.png)

Mahjong tile manipulation is the first project built on this testbed and is included as a worked example. Your own project should live in its own folder (see [Starting your own experiment](#starting-your-own-experiment)).

## The physical rig

| Part | Details |
| --- | --- |
| Table | IKEA LACK 104.499.09, 55 × 55 cm top, 45 cm high. World origin is the tabletop centre at its top surface, Z up, metres. |
| Arms | Two SO-ARM101 follower arms, 12 V Feetech STS3215 servos, 12 V 8 A supplies. Clamped to the table edge with G clamps. |
| Overhead camera | Intel RealSense D435i on a Benro TSL08AS2CSH tripod. See [docs/lack-setup.md](docs/lack-setup.md). |
| Wrist cameras | USB cameras (Sonix 05a3:9230) on the gripper, 640 × 480 MJPEG at 30 fps. |

Mount positions, clamp size and camera pose are documented with their measurement status in [docs/lack-setup.md](docs/lack-setup.md). Values marked as estimates there still need measuring on the real rig.

## Repository layout

| Path | What it is |
| --- | --- |
| `src/xlerobot_mahjong/` | Simulation library: scene generation, both arms, IK, grasping, perception, camera models. Despite the name, most of it is task independent. |
| `demos/` | Runnable simulation demos (`python -m demos.<name>`). |
| `configs/` | Scene presets (`lack_*.yaml`), cameras, tasks, and the fitted real-arm joint map. |
| `assets/` | SO-101 MuJoCo model (Apache 2.0, unmodified), tile textures and photos, optional YOLO tile detector (MIT). |
| `scripts/` | Setup plus real-rig tools: camera views, D435i table pose, wrist camera calibration, tile detection, hover planning, `grasp_tile.py`. |
| `jobs/` | Shell entry points for demos, tests and benchmarks. |
| `tests/` | Simulation test suite (pytest). |
| `hardware/` | Real-arm control: LeRobot environment, calibration, browser jog panel, arm server, safety checks. Has its own [README](hardware/README.md). |
| `docs/` | Design notes and results. [docs/simulation.md](docs/simulation.md) is the detailed simulation reference. |
| `docs/media/` | A few demo videos. |

## Quick start: simulation

Needs Ubuntu with Python 3.12. On a desktop MuJoCo can use the display. For headless CPU rendering, install OSMesa with `sudo apt install libosmesa6` and run the jobs with `DISPLAY` unset.

```bash
bash scripts/setup.sh                       # creates .venv with pinned versions
bash jobs/lack_d435i.sh --empty              # empty table, two arms and D435i
bash jobs/lack_d435i.sh                      # same rig with the Mahjong layout
bash jobs/demo.sh dual_arm_sort --headless --video
bash jobs/tests.sh                          # full test suite
```

The empty table command saves an overview, RGB and depth images, and camera calibration to `outputs/lack_empty/`. The Mahjong version saves its results to `outputs/lack_d435i/`.

To render on your own NVIDIA GPU, run `export CUDA_VISIBLE_DEVICES=0` first. LACK rig demos have their own scripts, for example `bash jobs/lack_setup.sh` and `bash jobs/lack_wall_turn.sh`. Results go to `outputs/`, which is not committed.

**On the shared lab workstation**, GPU work must go through the reservation queue instead of running directly, for example `tspgpu -L my-job bash jobs/tests.sh`. Check `gpu-status` first. See [docs/simulation.md](docs/simulation.md#run).

Example videos: [two-arm sort](docs/media/dual_arm_sort.mp4), [single-arm pick and place](docs/media/single_arm_pick_place.mp4), [both arms turning wall tiles on the LACK](docs/media/lack_wall_turn_both_arms.mp4), [draw and discard turn](docs/media/playing_turn.mp4), [standing a tile upright](docs/media/stand_tile.mp4).

## Real hardware

Read [hardware/README.md](hardware/README.md) before connecting anything. In short:

```bash
cd hardware
bash scripts/install.sh                                   # LeRobot 0.7 environment in hardware/.venv
cp configs/hardware.example.json configs/hardware.json    # then set the serial port of your controller
cp configs/motion.example.json configs/motion.json        # motion stays disabled until you approve it
source scripts/env.sh
python -m unittest discover -s tests                      # 50 safety tests, fake motors only
python scripts/jog_panel.py --simulate                    # browser jog panel with fake motors
```

Machine-specific files (`hardware/configs/hardware.json`, `hardware/configs/motion.json`) are not committed. The real-rig scripts in `scripts/` find the hardware folder automatically. Set `SO101_HARDWARE` to use a different one.

### Status of the real rig

| Item | Status |
| --- | --- |
| Left arm calibration | Done. `hardware/configs/calibration/so101_left.json`. It belongs to that physical arm: recalibrate if motors are replaced. |
| Left arm motion tests | All five joints, the gripper, a whole-arm hold and a grasp dry run passed on 2026-11-19. The validated settings are in `hardware/configs/motion.left-validated.json`. |
| Right arm | Not yet calibrated or tested on hardware. The real-arm code currently drives one arm. |
| Two arms together on hardware | Not implemented. Two-arm coordination exists only in simulation. |
| D435i | Preview and table pose scripts in `scripts/d435i_*.py`. Needs Intel `pyrealsense2`. |
| Real tile grasp | `scripts/grasp_tile.py`, wrist-camera guided, single arm. Experimental. |
| Real tile standing | Experimental. The reference left arm model rejects the example grab pose before enabling torque. The offline tests report two expected failures for this pose. |

`hardware/HANDOFF.md` and `hardware/diagnostics/STATUS.md` are historical test records. Some entries predate the 2026-11-19 tests.

### Safety rules

- **Motion approvals are personal.** `motion.left-validated.json` has every `approved` flag switched off. Copy it to `motion.json` and switch approvals on only after reading the limits, with the arm in front of you.
- Clamp the arm, clear the workspace, and keep the 12 V supply plug within reach whenever torque is on. Pulling it is the emergency stop.
- Releasing torque drops the arm. Support it first.
- Unplug the 12 V supply when you leave. Never leave an arm with torque on unattended.
- Only one program can use the serial port or a camera at a time.

## Starting your own experiment

1. Create a branch and a folder: `projects/<your-project>/`. Keep your code, configs and notes there.
2. Load the empty rig with `create_scene(empty=True)` from `demos.lack_d435i`. It returns the MuJoCo scene, the `left` and `right` arm controllers, and an empty list of hand tile indices. Use `scene.rgbd("rgbd")` to capture the simulated color and depth views and `scene.close()` when finished.
3. Change shared code (`src/`, `hardware/`, `configs/lack_*.yaml`) through a pull request, so the other project is not broken. Run `bash jobs/tests.sh` before opening it.
4. Never commit `outputs/`, virtual environments, or personal hardware configs. Put a few small result videos in `docs/media/` or attach them to a GitHub Release.

## Licences

The vendored SO-101 model keeps its Apache 2.0 licence (`assets/robots/robotstudio_so101/LICENSE`). The YOLO tile detector weights are MIT (`assets/models/mahjong-yolo11s/UPSTREAM_LICENSE`). The optional `ultralytics` dependency is AGPL-3.0. No licence has been chosen yet for this repository's own code, so it is private to the team.
