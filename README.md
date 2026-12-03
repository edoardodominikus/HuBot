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

![Empty LACK tabletop in MuJoCo with both SO-101 arms and the D435i tripod](docs/media/rig_empty.png)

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
python -m unittest discover -s tests                      # safety tests, fake motors only (some need your configs)
python scripts/jog_panel.py --simulate                    # browser jog panel with fake motors
```

Machine-specific files (`hardware/configs/hardware.json`, `hardware/configs/motion.json`, the same two under `hardware/configs/right/`, `configs/storage.json` and `configs/stand_setup.json`) are not committed. Copy the matching `*.example.json` or `*-validated.json` file to start. The real-rig scripts in `scripts/` find the hardware folder automatically. Set `SO101_HARDWARE` to use a different one.

### Status of the real rig

| Item | Status |
| --- | --- |
| Left arm calibration | Done. `hardware/configs/calibration/so101_left.json`. It belongs to that physical arm: recalibrate if motors are replaced. |
| Left arm motion tests | All five joints, the gripper, a whole-arm hold and a grasp dry run passed on 2026-11-19. The validated settings are in `hardware/configs/motion.left-validated.json`. |
| Right arm | Calibrated on 2026-11-25 (`hardware/configs/calibration/so101_right.json`, joint map `configs/real_joint_map_right.yaml`). Single-joint tests, multi-joint, streaming and grasp settings were reviewed by the operator. Reference copy: `hardware/configs/right/motion.right-validated.json` (approvals off). Every hardware script takes `--arm right`. Open item: its reviewed wrist_flex top (raw 2716) is too low for fingers-down hu pushes, which need about 2983 in simulation. |
| Two arms together on hardware | Not implemented. Two-arm coordination (`demos/two_arm_round.py`) exists only in simulation. `scripts/teleop.py` (leader-follower) and `scripts/vr_teleop.py` are written but not yet run on both arms. |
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

## Mahjong progress (simulation)

The Taiwanese 144-tile table (`configs/lack_taiwanese.yaml`, 16-tile hands, flowers) has full turns for one arm and a two-arm hu. Tiles are 22 × 30 × 14 mm with 1.5 mm rounded edges.

| Command | What it shows |
| --- | --- |
| `python -m demos.left_arm_round` | A full round with the left arm: draw from the wall, flip the tile up facing the robot, read it with the D435i, place a flower, discard, fill the gap, draw again and push the hand face up for the hu. |
| `python -m demos.left_arm_round --jaw screw` | The same round with taped M2.5 screws on the fingers instead of the default 4 mm black plastic balls. |
| `python -m demos.two_arm_round --right-limits flex` | Both arms push the hand face up at the same time (left slots 17 to 9, right 8 to 1), with live arm-to-arm checks. `flex` is a what-if past the right arm's reviewed wrist_flex top. |
| `python -m demos.flip_tile_sim` | The tile flip on its own, for testing fingertip hardware. |

Add `--video` to render a video into `outputs/`. The chosen fingertip hardware is one 4 mm plastic ball glued to each finger's inner face, about 7 mm from the tip. It passed the full round and 18 of 18 off-target flips in simulation. The simulated fingers are the stock jaws, not the real fin-ray fingers, so check it slowly on the real arm first.

## Watch an automatic practice turn

To see a shuffled Taiwanese hand from the deal to Hu or wall exhaustion:

```bash
.venv/bin/python -m pip install -r requirements-maijong.txt
.venv/bin/python -m demos.random_hand --seed 24
```

The four seats choose randomly from actions mAIjong marks legal and take Hu when available. One player-side camera shows the full hand from the deal through the winning reveal. For each seat's first discard, the selected tile moves from its rack to the pickup pad. The SO-101 grips it on the same table and releases it before the tile moves to the discard area. The video, winning close-up, and event report are saved under `outputs/random_hand/seed_24/`. Use a different seed for a different deal.

Use `.venv/bin/python -m demos.random_hand --seed 867 --arm-every-discard` to see the arm verify all 16 discards in a shorter shuffled hand. The arm works at the transfer station while the table view shows each seat's wall draws, hand changes, and discards.

To run a four-seat practice hand through Hu:

```bash
.venv/bin/python -m demos.left_arm_round --auto-round --video
```

The robot inserts each wall draw upright in slot 17 before checking Hu and choosing a discard. When it removes a tile from the row, it moves the drawn tile from slot 17 into the opening. Seats 1–3 follow scripted turns between robot turns. On the third draw the robot declares Hu and pushes the winning hand face up. The video and event report are saved under `outputs/left_arm_round/auto_round/ball4/`.

To see a tile come out of the upright hand row and the wall draw fill the same slot, run:

```bash
.venv/bin/python -m demos.left_arm_round --auto-turn --video
```

This records one automatic turn on the Taiwanese LACK table. Follow the progress in the terminal, then open `upright_turn.mp4` when the run finishes. The video and before, gap, and after images are saved under `outputs/left_arm_round/auto_upright/ball4/`. The agent ranks faces in the physical row and checks reachability for both the discard and replacement.

Run the 16-tile practice fixture with automatic draw confirmation, a standard closed-hand Hu check, and a rule-based discard.

```bash
.venv/bin/python -m demos.playing_turn --auto --video
```

The simulation ranks reachable faces by shanten, then by the estimated unseen copies that would improve the hand. It confirms each move after the simulator verifies the placement. The preview shows the tracker phase and hand count. The video, decision scores, and event log are saved under `outputs/playing_turn/auto/`. Use `--headless --video` to record without a live window, or `--physics-only` to run without graphics.

## Rehearse game state with a helper

The console tracks ordinary draw and discard turns without a camera or arm. It starts with a known 16-tile robot hand and assumes flowers and other calls are outside the rehearsal. By default the robot is seat 0. Use `--hand` followed by 16 tile labels to enter a different robot hand.

```bash
mkdir -p outputs
.venv/bin/python -m demos.game_state --interactive --first-seat 0 --log outputs/game-events.jsonl
.venv/bin/python -m demos.game_state --replay outputs/game-events.jsonl
```

Enter `draw 5p` to confirm a robot draw and `draw` to confirm a human draw. The console suggests discarding the drawn tile as a rehearsal policy. Enter `discard 1m` only after seeing the actual tile land in the discard area. Enter `failed` if a robot push fails. After a discard, enter `pass` when everyone has declined to claim it, or `hu SEAT` when a win is confirmed. `hu SEAT` also accepts a confirmed self-draw win before the drawing seat discards. `quit` ends the console session. Use a new log filename for each rehearsal.

`run_console()` in `demos/game_state.py` accepts optional Hu and discard decision callbacks. They receive a snapshot and their results are advisory. The helper supplies the confirmation that updates the event log. Run `.venv/bin/python -m demos.game_state` for the fixed four-seat example.

## Starting your own experiment

The [simulation handoff](projects/README.md) shows how to set up the empty rig, place your own objects, and run a repeatable experiment that saves measurements and camera images.

## Licences

The vendored SO-101 model keeps its Apache 2.0 licence (`assets/robots/robotstudio_so101/LICENSE`). The YOLO tile detector weights are MIT (`assets/models/mahjong-yolo11s/UPSTREAM_LICENSE`). The optional `ultralytics` dependency is AGPL-3.0. No licence has been chosen yet for this repository's own code, so it is private to the team.
