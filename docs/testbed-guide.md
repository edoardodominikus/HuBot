# Testbed and simulation guide

This was the README of the SO-101 LACK testbed, the shared repository in which HuBot was built. It is still the detailed guide for the simulation demos, the Mahjong rules and the game state tools. For the real robot, start with the [HuBot README](../README.md) and [How to reproduce HuBot](reproduce.md), which are newer.

A shared robot setup for experiments: an IKEA LACK side table, two SO-101 follower arms and an Intel RealSense D435i RGB-D camera, plus a matching MuJoCo simulation of the same rig. Try ideas in simulation first, then move to the real arms.

![Simulated rig: LACK table, two clamped SO-101 arms, D435i on a tripod](media/rig_overview.png)

Mahjong is the first project built on this testbed. The simulation combines Taiwanese Mahjong game state, a discard and claim policy, camera experiments, and contact-tested robot moves. See [Mahjong simulation](#mahjong-simulation) for the demos and code map.

## The physical rig

| Part | Details |
| --- | --- |
| Table | IKEA LACK 104.499.09, 55 × 55 cm top, 45 cm high. World origin is the tabletop centre at its top surface, Z up, metres. |
| Arms | Two SO-ARM101 follower arms, 12 V Feetech STS3215 servos, 12 V 8 A supplies. Clamped to the table edge with G clamps. |
| Overhead camera | Intel RealSense D435i on a Benro TSL08AS2CSH tripod. See [docs/lack-setup.md](lack-setup.md). |
| Wrist cameras | USB cameras (Sonix 05a3:9230) on the gripper, 640 × 480 MJPEG at 30 fps. |

Mount positions, clamp size and camera pose are documented with their measurement status in [docs/lack-setup.md](lack-setup.md). Values marked as estimates there still need measuring on the real rig.

## Repository layout

| Path | What it is |
| --- | --- |
| `src/xlerobot_mahjong/` | Simulation library: scene generation, both arms, IK, grasping, perception, camera models. Despite the name, most of it is task independent. |
| `demos/` | Runnable simulation demos (`python -m demos.<name>`). |
| `configs/` | Scene presets (`lack_*.yaml`), cameras, tasks, and the fitted real-arm joint map. |
| `assets/` | SO-101 MuJoCo model (Apache 2.0, unmodified), tile textures and photos, optional YOLO tile detector (MIT). |
| `scripts/` | Setup plus real-rig tools: camera views, D435i table pose, wrist camera calibration, tile detection, hover planning, `grasp_tile.py`. |
| `jobs/` | Shell entry points for demos, tests and benchmarks. Batch jobs read their case lists from `jobs/cases/`. |
| `tests/` | Simulation test suite (pytest). |
| `hardware/` | Real-arm control: LeRobot environment, calibration, browser jog panel, arm server, safety checks. Has its own [README](../hardware/README.md). |
| `docs/` | Design notes and results. [docs/simulation.md](simulation.md) is the detailed simulation reference. |
| `docs/reports/` | [Progress reports, audits and plans](reports/README.md) from the project. |
| `docs/layout/` | [Printable table layouts](layout/README.md). |
| `docs/media/` | A few demo videos. |

## Quick start: simulation

The setup script targets Ubuntu with Python 3.12. On a desktop MuJoCo can use the display. For headless CPU rendering on Ubuntu, install OSMesa with `sudo apt install libosmesa6` and run the jobs with `DISPLAY` unset.

```bash
bash scripts/setup.sh                       # creates .venv with pinned versions
bash jobs/lack_d435i.sh --empty              # empty table, two arms and D435i
bash jobs/lack_d435i.sh                      # same rig with the Mahjong layout
bash jobs/demo.sh dual_arm_sort --headless --video
bash jobs/tests.sh                          # full test suite
```

On macOS, create the environment from the repository root with a local Python 3.12 or 3.13 installation:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.lock
.venv/bin/python -m pip install -e .
```

The empty table command saves an overview, RGB and depth images, and camera calibration to `outputs/lack_empty/`. The Mahjong version saves its results to `outputs/lack_d435i/`.

![Empty LACK tabletop in MuJoCo with both SO-101 arms and the D435i tripod](media/rig_empty.png)

To render on your own NVIDIA GPU, run `export CUDA_VISIBLE_DEVICES=0` first. LACK rig demos have their own scripts, for example `bash jobs/lack_setup.sh` and `bash jobs/lack_wall_turn.sh`. Results go to `outputs/`, which is not committed.

**On the shared lab workstation**, GPU work must go through the reservation queue instead of running directly, for example `tspgpu -L my-job bash jobs/tests.sh`. Check `gpu-status` first. See [docs/simulation.md](simulation.md#run).

Example videos: [two-arm sort](media/dual_arm_sort.mp4), [single-arm pick and place](media/single_arm_pick_place.mp4), [both arms turning wall tiles on the LACK](media/lack_wall_turn_both_arms.mp4), [draw and discard turn](media/playing_turn.mp4), [standing a tile upright](media/stand_tile.mp4).

## Real hardware

Read [hardware/README.md](../hardware/README.md) before connecting anything. In short:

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
| Right arm | Recalibrated on 2026-12-14 (`hardware/configs/calibration/so101_right.json`, joint map `configs/real_joint_map_right_calibrated.yaml`). Reference limits: `hardware/configs/right/motion.right-validated.json` (approvals off). Every hardware script takes `--arm right`. |
| Two arms together on hardware | Experimental. The live dashboard runs both arms with a path reservation system (`scripts/arm_coordinator.py`). `scripts/teleop.py` and `scripts/vr_teleop.py` are separate tools. |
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

## Live table dashboard

`scripts/play_table.py --camera-debug` serves a local web page for the real table. It shows the cameras and a 3D twin, follows the game, and can move both arms. Read the [safety rules](#safety-rules) first.

Look only, no motion:

```bash
.venv/bin/python scripts/play_table.py --camera-debug
```

The full demo adds motion, turn following and recording. `POSE` is the folder of your own table survey, `REGISTRATION` the D435i factory registration and `ARM_CHECK` the folder of a read only arm check. All three come from your own rig and are not committed.

```bash
.venv/bin/python -u scripts/play_table.py --camera-debug --camera-fps 10 --live-yolo \
  --web-motion --two-arm-coordinator --start-at-default --twin-feedback \
  --pickup-check $POSE/marker_pose.json $REGISTRATION --arm-snapshot $POSE/survey.json $ARM_CHECK \
  --advisor --slide-layout --auto-turns --empty-grid $POSE/rgb.png \
  --record-session outputs/live/$(date +%Y%m%d_%H%M%S) --pose $POSE/marker_pose.json --seconds 14400
```

**With `--start-at-default`, both arms move as soon as the page opens.** Stop with Ctrl+C and wait for the arms to fold. Do not kill the process.

| Part | Files |
| --- | --- |
| Page and server | `scripts/play_table.py`, `scripts/player_debug.py`, `scripts/dashboard/cameras.html` |
| Following the game | `scripts/turn_flow.py`, `scripts/turn_watch.py`, `scripts/table_advisor.py`, `src/xlerobot_mahjong/turn_cycle.py` |
| HuBot's turn | `scripts/next_action.py`, `scripts/web_turn.py`, `scripts/hand_move.py`, `scripts/hand_insert.py` |
| Hu reveal | `scripts/hu_push.py`, `scripts/hu_fast.py`, `scripts/web_dual_hu.py`, `scripts/dual_hu_plan.py` |
| Motion from the page | `scripts/web_motion.py`, `scripts/grasp_tile.py`, `scripts/arm_coordinator.py`, `scripts/motion_profiles.py` |
| Perception | `scripts/live_yolo.py`, `scripts/overhead_perception.py`, `scripts/depth_fusion.py`, `scripts/stack_height.py` |
| 3D twin | `scripts/table_twin.py`, `scripts/twin_geometry.py`, [docs/hubot-twin.md](hubot-twin.md) |
| Simulated table | `scripts/connected_sim.py`, `demos/connected_hu.py`, `demos/dual_turn.py`, `demos/web_dual_hu_sim.py` |

MoGe-2 and SAM 3 are optional. Put them in `models/`, or set `MAHJONG_MODELS` to their folder. The page works without them.

### Tests that need your own rig

Many hardware tests read `hardware/configs/motion.json`, `configs/stand_setup.json` or a table survey under `outputs/`. They fail with a missing file error on a fresh clone. That is expected until you create those files.

## Mahjong simulation

The MuJoCo scene models Taiwanese Mahjong on the white 55 × 55 cm IKEA LACK table with two SO-101 arms, a D435i camera, and an upright rack for each seat. The deck contains 144 tiles and the robot starts with 16 concealed tiles. Seat 0 is the robot. Seats 1, 2, and 3 are its right, opposite, and left opponents.

### What this branch adds

The baseline for this update is the `mahjong` branch, which matched the original Mahjong ZIP. Its fixed practice round was configured to discard East (東) from slot 16, then fill that slot. **The seed-867 automatic MVP and the white-table claims round both ship in this update.**

| Addition | What it demonstrates |
| --- | --- |
| **Automatic MVP, seed 867** | The robot puts the draw upright, checks Hu, ranks discards, and checks which slots it can reach and refill. In this simulation it discards South Wind (南) from slot 9 and Red Dragon (中) from slot 16 on separate turns, fills both openings, then reveals Hu. |
| **Game state and claims** | Confirmed draws, discards, and exposed melds are recorded in replayable events. A confirmed Chi, Pong, or Kong changes who acts next. Public tile counts help the strategy estimate which unseen copies could improve its hand. |
| **White-table claims round** | The robot physically completes an East Pong in MuJoCo, tips and regrips White Dragon (白) from slot 15 to move it into the public discard area, draws from the lower wall, and reveals Hu. Opponents follow scripted turns. |
| **Camera and shuffled-game demos** | A separate angled-camera demo checks whether the pending discard disappears and a legal meld appears. The shuffled rules replay tests robot claim choices on a complete deal, with optional contact checks at the transfer pad. |

[Watch the verified white-table round (2:40)](media/mahjong_claims_round.mp4). Skip to **0:59** for the three East tiles in a straight Pong row, **1:04** for the White Dragon transfer to the public discard area, **1:47** for the lower-wall draw, and **2:14** for Hu.

The [system walkthrough](mahjong-system.md) shows the [discard and meld areas for each seat](mahjong-system.md#where-each-player-puts-tiles), [how the camera recognizes a Pong](mahjong-system.md#how-vision-recognizes-an-opponents-pong), [how claims change whose turn it is](mahjong-system.md#how-the-robot-knows-when-to-act), and [how remembered tiles affect the next decision](mahjong-system.md#what-the-robot-remembers-and-how-it-uses-that-information). It includes the [file comparison with the original Mahjong ZIP](mahjong-system.md#what-changed-since-the-original-mahjong-zip).

### Game rules used in the demos

**Goal.** In the standard 16-tile hand, Hu (胡) requires **five melds and one pair**. A meld is a same-suit run of three consecutive numbers, three identical tiles, or a Kong of four identical tiles. An exposed meld counts toward the five, and a Kong counts as one meld even though it uses four tiles. A player can win on their own draw or on another player's discard.

**Normal turn.** Draw from the live end of the wall. Check for Hu, then discard one tile face up if play continues. Give the other seats a chance to claim the discard. If everyone passes, the next seat draws in the order **0 → 1 → 2 → 3 → 0**.

| Response to a discard | Example | What happens next |
| --- | --- | --- |
| **Chi (吃)** | The next seat takes `3m` and exposes it with `2m` and `4m`. Only the immediately following seat can claim a same-suit run. | The claimant discards without drawing. |
| **Pong (碰)** | A player with two Easts takes a discarded East and exposes all three. | The claimant discards without drawing. |
| **Kong (槓)** | A player with three matching tiles takes the fourth and exposes the set. | The claimant draws a replacement from the replacement end of the wall, then discards if play continues. |
| **Hu (胡)** | The incoming discard completes the claimant's five melds and pair. | The hand ends and the winner reveals their tiles. |

After a Chi, Pong, or Kong, the claimed tile leaves the public discard area and becomes part of the exposed meld. Turn order continues from the claimant. For example, if seat 1 discards and seat 3 calls Pong, seat 3 discards next. If everyone passes on seat 3's discard, seat 0 draws.

The shuffled replay uses the pinned [mAIjong engine](../requirements-maijong.txt) for legal actions, scoring, wall exhaustion, flower replacements, and additional Kong cases. When calls compete, that engine gives Hu priority over Pong or Kong, then Chi. The practice tracker receives the already resolved claim from a helper or demo. It checks the claimed group and updates turn order. The robot's built-in Hu check covers the standard five-meld-and-pair shape.

### Run the demos

Run these commands from the repository root after setting up the [simulation environment](#quick-start-simulation). The state demos work without a display. Video runs need a working MuJoCo rendering backend and write their results under `outputs/`.

| I want to see | Command | What to expect |
| --- | --- | --- |
| White-table claims round | `.venv/bin/python -m demos.contact_claim_round --video` | A fixed practice hand. The robot physically handles its Pong, discards the White Dragon, and reveals its winning hand. Opponent turns are scripted. Output in `outputs/contact_claim_round/`. |
| Automatic MVP round, seed 867 | `.venv/bin/python -m demos.left_arm_round --auto-round --tile-seed 867 --video` | South Wind from slot 9, Red Dragon from slot 16, a refill after each discard, and Hu. Output in `outputs/left_arm_round/varied_slots/seed_867/ball4/`. |
| One automatic draw and discard | `.venv/bin/python -m demos.left_arm_round --auto-turn --video` | See the upright rack before, during, and after the move. Output in `outputs/left_arm_round/auto_upright/ball4/`. |
| Baseline fixed-slot practice | `.venv/bin/python -m demos.left_arm_round --video` | The preset East from slot 16, flower replacement, and Hu. Add `--jaw screw` to try the alternative fingertips. |
| Claim decisions and state transitions | `.venv/bin/python -m demos.game_state --robot-claim-demo` and `.venv/bin/python -m demos.game_state --claim-demo` | The first command shows the robot choosing whether to claim. The second shows Chi, Pong, and Kong handoffs using scripted detections. |
| Silent claims from camera images | `.venv/bin/python -m demos.silent_claim --claim all` | Three isolated MuJoCo scenarios using a template reader. Each clip shows a claim and the next player action. Output in `outputs/silent_claim/`. |

The white-table and MVP videos both use the angled player view. The white-table run tips the White Dragon (白) from slot 15, regrips it flat, and places it in the public discard area. During Pong, the gripper places the East tiles with clearance from the concealed rack. Near the end, the left arm grips the bottom-level tile directly from the live wall end. This path is tuned to the included scene and tile positions.

For isolated motion experiments, run `demos.flip_tile_sim` for the tile flip or `demos.two_arm_round --right-limits flex` for the two-arm winning reveal. The `flex` setting explores a wrist range beyond the current reviewed hardware limit in simulation.

For the shuffled rules replay, install the pinned mAIjong engine into the simulation environment:

```bash
.venv/bin/python -m pip install -r requirements-maijong.txt
.venv/bin/python -m demos.random_hand --robot-strategy --claim-pad --seed 274
```

Seed 274 shows the robot choosing Chi, Pong, and Kong. The arm verifies pickup and release of each incoming claim at a transfer pad, and the replay animates the rest of the meld and rack moves. For a simpler shuffled four-player replay, use `demos.random_hand --seed 24`. Add `--output-dir PATH` to keep a new recording separate from a prior run.

### How tile choice becomes a discard

1. **Track the table.** The game state stores seat order, the robot's known concealed tiles, public discards and melds, and the current phase. Human draws can be recorded with an unknown face. The tracker can replay a sequence of confirmed events to reconstruct the same snapshot.
2. **Choose a tile face.** The strategy checks for standard Hu, then favors discards that reduce the number of steps to Hu. It breaks ties using the estimated number of unseen tiles that would improve the hand. In response to an opponent's discard it checks Hu first, then compares legal discard claims with passing.
3. **Choose a physical slot.** The upright MVP demo maps the ranked tile faces to slots and checks whether the arm can remove the tile and refill the gap. The claims demo uses a separate, tested sequence to discard from slot 15 after Pong.
4. **Confirm the result.** The tracker records the discard once the demo verifies the tile is face up in the target area. The strategy proposes a decision and the confirmed action updates the game state.

### Code map

| File | Responsibility |
| --- | --- |
| [`src/xlerobot_mahjong/game_state.py`](../src/xlerobot_mahjong/game_state.py) | Event validation, turn order, inventory, melds, and replay. |
| [`src/xlerobot_mahjong/practice_strategy.py`](../src/xlerobot_mahjong/practice_strategy.py) | Standard Hu check, discard ranking, and claim or pass decisions. |
| [`src/xlerobot_mahjong/claim_observation.py`](../src/xlerobot_mahjong/claim_observation.py) | Compares stable before and after detections in discard and meld zones to propose a claim. |
| [`demos/left_arm_round.py`](../demos/left_arm_round.py) | Original preset practice, automatic MVP turns, reachable slot selection, and rack refill. |
| [`demos/contact_claim_round.py`](../demos/contact_claim_round.py) | Latest white-table fixture, physical Pong placement, slot-15 discard transfer, lower-wall draw, and Hu reveal. |
| [`demos/upright_claim_flow.py`](../demos/upright_claim_flow.py) | Angled-camera claim demo, perspective correction, and opponent claim handoffs. |
| [`demos/random_hand.py`](../demos/random_hand.py) | Shuffled rules replay, optional robot strategy, and optional transfer-pad checks. |
| [`configs/lack_taiwanese.yaml`](../configs/lack_taiwanese.yaml) and [`demos/lack_taiwanese.py`](../demos/lack_taiwanese.py) | Wall, rack, and discard coordinates, fixture tile assignments, and scene construction. |
| [`src/xlerobot_mahjong/manipulation.py`](../src/xlerobot_mahjong/manipulation.py) | MuJoCo grasp and placement checks, with contact and joint-limit measurements. |

### Rehearse the tracker with a helper

```bash
mkdir -p outputs
.venv/bin/python -m demos.game_state --interactive --first-seat 0 --log outputs/rehearsal.jsonl
.venv/bin/python -m demos.game_state --replay outputs/rehearsal.jsonl
```

Use a fresh log filename for each hand. The prompt shows which seat acts and which confirmation it expects. Enter `draw 5p` for a robot draw, or `draw` for a human draw. Confirm the tile that actually landed with `discard TILE`. Enter `failed` if the robot's discard move fails. After a discard, use `pass` once all players pass, `hu SEAT` for a confirmed win, or a claim command such as `chi 2 2m 3m 4m` for seat 2 taking seat 1's `3m`. For claims, include the incoming tile in the group. The console records table events and offers decisions. Arm motion runs through the simulation demos.

Tile codes use `m` for characters, `p` for dots, `s` for bamboo, and `z` for winds and dragons. For example, `1z` is East, `2z` is South, `5z` is White Dragon, and `7z` is Red Dragon.

### Optional YOLO claim observation

Set up the optional vision environment with the guidance in [docs/yolo-testing.md](yolo-testing.md). The claims demos use the team checkpoint documented in [projects/vision/weights/README.md](../projects/vision/weights/README.md). Use the vision environment's Python for these commands:

```bash
python -m demos.left_arm_round --auto-round --silent-claims --claim-view player --video
python -m demos.silent_claim --claim all --yolo
```

The angled round corrects perspective, watches for the discard to leave its zone, and looks for a new exposed meld. The opponent actions in that round are scripted. The camera supplies the claim evidence.

For a recorded overhead clip, supply a replay log that ends at the visible discard. Start the clip with that tile in its discard zone and include the exposed group after the player's hands move away. Set each seat's `discard` and `meld` zones in a JSON array with `seat`, `kind`, and `box` keys. Each box is `[left, top, right, bottom]` in video pixels.

```bash
python -m demos.game_state --replay outputs/rehearsal.jsonl \
  --observe-video claim.mp4 --zones zones.json
```

### Verification and current limits

```bash
.venv/bin/python -m unittest discover -s tests -p 'test_game_state.py'
.venv/bin/python -m unittest discover -s tests -p 'test_claim_observation.py'
.venv/bin/python -m unittest discover -s tests -p 'test_automatic_turn.py'
```

Use the videos to inspect motion and `result.json` to check the recorded decisions, contacts, final tile poses, and confirmed events. The project includes a verified fixed practice hand and a shuffled rules replay. Autonomous play with three people on the physical rig still needs integration and validation. In particular, the arm needs verified motions for more rack positions and robot Chi and Kong, the vision system needs real-table testing under occlusion, and the live tracker needs a way to resolve competing calls and handle concealed or added Kong.

Git ignores generated `outputs/` files. The README links to a single representative recording in `docs/media/` so it will be available on GitHub once committed. Keep repeatable commands and source in the repository. Share additional large captures through a release when needed.

## Starting your own experiment

The [simulation handoff](../projects/README.md) shows how to set up the empty rig, place your own objects, and run a repeatable experiment that saves measurements and camera images.

## Licences

The vendored SO-101 model keeps its Apache 2.0 licence (`assets/robots/robotstudio_so101/LICENSE`). The YOLO tile detector weights are MIT (`assets/models/mahjong-yolo11s/UPSTREAM_LICENSE`). The optional `ultralytics` dependency is AGPL-3.0. No licence has been chosen yet for this repository's own code, so it is private to the team.
