# HuBot 胡寶

HuBot is a robot that takes one seat in a four player game of Taiwanese 16 tile Mahjong. It uses two low cost SO-101 arms, one overhead RealSense D435i camera and two wrist cameras. It reads the tiles, follows the game, chooses its discard, and moves real tiles on a real table.

[![HuBot demo video](docs/media/hubot_thumbnail.jpg)](docs/media/Team7_HuBot.mp4)

**[Watch the demo video](docs/media/Team7_HuBot.mp4)** ([also on YouTube](https://youtu.be/7Q8S7-Y7HKk)) · [Progress slides, 7 December](docs/reports/HUBOT_PROGRESS_SLIDES_2026-12-07.pdf) · Robotics final project, National Taiwan University, December 2026, Team 7

## What it does

1. **Sees the table.** A YOLO11s detector reads all 42 kinds of tile. It was trained mostly on generated images made from scans of our own tiles.
2. **Follows the game.** It waits for the table to settle, then turns detections into draws, discards, Chi, Pong, Kong and Hu. People confirm every claim.
3. **Chooses a move.** A rule based strategy checks for Hu, ranks the discards and decides whether to claim.
4. **Moves the tiles.** The right arm draws a tile and leaves it at the buffer. The left arm tries to stand it upright, then pushes the chosen discard. A person puts the drawn tile in the rack if HuBot keeps it.
5. **Reveals the winning hand.** Both arms push the rack tiles towards the table. Some tiles can stay upright. A coordinator keeps the arms apart.

## The web dashboard

One web page shows the game, HuBot's reasons and a live 3D twin of the table and both arms. These pictures are from a live test game on 19 December 2026.

![HuBot calls Chi on a discarded 3s, and the page asks whether another player claims it](docs/media/dashboard_chi.png)

*HuBot calls Chi on a discarded 3s. The page asks whether another player claims it.*

![HuBot has won with a discarded 6s, and the twin shows both arms revealing the hand](docs/media/dashboard_hu.png)

*HuBot has won with a discarded 6s. The twin shows both arms revealing the hand.*

## Results on the real table

Arm results come from the run logs of December 2026. The dates are given where a result covers only some days.

| Measurement | Result |
| --- | --- |
| Wall draws in a turn, 18 to 21 December | 33 of 33 (28 of them at the first wall slot), median 90 s |
| Early flips reviewed on video, 18 to 19 December | 2 of 5 stood unaided |
| Camera detected a standing tile after the flip, 19 to 21 December | 18 of 21, including at least 2 assisted flips |
| Hand tile discard pushes | 18 done, 3 refused before moving |
| Drawn tile discard pushes, 19 December | 2 of 3 |
| Hu sequences with both arms | 13 of 22 completed without a stop. Seven pushed all 17 tiles, the fastest in 158 s |
| Tile detector on 23 held out photos of two sessions | 494 of 495 correct, one wrong class, no misses and one extra box |

**How much help was needed?** On 19 December two turns reached a checked discard of the drawn tile. The `5m` turn took 5 min 14 s with no recorded intervention after launch. In the `7p` turn the operator confirmed the wall state before the decision could continue. A person still helps with rack insertion and completing melds.

On 21 December the team used the same prepared hand for six attempts. The camera read `8s` in 25 of 25 frames in five attempts. In three of those five, a person first stood the tile upright. The strategy recognised all five wins and the operator confirmed them. Four attempts continued to a Hu reveal. A person moved the winning tile into the rack before each reveal, then both arms pushed all 17 tiles in 158 to 173 s.

## Start here

| I want to | Go to |
| --- | --- |
| Try it without any hardware | [Quick start](#quick-start-without-hardware) below |
| Build the same robot and run the real demo | [How to reproduce HuBot](docs/reproduce.md) |
| See the calibration and settings of our two arms | [rig/](rig/README.md) and [hardware/configs/](hardware/configs) |
| Print the table sheet | [docs/layout/](docs/layout/README.md) |
| Train the tile detector | [projects/vision/](projects/vision/README.md) |
| Run the simulation demos | [Testbed and simulation guide](docs/testbed-guide.md) |
| Read how the project went | [docs/reports/](docs/reports/README.md) |

## Quick start without hardware

Ubuntu 24.04 with Python 3.12. For a machine without a display, install OSMesa first (`sudo apt install libosmesa6`).

```bash
git clone https://github.com/edoardodominikus/HuBot.git
cd HuBot
bash scripts/setup.sh                                             # creates .venv with pinned versions
.venv/bin/python -m pip install -r requirements-maijong.txt       # Taiwanese rules engine
bash jobs/lack_d435i.sh                                           # the rig with a Mahjong table, pictures in outputs/lack_d435i
.venv/bin/python -m demos.game_state --claim-demo                 # game state and claims, no display needed
```

## Repository map

| Folder | Contents |
| --- | --- |
| `scripts/` | The real robot program. `play_table.py` is the dashboard, `start_hubot.sh` starts the full demo. |
| `hardware/` | Arm control on top of LeRobot: calibration, motor server, safety limits, jog panel. |
| `rig/` | The files of our own physical setup: calibration records, camera survey, arm check, default pose. |
| `configs/` | Joint maps, wrist camera lenses, scenes and corrections. |
| `src/xlerobot_mahjong/` | Shared library: game state, strategy, perception, simulation, arm kinematics. |
| `demos/`, `jobs/` | MuJoCo demos and the shell scripts that run them. |
| `projects/vision/` | Data generation, training code and the released detector weights. |
| `tests/`, `hardware/tests/` | Tests for the simulation, the robot program and the safety limits. |
| `experiments/` | Archive of one time analysis scripts behind our measurements. |
| `docs/` | Guides, printable layouts, media and reports. |

## Safety

**These arms can hurt fingers and break things.** Clamp both arms, keep the 12 V plugs within reach, and never leave an arm with torque on. Every shared motion file has its `approved` flags switched off. Switch them on yourself, only after reading the limits and testing one joint at a time. Pulling the 12 V plug is the emergency stop, and an arm without torque falls.

## Team 7

| Member | Main work |
| --- | --- |
| 蔣增豐 (Edoardo Dominikus) | Rig, calibration, manipulation, two arm coordination, dashboard, 3D twin, integration |
| 郭昱辰 | Tile perception: scans, synthetic data, labelling, detector training and evaluation, discard and claim watcher |
| 蕭俊煒 | Game logic: game state, claims, strategy, rules engine, simulated rounds |

HuBot was built in the shared SO-101 LACK testbed repository. The full history was kept.

## Licences

No licence has been chosen yet for our own code, so all rights are reserved for now. Parts by other people keep their own terms.

| Part | Licence |
| --- | --- |
| SO-101 MuJoCo model | Apache 2.0 (`assets/robots/robotstudio_so101/LICENSE`) |
| Mahjong-YOLO base weights | MIT (`assets/models/mahjong-yolo11s/UPSTREAM_LICENSE`) |
| Music in the demo video, "Chipnese" by Spring Spring | CC0 |
| Ultralytics (detector library) | AGPL-3.0 |
| MoGe code (optional, not included) | MIT |
| MoGe-2 and SAM 3 weights (optional, not included) | Their own model licences, read them before use |
