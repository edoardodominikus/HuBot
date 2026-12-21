# HuBot: Current Progress Report

Date: 18 December 2026. Evidence cut off at 11:55 CST.
Final demonstration: 21 December 2026.
Team 7, NTU Robotics. Previous progress report: slide deck of 7 December 2026 (`ppt/HuBot 胡寶 Progress Report (Team 7).pdf`).

This report was assembled from the run logs, configuration files, calibration reports, simulation results and test notes on the project machine. Every number below comes from a file named next to it. Where no evidence exists, the report says UNKNOWN or NOT TESTED.

Corrections made on 18 December at 12:16, while answering the follow up questions (`HUBOT_EVIDENCE_ADDENDUM_2026-12-18.md`). The twin does receive live encoder readings (sections 2, 8, 16 and 17). The hand insert is wired into "Full turn" (section 6, step 7). The cause of the 19:34 stop at B is not confirmed (sections 5 and 15). The hu time per tile and the default move time are restated with their definitions (sections 1, 4 and 7).

## How to read this report

Evidence classes used throughout:

| Label | Meaning |
|---|---|
| PHYSICAL | A real arm moved, with a run log in `/mnt/hdd/mahjongbot/grasp_runs/<YYYYMMDD-HHMMSS-kind>/events.json` and pictures from the overhead and wrist cameras |
| SIM | MuJoCo simulation of the real table (`scripts/connected_sim.py`), using the real planning code through a simulated motor server |
| OFFLINE | Unit tests with fake motor servers, mock web pages, replays of recorded camera frames, or synthetic game simulations |
| NOT TESTED | Code exists, nothing above has exercised it |
| NOT BUILT | No code exists |

A run that ended without a stop is not counted as a success unless its pictures show the intended physical result. Where I counted outcomes from pictures, the section says so.

## 0. Verification anchors

| Item | Value |
|---|---|
| Project folder | `MahjongBot/` on an exFAT drive. It is **not a git repository**. |
| Last pushed code | GitHub `SO101-ARM`, branch `origin/mahjong` at `8612aff` (14 December). This is the newest ref in any local clone, last fetched 16 December 17:53. GitHub itself was not queried for this report. |
| Local push clone | `mahjong-push` at `339bfe5` (16 December, not pushed, 6 commits ahead). All work from 16 December evening to 18 December exists only in the local folder. |
| Motor server workspace | `so101_workspace` git `main` at `7aeba4e` (17 November) with 45 uncommitted changed files. The motor server changes since November are uncommitted. |
| Left arm motion profile | `so101_workspace/configs/motion.json`, sha256 prefix `c3750d026e1ab80f`, written 17 December 02:16 |
| Right arm motion profile | `so101_workspace/configs/right/motion.json`, sha256 prefix `00b5c30bcb732d94`, written 17 December 14:29 |
| Left arm kinematic model | `configs/real_joint_map_calibrated.yaml`, installed 16 December 14:00, servo calibration sha256 `bc6e9053…` |
| Right arm kinematic model | `configs/real_joint_map_right_calibrated.yaml`, installed 16 December 12:59, servo calibration sha256 `e105ff99…` |
| Overhead camera survey | `outputs/lack_d435i/table_20261214_170338_034161/` (survey id `fba8b480…`), intrinsics `outputs/integration/d435i_factory_20261214.json`, D435i serial 244222072754 |
| Tile detector | `projects/vision/weights/hubot_with_real3_1280.pt`, YOLO11s, 42 classes, run at image size 1280 |
| Run logs | `/mnt/hdd/mahjongbot/grasp_runs/` (events, pictures, motor stream logs per run), turn log `grasp_runs/turns.jsonl` |
| Lab notebook | `HUBOT_REAL_WORLD_PROGRESS.md` (1059 lines, last edit 18 December 11:38) |
| Last physical motion | 18 December 11:45 to 11:47. Four runs started from the website (`web_start` in each `events.json`): both arms moved to their default positions and held (`grasp_runs/20261218-114528-default-left`, `20261218-114544-default-right`), then both folded and released torque (`20261218-114631-default-left`, `20261218-114649-default-right`). All four ended normally. Before that, 17 December 22:33. No manipulation run on 18 December. Separately, `command.txt` (changed 11:45) now passes `--start-at-default` and `--two-arm-coordinator`. |
| Work done today | One session added simulation of the hand insert order and an end of hand check (`scripts/simulate_turns.py`, `scripts/next_action.py`, 10:13). Another found and saved a new left default position "pose E" (user approved 11:37, backup `default_pose_backup_20261218_113753.json`). Its jaw tips sit about 95 mm past the table's left edge instead of 185 mm. OFFLINE: projecting the arm model into the overhead camera showed it hides no wall stack, hand place, discard cell, flower box, F or B (`outputs/integration/web_motion/default_view_check_20261218/`). PHYSICAL: the 11:45 run was its first real move. The left arm stopped within 5 counts of pose E on every joint (gripper 15 counts off). In the real overhead frame at the end of that run (`114528-default-left/end_overhead.png`) every tile, the hand row and the marker are visible. That is a visual check only, nothing was measured. |

Several Claude Code sessions worked in parallel on separate subsystems ("game following", "dual arm hu", "manipulation primitives", "calibration", "speed"). This report consolidates their logs and notes. Their findings sometimes disagree, and where they do, both are reported.

---

## 1. Executive summary

### Where are we now?

The software for a full game exists in pieces and most pieces have been checked offline or in simulation. Physically, the system can do three things reliably enough to show:

1. Pick a tile from the near ends of the two walls and set it down on open table (right arm W01 to W05, left arm W39), with wrist camera alignment of 1 to 4 mm.
2. Flip a face down tile that already lies at the flip spot so it stands facing HuBot (left arm, 2 of 3 attempts on 17 December).
3. Reveal a winning hand by pushing all standing tiles face up with both arms at the same time (three complete runs, the latest 16 tiles pushed in 173 s, 15 of them flat).

**No Mahjong turn has ever been completed on the real table, neither autonomously nor under manual authorization.** The two attempts (17 December 19:34 and 20:21) both stopped during the first step, the draw.

### What changed since the 7 December report?

On 7 December the claim was "tiles yes, one full turn in simulation, not yet on the real table". Since then:

1. **Right arm commissioned** (14 and 15 December). First right arm tile pick 15 December 20:08.
2. **Automatic calibration** of both arms (sweep of 40 to 60 poses plus a fitter with held out validation). Installed 16 December. Left arm wrist camera error on held out low poses fell from 8.8 to 2.5 mm median, right arm from 10.0 to 2.8 mm.
3. **Website control of both arms** (`scripts/play_table.py --web-motion`): click a wall slot, the arm picks it and places it, with STOP, browser heartbeat, countdowns, dry run locks and refusal logs.
4. **Closed loop wall picking from the wrist camera**: the printed table layout is registered in the wrist image before every grip and every release.
5. **Hu reveal with both arms at once**, coordinated by a path reservation system (`scripts/arm_coordinator.py`), with a fast push that takes about 11 s of total time per tile (both arms push at once, each arm about 12 to 14 s between its own pushes).
6. **Speed**: both arms now stream trajectories at 200 counts/s and 600 counts/s² (servo cap 360), saved 17 December 02:16. Before, 100/100 on the left and 20/100 on the right.
7. **Game following** (`--auto-turns`): draws, discards and HuBot's own tiles recorded from the overhead camera, people answer every claim. Tested on recorded frames and 208 simulated hands, never on a live hand.
8. **Strategy**: discard prediction before the draw and the final decision after the face is read (`src/xlerobot_mahjong/predictive_discard.py`).
9. **One button turn**: "Full turn" tab and "Next action" button (`scripts/web_turn.py`, `scripts/next_action.py`, `scripts/robot_turn.py`). Fake arms and mock pages only, except the two failed draws.
10. **Perception additions**: YOLO version 3 at 1280 px, SAM 3 masks and MoGe-2 depth fused with the D435i as a second opinion for wall stack heights.
11. **Read only 3D table twin** in the dashboard (depth, masks, detections, both arm models).

### Major problems resolved (with evidence)

| Problem | Evidence of the fix |
|---|---|
| Right arm model 11 to 16 mm off at the wall | Calibration sweep and balanced fit, 16 December. Wall picks since then corrected 1 to 4 mm (runs 140751 to 224006 and 205858) |
| "W04 upper" never picked (5 failures on 15 December) | Root cause: W04 had only one tile. Wrist stack layer check added. W05 upper picked 16 December 16:16 |
| Wrist slot registration picking a neighbour slot (print repeats every 22 mm) | Margin rule plus slot prior, row drift gate. No wrong slot grip recorded since |
| Right arm could not push H01 to H06 | Right wrist_flex range raised 2790 to 3092 (operator approval 17 December 14:20). Right arm pushed H01 to H06 in four runs |
| Hu took 606 s, about 50 s per tile | Fast push without contact check in the push (operator approved). 172 s and 173 s in the two complete fast runs |
| Fast push tiles slid instead of tipping | Push order: each arm starts at its own end (17:46 order). With the 17:46 order 77 of 79 pushed tiles lay flat |
| Both arms stopped by "heartbeat lost" when the coordinator held a lock (20:41) | Path check moved outside the lock, STOP goes to motors first. No lock stop in the three later runs |
| Run stopped when a goal passed a joint range end by a few counts (21:12) | Motor server holds the goal at the range end within the stopping distance. Runs at 21:48 and 22:24 did not stop on this |
| Left arm sank from its default position when torque was off | Default position held by the motors between runs (`scripts/default_hold.py`) |

### What problems remain?

1. **The shared spot B has never worked.** Right arm placement at B: 0 of 2 attempts. The left arm has never taken a tile from B.
2. **Most turn steps have never run on a real arm**: the left arm draw to the flip spot F, the flip directly after a draw, reading the revealed face as part of a turn, the discard push to DH01, the flat pick to DH07 or DH14, taking a hand tile out, inserting the drawn tile.
3. **Reach**: no arm reaches wall stacks W07 to W31, which is 50 of the 80 wall tiles. The arm insert and removal cover hand cells H07 to H15 only. A person must do the rest.
4. **Right arm model drift**: on 17 December afternoon the right arm was about 2 cm off (4.3° about its base) and recovered by 20:02. Cause not confirmed.
5. **Revealed tile identification is not measured.** On the only recorded flip, YOLO read 7s in 284 frames and 9s in 61 frames (truth 7s).
6. **Game following has never followed a real hand.**
7. **Computer memory**: the dashboard process grows about 4 MB/s (cause unknown). Memory pressure stopped a real two arm run on 17 December 21:50.
8. Many fixes made on 17 December evening still need a dashboard restart and their first real run.

### Most advanced physical operation completed

Hu with both arms in parallel, run `20261217-222411-hu-both`: both arms worked at the same time under the coordinator, 16 tiles pushed in 173 s, no stop, both arms back at rest. From the end pictures 15 lie flat and H07 stayed upright. The only operator action was the start press.

The most advanced single tile manipulation is the right arm picking W01 upper from the wall and placing it on open table (`20261217-205858-grasp`, 88.8 s, one operator confirmation that W01 held a single tile).

### Have we completed a full autonomous Mahjong turn?

No. We have also not completed a manually authorized turn. `grasp_runs/turns.jsonl` holds exactly two turn starts, both ended in step DRAW_TILE with outcome "stopped".

### What currently prevents HuBot from playing an entire game?

In order of the critical path:

1. The draw handoff (right arm to B, then left arm from B) has never succeeded.
2. The discard and refill steps have never run physically.
3. Reach: 50 of 80 wall tiles and 8 of 17 hand cells need a person.
4. Claims (Chi, Pong, Kong) have no arm execution at all. A helper does them from spoken instructions.
5. Game following has never been checked on a live hand with real people.

### Are we realistically ready for the 21 December demonstration?

For a fully autonomous game with both arms: **no**, and three days are not enough to get there safely. Every missing step needs its first physical test, and each of those has so far taken several tries.

A credible demonstration is realistic if it is scoped honestly: live game following and HuBot's decisions on screen, the arms doing the steps that have physical evidence (wall draw to open table, flip at F, hu with both arms), and a helper doing the steps the arms cannot do, guided by HuBot's spoken instructions. Section 17 gives the plan and the fallback.

### Implemented versus physically demonstrated

| Capability | Implemented | Physically demonstrated |
|---|---|---|
| Wall pick, top tile, near wall ends | Yes | Yes (right 7 grips, left 1 grip) |
| Wall pick, bottom tile | Yes | Right W02 only (3 grips) |
| Place on open table | Yes | Yes (5 placements, pictures checked) |
| Place at shared spot B | Yes | No (0 of 2) |
| Left arm take from B | Yes | Never attempted |
| Flip at the flip spot | Yes | Yes (2 of 3 pinch attempts on 17 December) |
| Read the flipped face inside a turn | Yes | Never attempted |
| Push the flipped tile to DH01 | Yes | Never attempted |
| Flat pick DH01 to DH07 or DH14 | Yes | Never attempted |
| Insert drawn tile into hand | Yes (left arm, H07 to H15) | Never attempted (SIM 106 of 108) |
| Take a hand tile out | Yes (left arm, H07 to H15) | Never attempted |
| Chi, Pong, Kong by arm | No | No |
| Hu reveal, both arms | Yes | Yes (3 complete runs) |
| Game following from camera | Yes | Recorded frames only |
| Strategy decision | Yes | Offline only |
| One press turn | Yes | 2 attempts, both stopped at the draw |

---

## 2. Current system architecture

### Component diagram

Status marks: `[P]` used in physical runs, `[O]` offline or simulation only, `[ ]` not connected or not built.

```
 SENSORS                                   PERCEPTION (GPU job jobs/live_yolo.sh via tspgpu)
 +---------------------------+   frames   +------------------------------------------------+
 | D435i overhead            |----------->| scripts/live_perception.py                     |
 |  RGB 1280x720, depth      |   HTTP     |   YOLO11s hubot_with_real3_1280 -> face boxes [P]
 |  848x480, fixed tripod    |            |   SAM 3 -> tile masks (right wall only)       [P]
 +---------------------------+            |   MoGe-2 -> relative depth                    [P]
 +---------------------------+            | scripts/depth_fusion.py  fused = MoGe +        |
 | Left wrist cam (USB2)     |---+        |   smooth(D435i - MoGe)  (second opinion)      [P]
 | Right wrist cam (USB2)    |---+        | scripts/overhead_perception.py stack votes    [P]
 +---------------------------+   |        +------------------------+-----------------------+
 +---------------------------+   |                                 |
 | 12 STS3215 encoders       |   |  wrist frames                   | detections, heights
 | (6 per arm, 50 Hz reads)  |   |                                 v
 +-------------+-------------+   |        +------------------------------------------------+
               |                 +------->| WRIST PERCEPTION (inside each arm run)         |
               |                          |  layout_register (printed grid lineup)    [P]  |
               |                          |  real_arm_model.fit_tile_wrist            [P]  |
               |                          |  tile_back_fit, hand_row, stack_layers    [P]  |
               |                          +------------------------+-----------------------+
               |                                                   |
               |        CALIBRATION AND FRAMES                     |
               |        marker_pose survey fba8b480 (table frame)  [P]
               |        real_arm_model + *_calibrated.yaml (FK, IK, wrist mount) [P]
               |                                                   |
               v                                                   v
 +---------------------------+            +------------------------------------------------+
 | MOTOR SERVERS (per arm)   |            | GAME STATE                                     |
 | so101_workspace/          |            |  scripts/turn_flow.py Reader -> derive()       |
 |  arm_server.py (JSON      |            |    -> TurnFlow (records stable events)    [O]  |
 |  lines over a pipe)       |            |  src/.../game_state.py GameStateTracker   [O]  |
 |  stream_motion.py traj    |            |  table_advisor, claim_review              [O]  |
 |  50 Hz, contact check,    |            +------------------------+-----------------------+
 |  watchdog 100 ms     [P]  |                                     |
 +-------------^-------------+                                     v
               |                          +------------------------------------------------+
               |  move / traj /           | DECISION                                       |
               |  gripper / temps         |  pinned Taiwanese rules engine (maijong)  [O]  |
               |                          |  practice_strategy (shanten, useful tiles)[O]  |
 +-------------+-------------+            |  predictive_discard predict/decide/       [O]  |
 | COORDINATION              |            |    choose_physical                             |
 |  coordinated_client.py    |            |  engine_player (claims, pass)             [O]  |
 |  arm_coordinator.py       |            +------------------------+-----------------------+
 |  path reservations,       |                                     |
 |  stop both           [P]  |                                     v
 +-------------^-------------+            +------------------------------------------------+
               |                          | TURN EXECUTION                                 |
 +-------------+-------------+  runs      |  next_action.py (what HuBot does next)    [O]  |
 | MANIPULATION PRIMITIVES   |<-----------|  robot_turn.py (game record link)         [O]  |
 |  grasp_tile.Grasp    [P]  |            |  web_turn.py "Full turn"  draw step only  [P]  |
 |  web_flip / flip_tile[P]  |            |    flip at F, push, flat move, insert     [ ]  |
 |  hu_push, hu_fast,        |            +------------------------------------------------+
 |  web_dual_hu         [P]  |
 |  hand_move.FlatTake  [O]  |            +------------------------------------------------+
 |  hand_insert.HandCarry[O] |            | UNIFIED DASHBOARD  scripts/play_table.py +     |
 |  default_hold        [P]  |<-----------|  scripts/dashboard/cameras.html (2641 lines)    |
 +---------------------------+  presses   |  web_motion.py: locks, STOP, heartbeat    [P]  |
                                          |  table twin (read only, live encoders)    [P]  |
 +---------------------------+            |  motion profile editor                    [P]  |
 | MuJoCo (scripts/          |            +------------------------------------------------+
 |  connected_sim.py, demos/)|
 |  offline sim         [O]  |   MuJoCo arm models are also used live as collision
 |  collision shapes for     |   geometry by the coordinator and the hu planner [P]
 |  live checks         [P]  |
 +---------------------------+
```

### Main data flows

1. **Overhead path.** D435i frames reach `play_table.py`. A GPU job (`jobs/live_yolo.sh`, queued through `tspgpu`) runs YOLO, SAM 3 and MoGe-2. The dashboard turns detections into table coordinates through the survey's marker pose.
2. **Arm run path.** A browser press calls a `web_motion.py` route. The route starts a run class (`grasp_tile.Grasp` subclass) in the dashboard process. The run plans with `real_arm_model.py`, looks with the wrist camera, and sends `move`, `traj`, `gripper` and `temps` commands as JSON lines to that arm's `arm_server.py` subprocess. With `--two-arm-coordinator` every motion command first passes `coordinated_client.py`, which reserves the path against the other arm.
3. **Game path.** `turn_flow.py` votes over the last 6 detector scans and records events into the game record when they are stable. `next_action.py` reads the record and the table and proposes HuBot's next step. A press starts `web_turn.py`, which runs the primitive. `robot_turn.py` writes HuBot's draw and discard into the record only after the camera check.
4. **Logs.** Every run writes `events.json` with every command and reply, wrist decision frames with joint readings, motor stream logs, and overhead and wrist pictures at each step.

### What is missing from the requested architecture

| Requested component | Actual state |
|---|---|
| SAM2 | Not used. The system uses **SAM 3** (`/mnt/linux-data/edoardo/models/sam/sam3.pt`). SAM 2.1 was deleted at the user's request on 16 December. |
| Semantic world model | No single world model. Three separate views exist: the game record (`turn_flow`), the overhead stack heights (`overhead_perception`), and the read only twin. Arm runs do not read the twin. |
| Motion planner | No general motion planner (no sampling planner). Each primitive has its own planner built on the arm model's inverse kinematics plus clearance checks against the table, the tiles seen by the cameras and the other arm. |
| Turn detection | `turn_flow.py`. Connected to the dashboard. Never run on a live hand. |
| Dual arm coordinator | `arm_coordinator.py`. Used physically in hu runs only. Turn primitives run one arm at a time. |

---

## 3. Camera and robot calibration

### Overhead camera (Intel RealSense D435i)

| Item | Active value | Source | Accuracy evidence |
|---|---|---|---|
| Intrinsics | Factory: RGB fx 907.11, fy 906.86, cx 637.50, cy 383.42 (1280x720), distortion zero. Depth fx 427.32 (848x480) | `outputs/integration/d435i_factory_20261214.json` | Factory values, not recalibrated |
| Extrinsics (table frame) | Marker pose from 30 samples, camera 37 cm above the table, looking down 41.9° | `outputs/lack_d435i/table_20261214_170338_034161/marker_pose.json` | Marker reprojection RMS 0.094 px, camera position spread 1.5, 0.8, 2.5 mm over the 30 samples |
| RGB to depth registration | Factory depth to colour transform (14.8 mm baseline) | same factory file | The D435i reads a 14 mm tile top at about 9 to 11.6 mm. Registration error itself is UNKNOWN |
| Table registration | Printed sheet ("slide" layout) aligned to the marker frame | `scripts/check_printed_layout.py` | Printed grid within 3.4 px (about 2 mm) of the survey at the table corners (17 December). Replay of 24 native views: marker RMS 0.25 px median |
| Camera fixed? | Yes. Game following uses the saved survey and no longer needs the marker visible | 17 December change | A shift above 12 px gives only a hint |

### Wrist cameras

| Item | Left | Right |
|---|---|---|
| Lens calibration | `configs/wrist_camera.json`, 25 views, RMS 0.40 px, 18 November | `configs/wrist_camera_right.json`, 25 views, RMS 0.47 px, 25 November |
| Mount (camera to wrist) | Fitted as part of the arm model, rotation correction (0.132, −0.029, 0.005) rad, translation (7.5, 5.9, −46.3) mm | (0.158, −0.010, −0.014) rad, (2.6, 8.4, −50.8) mm |

### Arms

| Item | Left | Right |
|---|---|---|
| Motor calibration file | `so101_workspace/configs/calibration/so101_left.json`, sha256 `bc6e9053…` | `so101_right.json`, sha256 `e105ff99…`, recalibrated 14 December 17:45 |
| Encoder to joint angle | 4096 counts per turn (0.088° per count), all signs +1, zero offsets in the model file | same |
| Base position (table frame, mm) | (−255.79, 188.65, 10.11) | (−252.22, −185.16, 9.45) |
| Joint zero corrections of the installed fit (counts) | pan −13.8, lift −15.0, elbow −30.0, wrist_flex +18.2 | in the installed file as raw_at_zero values (pan 2026.22, lift 1993.84, elbow 2121.79, wrist_flex 2002.18) |
| TCP | Jaw tip from the arm model geometry. Left fingers carry 4 mm balls 4.5 mm from the fingertip end. No separate TCP calibration | same, no balls |
| Model version | M3 balanced (base, 4 joint zeros, camera mount) | M3 balanced |
| Installed | 16 December 14:00 | 16 December 12:59 |
| Rollback | delete the `_calibrated.yaml` file | same |

### Automatic calibration sweeps

| Run | Arm | Poses | Duration | Max temperature | Result |
|---|---|---|---|---|---|
| `20261215-232207-dry` | right | 38 of 38 | 387 s | 44 °C | Fit not usable (print registration ambiguous from high views) |
| `20261215-234808-dry` | right | 40 of 40 | 392 s | 43 °C | Marker poses only, extrapolated 12 mm wrong at grip height |
| `20261216-121904-dry`, `122658-dry` | right | 44 planned, 0 to 32 captured | 271 s, 606 s | false 55 and 58 °C gripper readings stopped them | Pooled data, installed |
| `20261216-132738-dry` | left | 60 of 60 | 1600 s | 48 °C | Installed |
| `20261217-200223-dry` | right | 60 of 60 | 739 s | | Check after the drift. Installed model still fits, nothing installed |

### Before and after calibration

All errors below are **wrist camera reprojection errors in table millimetres**: the arm model predicts where the camera sees known points (marker corners, printed cells). They measure the camera and kinematic model together. They are not independent measurements of the gripper.

| Metric | Left before | Left after | Right before | Right after (install, 16 Dec) | Right recheck (17 Dec 20:02) |
|---|---|---|---|---|---|
| Mean, marker views | 12.58 (n 38) | 2.90 (n 38) | UNKNOWN | UNKNOWN | 2.74 (n 42) |
| Median, marker views | 11.99 | 2.50 | 4.6 (earlier fit) | 1.8 (cross validated) | 2.27 |
| P95, marker views | 18.84 | 5.08 | UNKNOWN | UNKNOWN | 5.62 |
| Max, marker views | 21.62 | 11.56 (one bad frame) | UNKNOWN | UNKNOWN | 6.07 |
| Median, held out low poses (camera 30 to 75 mm above table) | 8.83 (n 6) | 2.53 (n 6) | 10.0 | 2.8 | 3.08 (n 6) |
| Max, held out low poses | 9.49 | 4.12 | UNKNOWN | 5.1 | 6.00 |
| Wall frames, median | 8.94 (n 1) | 5.0 (n 1) | 9.2 | 2.2 (max 4.2) | 8.15 (n 4, frames from the 19:34 drift run) |
| Orientation error | NOT TESTED | NOT TESTED | NOT TESTED | NOT TESTED | NOT TESTED |
| Repeatability | UNKNOWN (5 repeat poses captured, not analysed) | UNKNOWN | | 0.1 to 0.9 mm (repeat poses, 16 Dec) | |
| Independent validation samples (gripper measured by another instrument) | 0 | 0 | 0 | 0 | 0 |

Sources: `outputs/calibration/left/fit_20261216-132738-dry/report.json`, `outputs/calibration/right/fit_20261216_balanced/candidate.yaml`, `outputs/calibration/right/fit_20261217-200223/report.json`. "Right before" is the website's nominal model before the sweep, from the session notes of 16 December.

### Four different accuracies

| Accuracy | What we have |
|---|---|
| Camera registration (overhead) | Marker RMS 0.09 px at survey, 0.25 px in replays. Printed grid within about 2 mm at the corners. |
| Wrist camera localization | Tile and print positions in the wrist image agree within 1 to 2 mm between frames. On 17 December wrist and overhead tile fits agreed within 2.5 mm on real pictures. |
| Forward kinematics | The table above (2 to 3 mm median at held out low poses). Command to encoder reply distance in replays: left 4.1 mm median, right 3.2 mm median, right p95 15.6 mm (includes motion in progress). |
| Physical gripper accuracy | **NOT TESTED independently.** Indirect: every real pick aligns in closed loop to 1 to 3 mm in the wrist image before the grip. One photo check on 16 December estimated the true model error near 1 mm at W02. The planned independent placement test (tiles placed on printed cells, measured by the overhead camera) has not been done. |

### Does calibration generalize to untested positions?

Partly. The first right arm fits used only high poses and were 12 mm wrong at grip height. Adding low poses fixed that. Since the installs, picks at slots that were not in the calibration data (W01, W03, W05, left W39) needed only 1 to 4 mm wrist correction.

Two unresolved observations:

1. On 17 December afternoon every right arm correction was 13 to 21 mm (four runs). A model with a 4.3° base rotation explains them within 1.6 mm RMS. By 20:02 the sweep showed the installed model fitting again (2.27 mm). The likely cause is that the base clamp moved and was put back. **This is a hypothesis, not a confirmed root cause.**
2. The 20:02 refit found the wall frames from 19:34 still 8 to 10 mm off for every candidate model, and the fitter refused to recommend an install because of that. One hour later the right arm picked W01 with a 2 mm correction. These two facts have not been reconciled.

### Remaining systematic errors and per slot corrections

The system does not use per slot correction tables for picking. It does keep these learned or measured corrections:

| File or rule | What it corrects | Scope |
|---|---|---|
| `grasp_runs/slot_prior.json` | Median of the last 5 accepted wall registration shifts per arm | Used only to break ties when the print lineup is ambiguous |
| `layout_register.row_drift_gate` | Left wall stacks stand 2 to 8 mm toward HuBot from their printed cells | Wall rows |
| `configs/hu_sweep_sag.json` | Per hand cell joint sag of the left arm (elbow 12 to 36 counts) | Hu sweep only, valid only for the same calibration |
| `configs/hu_fast_lag.json` plus a lag factor learned per push | Joint lag during the fast hu push | Hu only. The learned factor is NOT TESTED on the real arms |
| D435i tile height bias | 14 mm tiles read as 9 to 11.6 mm | Handled by voting with MoGe-2 and SAM 3, not corrected |

---

## 4. Physical manipulation primitive readiness

Counts come from the `events.json` of every run in `/mnt/hdd/mahjongbot/grasp_runs/` from 14 to 17 December. A pick is a success when the tile was gripped and lifted. A placement is a success when the wrist picture after release shows one flat tile at the destination (checked for all five, see image 06).

| Primitive | Assigned arm | Implemented | Simulation tested | Physical attempts | Physical successes | Median duration | Remaining problem |
|---|---|---|---|---|---|---|---|
| Upper layer connected wall pickup | Right W01 to W06, left W32 to W40 | Yes (`grasp_tile.Grasp`) | Yes | Right 16 (11 after the 16 Dec calibration), left 1 | Right 7 (all after calibration), left 1 | Whole pick and place 164 s (n 5), latest 88.8 s | Refusals when the printed lineup is ambiguous (3 of 11 since calibration), one settle stop, the 17 Dec right drift |
| Lower layer connected wall pickup | Same | Yes | Yes | Right 5, left 0 | Right 3, all at W02 | Same | Only one slot ever tested. Left never tried. Bottom tile under a stack is refused (correct) |
| Tile lifting | Both | Yes | Yes | 11 grips | 11 lifted, no drop recorded | About 5 s (lift trajectory) | Loaded lift needs a settle, otherwise the tile drags |
| Tile transportation | Both | Yes (glide, one trajectory) | Yes | 9 grips with a destination | 7 reached above the destination | About 7 s | 2 stopped on the finger lean limit for the destination (32° during the carry, 37° before it, tile put back) |
| Shared buffer placement (B) | Right places, left takes | Yes (`web_turn.py`, B at (−40, 16) mm) | Yes (other B positions) | Right 2, left 0 | 0 | | 19:34 refused (right model 2 cm off, B lies on the black marker with few printed edges). 20:21 settle stop before the pick |
| Tile flipping | Left (hang flip) | Yes (`web_flip`, `flip_tile --mode hang`) | Yes | 7 website runs (16 and 17 Dec): 4 stopped while moving the tile to a free place, 3 reached the pinch | 2 (17:13 and 22:11). One earlier CLI success on 30 Nov | 84 s and 176 s | The move to a free place never completed (carry clearance, lamp glare). The 17:13 tile stood upside down and twisted 9° |
| Revealed tile identification | Overhead YOLO | Yes (votes, asks when split) | Yes (hu sim: 16 of 16 faces) | 1 recorded flip | Majority right (7s in 284 frames, 9s in 61) | | Never measured as a step of a turn. Upside down standing tile |
| Existing hand tile pickup | Left (`hand_insert` take out, or push then `FlatTake`) | Yes | Contact sim (`demos/hand_insert_sim.py`) | 0 | 0 | | Never run. Only H07 to H15 |
| Discard placement | Left pushes the standing tile from F onto DH01 | Yes | Geometry screen only (`tmp_tests/turn/river.py`) | 0 | 0 | | Never run. The flat move DH01 to DH07, DH14 also never run, and only two river cells are reachable |
| Newly drawn tile insertion | Left (`hand_insert.HandCarry`) | Yes, NOT COMMISSIONED | 106 of 108 contact sim runs | 0 | 0 | | Never run. H07 to H15 only. Narrow hole widening has no rehearsal |
| Flower replacement | Person places the flower, arm draws the tail like a normal draw | Flow and button logic only | Synthetic games | 0 | 0 | | No arm step to put a flower in the flower row |
| Chi execution | Person (spoken instructions) | NOT BUILT for the arm | | 0 | 0 | | |
| Pong execution | Person | NOT BUILT for the arm | | 0 | 0 | | |
| Kong execution | Person | NOT BUILT for the arm | | 0 | 0 | | |
| Hu reveal | Both arms in parallel | Yes (`hu_fast`, `web_dual_hu`) | Yes (17 of 17 in every recent case, tiles kinematic) | 12 two arm runs on 17 Dec (3 never moved) | 3 complete without a stop. Fast push: 87 of 94 pushed tiles lie flat (pictures, counted by the sessions) | Fast 172 s and 173 s, slow 606 s | Software stops in 5 of 7 fast runs (fixed one by one), left pushes sink toward the middle |
| Return to ready position | Both | Yes (`default_pose`, `default_hold`) | Offline | 73 logged runs 16 to 17 Dec | 57 reached the pose. 16 refused or stopped before or at torque on | 9.3 s from the run start to arrival, 8.5 s of movement (medians, n 32 and 28, recomputed for the addendum) | No stop since 17 Dec 17:44. The 73 runs do not include 18 December. On 18 December there are 4 more runs, all ok: 2 reached the default position (left at the new pose E for the first time) and 2 folded |
| Failure recovery | Both | Settle recovery with bounded retries (approved, on). Hold plus "r" or "h" after any stop | Offline only | 0 automatic recoveries | 0 | | Settle recovery has never triggered on a real arm. Every real stop so far needed the operator |

### Detail per primitive

| Primitive | Tested physical positions | Untested positions | Failure modes seen | Neighbour displacement | Manual interventions | Ready for autonomous execution? |
|---|---|---|---|---|---|---|
| Upper wall pick | Right W01, W02, W03, W05. Left W39 | Right W04 (single tile), W06. Left W32 to W38, W40 | Ambiguous print lineup (refusal), wrist sees nothing, settle miss, model drift | Not measured (no camera check after a pick) | One "single tile?" answer per pick, plus "Continue" prompts unless auto | Partly. Refuses rather than fails, but about 1 in 3 attempts refuses |
| Lower wall pick | Right W02 | All others | Settle miss | Not measured | Same | No, one slot only |
| Placement on open table | Right to (−0.4, −65.6), (38.5, −103.1), (−1.8, −60.7), (−27.3, −58.8). Left to (116.3, 115.2) | Any cell of the play area | Destination lineup ambiguous, finger lean limit | Not measured | Same | For open table yes. For the turn spots no evidence |
| Shared spot B | Attempted twice | | Model drift, few printed edges on the marker | | | No |
| Flip | One spot near DH01 and DH02 (about (−33, 86) mm) | Everything else. The plan only fits in a small patch, neighbours block the rest | Missed pinch (jaws at the width limit), relocate stops | The 16:18 miss slid the tile 5 mm | The tile already lay at the spot when the run started (no arm run placed it, the logs do not say how it got there). The face check is the operator's | No |
| Hu reveal | Whole row H01 to H17 | | Tile slides instead of tipping (wrong finger or push order), low push, software stops | 19:41 run knocked H12 over. H01 and H02 lean on the wall stack W01 | Start press. Fold after | Yes for the demo, with the 17:46 order |

---

## 5. Connected wall grasping

### Results by arm, layer and region

| Arm | Layer | Slots | Attempts | Gripped | Placed | Refused or stopped | Before calibration | After calibration |
|---|---|---|---|---|---|---|---|---|
| Right | Upper | W01 (7), W02 (1), W03 (1), W04 (5), W05 (1), W06 (1) | 16 | 7 | 3 | 9 | W04 0 of 5, W06 empty correctly refused | 7 of 11 |
| Right | Lower | W02 (4), W06 (1) | 5 | 3 | 1 | 2 | W02 1 of 2 | W02 2 of 2, W06 refused (stack above) |
| Left | Upper | W39 | 1 | 1 | 1 | 0 | W40 and W38 dry runs failed (model 16 mm off) | 1 of 1 |
| Left | Lower | none | 0 | | | | | |

Wall regions: only the stacks next to each arm (right W01 to W06 at the HuBot end of the right wall, left W32 to W40 at the HuBot end of the left wall) are reachable. W07 to W31 are out of reach for both arms (checked with the website's pre torque checks, `/mnt/hdd/mahjongbot/tmp_tests/reach_table.json`).

Previously tested versus untested: before the 16 December calibration only W02 lower had ever been gripped. Since then the right arm gripped four slots it had never picked before (W01, W03, W05 upper, W02 upper) and the left arm one (W39), each on its first successful attempt at that slot.

### Execution times, retries and corrections (runs after calibration that gripped)

| Run | Arm, slot | Wrist correction at the wall | Wrist alignment before grip | Destination correction | Outcome | Duration |
|---|---|---|---|---|---|---|
| 20261216-140751 | Right W02 lower | 3.6 mm | 2.2 then 1.1 mm | | Gripped, place refused (held tile hid the cells, fixed) | 242.5 s |
| 20261216-141706 | Right W02 lower | 3.6 mm | | 3 mm | Placed | 226.7 s |
| 20261216-161655 | Right W05 upper | 4.2 mm | 1.0 mm | | Lifted and put back (no destination) | 190.3 s |
| 20261216-192005 | Right W01 upper | 1.0 mm | | | Stopped during carry, finger lean 32° | 589.0 s |
| 20261216-200518 | Left W39 upper | 4.1 mm | | 2 mm | Placed | 216.5 s |
| 20261216-221534 | Right W03 upper | 2.0 mm | | | Put back, destination lean 37° | 133.6 s |
| 20261216-222809 | Right W01 upper | 2.0 mm | | lineup margin 0.33 | Placed | 163.9 s |
| 20261216-224006 | Right W02 upper | 3.2 mm | | lineup margin 0.25 | Placed | 147.4 s |
| 20261217-193417 | Right W01 upper | 21.4 mm | | refused | Held above B, returned by the operator | 126.8 s |
| 20261217-205858 | Right W01 upper | 2.0 mm | 5.8, then 1.3, then 1.2 mm | 4 mm, margin 0.36 | Placed | 88.8 s |

Retries: none automatic. A refused or stopped pick was restarted by the operator as a new run.

Neighbouring tile disturbance: **not measured**. There is no camera check of the neighbours after a pick. No log reports a neighbour displaced by a wall pick, and the pictures were not analysed for it.

### Generalized 3D pose based grasping, or per slot corrections?

Neither extreme. The approach is a calibrated arm model plus closed loop wrist camera correction for every pick:

1. The target comes from the printed layout (slot centre in table coordinates) and the overhead stack height. No per slot offset table is used.
2. Above the slot, the wrist camera registers the printed grid (±30 mm search, ±6° yaw) and fits the tile shape. The arm then moves to the measured tile, not to the slot centre.
3. The tile's pose is a 2D position and yaw on the table plane plus a layer height. Full 6 DoF tile pose estimation was tried and rejected (8 to 13 mm error along the row).

The remaining learned values (slot prior, row drift gate) only break ties when the printed lineup is ambiguous. They do not move the target.

### Where do the remaining failures come from?

| Origin | Runs | Notes |
|---|---|---|
| Perception | 141520 (margin 0.03), 162802 (margin 0.19), 222633 (sees nothing), 15 Dec W04 runs | Printed grid hidden by tiles, repeats every 22 mm. Overhead depth read W04 as two tiles |
| Calibration or perception | 193417 | The destination check at B was ambiguous (margin 0.10 mm, need 0.20) while the right model was about 21 mm off (the 17 Dec afternoon drift, root cause not confirmed). The few printed edges on the marker under B are a second candidate. One run cannot separate them |
| IK and reach | 192005, 221534 | Destination needed a finger lean beyond the 35° limit. Fixed with one carry plan checked before the grip (22:45 on 16 Dec), not yet retested at that destination |
| Clearance | none for wall picks | |
| Trajectory planning | none | |
| Motor tracking | 222126 (elbow +5), 202158 (pan −5 against tolerance 4) | The right pan sticks: pushes under 10 counts moved it 0 of 11 times. Settle recovery built, never triggered on the real arm |
| Physical contact | none recorded | |

---

## 6. Dual arm gameplay workflow

### Intended workflow versus what is implemented

| Step | Intended | Implemented as | Software status | Physical status |
|---|---|---|---|---|
| 1 | Right arm draws from the wall | Right arm draws W01 to W06. The left arm draws W32 to W40 itself, straight to F. For W07 to W31 a person puts the tile face down on F | Built (`web_turn.py`, `next_action.py`) | Right wall draw works to open table. Left draw to F never run |
| 2 | Right arm places it in a shared buffer | Right arm places at B (−40, 16) mm | Built | 0 of 2 |
| 3 | Left arm flips the tile | Left arm carries the tile from B to F (−48, 85) mm, then hang flip | Built | Carry from B never run. Flip near F 2 of 3, each from a tile that already lay there (no arm run placed it) |
| 4 | Perception identifies the tile | Overhead YOLO votes on the standing tile at F. A split vote asks the operator | Built | One flip recorded (votes 284 to 61). Never inside a turn |
| 5 | Strategy recalculated | `predictive_discard.decide` | Built, unit tests | Offline only |
| 6 | Discard the drawn tile directly | Left arm pushes the standing tile from F onto DH01 | Built, first push asks the operator | Never run |
| 7 | Right arm removes the hand tile and discards it | **Left** arm. Order is insert first: new tile from F into the free hand cell nearest the discard, then the hand tile out to F, then the push onto DH01 | Built and wired into "Full turn" (`web_turn.py:574`, H07 to H15, other cells by a person). The first use of each kind runs a dry run and asks the operator. `hand_insert.py` NOT COMMISSIONED | Never run. None of the 409 run folders is an insert, take out or carry run, and no `turn.json` holds an approved dry run (`carry_ok`) |
| 8 | Right arm inserts the new tile into the vacant slot | **Left** arm, see step 7. H07 to H15 only, other cells by a person | Built | Never run |
| 9 | Perception verifies the final state | Camera check that DH01 holds the tile and the old slot is empty | Built | Never run |
| 10 | Controller completes the turn | `robot_turn.py` records the draw (as held) and the discard only after the camera check. A later press moves the old discard from DH01 to DH07, then DH14 | Built | Never run |

### Answers to the specific questions

1. **Shared buffer validated for both arms?** No. The right arm has never placed a tile at B. The left arm has never taken one from B.
2. **Can the left arm reliably flip a tile?** Not yet. 2 of 3 pinches stood the tile, 0 of 4 runs that first had to move the tile to a free place got that far.
3. **Can the right arm reach all necessary hand positions?** No. The right arm cannot reach DH01 (49° finger lean against a 35° limit), DH02, F or the hand cells for insertion. This is why steps 6 to 8 moved to the left arm.
4. **Can we remove a hand tile without disturbing its neighbours?** Unknown. Never run physically. In contact simulation 106 of 108 inserts and removals passed (two end tile falls at H01, outside the arm cells).
5. **Can we insert a replacement tile into a vacant slot?** Unknown. Never run physically.
6. **Have both discard branches been tested?** Not physically. In the synthetic game simulation with arms (`scripts/simulate_turns.py --arms`, 80 hands, 18 December): inserts by arm 164 and by a person 171, take outs by arm 132 and by a person 182. Simulation of the game logic only, no physics.
7. **Can both arms complete this sequence without manual repositioning?** No evidence. Every real turn attempt stopped in step 1 or 2.
8. **First incomplete step:** step 2, the right arm placing at B.
9. **What happens if an action fails midway?** Every stop holds the arm with torque on and waits for the operator: "r" retries where offered, "h" returns home. If the arm still holds a tile, going home closes the gripper and the tile drops when torque goes off. The turn log records the outcome "stopped". The game record is only written after the camera check, so a stopped turn leaves no wrong event. "Next action" then offers the person step: a face down tile already on F is flipped on the next press, otherwise a person finishes the step by hand (103 such stops were finished by hand in the game simulation, all records right).

### Why the workflow deviates

1. **Reach.** The right arm's shoulder_lift range is limited by a wall on its right side (calibrated only to the wall). Its finger lean limit stops it short of DH01, F and the hand. The two arms share only spots on the black marker in the middle of the table, which is why B lies there.
2. **Flip spot.** With real tiles the flip only plans in a small patch near DH01 and DH02. Elsewhere neighbouring tiles block the jaws. So F is fixed, and the discard is a push from F onto DH01.
3. **Insert first.** Taking the hand tile out first would leave a standing tile at F with nowhere for the new tile. Inserting first frees F for the discard.
4. **River capacity.** Only DH07 and DH14 are reachable for the flat move off DH01. After two turns the third discard stays on DH01 and a person must move it.

### Do both arms contribute meaningfully?

Only partly. In a normal turn the right arm's only job is drawing from W01 to W06 (12 of the 80 wall tiles), which happens early in a hand. Everything else in the turn (flip, read, discard, insert, river move) is the left arm. The right arm is essential in the hu reveal, where both arms push at once. The dual arm commitment of the proposal is therefore met by the hu reveal and by the draw handoff at B, and the B handoff has not worked yet.

---

## 7. Motion speed and performance

### Active motion profiles

Units: servo counts (4096 per turn, 0.088° per count). Values read from the files named in section 0.

| Setting | Left arm | Right arm |
|---|---|---|
| Travel velocity (plain moves, average) | 150 counts/s | 150 counts/s |
| Peak travel velocity | 225 counts/s (smoothstep peak 1.5 x average), held below the servo cap | same |
| Motor side speed cap (Goal_Speed register) | 360 | 360 |
| Acceleration and deceleration | Acceleration register 6 (600 counts/s²). Deceleration uses the same register (no separate setting) | same |
| Precision alignment speed | No separate setting. Alignment moves use the travel speed | same |
| Contact checked descent speed | 20 counts/s, contact = lag change of 20 counts | same |
| Gripper speed | 100, gripper torque limit 500 | same |
| Streaming trajectory speed | 200 counts/s, 600 counts/s² | same |
| Live stream "fast" mode (teleoperation) | Approved 200/600 | Not approved |
| Maximum command increment | 800 counts per plain move | 400 counts per plain move |
| Tracking stop limit | Plain moves 80 counts (elbow 110, lift 100). Streams 60 + 0.4 s x speed | same |
| Settling tolerance | 10 counts | 10 counts, shoulder_pan 4 |
| Settling timeout | 5 s, up to 4 corrections of at most 90 counts | same |
| Servo position gain P | 24 on the five arm joints (session only), gripper 16 | Stock 16 |
| Controller update frequency | Trajectories 50 Hz. Plain moves interpolated at 10 Hz. Streaming watchdog 100 ms, 3 missed ticks stop | same |

### Profile history and validation status

| Date | Change | Physical validation |
|---|---|---|
| 19 Nov to 15 Dec | Left travel 40 then 100 counts/s. Right 20 then 100 (15 Dec) | Many runs |
| 16 Dec 21:51 | Baseline frozen by the profile editor: left travel 100, servo cap 150, register 1, streaming 100/100. Right travel 100, cap 150, register 1, streaming 20/100 | Baseline |
| 17 Dec 00:36 | Left 250 / register 3 / streaming 150/300 | Air sweep 003900: 52 % of the tracking stop limit |
| 17 Dec 02:16 | Both arms: cap 360, register 6, streaming 200/600, travel 150 (operator's request in chat) | Used in every run since. Hu runs at 200 used at most 49 % of the tracking limit |
| 17 Dec 14:21 | Right wrist_flex range top 2790 to 3092 (not a speed) | Used in hu runs. The planned slow single joint test and cable check are not logged |

Untested on purpose: descend speed above 20, streaming above 200. At 300 counts/s a stream stopped on tracking in November (wrist_flex 122 counts behind, limit 119). In the speed simulation, 250/1000 stops on tracking.

### Original baseline versus latest tested profile

| Metric | Original baseline | Latest tested profile |
|---|---|---|
| Configured travel velocity | Left 100, right 100 counts/s (right streaming 20) | 150 counts/s, streaming 200 counts/s both arms |
| Actual measured joint velocity | Joints reached about 63 % of the servo cap (117 counts/s at cap 180, November) | 211 to 214 counts/s in the 200 counts/s fast stream air test (26 Nov). Per joint velocity in the 17 Dec runs not extracted |
| TCP travel velocity | UNKNOWN | UNKNOWN (not measured) |
| Wall pickup duration | 222 s for pick and lift back (`20261215-200830`, right) | 42.6 s from start to grip (`20261217-205858`) |
| Pick and place duration | 226.7 s (`20261216-141706`) | 88.8 s (`20261217-205858`) |
| Tile flipping duration | 118 s with operator gates (30 Nov) | 84.1 s (`20261217-221153`) |
| Discard duration | NOT TESTED | NOT TESTED (simulation: left discard 61.0 s at 200/600) |
| Hand insertion duration | NOT TESTED | NOT TESTED |
| Complete turn duration | NOT TESTED | NOT TESTED |
| Hu reveal duration | 704 s for 10 tiles, left arm only (16 Dec) | 173 s for 16 tiles, both arms (`20261217-222411`) |
| Tracking error | 64 to 66 % of the stop limit in the 100/100 air sweeps | At most 49 % in two arm hu runs at 200/600 |
| Physical success rate | See section 4 | See section 4 |
| Maximum recorded motor temperature | 44 °C (15 Dec sweep) | 50 °C, left elbow while held at the default position (17 Dec 00:17, the hold folds at 50 °C). 49 °C wrist roll, 48 °C shoulder lift. A 58 °C gripper value was a known false bus reading |

### Timing breakdown of the fastest pick and place

From the event timestamps of `20261217-205858-grasp` (right arm, W01 upper to open table, 88.8 s). Approximate, rounded to the second.

| Component | Seconds | Share |
|---|---|---|
| Perception (wrist frames and registration) | about 3 | 3 % |
| Planning | under 1 | 1 % |
| Physical movement in trajectories | 54 | 60 % |
| of which the two contact checked descents at 20 counts/s | 24 | 27 % |
| Visual servoing correction moves | about 10 | 11 % |
| Settling | inside the trajectories, not separable | UNKNOWN |
| Gripper close and release | about 6 | 7 % |
| Verification (destination lineup) | under 1 | 1 % |
| Manual confirmation ("single tile on W01?") | 2.4 | 3 % |
| Waiting and gaps between steps | about 12 | 14 % |
| Recovery | 0 | 0 % |

### Largest remaining performance bottleneck

1. **Inside a pick:** the contact checked descents at 20 counts/s, 24 of 88.8 s. This is a safety setting. Raising it needs a physical test of the contact check at the new speed. The simulator cannot judge contact (it models a 20 count lag change only geometrically). I do not recommend raising it without that test.
2. **Across all real runs since 16 December** (5320 s of logs): stop and go travel 35 %, waiting for the operator or holding after a stop 29 %, contact descents 11 %. Of the 1544 s spent waiting for a key, about 1200 s was holding after a STOP. Since then travel became one trajectory, so the largest share left is time after stops. The fix is fewer stops, not higher speed.
3. **Hu reveal:** about 11 s of total time per tile with both arms at once (each arm 12 to 14 s between its own pushes). At 17:46 the right arm finished after 96 s and stood idle for 76 s.

### Motion Profile Editor

| Feature | Status |
|---|---|
| Persistent profiles | Yes, versions kept in `outputs/integration/web_motion/motion_profiles/profiles.json`, baseline byte copy kept |
| Validation | Yes, the motor server's own checks (servo cap 1 to 360, travel x 1.5 ≤ cap, stream x 1.2 ≤ cap, gripper ≤ 150, register 1 to 254). Values above any earlier approved value are marked "not tested yet" but no longer blocked (operator decision 16 Dec) |
| Activation | Yes, with the operator's typed approval, backup `motion.json.bak-<time>-profile`, words appended to `reviewed_by`, refused while any arm process runs |
| Rollback | Yes, "New from original" or any backup file |
| Not built | Recording physical test results per profile, per phase speeds |

---

## 8. Unified calibrated 3D digital twin

The dashboard has a read only "Table twin" panel (`scripts/table_twin.py`, `docs/hubot-twin.md`). It draws all layers in the table frame of the overhead survey.

| Element | In the same 3D table frame? | Evidence |
|---|---|---|
| RGBD point cloud (D435i native depth) | Yes | Replay and recorded frames |
| MoGe-2 geometry | Yes (toggle) | Recorded frames |
| Fused geometry | Yes (toggle) | Recorded frames. Fusion takes 824 ms median on CPU |
| SAM2 segmentation | SAM 3 masks (toggle). SAM2 is not used | Recorded frames |
| YOLO tile classification | Yes, labelled points | Recorded frames |
| Semantic tile positions | Wall slots (33 of 40 estimated in the screenshot), discard rows | Recorded frames |
| Persistent tile identities | No per tile identity in the twin. The game record keeps faces per cell | |
| Both articulated robot models | Yes (MuJoCo collision boxes of both arms) | |
| Live motor encoder feedback | Yes, in live sessions (`--twin-feedback`, display only). CORRECTED after the first version of this report: 32 of the 39 recorded live sessions since 17 December 01:07 store real encoder readings for both arms with most frames (12,846 of 14,120 frames, `/mnt/hdd/mahjongbot/live/<session>/frames/<id>/feedback.json`, source "Motor controller" or "Torque off reader", `display_only: true`). Example: on 18 December 11:46 the left arm read pan 1254, lift 1964, elbow 1077, wrist_flex 3064, which is pose E | Image 01 is older and shows a simulated feed. No screenshot of the live view exists |
| Calibrated joint angles | Yes, the installed `_calibrated.yaml` models | |
| Both gripper TCP poses | Fixed jaw tips of both arms, moving jaw when measured | |
| Commanded and target TCP poses | "Command" and "Pick preview" layers | |
| Planned and executed trajectories | Executed path from motor replies ("Reply path") in replays. Planned path only for the pick preview | |
| Camera intrinsics and extrinsics | Yes, the survey and factory intrinsics | |
| Motor calibration, robot base, wrist camera transforms, TCP offsets | Through the arm models | |
| Collision geometry | MJCF boxes layer | |
| Mahjong game state | One field ("Game: Unconfirmed"). The game is shown in the separate "Follow the game" panel | |

### Answers

1. **Unified or separate?** Partly unified. Perception layers and both arm models share one calibrated frame inside the twin. The game state and the arm runs are separate panels. The twin is read only.
2. **Does the twin use actual encoder feedback?** Yes in every live session since 17 December 01:07 (see the table above). It only displays them. No planner or arm run reads the twin, and nothing checks the displayed jaw positions independently.
3. **Are both arms registered to the physical table?** Through the calibrated arm models, yes, with the accuracies of section 3. Not independently checked.
4. **Can we compare predicted robot geometry with camera images?** Yes in replays: two right wrist frames matched within 18 and 50 ms of an encoder reading. A third at 151 ms was withheld (80 ms rule).
5. **Can we independently observe the physical gripper position?** No. There is no independent TCP measurement. The report field "Independent TCP: Unknown" in image 01 says so.
6. **Does the planner consume the same world state?** No. Each arm run reads the cameras and the arm model directly.
7. **Update rates and latency.** Native scene build 58.7 ms mean, 904 ms with fusion (CPU replay). Browser redraw 60 FPS. Camera spread between feeds 45.8 ms median, 78.2 ms p95. End to end live latency UNKNOWN.
8. **Measured, estimated, inferred or simulated.** Measured: RGB, depth, wrist images, encoder counts. Estimated: TCP from forward kinematics, tile positions from detections, wall heights from the fused vote. Inferred: game events, slot occupancy, stack layers. Simulated: nothing in a live session. The encoder feed in image 01 was simulated.

### Screenshots

No screenshot exists of a live session that shows the complete table, both arms, semantic tiles and the game state together. The images below are the most recent available. None was made for this report (making new ones would need a mock dashboard, which is avoided while the real arms may be in use).

1. `HUBOT_PROGRESS_REPORT_2026-12-18_images/01_twin_mock_feed_20261216.png`. Table twin, 16 December 23:47. Recorded table scene with a **simulated** encoder feed for both arms. Shows depth points, YOLO labels, wall slots, both arm models and TCPs.
2. `02_follow_the_game_recorded_frames_20261217.png`. "Follow the game" on recorded frames, 17 December 00:38. The flow recorded Right's 4p at DR08 and asks whether anyone claims it.
3. `03_hubot_thinking_recorded_frames_20261217.png`. "HuBot's thinking" box on recorded frames, 17 December 14:09.
4. `04_real_hu_both_arms_20261217-222411_end.png`. Real overhead picture at the end of the last complete hu with both arms. H07 is the tile still standing in the middle of the row.
5. `05_real_flip_20261217-221153_end.png`. Real overhead picture after the 22:11 flip. The flipped tile stands at the flip spot near DH01, face toward HuBot.
6. `06_real_wall_placements_5_runs.jpg`. Contact sheet of the five real placements: wrist picture right after release (left) and overhead picture at the end (right).
7. `07_real_turn_stop_above_B_20261217-193417.png`. Wrist picture of the place check above B in the first real turn, which refused.

![Twin, mock encoder feed](HUBOT_PROGRESS_REPORT_2026-12-18_images/01_twin_mock_feed_20261216.png)

![Follow the game, recorded frames](HUBOT_PROGRESS_REPORT_2026-12-18_images/02_follow_the_game_recorded_frames_20261217.png)

![Real hu with both arms, end](HUBOT_PROGRESS_REPORT_2026-12-18_images/04_real_hu_both_arms_20261217-222411_end.png)

![Real flip, end](HUBOT_PROGRESS_REPORT_2026-12-18_images/05_real_flip_20261217-221153_end.png)

![Five real placements](HUBOT_PROGRESS_REPORT_2026-12-18_images/06_real_wall_placements_5_runs.jpg)

---

## 9. MuJoCo integration

MuJoCo has two roles. Offline, it is the simulator of the real table (`scripts/connected_sim.py`, `demos/*`), driving the real planning code through a simulated motor server with the real motion limits. Live, the MuJoCo arm models provide collision geometry for clearance checks. MuJoCo does not run as a live physics simulation next to the real arms.

| Capability | Status |
|---|---|
| Existing robot and table geometry | Yes. Real base positions, reviewed joint ranges, the printed sheet as texture, tiles 22 x 30 x 14 mm |
| Calibrated robot configurations | Yes, the installed arm models. Error injection for robustness runs |
| Shadow simulation synchronized with encoders | No. The twin computes forward kinematics from encoder counts, but no MuJoCo scene follows the real arms |
| Synchronization with perceived tile positions | No. Simulations use their own layouts |
| Candidate trajectory evaluation | Offline yes (`demos/speed_model.py`, speed ladder, hu plans). Live: only the geometric checks below |
| Collision checking | Yes, live. Arm against arm (`arm_coordinator`, exact convex hull distance because `mj_geomDistance` in MuJoCo 3.3.7 gave false small distances), arm against table and seen tiles |
| Gripper clearance evaluation | Yes, live. The hu planner measures the closed jaw cross section at five poses of each push |
| Dual arm coordination testing | Yes, offline (`demos/dual_turn.py`, `demos/dual_hu.py`, `demos/web_dual_hu_sim.py`) |
| Contact and neighbouring tile movement prediction | Not valid in the table simulator: tiles are kinematic (no slide, no bounce). Separate contact simulations exist for the flip and the hand insert, with soft contacts, not validated against the real tiles |

Known limits shown by real runs: the simulator never showed the tile sliding at 19:41, the false contact at 62 mm, the range overshoot stop or the heartbeat stops, because it does not run the motor server's code or real tile friction.

**Isolation from motors.** On 15 December 15:16 a flip simulation started the real left motor server (a second copy of `grasp_tile` was imported and not patched). No command reached the arm (`so101_workspace/diagnostics/grasp-20261215T071617Z.json` shows no commands). Since then `connected_sim.isolate_hardware()` refuses to start any motor process and patches every copy of the motor client, `grasp_tile.ArmClient` refuses to run inside the simulator, and `tests/test_one_motor_copy.py` guards against a second copy in the dashboard. Simulation batches run through the shared GPU queue (`tspgpu jobs/*.sh`). Replays read logs only.

---

## 10. Mahjong perception and game state understanding

The game is followed by `scripts/turn_flow.py` (option `--auto-turns`). It never moves an arm. Opponents' concealed tiles are never guessed: the strategy only uses HuBot's own tiles and tiles visible on the table.

| Item | Understood? | How | Evidence |
|---|---|---|---|
| Its own hand | Yes | Overhead YOLO reads the faces of HuBot's standing rack H01 to H17 | Real recording: rack complete in 2954 of 2959 readings. The resting left arm can hide H17 |
| Wall occupancy | Near walls yes, far wall untested | Overhead depth, SAM 3 masks and MoGe-2 vote per stack. Empty or one or two tiles | Far wall W13 to W28: no recording with tiles there |
| Upper and lower layers | Yes | Overhead stack vote, and the right arm's wrist check of stack height before a pick | Wrist check right in 58 of 58 correctly paired right frames |
| Other players' discard regions | Yes | Printed rows: Right DR, Far DF, Left DL, HuBot DH (16 cells each), 8 shared DX cells | |
| Individual discard identities | Yes, except hidden cells | YOLO per cell. DR09 is not readable from the camera, DH09 to DH16 are hidden behind HuBot's rack: the page asks the operator | Real 4p at DR08 recorded 1.5 s after it appeared |
| Discard ownership | Yes by row | A tile in a player's own row belongs to that player. DX cells need the operator | |
| Latest confirmed discard | Yes | Game record | |
| Exposed melds | HuBot's yes, humans' by the operator | The camera does not read human melds. The operator confirms them | |
| Current player | Yes | `GameStateTracker` seat and phase | |
| Current turn phase | Yes | Phases awaiting_draw, awaiting_replacement_draw, awaiting_discard, awaiting_response, ended | |
| Pending claim opportunities | Yes | After every discard each other seat must answer. People answer with buttons, HuBot's answer comes from the engine | |
| Wall draw sequence | Yes | From W01 upward, replacements from the tail W40 (`table_advisor.wall_tile`, checked for all 80 tiles) | |

### From observations to confirmed events

1. The Reader votes over the last 6 detector scans (about 1.2 s at 5 Hz). At least 4 must agree, and the 6 scans must span at most 4 s.
2. A tile belongs to a cell when it is within 11 mm of the cell centre and at least 4 mm closer than the next cell, its height is 7 to 19 mm, and its confidence is at least 0.5.
3. `derive()` searches for the legal game events that turn the confirmed game into the table seen now (a pure function).
4. The same conclusion must come out of 2 detector results in a row before it is recorded.
5. Anything spoken (a claim, "nobody claimed", a win) and anything ambiguous becomes a one click question. A timeout or the next player drawing never counts as a pass.

### Handling of difficult cases

| Case | Handling |
|---|---|
| Duplicate detections | Class agnostic NMS, one tile per cell, at most 4 copies of a face. Voting over scans |
| Temporary occlusion | No record while the vote is unstable. The flow waits |
| Human hands over the table | Same as occlusion. On the real recording, about half of the readings saw the right wall moved by a hand. The flow asked for a check instead of recording |
| Moved existing discards | HuBot's own moves are kept in a moves file. A tile moved by a person is noticed and the page asks where it went when it cannot see it |
| Ambiguous player attribution | DX cells always need the operator |
| Uncertain tile identity | "Wrong tile?" and "Type a tile" buttons. A split vote on HuBot's flipped tile asks the operator |
| Inconsistent game state | The flow asks. "Give up this hand" ends it cleanly |

### Measured accuracy

| Test | Data | Result |
|---|---|---|
| Tile detector (`hubot_with_real3_1280`, image size 1280) on held out real overhead frames | 23 frames, 495 tiles (two lab sessions) | 494 correct, 1 wrong class, 0 missed, 1 extra box. Known confusions 1m to 3m, 5s or 9s read as 7s. Never evaluated on wrist images or on a standing tile seen edge on |
| Real recording, three game phases tried on every reading | 2964 frames | 0 false events |
| Whole chain played as live from recorded frames | Real discard 4p at DR08 | Recorded for Right 1.5 s after the first frame. Six seconds of silence recorded nothing |
| Synthetic hands, detector noise like the recording | 120 hands, 14,405 events | 119 followed to the end, 1 wrong event |
| Synthetic hands, strong noise | 44 hands, 5,078 events | 43 followed to the end, 0 wrong |
| Synthetic hands with arm turns (18 Dec) | 80 hands | 80 complete, all 9,448 events right |
| Precision and recall in a real game with real people | | UNKNOWN. Never run |

Sources: `HUBOT_REAL_WORLD_PROGRESS.md` (sections of 17 and 18 December), `outputs/integration/turn_sim_20261217_final`, `/mnt/hdd/mahjongbot/turn_sim/arms_insert_20261218`.

---

## 11. Turn detection and autonomous authorization

### Implemented state machine (logical game state)

```
  HAND_STARTED  (operator: first seat, tiles left, "Start the hand")
        |
        v
  +-> AWAITING_DRAW (seat s)
  |       |  human: the draw is implied by that player's own discard (racks are hidden)
  |       |  HuBot: "Next action" proposes the arm draw, an operator press starts it
  |       |  flower: FLOWER_CONFIRMED -> AWAITING_REPLACEMENT_DRAW (tail W40)
  |       v
  |   AWAITING_DISCARD (seat s)
  |       |  camera: a new tile stable in s's own discard row
  |       |  HuBot: recorded only after the camera check of DH01
  |       v
  |   AWAITING_RESPONSE (discard d)
  |       |  every other seat must answer: N (nobody) or a claim button
  |       |  HuBot's answer from the engine
  |       +--------------+---------------+------------------------+
  |       | nobody       | Chi or Pong   | Kong                   | Hu
  |       v              v               v                        v
  +--- next seat     AWAITING_DISCARD  AWAITING_REPLACEMENT_DRAW  ENDED
                     (claimer)         (claimer, tail)
```

### Answers

1. **Does it automatically detect a new human discard?** Yes, from the camera. Shown on recorded frames (4p at DR08). Never in a live hand.
2. **Does it identify the discarding player?** Yes from the discard row. Shared DX cells need the operator.
3. **New discard versus an existing tile being moved?** A tile that moves between cells is not a legal event, so the flow asks. HuBot's own river moves are recorded separately.
4. **Chi, Pong, Kong and Hu interruptions?** Recorded from operator buttons (the camera cannot hear a call). HuBot's claims come from the engine. Known rule gap: a human Kong from the very next player is not offered, although Taiwanese rules allow it.
5. **How does it know all claims are resolved?** Only from the operator's answers. Silence never counts as a pass.
6. **Can it determine that its own turn started?** Yes logically: phase awaiting_draw with HuBot's seat. The "Next action" card then shows HuBot's part (for example "HuBot draws W01 upper").
7. **Does it still need manual confirmation?** Yes. Every arm motion needs a press and a 3 s countdown (default: one motion per press). The "4 mm balls fitted" box must be ticked after each dashboard start. Claims, hidden cells and DX cells need answers.
8. **Can it complete its turn and advance?** In the synthetic simulation with fake arms, yes. Physically, never.
9. **Separation of logical turn ownership and motion authorization.** The game flow is the only writer of the game record. The arm side (`web_motion.py`) owns motion authorization: an operator press, a countdown, per survey dry run unlocks, the browser heartbeat and STOP. `robot_turn.py` starts an arm only for the tile the game expects, when the camera sees that stack the same way and the rack matches the record.

### Transitions tested with real camera observations

| Transition | Real camera evidence |
|---|---|
| Human discard recorded (awaiting_discard to awaiting_response) | Yes, recorded frames, one real discard |
| No false transition while people's hands move | Yes, 2964 recorded frames |
| Claim answers, Chi, Pong, Kong, Hu | Mock page only. The test plan `TEST_CLAIMS_20261217.md` has not been run |
| HuBot draw and discard recorded through the arm | Never |
| Live hand with real people | Never |

On 17 December at 22:09 and 22:33 "Next action" presses on the real page started nothing. The cause was on the page side (most likely the unticked balls box, which had no message). It is fixed in code (the card moved into "Follow the game", every press now gives a message and is logged in `outputs/integration/web_motion/next_action.jsonl`). The fix needs a dashboard restart and has not been seen on the real page.

---

## 12. Mahjong strategy and discard prediction

| Item | Status | Where |
|---|---|---|
| Taiwanese 16 tile rules | Legal actions from the pinned rules engine (`maijong-engine`, package `engine`, `requirements-maijong.txt`), hands of 16 plus 1 | `src/xlerobot_mahjong/engine_player.py`, `player_table.py` |
| Shanten | Yes | `practice_strategy._shanten`, `_hand_score` |
| Ukeire (useful tiles) | Yes, counted over copies HuBot has not seen | `predictive_discard.rank` |
| Tile efficiency | Ranking by shanten, then ukeire, then tiles already visible on the table (safety, ties only) | `predictive_discard.rank` |
| Visible remaining tile counts | 4 minus copies seen in HuBot's hand, discards and melds | `predictive_discard.unseen` |
| Candidate discard ranking | Yes | `rank`, `decide` |
| Chi, Pong, Kong evaluation | Claim against pass by shanten and useful tiles | `practice_strategy.choose_response`, `engine_player.robot_action` |
| Hu evaluation | Hu first whenever legal | `can_hu` |
| Pass evaluation | Yes, with the reason shown ("keeps more useful tiles without it, 8 against 7") | |
| Flower replacement | A drawn flower is set aside and the tail is drawn. Flowers are in the draw probabilities (upper bound) | |
| Concealed Kong from its own hand | Not proposed (no arm task, the hand would stop) | |
| Hand value (tai) | Not used by the strategy. No scoring found in `practice_strategy`, `predictive_discard` or `engine_player` | |

### Prediction before the draw, decision after the flip

1. **Before the draw** `predict(state)` computes, for every face HuBot could draw, the best discard, and weights each face by the unseen copies. It returns the likely discards and the chance that the hand improves.
2. **After the flip** the face read from the standing tile at F (or named by the operator when the vote splits) goes into the record, and `decide(state)` ranks the 17 tiles again. If the drawn tile is exactly as good as the best, it is preferred, so no hand tile has to move.
3. **Physical choice** `choose_physical` picks which physical copy carries out the decision: the drawn tile if it has the chosen face, else any reachable copy of the same face. Another face is never substituted without the operator's approval.

### Worked example

This is an **offline calculation**, made for this report on 18 December with the project's own engine functions. The hand is the real 16 tile hand recorded at the start of the first physical turn (`grasp_runs/turns.jsonl`, 17 December 19:34). That turn stopped before the drawn tile was read, so the drawn tiles below are hypothetical, and only HuBot's own tiles are treated as seen.

**Original hand (H01 to H16):** 2p 5s 4s 6s 6p 8p 8p 3p 1p 2p 4p 9p 7s 7p 2p 4p. Sorted: 1p 2p 2p 2p 3p 4p 4p 6p 7p 8p 8p 9p 4s 5s 6s 7s.

**Before the draw:** shanten 1, 6 useful tiles. Probability that the next draw improves the hand: 0.05. Predicted discard candidates over all possible draws: 1p (probability 0.27), 4s (0.17), then single tiles of the drawn suit.

| Hypothetical draw | Top candidates (tile, shanten, useful tiles) | Selected action | Physical tile | Arm |
|---|---|---|---|---|
| 3s | 1p (1, 18), 4p (1, 18), 8p (1, 18), 2p (1, 14), 3p (1, 14) | Discard 1p | H09 | Left (inside H07 to H15) |
| 5p | 1p (1, 48), 4p (1, 46), 8p (1, 46), 4s (1, 23), 7s (1, 23) | Discard 1p | H09 | Left |
| 1z (East) | 1z (1, 6), 4s (1, 6), 7s (1, 6), 1p (2, 55), 4p (2, 55) | Discard the drawn 1z | The tile standing at F | Left (push F to DH01) |

Notes:

1. **Legal actions** for each case: discard any of the 17 tiles. No Hu (the hand is not complete) and no Kong (no four of a kind).
2. **Strategically preferred:** the first row of each ranking. For the 3s draw, 1p, 4p and 8p score the same. 1p wins only by the final tie break (tile name), because no visible tile breaks the tie in this empty table.
3. **Physically executable:** for the 1z case, the push from F to DH01 (never run physically). For the 3s and 5p cases, the insert first order applies: the new tile goes into the free cell nearest the discard. In a hand set up in H01 to H16 the free cell is H17, which no arm reaches, so a person stands the new tile there. Then the left arm takes 1p out of H09 to F and pushes it onto DH01. None of this has run physically.
4. **Execution result:** NOT TESTED.

---

## 13. End to end integration evidence

| Milestone | Status | Evidence | Duration | Manual interventions |
|---|---|---|---|---|
| One successful physical wall pickup | Done | `20261215-200830-grasp` (right W02 lower, first after commissioning). Latest `20261217-205858-grasp` | 221.6 s, latest 42.6 s to the grip | Operator "Continue" at each step (first), one "single tile?" answer (latest) |
| One complete physical pick and place | Done (5 times) | `20261216-141706-grasp` first, `20261217-205858-grasp` fastest | 226.7 s, fastest 88.8 s | Same |
| One successful tile flip | Done (website 2 times, CLI once) | `20261217-171354-flip`, `20261217-221153-flip`, CLI 30 Nov `20261130-211834` | 176.0 s, 84.1 s | Tile already at the spot. Operator checks the face |
| One successful hand tile discard | Not done | | | |
| One successful hand insertion | Not done | | | |
| One successful dual arm transfer | Not done | B placement 0 of 2 | | |
| Draw, flip, identify | Not done | | | |
| Draw, flip, discard | Not done | | | |
| Draw, flip, discard, replacement | Not done | | | |
| One complete manually authorized Mahjong turn | Not done | `turns.jsonl`: 2 starts, both "stopped" in DRAW_TILE | 137 s and 87 s until the stop | Operator returned the arm both times |
| One automatically detected and executed turn | Not done | | | |
| Multiple consecutive autonomous turns | Not done | | | |
| Complete physical Mahjong game | Not done | | | |
| Additional: Hu reveal with both arms | Done (3 complete runs) | `20261217-145457-hu-both` (slow, 16 of 16), `20261217-174601-hu-both` (17 pushed, 16 flat), `20261217-222411-hu-both` (16 pushed, 15 flat) | 605.8 s, 171.8 s, 173.3 s | One start press each. The hand was set up by people |

No successful primitive tests have been combined here into a claimed turn.

---

## 14. Safety and recovery

| Item | Status |
|---|---|
| Physical emergency stop | No dedicated hardware emergency stop is documented. The operator keeps the 12 V supply within reach (25 November note). Without power the arms fall |
| Software stop | STOP ARM button on every page and SPACE. Since 17 December 21:00 STOP goes to the motors before the coordinator. A stop holds torque, then the operator chooses release, retry or return |
| Motor watchdog | Streams stop after 100 ms without a tick (3 missed ticks). The motor server releases torque 15 s after its client disconnects. Browser heartbeat 2 s, with up to 2 s grace only while Linux reports memory stalls |
| Joint operating limits | Reviewed ranges per arm in motion.json, checked before torque on and for every goal. Goals may overshoot a range end only within the stopping distance (held at the end) |
| Collision checking | Arm model against the table (jaw tips, links), against tiles seen by depth and the wrist camera, and against the other arm (coordinator, 40 mm to a moving arm's reserved path, 15 mm to a still arm). No check against people |
| Human clearance protocol | 3 s countdown before each motion, "clear the table" prompts. No detection of hands in the workspace |
| Calibration validity checks | Runs refuse when the servo calibration hash or motion.json changed since start. "Next action" blocks the right arm when the median of its last six wrist corrections exceeds 10 mm |
| Stale telemetry detection | Wrist decision frames carry joint and frame timestamps. The twin pairs camera and encoder data within 80 ms. A general stale check for overhead detections used by the turn: UNKNOWN |
| Dual arm workspace reservations | Coordinator path reservations, used physically in the hu runs. It refused a real collision course on 17 December 13:27 (12 mm against a required 15) |
| Motion profile validation | Motor server checks plus typed operator approval. Values above earlier approvals are marked "not tested yet" but allowed (operator decision) |
| Failure recovery | Stops hold and wait. Settle recovery (bounded retries) approved and on, never triggered physically |
| Post action verification | Wrist lineup before every grip and release. Camera check of DH01 after a discard (built, never run). No check of neighbours after a pick |
| Game state recovery after failed manipulation | The record is written only after the camera check, so a failed step leaves no wrong event. A stopped turn is finished by a person (103 times in the game simulation, all records right) |

### Safety critical issues

1. **Memory pressure stops runs.** On 17 December 21:50 the machine ran out of memory, the page's polls stalled and both arms stopped in a real hu run. The dashboard process grows about 4 MB/s (cause unknown). Rule since then: no mocks, test batches or headless browsers while the real dashboard runs, and the browser developer tools stay closed.
2. **Right arm model drift.** If the 17 December afternoon drift (about 2 cm) recurs unnoticed, every clearance and coordinator check for the right arm plans with an arm that stands elsewhere. The 10 mm correction gate catches it after a few runs, not before the first.
3. **Reduced checks by operator decision.** The combined hu run has no dry run lock, and the fast push has no contact check during the push itself (both approved by the operator on 17 December).
4. **No hardware emergency stop and no person detection.** Safety around people relies on the operator, the countdown and STOP.
5. **The right wrist_flex range** was raised to 3092 on 17 December. The planned hand check of the wrist camera cable at that angle and a slow single joint test are not logged.

---

## 15. Current blockers

C = confirmed root cause. H = hypothesis.

| Category | Blocker | Root cause or hypothesis | Supporting evidence | Proposed solution | Estimated time | Dependencies |
|---|---|---|---|---|---|---|
| Hardware | Right arm cannot reach W07 to W31, DH01, F, hand | C: right shoulder_lift range limited by a room wall, finger lean limit | Reach table, 17 Dec | Accept. Person draws W07 to W31 and puts the tile on F | 0 | |
| Hardware | Right shoulder_pan sticks (settle stops) | C: friction, pushes under 10 counts moved it 0 of 11 times | Run 202158 motor log | First real use of the built settle recovery | Inside other tests | Dashboard restart |
| Hardware | Right base may move | H: base clamp moved and was put back | 4.3° fit at 19:34, clean sweep at 20:02 | Check and mark the base clamp, keep the 10 mm gate | 30 min | Operator |
| Calibration | No independent gripper accuracy | C: never measured | Section 3 | Placement test: arm places 5 tiles on printed cells, overhead camera measures | 1 to 2 h | Arm time |
| Calibration | Right wall frames 8 to 10 mm in the 20:02 refit, 2 mm at the next pick | Unknown | Section 3 | Offline log analysis | 1 to 2 h | None (parallel) |
| Perception | Revealed face reading not measured | C: never tested as a turn step | 284 against 61 votes on one flip | Offline evaluation on saved flip frames, then tiles stood at F by hand (no arm) | 2 h | GPU queue |
| Perception | Game following never run live | C: not done | Section 10 | One slow hand with arms parked, filmed by phone | 2 h | Three players |
| Manipulation | Right arm placement at B | 19:34 logged stop: destination lineup ambiguous at B (margin 0.10 mm, need 0.20, best shift +23 mm). The right model was about 21 mm off at that time. H: the drift, or the few printed edges on the marker under B, or both. One run cannot separate them. 20:21: C, pan settle before the pick | Runs 193417, 202158. Accepted open table placements had margins 0.25 to 0.39 | Retest after restart, up to 3 tries | 1 h | Restart, base check |
| Manipulation | Left take from B and left draw to F | Never run | | Dry run then real, up to 3 tries | 1 to 2 h | B placement |
| Manipulation | Push of the flipped tile to DH01 | Never run | | First push asks, one tile | 1 h | Flip at F |
| Manipulation | Hand insert and take out | Never run, narrow hole never rehearsed | Sim 106 of 108 | Dry run then one insert, one take out | 3 to 4 h | Push to DH01 |
| Manipulation | River full after two turns | C: only DH07 and DH14 reachable | River screen | Person moves the third discard | 0 | |
| Manipulation | Flip relocate never completes | C: carry clearance and glare stops | 4 runs | Not needed in a turn (the draw places the tile at F) | 0 | |
| Motion speed | Contact descents 27 % of a pick | C: 20 counts/s safety setting | Run 205858 | Postpone. Needs a physical contact check test | | |
| Motion speed | Left hu push sinks toward the middle | H: servo following changed (cause unknown) | Runs 214825, 222411 | Learned lag factor is built, one real hu run | 15 min | Restart |
| Game logic | Human Kong by the next player not offered | C: rule in `claim_review.window` | Known limit | Operator records it by hand, fix after the demo | | |
| Integration | Many 17 Dec fixes not yet loaded or run | C | Lab notebook "real run owed" | Restart with the current code, test in order | | |
| Integration | Dashboard memory growth | H: unknown | 4 MB/s, 21:50 stop | Restart between sessions, no other load, investigate offline | 2 h | Dashboard off |
| Integration | Code not under version control | C | Section 0 | Push the local folder to a branch before the demo | 1 h | |
| Safety | No hardware emergency stop, no person detection | C | Section 14 | Operator at the power switch, clear zone rule at the demo | 0 | |

### Critical path to the demonstration

```
 Restart dashboard with current code (loads 17 Dec fixes)
        |
        v
 Right W01 -> B  (0 of 2 so far) ----- fails 3x? --> fallback: right W01 -> open table,
        |                                             person moves tile to F
        v                                                   |
 Left B -> F  (never run) <----------------------------------+
        |
        v
 Flip at F (2 of 3) + YOLO read of the standing face (not measured)
        |
        v
 Decide (offline OK)  ->  drawn tile discard: push F -> DH01 (never run)
        |
        v
 FIRST MANUALLY AUTHORIZED TURN  (drawn tile discard branch)
        |
        +------------------------------+
        v                              v
 Repeat 3x, then inside a        Hand tile branch: insert + take out
 recorded hand (robot_turn)      (never run, optional for the demo,
        |                         person does it otherwise)
        v
 Live game following with people + HuBot turns by press
        |
        v
 Hu with both arms (3 complete runs)  ->  DEMO 21 Dec
```

---

## 16. Overall progress assessment

Levels: 0 not implemented, 1 implemented but untested, 2 offline or simulation verified, 3 physically demonstrated, 4 physically reliable across representative tests, 5 integrated and verified in autonomous gameplay. No percentages are given, because no measurable weighting exists.

| Area | Level | Basis |
|---|---|---|
| Camera and robot calibration | 3 | Installed models give 2 to 3 mm median at held out poses and 1 to 4 mm wrist corrections at the wall. Not 4: one unexplained 2 cm drift, no independent gripper measurement |
| Perception | 3 | YOLO, depth fusion and wrist registration used in every physical run. Revealed face reading and live game reading not measured |
| Generalized grasping | 3 | Closed loop wall picks at slots never picked before. Not 4: about 1 in 3 attempts refuses, lower layer only at W02, left arm 1 pick |
| Physical manipulation primitives | 3 for wall pick, place, flip, hu. 1 to 2 for B handoff, discard push, insert, take out, flat move. 0 for claims by arm | Section 4 |
| Motion performance | 3 | 200/600 streaming used in real runs within 49 % of the tracking limit. Pick and place 88.8 s, hu 173 s |
| Dual arm collaboration | 3 for the hu reveal. 2 for the turn handoff | Hu with both arms in parallel physically. B handoff 0 of 2 |
| Unified digital twin | 2 to 3 | Live sessions record real encoder readings of both arms with the camera frames (observation only). The rendered live view itself has no reviewed screenshot, and no independent TCP check exists |
| Mahjong strategy | 2 | Unit tests and synthetic games |
| Game state understanding | 2 | Recorded frames (0 false events in 2964) and synthetic hands. No live hand |
| Automatic turn detection | 2 | Same as above |
| Autonomous gameplay | 2 for the software chain (fake arms, 80 synthetic hands). 0 physically | No physical turn |
| Final demonstration readiness | 2 | Strong parts physically shown, the turn chain is not |

---

## 17. Remaining plan, 18 to 21 December

Every physical step below needs the operator's go for that run. Before any arm session: no mocks, test batches or headless browsers on the machine, browser developer tools closed.

### 18 December afternoon and evening

| Priority | Task | Arm time | Pass criterion |
|---|---|---|---|
| P0 | Restart the dashboard with the current code and `--two-arm-coordinator`. Tick the balls box. Check the right base clamp | none | Page shows "Ready", both arms held |
| P0 | Right arm wall dry run at W01, then W01 to B, up to 3 tries | about 1 h | Tile set down at B, wrist lineup accepted. Watch for `settle_recovered` in events.json |
| P0 | Left arm takes the tile from B to F, then flips it | about 1 h | Tile stands at F facing HuBot |
| P0 | YOLO read of the standing tile, compare with the truth | inside the above | Vote majority right, or the operator question appears |
| P0 | First push of the flipped tile onto DH01 (it asks before touching) | 30 min | Tile flat on DH01, camera check passes |
| P0 | If all of the above work: first manually authorized turn through "Full turn", one motion per press, drawn tile discard branch | 30 min | Turn log outcome "done" |
| P1 | One hu with both arms to check the learned lag (push height near 25 mm) | 15 min | All pushed tiles flat |
| P0 (no arms) | Evening: one slow live hand of game following with the arms parked, filmed by phone | none | Count missed, late and wrong events |

### 19 December

| Priority | Task |
|---|---|
| P0 | Repeat the drawn tile discard turn 3 times. Record time and interventions |
| P0 | Left arm only turn: draw W39 or W40 straight to F, flip, push |
| P0 | One HuBot turn by "Next action" inside a recorded hand (game record link) |
| P1 | Hand insert dry run, then one real insert and one take out at H07 to H15 |
| P1 | Flat move of a discard from DH01 to DH07 |
| P1 | Placement accuracy test for both arms (5 tiles on printed cells, overhead measures) |
| P1 | Run the claim tests in `TEST_CLAIMS_20261217.md` with arms parked |

### 20 December

| Priority | Task |
|---|---|
| P0 | Two full rehearsals of the demo script, timed, with the people who will play |
| P0 | Code freeze at 18:00. Copy the folder and push it to a git branch. No motion.json or calibration change after the freeze |
| P0 | Record a backup video of each demo segment |
| P1 | Fix only what the rehearsals break |

### 21 December

| Priority | Task |
|---|---|
| P0 | Morning: restart, base clamp check, one dry run at W01 and W39, check the correction gate is quiet |
| P0 | One short turn rehearsal, then the demonstration. Hu with both arms as the finale |

### P2, postpone until after the demo

Claims (Chi, Pong, Kong) by arm, flowers by arm, faster contact descents, streaming above 200 counts/s, both arms moving at the same time inside a turn, an independent TCP measurement for the twin, further perception models. (The new left default position, pose E, is already saved and was reached once on the real arm on 18 December. Watch for people near the left corner.)

### Work that can run in parallel without the robot

These touch no motor, no shared configuration and no file that an arm session uses. Large jobs go through the shared GPU queue, and nothing heavy runs while the real dashboard runs.

1. Offline evaluation of revealed face reading on the saved flip frames and videos (`20261217-171354-flip`, `20261217-221153-flip`), and a decision rule for split votes.
2. Read only analysis of the right arm's 8 to 10 mm wall frames against the 2 mm pick correction.
3. The demo script, the helper's instruction sheet and the fallback cards.
4. Editing the physical evidence videos for the presentation.
5. Pushing the local code to a git branch (copy only, no edits).
6. Investigation of the dashboard memory growth on recorded replays, only while the real dashboard is off.

One owner per file during these days: `grasp_tile.py`, `web_turn.py`, `web_motion.py` and the page are edited by one session only, and only after the arm session ends.

### Fallback demonstration

If the B handoff or the discard push does not work by 20 December:

1. **Live game following.** Three people and HuBot's seat. The camera records draws and discards, popups and voice announce calls, "HuBot's thinking" shows the engine's reasoning for every decision.
2. **HuBot's turn with arms, one press per motion.** The right arm draws W01 to W06 to an open table spot (shown 5 times). A helper moves the tile to F. The left arm flips it (shown 2 of 3). YOLO reads it, the engine decides, and the page speaks the move. A helper performs the discard and the insertion from the spoken instructions.
3. **Finale: hu with both arms** (3 complete runs, 172 to 173 s).

Manual operations that remain in the fallback: every draw from W07 to W31, the move from the open spot to F, the discard and insertion, all claims and flowers, DX attribution, hidden cell confirmation, and the go press for every arm motion. Both arms still do real work: the right draws and pushes, the left flips and pushes.

---

## 18. The three most important next actions

1. **Get the drawn tile discard turn working physically** after a restart with the current code: right arm W01 to B, left arm B to F, flip, read, push onto DH01. This is the first incomplete step and the core of the demo.
2. **Follow one slow live hand with real people** (arms parked, phone video). It tells us whether the game record can be trusted at the demo, and it needs no arm time.
3. **Rehearse the demo script and the fallback twice and freeze the code by 20 December evening**, with a git copy and backup videos.

---

## Appendix: evidence index

| What | Path |
|---|---|
| All run logs and pictures | `/mnt/hdd/mahjongbot/grasp_runs/<run>/` |
| Turn attempts | `/mnt/hdd/mahjongbot/grasp_runs/turns.jsonl` |
| Fastest pick and place | `grasp_runs/20261217-205858-grasp` |
| First turn, stop above B | `grasp_runs/20261217-193417-grasp` |
| Second turn, settle stop | `grasp_runs/20261217-202158-grasp` |
| Website flips that stood the tile | `grasp_runs/20261217-171354-flip`, `20261217-221153-flip` |
| Complete hu with both arms | `grasp_runs/20261217-145457-hu-both`, `174601-hu-both`, `222411-hu-both` |
| Left default pose E, first real moves (18 Dec) | `grasp_runs/20261218-114528-default-left`, `114544-default-right`, `114631-default-left`, `114649-default-right`. Pose file `outputs/integration/web_motion/default_pose.json`, offline view check `outputs/integration/web_motion/default_view_check_20261218/` |
| Calibration reports | `outputs/calibration/left/fit_20261216-132738-dry/report.json`, `outputs/calibration/right/fit_20261217-200223/report.json` |
| Motion profiles and baseline | `outputs/integration/web_motion/motion_profiles/` |
| Refused presses | `outputs/integration/web_motion/refusals.jsonl` |
| Lab notebook | `HUBOT_REAL_WORLD_PROGRESS.md` |
| Lists of untested features and claim tests | `UNTESTED_FEATURES_20261217.md`, `TEST_CLAIMS_20261217.md` |
| Manipulation readiness audit | `MAHJONG_MANIPULATION_READINESS.md` |
| Dual arm design and entry tests | `MAHJONG_DUAL_ARM_ARCHITECTURE.md` (section 6.4) |
| Tile detector results | `projects/vision/weights/README.md` |
| Twin guide | `docs/hubot-twin.md` |
