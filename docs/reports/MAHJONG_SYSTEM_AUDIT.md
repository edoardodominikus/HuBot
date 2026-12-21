# HuBot Mahjong system audit

Audit date: 2026-12-12. Final demo: 2026-12-21 (9 days away), per `ppt/progress_report_build/build.py` (slide "07 · NEXT") and `projects/vision/HANDOFF.md`.

This audit changed no source code and moved no robot. It used only offline checks: the full test suite (132 tests, 0 failures) and one offline detector pass over saved frames. The detector pass used a new inference job, `jobs/yolo_frames.sh`, run as queue job 194. Every claim below cites a file, a run folder or a log. Where the only source is a team member's verbal confirmation, the claim is marked **(operator report)**.

Evidence locations used throughout:

1. Real arm runs: `/mnt/hdd/mahjongbot/grasp_runs/<run>/events.json` and the frames beside it. In air servo tests: `/mnt/hdd/mahjongbot/stream_tests/`.
2. Hardware workspace (maps to `hardware/` in the repository): `/mnt/linux-data/edoardo/Projects/S0101-ARM/so101_workspace`.
3. Simulation outputs: `outputs/` in this folder.

Follow up files written the same day: `MAHJONG_TURN_CONTROL_AUDIT.md`, `MAHJONG_EXECUTION_STATE_MACHINE.md` and `MAHJONG_DASHBOARD_DESIGN.md` (turn management, motion authorization, dashboard), and `MAHJONG_DUAL_ARM_AUDIT.md`, `MAHJONG_DUAL_ARM_ARCHITECTURE.md` and `MAHJONG_DUAL_ARM_ROADMAP.md` (both arms). Where they revise a statement here, the statement is marked.

**Requirement correction, 2026-12-12.** The team has made dual arm collaboration mandatory for the 12/21 demo, because the proposal commits to it (slides 1, 2, 8 and 12). The recommended demo is now **Option A2**: Option A with the right arm acquiring each drawn tile from a draw slot and passing it to the left arm through a table buffer, and both arms sharing the Hu reveal. Arm time becomes the binding constraint (about 77 arm hours of P0 work against about 56 available, see `MAHJONG_DUAL_ARM_ROADMAP.md` section 3). Statements below that this changes are marked.

## 1. Executive summary

1. **Highest verified milestone: M0 (offline perception), with caveats.** The detector `hubot_with_real2.pt` classified 200 of 206 tiles correctly on 12 held out real overhead photos (`projects/vision/weights/README.md`, Results). No live camera accuracy has been measured, so M1 is not verified.
2. **Real manipulation stops at one loose tile.** On the real left arm the team has picked a tile (2026-11-19), stood a tile up facing the robot (2026-11-23 and 11-25) and flipped a tile by hanging it (2026-11-30). None of these has been repeated often enough to give a success rate. No real arm has drawn from a wall, discarded from a hand row, inserted into a hand row or pushed a hand down. **No real arm motion has run since 2026-11-30 22:05.**
3. **Game logic is the strongest part, but only offline.** There is a replayable event tracker with Chi, Pong, Kong and Hu (`src/xlerobot_mahjong/game_state.py`) and a shanten based strategy (`src/xlerobot_mahjong/practice_strategy.py`). Both are well tested. Nothing connects them to a real camera or a real arm.
4. **Simulation is far ahead of hardware.** Full rounds through Hu pass in MuJoCo (`demos/left_arm_round.py`, `demos/contact_claim_round.py`). But the simulator supplies the tile identities and scripts the opponents. These results show that motions are feasible, not that the system works.
5. **The overhead camera can already read the robot's flipped draw, but only one real example exists.** The D435i sits on the robot side, aimed across the table (`docs/lack-setup.md` line 13), so a tile standing toward the robot faces it. This audit ran the detector offline on the saved 30 Nov frames (job 194). In run `20261130-211834` it read the tile `6m` while it hung in the gripper (0.86) and after it stood (0.93 and 0.94). In runs 214200 and 220537 the arm blocked the view and nothing was read. The wrist camera gave only false `5z` boxes on the white gripper fingers (0.42 to 0.50). The open work is to measure this read over all 42 faces, with both arms parked out of view (section 3B).
6. **A full hand with three humans by 12/21 is not credible.** A robot turn is estimated at 5 to 6 minutes at the approved servo speed (8 to 12 minutes with both arms, see section 7), and a hand needs about 16 robot turns (section 7). We recommend **Option A**: one real robot turn (flip, read, decide, discard, verify) repeated a few times, then a Hu reveal, with a helper confirming events through the existing console. This matches the team's own fallback in the progress report ("one full real turn plus Hu push down"). **Revised 2026-12-12 (dual arm now mandatory):** Option A2, with both arms in every robot turn (section 10).

## 2. Actual current progress

### 2.1 What was proposed and what was promised for 12/21

The proposal (`ppt/HuBot 胡寶 — Robotics Final Proposal (Team 7).pptx`, slide 10, "MVP must work on 12/21") commits to:

1. Recognizing all tile faces in real time and locating the hand, the drawn tile and the discards.
2. Checking for Hu on every draw and discard, and picking the discard with a strategy.
3. Getting the chosen discard out of the hand, verifying it, and pushing the hand down on Hu.

A human helper hands each drawn tile to the robot (proposal slide 9). Pong and Kong decisions are optional (P1).

The 12/6 progress report changed the method from pushing to grasp, flip and place, using 4 mm balls on the fingertips. Its plan was "Connect" (12/7 to 12/12), then "Measure" (12/13 to 12/17), then "Rehearse" (12/18 to 12/20). **The Connect phase has not happened.** Since 12/7 the work has been simulation (round sims, reach scans) and a design proposal (`docs/dual-arm-orchestrator.md`, status "Nothing here is built yet").

### 2.2 Real arm run history

Counted from every `grasp_runs/*/events.json` that sent at least one motion command. A run is counted as "normal end" when its final status is a planned return home. Otherwise it is counted as "stopped".

| Date | Runs with motion | Normal end | Stopped | Notable result |
| --- | --- | --- | --- | --- |
| 2026-11-19 | 6 | 2 | 4 | First real pick and place, run `20261119-194632-grasp` (STATUS.md row "First real tile pick") |
| 2026-11-20 | 11 | 0 | 11 | Stand up development. Stops on tracking, the tipping angle and operator Enter |
| 2026-11-23 | 11 | 7 | 4 | Relocate and stand up. First tile stood in `20261123-193402` **(operator report)** |
| 2026-11-25 | 7 | 2 | 5 | Streaming trajectories. `20261125-210806` has the only logged outcome field: `completed` |
| 2026-11-30 | 13 | 6 | 7 | Arc and hang flips with the 4 mm balls |
| **Total** | **48** | **17** | **31** | Many stops were deliberate operator stops during development |

Two limits on this table:

1. `events.json` has no success field in 46 of 48 runs. "Normal end" means the arm returned home. It does not mean the tile ended where intended. For example, `20261123-185643` ends normally but the stand up failed (the tile was dragged on the table) **(operator report)**.
2. For the flips, only `20261130-211834` is recorded as a successful hang flip **(operator report)**. Its end frames show a standing tile from the overhead camera. The end frames of `20261130-214200` and `20261130-220537` are ambiguous, because the arm blocks the overhead view. They are not counted as successes here.

### 2.3 Stale documents

`so101_workspace/diagnostics/STATUS.md` (last full update 2026-11-13, one appended section on 11-30) and `so101_workspace/HANDOFF.md` (2026-11-17) both say real motion is paused and the gripper is untested. The run folders above show weeks of real motion after those dates. Treat both files as historical until they are updated. This audit does not cite them for current state.

## 3. Subsystem readiness matrix

Status values follow the brief. "VERIFIED IN SIMULATION (oracle)" means the simulator supplied the tile identities or opponent actions.

### A. Hardware and physical environment

| Component | Status | Evidence |
| --- | --- | --- |
| Left SO-101 arm, six joints | VERIFIED ON REAL HARDWARE | STATUS.md 2026-11-19 rows: every joint nudged and returned. 48 real runs listed above |
| Left gripper with 4 mm balls | VERIFIED ON REAL HARDWARE (few trials) | Pinch contact at raw 2268 to 2271 in all six 30 Nov flip runs (`pinch` events). Reference grip saved in `outputs/flip_tile/reference_grip_20261130/` |
| Right SO-101 arm | PARTIALLY IMPLEMENTED | Calibrated, all single joints tested, in air streaming only (`stream_tests/*-air-right*`). It has never touched a tile. In sim, within its approved limits, it reaches only hu slots 10 to 12 (`docs/dual-arm-orchestrator.md`, "Who does what") |
| Overhead D435i (RGB only) | VERIFIED ON REAL HARDWARE | 1280 × 720 RGB, intrinsics in `outputs/lack_d435i/stand_trial_20261120/marker_pose.json`. Depth is unused: no `pyrealsense2` anywhere. The proposal planned depth |
| Wrist cameras (two Sonix, 640 × 480) | VERIFIED ON REAL HARDWARE | Intrinsics RMS 0.40 px (left) and 0.47 px (right), `configs/wrist_camera*.json`. Both report the same serial, so only the USB port tells them apart (`configs/stand_setup.json`) |
| Table: IKEA LACK, 55 × 55 cm | VERIFIED ON REAL HARDWARE | `docs/lack-setup.md`. Small for four seats, so racks and walls are compressed (`configs/lack_taiwanese.yaml`) |
| Tile size 30 × 22 × 14 mm, white face, green back | VERIFIED ON REAL HARDWARE | `scripts/detect_tile.py` line 30 (measured 2026-11-20). Weight not recorded |
| Hand rack and wall on the real table | NOT STARTED | No real rack or wall layout appears in any run folder. All rack work is in sim |
| Servo speed | VERIFIED ON REAL HARDWARE at 100 counts/s | 150 counts/s was not repeatable (`stream_tests/20261125-201706-air` vs `-202146-air`). Sim timing assumes 200 counts/s |
| Communication | VERIFIED ON REAL HARDWARE | JSON lines arm server, 50 Hz streaming with p99 tick 1.9 ms (`diagnostics/stream-timing-20261125T092154Z.json`). Two first read timeouts on 11-25 (`20261125-175150`, `20261125-210414`). A retry was added after them |
| Emergency stop | PARTIALLY IMPLEMENTED | Software SPACE stop holds the arm (`tests/test_grasp_flow.py::test_stop_holds_until_the_operator_presses_r`). The power switch is within reach by procedure. There is no hardware emergency stop. On a crashed client the server holds for 15 s and then releases torque (`docs/dual-arm-orchestrator.md`, "Stops and failures") |
| Collision avoidance | PARTIALLY IMPLEMENTED | Per arm model checks (clearance of tip and links, carry clearance). Arm to arm only in teleop (`scripts/vr_teleop.py`, 80 mm gap) and in sim |
| Thermal limits | VERIFIED ON REAL HARDWARE | Elbow reached 45 °C after an 18 min stretched hold (STATUS.md). The scripts cap holds at 2 min and 55 °C |

**Hardware versus software limits.** The binding hardware limits are:

1. A five joint wrist, which makes a handover between the arms impossible (IK check 2026-11-27, `docs/dual-arm-orchestrator.md`).
2. The right arm's wall limited calibration (shoulder_lift 921 to 2346).
3. A real servo speed near 100 counts/s.

Everything else on the critical path is software that has not been written yet.

### B. Tile perception

| Capability | Status | Evidence |
| --- | --- | --- |
| 42-class detector (34 faces plus 8 flowers) | VERIFIED ON REAL HARDWARE (offline images) | `projects/vision/weights/README.md`. Overhead held out frames, conf 0.4, imgsz 960: s001 val 354/356 correct, s002 val 240/246, s002 test 200/206 (5 wrong class, 1 missed, 1 extra) |
| Live overhead detection | IMPLEMENTED BUT UNTESTED (accuracy) | `scripts/yolo_live.py` runs. Six sessions exist in `outputs/yolo_live/`, and only one (`20261203-173744`) saved frames. None has ground truth. `scripts/yolo_eval.py` (a capture protocol with known layouts) has never been run: `outputs/yolo_eval/` does not exist |
| Reading the robot's own drawn tile | DEMONSTRATED ON REAL HARDWARE once, offline, not measured | Audit job 194 (`outputs/audit_yolo_frames/detections.json`, 42 saved 30 Nov frames). Overhead D435i: `6m` read on the hanging tile (0.86) and the standing tile (0.93, 0.94) in run 211834, and on a flat face up tile in run 203635 (0.92 to 0.96). Nothing read in 214200 and 220537, where the arm blocked the view. Wrist camera: no read of a standing tile, and false `5z` boxes on the white gripper fingers (0.42 to 0.50) |
| Hand recognition, upright tiles | VERIFIED IN SIMULATION only | `read_hand_face` in the sim upright demo. Nothing on real hardware |
| Opponent discards and exposed melds | VERIFIED IN SIMULATION (oracle opponents) | `demos/upright_claim_flow.py`, `src/xlerobot_mahjong/claim_observation.py`. Real recorded video mode exists (`demos/game_state.py --observe-video`), but no real clip has been processed |
| Face up, face down, upright, stacked | PARTIALLY IMPLEMENTED | The detector labels faces only. Classical detectors handle a single loose tile (`scripts/detect_tile.py`, `real_arm_model.detect_tile_edges_wrist`) |
| Grasp pose (position and yaw) | VERIFIED ON REAL HARDWARE (single loose tile) | Overhead: about 4 mm along the camera direction and 1 mm across on one frame (`scripts/detect_tile.py` line 257). Wrist edges detector: single frame yaw noise about ±9°, so `measure_wrist` takes the median of 5 frames. The 5 reads in run `20261123-185643` spread 0.9° |
| Latency | VERIFIED IN SIMULATION | The upstream YOLO11s ran at 4.09 ms per 640 px frame on an RTX 3090 (`docs/yolo-testing.md`, job 34). The HuBot model at 1280 px has not been timed |
| Tracking across frames | PARTIALLY IMPLEMENTED | The claim observer requires three stable observations. There is no per tile track |

Known detector failure modes (model card): sideways `5s` and `9s` read as `7s`, `2z` as `3z` or `6z`, `1z` as `4z`. The calibration marker can be read as `6s` (0.5 to 0.7). Job 194 adds a new one: the white gripper fingers can be read as `5z`.

The simulated metrics are optimistic. `outputs/hubot_yolo_sim/metrics.json` shows class aware precision and recall of 0.98 at conf 0.4 on 170 rendered tiles. But the renders use the same scanned faces that the model was trained on.

**Verdict.** The overhead camera is the right sensor for both jobs. It can verify where a discard landed, and it can read the robot's own standing draw, because it sits on the robot's side. The draw read rests on one real example, so it must be measured over all faces before the demo depends on it. If it holds, the same view may also read the opening hand in the rack, so the helper would not need to type it. The wrist camera is the fallback, and it needs the gripper fingers masked.

### C. Calibration and coordinate transforms

| Link | Status | Evidence |
| --- | --- | --- |
| Wrist intrinsics | VERIFIED ON REAL HARDWARE | 25 views, RMS 0.40 px (`configs/wrist_camera.json`) |
| Overhead intrinsics | VERIFIED ON REAL HARDWARE | Factory intrinsics in `marker_pose.json` |
| Overhead to table (ArUco) | VERIFIED ON REAL HARDWARE | `outputs/lack_d435i/stand_trial_20261120/marker_pose.json`. Measured overhead to arm correction (+26.0, −1.3) mm (`configs/stand_setup.json` note) |
| Arm joint map (FK/IK) | VERIFIED ON REAL HARDWARE, coarse | Held out camera position RMS 15.7 mm on the left arm and 17.6 mm on the right (`configs/real_joint_map*.yaml`, `fit:`). Observed jaw error 10 to 15 mm (STATUS.md 2026-11-19) |
| Fine alignment | VERIFIED ON REAL HARDWARE | Wrist camera servoing to 0.6 to 3.7 mm before grasp (STATUS.md, grasp rows) |
| Base height offset | VERIFIED ON REAL HARDWARE | Zero. A 15.3 mm estimate was wrong (`configs/real_arm_corrections.yaml` comments) |
| Hand eye calibration | NOT STARTED (and not needed) | See verdict |

**Verdict.** The camera to table to arm chain is good to about 1 to 2 cm. Grasps succeed because the wrist camera closes the last centimetre. **Keep this design.** Spending demo time on a finer hand eye calibration would not unblock anything. The one exception is placing into a hand row slot, where the 22 mm tile pitch leaves little margin. That needs a wrist view of the target slot, or a measured rack pose (roadmap T05).

### D. Game state

| Item | Status | Evidence |
| --- | --- | --- |
| Robot hand, discards, melds, turn and phase | VERIFIED IN SIMULATION, unit tested | `game_state.py` `GameSnapshot`. 20+ tests in `tests/test_game_state.py` |
| Event history, replay, idempotent retries | VERIFIED IN SIMULATION, unit tested | `GameStateTracker.apply_event` and `replay`. Conflicting IDs are rejected |
| Illegal counts | IMPLEMENTED and tested | More than 4 visible copies is rejected (`test_visible_inventory_cannot_contain_five_copies`) |
| Hidden information | Correct by construction | Human draws must have an unknown face (`_advance`, "Human draws must have an unknown face") |
| Flowers | NOT STARTED in the tracker | `_require_face` accepts only `[1-9][mps]` or `[1-7]z`. A real 144-tile set draws 8 flowers |
| Wall count, dead wall, exhaustion | NOT STARTED in the tracker | Only the offline mAIjong replay (`demos/random_hand.py`) knows them |
| Scoring (台數) | NOT STARTED in the tracker | Only inside the pinned mAIjong engine (`requirements-maijong.txt`) |
| Concealed and added Kong | NOT STARTED in the live tracker | `docs/mahjong-system.md`, verification table |
| Observations to state updates | PARTIALLY IMPLEMENTED | Updates come from typed console confirmations or from sim checks (`demos/game_state.py`, `demos/playing_turn.py --auto`). Failed placements do not update the state (`tests/test_automatic_turn.py::test_failed_placement_leaves_discard_unconfirmed`) |

### E. Rules and strategy

The rules and the strategy are already separate. The tracker (`game_state.py`) enforces turn order and claim legality. The strategy (`practice_strategy.py`) ranks options. The pinned mAIjong engine is a third, fuller rules engine, used only in the offline replay.

| Feature | Status | Evidence |
| --- | --- | --- |
| Hu check (5 melds and a pair, 17 tiles) | VERIFIED IN SIMULATION, tested | `can_hu`, `_shanten` |
| Shanten (向聽數) | VERIFIED IN SIMULATION, tested | `_shanten`, standard form only |
| Useful tiles (有效牌) counted from public information | VERIFIED IN SIMULATION, tested | `rank_discards`: unseen copies = 4 minus the hand, discards and melds |
| Chi, Pong and Kong choice | VERIFIED IN SIMULATION, tested | `choose_response`, `_replacement_score` |
| Claim priority | Delegated | Handled by mAIjong in the replay. The live tracker relies on the confirmed winner |
| Six block (六搭) heuristics, hand value, defense (防守), push or fold | NOT STARTED | No danger or value model (`docs/mahjong-system.md`: "no opponent hand model, discard danger score") |

**Recommendation.** Keep the shanten plus useful tiles heuristic for the demo. It plays sensible discards and is already tested. Search, Monte Carlo, RL or an LLM would add risk without making the physical demo work. Defense is P3.

### F. Manipulation primitives on the real left arm

| Primitive | Status | Evidence | Approach |
| --- | --- | --- | --- |
| Safe observation and rest poses | VERIFIED ON REAL HARDWARE | `travel()` and direct routes, model checks. Every normal end returns to rest | Scripted |
| Locate a loose tile | VERIFIED ON REAL HARDWARE | Overhead classical detector, then a wrist remeasure | Classical vision |
| Approach, align, grasp, lift | VERIFIED ON REAL HARDWARE, about 10 successes, rate unmeasured | `grasp_tile.py`, `stand_tile.py`. Contact rule of 2 joints over 20 counts | Visual servoing, then scripted |
| Flip to stand facing the robot (hang) | VERIFIED ON REAL HARDWARE, 1 recorded success | Run `20261130-211834` **(operator report)**. The automatic `--loop 20` collection exists (`scripts/flip_tile.py`) but has never run on the real arm | Scripted, planned in sim |
| Transport, place, release | VERIFIED ON REAL HARDWARE for a loose tile | Relocate then place: `20261123-193402`, `20261125-210806` | Scripted with streaming |
| Verify the result with a camera | PARTIALLY IMPLEMENTED | Wrist and overhead frames are saved, but the operator judges the result ("Look at the tile: standing, face toward the robot? Press c") | Needs an automatic check |
| Draw from a wall | VERIFIED IN SIMULATION only | `left_arm_round.py`. In sim, a scripted human slides the wall end into reach | Scripted |
| Insert into the hand row (slot 17) | VERIFIED IN SIMULATION only | `left_arm_round.py --auto-turn` | Scripted plus wrist check |
| Select and discard from the hand row | VERIFIED IN SIMULATION only | Slots 9, 15 and 16 shown in sim. Slot 15 needs a regrip (`docs/mahjong-system.md`) | Scripted plus wrist check |
| Claim a discard, arrange melds | VERIFIED IN SIMULATION only | `demos/contact_claim_round.py` (robot Pong) | Scripted |
| Hu reveal (push 17 tiles face up) | VERIFIED IN SIMULATION only, marginal | With the left arm alone, slot 2 failed in 3 of 6 sim runs (`docs/dual-arm-orchestrator.md`) | Scripted |

Timing on the real arm: the fastest stand up run took 142.6 s from the first to the last logged event at 100 counts/s, with torque on for 139.5 s (`20261123-214531`, computed from its `events.json`). That its tile stood is an **(operator report)**. In sim at 200 counts/s, a turn takes about 3 min (progress report, `ppt/progress_report_build/build.py`: "about 3 min in sim now"). The hu push with one arm takes about 138 s (`docs/dual-arm-orchestrator.md`, "Who does what").

**Approach.** Scripted motions with wrist camera alignment are the right tool for every demo action. Imitation learning has one recorded episode (`/mnt/hdd/mahjongbot/datasets/stand_tile_check`). It is not a credible path in 9 days.

### G. Closed loop and recovery

| Mechanism | Status | Evidence |
| --- | --- | --- |
| State updated only after verification | IMPLEMENTED in sim and console | `tests/test_automatic_turn.py`, `test_console_keeps_suggestions_and_failed_pushes_out_of_history` |
| Failed grasp (miss) detection | VERIFIED ON REAL HARDWARE | Closing on air is detected and the arm goes home (`test_missed_grasp_returns_home`). A live miss occurred in run `20261123-192211` |
| False contact retry | VERIFIED ON REAL HARDWARE | `descend()` retries 3 times, then halts (`FalseContactTest`) |
| Tracking or limit stop holds the arm | VERIFIED ON REAL HARDWARE | Many STOPPED runs end in a safe hold, then release |
| Dropped tile, wrong placement, wrong read | NOT STARTED | The operator decides by eye |
| Unexpected human interference | NOT STARTED | |
| Communication failure | PARTIALLY IMPLEMENTED | Bus read retry (3 attempts) and a server watchdog |

**Today the real system is open loop at the game level.** Each skill closes the loop on its own motion (servoing, contact), but no camera result feeds back into a game decision.

### H. Integration

| Item | Status | Evidence |
| --- | --- | --- |
| Central game controller for the real rig | NOT STARTED | `docs/dual-arm-orchestrator.md` is a proposal. Each real skill is a standalone program with its own window and keyboard gates |
| State machine | VERIFIED IN SIMULATION | Tracker phases plus the sim round runners |
| Hardware abstraction | PARTIALLY IMPLEMENTED | `ArmClient` to `arm_server.py` (left only, `--arm` exists server side) |
| Logging and replay | IMPLEMENTED | Per run `events.json`, game event JSONL replay, episode recorder |
| Manual override | IMPLEMENTED | Keyboard gates, SPACE stop, the console for typed events |
| Automated integration tests | VERIFIED IN SIMULATION | 132 tests with fake arm clients and MuJoCo (`outputs/tests.xml`, 2026-12-12). The YOLO integration test is skipped in the default venv because it has no torch |

Duplicated or overgrown parts:

1. Three tile detectors: classical overhead, classical wrist and YOLO. The classical ones should stay for grasp pose, and YOLO should be used for identity.
2. Two rules engines: the tracker and mAIjong. That is fine as long as the live demo uses only the tracker.
3. A dual arm orchestrator designed before a single arm turn exists. It should be deferred. **Revised 2026-12-12 (dual arm now mandatory):** no longer deferred. A small sequential coordinator (one motion token, a buffer barrier, a fixed role table) is P0, built into T07. The general orchestrator in `docs/dual-arm-orchestrator.md` stays after the demo.

## 4. Existing architecture

Solid lines are working code. Dashed lines are links that do not exist yet. "real" marks code verified on hardware.

```mermaid
flowchart LR
  subgraph REAL["Real rig"]
    OH["D435i overhead RGB"]
    WR["Left wrist camera"]
    ARM["Left SO-101"]
    RARM["Right SO-101 (in-air tests only)"]
  end
  subgraph SKILLS["Standalone skill programs (real)"]
    GT["grasp_tile.py"]
    ST["stand_tile.py (relocate, stand)"]
    FT["flip_tile.py (hang flip)"]
  end
  DT["detect_tile.py classical overhead"] --> GT & ST & FT
  OH --> DT
  WR --> RAM["real_arm_model.py wrist align"] --> GT & ST & FT
  GT & ST & FT --> AC["ArmClient"] --> SRV["arm_server.py (so101_workspace)"] --> ARM
  OH --> YL["yolo_live.py / yolo_eval.py (camera only)"]
  YL -.->|"not built"| TR
  subgraph GAME["Game logic (offline, tested)"]
    CON["demos/game_state.py console (typed events)"] --> TR["GameStateTracker"]
    TR --> STR["practice_strategy"]
    CO["claim_observation (sim, recorded video)"] --> CON
  end
  STR -.->|"not built"| GT
  subgraph SIM["MuJoCo twin"]
    SR["left_arm_round / contact_claim_round (oracle tile IDs)"]
  end
  TR --> SR
  STR --> SR
  MJ["mAIjong engine (offline replay)"] --> RH["random_hand.py"]
```

## 5. Proposed target architecture for the 12/21 demo

This is deliberately small: one arm, one process and one operator. The new parts are marked NEW.

**Revised 2026-12-12 (dual arm now mandatory):** the same process now owns both arms' servers, with one motion token. The updated diagram is in `MAHJONG_TURN_CONTROL_AUDIT.md` section 7.2 and `MAHJONG_DUAL_ARM_ARCHITECTURE.md` section 2.2.

```mermaid
flowchart TD
  OH["D435i overhead"] --> PER["Perception: YOLO on discard zone (exists)"]
  OH --> READ["NEW: read the standing draw (arm parked)"]
  WR["Left wrist camera (fallback)"] -.-> READ
  HELP["Helper console: draw / pass / claim / hu (exists)"] --> TC
  READ --> TC
  PER --> VER["NEW: verify discard landed (zone + face)"]
  subgraph TC["NEW: turn_controller.py (one process, state machine)"]
    S1["await draw"] --> S2["flip + read"] --> S3["decide (practice_strategy)"] --> S4["insert / discard"] --> S5["verify"] --> S6["confirm event to tracker"]
  end
  TC --> TRK["GameStateTracker (exists)"]
  TC --> SK["NEW: skill functions split from grasp/stand/flip scripts"]
  SK --> AC["ArmClient"] --> SRV["arm_server.py left"] --> ARM["Left SO-101"]
  VER --> S5
  STOP["SPACE stop, power switch"] --> SRV
```

Rules for the controller:

1. No game event is confirmed until the verification step passes, or until the helper confirms it.
2. Any failed check pauses and asks the operator. It never retries silently more than once.
3. ~~The right arm stays parked and powered off.~~ **Revised 2026-12-12 (dual arm now mandatory):** the right arm works in every robot turn (draw slot to buffer, and its share of the Hu reveal). One arm moves at a time. The idle arm holds its park pose, checked with `positions` on its own server before each task of the other arm (`MAHJONG_DUAL_ARM_AUDIT.md` section 10).

## 6. Highest verified demonstration milestone

| Milestone | Readiness | Evidence | Missing | Effort to close |
| --- | --- | --- | --- | --- |
| M0 Offline perception | **VERIFIED, with caveats** | 200/206 on 12 held out real overhead frames (model card) | Only 2 sessions and one view. Labels were drafted by older models. The progress slides say "346 of 356". That matches the earlier scoring of `hubot_with_real` in the vision README (1 missed and about 9 wrong classes on the same 356 tiles), not the newer model card table | Done for overhead |
| M1 Real time perception | IMPLEMENTED BUT UNTESTED | `yolo_live.py` runs, but no ground truth | One `yolo_eval.py` session (15 scenes) | 3 h |
| M2 Single tile manipulation | DEMONSTRATED, reliability unmeasured | Pick 11-19, stand ups 11-23 and 11-25, hang flip 11-30 | 20 logged trials with a success field | 4 to 6 h of arm time |
| M3 Hand manipulation | NOT STARTED (real), VERIFIED IN SIMULATION | Sim slots 9, 15, 16 | Real rack, discard skill, slot reach | 15 to 20 h |
| M4 Decide and execute | NOT STARTED (real) | Strategy tested offline | M3 plus the hand read (or a typed hand) | 8 h after M3 |
| M5 Complete autonomous turn | NOT STARTED (real) | Sim `playing_turn --auto`, `left_arm_round --auto-turn` | Drawn tile read, insert skill, controller | 15 h after M4 |
| M6 Multi turn | NOT STARTED | | Turn time, thermal, reliability | |
| M7 Full legal play | VERIFIED IN SIMULATION (oracle) | Claims round, tracker tests | Real claims, flowers, wall | |
| M8 Full real round | NOT STARTED | | Everything above | Not reachable by 12/21 |
| M9 Robust play | NOT STARTED | | | |

**Highest verified: M0.** M2 has been shown but not measured.

## 7. Major bottlenecks

1. **Reading the drawn tile (perception, P0).** One real overhead read exists (run 211834). Accuracy over all 42 faces at the flip spot, and in the rack, is unmeasured. The arm must park out of the camera's view for the read. Fallbacks: the wrist camera with the fingers masked, or the helper types the draw (proposal slide 9 already allows a helper for draws).
2. **Hand row skills on the real arm (manipulation, P0).** No real rack exists. In the sim row the tiles sit 1 mm apart (`configs/lack_taiwanese.yaml`, `tile_gap_m: 0.001`) and are gripped near the top (`hand_grasp`, height 25 mm). So the jaws close across the 14 mm thickness, not the 22 mm width. The real code has a grip floor only for the width and the length (`tile_grip_floor` in `scripts/flip_tile.py`), so this grip is new on hardware. With 10 to 15 mm open loop error, every slot action also needs a wrist check.
3. **Turn time.** At the approved 100 counts/s, a robot turn is about 2 × the 3 min sim bound, so 5 to 6 min. A Taiwanese hand has about 63 live draws after the deal and the 16-tile dead wall (144 − 65 − 16), so about 16 robot turns. That is 80 to 100 min of robot motion alone. **Revised 2026-12-12 (dual arm now mandatory):** with the right arm's pick and the left arm's fetch from the buffer, a robot turn is estimated at 8 to 9 minutes if the right arm's speed review is approved, and 11 to 12 minutes if it stays at 20 counts/s (`MAHJONG_DUAL_ARM_ROADMAP.md` section 3).
4. **Compounding reliability.** If each of 6 steps in a turn succeeds 95% of the time, a turn succeeds 0.95^6 = 74% of the time. Sixteen turns without help succeed 0.74^16, under 1%. A full unassisted hand is not a 9-day target.
5. **Arm time is the scarce resource.** One rig, one operator, and an elbow that heats up when held stretched out. All real arm tasks are serial.
6. **Flowers.** The tracker rejects them. Either remove the 8 flowers from the demo set, or have the helper handle them.

## 8. Roadmap

The full dependency aware roadmap, with its checklist, is in `MAHJONG_DEMO_ROADMAP.md`. Summary of the critical path:

T01 preflight → T03 rack layout and reach → T05 discard skill → T06 insert skill → T07 turn controller → T10 rehearsal.

T04 (drawn tile read) and T08 (discard verification by overhead YOLO) run in parallel with the arm work, because they need cameras but not arm time. T09 (Hu reveal) attaches before T10.

## 9. Critical path to a physical demonstration

1. Day 1 (12/12 to 12/13): preflight and reach survey (T01 to T03), started off arm: perception tasks T04 and T08.
2. Days 2 to 5 (12/13 to 12/16): discard and insert skills on the real arm, 20 trials each (T05, T06). **Revised:** 10 each.
3. Days 4 to 6 (12/15 to 12/17): turn controller connecting the tracker, strategy and skills (T07). Hu reveal decision (T09).
4. Days 7 to 8 (12/18 to 12/20): rehearsal of the Option A script, measured (T10).
5. 12/21: demo.

**Revised 2026-12-12 (dual arm now mandatory):** the right arm chain (DA4, DA5, DA8, DA10) runs on the same rig between these steps, and trials drop to 10 per gate. The day by day plan is in `MAHJONG_DUAL_ARM_ROADMAP.md` section 4.

## 10. Minimum viable demo recommendation

### Option A: minimum viable demo (recommended)

1. **What it shows.** The robot sits at seat 0 with a 16-tile hand standing in a real rack. The hand is entered once by the helper (`demos/game_state.py --hand`).
2. **Each robot turn:**
   1. The helper places the drawn tile face down at the flip spot. **Revised 2026-12-12 (dual arm now mandatory):** the helper places it inside the draw slot outline at (−35, −150) mm. The right arm picks it and puts it on the buffer at (−60, −40) mm, and parks. The overhead camera verifies the buffer. The left arm fetches it to the flip spot.
   2. The arm hang flips it to stand facing the robot, releases it, and parks out of the overhead view.
   3. The overhead camera reads it, or the helper types it if the read fails. On a self draw Hu, go straight to the Hu reveal.
   4. The strategy picks the discard.
   5. The arm moves the drawn tile into spare slot 17, takes the discard from its slot to the discard area face up, then moves slot 17 into the gap. This is the sim's order. If the discard is the drawn tile, it goes straight from the flip spot to the discard area.
   6. The overhead YOLO confirms the discard face in the discard zone.
   7. Only then does the event enter the tracker.
3. **Human turns.** Human players play normally. The helper types `draw`, `discard X` and `pass` at the console. The demo runs 3 to 4 robot turns with a stacked deal that leads to a robot Hu, then the Hu reveal.
4. **Permitted help.** Handing the drawn tile, typing opponent events and flowers, and confirming a failed read.
5. **Postponed.** Wall drawing, claims, the right arm, scoring, flowers and live claim vision. **Revised 2026-12-12 (dual arm now mandatory):** the right arm is no longer postponed. The Hu reveal is shared: the left arm pushes its slots, then the right arm pushes slots 10 to 12.
6. **Effort.** About 86 engineering hours across the team in 9 days, about 57 of them on the arm, which leaves almost no slack. Real arm tasks are serial (section 7). **Revised 2026-12-12 (dual arm now mandatory):** Option A2 adds about 40 h of software and 20 arm hours. It fits only with the cut list in `MAHJONG_DUAL_ARM_ROADMAP.md` section 3, with about half an hour of arm slack.
7. **Risks.** Rack slot accuracy and the drawn tile read.

### Option B: full legal round with three humans

1. **Adds to Option A.** Wall draws by the arm, claims (Pong at least) both by and against the robot, flower handling, wall exhaustion, and about 16 robot turns.
2. **Effort and risk.** Option A plus 80 to 120 h. Turn time makes the hand last about 2 hours. Not reachable by 12/21.

### Option C: research grade robot

Adds parallel use of both arms, robust perception across lighting and layouts, automatic recovery and many measured games. This is a project of several months.

**Recommendation: Option A**, built so that each piece (controller, skills, verification) is reused by Option B later. **Revised 2026-12-12 (dual arm now mandatory):** **Option A2**, the same script with both arms in every robot turn. Whether 3 or 4 consecutive dual arm turns are accepted in place of "one full hand with three humans" (proposal slide 10) is for the team and the course staff to decide.

## 11. Evaluation and acceptance criteria

The small sample bounds below are 95% Wilson intervals. With 20 trials, 19 successes give a lower bound of 0.76 and 20 give 0.84. Thresholds are set so the demo script (about 6 steps per turn, 3 to 4 turns) is likely to finish with at most one or two helper interventions.

| Metric | Protocol | Classroom demo threshold | Research threshold | Why |
| --- | --- | --- | --- | --- |
| Tile recognition, overhead | `yolo_eval.py` session: 15 scenes, 168 tiles in 4 orientations plus negatives | ≥ 95% top 1 at conf 0.4, 0 boxes on empty scenes | ≥ 99% over 3 lighting sessions | Discard verification must rarely reject a correct discard |
| Drawn tile read, wrist | 42 faces × 2 placements at the look pose | ≥ 90% top 1, otherwise use the helper fallback | ≥ 98% | A miss costs one typed line, so 90% is tolerable |
| Localization | Detected vs measured centre on a printed grid, 20 tiles | ≤ 5 mm before wrist servoing | ≤ 2 mm | The wrist servo corrects the rest (11-19 runs) |
| Grasp success | 20 picks from rack slots (**revised:** 10, demo bar ≥ 9/10) | ≥ 18/20 (lower bound 0.70) | ≥ 48/50 | A failure is recoverable by retry |
| Placement success | 20 discards to the zone, tile flat and face up within the zone box (**revised:** 10, ≥ 9/10) | ≥ 18/20 | ≥ 48/50 | |
| Hang flip | `flip_tile.py --mode hang --loop 20` (**revised:** 10, ≥ 8/10) | ≥ 17/20 | ≥ 47/50 | The operator can reseat a fallen tile |
| Legal action accuracy | Replay 50 shuffled hands with mAIjong as referee | 100% legal | 100% | Software, deterministic |
| Game state consistency | Replay each rehearsal log, compare with the final table photo | 0 mismatches | 0 mismatches | Any mismatch corrupts later decisions |
| Autonomous turn completion | Full Option A turn without help (**revised:** Option A2 with both arms, ≥ 3/4 rehearsals of 3 turns) | ≥ 4/5 in rehearsal | ≥ 19/20 | Plus one allowed intervention in the demo |
| Consecutive turns | Longest run without help | ≥ 3 | ≥ 16 (a full hand) | |
| Recovery success | Injected misses and misplacements | ≥ 1 of each handled with operator OK | ≥ 90% automatic | |
| Interventions per demo | Count in rehearsal | ≤ 2 | 0 | |
| Time per robot turn | Wall clock, flip to verified discard (**revised:** draw slot to verified discard, ≤ 10 min with both arms) | ≤ 6 min | ≤ 1 min | Audience patience. A sim bound at 200 counts/s is about 3 min |
| Full game completion | | Not in scope | ≥ 4/5 hands | |

## 12. Hardware limitations and risks

1. The right arm cannot reach the hand row within its approved limits. Keep it parked. **Made precise in `MAHJONG_DUAL_ARM_AUDIT.md` section 4:** its Hu push reaches slots 10 to 12 only. Point reach by the model covers slots 7 to 14, with no grasp path checked. It has never touched a tile. The real wrist reach question (raw ~2983) is open (`docs/dual-arm-orchestrator.md`, open questions).
2. Elbow heating during stretched holds. Keep holds under 2 minutes. This already limits rehearsals.
3. Contact detection was tuned at servo P 16. The 11-30 session P 24 test left "recheck contact stops" open (STATUS.md 11-30 section).
4. The two wrist cameras share one serial. Moving a USB cable silently swaps them (`configs/stand_setup.json` note).
5. The arm server releases torque 15 s after a client crash. The arm must be supported, and an operator must be at the table.
6. There is no hardware emergency stop. Recommend a switched 12 V line for the demo.
7. The 55 cm table limits the layout: the wall end must stay near the arm (progress report risks slide).

## 13. Research directions

Honest assessment: most of this project is integration. Possible genuine contributions, none claimed yet:

1. **Verify before commit game state under manipulation failure.** The tracker only accepts confirmed physical outcomes. A measured study of how verification thresholds trade false rejections against state corruption over long horizons would be a real result. It needs many logged turns first.
2. **Sim to real for small object reorientation with point contacts.** The hang flip with 4 mm balls was designed in sim and transferred (one real success). A measured sim vs real success rate across ball positions would be a small but genuine study.
3. **Partial observability play with physically exposed information only.** The strategy already uses only public counts. Comparing it with a full information oracle in the mAIjong replay would quantify the cost of hidden information. This is standard in game AI, so it is novel only in the robot setting.

Not research by itself: the YOLO fine tune, the claim zone observer and the scripted motions.

## 14. The five highest priority next tasks

1. **T01, arm preflight after 12 idle days.** Torque off read, calibration check, contact recheck at the current gains. Update STATUS.md.
2. **T03, build the real rack and survey slot reach.** Model IK for all 17 slots at the chosen rack pose, then a torque off check of 3 slots by hand.
3. **T05, real discard skill from the rack.** 20 logged trials with an outcome field.
4. **T04, overhead read of the drawn tile.** Stand each of the 42 faces at the flip spot with both arms parked, and measure the detector. Decide by 12/16: overhead read, wrist read, or the helper.
5. **T07, turn_controller.py.** Chain flip, read, decide, discard and verify around the existing tracker, with helper confirmations. Test it first in sim with a fake arm client.

**Revised 2026-12-12 (dual arm now mandatory):** the right arm's chain joins these: DA1 (pin the arm in `ArmClient`), DA4 and DA5 (right arm recheck and shared frame), DA7 and DA16 (arm aware skills, rack clearance) by 12/14, then DA8 (right arm picks, gate 12/16) and DA10 (buffer chain, gate 12/17). See `MAHJONG_DUAL_ARM_ROADMAP.md`.

## 15. Assumptions and unknowns

1. Real success labels before 11-25 come from operator reports, not logs.
2. The helper handover rule for draws is taken from the proposal and is assumed to be still acceptable to the course staff.
3. Tile weight, lighting in the demo room, and the final table layout are unknown.
4. Whether the course expects claims (Pong) in the final demo is unknown. The proposal lists them as optional P1.
