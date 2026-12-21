# HuBot turn control audit

Audit date 2026-12-12. Demo 2026-12-21.

This is the first of three files that answer the brief "Explainable Dashboard, Turn Management and Motion Authorization".

1. **This file.** How motion is triggered today (deliverables 1, 2 and 5), the turn detection comparison, and the combined checklist with effort and acceptance criteria (deliverables 10, 11 and 12).
2. `MAHJONG_EXECUTION_STATE_MACHINE.md`. The proposed controller, its transition table, the motion authorization logic, and the safety and recovery requirements (deliverables 3, 4, 8 and 9).
3. `MAHJONG_DASHBOARD_DESIGN.md`. Technology, wireframe, panels, and the event and API schemas (deliverables 6 and 7).

It builds on `MAHJONG_SYSTEM_AUDIT.md` and `MAHJONG_DEMO_ROADMAP.md` and uses their task IDs (T00 to T20).

**Updated after the requirement correction of 2026-12-12:** dual arm collaboration is mandatory for the demo. The trace and the readiness answers below describe the code as it is and do not change. The proposed architecture (section 7.2) and the checklist (section 8) now include both arms. Details are in `MAHJONG_DUAL_ARM_AUDIT.md`, `MAHJONG_DUAL_ARM_ARCHITECTURE.md` and `MAHJONG_DUAL_ARM_ROADMAP.md`.

## 1. How this audit was done

1. Every claim below comes from code that was read, or from a run log on disk. Documentation was not taken as evidence that a mechanism exists.
2. Paths are relative to the repo root (the local `MahjongBot` folder). Files under `so101_workspace/scripts/` live in `hardware/` in the repo. On this machine they are at `/mnt/linux-data/edoardo/Projects/S0101-ARM/so101_workspace/scripts/`.
3. No source code was changed. No robot moved. No job was submitted for this part of the audit. The last real arm motion was on 2026-11-30. One offline check was run: a scratchpad script that calls `Grasp.gate()` with a fake job and no hardware (section 2, item 4).
4. Run logs are in `/mnt/hdd/mahjongbot/grasp_runs/`.

## 2. Summary

1. **Every real motion starts from a key press, or from a mode that presses keys for you.** There is no controller that starts motion from the game state on the real arm. Real skills (`scripts/grasp_tile.py`, `scripts/stand_tile.py`, `scripts/flip_tile.py`) know nothing about the game.
2. **Only the simulation drives motion from the game state.** `demos/left_arm_round.py` runs a full round where the tracker decides, the arm moves, and a tracker event is confirmed afterwards. It is the template for the controller, but it reads tile faces from the scene's ground truth and it passes every claim window automatically.
3. **`--auto` skips the human checks after torque is on.** In run `20261130-220537-grasp`, the prompt "Look at the tile: standing, face toward the robot?" was logged as `auto_continue` (event 89, t = 611007.84). No person looked and no outcome was recorded.
4. **A stale key press can skip a confirmation.** The window puts every `c` press into a queue at any time (`scripts/grasp_tile.py:656`). `gate()` takes the next key from that queue without first emptying it (`scripts/grasp_tile.py:229`). A `c` pressed twice, or pressed while the arm was still moving, is still waiting in the queue and passes the next prompt at once. This is the current answer to "can it prevent duplicate execution": it cannot. Reproduced offline on 2026-12-12 by calling `Grasp.gate()` on a fake job with two queued `c` keys (no arm, no server): the second prompt returned at once.
5. **Two browser pages can move the arm today.** `scripts/vr_teleop.py` streams poses from `POST /pose` (line 252). The jog panel `so101_workspace/scripts/jog_panel.py` writes servo goals from `POST /cmd` (line 512) straight to the bus, with its own clamps, and not through `arm_server.py` or `configs/motion.json`. A new dashboard must not follow either pattern.
6. **The game tracker is sound, but it is only used from a console and in simulation.** `src/xlerobot_mahjong/game_state.py` rejects duplicate and out of order events (lines 142 to 151). It does not rank competing claims. The first legal confirmation wins.
7. **Nothing detects hands in the workspace.** Nothing detects a mismatch between the table and the tracked state on the real arm.
8. **Stopping works at the servo level.** SPACE, contact, tracking error and range checks all freeze the arm. There is no hardware emergency stop. If the controller process dies, the server holds for 15 s and then releases torque, so the arm drops.

## 3. Current motion trigger trace (deliverable 1)

### 3.1 Real arm, from key press to motor write

```mermaid
sequenceDiagram
    autonumber
    actor Op as Operator
    participant Win as OpenCV window (grasp_tile.main)
    participant Q as job.keys queue
    participant Cam as Overhead camera
    participant Job as Skill thread (Grasp, Stand or Flip)
    participant Plan as RealArmModel IK and path check
    participant Cli as ArmClient
    participant Srv as arm_server.py handle()
    participant Mot as move_pose MultiJoint or stream_motion
    participant Bus as Feetech bus

    Op->>Win: presses c, r or h
    Win->>Q: keys.put(key) at any time, no prompt check
    opt stand_tile --auto, before each grasp
        Cam->>Job: wait_for_tile sees the tile steady for 5 frames within 4 mm
        Job->>Q: keys.put("c" or "m")
    end
    Job->>Q: gate() takes the next key, queue not emptied first
    Note over Job,Q: with --auto and torque on, gate() returns c without waiting
    Job->>Plan: IK, ranges, collision and path checks
    Job->>Cli: call("move" or "traj" or "gripper")
    Cli->>Srv: one JSON line on stdin
    Srv->>Mot: enable, reviewed ranges, max_move_raw, approvals
    Mot->>Bus: write_reg Goal_Position per joint (move) or sync_write (traj)
    loop every servo tick until settled
        Bus-->>Mot: Present_Position, load
        Mot->>Mot: tracking limit, contact check, operator.pressed()
    end
    alt finished
        Srv-->>Cli: ok true with measured pos
    else stop line, contact, tracking error or exception
        Mot->>Bus: freeze (hold where it is)
        Srv-->>Cli: ok false with reason and pos
    end
    Cli-->>Job: check(reply) raises on ok false
    Job->>Job: log() rewrites the whole events.json
```

Code for each step:

1. Key handling. `scripts/grasp_tile.py:650` to `:661`. SPACE calls `request_stop()` (line 188), which sets a flag, sends `{"id":"stop","cmd":"stop"}` through `ArmClient.stop()` (line 129), and puts `"stop"` in the queue. `c`, `r` and `h` go into the queue unconditionally (line 656). `stand_tile.py:1352` and `flip_tile.py:1044` do the same.
2. Camera trigger. `scripts/stand_tile.py` `wait_for_tile()` (line 938). With `--auto` it waits for `AUTO_STEADY = 5` frames (line 47) and then injects a key (line 1017). Detections farther than `REACH_MAX = 0.360` m from the base are ignored (line 70).
3. The gate. `scripts/grasp_tile.py:205`. Lines 208 to 214 return `c` at once when `--auto` is set and torque is on, and log `auto_continue`. Line 229 reads the queue without draining it. Only the hold after a stop drops stale keys (lines 413 to 423), and it drops only stop keys.
4. Planning. `RealArmModel` in the skill scripts. The GUI uses its own instance (`grasp_tile.py:647`), so drawing does not share scratch data with the planner.
5. Client. `ArmClient.call()` at `scripts/grasp_tile.py:121`. It starts `arm_server.py` as a subprocess and writes one JSON line per command.
6. Server. `so101_workspace/scripts/arm_server.py`. `handle()` at line 259, `serve()` at line 331. The process refuses to open the bus without `--allow-motion` (line 377). `LineOperator` (line 84) makes any input line during a move count as a stop.
7. Motor write. `MultiJoint.move()` at `so101_workspace/scripts/move_pose.py:227` checks `max_move_raw` (line 236), then `command()` (line 127) checks the reviewed range and calls `write_reg(..., "Goal_Position", ...)` per joint (line 133). `track()` (line 136) stops on tracking error. For `traj` and streaming, `stream_motion.py:133` uses `sync_write("Goal_Position", ...)`. The stream watchdog is `watchdog_ms`, set to 100 in `configs/motion.json:85` (allowed 20 to 500, `stream_motion.py:63`).
8. Replies. Success, contact, stop and exception replies all carry `pos` (`arm_server.py:353` to `:367`). This is the only measured joint state during a `move`. The client must not send `positions` during a move, because any line stops the move.

### 3.2 Other paths that move the arm

| Path | Trigger | Goes through `arm_server.py`? | Evidence |
|---|---|---|---|
| `--loop N` in `scripts/flip_tile.py` | One confirmation, then N unattended cycles | Yes | `run_loop()` at line 682 |
| `--auto` in the skill scripts | First prompt only, then camera steadiness and auto continue | Yes | Section 3.1, steps 2 and 3 |
| `scripts/vr_teleop.py` | Browser `POST /pose` from the headset | Yes, streaming | line 252. Holds if no pose for 0.25 s (`STALE_S`, line 57) |
| `so101_workspace/scripts/jog_panel.py` | Browser `POST /cmd` | **No.** Writes the bus directly with its own clamps | lines 512 to 519, writes at 152 and 185 |
| Auto return | Waiting more than `HOLD_LIMIT_S = 120` s at a stretched pose | Yes | `grasp_tile.py:58`, `:241` |

### 3.3 Simulation, where the game state drives motion

This is the only place where a game decision leads to motion. It is the template for the real controller.

```mermaid
sequenceDiagram
    autonumber
    participant Loop as left_arm_round round loop
    participant Trk as GameStateTracker
    participant Strat as practice_strategy
    participant Scene as MuJoCo scene (ground truth)
    participant Arm as Sim arm skills

    loop until phase is ENDED
        alt opponent seat
            Loop->>Scene: scripted opponent draw and discard
            Loop->>Trk: DRAW_CONFIRMED, DISCARD_CONFIRMED
            Loop->>Strat: can_hu(snapshot)
            Loop->>Trk: NO_CLAIM_CONFIRMED (automatic pass)
        else robot seat
            Loop->>Arm: draw_flip_read from the wall
            Loop->>Scene: face = identities[drawn] (ground truth, not perception)
            Loop->>Arm: close_gap into slot 17
            Loop->>Trk: DRAW_CONFIRMED(face)
            Loop->>Strat: can_hu, then rank_discards over the row faces
            Loop->>Arm: place_reachable IK checks, take the first ranked tile that passes
            Loop->>Arm: discard(slot, target)
            Loop->>Trk: DISCARD_CONFIRMED (after the motion, no camera check)
            Loop->>Scene: compare row faces with the tracked hand
            Loop->>Trk: NO_CLAIM_CONFIRMED (automatic pass)
        end
    end
```

Evidence in `demos/left_arm_round.py`: the loop at line 713, opponent auto pass at line 739, ground truth face at line 748, draw confirm at line 753, ranking then IK filter in `play_upright_discard()` (lines 804 to 836), discard then confirm (lines 846 to 847), row check at lines 775 to 778, robot side auto pass at line 779. `demos/playing_turn.py` `run_turn()` (line 90) is similar, but ranks only reachable tiles (line 323).

What the real controller must change from this template:

1. Read faces from perception or from the helper, never from the scene.
2. Confirm a discard only after verification (T08), not after the motion returns.
3. Never pass a claim window automatically.
4. Check that the physical rack agrees with the tracked hand using a camera, not ground truth.

## 4. Turn management readiness (deliverable 2)

| # | Question | Answer today | Evidence |
|---|---|---|---|
| 1 | What triggers robot motion? | A key press in the OpenCV window. With `--auto`, a steady overhead detection injects the key, and later prompts pass by themselves. With `--loop`, one confirmation starts N cycles. Browser posts in VR teleop and the jog panel. | Section 3 |
| 2 | Manual, keyboard, timer, camera, game state, or model output? | Keyboard, plus the camera steadiness trigger in `--auto`. One timer: the 120 s auto return. No game state or model output trigger on the real arm. Game state drives motion only in simulation. | `stand_tile.py:1017`, `grasp_tile.py:241`, `left_arm_round.py:713` |
| 3 | Is there a central game controller? | No. Real skills are separate interactive programs. The round loop exists only in simulation. T07 is not started. | Roadmap T07 |
| 4 | Does the system track whose turn it is? | Yes, in `GameStateTracker` (`current_seat`, `phase`). It is used only by the console (`demos/game_state.py`) and the simulation. The real skills never read it. | `game_state.py:53`, `demos/game_state.py:407` |
| 5 | Can it recognize when a human finishes a discard? | Only when the helper types `discard X`. `projects/vision/discard_watch.py` is a prototype that diffs settled overhead tables (`--settle 8`, `--conf 0.5`). It has no tests and no measured accuracy. It is not connected to the tracker. | `demos/game_state.py:423`, `discard_watch.py:48` |
| 6 | Can it tell a temporary tile movement from a completed discard? | Not on the real table. `discard_watch.py` waits for 8 unchanged frames, which handles hands in view, but it is unmeasured. `ClaimObserver` needs 3 stable frames, and it starts only after a discard is already confirmed (`claim_observation.py:67`), so it never detects the discard itself. | `claim_observation.py:43`, `:67` |
| 7 | Does it handle Chi, Pong, Kong and Hu interruptions? | The tracker accepts them as typed confirmations, with seat and meld checks (`_resolve`, line 236, `_claim`, line 269, `classify_claim`, line 85). The real arm has no claim motions (T14). | `game_state.py` |
| 8 | How does it resolve competing claims? | It does not. The first legal confirmation for the pending discard wins. The helper decides by what they type. | `game_state.py:236` |
| 9 | Can it prevent duplicate execution? | Tracker events: yes. A repeated event ID is ignored, a conflicting one is refused, and the sequence number must be the next one (lines 142 to 151). Real motion: no. Skills have no action IDs, and a stale key in the queue passes the next prompt (section 2, item 4). | `game_state.py:142`, `grasp_tile.py:229` |
| 10 | Does the robot wait for the previous action to be verified? | In normal mode, the operator looks and presses `c`. In `--auto`, no. The check prompt is auto continued (run 220537, events 79 and 89). Only `--loop` in `flip_tile.py` labels outcomes from a regrip stall check. | `grasp_tile.py:208` |
| 11 | Does it check for human hands in the workspace? | No. `wait_for_clear_start()` (`stand_tile.py:1039`) checks only that the start spot is free of tiles. | |
| 12 | What happens if the game state and the table disagree? | Nothing on the real arm, since nothing compares them. In simulation, a row and hand mismatch raises `TurnFailed` using ground truth. | `left_arm_round.py:778` |
| 13 | Can it stop safely if conditions change? | Partly. SPACE sends a stop line, and any line stops a move. Contact, tracking error, range and exceptions freeze. Temperature limit 55 °C (`grasp_tile.py:59`), checked every 10 s while waiting at a prompt. Stream watchdog 100 ms. On controller loss: hold 15 s, then torque off and the arm drops (`arm_server.py:416`). No hardware emergency stop. No condition from the game or the camera can stop a move today. | Section 3.1 |

## 5. Existing controller limits and stop behaviour

This inventory answers the brief's section 4 request to inspect what exists.

1. **Process gate.** `arm_server.py` opens no motor connection without `--allow-motion` (line 377).
2. **Static limits.** Reviewed joint ranges, `max_move_raw` per move, tracking limit, speed, and per mode approvals (`grasp.approved`, `streaming.approved`) in `configs/motion.json`, enforced in `move_pose.py` and `stream_motion.py`.
3. **Per tick checks.** Tracking error (`move_pose.py:136`), contact detection on slow descents, gripper torque cap (`--grip-torque` 3 to 50%, clamped by the server).
4. **Operator stop.** SPACE, or any line on the server's stdin during a move. After a stop the arm holds, and only `r` (release) or `h` (return) continues.
5. **Thermal.** 55 °C limit checked at prompts. Auto return after 120 s at a stretched pose.
6. **Loss of controller.** 15 s hold, then torque off. The arm falls, so someone must support it.
7. **Missing.** A hardware emergency stop, a workspace or hand check, a check that a planned move does not cross the helper's area, and any limit on how long the arm may move without a person looking.

## 6. Turn detection approaches (brief section 5)

Readiness ratings come from the code above, not from documentation.

| | A. Manual confirmation | B. Camera detects completed discards | C. Regions and temporal consistency | D. Game state driven by verified visual events | E. Visual proposal, human confirms when unsure |
|---|---|---|---|---|---|
| **Readiness** | Works now. `demos/game_state.py --interactive` types events into the tracker, with legality checks | Prototype. `discard_watch.py` exists, untested, unmeasured. YOLO `hubot_with_real2.pt` has one real standing read (run 211834) and has never been measured live (T12) | Partial. `TableZone` and 3 frame stability in `claim_observation.py`. Settling in `discard_watch.py`. No persistent tile IDs | Not started. Needs B and C at measured high accuracy, plus human draw and claim detection | Not started, but made of existing parts: A plus `discard_watch.py` proposals |
| **Changes needed** | Connect the console to the controller (T07). One line per human action | Zones for 4 seats, settle rule, mapping to tracker events, a measurement session | Zone calibration, a stable table model, an event for a tile leaving a zone | Everything in B and C, plus draw detection and claim detection, plus a policy for uncertainty | Show the proposal, the helper presses one key to accept or types a correction |
| **Reliability** | High, limited by helper attention | Unknown. Risks: hands and arms in view, tiles discarded face down or into the middle, the arm itself in view | Unknown. Settling is good against flicker, weak against a tile nudged by a sleeve | Lowest, because any wrong read changes the game with nobody checking | High, because each proposal is checked by a person |
| **Edge cases** | Typo, forgotten line, wrong seat. The tracker refuses illegal ones | Two discards close together, a tile knocked out of a zone, a claim that takes the discard | A tile moved and put back counts as nothing, which is right. A slow placement may settle early | All of the left, with no fallback | A wrong proposal accepted by habit. Mitigation: show the frame next to the proposal |
| **Effort** | About 2 h on top of T07 | About 8 h plus T12 (3 h) | About 6 h | 40 h or more | About 8 h plus T12, once B works |
| **Suitable for 12/21** | **Yes. Use it** | Only as an input to E | Only as an input to E | **No** | **Stretch, only if T12 passes** |

**Recommendation, staged.**

1. **Stage 1, the demo baseline.** A. The helper types each human action. The robot's own discard is verified by camera (T08), because that check needs only one zone and the arm is parked. This keeps every motion traceable to a confirmed event.
2. **Stage 2, a stretch before the demo.** E for human discards. `discard_watch.py` proposes "seat 2 discarded 5p", the helper accepts with one key or types a correction. Start only if T12 shows at least 90% top 1 on the live overhead view by 12/17. It saves typing but adds no new risk, since a person still confirms.
3. **Stage 3, after the demo.** D, built on E's logs. Every accepted or corrected proposal from stage 2 becomes labelled data for measuring when automatic confirmation is safe.

## 7. Architecture

### 7.1 Existing

```mermaid
flowchart LR
    subgraph OPS[Operator]
        K[Keyboard in OpenCV window]
        T[Typed console lines]
        B[Browser pages]
    end
    subgraph REAL[Real arm programs]
        G[grasp_tile, stand_tile, flip_tile<br/>gate, plan, skill thread]
        C[ArmClient]
    end
    subgraph HW[so101_workspace]
        S[arm_server.py<br/>limits, freeze, watchdog]
        J[jog_panel.py]
        M[(Feetech bus)]
    end
    subgraph GAME[Game: console and simulation only]
        GS[demos/game_state.py console]
        TR[GameStateTracker]
        PS[practice_strategy]
        SIM[left_arm_round sim loop]
    end
    CAM[Overhead and wrist cameras]
    K --> G
    CAM --> G
    G --> C --> S --> M
    B -->|POST /pose| VR[vr_teleop.py] --> S
    B -->|POST /cmd| J --> M
    T --> GS --> TR
    GS --> PS
    SIM --> TR
    SIM --> PS
    G -.->|no link| TR
```

The game side and the arm side are not connected.

### 7.2 Proposed for the demo

```mermaid
flowchart LR
    H[Helper console lines] --> TC
    OP[Operator SPACE and pause keys] --> TC
    CAM[Overhead and wrist cameras] --> PER[Perception<br/>read_draw, verify_discard]
    PER --> TC
    subgraph TC[turn_controller.py, one process, T07]
        FSM[Execution state machine]
        TR[GameStateTracker<br/>only record of whose turn]
        AU[Authorizer<br/>rules, perception, physical]
        LED[Action ledger]
        SK[skill primitives, each with an assigned arm<br/>T05, T06, T09, DA8, DA19]
    end
    FSM --> AU
    AU --> LED --> SK
    TR --> AU
    SK --> CL[ArmClient arm=left] --> S[arm_server.py left] --> M[(Left SO-101)]
    SK --> CR[ArmClient arm=right] --> SR[arm_server.py right] --> MR[(Right SO-101)]
    TC -->|append| LOG[(events.jsonl)]
    TC -->|atomic write| ST[(state.json and frame JPEGs)]
    LOG --> D[dashboard.py<br/>GET only]
    ST --> D
    D --> W[Browser, read only]
```

Key rules in this design:

1. The controller is the only process that talks to either arm's `arm_server.py`. The dashboard has no route to them.
2. One arm moves at a time (one motion token). The idle arm's pose is read before every task of the other arm.
3. The tracker's phase is the only record of whose turn it is. The state machine owns execution state only.
4. Authorization is computed in the controller before every motion primitive and written to the log. The browser only shows it.
5. The jog panel and VR teleop are not started during the demo.

## 8. Implementation checklist, effort and acceptance (deliverables 10, 11 and 12)

Effort is in hours of software time unless marked **ARM**. Items marked "inside T07" or "inside T02" are already counted in the roadmap. New items are listed separately so the P0 total does not grow without anyone noticing.

### 8.1 Before the demo

| ID | Item | Depends on | Effort | Priority | Acceptance |
|---|---|---|---|---|---|
| C1 | Demo rules added to T00: the helper places draws and says "clear", claim priority order, whether robot Hu on a human discard is enabled | T00 | inside T00 | P0 | Written in `docs/demo-script.md` and signed off |
| C2 | Do not use `--auto` or `--loop` in the demo. Record it in the demo script | none | 0 | P0 | Demo script says so. T10 rehearsal logs contain no `auto_continue` |
| C3 | Drain stale keys in `gate()`, and accept only a key pressed after the prompt appeared | none | 1 | P0 | A unit test with `FakeClient` puts two `c` keys before a prompt, and the second prompt still waits |
| C4 | Append only `events.jsonl` with the schema in `MAHJONG_DASHBOARD_DESIGN.md` section 6 | T02 | inside T02, plus 1 | P0 | Every real run has the file. Killing the process mid run leaves every earlier line readable |
| C5 | Execution state machine, authorizer and action ledger in `turn_controller.py` | T05 interface, T08, C4 | T07 12 h, plus 4 for this design | P0 | Tests in `MAHJONG_EXECUTION_STATE_MACHINE.md` section 8 pass with the fake arm |
| C6 | HANDS_IN state with both arms parked | C5 | inside C5 | P0 | In the fake arm test, no motion command is sent while the state is HANDS_IN |
| C7 | Claim window that collects every seat's response and applies a priority order | C1, C5 | 2 | P0 | Test: seat 2 Pong and seat 3 Hu on the same discard resolve to Hu. No automatic pass |
| C8 | Discard verification uses only frames taken after both arms parked, at most 1.0 s old | T08 | inside T08 | P0 | Test: a frame older than the park event is refused |
| C9 | Dashboard demo slice (read only), now with both arms (DA20 in the dual arm roadmap) | C4, C5 | 10, plus 2 for both arms | **P0** (was P1) | See `MAHJONG_DASHBOARD_DESIGN.md` section 9 and section 10 |
| C10 | E stage 2: `discard_watch.py` proposals confirmed by the helper | T12, C5 | 8 | P1, only if T12 ≥ 90% by 12/17 | 20 staged human discards: every proposal shown within 3 s of settling, none applied without a key press |
| C11 | Decide on a hardware stop: a reachable switch on the servo supply. It drops the arm, so it is a last resort after SPACE | none | team decision | P0 decision | Decision recorded in the demo script |

Adopting C3, C4's extra hour, C5's extra 4 h and C7 adds about 8 h of P0 software time to the roadmap's P0 total of about 86 h. C9 is now P0 (12 h, counted in the dual arm roadmap as DA20). C10 adds 8 h at P1. None of them needs arm time, but they compete with T07 and T08 for the same people. If time runs short, drop C10. The OpenCV operator window stays as the operator's display. The dual arm P0 items (about 40 h of software and 20 arm hours) are listed in `MAHJONG_DUAL_ARM_ROADMAP.md` section 3.

### 8.2 After the demo

| ID | Item | Effort |
|---|---|---|
| L1 | `choose_response` returns every evaluated option and its score, needed when robot claims (T14) are enabled | 2 |
| L2 | Replay UI over recorded runs | 6 |
| L3 | MuJoCo 3D view of measured and commanded poses | 8 |
| L4 | Persistent tile IDs across frames | 16 or more |
| L5 | Advisory hand detector on the overhead view, which may only request a stop | 8 |
| L6 | Approach D, using stage 2 logs to measure when automatic confirmation is safe | 40 or more |
| L7 | Robot claims on the real table (roadmap T14) | 20 |
