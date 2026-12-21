# HuBot dual arm architecture

Audit date 2026-12-12. Second of three dual arm files. It covers deliverables 3 to 7: task allocation, the arm and global state machines, sequence diagrams, collision avoidance and workspace reservation, and the dashboard additions. The evidence is in `MAHJONG_DUAL_ARM_AUDIT.md`.

Nothing here is implemented. It is a design for the team to accept or change.

**Updated after the requirement correction of 2026-12-12:** dual arm collaboration is mandatory for the 12/21 demo. Both arms work in every robot turn, in sequence. The roles are validated in `MAHJONG_DUAL_ARM_AUDIT.md` section 5: the right arm acquires the drawn tile from the draw slot and puts it on the buffer, the left arm reveals it and does all hand work, and both share the Hu reveal.

## 1. Principles

1. **One agent, one coordinator.** The coordinator is the T07 controller (`scripts/turn_controller.py`, designed in `MAHJONG_EXECUTION_STATE_MACHINE.md`), extended to own both arms. There is no second controller and no process per arm that decides anything.
2. **One game state.** `GameStateTracker` stays the only record of the game. Arm state is execution state, kept apart from it.
3. **The arm servers stay as they are.** Each `arm_server.py` enforces its own arm's limits. The coordinator adds rules between the arms, so it can only make motion more restricted (this matches `docs/dual-arm-orchestrator.md`, "Decision").
4. **Sequential first.** One arm moves at a time. The inactive arm must be in a verified safe pose before the active arm gets permission. Parallel motion is a later stage with its own entry tests (section 6.4).
5. **Every task is bound to a game state version.** A task planned on one tracker `sequence` cannot run on another.
6. **Every allocation is logged with its reasons.** We must be able to answer "why this arm" and "why did the other one wait" from `events.jsonl` alone.

## 2. Architecture

### 2.1 Today

```mermaid
flowchart LR
    subgraph LEFTSIDE[Left arm, real tile skills]
        GT[grasp, stand, flip scripts] --> AC[ArmClient, arm not pinned]
        AC --> LS[arm_server left]
    end
    subgraph BOTH[Both arms, VR only]
        VR[vr_teleop.py<br/>80 mm point gap check] --> LS2[arm_server left]
        VR --> RS2[arm_server right]
    end
    subgraph SIM[Simulation]
        TAR[two_arm_round run_parallel]
    end
    LS --> LA[(Left SO-101)]
    LS2 --> LA
    RS2 --> RA[(Right SO-101)]
```

### 2.2 Proposed

```mermaid
flowchart LR
    H[Helper console] --> CO
    OP[Operator SPACE, pause] --> CO
    CAM[Overhead and wrist cameras] --> PER[Perception] --> CO
    subgraph CO[turn_controller.py, the coordinator]
        TR[GameStateTracker]
        EX[Execution state machine]
        DEC[Action decomposer]
        AL[Allocator]
        WR[Workspace reservations]
        AU[Authorizer<br/>global and per arm]
        LED[Task ledger]
        AFL[Arm state machine, left]
        AFR[Arm state machine, right]
    end
    EX --> DEC --> AL --> WR --> AU --> LED
    LED --> AFL --> CL[ArmClient arm=left] --> SL[arm_server left] --> LA[(Left SO-101)]
    LED --> AFR
    AFR --> CR[ArmClient arm=right] --> SR[arm_server right] --> RA[(Right SO-101)]
    CO --> LOG[(events.jsonl)]
    LOG --> DB[dashboard.py, read only]
```

Both arms have their own `ArmClient` and `arm_server.py` inside the coordinator, in the demo and after it. Between its own tasks, each arm returns to its rest pose and releases torque, resting on its own stops (DA18). This avoids long holds, which heat the elbow. Its pose is read with `positions` on its own server before each task of the other arm. A line sent to an idle server is safe. Only a line sent during a move stops it. Before its own next task, the arm is enabled again at the pose where it rests. `joint_stream.py` is used only in sessions where the right arm does nothing, because it holds the serial port.

## 3. Task model (deliverable 3)

### 3.1 From a Mahjong action to tasks

A Mahjong action (one decision, for example "discard 9s") is split into tasks. Each task is one manipulation primitive on one arm.

| Mahjong action | Tasks |
|---|---|
| Robot draw (Option A) | `FLIP` at the flip spot, then `READ` (no arm) |
| Robot discard | `INSERT_17` (skipped if the discard is the drawn tile), `DISCARD`, `CLOSE_GAP` |
| Robot draw from the wall (Option B) | `WALL_PICK` to the buffer (right), `BUFFER_TO_FLIP` (left), `FLIP`, `READ` |
| Meld after a claim | `BUFFER_TO_MELD` for the claimed tile, then one `SLOT_TO_MELD` per hand tile, then `CLOSE_GAP` as needed |
| Hu reveal | One `PUSH_FACE_UP` per slot |

Dependencies are a simple chain for every action except the Hu reveal, whose pushes depend only on their neighbours being done (the sim reveal knocked one tile, 4p, over before its own push: `outputs/two_arm_round/right_flex/hu_only_result.json`, `knocked_before_its_push`).

### 3.2 Task record

```json
{
  "task_id": "g20261221a:v27:e0027:DISCARD:slot9:r0",
  "mahjong_action_id": "g20261221a:d0012:discard",
  "state_version": 27,
  "authorized_by_event": "e0027",
  "primitive": "DISCARD",
  "target_tile": {"tile_id": null, "location": "slot:9", "face": "9s"},
  "assigned_arm": "left",
  "allocation_id": "al0031",
  "required_zones": ["HAND_ROW", "DISCARD"],
  "target_pose": {"frame": "table", "xyz_m": [0.020, 0.060, 0.012], "yaw_deg": 0},
  "prerequisites": ["g20261221a:v27:e0027:INSERT_17:spare17:r0"],
  "status": "planned",
  "timeout_s": 120,
  "verification": null,
  "retry": 0,
  "failure": null
}
```

Field notes:

1. `tile_id` is `null` because nothing tracks tile identity across frames today (dashboard design, audit L4). A tile is named by its location and the face the tracker expects there.
2. `task_id` follows the action ID of the execution state machine (section 5.3 there). It includes the tracker sequence and the authorizing event, so the same task cannot be created twice from repeated events, and a retry is a new ID with `r1`, `r2`.
3. `status` is one of `planned`, `allocated`, `waiting`, `authorized`, `executing`, `executed`, `verified`, `failed`, `cancelled`. The ledger in `events.jsonl` is append only. A task ID that already has `authorized` or later is never authorized again.
4. Before a task is authorized, the tracker `sequence` must still equal `state_version`. The rack tasks of one discard all run before DISCARD_CONFIRMED, so they share one version, as in the single arm design.

### 3.3 Allocation

For every task, the allocator scores each arm and logs the result.

1. **Hard checks.** An arm is a candidate only if all of these pass:
   1. The target is in that arm's measured reach survey (T03). Before a survey exists, model IK within the reviewed ranges is used, and the log says "model only".
   2. The target's yaw fits that arm's `wrist_roll` window (the right arm's is about ±35°).
   3. The arm has passed its gate on hardware for this primitive (D2 for the right arm's pick, by 12/16).

   For the routine turn tasks, the allocator uses the fixed role table of the audit (section 5.1). The checks above still run for each task, and a task whose assigned arm fails them is blocked with the reason, never moved to the other arm silently.

   Two demo jobs are allocated by score, because both arms can do them:
   1. **Hu reveal, per slot.** Candidates are the arms whose push path is feasible for that slot (the sim push path search inside reviewed limits, confirmed by the T03 and T09 measurements). The score uses the measured push success for that slot and arm, then the finger tilt. On a tie, the right arm takes the slot, so the work is shared.
   2. **Recovery of a dropped tile.** Candidates are the arms that reach the observed tile position and yaw. The score uses tilt and expected time.

   Each of these writes an `allocation` event with every candidate's checks and score terms.
   4. The arm is in IDLE or PARKED_SAFE and is not in FAULT or STOPPED.
2. **Score**, among candidates, lower is better:
   1. Expected time at that arm's approved speed (the right arm's 20 counts/s against the left's 100 makes this term large today).
   2. Finger tilt at the target, from the survey or the model.
   3. Measured failure rate for this primitive and slot, once rehearsal data exists.
   4. A penalty if this arm would need a zone that the other arm's next task needs.
3. **Tie break.** The left arm, because it has the real tile history.

Allocation event:

```json
{"type": "allocation", "allocation_id": "al0031", "task_id": "...DISCARD:slot9:r0",
 "candidates": {
   "left":  {"feasible": true,  "checks": {"reach": "survey", "tilt_deg": 4, "roll_ok": true, "d2_passed": true, "state": "IDLE"},
             "score_terms": {"time_s": 95, "tilt": 4, "fail_rate": null, "zone_penalty": 0}, "score": 99},
   "right": {"feasible": false, "checks": {"reach": "model", "tilt_deg": 7, "roll_ok": true, "d2_passed": false, "state": "PARKED_SAFE"},
             "rejected_because": ["right arm has not passed D2 (no real tile grasp)"]}},
 "assigned_arm": "left", "other_arm_waits_because": "not a candidate"}
```

Values above are examples.

## 4. State machines (deliverable 4)

### 4.1 Global

The global machine is the execution state machine already designed (`MAHJONG_EXECUTION_STATE_MACHINE.md` sections 2 to 4). Two changes:

1. AUTHORIZE(P) becomes AUTHORIZE(task). It runs the allocator, the zone reservation and the per arm gates below, in that order.
2. EMERGENCY_STOP and PAUSED apply to both arms at once.

### 4.2 Per arm

| State | Meaning | Torque | Motion |
|---|---|---|---|
| OFFLINE | No process connected | unknown | No |
| PARKED_SAFE | Torque off, every joint within 40 counts of its rest configuration, reading at most 1 s old | off | No |
| IDLE | Torque on, holding at its park pose, server ready | on | No |
| RESERVED | Holds a task and its zones, waiting for global permission | on | No |
| EXECUTING | Running one task's commands | on | **Yes** |
| VERIFYING | Back at park, its task's checks running | on | No |
| BLOCKED | A gate failed. Holding, waiting for the reason to clear | on or off | No |
| RECOVERY | A person is deciding what to do | on | Only a recovery task through AUTHORIZE |
| FAULT | Server error, temperature, lost connection, unknown pose | any | No |
| STOPPED | Frozen by a stop or contact | on | No. Only the operator's `h` or `r` |

The brief's PLANNING state is inside RESERVED here, because planning is quick and never moves the arm.

| From | To | Trigger | Condition |
|---|---|---|---|
| OFFLINE | PARKED_SAFE | Read only watch started | `joint_stream` running, torque off, pose within 40 counts of rest |
| PARKED_SAFE | IDLE | Operator enables this arm at session start | Watch stopped, `arm_server` started for this arm, hello names this arm |
| IDLE | RESERVED | Allocator assigns a task | Zones granted |
| RESERVED | EXECUTING | Global and arm gates pass | Section 5 |
| RESERVED | IDLE | Task cancelled or zones withdrawn | Zones released at once (the arm has not moved) |
| EXECUTING | VERIFYING | Last reply ok, arm at park | |
| EXECUTING | STOPPED | Reply with `ok: false`, SPACE, or a stop sent because the other arm faulted | |
| VERIFYING | IDLE | Task checks pass | Zones released after the measured pose is outside them |
| VERIFYING | RECOVERY | Task check fails | Zones kept |
| STOPPED | RECOVERY | Operator `h` or `r` | |
| any | FAULT | Lost reply, server exit, temperature, a reading older than its limit | |
| FAULT, RECOVERY | IDLE or PARKED_SAFE | Operator decides, measured pose known | |

### 4.3 Global and per arm permission

1. **Global**: the three gates of the single arm design (rules, perception and state, physical), plus "no arm in FAULT or STOPPED", plus "not paused".
2. **Per arm**: this arm is the allocated arm, it is RESERVED with all required zones, its last reading is fresh, its temperatures are below 55 °C, and its plan passes the check against the other arm (section 6).
3. **Sequential rule (the demo and after)**: one motion token. The other arm is PARKED_SAFE (torque off at its rest pose, `positions` reading less than 1 s old, every joint within 40 counts of that pose) and holds no zone.

Both arms show their own permission and reasons on the dashboard. A blocked arm always shows the exact reason, for example "waiting: right arm reading is 2.4 s old".

## 5. Collaboration sequences (deliverable 5)

### 5.1 The demo turn (Option A2): right arm acquires, left arm reveals and plays

```mermaid
sequenceDiagram
    autonumber
    participant H as Helper
    participant C as Coordinator
    participant R as arm_server right
    participant L as arm_server left
    participant P as Perception
    participant T as Tracker

    Note over C,T: robot's turn to draw, tracker v26
    H->>C: clear (tile face down in the draw slot outline)
    C->>L: positions (left torque off at rest)
    L-->>C: within 40 counts of rest, 0.1 s old
    C->>C: allocation R_PICK_DRAW to right (role table, reach 4 deg), zones DRAW_SLOT and BUFFER, token to right
    C->>R: move, gripper, move ... (one task)
    R-->>C: ok, pos at each segment end, parked
    C->>P: 3 frames with both arms parked
    P-->>C: draw slot empty, one tile inside the buffer outline
    C->>C: sync barrier passed, zones released, token to left
    C->>R: positions (right back at rest, torque released)
    R-->>C: within 40 counts of rest, 0.2 s old
    C->>L: L_FETCH_BUFFER, then FLIP
    L-->>C: ok, parked
    C->>P: read the face
    P-->>C: 4s, 2 of 3 frames
    C->>T: DRAW_CONFIRMED 4s (v27)
    C->>C: decide on v27, allocation to left for INSERT_17, DISCARD, CLOSE_GAP
    C->>L: the three tasks, each authorized on v27 after a right positions check
    C->>P: 3 frames after the park
    P-->>C: discard in the zone
    C->>T: DISCARD_CONFIRMED (v28), claim window opens
```

The tile is never held by both arms, and the two arms never move together. The barrier at step 9 is the synchronization the requirement asks for. It is logged as a `sync` event with the observation that passed it.

### 5.2 Option B wall draw through the buffer

```mermaid
sequenceDiagram
    autonumber
    participant C as Coordinator
    participant R as arm_server right
    participant L as arm_server left
    participant P as Perception
    participant T as Tracker

    Note over C: robot's turn to draw, v40
    C->>C: left must be IDLE at park, holding no zone
    C->>R: WALL_PICK to BUFFER (holds WALL and BUFFER)
    R-->>C: ok, parked
    C->>P: tile on the buffer, wall end changed
    C->>C: right back to IDLE at park, zones released
    C->>L: BUFFER_TO_FLIP (holds BUFFER and LEFT_WORK)
    L-->>C: ok, parked
    C->>L: FLIP
    C->>P: read the face
    P-->>C: 4s
    C->>T: DRAW_CONFIRMED 4s (v41)
```

The two arms never move together, and the tile is never held by both.

### 5.3 Hu reveal

1. **Sequential (the demo).** The left arm pushes its slots. Then it parks, and the right arm pushes slots 10 to 12 (more if the DA3 reading allows a wider reviewed range). This meets proposal slide 2 (both arms push the hand down).
2. **Parallel (after the demo, only after section 6.4 passes).** The same split as `demos/two_arm_round.py`: both arms move in the same direction along the row, so they never close in. The sim run kept at least 172 mm between arm bodies with no contact, but only with right `wrist_flex` outside its reviewed range.

```mermaid
sequenceDiagram
    autonumber
    participant C as Coordinator
    participant L as arm_server left
    participant R as arm_server right
    C->>C: HU_CONFIRMED. Split slots by allocation. Zones HAND_ROW_LEFT_PART and HAND_ROW_RIGHT_PART
    par left
        C->>L: stream pushes, slots 17 to 9
        L-->>C: state every tick
    and right
        C->>R: stream pushes, slots 8 to 1
        R-->>C: state every tick
    end
    Note over C: every tick: measured gap of both full models at least the minimum, else stop both
```

## 6. Collision avoidance and workspace reservation (deliverable 6)

### 6.1 Zones

| Zone | Contents | Owner |
|---|---|---|
| LEFT_WORK | Flip spot, stand target | Left only |
| RIGHT_WORK | Wall tail corner (Option B) | Right only |
| HAND_ROW | The 17 slots | Shared, locked. Splits into a left part and a right part only for parallel work after the demo |
| DISCARD | Robot discard area | Shared, locked |
| DRAW_SLOT | Helper's draw slot at (−35, −150) mm | Shared, locked (right arm and the helper) |
| MELD | Robot meld area | Shared, locked |
| BUFFER | Transfer buffer at (−60, −40) mm | Shared, locked |
| PARK_LEFT, PARK_RIGHT | Each arm's park volume | That arm only |
| CAMERA_VIEW | The overhead view of the rack and discards | Taken by perception during reads. No arm may hold any zone above the table then |

Zones are 3D boxes in the table frame, with a margin equal to the model error (about 20 mm) plus the gap.

### 6.2 Locks

1. **Ownership.** The coordinator grants zones. One holder per zone.
2. **All or nothing.** A task gets every zone it needs at once, or none. This prevents deadlock: no arm ever holds one zone while it waits for another.
3. **Sequential stages.** On top of zones, there is one motion token. Only the arm that holds it may be EXECUTING. With one token there is nothing to deadlock on.
4. **Release.** Zones are released only after the arm's measured pose, read after the task, is outside them. A stop or a fault keeps the zones held until the operator recovers.
5. **Timeouts.** A RESERVED arm that is not authorized within 60 s gives its zones back and waits again. Timeouts never grant permission.
6. **No preemption while moving.** The coordinator never takes zones from an EXECUTING arm. To take them back it must stop the arm first.

### 6.3 Path check between arms

1. **Sequential (the demo).** Before each task, check every leg of the active arm's plan against the other arm's measured pose. For the demo, reuse `vr_teleop.gap_between()` (sampled points along every link and the jaw tip, both fitted models) with a minimum of 80 mm (task DA17). The other arm is still, so the only errors are the models' (about 16 to 18 mm each) and the spacing of the sample points. After the demo, replace it with both full arm models in one MuJoCo scene, as `demos/two_arm_round.py` does with `collision_free`.
2. **Rack clearance.** The same check refuses any leg that passes less than 50 mm above the standing rack (task DA16). The real planner today checks only 20 mm above a flat table.
3. **Parallel (after the demo).** A moving arm reserves its whole current segment from start to goal, as the proposal says, because it can lag up to the tracking limit behind its plan. Both arms must stream so their state arrives every tick. A `move` or `traj` sends no state until it ends, and any line sent to it stops it.
4. A failed check means wait, plan again, or ask the operator. It never means move anyway.

### 6.4 Entry tests before any parallel motion

1. Both arms pass D2 and D3.
2. The full link geometry of both models is checked against real poses: both arms placed by hand (torque off) at 10 poses near each other, the measured gap from a ruler compared with the model's. The model must not overestimate the gap by more than 10 mm.
3. Tracking lag measured on the right arm at the speed to be used, and added to the segment reservation.
4. A stop test with both arms streaming: SPACE stops both, and both hold.
5. Two arm motion in the air with no tiles, then with tiles, each with its own approval.

### 6.5 Stale data and stopping

1. The inactive arm's reading must be at most 1 s old. Otherwise the active arm is not authorized.
2. The active arm's measured pose is known only at segment ends during `move` and `traj`. Plans are checked before they start. The other arm is still, so this is enough in the sequential stages.
3. **Stop both.** SPACE, a stop or contact on either arm, or a fault in either arm sends `freeze` to every server with torque on. A torque off arm needs nothing.
4. **Crash.** Each `arm_server` holds 15 s and then releases torque. The operator must support any arm with torque on. In the demo only the active arm has torque on. The idle arm already rests on its stops.
5. **Hardware stop.** Still a team decision (turn control audit C11). One switch for both servo supplies drops both arms. SPACE comes first.

## 7. Dashboard additions (deliverable 7)

These extend `MAHJONG_DASHBOARD_DESIGN.md`. The rules there still hold: read only, real values only, live and replay from the same files. **All rows are P0 for the demo** (task DA20 in the dual arm roadmap), because the requirement says the dashboard must show both arms' states, decisions, tasks, trajectories, dependencies and authorization.

| Panel | Addition | Source | Status |
|---|---|---|---|
| D. Motion | Two columns, left and right. Commanded goal and measured joints for each, each labelled with its time. End effector pose by forward kinematics on each arm's measured joints | Server replies. `joint_stream` for a torque off arm | P0, after T07 |
| D. Motion | Twin view: both models drawn at their measured poses over the overhead image, as `compose()` does for one arm | `RealArmModel(arm=...)` for each | P0 |
| D. Motion | Planned path and executed path per task | Plan logged at authorization, `pos` at segment ends | T07 |
| E. Permission | Global permission row, then one permission row per arm, each with its blocked reasons | Authorization events | T07 |
| E. Permission | Workspace map: zones, holder, how long held | Reservation events | new |
| E. Permission | Collision warnings: smallest planned gap between the arms per task, and the margin used | Path check result | new |
| G. Tasks (new) | Current task per arm, its status, prerequisites as a small graph, retries, failure reason | Task ledger | new |
| G. Tasks | Allocation table: each arm's checks, score terms, and why the other arm was rejected or waits | `allocation` events | new |
| F. Timeline | Filters for `allocation`, `zone_granted`, `zone_released`, `arm_state`, `sync` | | new |

New event types: `allocation`, `zone_requested`, `zone_granted`, `zone_released`, `arm_state` (from, to, reason), `path_check` (arm, other arm pose, minimum gap, margin, result), `sync` (barrier reached and passed, with the observation that passed it).

With these, the questions in the brief have direct answers in the log: the `allocation` event says why an arm was chosen, the `arm_state` and `motion_blocked` events say why the other one waited, and `authorized_by_event` on each task names the game event that allowed the motion.

## 8. Acceptance tests for this design

All with fake arms and recorded frames, no hardware.

1. With the right arm's fake reading 2 s old, no left task is authorized, and the reason is shown.
2. With the right fake reading 60 counts from rest, no left task is authorized.
3. The same task event delivered twice creates one task and one set of commands.
4. A task planned on v27 is refused when the tracker is at v28.
5. A right arm that has not passed D2 is never allocated, and the log says why.
6. Two tasks that need the same zone never run at once. A task never holds one zone while waiting for another.
7. A stop on either fake arm sends `freeze` to every fake server with torque on.
8. The wall draw sequence (5.2) with fake arms: the left arm never moves while the right arm holds BUFFER, and the reverse.
9. Every task in a fake run has an `allocation` event, a `zone_granted` event, and an authorization that names the game event.
