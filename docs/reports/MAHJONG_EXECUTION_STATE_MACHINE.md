# HuBot execution state machine

Audit date 2026-12-12. Second of three files. The evidence for the current behaviour is in `MAHJONG_TURN_CONTROL_AUDIT.md`. This file covers deliverables 3, 4, 8 and 9: the controller states, the transition table, motion authorization, and safety and recovery.

This is a design. Nothing here is implemented.

**Updated after the requirement correction of 2026-12-12:** both arms take part in every robot turn. Every primitive has an assigned arm, the draw passes through the right arm and the buffer, and stops cover both arms. The dual arm details (arm states, zones, allocation) are in `MAHJONG_DUAL_ARM_ARCHITECTURE.md`. This file keeps the game level controller. It is the design for roadmap task T07 (`scripts/turn_controller.py`), not a second controller.

## 1. Design rules

1. **One record of the game.** `GameStateTracker` (`src/xlerobot_mahjong/game_state.py`) stays the only record of whose turn it is and what phase the game is in. The state machine owns only execution state: which primitive is running, what was verified, and whether motion is allowed.
2. **The turn advances only on a confirmed game event.** A tracker event is applied only after a verification passes or the helper confirms. A motor command, or the reply to one, never changes the game.
3. **Authorize before every motion primitive.** Not once per turn. Each primitive is one authorized action with its own ID.
4. **Timeouts never advance the game.** A timeout can only pause, hold, or ask a person. A claim window never passes by itself.
5. **One owner of both arms.** The controller is the only process connected to either arm's `arm_server.py`, one server per arm. The dashboard and every other process are read only.
6. **One arm moves at a time.** A single motion token. Between its tasks, each arm rests at its rest pose with torque off. That pose is checked with a fresh `positions` reading before the other arm is authorized.
7. **Every primitive ends parked.** Each motion primitive finishes at a parked pose outside the overhead camera's view, so the next read sees the table.
8. **The controller owns a slot map.** The tracker's `robot_hand` is an unordered tuple, and the simulation found slots from ground truth. The controller keeps `slot_map` (slot number to face) as execution state:
   1. It is set at INITIALIZING from an ordered opening hand. Either the `--hand` order must match the physical rack from left to right (a T00 rule), or a T04 rack read gives the order.
   2. INSERT_17, DISCARD and CLOSE_GAP update it, and only after their CHECK passes.
   3. The consistency check compares the faces in `slot_map` with `robot_hand` as multisets, not just their counts.

## 2. Simplified states

The brief's candidate states were merged where Option A does not need them. The right column maps them to the T07 names in the roadmap.

| State | Meaning | Brief's candidate states | T07 name | Motion permitted |
|---|---|---|---|---|
| INITIALIZING | Load config, start both arm servers, home both arms, enter the opening hand, check cameras | INITIALIZING | | Only the homing move, after the operator confirms |
| WAIT_HUMAN | A human seat is drawing or discarding. The helper types what happened | WAIT_FOR_HUMAN_ACTION, VERIFY_HUMAN_DISCARD | AWAIT_OPPONENTS | No |
| CLAIM_WINDOW | A discard is waiting for responses from every other seat | RESOLVE_CLAIMS | AWAIT_OPPONENTS | No |
| HANDS_IN | Robot's turn to draw. The helper places the tile face down inside the draw slot outline | WAIT_FOR_ROBOT_ACTION, ROBOT_DRAW | AWAIT_DRAW | No |
| VERIFY_BUFFER | Both arms parked. The overhead camera checks that the draw slot is empty and one tile is inside the buffer outline. This is the barrier between the arms | (new) | | No |
| AUTHORIZE(P) | Check all three gates for primitive P | WAIT_FOR_MOTION_PERMISSION, PLAN_MOTION | | No |
| EXECUTE(P) | Run primitive P through its assigned arm's server | EXECUTE_MOTION | R_PICK_DRAW, L_FETCH_BUFFER, FLIP, INSERT_17, DISCARD, CLOSE_GAP, HU_REVEAL | **Yes, only here, one arm** |
| CHECK(P) | Read the server reply and the skill's own checks | VERIFY_ACTION (motion part) | | No |
| READ_DRAW | Read the drawn tile with both arms parked | VERIFY_DRAW | READ | No |
| DECIDE | `can_hu`, then `rank_discards` filtered by reach | UPDATE_HAND, EVALUATE_LEGAL_ACTIONS, SELECT_ACTION | DECIDE | No |
| VERIFY_DISCARD | Check the discard zone with both arms parked (T08) | VERIFY_ACTION (game part) | VERIFY | No |
| CONFIRM(E) | Apply one tracker event E | | CONFIRM | No |
| PAUSED | Operator pause or a blocked step. The arm holds or is parked | PAUSED | | No |
| EMERGENCY_STOP | A stop, contact or fault on either arm froze both arms | EMERGENCY_STOP | | No. Only `r` or `h` from the operator, per arm |
| RECOVERY | A person decides how to continue | RECOVERY | | Only a recovery primitive, which goes through AUTHORIZE |
| HAND_COMPLETE | The tracker phase is ENDED | HAND_COMPLETE | | Only parking, after the operator confirms |

Primitives P for the demo, with their arms:

| Primitive | Arm | Source |
|---|---|---|
| `R_PICK_DRAW` (draw slot to buffer). Fallback `R_PUSH_DRAW` | right | DA8, DA21 in the dual arm roadmap |
| `L_FETCH_BUFFER` (buffer to flip spot) | left | existing `stand_tile.fetch` |
| `FLIP` | left | existing hang flip, T11 |
| `INSERT_17`, `CLOSE_GAP` | left | T06 |
| `DISCARD` | left | T05 |
| `HU_REVEAL_LEFT`, then `HU_REVEAL_RIGHT` (slots 10 to 12) | left, then right | T09, DA19 |
| `HOME` | either | recovery and the end |

**Proposed change to the roadmap's T07 order.** CLOSE_GAP runs before VERIFY_DISCARD, not after CONFIRM. The arm then parks once, the discard is checked with the arm out of view, and the claim window opens only when the arm is parked and idle, so humans may reach for the discard safely. It also keeps INSERT_17, DISCARD and CLOSE_GAP on one tracker sequence value, which the authorization in section 5 relies on. `MAHJONG_DEMO_ROADMAP.md` still shows the old order until the team accepts this.

## 3. State diagram

```mermaid
stateDiagram-v2
    [*] --> INITIALIZING
    INITIALIZING --> WAIT_HUMAN: hand started, next seat is human
    INITIALIZING --> HANDS_IN: hand started, robot draws first

    WAIT_HUMAN --> CLAIM_WINDOW: helper line discard X confirmed
    CLAIM_WINDOW --> WAIT_HUMAN: all responses in, next seat human or a human claimed
    CLAIM_WINDOW --> HANDS_IN: all pass, robot is next
    CLAIM_WINDOW --> ROBOT_HU: robot Hu on the discard (only if enabled)
    CLAIM_WINDOW --> ROBOT_CLAIM: robot Pong, Chi or Kong (disabled for the demo)

    HANDS_IN --> EXEC_R_PICK: helper line clear, all gates pass for the right arm
    EXEC_R_PICK --> VERIFY_BUFFER: right reply ok and parked
    VERIFY_BUFFER --> EXEC_FLIP: tile on the buffer, all gates pass for the left arm (fetch, then flip)
    EXEC_FLIP --> READ_DRAW: reply ok and parked
    READ_DRAW --> DECIDE: face read and DRAW_CONFIRMED
    DECIDE --> ROBOT_HU: can_hu
    DECIDE --> ROBOT_DISCARD: best reachable discard chosen

    state ROBOT_DISCARD {
        [*] --> INSERT_17: discard is not the drawn tile
        [*] --> DISCARD: discard is the drawn tile
        INSERT_17 --> DISCARD
        DISCARD --> CLOSE_GAP: gap to fill
        DISCARD --> [*]: no gap
        CLOSE_GAP --> [*]
    }
    ROBOT_DISCARD --> VERIFY_DISCARD: every primitive authorized, ok and parked
    VERIFY_DISCARD --> CLAIM_WINDOW: face in zone, DISCARD_CONFIRMED

    ROBOT_HU --> HAND_COMPLETE: HU_CONFIRMED and reveal done

    EXEC_R_PICK --> EMERGENCY_STOP: stop, contact or fault
    VERIFY_BUFFER --> RECOVERY: no tile on the buffer
    EXEC_FLIP --> EMERGENCY_STOP: stop, contact or fault
    ROBOT_DISCARD --> EMERGENCY_STOP: stop, contact or fault
    EMERGENCY_STOP --> RECOVERY: operator r or h
    READ_DRAW --> RECOVERY: no read and helper unsure
    VERIFY_DISCARD --> RECOVERY: wrong face or outside zone
    RECOVERY --> HANDS_IN: table fixed, redo the turn from the draw
    RECOVERY --> VERIFY_DISCARD: table fixed, check again
    RECOVERY --> PAUSED: operator pause
    PAUSED --> RECOVERY: operator resume
    HAND_COMPLETE --> [*]
```

Each motion state in the diagram is the AUTHORIZE, EXECUTE and CHECK cycle of section 4.2. PAUSED can be entered from any state by the operator. The arrows into PAUSED from every state are left out for readability.

## 4. Transition table (deliverable 4)

### 4.1 Game level transitions

| # | From | Trigger | Preconditions | State changes | Timeout | Failure handling | Motion |
|---|---|---|---|---|---|---|---|
| 1 | INITIALIZING | Operator confirms the opening hand at the console | Server hello ok, temperatures below the 55 °C limit, both cameras give frames, tracker accepts HAND_STARTED with 16 faces | Tracker HAND_STARTED. New `game_id`. `slot_map` set from the ordered hand | None | Any check fails: stay, show the reason | Homing only, after a separate operator key |
| 2 | INITIALIZING | Tracker says robot draws first | Transition 1 done | Go to HANDS_IN | None | | No |
| 3 | WAIT_HUMAN | Helper line `draw` | Tracker phase AWAITING_DRAW for that seat | Tracker DRAW_CONFIRMED (seat, no face) | None | Tracker refuses: show the reason, no change | No |
| 4 | WAIT_HUMAN | Helper line `discard X` (or an accepted stage 2 proposal) | Phase AWAITING_DISCARD for that seat | Tracker DISCARD_CONFIRMED. Open the claim window with a list of seats still to answer | None | Refused: show the reason | No |
| 5 | CLAIM_WINDOW | A response for one seat (`pass 2`, `pong 3`, `hu 1`) or `all pass` | Seat not yet answered. Claim is legal by `classify_claim`, seat rules and meld limits. The robot's own response comes from `can_hu` and `choose_response` | Record the response. Nothing is sent to the tracker yet | **None. Never passes automatically** | Illegal response: refused with the reason | No |
| 6 | CLAIM_WINDOW | Last response recorded | Every other seat answered | Resolve by priority: Hu, then Pong or Kong, then Chi. Ties between Hu callers use the order agreed in T00. Apply one event: the winning claim, HU_CONFIRMED, or NO_CLAIM_CONFIRMED naming the discarding seat | None | Tracker refuses: PAUSED with the reason | No |
| 7 | CLAIM_WINDOW | Resolution gives the robot's turn to draw | Phase AWAITING_DRAW, current seat is the robot | Go to HANDS_IN. Show "place the draw" | None | | No |
| 8 | CLAIM_WINDOW | Robot Hu wins the resolution | Enabled in the demo script, T09 accepted | HU_CONFIRMED with the discard as source. Go to ROBOT_HU | None | | No (motion is in ROBOT_HU) |
| 9 | CLAIM_WINDOW | Robot Pong, Chi or Kong wins | **Disabled for the demo.** Needs T14 | Claim event, then the robot must discard: DECIDE uses `ResponseDecision.next_discard` | None | | No |
| 10 | HANDS_IN | Helper line `clear` | Both arms parked. The line arrived after HANDS_IN was entered | Hands clear time recorded. Go to AUTHORIZE(R_PICK_DRAW) | None, shows "waiting for the helper" after 60 s | | No |
| 10a | VERIFY_BUFFER | 2 of 3 fresh frames: draw slot empty, one tile inside the buffer outline | Right arm reply ok and parked, frames newer than its park | Log a `sync` event naming the observation. Go to AUTHORIZE(L_FETCH_BUFFER), then FLIP | 3 s, then ask the helper | Tile missing or outside: RECOVERY, the helper places it on the buffer | No |
| 11 | READ_DRAW | 2 of 3 fresh frames agree on one face at conf ≥ 0.4 (T04), or the helper types the face | Frames taken after both arms parked, each at most 1.0 s old | Tracker DRAW_CONFIRMED(face) for the robot | 3 s for the camera, then ask the helper | Helper unsure: RECOVERY | No |
| 12 | DECIDE | Draw confirmed | Tracker phase AWAITING_DISCARD for the robot | Store the decision record (section 6 of the dashboard file) with `decision_id`. Bind it to the tracker's `sequence` | None | No reachable candidate: PAUSED | No |
| 13 | DECIDE | `can_hu` true | | HU_CONFIRMED with the draw as source. Go to ROBOT_HU | None | | No |
| 14 | VERIFY_DISCARD | 2 of 3 fresh frames show the chosen face inside the robot's discard zone at conf ≥ 0.4 (T08) | Frames newer than the last park, each at most 1.0 s old | Tracker DISCARD_CONFIRMED(face). Open the claim window | 3 s, then ask the helper | Wrong face or outside the zone: RECOVERY | No |
| 15 | ROBOT_HU | Reveal primitive done | Tracker phase ENDED | HAND_COMPLETE | Primitive budget | Reveal fails: RECOVERY, the helper finishes the reveal by hand | Yes, in EXECUTE(HU_REVEAL) |
| 16 | any | Tracker phase becomes ENDED | | HAND_COMPLETE | | | No |

Why Hu is confirmed before the reveal (rows 8 and 13): Hu is a game fact decided from a verified hand. The reveal only shows it. If the reveal fails, the game result still stands and the helper turns the tiles by hand.

### 4.2 Motion level transitions, the same for every primitive

| # | From | Trigger | Preconditions | State changes | Timeout | Failure handling | Motion |
|---|---|---|---|---|---|---|---|
| M1 | previous state | Next primitive P needed | | Bind P to the current tracker `sequence`, its authorizing event and, if any, the decision. Make `action_id` from `(game_id, state_version, authorized_by_event, P, target, retry)`. Go to AUTHORIZE(P) | | | No |
| M2 | AUTHORIZE(P) | All three gates pass (section 5) | `action_id` not in the ledger. Tracker `sequence` equals the decision's `state_version` | Write `motion_authorized` with every check. Add `action_id` to the ledger as `started`. Go to EXECUTE(P) | Evaluated at once | | No |
| M3 | AUTHORIZE(P) | Any gate fails | | Write `motion_blocked` with every failed check. Stay | Shows "blocked" to the operator after 30 s. Never proceeds by itself | Checked again on every new input event. Operator may pause | No |
| M4 | EXECUTE(P) | Every server reply ok, and the skill's own checks pass | | Ledger `executed`. Go to CHECK(P) | Primitive budget: until T10 measures it, 120 s. Afterwards twice the slowest measured trial | Budget exceeded: send stop, go to EMERGENCY_STOP | **Yes** |
| M5 | EXECUTE(P) | A reply with `ok: false` (stop, contact, tracking, range, exception), operator SPACE, operator pause, or a monitor condition (section 5.4) | | This arm frozen by its server, and `freeze` sent to the other arm's server. Ledger `failed`. Go to EMERGENCY_STOP | | | Stops |
| M6 | CHECK(P) | Arm parked and the skill's success checks hold | | Update `slot_map` for INSERT_17, DISCARD and CLOSE_GAP. Next primitive (M1), or the next verification state | | Check fails: RECOVERY, `slot_map` unchanged | No |
| M7 | EMERGENCY_STOP | Operator `h` (return) or `r` (release, after supporting the arm) | Operator at the arm | HOME is a recovery primitive with a new `action_id`, through AUTHORIZE | Existing server rules hold (section 7) | | Only the chosen recovery motion |
| M8 | RECOVERY | Operator chooses: redo the step, helper fixes the table and types what is true, or end the hand | Table matches the tracker again, as confirmed by the helper or the camera | A redo gets a **new** `action_id` with a retry count. The old one stays `failed` in the ledger | None | | Only after AUTHORIZE |
| M9 | any | Operator pause key | | PAUSED. If moving, send stop first | None | | No |
| M10 | PAUSED | Operator resume at the console (never from the browser) | | Back to the state before the pause. Any motion step starts again at AUTHORIZE | None | | No |

## 5. Motion authorization logic (deliverable 8)

### 5.1 Three gates, all required

The controller computes one authorization record before every primitive. The dashboard only shows it.

**Binding.** Each action is bound, when it is planned, to the tracker `sequence` at that moment and to the tracker event that allowed it (`authorized_by_event`). `decision_id` is filled only for primitives that follow DECIDE.

**Gate 1. Rules (is the action legal?)**

| Primitive | Required tracker state | Authorizing event | Decision |
|---|---|---|---|
| R_PICK_DRAW, L_FETCH_BUFFER, FLIP | AWAITING_DRAW, current seat is the robot | The event that gave the robot its draw (for example NO_CLAIM_CONFIRMED) | none |
| INSERT_17, DISCARD, CLOSE_GAP | AWAITING_DISCARD, current seat is the robot, the face is in `robot_hand` | DRAW_CONFIRMED for the robot | required |
| HU_REVEAL_LEFT, HU_REVEAL_RIGHT | ENDED, and `win` is the robot's HU_CONFIRMED | HU_CONFIRMED | required |
| HOME | not checked. HOME only moves toward rest, so it checks Gate 3 only | none | none |

For every primitive except HOME, the tracker `sequence` must still equal the bound value (compare and set). Any event applied since then blocks the action. Because the three rack primitives all run before DISCARD_CONFIRMED, they share one sequence value.

**Gate 2. Perception and state (does what we see support it?)**

1. The previous primitive in this turn is `executed` and its CHECK passed.
2. The last required verification passed (draw read for DISCARD, discard verified before the claim window).
3. The observations used are fresh: taken after the arm last parked, and at most 1.0 s old. The 1.0 s value matches `STALE_S` in `scripts/capture_yolo_dataset.py:44`. The capture threads already offer `wait_newer(t)` (`grasp_tile.py:283`).
4. The target is located: the `slot_map` entry holds the face to move, the slot is in the reach survey (T03), and, where used, the wrist alignment is within its tolerance.
5. No open consistency warning: the faces in `slot_map` equal `robot_hand` as a multiset (plus the drawn tile at the flip spot or in slot 17 during a turn).

**Gate 3. Physical permission (may the arm move now?)**

1. The assigned arm's server is connected, its last reply was ok, and neither arm is frozen.
2. The assigned arm holds the motion token. The other arm has torque off, and its `positions` reading is less than 1 s old and within 40 counts of its rest pose.
3. The plan keeps at least 80 mm from the other arm's measured pose (`gap_between`, DA17) and at least 50 mm above the standing rack (DA16).
4. Motor temperatures on both arms are below 55 °C (`TEMP_LIMIT_C`).
5. The plan passes the planner checks (IK, ranges, path) before anything is sent.
6. The helper's last `clear` line is newer than the last time the helper had to touch the table (HANDS_IN, RECOVERY).
7. Not paused, and no stop requested.
8. The operator is present. For the demo this is a rule, not a sensor.

**What does not count as a gate.** An RGB hand detector is not a safety system. If one is added later (L5), it may only request a stop. It may never grant permission.

### 5.2 Authorization record

```json
{
  "type": "motion_authorized",
  "action_id": "g20261221a:v27:e0027:DISCARD:slot9:r0",
  "primitive": "DISCARD",
  "state_version": 27,
  "authorized_by_event": "e0027",
  "decision_id": "d0012",
  "gates": {
    "rules":      {"ok": true,  "checks": {"phase": "AWAITING_DISCARD", "seat_is_robot": true, "tile_in_hand": true, "slot_map_face": "9s", "sequence_matches": true}},
    "perception": {"ok": true,  "checks": {"previous_step_verified": true, "draw_read": "obs-0412", "frame_age_s": 0.31, "after_park": true, "target_located": true, "consistency_warnings": []}},
    "physical":   {"ok": true,  "checks": {"server_ok": true, "frozen": false, "max_temp_c": 41, "plan_ok": true, "hands_clear_line": "h0033", "paused": false, "stop_requested": false}}
  },
  "authorized": true,
  "blocked_reasons": []
}
```

The values above are examples. When any check fails, `type` is `motion_blocked`, `authorized` is false, and `blocked_reasons` lists each failed check in plain words, for example `"frame is 2.4 s old, limit 1.0 s"`.

### 5.3 Sketch

```python
def authorize(ctrl, step):
    # step was planned with: primitive, target, state_version, authorized_by_event, decision_id (or None), retry
    snap = ctrl.tracker.snapshot()
    action_id = f"{ctrl.game_id}:v{step.state_version}:{step.authorized_by_event}:{step.primitive}:{step.target}:r{step.retry}"
    reasons = []
    if action_id in ctrl.ledger:
        reasons.append(f"action {action_id} already {ctrl.ledger[action_id]}")
    if step.primitive != "HOME" and snap.sequence != step.state_version:
        reasons.append(f"game changed since this step was planned ({snap.sequence} != {step.state_version})")
    if step.primitive != "HOME":
        reasons += rules_gate(snap, step)          # the table above
        reasons += perception_gate(ctrl, step)     # HOME skips gates 1 and 2: it runs after failures
    reasons += physical_gate(ctrl, step)
    ctrl.log("motion_blocked" if reasons else "motion_authorized", action_id=action_id, blocked_reasons=reasons)
    if not reasons:
        ctrl.ledger[action_id] = "started"     # written to events.jsonl before the first command is sent
    return not reasons, action_id
```

### 5.4 Monitoring during execution

1. **Already in the server, every tick.** Tracking error, reviewed ranges, `max_move_raw`, contact on slow descents, the 100 ms stream watchdog. Any of them freezes the arm.
2. **Already in the skills.** SPACE stop. Temperature checks at prompts.
3. **New in the controller.** The primitive budget (M4). The pause key. A check that the arm server process is still alive.
4. **Limit of what can be monitored.** During a `move`, the controller cannot ask for positions, because any line it sends stops the move. Measured joints arrive only with the reply at the end of the segment. Streaming sends state every tick, but only when `stream_start` is used.

## 6. Duplicate prevention

1. **Action ledger.** Every `action_id` is recorded as `started` in `events.jsonl` before the first command is sent. An action ID that is already in the ledger is refused, whatever its status. A retry is a new action with a retry count.
2. **Compare and set on the game state.** Each action carries the tracker `sequence` it was decided on. If any tracker event arrives in between, the action is refused. The tracker itself already requires each event's sequence to be exactly the next one (`game_state.py:147`).
3. **Idempotent game events.** The tracker ignores a repeated event ID and refuses a conflicting one (`game_state.py:142`). Camera proposals carry the observation ID, so the same settled table can never produce two events.
4. **Fresh keys only.** A key or console line counts only if it arrived after the prompt or state that asks for it (checklist item C3 in the audit file). This fixes the stale `c` problem.
5. **No motion from observations alone.** A camera observation can only lead to a game event, through a verification state or the helper. Motion is planned only from the decision bound to that event.

## 7. Timeouts

| Where | Value | Source | Effect |
|---|---|---|---|
| Stretched pose waiting at a prompt | 120 s | `HOLD_LIMIT_S`, `grasp_tile.py:58` | Existing auto return home. The one timed motion, and it only moves toward rest |
| Motor temperature | 55 °C, checked every 10 s at prompts | `TEMP_LIMIT_C`, `grasp_tile.py:59` | Stop and return |
| Stream watchdog | 100 ms | `configs/motion.json:85` | Brake to a stop |
| VR pose staleness | 0.25 s | `vr_teleop.py:57` | Hold (not used in the demo) |
| Controller lost | 15 s hold, then torque off | `arm_server.py:416` | **The arm drops.** Support it |
| Primitive budget (new) | 120 s until T10 measures it | this design | Stop, EMERGENCY_STOP |
| Camera read and verify (new) | 3 s | this design | Ask the helper |
| Claim window, human turns, HANDS_IN | none | this design | Waits for people |

## 8. Safety and recovery requirements (deliverable 9)

### 8.1 Requirements

1. **R1.** Only `turn_controller.py` connects to the two `arm_server.py` processes during the demo. The jog panel and VR teleop are not started. `ArmClient` pins its arm and checks the arm named in the hello reply (DA1).
2. **R2.** No `--auto` and no `--loop` during the demo (audit C2).
3. **R3.** The helper's hands are in the workspace only in HANDS_IN, RECOVERY and PAUSED, with both arms parked. The demo script (T00) says so, and the helper ends each with the `clear` line.
4. **R4.** Humans touch their own discards and claims only while the dashboard or console shows WAIT_HUMAN or CLAIM_WINDOW. The arm is parked and idle in both.
5. **R5.** The operator stays at the keyboard with SPACE in reach for the whole demo. SPACE is the main stop.
6. **R6.** The team decides on a hardware cut of the servo supply (audit C11). Cutting power drops the arm, so SPACE comes first.
7. **R7.** Anyone releasing torque supports the arm first, including after a controller crash (15 s).
8. **R8.** Speeds and limits stay as approved in `configs/motion.json`. Nothing in this design changes them.
9. **R9.** Every failure leaves the tracker unchanged until a person confirms what is true on the table.
10. **R10.** Every motion has an `action_id` in the log, with the authorization record that allowed it.

### 8.2 Recovery by failure

| Failure | Detected by | Arm | Game state | Recovery |
|---|---|---|---|---|
| Stop pressed or contact during a move | Server reply `ok: false` | Frozen, holding | Unchanged | Operator `h` or `r`. Helper puts the tile where it belongs and types what is true. Redo the primitive with a new action ID |
| Tile dropped in transit | CHECK (gripper reply, skill check) or the operator | Holding or parked | Unchanged | Helper places the tile at the start spot of the primitive. Redo |
| Draw not readable | READ_DRAW timeout | Parked | Unchanged | Helper types the face |
| Discard outside the zone or wrong face | VERIFY_DISCARD | Parked | Unchanged | Helper moves the tile and confirms, or the turn is redone |
| Rack and tracked hand disagree | `slot_map` against `robot_hand`, or the operator | Parked | Unchanged | Helper fixes the rack and types the slot order. Robot turn redone from DECIDE |
| Overheating | Temperature check | Returns home | Unchanged | Wait to cool, then resume |
| Controller crash | Server hold message | Holds 15 s, then drops | Last JSONL line | Support the arm. Restart the controller and replay `events.jsonl` to rebuild the tracker |
| Camera lost | No new frames | Parked | Unchanged | Helper confirms by hand until it returns |
| Helper types an illegal event | Tracker refuses | Parked | Unchanged | Type it again |

## 9. Acceptance tests

All run with `FakeClient` from `tests/test_grasp_flow.py` and recorded frames. No arm moves.

1. A full Option A script runs from the opening hand to Hu with the fake arm, including FLIP (no decision) and HU_REVEAL (after HU_CONFIRMED).
2. No motion command is sent in WAIT_HUMAN, CLAIM_WINDOW, HANDS_IN, READ_DRAW, DECIDE, VERIFY_DISCARD, PAUSED or RECOVERY.
3. The same discard proposal delivered three times creates one tracker event and no motion.
4. A tracker event inserted between DECIDE and EXECUTE blocks the action with the reason "game changed since this step was planned".
5. Replaying a `started` action ID is refused.
6. A reply with `ok: false` leaves the tracker unchanged and reaches EMERGENCY_STOP.
7. A claim window with no responses is still open after 10 minutes of fake time.
8. Seat 2 Pong and seat 3 Hu on one discard resolve to Hu.
9. A frame older than the last park is refused by READ_DRAW and VERIFY_DISCARD.
10. Two `c` keys queued before a prompt pass only that one prompt.
11. Rebuilding the tracker from `events.jsonl` after a simulated crash gives the same snapshot.
12. One real dry run with both arms in the air walks every state (roadmap T07 acceptance). This needs separate approval to move the arms.
13. With fake arms, no left arm command is sent while the right arm is away from its park pose or its reading is older than 1 s, and the reverse.
14. A stop on either fake arm sends `freeze` to both fake servers.
15. L_FETCH_BUFFER is never authorized before a `sync` event from VERIFY_BUFFER for the same turn.
