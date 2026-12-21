# HuBot dashboard design

Audit date 2026-12-12. Third of three files. It covers the dashboard technology choice, the wireframe (deliverable 6), what each panel can really show, and the event and API schemas (deliverable 7). The controller it reads from is in `MAHJONG_EXECUTION_STATE_MACHINE.md`.

Nothing here is implemented.

**Updated after the requirement correction of 2026-12-12:** the dashboard must show both arms. The demo slice is now P0 and gains the both arm panels in section 10. Wireframe panel D becomes two columns (left arm, right arm) and a new panel G shows tasks, allocation and the buffer barrier.

## 1. Principles

1. **Read only.** The dashboard serves GET routes only. It has no connection to `arm_server.py` and no way to start motion. Pause, resume and recovery stay with the operator at the controller (SPACE and console lines).
2. **Shows real values only.** Every number on screen comes from the controller's log or state file, with the ID of the event that produced it. If the system cannot produce a field, the panel says "not available" and why.
3. **No hidden information.** Game panels read the tracker snapshot only: the robot's hand, discards and melds. In simulation the scene knows every tile (`identities` in `demos/left_arm_round.py`). The dashboard must never read the scene.
4. **Same view live and in replay.** The page reads files that the controller writes. Pointing it at an old run folder replays that run, with no hardware.

## 2. What already exists

| Piece | Where | Reuse |
|---|---|---|
| Operator view: overhead and wrist feeds, detections, projected jaw tip from measured joints, banner, prompt, torque, temperatures, auto return countdown | `compose()` in `scripts/grasp_tile.py`, drawn with its own `RealArmModel` (`grasp_tile.py:647`) | Write the composed image as a JPEG a few times a second. This gives most of the motion panel on day one |
| MJPEG streaming over the standard library HTTP server | `so101_workspace/scripts/camera_preview.py`, `jog_panel.py` routes `/cam/<n>/stream` | Copy the MJPEG handler |
| Single page served by the standard library server | `scripts/vr_teleop.py` with `scripts/vr/index.html` | Same pattern, but GET only |
| Game event log and replay | `demos/game_state.py` `replay_log()` (line 442) reads JSONL | The controller's `events.jsonl` keeps tracker events in a form it can read |
| Per run log | `events.json` in each run folder, written by `log()` (`grasp_tile.py:172`) | Replaced by append only JSONL. The current `log()` rewrites the whole file on every event |
| YOLO detector | `src/xlerobot_mahjong/yolo.py`, `projects/vision/weights/hubot_with_real2.pt` | Boxes, classes, confidence |
| Classical overhead detector | `scripts/detect_tile.py` `detect()` (line 61) | Table position and yaw for one tile |
| Zones | `TableZone` in `src/xlerobot_mahjong/claim_observation.py` | Discard zone overlays |
| Installed tools | Both venvs: no FastAPI, uvicorn, websockets, aiohttp, Flask or rerun. `sqlite3` present. Node v20 and npm present | See section 3 |

There is no web dashboard today. The OpenCV window is the only live display.

## 3. Technology choice

| Option | For | Against | Verdict |
|---|---|---|---|
| Standard library `http.server` (threaded), MJPEG, Server Sent Events with polled JSON as a fallback, one static HTML page with plain JavaScript | Three working servers in the repo already use it. No new dependency. Runs in either venv. Easy to keep GET only | Hand written page. No component library | **Use for the demo** |
| FastAPI, WebSocket, React and TypeScript | Good for a larger app. Typed API | Not installed. Adds a build step and new packages 9 days before the demo. Two way sockets invite controls on the page | After the demo, only if the page grows |
| JSONL vs SQLite for the log | JSONL: append only, readable after a crash, `replay_log` reads it. SQLite: queries | SQLite is not needed for one game | **JSONL.** Build a SQLite index later if replay needs search |
| MuJoCo for the robot view | `RealArmModel` already renders measured joints in `compose()`. A separate model instance avoids the 11/19 race between drawing and planning | Offscreen 3D rendering in the web page is extra work | Use the 2D overlay from `compose()` for the demo. 3D after the demo (audit L3) |

### Data flow

1. `turn_controller.py` appends to `RUN/events.jsonl`.
2. It writes `RUN/state.json` on every state change (write to a temporary file, then rename, so readers never see half a file).
3. It writes `RUN/frames/operator.jpg`, `overhead.jpg` and `wrist.jpg` at about 5 Hz the same way. The controller keeps sole ownership of the cameras.
4. `scripts/dashboard.py RUN` serves the page, the files, MJPEG made from the JPEGs, and an event stream that follows `events.jsonl`.
5. For replay, `scripts/dashboard.py --replay OLD_RUN` serves the same page with a time slider over the recorded events.

## 4. Wireframe (deliverable 6)

```
+--------------------------------------------------------------------------------------------------+
| HuBot  game g20261221a  turn 7  state v27  [ LIVE ]  controller: EXECUTE(DISCARD)  12:03:22.5     |
+------------------------------------------+-------------------------------------------------------+
| A. PERCEPTION                            | E. TURN AND MOTION PERMISSION                         |
| +--------------------------------------+ |  Whose turn      Seat 0 (robot)          tracker      |
| | overhead MJPEG                       | |  Phase           AWAITING_DISCARD                     |
| |  [5p 0.91] [ 9s 0.88]  zone outline  | |  Authorized by   e0027 DRAW_CONFIRMED 7m (camera)     |
| |  jaw tip (measured)  target (plan)   | |  Prev discard    verified obs-0398 (2 of 3, 0.93)     |
| +--------------------------------------+ |  Claim window    closed (e0026 NO_CLAIM)              |
| +-----------------+  frame age 0.31 s    |  Legal           yes                                  |
| | wrist MJPEG     |  after park  yes     |  State consistent yes                                 |
| +-----------------+  hands  NOT AVAILABLE|  Observation     fresh 0.31 s (limit 1.0)             |
| overlays [x]boxes [x]zones [x]jaw [ ]ids |  Target          slot 9, reach survey ok              |
|                                          |  Plan            ok                                   |
|                                          |  Controller      server ok, 41 C max, not frozen      |
|                                          |  Workspace       helper said clear at h0033           |
|                                          |  Emergency stop  not active                           |
|                                          |  MOTION          AUTHORIZED  a: ...DISCARD:slot9      |
|                                          |  Blocked because (none)                               |
+------------------------------------------+-------------------------------------------------------+
| B. GAME STATE (tracker only)             | C. DECISION d0012 (state v27)                         |
|  Robot hand  1m 2m 3m 5p 5p 6p 7p 9s ... |  can_hu: false                                        |
|  Discards  S0: 1z 9m   S1: 4s   S2: ...  |  rank  tile  shanten  unseen improving  reach  result |
|  Melds     S3: Pong 2p                   |   1    9s      1          18             ok    CHOSEN |
|  Unseen    (4 - visible) per face  [..]  |   2    1m      1          14             ok    fewer  |
|  Winds     NOT AVAILABLE (not tracked)   |   3    5p      2          22             ok    higher |
|  Pending   none                          |  sort key: (shanten, -improving, tile code)           |
|  Warnings  none                          |  hand value: NOT IMPLEMENTED  defense: NOT IMPLEMENTED|
+------------------------------------------+-------------------------------------------------------+
| D. MOTION   primitive DISCARD  step 4/9  retry 0                                                 |
|  joints  commanded goal [.. .. .. .. ..]   measured at end of last segment t=12:03:20.1 [.. ..]  |
|  gripper  raw 2268, contact at 2268        last reply ok        error  (none)                    |
+--------------------------------------------------------------------------------------------------+
| F. TIMELINE  [filter: all | game | perception | decision | motion | errors]          [< replay >] |
|  12:03:19.8  motion_authorized   a:...DISCARD:slot9   v27   ok                                   |
|  12:03:20.1  segment_done        measured q            v27   ok                                   |
|  12:03:22.5  primitive_step      lower to zone 4/9     v27   ok                                   |
+--------------------------------------------------------------------------------------------------+
```

The values in the wireframe are made up for layout only.

## 5. Panels and what each field can really show

Status words: **now** means the data exists in code today. **T07** means the controller in the roadmap produces it. **small** means a small change to existing code. **not available** is shown on screen with the reason.

### A. Live perception

| Field | Status | Source and notes |
|---|---|---|
| Camera feeds | now | `overhead_feed()`, `wrist_feed()` in `grasp_tile.py`. Served as MJPEG from the controller's JPEGs |
| Boxes, classes, confidence | now | YOLO (`yolo.py`). YOLO is one stage, so detection and class confidence are the same number. The classical detector gives boxes but no class |
| Tracked tile IDs | **not available** | Nothing tracks a tile across frames. `discard_watch.py` matches settled tables by class and position only. Post demo (audit L4) |
| Orientation | partial | `detect_tile.detect()` gives a yaw for one isolated tile (line 114). YOLO boxes are axis aligned, so no orientation for YOLO detections |
| Camera coordinates | pixels now | Box pixels. Metric camera coordinates from D435i depth are not wired in (`depth_alignment.py` exists, unused here) |
| Robot base coordinates | now for table plane | `TableView` (`detect_tile.py:35`) maps pixels to the marker frame on the tile top plane, then `RealArmModel.base` to the arm. `discard_watch.py` does the same for YOLO boxes |
| Grasp target | T07 | From the planner of each primitive. Logged with the authorization |
| Regions (hand, discard, wall, melds) | small | `TableZone` polygons for discard and meld areas. Rack slots from the reach survey (T03). No wall in Option A |
| Observation time and freshness | now | Feeds keep a capture time (`wait_newer`, `grasp_tile.py:283`). Show age and whether it is newer than the last park |
| Human workspace occupancy | **not available** | No detector. Show the helper's last `clear` line instead, labelled as a person's statement |
| Overlay toggles | page only | Client side, per overlay |

### B. Game state

| Field | Status | Source and notes |
|---|---|---|
| Current player, phase | now | `GameSnapshot.current_seat`, `phase` |
| Round and seat winds | **not available** | The tracker has no winds |
| Robot hand | now | `robot_hand` (unordered) |
| Rack slot map | T07 | The controller's `slot_map` (slot to face), shown under the hand with any mismatch against `robot_hand` highlighted |
| Visible discards, melds | now | `discards`, `melds` |
| Remaining tile estimate | now | 4 minus `visible_tile_counts()` per face. This counts unseen copies, which includes opponents' hidden tiles, and never names where they are |
| Claim window, pending responses | T07 | The tracker accepts the first claim. The controller's claim window (state machine row 5) holds the list of seats still to answer |
| Legal actions | small | No single function. Built from `can_hu`, `classify_claim`, and the response groups in `choose_response` |
| Consistency warnings | T07 | For example the rack count against `len(robot_hand)` |
| Uncertain observations | T07 | Draw reads under the confidence threshold, discard proposals flagged `expected` by `discard_watch.py` |

### C. Strategy and decision trace

The trace must be the output of the strategy call itself, saved when it was made. Nothing is computed again for display.

What the strategy really does (`src/xlerobot_mahjong/practice_strategy.py`):

1. `can_hu(snapshot)` (line 71). True or false.
2. `rank_discards(snapshot, candidates)` (line 94). For each distinct face in the hand, it removes one copy and computes two numbers:
   1. `shanten`, the steps to Hu after that discard (向聽數).
   2. `unseen_improving`, the number of unseen copies of every face that would lower the shanten (有效牌). Unseen means 4 minus the copies in the robot's hand, all discards and all melds.
3. Candidates are sorted by `(shanten, -unseen_improving, tile)`. The third key is the tile code in alphabetical order. It is only a tie breaker and has no game meaning. The panel shows that honestly.
4. In the round demo, the controller then walks the ranked list and takes the first face whose slot passes the reach and IK checks (`left_arm_round.py:807` onward). This step is part of the decision, so the trace includes it.

What the panel shows for each candidate: face, slots holding it, shanten, unseen improving count, the full sort key, rank, reach result, and the outcome.

How the rejection reason is made: from the first sort key that differs from the chosen candidate. For example "shanten 2, chosen has 1", or "14 improving tiles, chosen has 18", or "same score, later in tile order", or "not reachable from slot 12". No other text is written.

| Brief field | Status |
|---|---|
| Input snapshot | now, by state version and a copy in the decision event |
| Legal candidates | now, the distinct faces in the hand |
| Shanten, effective tiles, visible counts | now |
| Tile efficiency | same as the unseen improving count. There is no separate term |
| Expected hand value | **not implemented** (roadmap T20) |
| Defensive risk | **not implemented** (roadmap T20) |
| Individual scoring terms, final scores | now, the sort key is the whole score |
| Selected action, rejection reasons | now, as described above |
| Claim decisions | small change, after the demo (audit L1). `choose_response` (line 136) keeps only the best option. It must return every group it scored, including the averaged Kong replacement score. Robot claims are disabled for the demo, so this is not needed before 12/21 |

### D. Robot motion

| Field | Status | Source and notes |
|---|---|---|
| Commanded joints | T07 | The goal in each `move`, `traj` or `gripper` call |
| Measured joints | now, at segment ends | `pos` in every server reply. During a `move` there is no live reading, because any line sent to the server stops the move. Streaming gives a state line per tick when used. The panel labels each value "commanded" or "measured at t". It never draws a pose between them as if it were measured |
| End effector pose | now | Forward kinematics on the measured joints with a separate `RealArmModel` |
| Selected tile | T07 | Slot number from `slot_map` and its face. No tile ID exists |
| Target grasp pose, planned path | T07 | From the planner |
| Primitive and progress | small | The prompt text exists today. A step counter per primitive is new |
| Gripper state | now | Gripper raw and contact value from replies |
| Controller status, errors | now | Server replies (`ok`, `stop`, `contact`, `error`, `reason`) |
| Verification result, retry count | T07 | From VERIFY states and the action ledger |

### E. Turn and motion permission

Every row is a field of the latest `motion_authorized` or `motion_blocked` event (state machine section 5.2). The page does not compute any of it. If the newest authorization is older than the newest tracker event, the panel shows "stale, waiting for the controller" instead of a green light.

### F. Timeline and replay

The timeline lists `events.jsonl` with filters by source and status. Clicking an event shows its full JSON and selects the frames and state saved nearest to it. In replay, the same page steps through a finished run.

## 6. Event schema (deliverable 7)

One JSON object per line in `RUN/events.jsonl`. Lines are only ever appended.

```json
{
  "schema": 1,
  "n": 812,
  "wall_time": "2026-12-21T14:03:20.104+08:00",
  "mono_t": 611007.84,
  "game_id": "g20261221a",
  "turn_id": "g20261221a-t07",
  "state_version": 27,
  "observation_id": "obs-0412",
  "decision_id": "d0012",
  "action_id": "g20261221a:v27:e0027:DISCARD:slot9:r0",
  "source": "controller",
  "type": "motion_authorized",
  "status": "ok",
  "input": {},
  "output": {},
  "error": null
}
```

Field rules:

1. `n` counts lines in the file. `state_version` is the tracker's `sequence` at the time of the event.
2. Fields that do not apply are `null`, never left out.
3. `source` is one of `controller`, `tracker`, `perception`, `strategy`, `skill`, `arm`, `operator`, `helper`.
4. `status` is one of `ok`, `proposed`, `confirmed`, `rejected`, `blocked`, `failed`.
5. `error` is `null` or `{"kind": ..., "message": ..., "subsystem": ...}`. The subsystem lets a failed turn be traced to perception, strategy, planning, arm or person.
6. Tracker events are logged with their full `GameEvent` fields in `output`, so `replay_log()` in `demos/game_state.py` can rebuild the tracker from this file.

Event types, mapped to the brief's list:

| Brief event | `type` | Source |
|---|---|---|
| Tile detected | `detections` (one per read, not per tile) | perception |
| Tile tracking updated | not produced, no tracking | |
| Human discard proposed | `discard_proposed` (stage 2 only) | perception |
| Human discard verified | `tracker_event` with DISCARD_CONFIRMED and the helper line or accepted proposal as input | helper |
| Claim window opened, claim resolved | `claim_window_opened`, `claim_response`, `claim_resolved` | controller |
| Turn changed | `tracker_event` (any event that changes `current_seat`) | tracker |
| Legal actions calculated | `legal_actions` | controller |
| Strategy evaluated | `decision` with the full ranked list, reach results and the chosen face | strategy |
| Action selected | part of `decision` | strategy |
| Motion authorized or blocked | `motion_authorized`, `motion_blocked` | controller |
| Motion started | `primitive_started` | skill |
| Tile grasped, tile placed | `primitive_step` with the step name and the reply | skill |
| Action verified | `verify_result` | perception |
| Recovery triggered | `recovery`, `emergency_stop`, `paused`, `resumed` | controller, operator |
| Arm replies | `arm_reply` with `pos`, `ok` and any reason | arm |

## 7. HTTP routes (deliverable 7)

All GET. The server refuses every other method with 405.

| Route | Returns |
|---|---|
| `/` | The page |
| `/api/state` | Contents of `state.json`: controller state, public tracker snapshot, latest authorization, latest decision, arm status |
| `/api/events?after=N&limit=500` | Events after line N |
| `/api/events/stream` | Server Sent Events, one message per new line |
| `/api/decision/<decision_id>` | The decision event |
| `/video/operator.mjpg`, `/video/overhead.mjpg`, `/video/wrist.mjpg` | MJPEG made from the controller's JPEGs |
| `/api/runs`, `/api/runs/<run>/events` | Run list and events for replay |

`state.json` has this shape:

```json
{
  "state_version": 27,
  "controller_state": "EXECUTE",
  "primitive": "DISCARD",
  "game": {"current_seat": 0, "phase": "AWAITING_DISCARD", "robot_hand": ["1m", "2m"], "slot_map": {"1": "1m", "2": "2m"}, "discards": [[], [], [], []], "melds": [[], [], [], []], "unseen": {"1m": 2}},
  "claim_window": null,
  "authorization": {"event_n": 811, "authorized": true, "blocked_reasons": []},
  "decision_id": "d0012",
  "arm": {"last_reply_ok": true, "frozen": false, "max_temp_c": 41, "measured_q": {"t": 611007.2, "pos": {}}, "commanded_goal": {}},
  "frames": {"overhead_t": 611007.5, "wrist_t": 611007.5, "last_park_t": 611004.0}
}
```

Example values only. `game` is built from the tracker snapshot and nothing else.

Controls are not part of the demo slice. If a browser pause button is added later, it may only ask the controller to pause, which can only reduce motion. Resume, recovery and every motion stay at the controller's console.

## 8. Replay

1. `scripts/dashboard.py --replay RUN` serves a finished run with a slider over event numbers.
2. The tracker is rebuilt by feeding the logged tracker events to `GameStateTracker`, the way `replay_log()` does.
3. Frames saved during the run are shown next to the event closest in time. The demo slice keeps only the frames at each read and verification, not a full video.
4. Nothing in replay can open a camera or start the arm server.

## 9. Features, effort and acceptance

### Demo slice (audit C9 and dual arm DA20, **P0**, 12 h, no arm time)

| Feature | Effort | Acceptance |
|---|---|---|
| `dashboard.py` GET only server with `/`, `/api/state`, `/api/events`, SSE | 3 | A POST, PUT or DELETE gets 405. The process holds no serial port and no camera |
| MJPEG of the operator, overhead and wrist JPEGs | 1 | Each feed updates at least twice a second on the demo laptop. Shows the frame age |
| Permission panel | 2 | With the fake arm test suite, every `motion_blocked` reason appears on the page within 1 s of the event. A stale authorization is never shown as green |
| Decision panel | 2 | For 10 recorded decisions, every number on the page equals the logged `rank_discards` output. Rejection reasons match the first differing sort key |
| Timeline with filters | 2 | Every line of a test `events.jsonl` appears in order. Filters by source and status work |

### After the demo

| Feature | Effort | Acceptance |
|---|---|---|
| Replay UI (audit L2) | 6 | Any recorded run steps from start to end. The rebuilt tracker equals the run's final snapshot |
| MuJoCo 3D view with measured and commanded poses side by side (audit L3) | 8 | Measured pose matches the overhead image within a few millimetres at segment ends |
| Claim trace from `choose_response` (audit L1) | 2 | Every scored group appears with its score. The chosen one equals the function's return |
| Tile IDs and orientation on YOLO detections (audit L4) | 16 or more | Measured ID switches per minute on a recorded game |

## 10. Both arms (P0 for the demo)

The requirement says the dashboard must show the states, decisions, tasks, trajectories, dependencies and movement authorization of both arms. These additions do that. Every value comes from the coordinator's log or state file, as in the rest of this design.

### 10.1 Wireframe changes

```
+------------------------------------------------------------------------------------------------+
| D. MOTION                                                                                      |
|  LEFT  PARKED_SAFE (rest, torque off)    | RIGHT state EXECUTING R_PICK_DRAW step 3/6          |
|  commanded [..]  measured t=.. [..]      | commanded [..]  measured t=.. [..]                  |
|  tip xyz, gripper raw, temps             | tip xyz, gripper raw, temps                         |
|  twin: both models over the overhead image, measured poses solid, commanded goals outlined     |
+------------------------------------------------------------------------------------------------+
| G. TASKS AND COORDINATION                                                                      |
|  turn t07  v26   R_PICK_DRAW(right) --> [sync: buffer verified] --> L_FETCH_BUFFER(left) --> FLIP |
|  allocation al0031: right  (reach 4 deg, role table)   left waits: motion token held by right   |
|  zones: DRAW_SLOT right 12 s, BUFFER right 12 s     token: right     min planned gap 143 mm     |
+------------------------------------------------------------------------------------------------+
| E. PERMISSION   global AUTHORIZED   left BLOCKED (token held by right)   right AUTHORIZED       |
+------------------------------------------------------------------------------------------------+
```

Values are made up for layout only.

### 10.2 Fields

| Panel | Field | Source |
|---|---|---|
| D | State of each arm (IDLE, RESERVED, EXECUTING, VERIFYING, BLOCKED, RECOVERY, FAULT, STOPPED) | `arm_state` events |
| D | Commanded goal and measured joints per arm, each with its time | Server replies, `positions` |
| D | Tip pose per arm | Forward kinematics with `RealArmModel(arm=...)` on measured joints |
| D | Planned path per task and executed points (segment ends) | Plan logged at authorization, `pos` in replies |
| E | Global permission and one row per arm, each with its blocked reasons | `motion_authorized`, `motion_blocked` |
| G | Task chain of the current turn with prerequisites and status | Task ledger |
| G | Allocation per task: assigned arm, the checks for each arm, why the other arm waits | `allocation` events |
| G | Synchronization: the buffer barrier, with the observation that passed it | `sync` events |
| G | Zones and the motion token: holder and time held | `zone_granted`, `zone_released` |
| G | Collision margins: smallest planned gap between the arms and smallest clearance over the rack per task | `path_check` events |
| F | Filters for the new event types | |

### 10.3 Acceptance

1. Replaying a fake two arm run shows, for every task, the assigned arm, the allocation reason, the authorizing game event and the barrier that preceded it.
2. While one fake arm executes, the other arm's row shows BLOCKED with "motion token held by" the active arm.
3. Measured and commanded values are never drawn in the same style.

