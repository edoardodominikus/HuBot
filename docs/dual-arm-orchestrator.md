# Dual arm orchestrator: design proposal

Status: proposal, 2026-12-09. Nothing here is built yet. Every hardware step below still needs the operator's approval before it runs.

## Goal

Play a full robot turn on the real table with both SO-101 arms: draw, flip, read, flower handling, discard, and the hu reveal. The two arms must never collide, and one stop must stop both.

## What exists today

1. **One arm skills on the real left arm.** `scripts/grasp_tile.py` (pick), `scripts/stand_tile.py` (relocate, stand up) and `scripts/flip_tile.py` (hang flip). Each is a standalone program with its own window, keyboard gates and a single `ArmClient`.
2. **An arm server per arm.** `so101_workspace/scripts/arm_server.py --arm left|right` is the only process that talks to that arm's motors. It reads one JSON command per line (`move`, `traj`, `stream_start`, `gripper`, `freeze`, `release`, `positions`) and enforces that arm's approved limits from its own `motion.json`: joint ranges, speed, tracking, watchdog.
3. **One process driving two servers.** `scripts/vr_teleop.py` already starts both servers and checks, every tick, that the two arms' bodies stay at least 80 mm apart (`gap_between`). A stop holds both arms.
4. **Two arms in simulation.** `demos/two_arm_round.py` moves both arms in the same physics steps (`run_parallel`). Each arm has its own queue of moves. The hu work is split by zone, and both arms move the same way so they never close in.
5. **Tested and rejected.** Handing a tile from one arm to the other is impossible with the 5 joint wrist on a 30 mm tile (IK check, 2026-11-27). Each tile stays with one arm from pick to release.

## Decision: one orchestrator, two arm servers

```mermaid
flowchart LR
  CAM["Cameras\nD435i overhead, two wrist cams"] --> PER["Perception\nYOLO + tile pose"]
  PER --> ORC
  subgraph ORC["Orchestrator (one process)"]
    GS["Game state\nhand, wall, discards"] --> PLAN["Turn planner\nrules, choose skill"]
    PLAN --> SCH["Scheduler\nassign arm, zone locks"]
    SCH --> CHK["Path check\nagainst the other arm"]
  end
  CHK --> LS["arm_server --arm left"]
  CHK --> RS["arm_server --arm right"]
  LS --> LA["Left SO-101"]
  RS --> RA["Right SO-101"]
  STOP["Stop key / E-stop"] --> ORC
```

One process owns everything that is shared:

1. **Game state.** Which tile is where. Updated only after a verified outcome.
2. **The camera view.** Both arms affect what the overhead camera can see.
3. **The schedule.** Which arm does which skill, and when.
4. **Collision avoidance.** Each arm server knows only its own arm. Only the orchestrator knows both arms' positions and plans.

The arm servers stay as they are. They execute commands and enforce their own limits. The orchestrator adds the rules between the arms, so it can only make motion more restricted, never less.

Why not two independent programs, one per arm? They would have to share the table state and negotiate space with each other. That means two copies of the same truth, which drift apart. One process with one clock is simpler to reason about and to stop.

## Zones and locks

The table near the robot is split into zones. Bases are at (-253, +170) mm (left) and (-254, -175) mm (right), table frame, so they are about 345 mm apart.

| Zone | Owner | Contents |
|---|---|---|
| Left work zone | left only | flip spot (-82, +210) mm, left wall end |
| Right work zone | right only | right wall end, right corner park |
| Hand row | shared, locked | the 17 upright hand slots between the arms |
| Centre | shared, locked | discard row, flower area |
| Park poses | per arm | out of the overhead camera view |

Rules:

1. An arm may enter a shared zone only while it holds that zone's lock. The orchestrator grants locks. One holder at a time.
2. The other arm parks or works inside its own zone while the lock is held.
3. Two arms move at the same time only when their zones do not overlap. The hu is the planned exception: both arms work in the hand row, split by slot (as in the sim), and move in the same direction.
4. A lock is released only after the arm has left the zone and reported its position.

## Path check between arms

Before the orchestrator sends a move, it checks the whole planned path against the other arm. The check uses both fitted arm models (`real_arm_model.py`, both joint maps) and a minimum gap between any two bodies (teleop uses 80 mm).

**A moving arm is not exactly on its plan.** The servers stop an arm only when a joint falls behind its goal by more than the tracking limit: 60 + 0.4 × speed counts, with shoulder_lift 100 and elbow 110. Model estimate for the left arm (2026-12-09):

| Pose | Jaw offset, lift and elbow at 80% of their limit (seen in real runs) | Jaw offset, all joints at their limit |
|---|---|---|
| Rest (250 mm reach) | 63 mm | 109 mm (123 at 200 counts/s) |
| Flip hover (175 mm) | 39 mm | 75 mm (88) |
| Flip pinch (171 mm) | 54 mm | 96 mm (110) |

So checking against the point the arm *should* be at now is not safe. The lag is mostly along the path, though: a lagging arm sits where its plan was a moment ago. The rule is therefore:

1. **A moving arm reserves its whole current segment**, from where it started to its goal, plus the gap, until its server reports the move finished. A segment is one `move`, one `traj`, or one stream chunk.
2. **A still arm reserves its measured pose** plus the gap.
3. **After a stop, add the braking distance.** At the fast stream settings (200 counts/s, 600 counts/s²) that is about 33 counts more per joint.
4. Keep segments short in shared zones, so the reservation stays small.

A failing check means wait, re-plan, or ask the operator. It never means move anyway.

Note on the protocol: any line sent to a server during a `move` or `traj` stops that arm. The orchestrator must not ask a moving arm for its position. Only `stream` mode sends a `state` line each tick (`stream_motion.py`). For `move` and `traj`, the reserved segment is all the orchestrator knows until the reply arrives.

## Stops and failures

1. **One stop stops both.** The SPACE key, a skill failure, or a failed check sends `freeze` to both servers.
2. **After a stop, both arms hold.** The operator decides: resume, send both home, or release (support the arms first). This is the same rule the left arm scripts use today.
3. **If the orchestrator crashes**, each server holds for 15 s and then releases torque. The operator must be at the table during every real run.
4. **A skill that cannot verify its result** (for example, the flip check sees the wrong face) pauses the turn. The game state is not updated until it is fixed.

## Perception timing

Photos for the overhead camera are taken with both arms parked out of view. The flip reading already works this way. The wrist cameras are used only by the arm they belong to.

## Who does what

This depends on an open hardware question. On 2026-12-09 a sim reach scan (`demos/hu_reach_scan.py`, IK only, no collision check) showed that the right arm, inside its approved limits, can push only hand slots 10, 11 and 12. Its approved wrist_flex top is raw 2716 (`configs/right/motion.json`, 50 counts inside the calibration sweep's 2766), and pushing near its own base needs up to about 2983.

| Task | With today's right arm limits | If the right wrist can reach ~2983 |
|---|---|---|
| Draw from the wall | arm nearest the wall end | same |
| Flip and read | left (flip spot is on its side) | left |
| Flower to flower area | left | left |
| Discard | left | arm nearest the slot |
| Hu push | left alone (about 138 s at 200 counts/s). Unreliable in sim: the far end tile (slot 2) failed in 3 of 6 runs, with no pattern by ball position or friction | left 17..9, right 8..1 in parallel (sim 2026-12-09: 17/17 face up, arms at least 172 mm apart, no contact, about 57 s) |

Sim details for the right column: full two arm round with the real ball position on the left arm (`outputs/two_arm_round/ball4_4p5mm_notwist_hang/right_flex`). The right arm's wrist_flex used raw 2700 to 2983, so this is a what-if until the real wrist is checked. The sim right arm has stock jaws (no balls).

So the first job is a torque off reading of the real right wrist at the hu pose. That decides whether the right arm becomes a real second worker or mainly guards its corner.

## Skill interface

Today each skill is a whole program. The orchestrator needs each skill as a function it can call:

```python
result = skills.flip(arm=left, tile_pose=pose, lock=zones["left_work"])
# result: success flag, final tile pose, the camera frame used to check it, log path
```

Changes needed:

1. `ArmClient` takes an arm name. Today it always starts the left arm's server. `teleop.Server(arm=...)` already does this.
2. Split each skill class (`Grasp`, `Stand`, `Flip`) into planning and execution, separate from its window and keyboard. The window becomes one shared operator view for both arms.
3. Operator gates become orchestrator events: "confirm before torque", "confirm before first contact".

## Build order

Each stage passes before the next one starts. The arm stages need the operator's approval and the hardware safety checks.

1. **Sim backend first.** Write the orchestrator against an `Arm` interface with two backends: the MuJoCo arms (reusing `two_arm_round.run_parallel`) and the real arm servers. Run a full round in sim through the orchestrator itself.
2. **Dry run with real servers, torque off.** Both servers connected, positions only. Check the orchestrator's path checks on recorded poses.
3. **Real right arm, one tile.** A pick near its own corner, alone, left arm parked. The right arm has never touched a tile yet.
4. **Left arm turn through the orchestrator.** Right arm parked and powered off. Same moves as `flip_tile.py`, now called as skills.
5. **Both arms powered, sequential.** One arm works while the other holds in its park pose. Tests the locks and the stop for both.
6. **Both arms in parallel** in separate zones, then the two arm hu, if the wrist question allows it.

## Open questions for the operator

1. The right wrist_flex range: can the real wrist reach raw ~2983 at the hu pose?
2. Is one stop key enough, or do we add a hardware E-stop that cuts servo power for both arms?
3. Do opponents' moves stay scripted by a person for the demo, or should perception track them?
4. Which arm should draw from which wall end for the demo layout?
