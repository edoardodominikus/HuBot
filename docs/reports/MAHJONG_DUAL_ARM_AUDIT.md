# HuBot dual arm audit

Audit date 2026-12-12. Demo 2026-12-21.

This is the first of three files that answer the brief "Dual Arm Cooperative Mahjong Manipulation Audit and Roadmap".

1. **This file.** Current dual arm readiness (deliverable 1), the physical workspace and reachability analysis (deliverable 2), the validated arm roles, how each Mahjong action decomposes over the arms, the architecture and tile transfer comparisons, answers to the ten questions of the requirement correction, and the proposal traceability matrix.
2. `MAHJONG_DUAL_ARM_ARCHITECTURE.md`. Task allocation, the arm and global state machines, sequence diagrams, collision avoidance and workspace reservation, and the dashboard additions (deliverables 3 to 7).
3. `MAHJONG_DUAL_ARM_ROADMAP.md`. Milestones D0 to D8, the implementation steps, evaluation protocols and the critical path (deliverables 8 to 10).

It extends `MAHJONG_SYSTEM_AUDIT.md`, `MAHJONG_DEMO_ROADMAP.md`, `MAHJONG_TURN_CONTROL_AUDIT.md` and `MAHJONG_EXECUTION_STATE_MACHINE.md`, and uses their IDs (T00 to T20, C1 to C11). It reads `docs/dual-arm-orchestrator.md` (the team's proposal of 2026-12-09) as a proposal, and checks each of its claims against code and logs.

Status labels are the same as in the system audit: VERIFIED ON REAL HARDWARE, VERIFIED IN SIMULATION, PARTIALLY IMPLEMENTED, NOT STARTED.

## 1. How this audit was done

1. Code, configs and run logs were read. Paths are relative to the repo root. `so101_workspace/` is `hardware/` in the repo, and on this machine it is `/mnt/linux-data/edoardo/Projects/S0101-ARM/so101_workspace/`. Run logs are in `/mnt/hdd/mahjongbot/`.
2. **No robot moved.** No source code was changed. No job was submitted.
3. One offline computation was run on the CPU: a reach map of both fitted arm models (`outputs/dual_arm_reach/reach_map.py`, then `summarize.py` and `shift_check.py`). Results are in `outputs/dual_arm_reach/` (`reach_map.json`, `summary.json`, `reach_map.png`). It uses `RealArmModel.ik` inside each arm's reviewed joint ranges less the 30 count margin. **It is a model based upper bound, not a measurement.** Section 3.1 lists its limits.

## 2. Summary

**Requirement update, 2026-12-12.** The team has made dual arm collaboration mandatory for the 12/21 demo, because the proposal commits to it (slide 1 "A dual-arm robot that plays mahjong", slide 2 "Two SO-101 arms push real tiles", slide 8 calibration "to both arm bases", slide 12 "Dual-arm coordination"). A single arm demo no longer meets the requirement. This file was rewritten for that. The evidence in sections 3 and 4 is unchanged.

1. **What exists.** Both arms are calibrated, pass their joint, hold and hover tests, and stream in the air. They have moved at the same time once, in VR teleop (run `20261126-180011-vr`, about 12 s, in air). There is no dual arm tile skill, no coordinator, no allocation and no arm to arm path check outside VR teleop and simulation.
2. **The right arm has never touched a tile.** Its logs named `grasp-right-*` are in air server logs without a single `gripper` command. It is approved at 20 counts/s and `max_move_raw` 400 for whole arm moves, against the left arm's 100 and 800.
3. **Validated roles** (section 5). The reach map and the existing skills decide them:
   1. **Right arm, acquisition.** Each turn it picks the drawn tile from a new draw slot at about (−35, −150) mm (right 4°, left 31°) and puts it on a shared buffer at (−60, −40) mm (both arms 5° or better). It also moves claimed tiles to the buffer (P1), and pushes its slots in the Hu reveal.
   2. **Left arm, reveal and hand.** It takes the tile from the buffer to the flip spot (existing `stand_tile.fetch`), flips and reveals it (existing hang flip with its 4 mm balls), inserts, discards, closes gaps, arranges melds (P1), and pushes the remaining slots in the Hu reveal.
   3. This changes the default split in the brief in one place: **revealing goes to the left arm**, because the flip spot is out of the right arm's reach and the flip was tuned on the left arm's ball jaws.
4. **Collaboration approach: sequential.** One arm moves at a time. Synchronization is a barrier: the left arm is not authorized until the right arm is parked and the overhead camera has verified the tile on the buffer. The proposal requires neither simultaneous motion nor direct handover.
5. **Capacity is the main risk.** The old single arm P0 already needed about 57 arm hours against about 56 available (7 a day from 12/13 to 12/20). The dual arm P0 items add about 20 arm hours and 40 h of software. The plan fits only with the cut list in `MAHJONG_DUAL_ARM_ROADMAP.md` section 3, and then with no slack. If the team cannot give more than 7 arm hours a day, the honest scope is 3 consecutive robot turns and a shared Hu reveal, not a full hand.
6. **The fallback must still use both arms.** If the right arm's pick fails its gate on 12/16, it pushes the drawn tile from the draw slot onto the buffer instead (the proposal's own push primitive). The left arm's fetch finds the tile with the overhead camera, so about 15 mm of push accuracy is enough.
7. **Three safety gaps are now P0.**
   1. The real skill scripts do not pin the arm. `ArmClient` (`scripts/grasp_tile.py:93`) inherits `SO101_ARM`, and the server's hello reply (`arm_server.py:410`) does not name its arm. `teleop.Server` does pin it (`scripts/teleop.py:64`).
   2. The real planner checks only height above a flat table: 20 mm for transit (`stand_tile.TRANSIT_CLEAR`, `check_leg()` at `scripts/stand_tile.py:325`). A standing tile is 30 mm tall. Both arms now cross the filled rack (the left to reach the flip spot, the right to reach the draw slot), so these moves are not checked against the rack.
   3. No real program checks one arm's path against the other arm. `vr_teleop.gap_between()` (`scripts/vr_teleop.py:197`) is the piece to reuse.
8. **One proposal commitment is still out of reach.** Slide 10 commits to "Play one full hand with three humans". The system audit found that not credible by 12/21 (about 16 robot turns at 5 to 6 minutes each). Whether "multiple consecutive turns with both arms" is accepted instead is a decision for the team and the course staff.

## 3. Dual arm readiness (deliverable 1)

| # | Question | Answer | Status | Evidence |
|---|---|---|---|---|
| 1 | Can both arms be connected and controlled at the same time? | Yes, from one process, in VR teleop only. `vr_teleop.py --arms both` starts one `teleop.Server` per arm, so two `arm_server.py` processes run. No tile skill uses both | VERIFIED ON REAL HARDWARE, in air, once | `scripts/vr_teleop.py:431`, run `20261126-180011-vr/vr.json` (events `enable` for both sides, `engage` from t = 250547.4 to `disengage` at 250559.5) |
| 2 | Independent hardware identifiers and controller instances? | Yes. Separate serial adapters by ID (left `5B91031182`, right `5B90149753`), separate calibration, motion profile and poses files. `common.py` refuses to start if both configs name the same port. One `arm_server.py` per arm. Gaps: the skill scripts do not pin the arm, and the wrist cameras share a serial | PARTIALLY IMPLEMENTED | `so101_workspace/configs/hardware.json`, `configs/right/hardware.json`, `scripts/common.py:77` to `:79`, summary item 6 |
| 3 | Can we read measured joints from both arms? | Yes. `positions` and the `pos` field of every reply, per arm. `joint_stream.py --arm right` reads without any write and refuses to start with torque on | VERIFIED ON REAL HARDWARE | `arm_server.py:275`, `so101_workspace/scripts/joint_stream.py:1` to `:4` |
| 4 | Are both arms in simulation? | Yes. Right arm at its fitted base, IK clamped to its reviewed ranges, stock jaws without balls | VERIFIED IN SIMULATION | `demos/two_arm_round.py:12` to `:16`, `clamp_to_review()`, `demos/lack_wall_turn.py`, `outputs/lack_dual_upright` |
| 5 | Shared world frame? | Partly. Both joint maps were fitted from wrist camera views of the same table ArUco marker, but the bases were handled differently. The left base is fixed at the hand measured design value (−252.6, +170.0) mm and not fitted (`fit_wrist_joint_map.py:159`, help text "left: measured"). The right base was fitted from the mirrored guess (−252.6, −170.0) mm and landed at (−254.3, −175.4) mm (`base_fitted: true`). An offline refit of the left arm with its base free (2026-12-13, scratch output only) moved it 12 mm, to (−245.0, +162.1) mm, and made the real tip touches worse (median 23.4 mm against 18.0 mm). So this camera method cannot place a base to better than about 1 cm, and the right arm's 5 mm offset from the mirror position is inside that noise. Held out camera position RMS 15.7 mm (left) and 17.6 mm (right) | PARTIALLY IMPLEMENTED | `configs/real_joint_map.yaml`, `configs/real_joint_map_right.yaml` (`method`, `base_position_m`, `fit`) |
| 6 | Are both bases calibrated to the table and the camera? | Table: yes, as above. Camera: only through the marker. The +26.0, −1.3 mm overhead to arm correction was measured on the left arm only (four stand up runs). Whether the marker sat in the same place for the left fit and the right fit (a week apart) is not recorded | PARTIALLY IMPLEMENTED | `configs/real_arm_corrections.yaml`, `real_arm_model.py:63` ("measured for the left arm only") |
| 7 | Can both arms localize the same physical tile? | Not tested. The overhead detector gives table coordinates any model can use. No run has put both arms' jaws on one tile, so the error between the two frames is unknown. The left arm needed a 26 mm correction, so a similar unmeasured error is plausible on the right | NOT STARTED | |
| 8 | Separate IK solvers and motion controllers? | Yes. `RealArmModel(arm="right")` loads the right joint map, lens and motion profile. Each arm has its own server, limits and tracking checks | PARTIALLY IMPLEMENTED (right never used for a grasp plan on hardware) | `scripts/real_arm_model.py:44` to `:45` |
| 9 | Central task allocation? | No on the real rig. In simulation, assignment is by fixed rule (Hu: left slots 17 to 9, right 8 to 1) or per slot trial | NOT STARTED (real), VERIFIED IN SIMULATION (fixed rules) | `demos/two_arm_round.py:1` to `:9`, `docs/dual-arm-orchestrator.md` ("Nothing here is built yet") |
| 10 | Can both arms execute tasks at the same time? | Simulation: yes, both arms step in the same physics steps with one queue each (`run_parallel`). Real: only VR teleop streaming, no task | VERIFIED IN SIMULATION | `demos/two_arm_round.py:130` |
| 11 | Collision detection between the arms? | VR teleop: before each tick, the minimum distance between sampled link points of both models must stay ≥ 80 mm, or the arm holds. These are points along each link, not the link shapes, so the real gap is smaller. Simulation: MuJoCo contacts plus sampled path checks. Real skill scripts: none. They do not know the other arm exists | PARTIALLY IMPLEMENTED | `scripts/vr_teleop.py:72` to `:79` (`bodies`), `:197` (`gap_between`), `:402` (`--gap-mm 80`) |
| 12 | Can we stop both arms on a critical failure? | VR teleop: the `s` key, the headset A button, or any exception ends both streams. Both arms brake and hold. Skill scripts: they stop only their own arm. If another process holds the other arm, nothing stops it. No hardware emergency stop. The servo power switch is within reach by procedure | PARTIALLY IMPLEMENTED | `scripts/vr_teleop.py:465` to `:468`, `:550` to `:557` |
| 13 | How are dual arm actions triggered and synchronized? | Real: by the operator's two hands in VR, with no coordination beyond the gap check. Simulation: `run_parallel` gives each arm a segment queue. The segments run in the same physics steps, with no barrier between arms | VERIFIED IN SIMULATION | |

### Implemented versus physically verified

| Capability | Code | Simulation | Real hardware |
|---|---|---|---|
| Right arm joints, hold, hover | yes | yes | Passed 2026-11-25 (`configs/right/motion.json`, `reviewed_by`) |
| Right arm streaming in air | yes | | Passed 2026-11-26, fast 200 counts/s (`/mnt/hdd/mahjongbot/stream_tests/20261126-185518-air-right-fast`, worst lag elbow 82) |
| Right arm grasp of a tile | yes (`grasp` approved 2026-11-26) | stock jaws | **Never** |
| Both arms powered together | VR teleop | yes | Once, in air, about 12 s |
| Both arms on one task | | Hu reveal, out of review limits | **Never** |
| Handover between arms | | | **Never.** The proposal says an IK check on 2026-11-27 found it impossible with the 5 joint wrist. No script or result for that check was found in the repo, so it is an unverified claim |

## 4. Physical workspace (deliverable 2)

### 4.1 What the reach map can and cannot say

1. **Method.** For every 1 cm table point, two jaw tip heights (12 mm for a flat tile, 25 mm for the top of a standing tile), each arm's IK inside its reviewed ranges less 30 counts. A point counts as reachable top down when the IK error is below 3 mm and the fingers are within 20° of vertical. Both thresholds are this audit's choice.
2. **Limits.**
   1. Point reach only. No approach path, no collision check with the table, tiles or the other arm.
   2. Wrist roll was held at the middle of its range.
   3. Model error is about 16 to 18 mm.
   4. The hand row, discards and wall come from the simulated Taiwanese layout (`configs/lack_taiwanese.yaml`). The real rack has not been surveyed (roadmap T03).
3. **It disagrees with the path based scan, as expected.** By point reach, the right arm reaches slots 7 to 14 within 20°. The Hu push scan (`demos/hu_reach_scan.py`, which plans the real push path) found only slots 10, 11 and 12 (`outputs/hu_reach_scan/ball4_4p5mm/slots_*_right/result.json`). Point reach is necessary but far from sufficient.

### 4.2 Results

Picture: `outputs/dual_arm_reach/reach_map.png` (blue left only, orange right only, green both, ticks are the 17 hand slots, star is the real flip spot).

| Area on the 55 × 55 cm table (3025 cm²) | Flat tile | Top of a standing tile |
|---|---|---|
| Left arm, within 20° | 1386 cm² | 1365 cm² |
| Right arm, within 20° | 686 cm² | 659 cm² |
| Both | 423 cm² | 402 cm² |
| Neither | 1376 cm² | 1403 cm² |

| Spot | Left arm | Right arm |
|---|---|---|
| Hand slots 1 to 12 (standing, sim layout, 171 mm in from the robot edge, x = −104 mm) | tilt 4° | slots 1 to 3 no, 4 to 6 tilt 23° to 49°, 7 to 12 tilt 6° to 16° |
| Hand slots 13 to 17 | tilt 6°, 11°, 20°, 26°, 33° | 13 and 14 tilt 6° and 9°, 15 to 17 no |
| Real flip spot (−82, +210) mm (`flip_tile.FLIP_SPOT`) | 4° | no |
| Real stand target (+11, +142) mm (`stand_tile.TARGET_TOWARD`) | 4° | no |
| Robot discard in the sim layout (+40, −64) mm | 23° | 31° |
| Table centre | 4° | 30° |
| Seat 1 discards (robot's right) | no | no |
| Seat 2 discards (far side) | 26° to 37° | no |
| Seat 3 discards (robot's left) | 4° to 14° | no |
| Near wall left end, sim | 4° | no |
| Near wall right end and wall tail, sim | 11° | 5° |
| Right arm's own front corner (−200, −170) mm | | no |

What this means:

1. The right arm's reach is about half of the left's, and 62% of it overlaps the left's. The cause is in its reviewed limits: `shoulder_lift` stops at 2296 because of a wall on its side (left: 3198), `wrist_flex` stops at 2716, and `wrist_roll` is kept within about ±400 counts of rest until its cable is checked ([1658, 2458], left: [2150, 4000]).
2. The right arm cannot reach the table right in front of its own base. This matches the proposal's finding that pushing near its base needs `wrist_flex` up to about 2983.
3. **Grasp constraint from the wrist roll window.** ±400 counts is about ±35°. The right arm can close its jaws across a tile only when the tile's yaw lies inside a narrow band (or that band turned 180°). Tiles at other angles need the helper or the left arm.
4. About 45% of the table is out of reach of both arms top down, including all of the far half and seat 1's discards. Claimed tiles from seat 1 and most of seat 2 cannot be fetched by the robot.

### 4.3 Joint limits, speeds and grippers

| | Left | Right | Source |
|---|---|---|---|
| `shoulder_lift` range | 1015 to 3198 | 971 to 2296 (wall limited) | `validated_ranges_raw` |
| `wrist_flex` range | 1548 to 3165 | 842 to 2716 | same |
| `wrist_roll` range | 2150 to 4000 | 1658 to 2458 (cable not yet checked) | same |
| Whole arm speed, max move, tracking | 100 counts/s, 800, 80 | 20 counts/s, 400, 60 | `multi_joint` |
| Streaming | 100 counts/s, fast 200 | same values, fast 200 tested in air | `streaming` |
| Jaws | 4 mm balls, reference grip raw 2256 | Stock jaws in simulation. The real right jaws are not recorded in the repo | `demos/two_arm_round.py:15`, memory note on the ball grip |
| Real tile contact | many runs | none | section 3 |

### 4.4 Camera and occlusion

1. The overhead D435i sits behind the robot edge between the two bases. From `outputs/lack_d435i/stand_trial_20261120/marker_pose.json`, converted to the table frame the way `discard_watch.py:97` does, the lens is at about (−463, +50) mm, 372 mm above the table, looking about 39° down.
2. Both arms stand between the camera and the rack. Either arm raised over the rack hides tiles. Every read must happen with both arms out of the view, as the earlier files already require for one arm.
3. A parked view with both arms present has been rendered in simulation (`outputs/lack_dual_upright`, all 13 faces visible) but never captured on the real rig.
4. Each wrist camera serves only its own arm. Because they share a serial, a moved USB cable swaps them without any error.

### 4.5 Safe parking poses

1. Left: `rest_folded` in `so101_workspace/configs/poses.json`.
2. Right: no named rest or park pose in `configs/right/poses.json` (only `raise_test`, `hover_way1`, `hover_way2`, `hover_test`). Its torque off resting configuration is known from logs, for example `[1990, 1114, 3042, 2036, 2110]` at the start of the VR run, with `elbow_flex` at its calibrated limit.
3. Proposed definition of a verified safe pose for the idle arm:
   1. **During the demo** (both arms working): torque off at a rest pose where the arm rests on its own stops, every joint within 40 counts of that pose, read with `positions` on its own server less than 1 s before the other arm's task is authorized. Releasing torque between tasks avoids long holds, which heat the elbow. The right arm needs such a pose recorded in `configs/right/poses.json` first (a config change for the team to approve, DA18).
   2. **In sessions where the right arm does nothing:** torque off on all six motors, every joint within 40 counts of its rest configuration, read by `joint_stream.py`. With torque off the arm rests on its own stops.

### 4.6 Recommended layout

The layout changes below are cheap, because nothing is fixed on the real table yet (T03 is not started).

1. **Shift the hand row about 46 mm (two slot pitches) toward the left arm (+y).** By the model, the left arm's worst slot tilt drops from 33° to 20°. A 69 mm shift gives 11°, but slot 1 would then sit 22 mm from the table edge.

   | Shift toward +y | Worst left tilt over 17 slots | Right reaches within 20° |
   |---|---|---|
   | 0 | 33° (slot 17) | slots 7 to 14 |
   | 23 mm | 26° | 8 to 15 |
   | 46 mm | 20° | 9 to 16 |
   | 69 mm | 11° | 10 to 17 |

2. **Move the flip spot forward** if the row shifts. The real flip spot (−82, +210) would sit 22 mm in front of a shifted slot 2. The model gives the left arm 4° at (−40, +210) and at (−30, +180). The flip hang needs clearance around the spot, so check this in sim first.
3. **Robot discard area** at x 0 to +40 mm, y 0 to +120 mm. The left arm is at 4° to 6° everywhere there. The sim layout's spot (+40, −64) is poor for both arms (23° and 31°).
4. **Robot meld area**, if claims are added later: a row at x about −50 mm, y +100 to +240 mm, in front of the shifted hand. Left 4°, right unreachable.
5. **Draw slot** for the helper: (−35, −150) mm, with a marked outline that fixes the tile's yaw inside the right arm's wrist roll window. Right 4°, left 31°.
6. **Transfer buffer**: (−60, −40) mm, in front of the hand row near slot 12. Left 4°, right 5°. Both arms reach it with near vertical fingers, and it is outside the camera's line of sight to the rack faces.
7. **Wall ends**, only for Option B: the front right corner, where only the right arm reaches.

Moving the row also moves it in the overhead camera's view. Check the real camera image before fixing the rack.

**Is the current placement suitable?** Yes for the sequential roles in section 5, with the row shift, the draw slot and the buffer above. The right base sits where a wall limits its reach, so it cannot share the hand row much. To widen its share, in order of effort: (1) review the right `wrist_flex` top again after a torque off reading at the Hu pose (DA3, now P0), (2) move the right base or the wall so `shoulder_lift` can reach further, which means a new base fit and is not advised before 12/21.

**Both arms cross the rack.** The left arm passes over the row to reach the flip spot and the buffer. The right arm passes near slots 12 to 17 to reach the draw slot. The real planner checks only height above a flat table (section 2, item 7), so this needs the rack clearance task DA16 before any trial with a filled rack.

## 5. Roles and Mahjong actions over two arms

### 5.1 Validating the proposed default roles

The brief proposes Arm A for acquisition, drawing, revealing and claimed tiles, and Arm B for hand work, insertion, discards and melds. Checked against the evidence:

| Job | Brief's default | Evidence | Assigned |
|---|---|---|---|
| Acquire the drawn tile | Arm A | Draw slot (−35, −150) mm: right 4°, left 31°. Proposal slide 9 already uses a helper fed draw slot | **Right** |
| Reveal (flip) | Arm A | Flip spot (−82, +210) mm: left 4°, right unreachable. Hang flip tuned with the left arm's 4.5 mm balls (progress report slide 8, `flip_tile.py`). The right arm's jaws are not recorded | **Left** (changed) |
| Read the face | camera | Overhead read with both arms parked | no arm |
| Insert, discard, close gaps | Arm B | Left reaches all 17 slots by the model (4° to 33°, 20° worst after the row shift). Right only slots 7 to 14 by point reach | **Left** |
| Claimed tile to the robot (P1) | Arm A | Most opponent discards are out of reach for both (section 4.2). The helper puts the claimed tile in the draw slot | **Right** to the buffer |
| Arrange melds (P1) | Arm B | Meld row in front of the shifted hand: left 4°, right unreachable | **Left** |
| Hu push down | both (proposal slide 2) | Right push path inside its reviewed limits reaches slots 10 to 12 only (`outputs/hu_reach_scan`). DA3 may widen it | **Both**, in sequence |
| Recover a dropped tile | | Whichever arm reaches the spot, else the helper | allocator |

The left arm could still do the draw slot job at 31° tilt, so the split is justified by reach quality and by the requirement, not by necessity. This is stated so nobody later claims the right arm was indispensable.

### 5.2 Actions

| Action | Primitives | Prerequisites | Arm | Alternative | Physical verification | Recovery | Needs |
|---|---|---|---|---|---|---|---|
| Draw | Helper places the tile face down inside the marked outline of the draw slot | Robot's turn, both arms parked | Helper | | Helper `clear` line, overhead sees one tile in the slot | Helper places it again | No arm |
| Acquire | `R_PICK_DRAW` (top down pick, carry, place on the buffer, park) | Draw slot occupied, buffer empty, left arm parked | Right | Fallback `R_PUSH_DRAW` (push along a line onto the buffer) | Overhead: draw slot empty, one tile inside the buffer outline | Helper puts the tile on the buffer | One arm |
| Hand over | none, the buffer holds the tile | Right parked, buffer verified | | | the barrier above | | Two arms in sequence |
| Bring to the flip spot | `L_FETCH_BUFFER` (`stand_tile.fetch` from the buffer) | Buffer verified, right parked | Left | | Overhead: tile at the flip spot | Helper places it | One arm |
| Flip and reveal | Hang flip | Tile at the flip spot | Left | none | Overhead stand check | Helper stands it | One arm |
| Recognize | Park both, overhead read | Both arms out of view | | | 2 of 3 frames agree | Helper types the face | No arm |
| Insert | Carry to spare slot 17 (T06) | Slot 17 free | Left | | Rack count and wrist alignment | Helper fixes the rack | One arm |
| Sort | Not needed. The controller's slot map records each face's slot | | | | | | None |
| Discard | Pinch, lift, carry, tip face up (T05) | Decision on the current state version | Left | | Overhead verify in the discard zone (T08) | Helper moves the tile | One arm |
| Close the gap | Slot 17 to the gap (T06) | Discard verified at the slot level | Left | | Rack count | Helper | One arm |
| Claimed tile (P1) | Helper puts it in the draw slot, `R_PICK_DRAW`, then `L_BUFFER_TO_MELD` | Claim resolved | Right, then left | | Overhead: tile in the meld area | Helper | Two arms in sequence |
| Meld (P1) | Slot to meld area per hand tile, then close gaps | Claim confirmed | Left | | Overhead meld check, rack count | Helper finishes | One arm |
| Hu reveal | `PUSH_FACE_UP` per slot | Hu confirmed | Left for its slots, then right for slots 10 to 12 (more if DA3 allows) | Helper turns the rest | Overhead: all faces up | Helper | Two arms in sequence |
| Recover a dropped tile | Pick from where it lies | Tile located | Arm that reaches it | Helper | Overhead | Helper | One arm |

No action needs synchronized bimanual manipulation.

## 6. Collaboration approaches

| | A. Sequential, one arm moves at a time | B. Parallel in validated separate zones | C. Synchronized bimanual |
|---|---|---|---|
| Readiness | Not built. Needs the coordinator to own both servers, a motion token and a barrier | Simulation only (`run_parallel`). On hardware, only VR teleop with its 80 mm point gap check | None |
| What it needs | Both servers in the coordinator, the idle arm's pose checked before each task, the buffer barrier, right arm D2 | Everything in A, plus full link geometry checks, segment reservations that include tracking lag, both arms streaming state | A shared object model and calibration between the arms far better than today's 16 to 18 mm |
| Main risk | Low. The idle arm rests on its stops with torque off | Tracking lag puts a moving arm up to about 109 mm off its plan at the tracking limit (proposal's model estimate) | High, and nothing needs it |
| Effort before the demo | About 40 h of software and 20 arm hours (roadmap section 3) | About 30 h more and measured clearance trials | Not estimated |
| For 12/21 | **Yes, required** | No | No |

**Recommendation.** Approach A for the demo. B only after the demo, if the team wants the Hu reveal faster. C is not recommended.

## 7. Tile transfer between arms

| | 1. Direct handover | 2. Table buffer | 3. No handover |
|---|---|---|---|
| Reliability | Unknown, never tried. The proposal reports an IK check that found it impossible with the 5 joint wrist (not found in the repo) | High. Each arm does a pick or place it already does | Highest |
| Calibration needed | Both jaws within a few mm in space. Each frame is only good to about 16 to 18 mm | The overhead camera locates the tile on the buffer, and the left arm's fetch corrects with its wrist camera, so frame errors between the arms do not add up | None |
| Collision risk | Both arms in one small space at once | One arm at a time over the buffer | None |
| Effort | High | About 4 h of software on top of the existing fetch | None |
| Needed? | No | **Yes, every turn** | For every job that stays with one arm |

**Recommendation.** The buffer at (−60, −40) mm, marked with an outline. No direct handover.

## 8. Answers to the ten required questions

| # | Question | Answer |
|---|---|---|
| 1 | What dual arm functionality is implemented? | Per arm calibration, limits, servers and models. One program that drives both arms (VR teleop) with an 80 mm point gap check and a stop for both. In simulation: two arm rounds, parallel Hu reveal, per slot assignment. No real coordinator, allocator or dual arm skill (section 3) |
| 2 | What is verified on hardware? | Each arm alone: joints, hold, hover, streaming in air. Both together: one VR run in air, about 12 s. Tile contact: left only |
| 3 | How are both arms controlled and synchronized today? | Real: two servers from VR teleop, the operator's hands are the only coordination. Simulation: `run_parallel`, segments in the same physics steps, no barrier |
| 4 | What prevents collisions between the arms? | In VR teleop, the 80 mm check on sampled link points before each tick. In simulation, contacts and sampled path checks. In the real skill scripts, nothing |
| 5 | Can both arms locate the same tile in a shared frame? | The left base is measured by hand and the right base fitted from camera views, both in the table frame (15.7 and 17.6 mm held out RMS). The overhead correction exists for the left arm only. No test has put both arms on one tile. **Untested.** The progress report's slide 4 calls the shared frame REAL. It is fitted, not validated with a shared tile |
| 6 | Can arm B reliably continue a task started by arm A? | **Never tried.** The buffer trials (DA10) are that test |
| 7 | Can both arms complete a full turn together? | Only in simulation, with the right arm outside its reviewed `wrist_flex` range for the Hu reveal. Not on hardware |
| 8 | What is missing for a whole round? | Everything in the roadmap's P0 list, then wall draws (T15), claims (T14), flowers (T13), and about 16 robot turns at 5 to 6 minutes each |
| 9 | Does the implementation satisfy the proposal? | **No.** See the matrix in section 9. The single arm parts are closest. Every dual arm commitment is open |
| 10 | Fastest reliable critical path? | Right arm D0 and speed review, then the shared frame check, then right arm picks, then the buffer chain, then the full dual arm turn, then rehearsal (`MAHJONG_DUAL_ARM_ROADMAP.md` section 4) |

## 9. Proposal traceability matrix

Sources: `ppt/HuBot 胡寶 — Robotics Final Proposal (Team 7).pptx` (slide numbers below) and the 12/7 progress report. Effort in hours, **ARM** marks arm time. Task IDs point to `MAHJONG_DEMO_ROADMAP.md` (T) and `MAHJONG_DUAL_ARM_ROADMAP.md` (DA).

| Commitment | Current implementation | Evidence | Physical status | Missing | Steps | Acceptance | Effort | Priority |
|---|---|---|---|---|---|---|---|---|
| Two SO-101 arms play (slides 1, 2, 5, 6, 7) | Both calibrated and powered separately, never on tiles together | Section 3 | Left on tiles, right in air only | Right arm tile skills, coordinator | DA4, DA7, DA8, DA9 | Right arm acts in every robot turn of the demo | 8 + 10 **ARM** (in DA items) | P0 |
| Dual arm coordination (slide 12) | Proposal document only. VR teleop for both | `docs/dual-arm-orchestrator.md`, `scripts/vr_teleop.py` | One VR run | Allocation, zones, motion token, barrier, stop both | DA9 | Architecture tests 1 to 9 pass, every motion has an allocation and an authorization | 10 + T07 | P0 |
| Calibration links the camera to both arm bases (slide 8) | Left base measured by hand, right base fitted from wrist views of the same marker. Neither checked with a tape since. Overhead correction for the left only | `configs/real_joint_map*.yaml`, `configs/real_arm_corrections.yaml` | Fitted, not validated with a shared tile | Right overhead correction, a shared point test | DA5 | Both arms within 10 mm of 5 marked points | 2 + 3 **ARM** | P0 |
| Inter arm collision avoidance (team requirement) | VR only, point sampled | `vr_teleop.py:197` | VR run, in air | A check in the real planner | DA17 (reuse `gap_between`), plus rack clearance DA16 | No authorized plan comes within 80 mm of the other arm's measured pose. Fake tests | 6 | P0 |
| Recognise all 34 faces in real time (slide 10) | YOLO, now 42 classes | `projects/vision/weights/hubot_with_real2.pt` | 346 of 356 on held out real photos from the training game. Never measured live | Live measurement | T12 | ≥ 90% top 1 live | 3 | P1 |
| Locate hand, drawn tile and discards in 3D (slide 10) | Table plane from the marker, RGB only. Depth unused | `scripts/detect_tile.py`, `discard_watch.py` | About 4 mm on one loose tile | Rack and discard zones on the real table | T03, T08 | Zones marked, staged verify test passes | inside T03, T08 | P0 |
| Hu check on every draw and discard (slide 10) | `can_hu` | `practice_strategy.py:71`, tests | Offline | Wire into the controller | T07 | Fake run checks Hu on every event | inside T07 | P0 |
| Pick the discard by strategy (slide 10) | `rank_discards` | `practice_strategy.py:94` | Offline | Wire in | T07 | Decision event logged per turn | inside T07 | P0 |
| Push the discard out along the rail (slide 10) | **Deviation:** grasp, carry and tip face up (progress report slide 3) | Sim `left_arm_round.py` | Sim only | Real discard skill | T05 | ≥ 9 of 10 face up in the zone (cut list) | 18 **ARM** | P0 |
| Verify pushes, push the hand down on Hu (slide 10) | Verify: designed (T08). Hu push: sim, left alone marginal, two arms only out of review | `two_arm_round.py`, `hu_reach_scan` | Sim only | Real verify, real two arm push | T08, T09 with the right arm's share | All faces up with at most 3 turned by the helper | 6 + 10 **ARM** | P0 |
| Play one full hand with three humans (slides 10, 11) | No live loop | System audit section 10 | None | Most of Option B | Team decision | | | Decision |
| Helper slides drawn tiles into the slot (slide 9, 10) | Kept, with the slot in the right arm's reach | This file 5.1 | None | Draw slot outline | T00, DA8 | Helper places 10 of 10 inside the outline | 1 | P0 |
| Camera checks the table again after every move (slide 5) | Designed: verify states and the buffer barrier | `MAHJONG_EXECUTION_STATE_MACHINE.md` | None | Implementation | T07, T08, DA10 | Every motion followed by a verify event | inside | P0 |
| RGB and depth camera for 3D (slides 2, 5, 8) | **Deviation:** RGB plus the marker plane | progress report slide 3 | | | Document | | | Note |
| Pusher tips and guide rails (slide 7) | **Deviation:** 4 mm balls and grasping | progress report slide 3 | | | Document | | | Note |
| Pong and Kong decisions (slide 10, P1) | Tracker and `choose_response` | `game_state.py`, `practice_strategy.py:136` | Offline | Real claims with both arms | T14 with the right arm fetching | | 20 | P1 |
| Push sort and align after each draw (slide 10, P1) | Not needed (slot map) | | | | | | | Dropped |
| Grasp tiles (slide 10, P3) | Done on the left arm | runs since 2026-11-19 | Left verified | Right arm | DA8 | | | Now P0 |
| Read opponents' exposed melds (slide 10, P2) | `ClaimObserver` in sim and recorded video | `src/xlerobot_mahjong/claim_observation.py` | None | Live zones | after the demo | | | P2 |
| Voice calls (slide 10, P2) | None | | | | | | | P2 |
| Defensive play (slide 10, P3) | None | | | | T20 | | 12 | P3 |
| Fixed lamp and matte mat (slides 7, 13) | Not recorded in the repo | | Unknown | Check at the rig | T00 | Both present in the demo script | 0.5 | P1 |
| Guide rails and draw slot hardware (slide 7) | **Deviation:** no rails (grasping). The draw slot becomes a marked outline | progress report slide 3 | | | T00 | | | Note |
| Dashboard for both arms (team requirement) | Designed | `MAHJONG_DASHBOARD_DESIGN.md`, `MAHJONG_DUAL_ARM_ARCHITECTURE.md` section 7 | None | Implementation | C9 plus both arm panels | See the dashboard file | 12 | P0 |

## 10. Decisions this audit changes

1. **The right arm takes part in every robot turn.** This replaces "The right arm stays parked and powered off" in the system audit.
2. **Both arm servers run during the demo, inside the coordinator.** Between its tasks, the idle arm rests at its rest pose with torque off. Its pose is read with `positions` on its own server before every task of the other arm. That is safe because only a line sent during a move stops an arm. `joint_stream.py` is used only in sessions where the right arm does nothing, because it holds the serial port.
3. **The right arm's reach.** Its Hu push reaches slots 10 to 12 inside its reviewed limits. Its point reach covers slots 7 to 14, with no grasp path checked.
4. **Decisions needed from the team before the plan can run:**
   1. DA1, the source change that pins the arm in `ArmClient` and names the arm in the server's hello.
   2. A review of the right arm's whole arm speed and maximum move.
   3. The right arm's first tile contact.
   4. Which jaws the real right arm has (stock or balls). The repo does not record it. The plan carries both cases.
   5. Whether "3 or more consecutive turns with both arms" replaces "one full hand with three humans" as the demo commitment.
