# HuBot demo roadmap (to 12/21)

Companion to `MAHJONG_SYSTEM_AUDIT.md`. Written 2026-12-12. Target: **Option A**. **Revised 2026-12-12 (dual arm now mandatory):** the target is **Option A2**, the same script with the right arm acquiring each draw through a buffer and both arms sharing the Hu reveal. The dual arm tasks, the capacity arithmetic, the cut list and the day by day schedule are in `MAHJONG_DUAL_ARM_ROADMAP.md`. Where they differ from this file, that file wins. This is one real robot turn (flip, read, decide, discard, verify), repeated 3 to 4 times with a stacked deal, then a Hu reveal. A helper hands over the draws and types opponent events into the existing console.

Every step that moves a real arm needs the operator's approval and the hardware safety checks before it runs. Arm time is the bottleneck: one rig, one operator. So all tasks marked **ARM** are serial. Everything else runs in parallel.

## Overview

| Task ID | Objective | Current status | Dependencies | Effort (h) | Risk | Priority |
| --- | --- | --- | --- | --- | --- | --- |
| T00 | Freeze the demo script and rules | NOT STARTED | none | 1 | Low | P0 |
| T01 | Arm preflight after 12 idle days **ARM** | Last motion 2026-11-30 | none | 2 | Low | P0 |
| T02 | Logged outcome field for every real run | Missing in 46 of 48 runs | none | 2 | Low | P0 |
| T03 | Real rack and slot reach survey **ARM** | NOT STARTED | T00, T01 | 6 | Medium | P0 |
| T04 | Read the drawn tile with the overhead camera | One real read (run 211834) | none | 8 | Medium | P0 |
| T05 | Discard from a rack slot **ARM** | Sim only, face up tip not yet on the real planner | T02, T03 | 18 | High | P0 |
| T06 | Draw into spare slot 17, then slot 17 into the gap **ARM** | Sim only | T03, T05 | 10 | High | P0 |
| T07 | `turn_controller.py` | NOT STARTED | T05 interface, T08 | 12 | Medium | P0 |
| T08 | Verify the discard with overhead YOLO | Detector exists | none | 6 | Low | P0 |
| T09 | Hu reveal **ARM** | Sim only, marginal | T03 | 8 | High | P0 |
| T10 | Rehearse and measure the Option A script **ARM** | NOT STARTED | T04 to T09 | 10 | Medium | P0 |
| T11 | Hang flip 20 trial measurement **ARM** | Code exists, never run | T01, T02 | 3 | Medium | P0 |
| T12 | Live overhead accuracy session (`yolo_eval.py`) | Never run | none | 3 | Low | P1 |
| T13 | Flower handling in the tracker | NOT STARTED | none | 4 | Low | P1 |
| T14 | Robot claims (Pong) on the real table | Sim only | T10 | 20 | High | P1 |
| T15 | Arm draws from the wall | Sim only | T10 | 16 | High | P1 |
| T16 | Raise speed toward 150 to 200 counts/s | 150 not repeatable | T10 | 8 | Medium | P2 |
| T17 | Detector negatives: gripper fingers, marker | Known false positives | T04 data | 6 | Low | P2 |
| T18 | Right arm wrist reach check (DA3 in `MAHJONG_DUAL_ARM_ROADMAP.md`) **ARM**, torque off | Open question | none | 1 | Low | **P0** |
| T19 | Dual arm coordination for the demo: DA1, DA4 to DA12, DA16 to DA20 in `MAHJONG_DUAL_ARM_ROADMAP.md` (calibration, coordinator, buffer, collision checks, dashboard) | Proposal only | T07 | 40 + 20 ARM | High | **P0** |
| T20 | Defense and hand value in the strategy | NOT STARTED | none | 12 | Low | P3 |

P0 total is about 86 h. Of that, about 57 h needs the arm (T01, T03, T05, T06, T09, T10, T11). At about 7 arm hours a day, that fills the 8 working days before the demo, so there is almost no slack.

**Revised 2026-12-12 (dual arm now mandatory):** with T18 and T19 as P0, the total is about 146 h (86 + 40 + 20), plus about 8 h from the turn control audit. About 77 of those are arm hours, against about 56 available. The cut list in `MAHJONG_DUAL_ARM_ROADMAP.md` section 3 (10 trials per gate instead of 20, a reduced survey and Hu trials, 4 rehearsals, starting arm work on 12/12 if approved) brings it to about 60.5 arm hours against about 61. The trial counts and the schedule below are superseded by that file.

## Critical path

```mermaid
flowchart LR
  T00 --> T03
  T01 --> T03 --> T05 --> T06 --> T10
  T02 --> T05
  T01 --> T11 --> T10
  T04 --> T07
  T08 --> T07 --> T10
  T03 --> T09 --> T10
```

The serial arm chain is T01 → T03 → T05 → T06 → T10, about 46 h of arm time across 9 days. This is the critical path. T11 and T09 must fit in the same arm schedule.

These run in parallel, because they need no arm time beyond camera captures:

1. T04, T07, T08: perception and controller software. T04 needs only a capture session with both arms parked.
2. T02, T13: small software changes.
3. T12: camera only.

## Schedule

**Revised 2026-12-12 (dual arm now mandatory):** superseded by `MAHJONG_DUAL_ARM_ROADMAP.md` section 4, which interleaves the right arm chain and uses 10 trials per gate.

| Dates | Arm (serial) | Software and perception (parallel) |
| --- | --- | --- |
| 12/12 to 12/13 | T01 preflight, T03 rack and reach | T00, T02, T08, start T04 capture |
| 12/13 to 12/15 | T05 discard, 10 trials (was 20). T11 flip loop | T04 measurement and decision, T07 in sim with a fake client |
| 12/15 to 12/17 | T06 insert, 10 trials (was 20). T09 Hu reveal trials | T07 on real skills, T12 |
| 12/18 to 12/20 | T10 rehearsal, 4 full dual arm scripts (was 5) | Fixes only. No new features |
| 12/21 | Demo | |

**Decision gates.** These protect the demo date:

1. **12/16, drawn tile read (T04).** If the wrist read is below 90% top 1, the helper types draws for the demo.
2. **12/17, Hu push (T09).** If the push succeeds fewer than 4 times in 5, the robot announces Hu on screen and pushes only the near slots it reaches reliably. The helper turns the rest.
3. **12/18, discard plus insert (T05, T06).** If either is below 8/10 (was 16/20), reduce the rack to the slots that passed, and stack the deal so the discards fall on those slots.

## Task details

### T00 Freeze the demo script and rules (P0)

1. **Implementation.** Agree on Option A and write the exact demo script:
   1. Robot seat and opening hand.
   2. A stacked deal giving a robot Hu on its 3rd or 4th draw.
   3. Flowers removed from the set (the tracker rejects them, `game_state._require_face`).
   4. What the helper does at each step.
   5. Which interventions are allowed.
2. **Files.** `docs/demo-script.md` (new). Seed `demos/game_state.py --hand`.
3. **Validation.** Dry run the script in the console with no arm: `demos/game_state.py --interactive --hand ...`.
4. **Acceptance.** The whole team signs off. The console replay ends in Hu for seat 0.

### T01 Arm preflight after 12 idle days (P0, ARM)

1. **Implementation.** Torque off inventory and position read. Calibration verify (file equals registers). Then one approved in air `move_pose --hold 10`. Recheck contact stops at the current servo gains (the 11-30 P 24 note left this open).
2. **Files.** `so101_workspace/scripts/verify_calibration.py`, `move_pose.py`. Update `so101_workspace/diagnostics/STATUS.md`, which is stale since 11-13.
3. **Validation.** Faults zero, voltage 12.3 to 12.6 V, hold drift ≤ 2 counts.
4. **Acceptance.** PASS rows added to STATUS.md with today's date.

### T02 Logged outcome field for every real run (P0)

1. **Implementation.** At the end of `grasp_tile.py`, `stand_tile.py` and `flip_tile.py`, ask the operator for y/n plus a reason, and write `{"outcome": ..., "reason": ...}` into `events.json`. `scripts/label_episode.py` already does this for episodes. Reuse it.
2. **Files.** `scripts/grasp_tile.py`, `scripts/stand_tile.py`, `scripts/flip_tile.py`, a test in `tests/test_grasp_flow.py`.
3. **Validation.** Unit test with the fake client. Then a one line summary script counts successes per day.
4. **Acceptance.** Every real run after this change has an outcome field.

### T03 Real rack and slot reach survey (P0, ARM)

1. **Implementation.**
   1. Build or tape a rack for 17 upright slots at the sim's hand row pose for the left arm (`configs/lack_taiwanese.yaml`). The sim leaves 1 mm between tiles (`tile_gap_m: 0.001`), so the fingers cannot reach between neighbours. The grip must close across the 14 mm thickness near the top of the tile, as the sim's `hand_grasp` does (height 25 mm).
   2. Run IK reach for all 17 slots on the fitted real arm model, with that grip, inside the 360 mm reach filter of the real scripts.
   3. With torque off, pose the arm by hand at 3 slots (near, middle, far) and read the joints.
   4. If fewer than 17 slots pass, change T00: shorten the row, or stack the deal so only reachable slots are discarded.
2. **Files.** `demos/hu_reach_scan.py` (adapt for the left arm), new `outputs/rack_reach/`.
3. **Validation.** Compare the model's predicted joints with the hand posed reads.
4. **Acceptance.** A list of slots reachable for pick and for place, each with joint margins of at least 50 counts.

### T04 Read the drawn tile with the overhead camera (P0)

1. **Implementation.**
   1. The overhead D435i sits on the robot side, so a tile standing toward the robot faces it. Audit job 194 read `6m` on the hanging and standing tile in run 211834 (0.86 to 0.94). Nothing was read in runs 214200 and 220537, because the arm blocked the view.
   2. With the arm parked out of view (no arm motion needed), stand each of the 42 faces by hand at the flip spot, and also in 3 rack slots. Capture with `scripts/capture_yolo_dataset.py`.
   3. Run `jobs/yolo_frames.sh` with `hubot_with_real2.pt` at imgsz 1280.
   4. If the rack reads well, use the same view to read the opening hand, so the helper does not type it.
   5. Fallback: a wrist camera look pose with the gripper fingers masked (they produced false `5z` in job 194).
2. **Files.** New `scripts/read_draw.py`. Results in `outputs/draw_read/`.
3. **Validation.** Top 1 accuracy against the known face list.
4. **Acceptance.** ≥ 90% top 1, otherwise the wrist fallback or the helper (gate on 12/16). Do not start a fine tune before 12/16 unless accuracy is between 70% and 90% **and** a short run on the existing recipe fits in one night. Any training needs its own approval.

### T05 Discard from a rack slot (P0, ARM)

1. **Implementation.**
   1. Wrist camera align over the chosen slot.
   2. Pinch the standing tile near its top across its 14 mm thickness. The real code has grip floors only for the 22 mm width (raw 2256, `flip_tile.TILE_GRIP_MIN_RAW`) and the 30 mm length (`tile_grip_floor`). Add a thickness floor: about 2256 − 8 mm / 0.113 mm per count ≈ 2185, still above the empty close limit 2080. Check it by hand with torque off before any powered grip.
   3. Lift clear of the neighbours, carry, stand it near the discard zone, and tip it **face up**. The real flip loop's lay (`plan_lay` in `scripts/flip_tile.py`) tips backward and leaves the tile face **down**, so it cannot be reused as it is. The sim's `stand_and_tip` in `demos/left_arm_round.py` does the face up tip. Port that motion to the real planner. This is new real motion, so it needs its own sim replay and approval first.
   4. Release, and return home.
2. **Files.** New skill function in `scripts/rack_skills.py`, sharing the planners in `scripts/flip_tile.py` and `scripts/stand_tile.py`. Sim replay in `demos/flip_tile_sim.py`.
3. **Validation.** 10 real trials (was 20, see the cut list in `MAHJONG_DUAL_ARM_ROADMAP.md`) across the reachable slots. Each is logged with an outcome (T02) and a neighbour displacement measured from the overhead frame.
4. **Acceptance.** ≥ 9/10 (was 18/20) discards face up inside the zone, with neighbours moved ≤ 3 mm.

### T06 Draw into spare slot 17, then slot 17 into the gap (P0, ARM)

1. **Implementation.** One gripper cannot hold the draw during a discard, so use the sim's order (`left_arm_round.py`, `close_gap`):
   1. After the flip and the read, carry the standing draw upright into spare slot 17 at the end of the row.
   2. Run the discard (T05).
   3. Move the tile from slot 17 into the gap, aligning with the wrist camera on the neighbours.
   4. If the discard is the drawn tile itself, skip slot 17 and send it from the flip spot straight to the discard area.
2. **Files.** `scripts/rack_skills.py`.
3. **Validation.** 10 real trials (was 20).
4. **Acceptance.** ≥ 9/10 (was 18/20) tiles upright in the slot, facing the robot.

### T07 `turn_controller.py` (P0)

1. **Implementation.** A single process with a small state machine:
   1. AWAIT_DRAW, where the helper confirms the draw is placed.
   2. FLIP, then PARK (out of the overhead view), then READ (T04, or the helper types it).
   3. DECIDE (`practice_strategy.can_hu`, `rank_discards`). On a self draw Hu, go to HU_REVEAL (T09).
   4. INSERT_17 (T06 step 1). Skip this when the discard is the drawn tile.
   5. DISCARD (T05), then VERIFY (T08), then CONFIRM (tracker event).
   6. CLOSE_GAP (T06 step 3).
   7. AWAIT_OPPONENTS (helper console lines), then back to AWAIT_DRAW.

   Any failure pauses for the operator. Events are written to a JSONL log that `demos/game_state.py --replay` can read.
2. **Files.** New `scripts/turn_controller.py` and `tests/test_turn_controller.py`, using the existing `FakeClient` from `tests/test_grasp_flow.py`.
3. **Validation.** A full Option A script runs with a fake arm and recorded camera frames. A failure injection test leaves the tracker unchanged.
4. **Acceptance.** Unit tests pass. One real dry run (arm in air) walks every state.

### T08 Verify the discard with overhead YOLO (P0)

1. **Implementation.**
   1. Mark the robot's discard zone in overhead pixels, in the zone format of `docs/mahjong-system.md`.
   2. After a discard, take 3 frames with both arms parked out of view.
   3. Accept when the same expected face appears in the zone in at least 2 of the 3 frames, at conf ≥ 0.4.
2. **Files.** New `scripts/verify_discard.py`, reusing `src/xlerobot_mahjong/claim_observation.py` zones.
3. **Validation.** 20 staged discards by hand (no arm), including 5 wrong faces and 5 outside the zone.
4. **Acceptance.** Every correct discard is accepted and every wrong or misplaced one is rejected.

### T09 Hu reveal (P0, ARM)

1. **Implementation.** Real trials of the sim's push of the hand row face up, starting with the near slots. Measure which slots succeed. Fallback per the 12/17 gate.
2. **Files.** `scripts/rack_skills.py`, sim reference `demos/left_arm_round.py --hu-only`.
3. **Validation.** 5 trials on a full rack.
4. **Acceptance.** ≥ 4/5 with all reachable slots face up, or the fallback is used.

### T10 Rehearse and measure (P0, ARM)

1. **Implementation.** Run the frozen script end to end at least 5 times. Record the time per robot turn, interventions and failures.
2. **Files.** `outputs/rehearsal/<date>/`, a summary table in the audit file.
3. **Validation.** Replay every log and compare it with the final overhead photo.
4. **Acceptance.** ≥ 3/4 complete dual arm scripts (was 4/5 single arm), each 3 robot turns and the shared Hu reveal, ≤ 2 interventions each, ≤ 10 min per robot turn (was 6, see the turn time estimate in `MAHJONG_DUAL_ARM_ROADMAP.md` section 3), 0 state mismatches.

### T11 Hang flip measurement (P0, ARM)

1. **Implementation.** `flip_tile.py --mode hang --loop 20` with someone at SPACE, after T01 and T02.
2. **Files.** `<run>/loop.json`.
3. **Validation.** The overhead and wrist frame of each cycle.
4. **Acceptance.** ≥ 8/10 (was 17/20) standing, face toward the robot.

### T12 to T20

These are after the demo, or only if P0 finishes early. T12 adds a live accuracy number for M1. T13 adds flower events to the tracker. T14 and T15 are the first steps toward Option B. T16 and T17 are robustness work. T18 to T20 are optional. The dual arm plan (`MAHJONG_DUAL_ARM_ROADMAP.md`) adds DA1 (pin the arm in `ArmClient`, P0, 1 h) and DA2 (read only watch of the right arm in T07, P1, 3 h) before the demo. Everything else in it is after 12/21.

## Checklist

### Before 12/14

1. [ ] T00 Demo script and stacked deal agreed, flowers removed. **Revised 2026-12-12 (dual arm now mandatory):** draw slot and buffer outlines marked, both arms' roles in the script
1. [ ] Dual arm items due by 12/14: see `MAHJONG_DUAL_ARM_ROADMAP.md` section 8
2. [ ] T01 Preflight passed, STATUS.md updated
3. [ ] T02 Outcome field written by every real run
4. [ ] T03 Rack built, reachable slot list recorded
5. [ ] T08 Discard zone marked, staged verification test passed

### Before 12/17

1. [ ] T04 Overhead read measured on 42 faces, decision recorded (overhead, wrist or helper)
2. [ ] T05 Thickness grip floor checked by hand, discard skill ≥ 9/10 logged
3. [ ] T11 Hang flip loop ≥ 8/10 logged
4. [ ] T07 Turn controller passing with the fake arm and recorded frames
5. [ ] T09 Hu reveal trials done, decision recorded (push or fallback)

### Before 12/20

1. [ ] T06 Slot 17 insert and gap close ≥ 9/10 logged
2. [ ] T07 Real dry run through every state
3. [ ] T10 Four dual arm rehearsals, ≥ 3 complete, ≤ 10 min per robot turn
4. [ ] Demo day kit: spare tiles, the printed script, power switch at hand, both wrist cameras on the correct USB ports

### Deferred, after 12/21

1. [ ] T12 Live overhead accuracy session
2. [ ] T13 Flowers in the tracker
3. [ ] T14 Real robot Pong
4. [ ] T15 Arm wall draw
5. [ ] T16 Speed increase
6. [ ] T17 Detector negatives
7. [ ] ~~T18, T19~~ now P0, see `MAHJONG_DUAL_ARM_ROADMAP.md`
9. [ ] T20 Defense in the strategy
