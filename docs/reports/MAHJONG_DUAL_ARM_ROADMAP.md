# HuBot dual arm roadmap

Audit date 2026-12-12, rewritten the same day after the requirement correction: dual arm collaboration is mandatory for the 12/21 demo. Third of three dual arm files. It covers the implementation steps, the evaluation protocols and the critical path. Evidence is in `MAHJONG_DUAL_ARM_AUDIT.md`, the design in `MAHJONG_DUAL_ARM_ARCHITECTURE.md`.

## 1. The demo, as it now stands

The demo is **Option A2**, the system audit's Option A with both arms working every robot turn:

1. The helper places the drawn tile face down inside the marked draw slot (proposal slide 9 already has a helper and a draw slot).
2. **Right arm:** picks it and puts it on the buffer, then parks. The overhead camera verifies the buffer.
3. **Left arm:** fetches it from the buffer to the flip spot, flips it, and parks. The camera reads it.
4. The controller decides. **Left arm:** inserts the draw into slot 17, discards, verifies, closes the gap.
5. Three or four robot turns in a row with a stacked deal, ending in a Hu.
6. **Hu reveal by both arms in sequence:** the left arm pushes its slots, then the right arm pushes slots 10 to 12 (more if DA3 allows).

One arm moves at a time. Every move is allocated, authorized and verified by the one coordinator.

Whether this replaces the proposal's "Play one full hand with three humans" is a decision for the team and the course staff (audit section 10).

## 2. Milestones D0 to D8

| Milestone | Acceptance criteria | Current evidence | Status | Depends on | Tasks | Target |
|---|---|---|---|---|---|---|
| **D0** Both arms connected and independently controllable | Each arm: hello naming its arm, `positions`, hold 10 s, hover pose and back within 10 counts, no faults, below 50 °C. Both servers running at once in the coordinator | Right passed 2026-11-25, left 2026-11-19. Both servers together in VR run `20261126-180011-vr`. Idle since 2026-11-30 | VERIFIED ON REAL HARDWARE, recheck needed | T01 | DA1, DA4 | 12/12 to 12/13 |
| **D1** One world frame | Both base positions measured with a tape from the table edges, torque off. Each arm hovers 20 mm above 5 marked points. Tip offset ≤ 10 mm for both arms, measured from above with a ruler. Right overhead correction measured | Both bases fitted from one marker. Correction for the left only | PARTIALLY IMPLEMENTED | D0 | DA5 | 12/13 |
| **D2** Each arm picks and places on its own | Left: already shown. Right: 10 trials from the draw slot to the buffer, other arm parked. ≥ 8 of 10 inside the buffer outline, no contact stop | Right never touched a tile | Left VERIFIED, right NOT STARTED | D1, DA6, DA7, DA8 speed review | DA8 | **Gate 12/16** |
| **D3** Sequential collaboration through the buffer | 10 trials of right pick, then left fetch to the flip spot. ≥ 8 of 10 delivered. No left motion while the right arm is away from its park pose. Every motion has an allocation, a barrier and an authorization in the log | None | NOT STARTED | D2, DA9, DA16, DA17 | DA10 | **Gate 12/17** |
| **D4** One complete dual arm turn | The Option A2 turn above. 4 of 5 complete with at most one helper intervention each, each within 10 minutes | Simulation only, and only for a left arm turn plus a two arm Hu with the right arm out of review | NOT STARTED on hardware | D3, T05, T06, T07, T08 | DA11 | 12/18 |
| **D5** Consecutive turns | 4 rehearsals, each 3 robot turns in a row and the shared Hu reveal. ≥ 3 of 4 complete. Tracker and rack agree after every turn. The Hu split is computed by the allocator from the measured per slot results, and each slot's `allocation` event is in the log | None | NOT STARTED | D4, T09, DA19 | DA12 (inside T10) | **12/20, the demo bar** |
| **D6** Parallel execution of independent tasks | Architecture section 6.4 entry tests, then 20 parallel runs with zero contacts | Simulation, out of review | VERIFIED IN SIMULATION only | D5 | DA13, DA14 | After the demo, optional |
| **D7** A complete physical round | One full hand with the robot at one seat | None | NOT STARTED | D5, T13, T14, T15 | Option B | Decision needed |
| **D8** Recovery from dual arm failures | For the demo: 3 injected failures (tile dropped over the buffer, stop during the right pick, stale right reading) each end safe with the tracker unchanged, and the turn completes after operator recovery. After the demo: ≥ 4 of 5 automatic | None | NOT STARTED | D4 | DA15 (demo part inside T10) | 12/19 (basic) |

## 3. Implementation steps before 12/21

All are P0 unless marked. Effort is software hours, **ARM** marks arm time. Every ARM item needs its own approval and the hardware safety checks.

| ID | Step | Depends on | Effort | Acceptance |
|---|---|---|---|---|
| DA1 | Pin the arm: `ArmClient(arm=...)` sets `SO101_ARM` in its subprocess, `arm_server.py` names its arm in the hello reply, and the client refuses a wrong one. `arm_server.py` lives in the workspace shared with the other class project. The new hello field is additive, so existing clients are unaffected | approval of the source change | 1 | A fake server naming the wrong arm is refused. Existing tests pass |
| DA3 | Right wrist reading at the Hu pose, torque off, arm moved by hand (was T18) | none | 1 **ARM**, torque off | Reading and photo recorded. Decision on a range review |
| DA4 | Right arm D0 recheck (the left arm's is T01) | DA1 | 1.5 **ARM** | D0 criteria |
| DA5 | Shared frame check and right overhead correction | DA4 | 2 + 3 **ARM** | D1 criteria |
| DA6 | Check which jaws the right arm has. Measure its grip references torque off, as was done for the left | DA4 | 1 + 1 **ARM** | Values recorded in its config |
| DA7 | Arm aware skills: `RealArmModel(arm=...)` and per arm constants (grip floors, roll window, rest pose) in the pick and fetch code. A rack and draw slot mask for the overhead detector (`detect_tile.detect(top, ignore=...)`), so the fetch finds the buffer tile with a full rack present | DA1, DA6 | 8 | Pick runs in sim on either arm with that arm's limits. **Needed by 12/14** |
| DA8 | Review the right arm's whole arm speed (20 → 100 counts/s, max move 400 → 800) with hover tests, then the `R_PICK_DRAW` trials | DA5, DA7, approvals | 2 + 3 **ARM** | D2 for the right arm |
| DA9 | Coordinator: T07 owns both servers, a fixed role table as the allocator, zones and one motion token, the buffer barrier, stop both, `allocation` and `sync` events | T07 | 10 | Architecture tests 1 to 9 with fake arms |
| DA10 | Buffer chain trials, with a full rack on the table | DA8, DA9, DA16, DA17 | 3 **ARM** | D3, and the fetch never picks a rack tile instead of the buffer tile |
| DA11 | First full dual arm turn | DA10, T05, T06, T08 | 3 **ARM** | D4 |
| DA12 | Consecutive turn rehearsals | DA11, T09 | inside T10 | D5 |
| DA16 | Rack clearance in the real planner: standing tiles 30 mm high in the rack zone, transit over the rack at least 50 mm up or around it | none | 4 | A planned path that would pass 20 mm over a standing slot is refused in a unit test. **Needed by 12/14** |
| DA17 | Arm to arm check in the real planner: reuse `vr_teleop.gap_between()` on every leg of the active arm's plan against the idle arm's measured pose, minimum 80 mm | DA9 | 2 | Unit test with the idle arm placed near the path refuses the plan |
| DA18 | Record a rest pose for each arm where it rests on its own stops (`rest_folded` for the left, a new entry in `configs/right/poses.json` for the right, a config change that needs approval). Between its tasks the idle arm sits there with torque off, so it never holds torque for long | DA4 | 0.5 **ARM** | After `release` at that pose, every joint moves less than 40 counts. Enabling torque again there causes no jump |
| DA19 | Right arm's share of the Hu reveal (slots 10 to 12), added to T09 | DA8, T09 | 2 **ARM** | 3 of 3 faces up in 3 of 4 trials |
| DA20 | Dashboard slice for both arms (the old C9, now P0, plus the both arm panels) | T07, DA9 | 12 | `MAHJONG_DASHBOARD_DESIGN.md` section 9 and the both arm rows |
| DA21 | Fallback `R_PUSH_DRAW`: the right arm pushes the draw onto the buffer. Only if the 12/16 gate fails | DA8 result | 3 + 2 **ARM** | ≥ 8 of 10 end inside the buffer outline (±15 mm) |
| DA2 | Read only right arm watch with `joint_stream.py` (sessions where the right arm does nothing) | | 3 | P2 now. The demo uses `positions` on the right arm's own server |

### Capacity

1. **Old P0 (single arm):** about 86 h, of which about 57 arm hours.
2. **Added by the dual arm items:** about 40 h of software and about 20 arm hours at 10 trials per gate (DA3 1, DA4 1.5, DA5 3, DA6 1, DA8 5, DA10 3, DA11 3, DA18 0.5, DA19 2). At 20 trials per gate it is about 26 arm hours.
3. **Arm time available:** 12/13 to 12/20 is 8 days. At 7 arm hours a day that is 56 hours. One rig and one operator, so arm time is serial.
4. **Demand:** 57 + 20 = 77 arm hours. **About 21 hours over.**

Ordered cut list (arm hours saved):

1. 10 trials per gate instead of 20 for T05, T06 and T11 (about 8.5). With 10 trials, 9 of 10 has a 95% Wilson interval of about 60% to 98%, so these gates catch only large problems.
2. T03 surveys only the slots the stacked deal uses (about 3).
3. T09 Hu reveal: 3 trials instead of 5. The left arm pushes only the slots it pushes reliably, the right arm pushes 10 to 12, the helper turns the rest (about 3).
4. T10 rehearsal: 4 full scripts instead of 5 (about 2).
5. Start T01, DA3, DA4 and DA6 on 12/12 if the operator approves, which adds one day (about 5).

Cuts 1 to 4 bring demand to about 60.5 arm hours. Item 5 raises capacity to about 61. **That leaves about half an hour of slack, less than one failed gate costs.** The push fallback DA21 (2 arm hours) does not fit in that slack. If the 12/16 gate fails, the plan must step down to 2 consecutive turns.

**Turn time with both arms (estimate).** Option A2 adds two primitives to each robot turn. The right arm's pick is like the left arm's fetch, which took about 83 s in run `20261130-220537-grasp` (from the first overhead read to letting go at the start spot). At the right arm's current 20 counts/s, each 300 count move took 24 to 26 s in its 2026-11-25 log, so the same pick would take roughly 4 to 5 minutes. The left arm's fetch from the buffer adds about 1.5 minutes. A robot turn is then about 8 to 9 minutes if the right arm's speed review is approved, and about 11 to 12 minutes if it is not. Three robot turns, nine human turns and the Hu reveal make a demo of roughly 35 to 45 minutes. A flip spot that both arms reach would remove the fetch, but it needs a new flip tuned in sim and on hardware, so it is an option for after the demo. If any gate fails or the operator cannot give 7 arm hours a day, the next step down is 2 consecutive turns instead of 3, still with both arms.

Software: about 29 h left from the old P0, 8 h from the turn control audit and 40 h here, about 77 h over 8 days across three people. That fits, but DA1, DA7 and DA16 must land by the morning of 12/14, because the first right arm trials need them.

## 4. Schedule and gates

| Date | Arm (serial) | Software (parallel) |
|---|---|---|
| 12/12 | If approved: T01 left preflight, DA4 right recheck, DA3 wrist reading, DA6 jaws | DA1, DA7 start, DA16, T00 with the draw slot and buffer outlines |
| 12/13 | DA8 speed review, DA5 shared frame, DA18 park pose, T03 (reduced) | DA7 done, T07 and DA9 in sim, T02, T08 |
| 12/14 | DA8 right pick trials (10), T11 flip loop (10) | DA17, T04 capture and measurement |
| 12/15 | T05 discard trials | T07 and DA9 on fake arms, DA20 start |
| 12/16 | T05 done. **Gate: right pick ≥ 8 of 10, else DA21 push fallback.** **Gate: T04 draw read** | DA21 only if needed |
| 12/17 | T06 insert (10), DA10 buffer chain (10). **Gate: buffer chain ≥ 8 of 10** | T07 and DA9 on real skills |
| 12/18 | DA11 first full dual arm turn, T09 with DA19. **Gate: Hu reveal** | DA20 done |
| 12/19 to 12/20 | T10 rehearsals (4), each 3 turns and the shared Hu, with the D8 injected failures in one of them | Fixes only |
| 12/21 | Demo | |

## 5. Critical path

```mermaid
flowchart LR
    DA1[DA1 pin the arm] --> DA4[DA4 right D0]
    T01[T01 left preflight] --> T03[T03 rack survey]
    DA4 --> DA5[DA5 shared frame]
    DA4 --> DA6[DA6 right jaws] --> DA7[DA7 arm aware skills]
    DA5 --> DA8[DA8 right speed review and picks]
    DA7 --> DA8
    DA16[DA16 rack clearance] --> DA8
    DA8 --> DA10[DA10 buffer chain]
    T07[T07 controller] --> DA9[DA9 coordinator] --> DA10
    DA17[DA17 arm to arm check] --> DA10
    T03 --> T05[T05 discard] --> T06[T06 insert] --> DA11
    DA10 --> DA11[DA11 full dual arm turn]
    T08[T08 verify] --> DA11
    T11[T11 flip loop] --> DA11
    DA11 --> T10[T10 rehearsal, D5]
    T09[T09 and DA19 Hu reveal] --> T10
```

The serial arm chain is now T01 → T03 → T05 → T06 → DA11 → T10, with the right arm chain DA4 → DA5 → DA8 → DA10 feeding DA11. Both share the one rig, so the schedule in section 4 interleaves them.

## 6. Evaluation protocols

### 6.1 Per milestone

The acceptance column in section 2 is the protocol. Every trial is logged with an outcome (T02), its run folder, and its allocation, barrier and authorization events.

### 6.2 Single arm against dual arm

The requirement decides adoption, so this is a measurement for the report, not a decision rule. It is P2 before the demo and best done after it.

1. **Conditions.** S: the left arm does the whole Option A2 turn alone, including the draw slot pick at 31° tilt. D: the Option A2 split.
2. **Design.** Same table, deal, helper and operator. Alternate in blocks of 2 turns. At least 10 turns each, 20 after the demo.

| Metric | Definition | S | D |
|---|---|---|---|
| Action success rate | Primitives verified on the first try, divided by primitives attempted | | |
| Turn completion rate | Turns reaching DISCARD_CONFIRMED with at most one intervention | | |
| Average turn time | Robot turn start to DISCARD_CONFIRMED, median and interquartile range | | |
| Collision incidents | Contact stops or measured contact between the arms, or with the other arm's tiles | | |
| Near collisions | Planned or measured gap below the minimum plus 20 mm | | |
| Human interventions | Helper or operator actions beyond the script | | |
| Physical tile moves | Pick and place operations per turn (D has one more: the buffer hop) | | |
| Recovery success rate | Failures that ended with the turn completed, divided by failures | | |

Expected, to be checked: D adds one tile move and the right arm's speed per turn, so it may be slower than S. Its gain is the draw slot pick at 4° instead of 31°, which may raise the first try success rate. Report whatever the data shows.

## 7. After the demo

| ID | Step | Effort |
|---|---|---|
| DA2 | Read only watch for sessions without the right arm | 3 |
| DA13, DA14 | Parallel entry tests, then parallel Hu reveal or paired tasks (D6) | 22 + 14 **ARM** |
| DA15 | Automatic recovery for D8 | 6 + 6 **ARM** |
| T15 for the right arm | Wall tail draws into the buffer, toward Option B | 16 + 10 **ARM** |
| T14 with both arms | Claims: right fetches the claimed tile, left builds the meld | 20 |
| D7 | Full round (Option B in the system audit) | 80 to 120 |

## 8. Checklist

### By 12/14

1. [ ] Team decisions recorded: DA1 source change, right speed review, right first tile contact, demo commitment (turns or full hand)
2. [ ] DA1 pin the arm. **Partly done 2026-12-14:** `ArmClient` now sets `SO101_ARM=left` (`scripts/grasp_tile.py:98` to `:100`). Still open: `arm_server.py` naming its arm in the hello reply, and the client refusing a wrong one
3. [ ] T01 and DA4: D0 for both arms
4. [ ] DA3 right wrist reading, DA6 right jaws
5. [ ] DA5 shared frame (D1), DA18 right park pose
6. [ ] DA7 arm aware skills, DA16 rack clearance
7. [ ] T00 demo script with the draw slot and buffer outlines marked on the table

### By 12/17

1. [ ] DA8 right pick ≥ 8 of 10 (D2), or DA21 push fallback decided
2. [ ] DA9 coordinator and DA17 arm to arm check passing on fake arms
3. [ ] DA10 buffer chain ≥ 8 of 10 (D3)
4. [ ] T05 and T06 at 10 trials each

### By 12/20

1. [ ] DA11 full dual arm turn (D4)
2. [ ] T09 with DA19 shared Hu reveal
3. [ ] DA20 dashboard with both arms
4. [ ] T10 four rehearsals, each 3 turns with both arms and the shared Hu (D5), one with injected failures (D8 basic)
