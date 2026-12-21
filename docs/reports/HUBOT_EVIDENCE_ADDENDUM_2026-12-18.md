# HuBot: Evidence Addendum to the Progress Report of 18 December 2026

Date: 18 December 2026. Evidence cut off at 12:16 CST. No arm moved and no configuration changed for this addendum. Everything below was read from logs, pictures and code.

This addendum answers twelve follow up questions. It uses the evidence classes of the main report (`HUBOT_PROGRESS_REPORT_2026-12-18.md`): PHYSICAL, SIM, OFFLINE, NOT TESTED, NOT BUILT. Only PHYSICAL counts as physical success here.

Paths: run logs are in `/mnt/hdd/mahjongbot/grasp_runs/<run>/events.json` (shortened to `<run>` below). Code paths are relative to the `MahjongBot/` folder. Pictures are in `HUBOT_PROGRESS_REPORT_2026-12-18_images/`.

**Corrections to the main report.** Answering these questions showed three errors in the main report. They are now fixed there, with a note at its top.

1. The twin does receive live encoder readings (question 8).
2. The hand insert is wired into the live "Full turn" (question 4).
3. The cause of the 19:34 stop at the shared spot B is not confirmed (question 12).

---

## 1. Physical pickups per arm and tile type

### How the counts were made

1. Every `events.json` from 19 November to 18 December was read by one script. There are 409 run folders. 98 of them have no `events.json` and are not counted.
2. A **grip** is a logged status "Gripping (gripper at …)", "Gripping the tile …", "Tile contact at …" or, for flips, a `pinch` event. These are written only after the jaws stop on something. The line "Gripping across the tile's 30 mm side" is only the plan and is not counted. A **miss** is the logged status "Missed: the jaws closed to …".
3. **Gripped** counts tiles (runs), not grip events. A November relocate then stand run grips the same tile twice and counts once.
4. **Lifted** means the run went past the lift step without a stop in it.
5. **Placed** for wall tiles means the wrist picture after release shows one flat tile at the destination (main report image 06). November outcomes after the lift are mostly operator reports (`MAHJONG_SYSTEM_AUDIT.md`, table 2.2), and are not counted as placements here.

### Counts

| Arm | Tile type | Jaws closed on a target (runs) | Gripped | Lifted clear | Placed at a destination | Runs |
|---|---|---|---|---|---|---|
| Right | Connected wall, upper | 7 | 7 | 7 | 3 | gripped: 20261216-161655, 192005, 221534, 222809, 224006, 20261217-193417, 205858. Placed: 222809, 224006, 205858 |
| Right | Connected wall, lower | 3 | 3 (all W02) | 3 | 1 | 20261215-200830, 20261216-140751, 141706 (placed) |
| Left | Connected wall, upper | 1 | 1 (W39) | 1 | 1 | 20261216-200518 |
| Left | Connected wall, lower | 0 | 0 | 0 | 0 | |
| Left | Isolated loose tile (November, command line, old model, 100 counts/s) | 23 | 20 | 18 | not counted (operator reports) | 19 Nov 194632, 195801. 20 Nov 204212, 204751 (both stopped in the lift), 205409, 210054. 23 Nov 165056, 185643, 193402, 204627, 210238, 213058, 214531. 25 Nov 192610, 210806. 30 Nov 143809, 151205, 202355, 214200, 220537. Misses: 20261119-192815, 20261123-192211, 20261125-204152 |
| Right | Isolated loose tile | 0 | 0 | 0 | 0 | |
| Left | Isolated tile at the flip spot, pinch of one end (hang flip) | 9 | 8 | not counted | stood: 3 (20261130-211834 operator report, 20261217-171354 and 221153 by picture) | November: 203635, 210229, 210640, 211834, 214200, 220537. December: 171354, 221153. Miss: 20261217-161848 |
| Left | Hand tile (H01 to H17) | 0 | 0 | 0 | 0 | No run ever closed the jaws on a hand tile |
| Right | Hand tile | 0 | 0 | 0 | 0 | |

Two November runs (20261130-214200 and 220537) appear in both the loose tile row and the flip row: each first gripped the tile to move it, then pinched the same tile for the flip.

Attempts that never reached the jaw closing are not in the "jaws closed" column. These include refusals by the wrist lineup, refusals by the checks before torque on, and stops before the grip. Wall attempts including those refusals were 16 upper and 5 lower for the right arm and 1 for the left (main report, section 5).

In December no isolated tile was gripped. All four website flips that first had to move the tile (20261216-202150, 20261217-164839, 210909, 221037) stopped before the grip.

**Hand tiles are only pushed, never picked.** In the hu reveal runs of 16 and 17 December the left arm issued 87 push commands in 13 runs and the right arm 51 in 8 runs. These are commands, not outcomes. The outcome count from the pictures (main report: 87 of 94 tiles flat in the fast pushes) uses a different set of runs and must not be combined with these numbers.

---

## 2. Generalized 3D targets with IK, or hand tuned corrections?

**Generalized targets, one IK, closed loop wrist correction. No per tile correction table is used for picking.** Some fixed spots and some per hand cell corrections exist. They are listed below.

### How a wall pick target is formed (code path)

1. The slot centre and yaw come from the printed layout definition (`scripts/layout_target.py`, `WALL`), at the layer height (`LAYERS`). Same rule for all 80 wall slots.
2. The pick press must pass the stack check (`layout_target.locate` → `slot_interlock`, `scripts/layout_target.py:154` to `215`).
3. Inverse kinematics: `RealArm.ik` (`scripts/real_arm_model.py:224`). It is a numerical least squares solve on the calibrated MuJoCo model of each arm (`configs/real_joint_map[_right]_calibrated.yaml`). It puts the jaw tip at the goal with the fingers as near vertical as reach allows. The same solver is used for every target.
4. Above the slot the wrist camera registers the printed grid and fits the tile (`grasp_tile.wall_match`, `scripts/grasp_tile.py:1140`). The arm then moves to the measured tile, not to the nominal centre. Before the grip it aligns until the tile is within tolerance of the jaw centre (`grasp_tile.py:997` to `1013`).
5. Every run logs which calibration it used. For example 205858 logs survey `fba8b480…`, joint map `a0c72303…` and motion profile `00b5c30b…`.

### Corrections and fixed values that exist

| Item | Where | Per position? | Active in the current website paths? |
|---|---|---|---|
| Slot prior: median of the last 5 accepted wall registration shifts **per arm** (not per slot) | `grasp_tile.slot_prior`, `grasp_tile.py:1340`, data `grasp_runs/slot_prior.json` | No | Yes, only to break near ties in the print lineup (code comment at `grasp_tile.py:1350`). It does not move the target |
| Overhead to arm offset (+26.0, −1.3) mm, measured 20 November | `configs/real_arm_corrections.yaml` | No, one offset per survey file | **No.** Keyed to the November survey `stand_trial_20261120`. Read only by the old command line `stand_tile.py` and `flip_tile.py`. The website flip sets it to zero (`web_flip.py:235`). The wall pick path does not read it |
| Base offset | same file | No | Zero since 19 November |
| Hand cell sag table (H01 to H17, 12 to 36 elbow counts) | `configs/hu_sweep_sag.json`, used by `hu_sweep.py:174` | **Yes, per hand cell** | Only for the air sweep of the hu zigzag (`WebAirSweep`, `web_motion.py:184`). The two arm hu path does not load it |
| Hu push lag per arm | `configs/hu_fast_lag.json`, `hu_fast.py:57` | No, per arm and joint | Yes, in the fast hu push |
| Hu trim learned during a run (at most 20 counts) | `hu_push.py:60` to `62`, `945` | No, it adapts from the last push | Yes, in hu pushes |
| Fixed turn spots: flip spot F (−48, 85) mm, shared spot B (−40, 16) mm, river DH07 and DH14 | `web_turn.py:44`, `45`, `54` | Fixed workspace spots chosen by hand from reach and planning scans | Yes. They are not corrections. They are the only spots where the flip plans and both arms meet |
| Wall row drift gate (left wall stacks stand 2 to 8 mm toward HuBot) | `layout_register.row_drift_gate` | Per wall row | Yes, it decides which stack the registration takes. It does not set a target |

---

## 3. Latest measured positioning errors after calibration

All of these are **wrist camera model errors**: the offset between where the calibrated arm model expects printed cells or tiles in the wrist image and where the camera sees them. They measure the camera and the arm model together. **No independent measurement of the gripper position exists** (0 samples with another instrument). The registration searches in 1 mm steps.

| Measurement | Arm | Runs (date) | n | Median | p95 | Max | Notes |
|---|---|---|---|---|---|---|---|
| Hand row registration before each hu push | Left | 20261217-204114, 211254, 214826, 222411 (20:41 to 22:24) | 28 cells | 1.4 mm | 5.7 mm | 5.8 mm | Yaw ≤ 1° |
| Hand row registration | Right | 20261217-204115, 211255, 214827, 222411 (20:41 to 22:24) | 24 cells | 4.0 mm | 4.1 mm | 4.5 mm | Nearly constant +4 mm along x at H01 to H06. This is a **bias**, not scatter. Yaw ≤ 1° |
| Hand row registration during the right arm drift | Right | 20261217-145532, 171707, 174601, 194152 (14:55 to 19:41) | 27 | 14.1 mm | 17.5 mm | 18.4 mm | Yaw 4° to 5°. Gone after the 20:02 calibration sweep |
| Hand row registration | Left | 20261216-200948 to 213808 | 31 | 2.8 mm | 5.0 mm | 5.7 mm | |
| Wall slot registration at the pick (model error) | Right | 8 runs 16 to 17 Dec, without 193417 | 8 | 2.6 mm (1.0, 2.0, 2.0, 2.0, 3.2, 3.6, 3.6, 4.2) | | 4.2 mm | 193417 (drift): 21.4 mm |
| Wall slot registration | Left | 20261216-191442 (dry), 200518 | 2 | 3.2 and 4.1 mm | | | |
| Destination check before release (correction applied) | Both | 141706, 200518, 222809, 224006, 205858 | 5 | 3.2 mm (3.2, 2.2, 3.2, 0.0, 4.1) | | 4.1 mm | Accepted margins 0.25 to 0.39 mm |
| Residual before the grip (convergence, not accuracy) | Both | 10 wall picks 16 to 17 Dec | 10 | 1.8 mm | | 3.0 mm | Shows the loop converged, not where the jaws really are |
| Calibration held out low poses (main report section 3) | Left / Right | fits of 16 Dec / recheck 17 Dec 20:02 | 6 / 6 | 2.53 / 3.08 mm | | 4.12 / 6.00 mm | |

The one indirect physical hint: every one of the 5 placements left one flat tile at the destination (wrist pictures). Whether it sat within 2 mm or 5 mm of the intended point was not measured.

---

## 4. Can both arms do draw, transfer, flip, identify, discard, insert?

**No. Neither arm, and not both together.** No run has ever gone past the draw. `grasp_runs/turns.jsonl` holds 2 turn starts, both "stopped" in DRAW_TILE.

| Step | Arm in the implemented plan | Code | Physical attempts | Physical successes |
|---|---|---|---|---|
| Draw from the wall | Right W01 to W06 (to B). Left W32 to W40 straight to F | `web_turn.py` `draw` | Right: 10 grips (section 1). Left: 1 grip, to open table | Right wall to open table 4, left 1. Wall to B: 0. Left wall to F: never tried |
| Transfer at B | Right places, left takes | `web_turn.py:45` | Right place at B: 2 | **0.** Left take from B: never tried |
| Flip | Left, at F | `web_flip`, hang flip | 3 pinches (2 Dec plus 1 miss), each on a tile already at the spot | 2 stood. Never directly after a draw |
| Identify | Overhead YOLO vote at F (share 0.95, else the operator names it, `web_turn.py:62` to `64`) | `web_turn.py` `read` | 1 recorded flip, outside a turn | Majority right (7s in 284 frames, 9s in 61). Under the 0.95 rule this would have gone to the operator |
| Discard (push F onto DH01) | Left | `web_turn.py:216` | 0 | 0 |
| Insert the drawn tile, take a hand tile out | Left, H07 to H15. Other cells: a person | `web_turn.py:574` to `620` → `hand_insert.HandCarry` | 0 | 0. **Wired into the live "Full turn"**. The first use of each kind runs a dry run and asks "Yes lets the arm do it now". None of the 409 run folders is an insert, take out or carry run, and no `turn.json` (in `outputs/integration/web_motion/` or any live session) holds an approved dry run. SIM only: 106 of 108 |

The right arm cannot reach F, DH01 or the hand for insertion (main report section 6). So in the implemented plan the right arm only draws, and every step after the transfer belongs to the left arm.

The longest chain of steps physically joined in one run is **wall pick, carry, place on open table** (5 times).

---

## 5. Longest uninterrupted physical gameplay sequence

"Uninterrupted" here means no operator key press and no stop after the start press.

| Sequence | Run | Duration | Content | Operator input after start |
|---|---|---|---|---|
| **Longest by time** | 20261217-145457-hu-both (slow push) | 605.8 s | Both arms at once: left 10 pushes (H16 to H07), right 6 (sub run 20261217-145532-hu-right). 16 tiles pushed, H17 was empty | 0 key presses. One information message: "no tile stands at H17" |
| **Longest at the current speed** | 20261217-174601-hu-both (fast push) | 171.8 s | Left 11 pushes, right 6. 17 pushed, 16 lay flat (pictures, main report) | 0 key presses, 0 operator messages |
| Latest | 20261217-222411-hu-both | 173.3 s | Left 10, right 6. 16 pushed, 15 flat. H07 left standing | 0 key presses. 3 "check H07 or H08" messages |
| Longest single tile manipulation chain | 20261217-205858-grasp | 88.8 s | Right W01 upper, wall pick, carry, wrist destination check, place on open table | 1 key press |
| Longest turn attempt | turns.jsonl, 17 Dec 19:34 | 137 s until the stop | Draw only | Stopped above B |

The hu reveal is a single game action (the end of a won hand). **No physical sequence of two different game actions has ever run** (for example a draw followed by a discard).

---

## 6. Execution times per primitive

Speed profiles: **current** = travel 150 counts/s, streaming 200 counts/s at 600 counts/s², contact descents 20 counts/s (saved 17 December 02:16). **Old** = before that (left travel and streaming 100, right streaming 20). **Nov** = November command line runs at 100 counts/s with the old arm model. Times come from the event timestamps.

| Primitive | Run(s) | Profile | Time | Operator input in the run |
|---|---|---|---|---|
| Wall pick and place on open table, right | 20261217-205858 | current | 88.8 s total. Wall lineup done at 12.3 s, grip at 42.6 s, carry starts 43.2 s, destination check 58.5 s, release and return start 78.5 s. The two contact descents take 24 s of it | 1 key |
| Wall pick and place, right | 20261216-222809, 224006 | old | 163.9 s, 147.4 s (grip at 63.5 s, 59.7 s) | 0 keys (auto continue) |
| Wall pick and place, right | 20261216-141706 | old | 226.7 s (grip at 98.7 s) | 6 keys |
| Wall pick and place, left | 20261216-200518 | old | 216.5 s (grip at 90.9 s) | 0 keys |
| Isolated loose tile, start to grip, left | 11 runs, 19 to 30 Nov | Nov | median 69.8 s (45.1 to 228.6 s) | auto continue in most |
| Relocate then stand a loose tile, left | 20261123-214531 fastest | Nov | 142.6 s | auto continue |
| Hang flip, left | 20261217-221153 | current | 84.1 s total. Pinch at 26.5 s, swing up from 59.6 s, return starts 73.8 s | 1 key |
| Hang flip, left | 20261217-171354 | current | 176.0 s (pinch at 137.3 s) | 6 keys |
| Hu push per tile, fast, both arms in parallel | 174601, 222411 | current | Each arm's interval between its own pushes (median): left 12.1 s and 13.5 s, right 12.9 s and 13.3 s. Whole reveal 171.8 s and 173.3 s, which is about 11 s of total time per tile because both arms push at once. The main report's "about 10 s per tile" meant this total, now restated there | 0 keys |
| Hu push per tile, slow | 145457 | current | left median 48.7 s per push. Whole reveal 605.8 s | 0 keys |
| Move to the default position | 21 runs, 17 to 18 Dec | current | median 8.3 s of movement (5.5 to 11.2). Over 16 to 17 Dec (both profiles): 9.3 s from the run start to arrival (n 32), 8.5 s of movement (n 28). The main report's 9.8 s could not be reproduced and is replaced there by these | press and countdown |
| Fold | 12 runs, 17 to 18 Dec | current | median 6.9 s (6.1 to 12.7) | press |
| Place at B, take from B, push to DH01, insert, take out, river move, full turn | | | **NOT TESTED physically** | |

---

## 7. Disturbed hand tiles in the photographs

**Summary.** The disturbed hand tiles in the main report's image 06 (runs 222809 and 224006) were **not caused by the wall picks in those pictures**. They were left over from the left arm hu reveal tests earlier that evening. A hu reveal pushes hand tiles flat on purpose. The table was not reset before the wall pick tests. A second disturbed hand row (16 December, 12:26 to 14:17) was already there before any arm run that day, and a person repaired it in the middle of run 141706. Robot caused hand disturbances that were **not** intended are listed in point 4.

### Evidence

1. **Hu tests at 20:14 to 21:38.** In 20261216-212029-hu-left the hand row is upright at the start and the left part lies flat at the end. That is the intended hu result. 20261216-213808-hu-left starts and ends in that state (image 08, rows 1 and 2).
2. **The wall picks did not change the hand row.** 20261216-213808-hu-left end and 20261216-221534-grasp start show the same row (image 09, last two rows). In 222809, 224006, 200518, 193417 and 205858 the hand row at the end matches the start. Only the picked wall tile changed (start and end overhead pictures of each run, image 08 rows 5 and 6).
3. **A person touched the table between runs.** The end picture of 20261216-222633-grasp shows a person's hand at the right end of the hand row (image 08, row 4). The end picture of 20261217-205858 shows a person's arm over the marker (main report image 06, last row).
4. **16 December, 12:26 to 14:17.** The middle of the hand row (around H08 to H12) is empty, with the tiles at the gap edges leaning. It is identical at the end of the air only calibration sweeps 20261216-122658-dry and 132738-dry (`end_overhead.png` of each), at the start and end of 140751 and 141520, and at the start of 141706 (image 09 shows all of these except 122658). None of these runs touched a hand tile. The logs do not say how the row got that way before 12:26. Inside 141706 the gap is still there at 147 s (`above_destination_overhead.png`) and gone at 199 s (`placed_overhead.png`). The arm was carrying a wall tile to the right of the marker, away from the hand, so a person rebuilt the row during the run (image 10). No log line records this. The marker stays at the same pixel (679, 334.5) in all pictures of 141706 and in later runs, so the camera did not move.

### Hand disturbances that the robot did cause, not intended

| When | Run | What | Cause | Recovery |
|---|---|---|---|---|
| 17 Dec 19:41 | 20261217-194151-hu-both (left 194151, right 194152) | Left arm: H11 slid back still standing, the same push knocked H12 face up, H14 to H17 slid back or leaned on their neighbours. 2 of 7 left pushes lay flat | Open. The left arm pushed with its fixed finger at 19:41 and with its moving finger at 17:46 and 20:41 (16 of 16 flat). Order and finger changed together, so this is a correlation, not a proof (lab notebook, items 19 and 26 of the fast push section) | The 17:46 order came back from 20:41. A person reset the tiles |
| 17 Dec 22:24 | 20261217-222411-hu-left | H07 left standing. "check H07, H08" messages (jaw tips 15 and 18 mm low during the push) | Left pushes sink toward the middle of the row (hypothesis: servo following, cause not confirmed) | Learned lag factor built, never run on the real arm. A person laid the tile down |
| 17 Dec | fast hu runs | 7 of 94 pushed tiles did not lie flat (main report) | Slide instead of tip | None automatic. The hu run only reports "OPERATOR: check Hxx" |
| 17 Dec 16:18 | 20261217-161848-flip | The flip tile (not a hand tile) slid 5 mm | Missed pinch at the jaw width limit | None. Returned home |

**Recovery in general.** No automatic recovery of disturbed tiles exists. Hu runs check the row in the wrist camera before every push. They refuse or report a cell that looks wrong ("OPERATOR: no tile stands at H17", "check H07"). After the run a person fixes the tiles.

---

## 8. Status of the live digital twin

The screenshot in the main report (image 01, 16 December 23:47) is older than the live use and shows a simulated feed. The current state:

| Item in the screenshot | Current live state | Evidence |
|---|---|---|
| Mock encoder feed | **Real encoder readings of both arms, live, display only.** 32 of the 39 recorded live sessions since 17 December 01:07 store them with most camera frames (12,846 of 14,120 frames). In session 20261218_114517 one arm was missing from 12 (left) and 22 (right) of 444 feedback files. Source "Motor controller" while torque is on, "Torque off reader" otherwise, `display_only: true`. The 7 sessions without readings include 4 with no frames | `/mnt/hdd/mahjongbot/live/<session>/frames/<id>/feedback.json`. Example: session 20261218_114517, left arm pan 1254, lift 1964, elbow 1077, wrist_flex 3064 (pose E) |
| Recorded camera frames | Live D435i RGB and depth plus both wrist cameras, recorded as bundles while the dashboard runs (`session.json`: source "live") | same folders |
| Independent TCP: unknown | **Still unknown.** No instrument measures the gripper. The twin shows forward kinematics from the encoders | |
| Observation only | **By design.** The twin carries "Observation only. No motion authority." (`scripts/table_twin.py:376`). Nothing reads the twin to move an arm | |
| Started with | `command.txt`: `--web-motion --two-arm-coordinator --start-at-default --twin-feedback --auto-turns --record-session …` | |

There is **no reviewed screenshot of the live twin view**. A new one needs the real dashboard running. Making one with a mock dashboard was avoided because the machine is shared with real arm sessions.

---

## 9. Do twin, perception, controller and planner share one semantic world state?

**No.** They share the same calibration (survey `fba8b480…`, calibrated arm model files), the same printed layout definitions and the same camera streams. Each one builds its own view of the table from them.

| Consumer | Reads | Writes |
|---|---|---|
| Twin (`scripts/table_twin.py`) | Live frames, detections, depth, live encoder feedback, arm models | Nothing used by others (display only) |
| Game following (`scripts/turn_flow.py`) | Overhead YOLO detections, the wall stack answer without slots in conflict (`turn_flow.py:116`), operator answers | The game record (only writer) |
| Strategy (`predictive_discard`, `engine_player`) | Game record, HuBot's own tiles, visible tiles | Proposed action |
| HuBot's next step (`scripts/next_action.py`) | Game record, a fresh wall stack answer (`next_action.py:78`), table advisor | The proposal shown on the page |
| Turn execution (`scripts/web_turn.py`, `robot_turn.py`) | Game record (expected tile), overhead votes at F and DH01 | Draw and discard into the game record, only after its camera check |
| Arm runs (`grasp_tile`, `web_flip`, `hu_push`, `hand_insert`) | Layout constants, calibrated arm model, the stack answer at press time, the wrist camera, depth for clearance, the coordinator's view of the other arm | Run logs only |

Consistency is checked at the moment of action, not kept in one shared model. `robot_turn.py` starts an arm only when the camera sees the stack as the game record expects and the rack matches the record.

---

## 10. Do SAM 3 and MoGe-2 affect physical manipulation decisions?

**Yes, as a vote on wall stack height in the pick or refuse gate. In every logged real case they agreed with the D435i, so they have never changed an outcome.**

1. **Where they enter.** `overhead_perception.estimate` (`scripts/overhead_perception.py:57`) combines the D435i reading with the MoGe-2 plus D435i fused depth and the SAM 3 masks (`second_opinion`, line 71). SAM 3 covers the right wall only. If the sources disagree, the slot becomes "unclear" with `conflict=True`.
2. **Where the answer is used.**
   1. Every wall pick press passes `layout_target.locate` → `slot_interlock` (`scripts/layout_target.py:154`). A conflict refuses the pick. A sure answer decides whether the chosen layer exists.
   2. "Next action" uses it to propose HuBot's draw (`next_action.py:78`).
   3. The website flip uses it to check the table (`web_flip.py:115`).
   4. Game following ignores slots in conflict (`turn_flow.py:116`).
3. **What they do not do.** They do not set the grasp position. No code outside the stack height display reads the stack answer's `offset_mm` (`grasp_tile.py` has its own `offset_mm`, the wrist alignment). The grip comes from the printed layout and the wrist camera. They play no part in the wrist perception or in tile identity.
4. **Physical record.** The stack decision is logged in 9 real pick attempts (16 to 17 December). One was a dry run (191442) and two stopped before the grip (222633, 202158). In 7 of them (right wall) it reads "fused depth + D435i + SAM 3" in agreement, for example `20261217-205858-grasp`: "W01 has two tiles (fused depth + D435i + SAM 3: depth 25 mm)". The 2 left arm runs (W39) read "fused depth + D435i". `outputs/integration/web_motion/refusals.jsonl` holds 28 refusals, none from a source conflict.

---

## 11. Can HuBot start, execute and finish its own turn without manual confirmation?

**No.**

1. **Recognising the turn: yes, logically.** The game phase becomes awaiting_draw for HuBot's seat, and the "Next action" card shows HuBot's step. This was never done in a live hand.
2. **Starting the motion: no.** Turn motion never starts without a press and a 3 s countdown. No automatic start of a turn is built (`next_action.start`, `next_action.py:358`). The only motion without a press is `--start-at-default`, which moves both arms to their default positions after a countdown at dashboard start.
3. **Finishing the turn: not shown.** With "Ask before each motion" unticked (it is ticked by default, `scripts/dashboard/cameras.html:280`), one press runs the whole turn up to its built in questions. No physical turn has ever finished.
4. **No logged press in the only session since the press log was added.** The press log was added on 17 December at 23:00. The only dashboard session since then is 18 December 11:45. `outputs/integration/web_motion/next_action.jsonl` does not exist, so no "Next action" press happened in that session.

### Every remaining human intervention, in game order

1. Start the dashboard. The arms go to their default positions after a countdown.
2. Tick "4 mm balls fitted" after each start. Without it every turn press is refused.
3. Build the walls and hands. Press "Start the hand" with the first seat and the tile count.
4. Answer the claim window after every human discard ("nobody" or a claim button). Silence never counts as a pass, so HuBot's turn only begins after this answer.
5. Confirm discards in the shared DX cells, the cells hidden from the camera (DH09 to DH16 behind HuBot's rack, DR09), human melds and flowers.
6. Correct a misread tile when the page asks ("Wrong tile?", "Type a tile").
7. Press "Next action" to start HuBot's turn, then wait out the 3 s countdown.
8. With "Ask before each motion" ticked (the default), answer "go" before every motion of the turn.
9. Confirm "only ONE tile" when the wrist camera sees a single tile on the chosen wall slot.
10. Draw W07 to W31 by hand (50 of the 80 wall tiles) and put the tile face down on F.
11. Name the drawn tile when the overhead vote at F is below 95 %.
12. Approve the first push onto DH01, which asks before it touches the tile.
13. Hand tile branch:
    1. Review the first dry run of an insert and of a take out.
    2. Move any hand cell outside H07 to H15 by hand.
14. From the third own discard on, move the old discard off DH01 by hand (only DH07 and DH14 are reachable).
15. Carry out HuBot's Chi, Pong and Kong by hand from the spoken instruction. Place its flowers by hand.
16. After any stop, choose retry or return, and remove a held tile if needed.
17. Hu: set up the hand row, then press start.
18. End of session: fold the arms before torque goes off.
19. Throughout, supervise as the only safety layer for people. There is no person detection and no hardware emergency stop.

---

## 12. The single most important blocker for one complete autonomous dual arm turn

**The handoff at the shared spot B: right arm places the drawn tile at B, left arm takes it from B. It has 0 successes in 2 attempts, the left half has never been tried, and the cause of the failure is not pinned down.**

Why this one:

1. It is the first step of the turn that fails, and it is the only step where both arms work together in a turn. Without it there is no dual arm turn, whatever happens later.
2. The two attempts failed for different reasons.
   1. 20261217-193417: the wrist destination check above B refused, logging "lines up almost as well 6+ mm elsewhere (margin 0.10 mm, need 0.20; best shift −6, +23)". At that hour the right arm model was about 21 mm off (wall registration 21.4 mm, hand registration 14 mm with 5° yaw). The accepted open table placements had margins 0.25 to 0.39 mm. B lies on the black marker, where the printed grid that the check aligns to is sparse. One run cannot say whether the drift or the marker caused the low margin. If it is the marker, it will recur with a correct model.
   2. 20261217-202158: the right shoulder_pan settle stopped the run (−5 counts against a tolerance of 4) before the pick. Settle recovery with bounded retries is built and approved but has never triggered on the real arm.
3. The steps after it (left take from B, flip directly after a draw, read, push onto DH01) have never run physically. They are single arm steps close to primitives that have worked (wall pick, flip, hu push). The handoff has no working precedent.

---

## Shortest critical path to one complete autonomous turn

This is the drawn tile discard branch, which needs no hand insert. It assumes the engine chooses to discard the drawn tile. Otherwise the hand tile branch (point 9) is also on the path. Each physical step needs the operator's go for that run.

1. Restart the dashboard with the current code. This loads the 17 December evening fixes: settle recovery, the press log, the Next action card. Check the right base clamp. Tick the balls box.
2. Right W01 upper to B. Up to 3 tries. Pass: the wrist destination check accepts and one flat tile lies at B. If the margin stays below 0.20 with a good model, B must move off the marker, or the check needs a different reference there. That decision belongs to the team.
3. Left takes the tile from B and carries it to F. Never run. Dry run first.
4. Flip at F. 2 of 3 so far, never right after a carry from B.
5. Read the standing face at F. The 95 % rule, or the operator names it.
6. Push from F onto DH01, and the camera check of DH01. Never run. The first push asks.
7. The above as one "Full turn" press with "Ask before each motion" ticked. Pass: the turn log outcome is "done". This is the **first manually authorized dual arm turn**.
8. The same from "Next action" inside a hand followed by `--auto-turns`, with "Ask before each motion" unticked. This is the closest the system can come to an autonomous turn today: one press starts it, and people still answer the claim windows (question 11).
9. Only if the hand tile branch is wanted: first insert and take out at H07 to H15. Dry run, review, then real.

The left arm only turn (draw W32 to W40 straight to F, then steps 4 to 6) avoids B. It is shorter, but it is not a dual arm turn.

### Postpone until after 21 December

1. Chi, Pong and Kong by arm. Flowers by arm.
2. The flat move of old discards from DH01 to DH07 and DH14 (needed only from HuBot's second discard, a person can do it).
3. The hand insert and take out, if the drawn tile discard branch works first. A person can do these steps from the spoken instruction.
4. Faster contact descents, streaming above 200 counts/s, both arms moving at once inside a turn.
5. Lower layer picks beyond right W02, and any left lower layer pick.
6. More calibration refits. Keep the installed models unless the 10 mm correction gate fires.
7. An independent TCP measurement rig and new twin features.
8. New perception models. MuJoCo shadow simulation synchronized with the encoders.
9. The dashboard memory growth investigation, except as an offline job while the real dashboard is off.

---

## Evidence index for this addendum

| What | Path |
|---|---|
| Hand row pictures, 16 Dec runs, start and end | `HUBOT_PROGRESS_REPORT_2026-12-18_images/08_hand_row_16dec_runs_start_end.jpg` |
| Hand row before and after the 16 Dec hu tests, and 12:26 to 14:17 | `HUBOT_PROGRESS_REPORT_2026-12-18_images/09_hand_row_before_and_after_hu_tests_16dec.jpg` |
| Hand row during run 141706 | `HUBOT_PROGRESS_REPORT_2026-12-18_images/10_hand_row_during_run_141706.jpg` |
| Live sessions with encoder feedback | `/mnt/hdd/mahjongbot/live/` (39 sessions, 20261217_010730 to 20261218_114517) |
| B place check refusal | `grasp_runs/20261217-193417-grasp/events.json` (`place_check_refused`) |
| Stack decisions with SAM 3 and fused depth | `layout_target` entries in the 9 runs listed in question 10 |
| Hu registrations used for question 3 | `hu_register` entries in the hu runs listed in question 3 |
| Refusal log | `outputs/integration/web_motion/refusals.jsonl` |
| November audit of the command line runs | `MAHJONG_SYSTEM_AUDIT.md`, section 2.2 |
