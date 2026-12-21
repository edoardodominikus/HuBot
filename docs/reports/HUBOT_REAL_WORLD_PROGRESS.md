# HuBot physical integration

## 17 December 2026, "Hu with both arms" on the website (code ready, not run on the real arms yet)

Backups in outputs/integration/two_arm_backup_20261217_103925. Needs the dashboard started with `--two-arm-coordinator`.

1. **The run.** A new card "Hu with both arms" in the Hu reveal tab starts one combined run ([scripts/web_dual_hu.py](../../scripts/web_dual_hu.py)): the right arm parks (skipped when already parked), the left pushes its first block and its top tile, then both arms push at once with the 5 slot rule, each arm parks when its share is done, then both turn back to their rest pan. Each arm uses the website's own run classes and its own motor server, and every motion command goes through the coordinator. Prompts show which arm asks. SPACE or STOP ARM stops both.
2. **Plan.** "Plan hu reveal" also plans both arms when the switch is on ([scripts/dual_hu_plan.py](../../scripts/dual_hu_plan.py), shared with the simulator, in the separate planner process).
3. **Operator decision.** 2026-12-17: "can we not do dry run everytime? can we just test directly? i can just put it back to the way it was if we failed". The combined run has no dry run lock, also not the per arm hu dry run lock. The right arm has never pushed a hu tile on the real table. An optional both arms dry run is still on the card.
4. **Fixes found by tests before any real run.**
   1. The wait rule let the left push anything while the right's run was being started (fast fake runs passed H13). Now only the left's first block and top tile skip the wait.
   2. A halt on the right left the left waiting in the wait rule for ever. A halt or STOP now stops both arms in the coordinator, and the wait rule also ends on the left's own stop.
   3. After a stop, "Return to start position" is the operator's new go for that arm and clears the coordinator stop (its moves are still checked).
   4. An arm with no run was assumed at its stretched out default position. Now: parked, held, else folded at rest.
   5. The coordinator's whole path check took 2.7 s per command against a moving arm. A bounding sphere first pass makes it about 0.05 s, with the same answer as the exact check in 300 random cases (30 of them real conflicts).
5. **Simulator, the website's own combined run class** ([demos/web_dual_hu_sim.py](../../demos/web_dual_hu_sim.py)), with the real arm check: 17 of 17 standing, 462.4 s, no other tile moved, the coordinator never had to make an arm wait. Also passed with the right arm already parked, and a fault on the right at 250 s stopped both arms (10 tiles up, nothing else moved). The optional dry run stopped safely at H10: with its neighbours still standing the wrist camera could not line up the printed layout there (the push run has them down and passed).
6. **Checks.** 12 tests for the combined run ([tests/test_web_dual_hu.py](../../tests/test_web_dual_hu.py)), 15 for the coordinated client, 10 for the coordinator. The website suites give the same 2 failures as before the change.
7. **Not checked.** Nothing here has run on the real arms. The real tracking lag and the right arm's real pushes are unknown.
8. **First real use (about 12:55, left arm to its default position, flag on).** Stopped after reaching the default position with "TypeError: argument of type 'int' is not iterable": the motor server answers a gripper command with the jaw position alone (an int), and the coordinated client expected a full arm reading. The simulator answers with a full reading, so it never showed. The arm held, the operator was told to support it and release torque. Fixed in scripts/coordinated_client.py (only a full arm reading counts) with a test. Needs a dashboard restart.
9. **First "Hu with both arms" (13:27, run 20261217-132734-hu-both).** The right arm parked by turning its base only (pan 966), keeping the fold it rested in (lift 936, elbow 3139). The left planned all 14 pushes against the fold the plan assumes (hu_push.park_raw: lift 839, elbow 2666), reached hover_test, then the coordinator refused "move above H03": 12 mm to the right arm (need 15). Recomputed with the arm models: with the real fold the move above H03 would touch the right arm (0 mm at the end), with the planned fold it keeps 21 mm. The coordinator prevented a collision. Fix for the next try: "Move right arm away" first (hu_fold, the whole arm to the planned pose, ran cleanly on 12-16 at 20:09 and 21:15, failed at 13:13 only by the gripper reply bug), then "Hu with both arms" skips its base only park.
10. **Check added (13:50, operator: "yes add the check").** "Hu with both arms" now refuses unless the right arm's parked record is within 40 raw counts of hu_push.park_raw on every joint, which only "Move right arm away" gives (scripts/web_motion.py, HU_WAIT_TOL_RAW, 3 tests). The page card says so. Model check of that fold move against the left arm: 61 mm or more from every left rest pose, 24.5 mm with the left still at hover_test, so the left goes to rest first. 174 website and hu tests pass. Needs a dashboard restart, which also clears the parked record, so "Move right arm away" comes after the restart.
11. **Fresh reading at start (advisor).** The record is taken with torque still on. On 12-16 both "Move right arm away" runs ended at elbow 2664, and the next reading each time was elbow about 3141 (with the base also turned, so possibly moved by hand). 3139 is where the right arm lies still with torque off. With that fold no base turn clears the left arm at H01 to H03 (0 mm at every pan from 966 to 2601). So "Hu with both arms" now reads the right arm with torque off (check_rest_pose.read_arm, as web_take does), refuses if any joint is more than 40 counts from the waiting pose, and hands that reading to the coordinator (hold_pose). 2 more tests, 176 pass. If the right arm sinks every time, the run cannot start and the right arm would have to keep its torque on in the waiting pose during the left arm's first block (a design change, not made).
12. **Right arm held in its waiting pose (operator 14:0x: "the right arm sank after torque off, build the torque hold").** With --two-arm-coordinator, "Move right arm away" ends with the motors on (default_hold, same rules as the default position: no time limit while the page is open, folds at 50 C or 2 minutes after the page closed). "Hu with both arms" needs that hold, reads the arm through the held connection (no second motor server), refuses more than 40 counts off, and gives the reading to the coordinator. The right arm's hu run takes the held connection over (torque never drops) and ends held in the waiting pose again; the combined run skips its park turns and ends with "press Fold and torque off" for it. A warm held arm stops the combined run (both hold), the fold follows once nothing runs. A held left arm is refused. scripts/web_motion.py, scripts/web_dual_hu.py, 192 tests pass. Not run on the real arms yet.
13. **One arm at each end (operator: "yes run the simulator comparison, change the website to use 1 button ... approve arm override").** Why the right arm could not push H01 to H05: its reviewed wrist_flex top 2790 (the left arm, same build, is allowed further). With 3092 (calibration 3142 less 50) the model reaches H01 to H13; wrist_roll makes no difference and stays (cable check still open). Changed in so101_workspace/configs/right/motion.json after a backup (motion.json.bak-20261217-142150-wristflex), only that value, reviewed_by appended. Plan: right H01 to H06, left H17 to H07, no door, both start at once (right after the left's H17). Simulation (job 565, simulation only override): 17 of 17 in 400.0 and 408.7 s against 462.4 s, smallest gap 56 mm (16 mm before). Job 568, the website flow with no park turns (4 cases, two with the right arm starting in its real sunk fold): 17 of 17 in 361.2 to 367.6 s, about 21 % faster than 462.4 s. No park turns in this plan: parked at its inner end the right arm would leave the left 14 mm at H07, at its rest pan 65 mm even in its sunk fold. Website: one "Hu with both arms" press; it means the full hand is set up (earlier pushed tiles forgotten); the plan comes from the disk cache, and while it is worked out the button stays off and a press is refused (advisor: a delayed start would move both arms without a go at that moment). The right arm is read torque off at the start for the coordinator. Before the first real use: by hand, the wrist camera and cable clear the forearm near wrist_flex 3092, then a slow single joint test to the new top.
14. **First real hu with both arms succeeded (14:54, run 20261217-145457-hu-both).** Left H16 to H07, right H01 to H06, H17 empty: 16 of 16 standing tiles pushed, every face visible, 605.8 s, no stop. H01 and H02 lean on the right wall's last stack (W01 stands where they fall). A start one minute earlier failed at torque on (left wrist_flex bus timeout, nothing moved). Time audit: about 50 s per tile, of which lowering and pushing 26 to 46 s (contact checked steps at 20 counts/s), going up 7 to 11 s, travel 0 to 8 s, camera and planning 1 to 5 s. The left waited about 81 s before H10 for the right, which had started 35 s late (after the empty H17). The same joint path at the saved 200/600 limits: 3.4 to 5.8 s per tile (left 47 s, right 31 s in total). Row position against the printed cells along the row: left measured -4 mm (H17) to +7 mm (H07), right +14 to +18 mm (H01 to H06) with a tile yaw of 4 to 5 degrees; at 13:49 the left measured H01 at +3 mm. The two arms disagree by about 7 mm at H06/H07 (22 mm wide tiles can not stand 15 mm apart), so part of the right's reading is its own error.

## 17 December 2026, two arm coordinator on the website (behind a switch, nothing moved)

Backups in outputs/integration/two_arm_backup_20261217_103925

1. New dashboard flag `--two-arm-coordinator` (needs `--web-motion`, off by default). With it off, nothing changes. It is a start flag, not a page switch, so the page can not turn it on. The page status shows its state (`two_arm`), read only.
2. With it on, every motor client the website builds is the coordinated one ([scripts/coordinated_client.py](../../scripts/coordinated_client.py)). Before each `move` or `traj`, the planned path is checked against the other arm, then sent, then given back when the reply comes. A refusal comes back like a motor server error, so the run stops there. The command is never sent unchecked. Live streaming (`stream_start`) is refused. Read commands pass through.
3. A stop reply on one arm stops the other arm's run too (its own request_stop, which stops its motor server and holds). New runs clear the stop only when no other run is active.
4. Real arms use a real clock. Because real tracking lag is not measured yet, a pose is checked against the other arm's whole reserved path, not only the poses at about the same time (the 0.8 s window is for the simulator only). A run is refused, and ended before it starts, if it would not go through the coordinator or if the other arm's position is unknown.
5. Checked: 14 new tests with a fake motor client ([tests/test_coordinated_client.py](../../tests/test_coordinated_client.py)), coordinator tests 10 passed, the website suites unchanged (the same 2 failures as before the change: test_mixed_telemetry_replays_the_same_game_events and test_set_down_raised_when_the_grab_stopped_short). With the real arm models, a check against a standing arm takes 0.17 s, and against a moving arm 2.7 s (to be made faster).
6. Not yet: the website still runs one run at a time, so with the switch on it only adds the check and stop both to today's single runs. Two runs at once on the real arms need the MAHJONG_DUAL_ARM_ARCHITECTURE.md section 6.4 entry tests first, each with the operator's go. The dashboard needs a restart with the flag. That restart is not a go for any run.

## 17 December 2026, two arms at the same time (simulation)

Nothing real moved. Everything below ran in the MuJoCo connected wall simulation at the saved speeds (speed model s200), through the shared queue. The scenarios are deterministic. Seeds 0, 1 and 2 gave identical runs, so each number is one scenario, not an average of repeats. All five cases passed together on one code version in job 548. The turn numbers below are from job 549, after the place angle change (that change touches only the turn demo).

1. **Coordinator.** [scripts/arm_coordinator.py](../../scripts/arm_coordinator.py) keeps the two arms apart. Each arm reserves its planned path in time, and the other arm waits while a reservation comes within 40 mm (15 mm against an arm that stands still, the same margin hu_push uses). One clock per arm, and a stop on one arm stops both. It refuses at once when the other arm can never make way (finished, parked or waiting on this arm), so a deadlock ends in a clear refusal, not a hang. Tests: [tests/test_arm_coordinator.py](../../tests/test_arm_coordinator.py), 10 passed (one checks that a stop from outside both arms, as the hu demo uses for a timeout, ends both arms, also one that is waiting).
2. **A turn with two arms** ([demos/dual_turn.py](../../demos/dual_turn.py)). The right arm draws the wall tile to a shared spot in the open middle of the table, (20, −40), and the left arm carries it to T and sets it down at 0°. That leaves the tile's long side 7.4° from pointing away from HuBot, inside the flip's 12° limit, so the website flip can flip it where it lies. At 90° the long side ended 85° off, and the flip would first have carried it somewhere else. Job 549:
   1. one arm after the other: 141.2 s, tile 6.0 mm from T, nothing else moved
   2. at the same time: 132.9 s (about 6 % faster), tile 6.1 mm from T, closest real gap between the arms while both move 92.5 mm
   3. stop test: a stop on the right arm held the left where it was (0 counts of motion)
3. **Hu reveal with two arms** ([demos/dual_hu.py](../../demos/dual_hu.py)). The right arm parks. The left arm pushes H01 to H06 (ending at H06, the "door" next to the right arm's share), then H17. Then the right arm pushes H07 to H09 while the left pushes H16 to H14. The left pushes a slot only when it is at least 5 slots above everything the right still has to do (closer pushes bring the arms within 15 mm, found with a gap map of all slot pairs). Then the left finishes H13 to H10.
   1. one arm after the other (today's website sequence, job 548): 585.8 s, 17 of 17 standing
   2. at the same time (job 548): 462.4 s (about 21 % faster), 17 of 17 standing, no other tile moved, no stop
   3. closest real gap while both arms move: 51.5 mm. The closest gap overall, 16.3 mm, is the left beside the parked right before the right starts, the same place as in today's sequence (15.3 mm).
   4. the left still waits 25 s at H13 for the right to finish H09
   Video: outputs/connected_sim/dual_hu/parallel_s0/dual_hu_parallel_s0.mp4 (frames checked: the arms work at separate ends of the rack)
4. **Problems found and fixed on the way.**
   1. A shared spot too close to the resting left arm hung every run (job 532). This led to the refusal rule.
   2. The left jaw met H16 when placing at T. A place angle of 90° fixed it.
   3. The two arms deadlocked in the middle of the rack (jobs 539 and 543). This led to the 5 slot rule.
   4. The resting right arm blocks the left at H03 to H06, so the right parks first.
   5. A wait rule that also held the left's first block left both arms waiting (job 544, fixed in 545).
   6. A run that does not finish within 1500 s of wall time now stops both arms and counts as a failure. The coordinator part is unit tested. The full timeout path has not happened in a demo run since the fix.
   7. The plan first counted H17 as work done during the right's turn. Counting it correctly gave the right one slot less and saved 37 s (job 546 499.0 s, job 547 462.4 s).
5. **Limits.** These are simulation results with the arm models and the speed model. On the real arms, two arms moving together needs the entry tests in MAHJONG_DUAL_ARM_ARCHITECTURE.md section 6.4 first (models against measured poses, a two arm stop test, air runs), each with the operator's go. The website still runs one job at a time and does not use the coordinator yet. Not done yet: running the flip itself after the handoff (the website flip is a one arm move and has no simulation run yet, the older simulated flip of 12-15 always stopped), and inserting a tile into the hand (not built for one arm either).

## 17 December 2026, the game is read from the saved camera position

Operator: the overhead camera is fixed, use the saved position. `scripts/turn_flow.py` no longer needs the table marker. Before, a covered marker or a reading more than 4 px off stopped Follow the game.

1. Sampled frames of 14 recordings from 17 December: the marker was never visible in 6 and only sometimes in 2. When it was fully clear, the offset from the survey stayed at 1.6 px.
2. At 17:52 the marker read 4.0 to 4.3 px off while the printed grid had not moved. Tiles touched the marker's lower edge and shifted the reading.
3. The printed grid sits at most 3.4 px (about 2 mm) from the saved survey at the table corners.
4. A shift above 12 px (about 8 mm) gives a hint only. After a real move of the camera or table, take a new survey.
5. Tests on recorded frames with the marker hidden, 4.2 px off and 30 px off: the 4p at DR08 is recorded each time. 93 turn, twin, advisor and supervisor tests pass.
6. Unchanged: the supervised turn still needs the marker within 1.5 px before an arm task.

## 17 December 2026, call popups and spoken instructions for HuBot's moves

Picture (`outputs/preview/call-popups.png`, lab machine only) · Backups in outputs/integration/claim_popup_backup_20261217

1. Chi, Pong, Kong and Hu now show as a big popup on the dashboard with a chime and a voice. HuBot's call shows when its engine decides it. A person's call shows when it is recorded. Each call shows once, and calls already in the list when the page opens stay quiet.
2. Each HuBot move (draw, discard, claim) shows a popup and is read out with the exact places, so a helper can make the move by hand when the arm can not. The task steps now name the rack places (H01 to H17) and the meld cells.
3. Quiet notice when HuBot could call but its engine passes, with the reason from the engine scores (for example "keeps more useful tiles without it, 8 against 7"). Small, top right, one soft tone, no voice, once per discard. Three simulated hands gave one such case, 0 wrong events, turn tests 23 passed, page checked in headless Chrome.
4. "HuBot's thinking" box in "Follow the game" (picture (`outputs/preview/hubot-thinking.png`, lab machine only)): after every discard it lists each option HuBot weighed (Pass, each Chi, Pong or Kong group, or Hu) with the engine's distance from ready and useful tiles left, marks the chosen one and says why. On HuBot's own turn it shows the best four discards. The last decision stays until a new one. Checked on six engine hands and on the recorded game through the real server and page.
5. Two switches in "Follow the game": popups, and sound and voice. Both are remembered by the browser.
6. Checked: page in headless Chrome with recorded frames (HuBot draw popup, recorded Pong, HuBot Hu, a repeated call not shown twice, 0 page errors). Six simulated hands (synthetic) produced 16 Pong, 13 Chi, 1 Kong and 5 Hu calls with tiles and seats, and 0 wrong events. Turn and advisor suites 99 passed. Sound itself was not heard in the headless test.

## 17 December 2026, following a whole hand automatically

[Guide](../../docs/hubot-twin.md#14-follow-the-game) · [Start command](HUBOT_CAMERA_RUNBOOK.md#follow-the-game-17-december) · Page (`outputs/preview/follow-the-game.png`, lab machine only) · Recorded test (`outputs/integration/turn_flow_shadow_20261217.txt`, lab machine only) · Simulated hands (`outputs/integration/turn_sim_20261217_final`, lab machine only)

The new option `--auto-turns` follows draws, discards, claims and HuBot's own tiles from the overhead camera. People still answer for every claim. No timeout and no later draw counts as a pass. No arm moved and no camera was opened for this work. Nothing has been tried in a real game yet.

**What the check of `--auto-human-discards` found.** Its 252 tests passed again and its rules are sound. On the real recording its strict gate (every tile on the table read perfectly in three scans in a row) passed 6% of 898 scans, mostly because this D435i reads a 14 mm tile at about 9 to 10 mm. A missed moment was lost. Draws were only proposed, never recorded. Flowers drawn by people had no event. Every discard needed three menus and a button. The supervised coordinator was never created. The mode still exists and still behaves the same.

| Test | Data | Result |
|---|---|---|
| Table readable | Real recording, 2,964 frames, current detector | 2,959 readings, rack complete in 2,954 |
| False events | Same recording, three game phases tried on every reading | 0. In about half the readings the right wall had been moved, and the flow asked for a check |
| Whole chain | Recorded frames played as live through recorder, twin, page and server | Real 4p at DR08 recorded for Right 1.5 s after the first frame. Six seconds of silence recorded nothing |
| Simulated hands, detector noise like the recording | 120 hands, 14,405 events (synthetic) | 119 hands followed to the end |
| Simulated hands, strong noise | 44 hands, 5,078 events (synthetic) | 43 hands followed to the end |
| Simulated hands, fast players, operator answers after 4 s | 44 hands, 4,962 events (synthetic, recheck run) | 43 hands followed to the end, 0 events wrong |
| Operator work | Same simulations | 1.2 clicks per discard. One is the claim answer, the rest mostly confirm HuBot tiles in hidden cells |
| Delay from tile down to recorded | Simulated, normal pace | Median 1.2 s, 95% under 5.2 s |

In the three hands that stopped, the flow recorded no wrong tile and no wrong player. In two, the simulator stopped waiting before the last claim was saved. In the third, HuBot's valid win arrived after the simulated players had already moved on, which the count lists as one wrong event.

Tests: 23 new ones pass, and so do the 106 earlier ones for the twin, advisor and coordinator. The wider run gave 535 passed and 11 failed. The same 11 tests fail in the same way on a copy of the code from before this work (checked 17 December: test_automatic_turn 1, test_live_dashboard 1, test_flip_flow 1, test_player_table 6, test_stand_flow 2). A later run of the turn, twin, advisor, coordinator, web_flip and hu_push suites gave 195 passed and 1 failed. That failure (test_table_twin, test_recorded_wrist_alignment_and_controller_tracking) is expected. The operator activated the motion profile "Website speed edits" v2 at 00:36 on 17 December, which changed the left motion.json. The twin now correctly refuses the run 20261216-201448-hu-left, because that run was recorded with the old motion settings.

Recheck after the last rule change (a tile near DH02 during HuBot's draw waits instead of asking): the same seeds in turn_sim_20261217_recheck (`outputs/integration/turn_sim_20261217_recheck`, lab machine only) gave the same results for real noise (120 hands, 14,405 events, 1 wrong) and strong noise (44 hands, 5,078 events, 0 wrong). The fast batch finished all its runs this time (44 hands instead of 33, longer time limit), with 0 events wrong.

**Known limits.**

1. The overhead camera can not read DR09, and HuBot's rack hides DH09 to DH16. The page asks for those tiles. DH03 to DH06 cover the table marker, so HuBot uses them last.
2. The far wall (W13 to W28) is read by depth. Empty places read correctly. No recording has tiles there, so that part is untested.
3. Simulated noise is a model. Real hands, sleeves and lighting can be worse. Precision and recall in real play are unknown.
4. Human groups and winning hands are not read by the camera. The operator confirms them.
5. Each hand keeps about 4 GB of evidence frames, plus about 3 GB that is overwritten. Record to /mnt/hdd.
6. HuBot no longer proposes a Kong from its own hand. That Kong is optional, and there was no event or arm task for it, so the hand would have stopped.

**Next gate.** One slow real hand with the arms parked. Count missed, late and wrong events against a phone video.

## 17 December 2026, time per run: travel as one motion

Air sweep at 150 counts/s and 300 counts/s² (00:39, `grasp_runs/20261217-003900-hu-air-left`, the four values the operator saved at 00:36): 2 parts and 77 s over the row (was 3 parts and 129 s), largest lag 52 % of the stop limit (was 66 %), every stroke 20 to 22 mm past the face, tips 16 to 31 mm high (goal 25, still flagged). Elbow at most 47 °C.

Where the time goes, all powered runs since December 16 14:00 (5320 s of logs): stop and go travel moves 35 %, waiting for the operator or holding 29 %, contact descents at 20 counts/s 11 %, trajectories 10 %, other slow moves 7 %, planning and cameras 6 %. A 470 count travel leg takes 8 s (59 counts/s on average) whatever the servo cap, because `multi_joint` moves stop at the end of every leg. In run 003900 getting to the row and back (87 s) took as long as the sweep itself.

Change (code only, no limit changed): `grasp_tile.Grasp.travel` sends the travel legs of a normal run as one trajectory through the same waypoints, at the approved streaming limits, when the arm streams at least 60 counts/s. The blended path is checked again (jaw tips, links and the other arm every 30 counts). Otherwise, and after any stop, the plain moves stay. Used by the air sweep (out and home), the hu push (out, home after a normal end) and the default position moves. Planned with the logged poses and the motor server's own check: out 38.7 s to 16.8 s, home 48.5 s to 19.8 s, at 200/600 12.5 s and 14.8 s. Tests: `tests/test_travel.py` (4). Not yet run on the arm. The right arm streams at 20 counts/s today, so its moves stay plain.

## 17 December 2026, hu push in one go

Operator: "go for whole hu push". The website's Hu push button (one press with its countdown) now runs the whole push without a Continue per tile: `web_motion._hu_start` sets `args.auto` from the page's one press, so `grasp_tile.Grasp.gate` answers the per tile prompt itself, only after torque is on. SPACE still stops, and every stop still holds the arm and waits for r or h. An old page without the one press still asks before every tile. The countdown text says so. Tests: `tests/test_hu_push.py` (2 new), 102 passed with test_web_motion, test_hu_sweep and test_web_take. Needs a website restart. Not yet run on the arm.

## 17 December 2026, speed ladder from today's limits to the servo catalog speed (job 528), and where the waits are

Simulation only (`demos/speed_model.py` levels `x250` to `x3072`, `jobs/speed_ladder_cases.txt`, results in `outputs/connected_sim/speed_ladder/`). Above 200/600 the motor server would stop on tracking (marked), the what if levels let the motion go on to show the time. `x3072` is the ST3215 12 V catalog speed with no load (0.222 s per 60 deg, 3072 counts/s). Descend stays 20 except `s200_d40`. Robot seconds:

| Movement | right old (20/100) | left old (150/300) | saved now (200/600, cap 360) | now + descend 40 | 250/1000 | 300/2000 | cap 720 | cap 1440 | cap 3072 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Right draw | 101.1 | 71.2 | 63.4 | 52.7 | 59.4 stop | 57.8 stop | 53.9 stop | 51.6 stop | 50.7 stop |
| Right discard | 97.1 | 68.9 | 61.7 | 51.3 | 58.1 stop | 57.0 stop | 53.6 stop | 51.5 stop | 50.8 stop |
| Left draw | 110.5 | 75.0 | 65.8 | 55.9 | 60.7 stop | 57.4 stop | 51.7 stop | 49.5 stop | 48.8 stop |
| Left discard | 102.4 | 69.6 | 61.0 | 52.4 | 56.2 stop | 53.0 stop | 48.4 stop | 46.2 stop | 45.4 stop |
| Hu sweep, planned (100/100 was 128.8) | | 77.7 | 56.2 | | 44.1 stop | 33.8 stop | 19.1 stop | 12.4 stop | 7.7 stop |

A pick and place at the catalog speed would save only 12 to 16 s more than now, because about 22 s are the contact descents at 20 counts/s and about 10 s are cameras and the gripper, which do not get faster. Descend 40 at today's speed gives the same as the catalog speed. With the November lifting limit (lift, elbow and wrist about 146 counts/s when lifting the arm) `x3072_load` fails: the joints cannot follow, the trajectory ends before the arm arrives and the wrist camera looks from the wrong place. The hu sweep is the only movement that scales with speed, and it is bounded by the tracking stop above 200. The simulated hu tile results are not valid (the model does not sag), only its times.

Operator waits in the real runs since 12-16 14:00 (5469 s in runs): 1544 s waiting for a key (28 %), of which about 1200 s after a STOP with the arm holding until h (the largest: 506 s after "fingers would be N deg from vertical", 229 s after a flip carry refusal), about 180 s at ordinary press c steps (the website pick already continues by itself, the hu push asks before every tile), plus 35 separate default position runs (400 s) between the runs. The 10 s "temps" polls in the logs are this holding.

Tremor (the operator noticed the arm is steadier when faster): in the real air sweeps the loaded joints (lift, elbow, wrist) stand still on 66 % of the 50 Hz ticks while their goal moves at 20 to 50 counts/s (smooth motion at 1 count resolution would give about 34 %), 35 % at 50 to 100 and 8 to 18 % at 100 to 160 counts/s. Runs with register 1 (002416) and register 3 (003900) match at the same speed, so the slow commanded speed (stick and slip), not the acceleration register, makes the joints move in steps. The 20 counts/s descents are inside that range.

Repeated movements in today's pick and place (s200, right draw 63.4 s): return to rest after every pick (10 to 14 s) and out again for the next (5 to 9 s), a second wrist alignment 45 mm above the tile (2 s move plus camera, it corrected 1.5 to 1.4 mm in the simulator and 2.6 to 2.0 mm in real run 224006), lift and carry as two settled trajectories, and the whole 25 mm contact zone at 20 counts/s.

## 17 December 2026 02:16, speeds saved for both arms

The operator asked in chat ("save the new speed for me") and allowed the one save command. Saved through the Speeds card's own path (`Store.quick_apply`, backup first, operator words added to `reviewed_by`), with no arm process running and the website stopped. Both arms now: servo cap 360, acceleration register 6, streaming 200 counts/s and 600 counts/s², travel 150, descend 20 (unchanged). Before: left 250/3/150/300/100, right 150/1/20/100/100. Backups `configs/motion.json.bak-20261217-021621-profile` and `configs/right/motion.json.bak-20261217-021621-profile`. No real run at these values yet.

## 17 December 2026, contact descents in one motion (job 527)

Change (code only, no limit changed): `Grasp.descend_to` now sends each contact descent as one trajectory, a fast part down to the contact zone at the streaming limits, then a slow part at `grasp.descend_speed` (20 today) with the motor server's own contact check (`slow_from` and `contact`, baseline 1 s into the slow part, slow part at least 1.6 s). Before, a descent was several stop and go moves. It is used only when the arm streams at least 60 counts/s. If the plan does not fit (`GlideOff`) the old steps stay and the log says `glide_off: descend`. Tests: `tests/test_glide.py` (14, including the real server's `validate_traj` accepting the descents and a contact during a descent), regression 184 passed (only the known `test_set_down_raised_when_the_grab_stopped_short` fails). Not yet run on the arm.

Robot seconds in the simulator, before (job 525) and after (job 527). `d30` and `d40` are `grasp.descend_speed` 30 and 40, shown for time only: the simulator cannot judge the real contact check (a lag change), so a faster descent needs a real test.

| Movement | Level | Before | After, descend 20 | descend 30 | descend 40 |
| --- | --- | --- | --- | --- | --- |
| Right draw, W02 to B | streaming 100 | 92 | 83.4 | | |
| Right draw | 200/600, cap 360 | 72.5 | 63.4 | 56.2 | 52.7 |
| Right discard, W02 to DH07 | streaming 100 | 89 | 80.2 | | |
| Right discard | 200/600 | 72 | 61.7 | 54.7 | 51.3 |
| Left draw, W39 to T | today (150/300) | 82 | 75.0 | | |
| Left draw | 200/600 | 73 | 65.8 | 59.2 | 55.9 |
| Left discard, W39 to DH01 | today | 78 | 69.6 | | |
| Left discard | 200/600 | 69 | 61.0 | 55.2 | 52.4 |

All 16 cases ok, worst tracking 95 % of the limit in the model (wrist flex in the rise back to rest, the model is cautious above 100). Per label, only the stop and go moves at 20 (31.2 s in the right draw) changed, into two descent trajectories (21.9 s). Lifts and rises are unchanged. Contact check offline (first order lag, fitted TAU, the planned points): both descents of a pick and place start from rest at the hover (no fast part), and the lag drift after the 1 s baseline stays at most 3 counts at speed 20, 5 at 30 and 6 at 40, against the contact limit of 20 (the old steps drifted up to 4 or 5). The first real descent is still a test of the contact check. The right arm streams at 20 counts/s today, so it keeps the old steps until its streaming is saved at 60 or more.

## 17 December 2026, speed maxing in simulation, every movement and both arms (job 525)

`demos/speed_model.py` makes the simulated arm follow like the real one (trailing per joint fitted to runs 002416 and 003900, top speed 63 % of the servo cap, the motor server's tracking stops, real move timing). It reproduces 65 % on run 002416 (real 66 %) and is cautious above that (82 % on 003900, real 52 %). `demos/speed_max.py` runs one movement at one level, `jobs/speed_max.sh` with `jobs/speed_max_cases.txt` (41 cases, 130 s). Results in `outputs/connected_sim/speed_max/*/result.json`. Robot seconds in the simulator:

| Movement | Today | 150/300 | 200/600, cap 360, travel 150 | 250/1000 | 300/2000 |
| --- | --- | --- | --- | --- | --- |
| Right draw, W02 to B | 101 (streaming 20), 92 at 100 | 78 | 72.5 | tracking stop | tracking stop |
| Right discard, W02 to DH07 | 97, 89 at 100 | 77 | 72 | tracking stop | tracking stop |
| Left draw, W39 to T | 82 | 82 | 73 | tracking stop | tracking stop |
| Left discard, W39 to DH01 | 78 | 78 | 69 | tracking stop | tracking stop |
| Left flip, B to T | stops: tile hangs 15 mm low in the relocate (not speed) | | same stop at 38 s | | |
| Claim pick, both arms | stops: wrist camera finds no face up tile (not speed) | | | | |
| Hu sweep, left | tile results only from real replays (model not valid for tiles) | 77 s, real replay 17/17 | 56 s, 85 % cautious | 104 % cautious | tracking stop |

Since job 527 the folders `*_s200_s0`, `*_right_100_s0` and `*_left_now_s0` of the draw and discard cases hold the newer results (one motion descents). The job 525 code is still in `*_s200_t200_s0` (71.7 s right draw).

Travel 200 instead of 150 saves under 1 s and stops the flip's first move on lift tracking. At 200/600 a pickup still spends 31 of 72 s in the slow moves at 20 counts/s (contact descents and the first rise), the next lever, which the simulator cannot judge (its contact is geometric, the real one is a lag change of 20 counts).

## 17 December 2026, how fast can the left arm go (simulation and earlier real tests)

1. Motor server ceilings: servo cap 360, streaming at most cap / 1.2 and at most `streaming.fast` (200 today), streaming acceleration at most 2000, travel at most cap / 1.5.
2. Real evidence (November): the joints reach only about 63 % of the servo cap (117 counts/s with cap 180, 158 with cap 250). Live streams ran at 200/600 with cap 360 and register 6. At 300 a stream stopped on tracking (wrist_flex 122 counts behind, limit 119).
3. The real 150/300 air sweep (run 003900) replayed in the simulator: 17 of 17 face up with the row where planned and 2 mm toward or along one side, 8 or 11 of 17 with the row 2 mm along the other side or 2 mm closer. At 100/100 (run 002416) it tolerated 2 mm both ways along the row. Faster needs the row measured well.
4. `demos/hu_speed_ladder.py` (a push sweep with a modelled arm: lag, top speed, sag) is not reliable above 100 counts/s: at 150/300 it gives 15 of 17 where the real motion gives 17 of 17, and at 100/100 it predicts 36 % of the stop limit where the real arm reached 66 %. Use replays of real air sweeps instead. At 200/600 the planned sweep passes the server's speed and acceleration checks and takes 56 s over the row.

## 16 December 2026, both end effectors in the table twin

[Dashboard guide](../../docs/hubot-twin.md#13-both-end-effectors-in-the-live-viewer) · Offline preview (`outputs/preview/dual-tcp.png`, lab machine only)

The optional `--twin-feedback` mode displays both fixed jaw tips in table coordinates and the moving tips when measured. Camera overlays retain the 80 ms pairing rule. The browser test used simulated readings over a recorded scene. Both tips rendered, the left tip changed position and expired when its feed stopped, and the right tip stayed visible. The suite passed 326 tests and 6 subtests. A further 103 tests passed after tightening the command priority and supervisor checks. No physical device was opened, no live dashboard restarted and no hardware gate changed. Live timing, serial handoffs and independent TCP validation remain open.

## 16 December 2026, assigned discard rows

[Row guide](../../docs/hubot-twin.md#12-assigned-discard-rows) · Recorded example (`outputs/preview/hubot-discard-rows.png`, lab machine only) · Evidence (`outputs/integration/twin_discard_rows_20261216.json`, lab machine only)

Right uses DR, Far uses DF, Left uses DL and HuBot uses DH. Each has 16 cells. The 8 shared DX cells require explicit attribution. Three recorded scans ending at 803363738254851 showed Right's 4p at DR08, minimum face confidence 85.49%. The tile was already present. Chrome showed its owner and no new turn. The optional live mode can record a validated human discard and open claims. Draw confirmation and claim declarations remain separate. Automatic recording was tested with fixtures for all three human seats and has not been activated on the rig. The expanded suite passed 252 tests and 6 subtests. No physical commissioning gate changed.

## 16 December 2026, synchronized evidence and turn review

[Viewer and measurement guide](../../docs/hubot-twin.md) · Recording audit (`outputs/integration/twin_public_changes_20261216.json`, lab machine only) · Browser benchmark (`outputs/integration/twin_browser_final_20261216.json`, lab machine only) · Standalone snapshot (`outputs/preview/HuBot-3D.html`, lab machine only)

The [replay command](../../docs/hubot-twin.md#7-open-the-recorded-table) uses the matching backup for the earlier right arm log. The installed right motion profile changed at 22:06. A regression test detected the mismatch. Replay now rejects unmatched logs and can read an explicitly selected backup. The original controller replay uses manifest `1568ebc5e46d14a2`. The camera audit and final browser benchmark use `9c5de4d3c34a5203`. This work did not modify the installed profiles or restart the existing live process.

| Check | Result | Remaining evidence |
|---|---|---|
| Capture and replay | 2,631 scanned bundles, median camera spread 45.75 ms, p95 78.21 ms. Matched encoder recording and digest checks passed on synthetic feedback. | Zero recorded arm pairs in this archive. Measure live synchronization with both arms. |
| Independent TCP | Report and overlay recovered a synthetic 5 mm translation. Geometry test recovered a 90 degree orientation error. | No independently measured physical poses for either arm. |
| Public changes | DR06 and DR08 cleared. DL06 became occupied with conflicting flower readings. Three review alerts, zero proposed turns and zero recorded confirmations. | Label actions and players in a real hand. No field precision or recall yet. |
| Claim review | Every other seat must declare a response. Priority is checked against the discard before publication. | Human declarations and concealed tiles need operator review. |
| Sequential supervision | Both mock clients completed draw to buffer, flip, insertion, discard and refill. End state awaited claims. | No real autonomous turn. Validated paths, station measurements, clearance, approvals and physical trials remain open. |
| Browser | Headless Chrome orbit redraw measured 60.01 FPS native, 59.49 fused and 51.00 with all three depth layers. Ready in 3.95 seconds. | End to end live rendering latency remains unknown. |

The extended suite passed 239 tests and 6 subtests. The replay server returned the recorded point cloud, the left H05 stop and a matched right wrist image. The active camera process predates these changes. No camera or motor connection was opened for this work. No commissioning gate changed.

## 16 December 2026, calibrated table replay

The camera dashboard now has a read only table twin. See the [audit and replay guide](../../docs/hubot-twin.md) and individual measurements (`outputs/integration/twin_20261216.json`, lab machine only). The batch used the installed December 16 M3 maps for both arms, survey `fba8b480d16136a1` and manifest `1568ebc5e46d14a2`. No camera or motor was opened for this work. No calibration, motion permission or commissioning gate changed.

| Replay measurement | n | Mean | Median | p95 | Maximum |
|---|---:|---:|---:|---:|---:|
| Native views, surveyed marker RMS (px) | 24 | 0.253 | 0.241 | 0.325 | 0.391 |
| Archived views, surveyed marker RMS (px) | 60 | 0.271 | 0.258 | 0.371 | 0.411 |
| Same archived views, fitted sheet marker RMS (px) | 60 | 0.896 | 0.895 | 0.989 | 1.022 |
| Left command to encoder reply TCP distance (mm) | 14 | 5.26 | 4.12 | 9.38 | 11.14 |
| Right command to encoder reply TCP distance (mm) | 25 | 5.38 | 3.19 | 15.60 | 18.71 |
| Native scene build (ms) | 24 | 58.66 | 55.65 | 64.98 | 113.98 |
| Archived scene build with fusion (ms) | 60 | 903.72 | 960.09 | 1139.35 | 1159.53 |

All 84 distinct views yielded marker measurements using the survey's printed grid preprocessing. Plain detection sometimes chose inner corners, producing an apparent error near 9 px. The marker helped establish the survey, so these residuals check consistency only. Independent jaw position, orientation, repeatability and placement accuracy remain unknown.

The left H05 stop and right grasp logs contained 16 and 28 complete encoder replies. Only replies with corresponding arm commands contribute to the distance rows. Both positions use forward kinematics. The logs include motion in progress and different tasks. Two right wrist frames matched at 18 and 50 ms. The left frame at 151 ms was withheld under the 80 ms pairing rule.

CPU replay reused archived model results. Median fusion alone took 824.5 ms. That path misses the desired 5 to 10 Hz cloud rate. Live camera latency, both arms together, real human turn attribution and successful autonomous turns remain unverified. The next commissioning step is a synchronized observation with independently measured references and labeled public discards.

## 13 December 2026 milestone

Ready for a supervised camera survey. Physical motion remains disabled in the new path. December 21 is at risk. No new rig gate has passed. The proposal includes two arm coordination and a helper role. Neither Qwen nor flow matching is required for this work. Our full round objective goes further than the proposal MVP.

## 16:12 physical recording

Capture report (`outputs/commissioning/20261213_161232/capture-check.json`, lab machine only) shows 128 accepted bundles, 22 rejected, 128 distinct images per channel and 128 usable marker frames. Median valid depth 82.33%. Median host arrival spread 63.38 ms, maximum 79.68 ms. Median camera position shift (0.219, 0.249, 0.015) mm. These are stationary measurements. Five sampled views show distinct wrist perspectives. Wrist identification and boundary signoff remain pending. One pending G0 attempt in the total below. No pick authorized. [Setup guide](HUBOT_TABLE_SETUP.svg) uses the first simulated wall center for a static test only. The full simulated wall overlaps the marker. Complete calibration before dealing.

## Live preview restored

The operator reports that the preview now works. The preview was followed by the 16:12 recording above. G0 remains open pending the sustained capture, wrist identity and table outline checks. The preview recovery is separate from the two logged failed attempts. Use the 15:54 candidate for comparison if the camera and marker are unchanged.

## Second live preview attempt

All four readers initially delivered frames, then /dev/video4 stalled through retry 6. The screenshot shows native depth 83.9% valid, age 46 ms, and wrist ages 27 and 19 ms. Timing alone does not identify the triggering device. Debug capture now requests 15 fps per camera at unchanged resolutions. Other capture defaults remain unchanged. scripts/check_camera_load.py measures sustained delivery and reports USB paths and speeds where available. See outputs/integration/camera_load_tests.log for 19 passing offline tests. No physical retest here.

## Update after the 15:54 capture

The operator reported "RuntimeError: Timed out waiting for the overhead stream" on /dev/video4. A separate RGB calibration succeeded. The original debug reader stopped permanently on one exception. scripts/camera_feeds.py and scripts/player_debug.py now stage startup and reopen failed debug feeds automatically. Other robot readers do not opt into retries. scripts/play_table.py supports camera subsets. The initial cause of the stall is unconfirmed. The physical host must retest. See outputs/integration/timeout_regression.log, 17 tests passed including a forced timeout and recovery.

Latest candidate outputs/lack_d435i/table_20261213_155415_513254/marker_pose.json, 30 frames, RMS 0.114 px, XYZ (−462.64, 46.78, 373.23) mm, down 40.20°, yaw −4.62°. Optical axis hits (−22.40, 11.18) mm. See outputs/integration/survey_155415.json. Camera position differs by about 4 mm from 15:06 and predicted rack centers shift by up to 11.92 pixels. No activation. Physical arms obscure portions of the table in the saved frame. The render assumes simulated parking poses.

With the new camera estimate, 17/17 robot slots remain visible. Strict opening visibility falls to 0/100 due to two rays of 81 blocked by the right upper arm on opponent seat 1 slot 16 in each deal. See outputs/integration/rig_155415/audit.json. Testing both side racks 5 mm closer to center (tile centerlines 30 mm from side edges) restored 100/100 in outputs/integration/rig_155415_inset5/audit.json. This tests visibility alone. No default changes or physical pose adjustments. Earlier results below refer to the 15:06 candidate.

## Physical gates

Counts cover complete trials on this mounting only. Zero means untested. Record each attempted gate with its session, calibration, first and last bundle, result, intervention count and failure reason. Count helper placement as an intervention and an autonomous failure.

|Gate|Attempts|Successes|Failures|Interventions|Evidence and outstanding check|
|---|---:|---:|---:|---:|---|
|G0 four live streams|3|0|2|0 reported|Two RGB timeouts. One capture pending visual confirmation|
|G1 shared calibration|0|0|0|0|December marker candidate only. Need independent survey and both fits|
|G2 perception|0|0|0|0|Archived pilot only. Need labelled current sessions|
|G3 independent pick and place|0|0|0|0|Need isolated trials per arm with tool feedback|
|G4 transfer and rack|0|0|0|0|One simulated slide completed. Need observed buffer and rack trials|
|G5 collaborative turn|0|0|0|0|Need linked public events, scans, commands and measured outcomes|
|G6 ten consecutive autonomous turns|0|0|0|0|Need unbroken trace with zero interventions|
|G7 legal round|0|0|0|0|Need adjudicated round including claims and flowers|
|G8 repeatability and recovery|0|0|0|0|Need repeated runs and supervised fault tests|

This session could not open a loopback socket (one startup attempt denied with PermissionError), access /dev/video* or serial devices, or verify the shared GPU queue. The website was exercised through HTTP handlers in memory. Browser rendering, camera identity, simultaneous bandwidth and live freshness remain unverified. No motor command, model run, training, calibration activation or change to simulation defaults. Git metadata was unavailable for revision verification.

## Work and evidence today

1. Extended scripts/play_table.py, scripts/player_debug.py and scripts/dashboard/cameras.html. Local preview and recording are separate. POST returns 405. Live previews show device, arrival, age, depth validity and single frame ArUco fit. Saved observations can be inspected independently of detector timing. Select an observation for raw RGB pixels. Depth preview uses native depth, without RGB registration.
2. Added scripts/physical_session.py and scripts/verify_capture.py. Recording saves four PNGs per accepted bundle, native 16 bit depth, session ID, monotonic host arrivals, four image hashes and pose hash and event logs. Reject missing, repeated, stale (>1 second) or spread >80 ms. At most 5 bundles per second. This measures host arrival, not shutter synchronization.
3. Added scripts/commission_table.py, scripts/check_rig.py, scripts/audit_collaboration.py and more useful inverse kinematics diagnostics in src/xlerobot_mahjong/robot.py. See outputs/integration/rig/comparison.jpg and audit.json. Candidate camera applied in memory. 100 of 100 opening deals cleared sampled surface visibility, 17 of 17 rack surfaces visible in the reference depth render. Maximum projected rack shift from old calibration 4.57 pixels. Neither hidden wall layers nor detection accuracy are certified by this test.
4. Added scripts/session_scan.py, jobs/session_scan.sh and scripts/physical_metrics.py. Existing projects/vision/weights/hubot_with_real2.pt checked by SHA256. Full overhead image only. Ambiguous rack boxes remain unknown. Flat coordinates assume a face 14 mm above the table. Do not use these for stacks, upright faces, the flip fixture or grasp execution. Upright rack centers assume the simulated rack geometry. No depth fusion or wrist classification yet.
5. Replayed 21 November overhead images with stored detections. Six independently reviewed frames all show 6m. At IoU 0.5 and confidence 0.4, upright 3 TP, 0 FP, 0 FN, flat 3 TP, 1 FP, 0 FN. Matched classes 6/6. No full racks, measured coordinates or latency in this pilot. See outputs/integration/annotations.json and archived_metrics.json. Historical predictions lack confirmed current weight provenance.
6. Added src/xlerobot_mahjong/commissioning.py and scripts/turn_evidence.py. Confirmed events reconstruct seat, phase, discards, melds and robot hand. Ordered observation IDs, matching scan hashes and hand consistency are checked. mAIjong version 058b8b2458c577d614e4222b7b278c2c8dbd31ad supplies rule functions. The project's practice_strategy ranks discards by shanten then unseen improving tiles. Dashboard shows actual ranking when available. No simulated hidden wall or opponent hands enter this path. Basic response options are reconstructed from public observations. Full pass locks, ting, concealed kong handling, claim priority and scoring still need validation. scripts/public_discard.py proposes an opponent discard from a baseline and three matching observations in a reviewed public region. It needs measured seat regions and operator confirmation of workspace visibility. Automatic transitions from cameras are pending.
7. Sequential evidence coordinator checks right draw to buffer, left flip, left insert, discard and refill. One owner reserves the table. Failed verification holds the reservation for reconciliation. These are recorded attestations. No hardware scheduler, automatic park verification, measured collision clearance, recovery controller or arm transport is connected. No simultaneous motion.
8. scripts/sync_feedback.py joins timestamped episode_recorder style logs to images using most recent prior sample within 80 ms. Historical November 25 overhead matches 2392/3778. See outputs/integration/history_sync.json. New dual arm logs require same host, session and arm tags. Missing feedback stays null. Command, measured joints and gripper data require a future supervised recorder connection. Existing camera mode never opens serial.
9. Regression snapshot in outputs/integration/regression.log has 73 passed, 3 deselected and 6 subtests passed. The helper branch can satisfy an older simulation stage test. Use the explicit contact audit below to distinguish autonomous completion.

## Calibration record

The operator confirmed 90 mm from each nearest corner along the 550 mm edge to the middle of the base aligned with the pan axis. Origin is the center marker, +X away from HuBot, +Y to its left, +Z up. The 370 mm lateral spacing is confirmed by that measurement. Depth, yaw, height and marker alignment still require measurement.

|Frame in mm|Previous base origin|Nominal flush base origin|Nominal pan anchor|
|---|---|---|---|
|Left|−252.635, 170, 2.4|−252.635, 185, 2.4|−213.800, 185, 64.8|
|Right|−254.32, −175.42, 0.72|−252.635, −185, 2.4|−213.800, −185, 64.8|

Nominal bases face +X with zero yaw. Check the pan line is 61.2 mm inward from the near edge and measure both base headings independently. Pan zero and yaw can compensate for each other in a fit. outputs/integration/base_center_candidate.json contains table_from_rgb, both nominal_base_from_table matrices, inverses and historical gripper_from_wrist matrices in mm using column vectors. None is approved. Preserve configs/real_joint_map.yaml and configs/real_joint_map_right.yaml for history. Their previous wrist position errors were about 15.7 and 17.6 mm RMS. Mount relocation alone need not change encoder scales. Verify serial identity, zero, limits, horn indexing, wrist mounts and gripper calibration independently.

configs/stand_setup.json still references stand_trial_20261120. The December 13 15:06:29 candidate is marker 0, DICT_4X4_50, 96 mm black square, 30 frames, RMS 0.072 px, down 40.08°, yaw −5.29°. Lens XYZ (−458.71, 47.53, 372.92) mm. The optical axis hits the table at (−17.46, 6.67) mm. A centered image is compatible with a laterally offset lens. The earlier +49.63 mm estimate agrees within about 2.1 mm. Keep the camera fixed. Measure the black square center to all edges and verify axis orientation. A rotated marker changes these estimates.

A fresh fit of the saved raw image agrees with the candidate. Possible far edge residuals +1.5 to +6.6 mm, right edge −5.0 to −5.6 mm. These are line candidates, not surveyed landmarks. Near corners are out of view. Use independently measured inset marks referenced to each corner. Do not infer millimetre accuracy from marker RMS. The +26, −1.3 mm translation in configs/real_arm_corrections.yaml belongs to the old fit. Do not apply it to new observations. Compare optical, arm and relative residuals on held out points separately. Legacy motion scripts still reference earlier files. Keep them offline.

## Multiplayer and rack failure

In scripts/play_table.py, schedule_motion puts a stock draw into pending_motion. Start HuBot turn releases it through start_robot. run_cameras plays PlayerCameras.movements, stops on placement requests and uses a queued player scan before play_observation. Simulation checks a dealt rack against a referee and uses virtual views. That route cannot directly drive the real table. Waiting for placement means the simulated helper request must be resolved. It is not a physical launch command.

outputs/integration/turn24.jsonl traces one simulated trial with referee labels explicitly substituted for inference. Right draw, buffer transfer, left flip, insertion and discard 1z completed. Refill from slot 17 to 14 failed, one helper request, zero autonomous completions. Lift reached 64.39 mm. Target IK hit maximum wrist roll, position error 13.02 mm, rotation error 17.58°, weighted residual 0.027787 m versus tolerance 0.009 m. No arm contact with table or other arm and only 0.0065 mm neighbor drift at rejection. The target matched the vacancy. This failure precedes release, with incompatible grasp directions in the sampled poses. See rack_ik.log and rig/audit.json. Local tilt and yaw trials (35) and staging trials (36) did not yield a verified route. See tilt_yaw_sweep.log and staging_sweep.log. Do not relax joint bounds or silently substitute a helper.

### Refill fix and retest

demos/player_contact.py and demos/player_cameras.py now try a short row slide in the symmetric simulation when direct IK fails at a contiguous vacancy in slots 14 to 16. The controller tests a private copy of the occupied scene before showing any motion. A low trial displaced a neighboring flower by 15.84 mm. The selected 22 mm tool height cleared that flower. Each shifted tile generates its own slot update. Excess displacement, rotation, contact or joint limit violations reject the slide. Longer shifts and gaps still need another approach.

Seed 24 after the fix (`outputs/integration/slide24.jsonl`, lab machine only) completed one simulated contact sequence in one attempt without a helper. Slot 14 to 16 center errors were 2.09, 1.43 and 3.44 mm. Largest other tile movement was 0.89 mm. Zero arm to table, interarm or joint limit violation steps were reported during the slide. This is one seeded geometry using the simulator's original camera configuration and referee labels. The extra 100 opening checks used the December camera candidate separately. The physics player rebuilds poses between game states. Accumulated placement drift and real slide friction remain unknown.

The full camera, integration and player table run after adding the slide passed 37 tests in 206.23 seconds, including all four camera profiles. See outputs/integration/slide_regression.log. The symmetric seed 24 regression now rejects helper requests and checks shifted rack order against both server and logical inventory. A later overlapping test run after adding claim scores passed 56 tests and 6 subtests with 4 profile tests deselected. See outputs/integration/turn_regression.log. These counts overlap. src/xlerobot_mahjong/engine_player.py and practice_strategy.py expose the actual pass and claim scores when evaluated, including average replacement scores. The replay rejects confirmations of a different meld.

The focused camera and event suite reports 12 passed in outputs/integration/review_regression.log. This includes an actual saved marker RGB image with substitute wrist and depth inputs, a corrupted image rejection and a simulated three observation discard review.

## Next three priorities and critical path

1. Verify G0 and independent table points, then fit both mounts and validate G1 on unused points. Keep the lens fixed.
2. Label current views for G2. In parallel extend the short slide to more vacancies or use a supported regrasp in private MuJoCo scenes. Check all target slots, neighbors, order, park clearance and grip before enabling it.
3. Only after explicit supervised motion authorization, validate isolated right and left grasps and parking, then buffer exchange, packed rack and recovery. Connect measured task checks to the coordinator. Require camera and joint evidence after each action. Progress through one turn, ten autonomous turns, a legal round and repeatability. Stop on stale data, disputed claims, uncertain pose or missing feedback.

See [physical verification commands](HUBOT_CAMERA_RUNBOOK.md). No physical attempt can be inferred from a simulation log.

## Table marking guide

HUBOT_MARKING_GUIDE.pdf, HUBOT_MARKS.csv, HUBOT_A4_TEMPLATE.pdf and HUBOT_FULL_SIZE.pdf document the proposed 30 mm side rack inset from each side edge. All 110 center references fit the nominal table without mutual footprint overlap. This excludes bases, mounts and moving grippers. W03 through W08 overlap the marker. Place alignment ticks 330 mm from the near edge and use a ruler to locate the 300 mm row. Leave the marker untouched. The working simulation still uses 25 mm side offsets. Discards, melds and flowers depend on the evolving game.

## Opponent discard test

HUBOT_DISCARD_SPOTS.pdf shows one proposed test location per opponent. In table mm these are seat 1 (−24, −72), seat 2 (72, 0) and seat 3 (−24, 72). These points avoid the fixed starting footprints and marker. They are not reserved by the live system. Three offline discard and response tests passed. Real detection, seat assignment and claim window closure remain unverified.

## Accumulating discards

HUBOT_DISCARD_ROWS.pdf replaces the single spot proposal for multi turn layout testing. HUBOT_DISCARDS.csv gives 64 individual centers and 8 shared overflow centers. scripts/discard_layout.py checks flat footprints against HUBOT_MARKS.csv. Minimum nominal gap to a discard is 2 mm. This does not verify visibility, gripper access, placement tolerance, or capacity with flowers and melds. The simulator still allocates discards dynamically. Keep marks temporary and leave the marker untouched.

For recorded review use scripts.public_discard with --rows instead of --zone and its four observation IDs and --reviewed-clear. The baseline face counts must match confirmed unclaimed discards. Three observations must preserve earlier marks and add one stable face on the expected player's row or shared overflow. This is a proposal only. Confirm any claim and reconcile the removed tile before the next baseline. See outputs/integration/discard_rows.log for offline checks.

## Reviewed table advisor

scripts/table_advisor.py integrates recorded or arriving YOLO detections with the camera dashboard through --advisor. scripts/play_table.py accepts local reviewed event confirmations only in this mode. The default remains read only. Confirmation history persists in turn.json and events.jsonl. HuBot recommendations use a confirmed visible rack, numbered discards, public melds and the draw count. The latest slot and bounding box determine claim identity. Arm suggestions use table side only. The replay now tracks Hu and Pong pass restrictions. No arm or calibration was changed.

The shared two slot queue accepted bounded job 301 for the first 30 bundles in outputs/commissioning/20261213_161232/capture. Both GPUs were reserved at last check. The recorded dashboard served 128 bundles and 72 projected marks over loopback. A browser check showed that the left arm occludes projected marks in that pose. Static staged results are not physical G2 or gameplay evidence. See HUBOT_CAMERA_RUNBOOK.md for the test and limitations.

Focused advisor regression result, 45 passed and 6 subtests passed. See outputs/integration/advisor_tests.log and outputs/integration/advisor_review.png.

## December 13, connected draw wall trial

HUBOT_CONNECTED_WALL.pdf and HUBOT_CONNECTED_MARKS.csv replace the wall positions only for this proposal. Use the existing HUBOT_DISCARDS.csv. Print HUBOT_CONNECTED_A4.pdf at actual size and verify the 100 mm line. Leave the 96 mm marker untouched. The U holds 40 touching stacks after dealing. Keep the last stacks for replacements according to game state. This plan does not allocate extra space for flowers and exposed melds.

Run python3 -m scripts.connected_wall and /usr/bin/python3 -m scripts.draw_connected_wall to regenerate. All 182 nominal footprints fit. Both corners touch along 6 mm. Minimum clearance between the wall and other spaces is 2 mm. Check ten real tiles together for a 220 mm run before marking.

With the 15:54 pose candidate, scripts.check_rig --connected-wall passed 100 of 100 simulated opening visibility checks and 17 of 17 rack depth checks. See outputs/integration/connected/audit.json and comparison.jpg. This uses the simulated park poses and dynamic public tile placement. It does not measure YOLO or physical reach.

scripts.audit_collaboration --seed 24 with --wall connected and --wall staged each stopped once, zero successful turns and two requests for assistance. See outputs/integration/connected/direct.jsonl and staged.jsonl. The simulated overhead depth reader could not isolate the touching top. Moving W01 alone to the original pickup coordinates passed the depth check but the contact trial reported 27.2 mm drift. The default game and active calibration are unchanged. No physical attempts or gate changes.

Next, verify spacing and the overhead image with temporary marks and stationary arms. Then test depth segmentation using the known stack pitch and visible end edge. Resolve pickup drift and neighbor contact in simulation before supervised hardware trials. Autonomous drawing remains blocked for December 21.

## December 13, HuBot flowers and exposed groups

This revision supersedes the earlier connected layout capacity note. The 55 cm table now includes eight HuBot flower centers and five groups of four HuBot meld spaces. Opponent displays still need separate space. The existing 72 discard centers, wall, rack and station locations are unchanged. Page three of HUBOT_CONNECTED_WALL.pdf has the dimensions. The nine sheet HUBOT_CONNECTED_A4.pdf includes all marks. Nominal checks passed for 210 locations including the 72 discards. Minimum wall clearance to other areas remains 2 mm.

The offline command below projects flat surfaces at the saved candidate pose against an opening scene with parked arms. All 2268 samples on 28 proposed tile surfaces were clear. See outputs/integration/connected/exposed.json. This is a geometry check only.

```bash
PYTHONPATH=.:src MUJOCO_GL=egl /tmp/mahjongbot-venv/bin/python -m scripts.audit_exposed outputs/lack_d435i/table_20261213_155415_513254/marker_pose.json
```

The detector metadata contains 1f through 8f. scripts/flower_row.py, scripts/table_advisor.py, scripts/turn_evidence.py, scripts/dashboard/cameras.html, game_state.py and commissioning.py support reviewed HuBot flower exposures, replacement chains and a tail estimate. Opening replacements happen before setup. Seven or more flowers and exhausted draws require review. Opponent flowers during play and physical meld verification remain manual. Estimates assume all prior tail draws were accounted for. See HUBOT_CAMERA_RUNBOOK.md for the physical procedure.

Offline advisor, commissioning, game state and debugging tests passed (45 tests and 6 subtests). See outputs/integration/connected/flowers.log. Tests used synthetic detector boxes. No new physical attempts, failures, successes or interventions for G0 through G8. No calibration, weights or default simulation changes. Autonomous gameplay remains blocked. Next verify the new rows with real detections, resolve connected wall segmentation, then clear the contact drift in simulation.

## December 13, placement dexterity check

Use the current FL and M marks for camera and manual tests only. Run PYTHONPATH=.:src MUJOCO_GL=egl /tmp/mahjongbot-venv/bin/python -m scripts.audit_public_place to reproduce. See outputs/integration/connected/placement.jsonl. Seed 24, symmetric arms, connected wall, face up tile manually staged at B before each simulated attempt. This isolates placement from drawing and flipping. A preliminary empty scene with overlapping unused tiles was invalid and excluded. The logged tests use the opening scene.

The left grip reached the approach and release poses in inverse kinematics for 24 of 28 centers. FL8, M32, M33 and M34 failed. This screen is specific to one grasp and does not establish clearance. Five simulated transfer attempts, zero accepted, five rejected, no assisted completions. Left FL1 missed by 5.9 mm and M11 missed by 11.8 mm. With the previous tile centered, left FL2 displaced FL1 by up to 3.9 mm and M12 displaced M11 by up to 5.6 mm during retreat. Right FL8 failed to pick up at B, leaving its target reach untested. Zero physical attempts or gate changes.

Next isolate release error on an empty surface, test wider spacing or a guided slide into a row, then recheck loaded neighboring slots and the right arm pickup pose. Keep marks temporary. No physical movement or calibration changes.

## December 13, four row slide trial

The left gripper now releases in open space and uses its outer fixed jaw to align the tile before backing away and lifting. demos/public_slide.py checks the slide lane and staged position in simulation. demos/player_contact.py accepts an optional placement callback. scripts/audit_public_slide.py runs this path in the existing multiplayer scene. The default multiplayer controller is unchanged. The physical advisor supports --slide-layout and records the layout with each confirmation. See HUBOT_CAMERA_RUNBOOK.md for capture commands.

HUBOT_SLIDE_LAYOUT.pdf, HUBOT_SLIDE_MARKS.csv and HUBOT_SLIDE_A4.pdf are experimental. HUBOT_SLIDE_FL4.mp4 shows simulated contact replay with illustrative face labels. It starts from a face up tile at B. The screen uses seed 24, independently resets the scene for every target and fills the other rows plus preceding spaces in the active row. These are clearance tests, not a legal game or 28 sequential placements. No human rescue occurred after staging. The unchanged acceptance checks include 4 mm position tolerance, rotation, other tile drift up to 2 mm, joint and collision checks.

Evidence in outputs/integration/slide follows.

1. With nominal touching stacks, 18 of 28 passed and 10 stopped during pickup for excess drift. touching.jsonl combines loaded.jsonl with updated_m3.jsonl, which replaces the four earlier M3 coordinates. A passive test also reproduced wall drift with stationary arms.
2. For seam.jsonl the simulator scales wall centers about table center by 1.0005, creating about 0.011 mm between consecutive straight stacks. Do not try to measure that adjustment physically. All 28 passed, maximum position error 0.98 mm and maximum other tile displacement 0.63 mm. The wall is still subject to instability at exact contact.
3. With the same spacing, four targets each at ±1 mm lateral buffer error passed 8 of 8 in offset_1.jsonl and offset_-1.jsonl. After adding the lane check, four representative repeats passed in guard.jsonl. The geometric test checks all lanes. The camera survey had 2268 of 2268 clear samples at the December 15:54 candidate in visibility.json. The focused regression suite passed 47 tests and 6 subtests in tests.log.
4. No physical attempts, successes, failures or interventions added to G0 through G8. No calibration, camera mount, weight or default simulation layout was changed. The December 21 demonstration still needs physical validation. Priorities are real camera checks on temporary marks, reliable pickup and delivery from the wall to B including the right arm, then sequential placements with measured feedback. Earlier groups with a blocked right side need another approach.

Reproduce offline from the project root.

```bash
export PYTHONPATH=.:src
PY=/tmp/mahjongbot-venv/bin/python
"$PY" -m scripts.audit_public_slide --workers 4
"$PY" -m scripts.audit_public_slide --seam --workers 4
"$PY" -m scripts.audit_public_slide --seam --offset-mm 1 FL1 FL4 M12 M31
"$PY" -m scripts.audit_exposed --slide outputs/lack_d435i/table_20261213_155415_513254/marker_pose.json
/usr/bin/python3 -m scripts.draw_connected_wall --slide
```

## December 14, live YOLO on GPU 0

The plain --camera-debug preview had no capture session or detector input. The dashboard now shows the YOLO state and a link to the annotated source image. Started a five minute slide layout session in outputs/commissioning/gpu0.dhn0bQZi/capture using the unchanged December 13 candidate. Shared queue job 310 used GPU 0 through tsp0 and jobs/session_scan.sh. Inspect with tsp -o 310. No arm transport. At a live HTTP check all four feeds contributed, 104 bundles were accepted and 58 rejected. One 1280 × 720 RGB result had 21 boxes at 8.14 ms inference, age 0.14 seconds. The advisor correctly blocked ambiguous rack assignments including H02 through H05. Camera delivery and detection are working. Tile accuracy, calibration and complete hand recognition remain unverified. Review the projected rack against the physical row before gameplay. No physical manipulation attempted. Focused camera tests passed 29 of 29.

## December 14, movement readiness

The left controller matched the configured serial ID and its read only register audit passed. See so101_workspace/diagnostics/motion-preflight-20261214T042703Z.json. All six torque readings were off, status zero and temperatures 38 to 41 °C. No motor writes or movements. Right arm preflight not run. The GPU 0 recording ended with 1323 accepted bundles and 176 rejected. The last three of 1000 detector outputs each resolved 10 rack positions with four ambiguous boxes. Physical base map Y values remain +170 and −175.42 mm versus nominal shoulder lines ±185 mm. Do not use those maps for automated pickup. Next consider a supervised empty left gripper check, then verify both base transforms and rack alignment. Physical manipulation gates remain open.

## December 14, supervised left gripper motion
One empty gripper test passed, zero failures and no corrective intervention. Opening 2349 to 2393 against 2399 target. Return 2359 against 2349 target, at the 10 count tolerance. Speed 50, peak observed tracking error 50 counts at command onset. Postflight confirmed 2358 with all six left motors torque off, temperatures 37 to 40 °C, zero faults. See outputs/integration/left_gripper_20261214. No right arm commands. No tile manipulation attempts or gate changes. Base calibration and rack alignment still need verification.

## December 14, hand reconstruction review

Live overhead preview showed 15 accessible rack faces. Neither wrist resolved an extra tile. Job 310 had finished and no confirmed turn existed. Of 1000 stored scans, 977 agreed on the same ordered 15 faces. scripts/session_scan.py now resolves overlapping rack boxes only when other detections force a unique, ordered assignment with adequate separation. Reprocessing the existing boxes in memory resolved 15 positions on 995 frames, 9 on five, and no complete 16 tile hands. No new inference, saved detection edits, game events or motor commands. Confirm the sixteenth face, actual turn and public history before making any decision.

## December 14, live detector restored

Job 310 completed its 1000 frames in 227 seconds. The dashboard was still showing saved evidence over an hour later. Added --live-yolo, scripts/live_yolo.py, jobs/live_yolo.sh and a dedicated live RGB panel. Job 311 runs on GPU 0 for up to 1800 seconds and has no motor or game transport. Live endpoint counts 111, 119 and 126 over about one second showed the same 16 assigned faces. Inference took 7.88 to 8.10 ms and frame age at server read was 15 to 51 ms. These are sample measurements, not accuracy or end to end latency certification. White Dragon was assigned to H01. Nine local exchange and camera tests passed. No new motion or gameplay gates passed. Verify the hand and establish the first player and public discard history before decisions.

## December 14, visual hand and draw guide

Refresh the live YOLO dashboard. Mint outlines show unambiguous rack assignments. H17 was unassigned and H16 through H01 showed 16 tiles. The dashed amber location is the expected position in the connected layout. W01 upper projected onto bare table in the tested view. A green color check is a visual warning only. The camera cannot establish the wall break, last draw or remaining layer from this check. The blue pin in HUBOT_DRAW_EXAMPLE.png illustrates a possible first stack chosen manually. HUBOT_LIVE_DRAW.png shows the unpinned state. The browser holds pins and counters locally, with no game or motor writes. Update every draw, including other seats. The guide assumes the initial 16 tile reserve and needs human review after Kongs. It does not determine whether a draw is legal. Browser checks covered W01 upper and lower, W02, W40, pinning and reset. Ten focused tests passed. No physical gate changes.

## December 14, pickup readiness check

Live RGB showed the connected wall, rack and several tiles covering the center marker. No isolated test target. scripts/grasp_tile.py find_tile selects tiles[0] independently of browser pins. Its dry run moves hardware. Survey 155415 remains unverified. Clear the table for marker and shoulder alignment checks before a single tile trial. No serial commands or motion, zero new G3 attempts.

## December 14, blue pin and registered depth

The camera dashboard now checks a pixel against native depth with the center marker covered. This is a surface measurement only. G1 and G2 remain open. No G3 attempts, motor commands, changes to active calibration or GPU submissions. The existing grasp_tile.py still uses its original detector and must not be used for a pinned stack.

1. scripts/d435i_registration.py read the connected D435i factory lens geometry, relative rotation, translation and depth scale without starting streams. outputs/integration/d435i_factory_20261214.json (7478b45e3121) matches the RGB intrinsics in the unverified December 13 pose dc82e546eb00. Confirm the printed device serial at startup. The check enforces a common USB port, not automatic serial matching.
2. scripts/pickup_check.py, scripts/play_table.py, scripts/player_debug.py and scripts/dashboard/cameras.html expose a read only snapshot. Pin a stack in live YOLO or click the D435i RGB preview directly. Use a stationary scene. The check samples a fresh RGBD pair at the selected pixel, not the earlier YOLO frame. It does not associate tile identities or estimate yaw. The central 80 percent height span limit of 6 mm and layer tolerance of 4 mm are diagnostic choices.
3. outputs/integration/pin_replay_20261214.json sampled 100 evenly spaced observations from gpu0.dhn0bQZi at (770,308). 98 upper layer matches and 2 mismatches. Median height 30.66 mm. outputs/integration/pin_live_20261214.json and .jpg show 10 live upper matches (median 30.55 mm) and one intentional lower mismatch. Four camera feeds returned frames. These are repeated measurements of one location, not independent pickups or proof of localization accuracy.
4. outputs/integration/pin_bare_20261214.json contains five probe locations. Exclude (463,241), which intersects the left wall and reads about 27 mm. Remaining apparent table medians were 1.79, 4.82, 1.58 and 0.17 mm. Two samples exceeded 80 ms host arrival skew. No correction applied. Verify physical reference points before relying on these estimates.
5. Tests passed in test_pickup_check.py (2), test_player_debug.py (8) and test_live_yolo.py (2). The socket test required host access. Dashboard script passed node --check.

Next verify table reference heights and corners, measure both shoulder transforms, then validate a single isolated target including wrist alignment and clearance before requesting supervised movement. No physical gameplay gate advanced. See HUBOT_CAMERA_RUNBOOK.md for commands.

## December 14, physical integration session (updated gate definitions)

G0 blocked. Operator confirmed supervision and bounded procedure. No motion run was started. One arm at a time, isolated tile first, 20 counts/s travel and descent maximum, gripper speed 50, original joint and load limits. These are session ceilings, not newly applied controller settings. Parking, clearance, continuous sensing and stop handling must be verified before a specific supervised run. The preview cannot stop motors.

Evidence directory `outputs/integration/arm_check_1797227002583350825`. All four cameras returned images. Job 312 averaged 14.93 FPS over a two second sample and exited on socket reset during preview deployment. Job 313 resumed GPU 0, 8.38 ms inference and 16 assigned slots in live-yolo-updated.json. No independent face accuracy score. Detector ends at 15:40 Taipei or preview shutdown. Inspect with `tsp -c 313`. No other workload changed.

1. scripts/check_arm_start.py reports both saved calibrations matched all twelve motors. Left 36 to 39 °C, right 35 to 39 °C. All torque off and no faults. Right shoulder lift 925 below approved minimum 971, elbow at 3042 maximum. Side specific left.json and right.json replace the ambiguous same second preflight evidence. No limit changes.
2. Camera pose dc82e546eb00 and registration 7478b45e3121 remain diagnostic only. The marker check recorded 0 usable frames in 35 requests in outputs/integration/live_marker_1797227371875342397.json. Both shoulder transforms and wrist mounts remain unverified. No historical arm correction activated.
3. scripts/pin_target.py and the dashboard estimate green face geometry and adjacent heights. pin_repeat.json contains 12 live observations in 1.94 s. Nine resolved the face and found an obstruction, two had ambiguous geometry and one rejected the height. The blue pin does not establish a legal draw. The controller inspected pickup-check-updated.json and refused the pose. Nominal coordinates are not measured transforms. The direct grasp CLI now requires explicit pose, survey and target. Snapshot inspection cannot enable motion. No executable dual arm trajectory or continuous safety interlock was validated.
4. 65 offline regression tests passed (regression.log), plus two socket tests. These do not advance physical gates.

| Physical gate | Attempts | Successes | Failed or blocked | Corrective interventions | Seconds | Evidence |
|---|---:|---:|---:|---:|---:|---|
| G0 readiness | 1 | 0 | 1 | 0 | 387.76 | Elapsed from left audit to final pin sample, files above |
| G1 isolated pick and place | 0 | 0 | 0 | 0 | 0 | Not started |
| G2 wall pickup | 0 | 0 | 0 | 0 | 0 | Observation only |
| G3 transfer and flip | 0 | 0 | 0 | 0 | 0 | Not started |
| G4 discard and refill | 0 | 0 | 0 | 0 | 0 | Not started |
| G5 one autonomous turn | 0 | 0 | 0 | 0 | 0 | Not started |
| G6 five turns | 0 | 0 | 0 | 0 | 0 | Not started |
| G7 ten turns | 0 | 0 | 0 | 0 | 0 | Not started |
| G8 claims and flowers | 0 | 0 | 0 | 0 | 0 | Not started |
| G9 legal round | 0 | 0 | 0 | 0 | 0 | Not started |

Next expose the center marker only for the one time check, resolve the right arm resting position with the operator and audit again, then verify shoulder and wrist transforms and safe parking before isolated pickup. December 21 physical demonstration is not yet ready.

### December 14, G0 repeat and connected wall inspection

Evidence in `outputs/integration/arm_check_1797227966632543160`. One additional readiness attempt blocked, 0 successes, no physical motor commands or interventions confirmed. G0 cumulative 0/2. G1 through G9 remain unattempted. Host audit ran about 0.5 s after the 3 s marker collection. All 12 motors reported torque off. Right lift stayed at 925, four counts above the hardware minimum and 46 below the approved minimum (921 + 50). The historical right rest lift was 1112. Saved homing offset −497 matches. At the observed pose the model estimates +0.032 Nm of gravity torque toward increasing counts. No evidence of downward drift into the lower limit during observations. A resting pose near the mechanical endpoint is plausible. Cable forces and physical contact remain unknown. No limits changed. See gravity_check.py, gravity.txt and right.json.

The live marker attempts live_marker_1797227966477825669.json and live_marker_1797228099704641365.json had no usable frames. Center marker covered on the latest image. No new transforms activated. Repeat marker and both arm audits after physical intervention. Verify stable supported parking, tabletop corners, shoulders and wrist poses before G1.

At RGB (770,308) the neighbor immediately to image left (740,308) occupies the proposed finger path. Dashboard jaw_clearance.png shows nominal 8 × 2 mm tip boxes and 6 mm approach gap on both axes. The rotated approach returned mixed depth at both ends. A lateral slide would need room for the approach envelope and verified support for the upper tile. Neither was established. Use an isolated tile for the first trial. No connected wall manipulation authorized by this check.

local_heights.json contains 8 sets of live probes. scripts/compare_stack_height.py compared 6 resolved observations (median 30.44 mm) with 128 earlier depth frames at the same table XY (median 3.39 mm). Estimated relative height 27.05 mm. Earlier exposed surface and camera alignment may differ, so reference.json is not calibration. No zero correction. 18 diagnostic tests passed. No physical pickup, transfer or game state change.

### December 14, connected wall recheck at 14:18 Taipei

The operator reports isolated handling already worked. Focus is connected pickup. No new isolated trial. G0 0/3 cumulative, one additional readiness attempt blocked before torque. G2 physical pickups still 0 attempted. Repositioning occurred between audits, method unconfirmed. No corrective intervention during checks. Evidence in outputs/integration/arm_check_1797229120590765696.

1. Both register audits are now inside approved ranges, right shoulder 1088, right elbow 3041. Neither arm commanded. Both wrist feeds, native depth and RGB online. GPU 0 job 314 restored the live detector. Two 30 frame surveys live_marker_1797229190095140137.json and live_marker_1797229287524154999.json put the camera within 1.01 mm of dc82e546eb00, maximum marker corner delta 0.58 px. This verifies repeatability only. Wrist images lack a complete marker and both new base transforms and parking clearance remain unverified.
2. connected.json records 10 depth checks each at four connected wall positions and the former pin. No resolved upper tile at the old pin. Finger sampling in scripts/pin_target.py uses observed points inside the nominal 8 by 8 mm sweep for each tip. Depth at edges can include the target and missing points cannot certify free space. The rightmost tile of the short left row (537,298) had seven resolved observations, all blocked across 22 mm by the next stack to its left and all seven showed possible overlap across 30 mm. See jaw_clearance.png. Diagnostic thresholds only. No motion permission.
3. screen.py and reach.txt are offline model checks. A rotated 30 mm approach at that left target had modeled tilt 5.55 degrees, closing direction error 3.62 degrees. The right target (734,274) exceeded 30 degrees in all four tested cases. No collision free trajectory established. No manual tile separation required for further sensing. Verify wrist and base references before motion and check the rotated grip using an independent view. 15 diagnostic tests passed.

### December 14, dashboard grasp planning

The existing camera website now accepts a tile and optional destination, arm and Auto, 22 mm or 30 mm grip. scripts/web_grasp.py checks a fresh RGBD observation against the server selection before solving nominal IK. scripts/play_table.py accepts only planning requests in this mode. scripts/dashboard/cameras.html previews the fixed jaw trace and three individual stages. STOP preview only cancels browser animation. There is no browser motor transport, live stop channel or verified wrist and base calibration. No change to physical gate counts.

Browser verification rejected the former (537,298) upper tile at 7.31 mm. (734,274) resolved at 29.92 mm. Both modeled grips had overlap and tilt warnings. The optional destination produced 126 modeled points with the left arm snapshot. Verified animation stop, stage selection, grip change invalidation and physical locks. 17 tests passed in test_web_grasp, test_player_debug, test_pin_target and test_pickup_check. No robot motion. Job 314 exited on preview socket reset during reload. GPU 0 job 315 resumed the detector for 4200 seconds. Inspect with tsp -c 315.

### December 14, connected right column, pin (858,295)

Evidence in outputs/integration/pin858_1438. Arm snapshots refreshed in outputs/integration/arm_check_1797230342952283453, within approved ranges, all torque off. No physical movement, G2 remains unattempted. The current browser has no live motor interlock. The wrist frames do not show a complete marker for verification. No transforms activated.

The original click returned eight ambiguous fits and two depth mismatches in ten samples. The first fix still accepted two spurious side orientations. Now scripts/pin_target.py checks four edges and agreement from distinct samples on one frame inside the same face. scripts/pickup_check.py keeps the clicked and refined pixels. Final live batch final.json resolved 8/10 between −3 and +6 degrees. Two failed on depth. A later browser test rejected low edge readings. Center (860,288) produced a right 22 mm preview after a rejected recheck. See center_browser.log. These are consecutive observations, not independent picks.

scripts/web_grasp.py now distinguishes fixed and moving jaws and checks intermediate vertical path samples. Current 80 mm hover failed with 32.29° tilt, possible overlap and missing depth. A 65 mm approach in the nominal model with the complete column 30 mm closer to the robot produced 26.94° maximum modeled tilt (full65.txt). This candidate needs remeasurement and collision validation. No operating limits changed. 18 focused tests and 2 socket tests passed. Job 315 exited on socket reset during reload. Job 316 closed normally. Job 317 resumed the remaining camera session. Inspect with tsp -c 317.

## 14 December 2026, connected wall face selection

scripts/tile_face.py fits a rotated 22 × 30 mm green back using seams and checks registered depth inside it. scripts/pickup_check.py and scripts/pin_target.py supply geometry. scripts/dashboard/cameras.html requests a second observation and grip preview automatically. The default arm follows the side of the table. See HUBOT_CAMERA_RUNBOOK.md for startup and replay.

26 focused tests passed across test_tile_face, test_web_grasp, test_pickup_check, test_pin_target and test_player_debug. In recorded bundle 783608932814777, four clicks on one face resolved within three pixels of (770, 310). The neighboring face resolved separately. Seam, table and wrong layer were rejected. Chrome with recorded fixtures 783608932814777 and 783609122587133 mapped (760, 309) to (771, 310), chose right arm and 22 mm, and cleared the preview on the next seam click. Recorded delivery used test timing. No live freshness verification or physical positioning accuracy follows from this test.

No new physical attempts, successes, failures or interventions at G0 through G8. No gate advanced. No change to pose dc82e546eb00, registration or arm calibration. Live camera nodes unavailable at last check. Next restore camera connectivity and verify G0, validate transforms and localization, then resolve possible jaw overlap and incomplete depth coverage before any physical test. December 21 remains at risk.

### 14 December 16:21 Taipei, USB reconnect check

Kernel journal shows the D435i at 16:15:40 and disconnect at 16:15:51. One wrist and one controller disconnected at 16:16:18. At 16:16:23 hub 1-9.1 reported error -71. At 16:21 lsusb showed the hub without downstream devices. No video nodes or serial ports. G0 blocked before capture, no new physical trials. No motor commands. Next connect the D435i directly, then restore wrist and controller devices individually. Recheck labels since the USB paths changed.

### 14 December 16:28 Taipei, partial camera recovery

Both controller serial numbers returned (no serial access). Two wrist streams had advancing timestamps and ages 38 to 60 ms. Left video6 and right video8 are provisional labels based on the right rack view. Temporary HUBOT_LEFT_WRIST_CAMERA and HUBOT_RIGHT_WRIST_CAMERA settings now apply to both the dashboard and device inventory. No calibration edits. 11 tests passed in test_player_debug and test_pickup_check. G0 camera check 1 attempt, 0 successes, 1 failure following operator reconnection. D435i at 1-9.3.3 shares the 480 Mbps hub. Neither RGB nor depth opened successfully. Kernel journal shows UVC probe error -71 at 16:28:07 and 16:28:08. Next isolate D435i on a direct USB port. No movement.

### 14 December 16:37 Taipei, calibration pending

D435i appeared at 1-9.1 at 16:31:24 and disconnected at 16:32:31 after UVC errors. Neither lsusb nor the 90 second reconnect check found a D435i. The wrist view showed W01 and discard outlines. No new ArUco samples, camera pose or motion. scripts/check_printed_layout.py projects paper outlines onto a saved 1280 by 720 capture for visual review. Both connected and slide projections rendered using the previous 155415 capture. This does not validate the new paper placement.

### 14 December 16:50 Taipei, live printed grid and physical preflight

Read only physical checks completed. No powered motion attempts or active calibration changes. The demo remains at risk.

1. D435i port 1-9.2 (480 Mbps), RGB video8, depth video2, provisional wrists video6 and video0. One four stream check delivered advancing frames on all four feeds, ages 2 to 61 ms. The wrist labels and D435i factory serial still need confirmation. Some RGBD pairs exceeded 80 ms and were rejected. G0 remains open.
2. Four live calibration script attempts, three rejected (17 frames, unstable, 5 frames) and one saved. scripts/d435i_table_pose.py --saved-intrinsics --printed-grid isolates dark ink before refining original image corners. No acceptance limits changed. Two diagnostic batches aruco_e04l6qyg and aruco_wvmbdst8 resolved 30/30 each on replay. Candidate outputs/lack_d435i/table_20261214_164628_597887/marker_pose.json (aed51a8edf98) had 30 frames, RMS 0.680 px, XYZ (−461.0, 66.5, 375.5) mm, down 42.50°, yaw −5.16°. Preview only. Two 30 frame live checks in outputs/integration/live_marker_1797238097697145545.json and live_marker_1797238167138299408.json differed from the candidate by about 4 mm. The new estimate differs from December 13 by about 20 mm laterally, cause unverified.
3. See paper_slide.png and survey.json next to pose. Printed meld and flower placement resembles the slide template. Near corners project to (67,736) and (1323,726), outside frame. No full table verification. wall_1797238121996667883.json has six rejected upper checks. wall_1797238150767625197.json has five unique depth timestamps per probe. Median paper at (916,368) −7.96 mm, end stack around (994,372) +15.82 mm. An exploratory lower fit flagged jaw overlap. No height correction or layer change applied. G1 and G2 remain open.
4. Workspace diagnostics motion-preflight-20261214T084703Z.json and motion-preflight-20261214T084709Z.json show two register preflight passes, all torque off, temperatures 33 to 37 C. outputs/integration/arm_check_1797238065045479023 shows left in range, right shoulder lift 923 below 971, wrist flex 2783 above 2716, elbow 3040 near 3042 maximum. No motor writes, interventions or tracking lag measurements. G3 through G8 no new attempts.
5. 31 focused tests passed. Next validate tabletop reference against unobstructed distributed points, resolve right resting pose under supervision and repeat preflight, then verify bases, parking and jaw clearance before requesting any motion.

## 14 December 17:23 Taipei, integrated physical evidence

**Current milestone.** Camera and joint monitoring on the physical rig, real connected wall height validation, mock controller execution and recorded game review. No physical motion, no authorized park, no completed physical turn. No new gate is claimed. December 21 is at risk.

### Evidence and changes

1. scripts/execution_supervisor.py checks a local run permit, profile and plan digests, streamed waypoints, rates, travel, margins, heartbeat, clear workspace, verified parked peer, observation and postconditions. The SO101Adapter accepts two separately supervised clients. scripts/verify_wall_transfer.py verifies a changed source and buffer across three frames with wrist and load evidence. The browser cannot create authority. Its POST execution requests use a rotating stage token and same origin checks. A stop request latches the supervisor and requests holds on both active transports. Confirmation requires an independent check. The browser animation stop cannot hold an arm. The current server instantiates monitor mode only. No powered controller, independent human exclusion, stop circuit or trusted heartbeat provider was connected. A sensor condition cannot be replaced by a checkbox.
2. scripts/joint_feedback.py reads both joint_stream.py processes with torque off, separately from powered execution. See outputs/integration/arm_check_1797239563703575522 and supervisor_1797239581125861391. Seven historical right snapshots have the same servo calibration hash. Shoulder lift 923 to 925 and wrist 2783 recur in some resting positions. At 17:13 shoulder lift was 1064, wrist 1977, elbow 3042. scripts/park_evidence.py found zero count changes over 240 samples per arm (support_1713.json). No evidence identifies the moment of torque release. Gravity or unsupported positioning is plausible, unproven. With the 30 count planner margin the right elbow needs at most 3012. The left elbow reads 2835 versus 2811 maximum with margin, left lift 1040 versus 1045 minimum. Torque remained off, no tracking lag or powered temperatures from this run. Existing gripper profiles specify 100 versus the last supervised ceiling of 50. Nothing was relaxed.
3. D435i candidate outputs/lack_d435i/table_20261214_170338_034161/marker_pose.json (fba8b480d161), 30 samples 0.094 px RMS, XYZ (−465.0, 77.2, 371.2) mm, down 41.86°, yaw −6.58°. Printed grid, preview only. survey.json uses nominal shoulder centers at ±185 mm. Far and right edge candidates had errors up to 5.79 mm. Both near corners remain unverified. Factory depth registration d435i_factory_20261214.json. No earlier offsets activated. scripts/wrist_evidence.py saw no complete marker in 40 sampled views per wrist (wrist_1713/summary.json). No new wrist extrinsics or measured end effector errors. Marker free operation awaits verified transforms and independent stationary setup checks.
4. scripts/local_table.py fits nearby paper patches, withholds geometry on inadequate surrounding support, and preserves raw, corrected, uncertainty and sample evidence. ±4 mm and minimum 15 samples retained. printed_trial_1654 had 0 valid W01 fits in 69 pairs, median 23.13 mm among 63 one sided estimates. The confirmed separate double stack gave 9/16 face fits (27.59 mm median) with the smaller interior probe versus 2/16 before. The connected end was unsupported in 16/16 before relocation. The operator shifted the connected row once after first moving one stack. Measured W01 center (−59.13, −137.83) mm, about 47 mm inward relative to printed Y. See shift_check_1797239938466827062.json and combined_1713/repositioned.json. Final 16 samples of the shifted touching row at RGB (919,368) all met the height and uncertainty check, raw median 26.31, estimated paper −0.57, corrected median 26.84, uncertainty median 1.27 mm. All 16 flagged a neighbor. W02 probe (908,345) was 27.2 mm. No physical jaw thickness or calibrated travel was measured. A face up DR08 single was marginal, corrected 10.21, 10.61 and 10.38 mm in the three recorded samples. No independent caliper thickness yet.
5. scripts/camera_feeds.py and physical_session.py pair recent frames within 80 ms without repeating accepted frames. Kernel lists 10 fps maximum on this USB 2 link at native 848 by 480 depth. GPU 0 jobs 318 (RGB lost) and 319 (connection reset after 47 recorded detections) failed. Job 320 completed normally and released its reservation. Logs via tsp -c 320. No training. combined_1713/summary.json records 2965 accepted and 21 rejected bundles, distinct checksums for each accepted stream, maximum 79.997 ms host skew, 2631 saved scans with 16 filled slots each, median inference 8.22 ms. Only 2228 agreed on the most common complete hand. This is consistency, not labeled accuracy.
6. scripts/live_yolo.py and table_advisor.py share the recording. scripts/printed_grid.py checks ink and height against an empty paper reference. Before adding local raised surface rechecks the paper filter recovered 28 setup windows of 47 previously unusable scans (printed_replay_1797239606228809744.json). Actual DR08 at RGB (823,214) was 4p with confidence 0.855 and assigned to Right in three observations ending 803363738254851. recorded_discard_scenario.json combines the prior empty setup and later actual DR08 image with assumed Right first and confirmed draw. The decision was PASS, no legal meld. This offline scenario never changed live state. Later a flower near (719,182) was outside the discard slots. No autonomous claims or opponent turns were confirmed. scripts/collaborative_turn.py exercised reviewed sequential tasks, handoff, flip, consecutive flowers, discard, refill and conflicting human access with synthetic evidence only.
7. scripts/audit_wall_sweep.py evaluated 60 nominal variants of the measured shifted source, including opposite jaws, 22/30 mm grips, three hover heights, wall shifts, a preslid pose and thinner collision box proxies. 59 completed, one IK failure, 45 with modeled penetration, no fully passing delivery to the original buffer. W02 is struck by the positive 22 mm solution. A preslid start does not validate sliding or friction. See sweep_shifted_all.jsonl. scripts/screen_handoff.py then screened 12 buffer placements (handoff_1721.jsonl). One modeled candidate at X −30, Y −70 mm (34.5 cm from left, 24.5 cm from HuBot edge), rotated 30 mm, 45 mm hover, gave 0.05 mm worst nominal IK residual, 28.21° tilt, 3.74° jaw error. Left acquisition IK also solved. DH07 and DH08 conflict. This is an offline proposal only. Peer arm, real finger dimensions, payload retention, the start margin and physical clearance remain unsolved. No default layout changes.

### Gates for this session

Counts are for physical gate attempts, not frames or simulated turns. Diagnostics above are separate. Wrist labeling and boundary verification prevent promotion of the recording to G0. Human inputs were two tabletop rearrangements for diagnosis, no powered interventions.

| Gate | Attempts | Passed | Failed or incomplete | Interventions | Evidence |
|---|---:|---:|---:|---:|---|
| G0 streams | 3 | 0 | 3 | 0 | combined_1704, combined_1706, combined_1713 |
| G1 calibration | 1 | 0 | 1 | 0 | 170338 survey and wrist_1713 |
| G2 perception | 2 | 0 | 2 | 2 | combined_1706 and combined_1713 |
| G3 independent manipulation | 0 | 0 | 0 | 0 | No torque commands |
| G4 physical transfer | 0 | 0 | 0 | 0 | Simulation only |
| G5 physical turn | 0 | 0 | 0 | 0 | Mock only |
| G6 ten turns | 0 | 0 | 0 | 0 | Unattempted |
| G7 round | 0 | 0 | 0 | 0 | Unattempted |
| G8 recovery | 0 | 0 | 0 | 0 | Mock stops only |

119 focused tests passed, including HTTP mock execution, stale tokens, timeouts, real RGBD replays, paper verification, dual task sequencing and calibration. Chrome verified live joint feedback, stale locks, raw and corrected depth and advisor display. The final printed discard correction, 45 mm preview option and stricter range margin were tested after the diagnostic process started and need a fresh launch. Commands in HUBOT_CAMERA_RUNBOOK.md under Integrated physical review.

### Next three priorities

1. Obtain independently supported, surveyed startup, observation and parking configurations with full margins. Verify wrist identities, base poses, end effector errors and gripper dimensions.
2. Provide independent stop, exclusive human workspace access and a continuous trusted safety channel. Resolve the profile speed mismatch without raising limits. Confirm the shifted physical wall and proposed shared area are clear. Validate the full moving geometry and payload before requesting a specific go.
3. Only then run a supervised connected draw and transfer, confirm by camera and measured feedback, then progress to one collaborative turn. Do not start with another isolated pickup.

### 17:25 final live check

The 10 minute detector job has ended. Final camera monitor reloaded with the 45 mm solver, both joint feeds and arm_check_1797240270295164407. No joint changes. A fresh click at (919,368) snapped to (917,368), corrected 25.21 mm. For the right 30 mm lift preview, modeled 0.06 mm residual, 28.43° tilt, 0.2° jaw error. Flags remain possible overlap and incomplete depth coverage. No motor command. The separate recording review returned DR08, 4p, Right, unconfirmed at 803363738254851. New --grid-registration supports the empty paper check during replay. No additional inference. Final monitor folder supervisor_1797240284142356338.

### December 14, 2026. Default parking and joint range review

The operator reported a former obstacle on the right. The saved audit in outputs/integration/arm_check_1797240270295164407 shows the right elbow at its programmed maximum of 3042. The right shoulder lift has a programmed minimum of 921 and an approved minimum of 971. The earlier 925 reading fell between those values. There is no evidence identifying which joint sweeps the obstacle affected. Keep all limits unchanged. Review the right calibration sweep first. Verify both base transforms and surveyed parking poses after mounting.

scripts/execution_supervisor.py now checks a local parking reference against the calibration version, both motion profiles and fresh positions from both arms at reservation. The dashboard reports turn_start separately from authorization. The existing place stage requires a planned return to park with measured and visual verification. A missing survey or unexpected start requires supervised recovery. No blind return from an arbitrary pose. The camera monitor has no verified reference or transport. Restart required to load the dashboard changes.

48 offline tests passed across execution supervisor, HTTP, parking evidence, collaborative turn and web grasp. Dashboard JavaScript syntax passed. No new physical attempts, successes, failures or interventions. No gate change. Next steps are right range review, both arm surveys and supervised validation of the return path before connected pickup. Finger overlap and incomplete depth still require resolution.

### December 14, 2026. Right controller released for calibration

Operator calibration attempt stopped during inventory before calibration writes. Backup 20261214T094030_281252Z. Camera dashboard readers held both serial ports. Stopped the monitor and confirmed release. Right motion_preflight.py passed all six motors with torque disabled, 33 to 37 °C and no motor writes (so101_workspace/diagnostics/motion-preflight.json). No motion or gate change. Both USB controllers were still enumerated. Right calibration and subsequent checks pending.

### December 14, 17:45 Taipei. Right arm recalibration

New backup 20261214T094422_713138Z. Six register matches and read only motion preflight PASS, 33 to 36 °C, all torque off. Workspace reports calibration-verification-right-2026-12-14T094511.643563_0000.json and motion-preflight-20261214T094512Z.json. All six homing offsets changed. Right lift 836, elbow 3142 and gripper 1919 fall outside the previous profile. Lift and elbow both only four counts from new hardware limits. Left lift and elbow still lack planning margin. No approval or limits changed.

Both wrist snapshots missed the full marker. Opened read only Wrist marker capture on the provisional right feed (USB 9.3.3). Confirm identity before collecting. Audit and survey directory outputs/integration/arm_check_1797241534051710825. The wrist collector and fitter now track calibration hashes. Web grasp checks snapshot and map compatibility. 45 tests passed across web grasp, pin target and execution supervisor. No powered motion, no pickup attempt and no gate change. Next collect right views, validate a separate fitted map and gripper endpoints, then review motion profile, park and full connected pickup clearance.

### December 14. W01 after the right calibration

Read only check in outputs/integration/arm_check_1797241534051710825/w01. Eight RGBD pairs. Marker found in 8/8 overhead images with printed grid processing. Estimated camera shift under 1 mm in each coordinate. Four local reference failures. Four end face measurements 25.68 to 28.02 mm, none cleared either finger sweep. Adjacent W02 in the 22 mm approach, obstruction and missing depth for 30 mm. Clear the bottle by the left arm. Repeat torque off audit arm_check_1797241884320750115 unchanged. No motor writes, zero physical pickup attempts. No change to gates. Right wrist survey had no saved records. Added printed grid detection fallback in scripts/wrist_marker_capture.py, checked eight overhead images and a blank image, reopened the survey. Need right wrist views and identity confirmation before fitting.

### December 14, 2026. Incremental right arm commissioning

1. Right hardware register verification passed. No powered joint test or W01 pickup attempted. The physical supervisor and independent stop are still uncommissioned. G3 to G8 remain open. December 21 readiness is unproven.
2. scripts/recover_right_map.py compared backup 20261214T094145_819316Z to e105ff99110d and the two motor preflights. The installed LeRobot STS3215 definition has homing sign −1. Phase was 12 throughout. For the same physical angle the new zero is old zero plus old offset minus new offset. Deltas in counts for pan, lift, elbow, flex, roll and gripper are +33, −92, +100, +74, −15 and −200. Directions were preserved. No scaling. No active changes.
3. outputs/integration/arm_check_1797241534051710825 contains transfer.json, comparison40.json, wrist_right.jsonl, base_check40.json and fit40.log. The independently fitted fit40.yaml used 32 images and 8 held out. Camera RMS 12.41 mm, maximum 27.9 mm. This is not fingertip accuracy. Two views exceeded the simulation joint envelope. The gripper endpoints used by the fit are transferred estimates only. Neither fit nor translated poses are authorized. scripts/check_offset_views.py compares the fixed geometry to a table shift and yaw hypothesis using independent views. No new 40 view survey required. Validate the jaw against physical landmarks. The old left gripper constant was removed from RealArmModel.jaw_tips in favor of per arm calibration.
4. scripts/execution_supervisor.py accepts local commissioning requests for joint, park, cartesian, approach, descent, closure, lift and retreat. Each requires a reviewed start, separate action approval, independent stop test, continuous interlocks and a measured endpoint. Nonclosure commissioning trajectories omit jaw targets. Controller enable is a separate hardware operation. No commissioning transport was connected. 66 focused tests passed including mock dispatch and rejection paths.
5. scripts/screen_right_hover.py screened the last shifted W01 geometry in MuJoCo with the original 30 mm grip and intact stack. See intact_approaches.jsonl. Six diagnostic approaches from the historical translated hover waypoint. Zero passed the orientation and position tests together. Best sampled 45 mm approach had 0.17 mm modeled error, 37.01 degrees tilt against 30 allowed, jaw error 3.06 degrees. No modeled table, rack or stack contact on that sampled path. Peer and live environment clearance remain unverified. The depth ambiguity affects descent separately. No evidence yet justifies moving the wall or sliding W01.
6. New audit outputs/integration/arm_check_1797242561949269862. Right torque off, 33 to 36 C, shoulder lift 835, elbow 3141, gripper 1919 at startup. Left lift and elbow below planning margin. scripts/commission_monitor.py records passive feedback in support_1797242674376992827. Live readings can change after manual support. A new startup check is mandatory before power.
7. The controller check_profile rejected the previous right profile. Pan lower bound 769 is below 936 and wrist flex lower bound 842 is below 1731. Intersection of old raw limits, translated physical limits and new calibration passed the structural check in memory only. No profile edits. The legacy single joint tool uses speed 50, above the 20 count per second commissioning ceiling. The production server enable path can energize the gripper. Do not enable it for an arm only test without a verified arm only setup.
8. Next verify stable support and the revised motion profile, check the independent stop and supervised controller without travel, then request one specific bounded joint test. No automatic retry or unattended homing.

### December 14. Right startup recheck

Fresh read only evidence in outputs/integration/arm_check_1797242935103710774. Torque off, no right faults, 33 to 37 °C. Right elbow 3143, approved upper limit 3042, planning upper bound 3012, recorded calibration maximum 3146. Shoulder and gripper now inside. Longest continuous span without right startup blocks in the prior 1947 sample monitor was 0.626 s. No stable supported pose verified. Gravity alone was not established as the cause. Left shoulder and elbow still lack planning margin.

The installed controller rejected the old profile. profile_review.json records a structural check in memory with narrowed ranges, passive jaw and 20 count/s streaming. No active edits. scripts/execution_supervisor.py now recognizes explicit null grasp from a gripper disabled server, requires live gripper torque off evidence, disallows jaw commands and rejects contact stages in this mode. 54 focused tests passed. Independent stop, live supervisor, physical support and profile review remain pending. No motor commands, no physical attempts or gate changes.

### December 14. Right arm startup position within bounds

The last 60 right samples in support_1797243354548505029 were identical over 7.38 seconds. Independent serial read 40.76 seconds later matched all six positions. No fault, torque off, 33 to 37 °C. All six passed the conservative overlap screen. Saved outputs/integration/arm_check_1797243457205601147/right_start_observation.json as observation only. No claim of a surveyed park or verified support. Active profile still rejected by move_pose.check_profile. Pending explicit review of the conservative profile, left stationary clearance and independent stop commissioning. Zero powered attempts and no gate change.

### December 14, 18:21. Passive joint profile and wrist routing

Applied the approved conservative right range intersection, 20 counts/s stream cap, fast mode disabled and grasp disabled. Backup so101_workspace/configs/right/motion.json.bak-20261214T101932_775968Z. Controller profile validation and torque off preflight passed. Operator reported the arm is stable hands free and the physical disconnect is tested. Right passive joint audit has no blocks, grasp remains intentionally unavailable. The full startup check still exits 2. Left lift and elbow lack the planning margin. No live motion supervisor commissioned, no powered attempts or new gate. 68 focused tests passed.

Corrected the two wrist device paths in configs/stand_setup.json. Prior copy, preview frames and motor audit are in outputs/integration/arm_check_1797243647124174481. Three HTTP reads per camera advanced on all four feeds, age 16 to 98 ms, marker 0 detected. Camera preview uses saved joint snapshots. No motor commands or calibration changes.

### December 17. Draw, flip, discard and refill: audit, planning and software (no arm moved)

Full report: `MAHJONG_MANIPULATION_READINESS.md`.

1. Nothing has ever picked, discarded or inserted a hand tile on the real arm.
2. Planned: buffer (−64, 54), flip spot (−42, 72). Correction: a pushed tile really lands 27 to 37 mm behind (not 22), so one push from there overshoots DH01 by about 12 mm. The flip spot must be screened again.
3. Planned: two ways to take a hand tile (front and back pinch, or push over then pick flat). Insertion needs a 25 mm hand pitch (packed row leaves 0.3 mm per side).
4. New, not connected to any button: `scripts/hand_pick.py`, `scripts/hand_move.py`, `scripts/transfer_zone.py`, `src/xlerobot_mahjong/predictive_discard.py`, `src/xlerobot_mahjong/turn_cycle.py`. Tests with a fake motor server and a scripted backend pass.
5. Later the same day: new website tab "Take a tile" (`scripts/web_take.py`, `hand_move.FlatTake`). Left arm only, H05 to H17: push one tile (dry run, then real), click the two ends of the fallen face on the overhead picture, pick it up flat (dry run, then real) to DH01, 02, 07 or 08. The right arm cannot do this (push and pick ranges do not overlap). Tested on fakes and a mock page only. **The flat pick has never run on the real arm.** Restart the dashboard to see the tab.

### December 16. Air sweep of the fast hu (website button, first real run 23:25 stopped after part 1)

1. Default position of both arms saved at 23:14 from where the operator put them ("save current position of both arms ... default starting position of each turn", so the overhead camera sees the table). Left pan 1467, lift 2189, elbow 1741, wrist 1977, roll 2976. Right 2510, 1638, 2490, 2052, 2125. Read with torque off, all joints in range, arms at least 100 mm apart.
2. Hu tab, "Air sweep (left arm)" (`hu_sweep.AirSweep`, action `hu_air`): the joint movements of the fast hu with the shoulder raised 400 and the elbow 50 counts, jaws at least 95 mm above the table. It reads the right arm first (torque off) and refuses when any pose comes within 15 mm of it. With the right arm at its default position: 38 mm for the air sweep, 18 mm for the real push, so the right arm need not park.
3. It runs at the streaming limits in motion.json. Over the row: 117 s at 100 counts/s and 100 counts/s² (today), 70 s at 150 and 300, 50 s at 200 and 600.
4. Afterwards `hu_sweep_log.follow` reads the motor server's log: largest lag against the stop limit, how high the tips would have run in a real push, and how far past each tile face the finger would have got (a tile topples at about 12 mm).
5. It unlocks nothing. The real fast push has no button yet.
6. The acceleration slider now also sets the trajectory acceleration (register x 100, at most teleoperation's).
7. Tests: `tests/test_hu_sweep.py` (8), including the motor server's own trajectory validator at both speeds.

First real air sweep (23:25, `grasp_runs/20261216-232527-hu-air-left`, 100 counts/s, 100 counts/s²):

1. Part 1 of 3 (H17 to H12) ran. The motor server refused part 2 before it moved (shoulder_lift 107 counts/s² against 100). Cause: `_from_here` ended its fade a part step early. Fixed, tested with 82 start offsets.
2. Part 1: largest lag 51 % of the stop limit, at most 39 °C. The real path is the planned one shifted about 7 mm away from the row. About 5 mm is a steady offset (elbow 13 counts, the same at both ends of a stroke), about 2 mm is lag. Pushes would have ended 12 to 13 mm past the face (planned 20, toppling needs about 12). Replayed in the simulator, only H13 and H17 fell. With the row 2 mm closer all five fell, with it 2 mm further none did.
3. A lag model fitted to part 1 gives the measured strokes within 2 mm. It suggests the trim alone restores about 17 mm at 100/100, but only 14 mm at 150/300 and 12 mm at 200/600, so those speeds also need a longer stroke or a pause at each push end. These are extrapolations from one run at one speed.
4. Between planning and torque on (8 s, torque off) the left arm went from lift 2189, elbow 1741 (the default position saved at 23:14, jaws 290 mm up) to lift 1645, elbow 2822 (jaws 41 mm up). Base and wrist did not change. A bottle had held the arm up and the operator took it away (confirmed), so it sank. `AirSweep` now compares the pose at torque on with the planned one (25 counts), releases and stops. The other runs (`default_pose`, `hu_push`, `grasp_tile`) do not have this check.
5. The move to the default position at 23:29 was refused from that low pose (38 mm on the way, needs 40, with 1 mm allowed). No torque was applied.

Second real air sweep (December 17, 00:00, `grasp_runs/20261216-235937-hu-air-left`, same limits, started from the held default position):

1. Parts 1 and 2 (H17 to H05) ran, 51 % of the stop limit at most, 41 °C at most. Before part 3 the lift rested 34 counts under its goal (arm stretched out at H05), my check allows 25, so the run stopped and held. The operator pressed return.
2. Fixed: every part now ends with the motor server's own settle, which corrects the goal until the arm is there. Tested with the same sag.
3. Pushes would have ended 12 to 17 mm past the face (planned 20), at 13 to 25 mm height (goal 25), up to 17 mm sideways of the moving goal. The mean elbow offset grew from 11 counts at H17 to 36 at H06. The real push needs this corrected first.

Third real air sweep (December 17, 00:08, `grasp_runs/20261217-000809-hu-air-left`, same limits): all 3 parts done, 64 % of the stop limit at most (wrist_flex).

1. A moving joint sits a steady few counts off its goal and trails it (first order, 0.2 to 0.5 s). With the trailing removed, the offset per tile repeats between the 00:00 and 00:08 runs within 1 count (wrist_flex 3). Elbow 12 to 15, at H04 to H01 20 to 23. Lift 2 at H17, 14 at H05. This model predicts the measured path within 2 mm.
2. The motor server's own logs of the slow pushes of December 16 show offsets of the same size at push height (elbow 2 to 24, lift -1 to 34, depending on the direction of the last movement). The small errors seen in those runs were what its settle correction left over.
3. `configs/hu_sweep_sag.json` holds the offset per tile (written by `python -m scripts.hu_sweep_log RUN --save`, only used with the same calibration). `hu_sweep.trimmed` takes it off every goal. The stroke is now 24 mm past the face (was 20), and starts 10 mm in front of it (was 7).
4. Simulator with the modelled real motion at 100 counts/s: without the correction 1 of 17 before a stop, with it 17 of 17, also with the row 3 or 5 mm closer or further. Along the row it is tight: 2 mm one way and 3 mm both ways hit a neighbour. Also failing: only 40 % of the sag really there (H10 hit), and lag 1.4 times as long (H02 hit). At 150 and 300 the sweep hit H02 in 2 of 3 cases, at 200 and 600 1 of 3 was clean. So a camera look at the row is needed first, and faster limits need their own air sweep.
5. Not confirmed on the real arm yet: the next air sweep runs with the correction.

Fourth real air sweep (December 17, 00:24, `grasp_runs/20261217-002416-hu-air-left`, same limits, first with the sag correction):

1. Every push reached 21 to 23 mm past the face (12 to 17 before). Height 18 to 33 mm over the whole sweep, 18 to 31 mm while past a face (goal 25), so the report still says not ok. Largest lag 66 % of the stop limit (wrist_flex). Elbow 49 °C.
2. The measured joints replayed at push height in the simulator: 17 of 17 face up, also with the row 2 mm off either way along it. Row 3 mm closer: stopped at H03 (14 of 17). 3 mm further: stopped at H06 (11 of 17). The 00:08 motion replayed the same way stopped at H16 with 1 of 17.
3. At the same limits the base and the elbow trailed their goals less than half as much as at 00:08 (base 6 against 25 counts, elbow 13 against 28, at 80 to 120 counts/s), the lift slightly more. The cause is not known (limits and servo gains unchanged). So the lag is not the same in every run.
4. Next speed step, proposed, for the air sweep only: servo cap 250, acceleration 3, streaming 150, streaming acceleration 300. The cap is not 180 as first planned: on November 25 a cap of 180 held the joints at about 117 counts/s.

### December 16. The default position is held by the motors (left arm held for real since 23:58)

Operator: "putting a bottle under it is not ideal. the torque should be on and put into that default position".

1. "Go to default position" ends with torque on. The run gives its motor server connection to `default_hold.Hold`, and the next pick, air sweep or default move on that arm takes the same connection over, so torque never drops in between. A run that ends at the default position holds it again.
2. A hold ends with a move to a folded pose where the arm lay still with torque off today (left 1306, 1040, 2830, 2374, 2976 and right 2019, 888, 3139, 2049, 2131), then torque goes off. This happens with the "Fold and torque off" button, at 50 °C, 2 minutes after the website page was closed (`default_hold.AWAY_S`), and when the website stops. While the page is open there is no time limit (operator, 23:56: "yes, remove the 2 minute limit while the page is open"). The 2 minute limit inside a run is unchanged.
3. Both arms can be held, and a held arm does not block the other one. Flip, hu reveal and base parking need the arm folded first and say so. Saving a default position also needs torque off.
4. "Release torque" after a stop still lets go at once. Without power, USB or the website process the arm sinks.
5. From the low pose the arm sank to (jaws 41 mm) the default move at 23:39 and the air sweep at 23:40 were refused before torque (38 mm on the way). `default_pose.route` now also tries the folded pose first: the jaws only rise on that way, the limits are unchanged.
6. Tests: `tests/test_default_hold.py` (9, fake motor server), including the checked straight way between the fold and the default position for both arms.
7. December 17, 00:06: the fold when the dashboard closes failed on the real arm. Ctrl+C in the terminal also reached the motor server, which cut torque at once, and the left arm dropped from its default position (jaws read 210 mm below table height). Fixed in `grasp_tile.ArmClient`: the motor server runs in its own session. Tested with a real SIGINT to the whole process group, not yet on the arm.
8. "Both arms to saved position" (top of the panel and Default position tab): left, then right, each with its own countdown. The second arm only starts when the first got there. Tested in a browser with a fake arm.
9. December 17: saving a speed was refused because the website counted its own two position readers (`joint_stream.py`, torque off) as running arms. `motion_profiles.arm_busy` now ignores only those two. A held arm, a run, a motor server or any other reader still blocks the save. Tested with fake processes, not yet in the website.

### December 16. Fast hu sweep, simulation only (not connected to the website or the real arm)

Operator: "if possible under 1 minute, we already know our hand position just push it all as long as all of them drop. we can also allow the left and right arm to be pushing tiles together just dont let them collide".

1. `scripts/hu_sweep.py`: the left arm pushes H17 to H01 in one zigzag trajectory at 25 mm, right arm parked. No stop, picture or temperature read per tile. Stroke 7 mm before to 20 mm past the face, aimed 2.5 mm away from the standing tiles.
2. Motion time (row 22.3 mm apart), until the last tile is down / back at rest: 100 counts/s and 100 counts/s² (today's limits) 135 / 161 s, 200 and 300: 75 / 89 s, 200 and 600: 59 / 71 s. Torque on and the first camera look are extra. The stop and go version took 704 s for 10 tiles.
3. Two arms together give no gain: 55 s against 54 s for the left alone (shorter first stroke version). The left has to cover both ends of the row, and the camera mounts come to 0 mm in the tested split (right H10 to H07, left H17 to H11).
4. `demos/hu_sweep_sim.py` (7 s per run, CPU only): 40 of 45 cases laid all 17 tiles face up, 22 of 24 random ones (base error up to 3 mm each way, pitch 22.3, tiles 2 mm out of place, sag). The parameters were chosen on 21 of these cases. Fails at 6 mm error in three of four directions: the row must be measured with one look first. Two random cases stopped when the moving jaw touched the side of H15 and H02.
5. Limits of the simulation: tiles are kinematic (no slide or bounce), the sag is a fixed offset, and lag at speed is not simulated.
6. Before a real run: a camera look at the row, trim for the sag, an air sweep first, a website button, and two operator decisions (no contact check during the pushes, because the motor server only allows it at 20 counts/s at the end of a trajectory, and the limits 200 counts/s, 600 counts/s², which also need servo speed 300 and acceleration register 6 or more). streaming.max_accel is not in the speed sliders yet.
7. `jobs/connected_hu_batch.sh` runs several camera simulations inside one GPU reservation. Not run yet: the queue wrappers refuse to submit while the queue has 8 slots (they expect 2).
8. Tests: `tests/test_hu_sweep.py` (3).

### December 16. Motion profile editor, phase 2 (approval and activation)

Operator decision (2026-12-16, "yes do it that way"): the operator types an approval for one version of one arm in the tab, activation backs up motion.json, writes only that profile's values, appends the operator's words to `reviewed_by`, and is refused while any arm process runs.

1. "Approve this version" records the typed words (3 to 300 characters) on that version for that arm. It changes nothing on the arm.
2. "Activate on the arm" is refused unless all of these hold:
   1. The version is approved for that arm.
   2. The motor server's own checks pass, and no value is above the envelope. The envelope is, per value, the higher of the original (baseline at 21:51) and the arm's motion.json now. So going back up to the original needs no commissioning, a limit the operator raised in the file later counts (right streaming 20 to 100 at 22:06), and going above both needs a commissioning procedure that is not built.
   3. The arm's motor calibration file is the same as when the version was saved.
   4. No dashboard run is active or holding torque, no arm is being read, and no arm process (the web_motion BUSY list, including arm_server) is running.
3. Activation then:
   1. Copies the file to `motion.json.bak-<time>-profile` (never overwritten).
   2. Writes only the changed editable values, keeping key order and the 2 space format.
   3. Appends " | <date> operator approved in the dashboard motion profile editor: '<words>' ... Activated profile '<name>' v<N>: <path> old -> new ... Backup <file>." to `reviewed_by`.
   4. Checks the written file with the motor server's checks, and confirms that nothing other than those values and `reviewed_by` changed. On any problem it writes the original bytes back.
   5. Records the activation (words, changes, backup, new hash) in the store's history, shown in the tab.
4. The next run reads the new file. Remembered wrist corrections are keyed by the motion.json hash, so the first run after an activation measures them again.
5. To go back to the original, make a profile with "New from original", approve it and activate it.
6. Open question for the operator: the dry run unlocks (`dry_run_ok`, `hu_dry_ok` in state.json) are tied only to the camera survey, not to motion.json. A dry run done before an activation still unlocks the real run at the new speeds.
7. Simple mode (after "it still too complicated"): a "Speeds" card at the top of the tab. Edit, change numbers, Save. Save lists the changes per arm, asks the operator to type yes, then applies only the changed values on top of the arm's motion.json now (kept as a version of the profile "Website speed edits", with the same checks, backup and reviewed_by entry). Nothing is saved while an arm is busy. The profile tools moved into an "Advanced" fold.
8. 22:25, real file: the operator activated profile "V1" (made with "New from original") on the right arm with 'yes approval'. It set right streaming.max_speed_raw_per_s 100 -> 20, undoing the 22:06 change. Backup configs/right/motion.json.bak-20261216-222558-profile. Asked the operator whether this was intended.
9. Operator, later the same evening: "remove the maximum limits". The editor's own maximum (highest value approved before) no longer blocks anything. A value above it is marked "not tested yet" on the page, in the Save confirmation and in the checks. Only the motor server's own limits still refuse: motor speed cap 1..360 counts/s, travel x 1.5 <= motor cap, streaming x 1.2 <= motor cap, gripper 1..150, acceleration register 1..254 (0 would mean no limit). Each Save still needs the typed yes, a backup and the reviewed_by entry, and only while both arms are still.
10. Speed sliders (operator: "group them into a few and use amplifier ... a bar that i can drag"). Three sliders per arm (or both), x1 = the speeds of 2026-12-16: "Moves in the air" x0.5 to x2.4 (travel 100, motor cap kept at 1.5 x travel, streaming 100, capped by the teleoperation speed), "Acceleration" register 1 to 254 in steps (1 = 100 counts/s², LeRobot's default is 254), "Careful moves" x0.5 to x3 (lowering 20, gripper 100 capped at 150). Save goes through the same checks, typed yes, backup and reviewed_by. The page shows a rough estimate for the 21:20 hu push.
11. Where the 704 s of that hu push went: 57 careful moves (median 42 counts) 284 s, 58 moves in the air (median 64 counts) 267 s, 127 temperature reads 50 s, everything else (settling with sag corrections, cameras, planning) the rest. The sliders only change the motion part (272 s by the estimate model). Estimates: acceleration 3 alone gives about 667 s, careful x2 plus acceleration 3 about 577 s, everything at the top about 515 s. The other 432 s need code changes (fewer temperature reads, settling, planning during motion).
12. Still not built: recording simulation or physical test results, commissioning above the original values, per phase speeds, the 3D twin view.
13. Tests: `tests/test_motion_profiles.py` (21). The activation tests run on a linked copy of the workspace and check that the real files keep their hashes.

### December 16. Motion profile editor, phase 1 (read only and offline)

1. Dashboard tab "Motion profiles" (`scripts/motion_profiles.py`, `scripts/motion_benchmark.py`, routes `profiles` and `profiles/bench` in `play_table.py`). It shows every speed and limit of both arms from motion.json in counts and degrees, says which requested settings the controller does not have (deceleration uses the acceleration register, alignment uses the travel speed, pushing uses the descending speed, whole arm moves are interpolated at a fixed 10 Hz), and keeps profiles with every version in `outputs/integration/web_motion/motion_profiles/`.
2. Drafts are checked with the motor server's own checks (`move_pose.check_profile`, `stream_motion.check_streaming`, `arm_server.check_grasp`) and against the validated envelope (each arm's approved file). The baseline (both files at 21:51, left 47b84adc92510a75, right 5796c4cfcc441cdd) is kept byte for byte and never written again.
3. Phase 1 wrote nothing into motion.json. Approval and activation came in phase 2 (above).
4. Benchmark from the 273 existing run logs. Finding: in the 21:20 hu push the travel moves ran at a median of 23 counts/s against the 100 counts/s limit. The motors' Acceleration register is 1 (100 counts/s², the lowest step), and a smoothstep move only reaches its planned average when it lasts at least 6 x average / acceleration (6 s at 100 counts/s).
5. Tests: `tests/test_motion_profiles.py` (10).

### December 16. Hu reveal with parking, all 17 slots (replaces the December 15 plan below)

Simulation only. No arm was moved. Points 2, 3, 5 and 7 of the December 15 section are out of date.

1. The hand is H01 to H17. The arms take turns: the right arm turns its folded base away (pan 966), the left arm pushes, it parks (pan 1300), the right arm pushes, both return to rest. Only the base turns while parking.
2. Plan with the calibrated joint maps: left H05, H04, H03, H02, H01, H06, then H17 down to H13. Right H07 up to H12. Nothing by hand. Planning takes about 95 s. H01 is marginal (fingers lean 48 degrees, the limit is 50).
3. Clearance to the other arm uses an exact convex hull distance (`hull_gap`). MuJoCo 3.3.7 `mj_geomDistance` gave false small distances and stopped the v6 runs.
4. Placement (`plan_slot`) uses the true gripper cross section at five poses of the push. No finger may run along the side of the pushed tile, the push lands within 6 mm of the middle of the face, and the gripper stays clear of standing tiles and above lying ones. This fixed the v8 and v9 stops at H02 and H03.
5. Simulator change in `connected_sim.resolve_pushes`: a contact pointing straight up or down no longer hides a push on the face (v10 stop at H04). A contact on the narrow side still blocks the tipping. Both cases are tests.
6. Results v11 (jobs 468 to 478, `outputs/connected_sim/hu/*_v11*`): 11 of 11 runs finished without a stop or a wrong contact. 9 runs turned all 17 tiles. Left base 8 mm off toward +y: H01 skipped and announced. Right base 8 mm off toward -x with left base 8 mm off toward +x: H02 and H01 skipped and announced.
7. YOLO version 3 read every revealed face it could see. H17 is hidden from the overhead camera by the resting left arm in 10 of 11 runs.
8. Not covered by the simulation: tile weight, friction and bounce, and the real tip height. No physical hu run yet.
9. First real left hu dry run (19:17, `grasp_runs/20261216-191711-hu-left-dry`) never reached torque. Planning inside the dashboard ran about 15 times slower than alone (cameras and YOLO share the Python process), and the dashboard was restarted after two minutes. Push plans now run in `scripts/hu_plan_worker.py`, which refuses to start when its arm model differs. A dry run assumes its earlier slots down, and `go_above` takes a checked detour when the straight path passes too near the other arm (H02 to H01). Simulation: `*_v12*` to `*_v14*`.
10. First real left hu dry run that moved (20:09, `grasp_runs/20261216-200948-hu-left-dry`): all 11 slots, no stop, 40 °C at most. The real tiles stand pushed together (22.3 mm apart, the print is 23), so the row drifts: H01 to H08 within 1 mm of their slots, H12 to H16 6 to 9 mm toward lower numbers, and H17 was empty (16 tiles). The 33 s wait above H01 came from the registration masks: the lens formula put the far end of the row at millions of pixels, drawing the mask took 33 s and covered the whole picture. Fixed in `hu_push.image_points` (points beyond the lens' useful angle are drawn at its edge, 0.2 s).
11. First real left hu push (20:14, `grasp_runs/20261216-201448-hu-left`): H05 stopped itself at push step 2 of 3 ("planned path too close to the table, jaw tip 15 mm"). The arm sagged: goal 20 mm, measured 17 then 15 mm. Lift and elbow stop 5 to 9 counts past their goals against gravity, the base 3 to 5 counts short of each turn (1.5 to 2 mm sideways). The tile was tipping as planned (top moved about 10 mm) when the stop came. Nothing else was touched.
12. Changes after these runs (no arm moved): push height 25 mm (was 20, user: "a bit higher"). A finger only counts as pushing when it reaches below 27 mm (at 25 mm one H02 plan would have slid over the top). `HuPush.move_trimmed` adds a learned trim (at most 20 counts, gain 0.7) to lift, elbow and wrist flex, and leads the base 3 counts in its turn direction. Goals stay inside the reviewed ranges less the 30 count margin, and no limit in motion.json changed. A step may start up to 6 mm under its plan (the sag before the trim is learned), never lower than where it is.
13. `scripts/hand_row.py` measures the standing tiles in every wrist picture (green and white top bands, dark lines between tiles, row ends). Each push goes to the measured tile, the room to the neighbours uses their measured places, and an empty slot is skipped and announced. Above H01 the printed layout now lined up 11 mm wrong (margin 0.35). The tile edges in the same picture caught it, so the correction along the row comes from the tiles measured earlier. On today's 11 real pictures, H01 to H05 agree within about 1 mm. Tests use four of those pictures (`tests/data/hu_row_20261216`).
14. Simulator: `connected_sim.SAG_RAW` (lift +7, elbow +6, wrist flex +5 counts, base 4 counts short), `demos/connected_hu.py --sag --packed 22.3 --missing H17`.
15. Results v15 (jobs 497 to 507, `outputs/connected_sim/hu/*_v15*`), push at 25 mm: nominal 17 of 17 face up, YOLO read 16 of 16 visible faces. With sag, tiles 22.3 mm apart and H17 missing (`real_v15c`): 16 of 16 face up, H17 announced as empty, no stop, no other tile moved, jaw tips at 24.7 to 25.2 mm in every low step (the trim works). Dry run of the same (`realdry_v15c`) complete. Jitter 3 mm and 4 degrees with sag (`jit_v15c`): 17 of 17. Right base 11 mm off with packed rows and sag (`rx_v15c`): 17 of 17 (YOLO misread H17 as 3m, truth 2m). Both bases 8 mm off (`both8_v15`): H01 and H02 skipped and announced as in v14, the rest face up. The first sag model also lowered the folded rest pose, which failed the final unpark check (98 of 100 mm) in the v15 and v15b runs. The simulated sag now applies only below 80 mm. The real left arm rests folded at 152 mm (both runs today), so this check has about 50 mm to spare there. No real park or unpark has run yet.
16. Real left hu with the new code: dry run 21:15 (`grasp_runs/20261216-211553-hu-left-dry`) complete, H17 seen empty. Push 21:20 (`grasp_runs/20261216-212029-hu-left`): all 10 tiles pushed, H17 announced as empty, no stop. The jaw tips stayed at 23 to 27 mm in every low step (plan 25, the first push sagged to 15), so the trim works on the real arm. The run took 704 s: travel moves 242 s and contact checked moves 284 s (both at the approved speeds), 127 temperature reads 50 s, push plans 59 s.
17. Website bug found after that run: the tiles a hu run laid down were only recorded when the next hu run started, so "left arm to default" made the website forget them and every right arm step stayed greyed out. Now any new run records them first, and they are kept in `outputs/integration/web_motion/hu_progress.json` (same survey and plan, 3 hours), so a dashboard restart keeps them too.

### December 15. Two arm hu reveal, simulation first

The hu reveal (both arms push the standing hand face up, one arm at a time, left first) runs the real code in the connected wall simulator. No arm was moved.

1. `scripts/hu_push.py` holds the real code. `plan_report` checks which slots each arm can push (also with the arm base 8 mm off), splits the hand and names every slot neither arm can push, with the reason, for the operator. `HuPush` is a `grasp_tile.Grasp` subclass, so the arm server, the stop, the 2 minute hold and 55 °C rules are unchanged. Per slot: jaws closed, 60 mm above the slot, wrist camera lines up the printed layout (`place_check`, standing and laid down tiles masked), correct, lower beside the face to 20 mm and push 18 mm past it in contact checked 15 mm steps. A slot that cannot be planned before lowering is skipped with an OPERATOR message. A planning failure after lowering starts is a stop.
2. Jaw footprint. The planner measures the closed jaws from the arm model's collision shapes over the whole low part of the push (the wrist tilts as the tip moves, which swings the jaws up to 1.4 mm sideways). It picks a wrist roll (25 samples) that keeps the footprint at most 23 mm wide, centres it and leans it toward the free neighbour (`push_order`).
3. Other arm clearance (`OtherArm`). Every push pose and every hu move must stay 15 mm from the other arm at its rest pose (two arm MuJoCo model, the simulator's collision shapes). This found a real problem: at H03 to H05 the left camera mount reaches into the resting right shoulder for the rolls the planner liked. Two bugs had hidden it. The simulator ignored the other arm's base and shoulder (now counted for arm to arm contact), and `mj_geomDistance` returns 0.0 for two boxes far apart (boxes are now convex meshes in the clearance model).
4. First registration. The tile masks must sit where the tiles really are, which is what is being measured. `first_registration` tries the best two corrections, each with its own masks, and accepts the single self consistent one (margin at least 0.1 mm). Before this the right arm, 11 mm off, failed its first registration (margin 0.15 to 0.19 against the zero shift).
5. Plan on this table with the 15 mm clearance: left H17 to H12 and H07 to H05 (9), right H08 to H11 (4), H03 and H04 for the operator (left would come within 12 mm of the right shoulder, the right arm cannot fit its jaws there). H05, H06, H16 and H17 are marginal (fail at 8 mm base error).
6. YOLO: the check uses `hubot_with_real3.pt` (version 3, as the live dashboard does). On the earlier plan, 14 of 15 faces were read correctly in both the nominal and the right arm 11 mm runs. The miss is H17, hidden from the overhead camera by the resting left arm. Version 3 made 15 detections on the table against 81 for version 2 (fewer boxes on printed labels and face down tiles).
7. Earlier results (before the clearance check) such as 15/15 nominal are not valid for H03 to H05: the left camera mount met the right shoulder there unseen. The simulation batch on the current code is queued (jobs 361 to 368, `outputs/connected_sim/hu/*_v6*`).
8. Hand jitter in `demos/connected_hu.py` now keeps tiles from overlapping (3 mm random offsets had put neighbours up to 4 mm inside each other).
9. Website: `play_table --web-motion` Hu reveal block (Plan, Go hu dry run, Go hu push), with a hu push locked per arm until its dry run on this survey is confirmed. The website job checks clearance to the other arm at its nominal rest pose. The real arm rests wherever torque was released, so the operator must fold it to rest first.
10. Tests: `tests/test_hu_push.py` (23). Simplifications: kinematic tiles (no bounce or slide), MJCF collision shapes, nominal rest pose of the other arm.

## Fast hu pushes (2026-12-17 afternoon, first real run 17:17, corrected since)

1. Why: the first real hu with both arms (14:54, 16 of 16 tiles) took 605.8 s, about 50 s per tile, almost all of it in six contact checked
   stop and go moves at 20 counts/s. Operator: "yes build fast push", no contact check during the push itself.
2. `scripts/hu_fast.py` (FastPush): per tile one travel, one camera look, one lowering and one push with rise, at the saved 200/600 streaming
   limits. No limit was changed. The last 10 mm of the lowering keeps the server's contact check. STOP and the tracking stop stay active.
3. The goals carry the sag measured at the end of each lowering (at most 16 counts). The stroke ends with a full stop. After each push the log
   gives the real stroke (`fast_stroke`), and a short or high one is told to the operator.
4. Both arms start together (the right no longer waits for H17). Tile plans are kept in `outputs/hu_slot_plans` (13 to 16 s saved per repeat run).
   Trajectories are computed in the planning process (about 0.5 s per tile).
5. If a trajectory is refused before it moves, the old slow steps are used (`fast_off` in the log). `HUBOT_SLOW_HU=1` at the dashboard start
   brings the slow hu back.
6. Simulator (jobs 573 and 575, following and sag like the real arms): 8 complete runs, 17 of 17 each, 106.7 to 108.4 s against 361 s before,
   smallest gap between the arms 84 mm, no slow steps used. Two runs with a fault on the right arm: both arms stopped.
   The simulator's tiles are kinematic: no bounce, no sliding.
7. Real logs at 200 counts/s used at most 49 % of the tracking stop limit on the two arm runs (the simulator predicts up to 95 %).
8. Tests: `tests/test_hu_fast.py` (the motor server's own validator accepts the trajectories), 227 passed in total. Not yet run on the real arms.
9. Changed after a review (job 576, 5 more complete runs, 17 of 17, 106.9 to 108.5 s): the sag is read only when the arm stands still after the
   lowering, and a push whose jaw tips go under 18 mm is told to the operator. The real push height is the one thing the simulator can not
   show: check `fast_stroke` in both arms' events.json after the first real run. Simulated times leave out the camera look and planning,
   about 1 s per tile.
10. First real fast run 17:17 (20261217-171706-hu-both): 15 tiles pushed in about 2 min 15 s (about 11 s per tile), H17 was empty, H07 left
   standing. Left jaws 14 to 15 mm past the tile face at 23 to 25 mm height. Right only 9 to 10 mm past, at 20 to 22 mm (lowest 18.4): its elbow
   trails 47 to 61 counts in the push, the left about 30. A tile tips at about 10 mm. (The numbers first noted by fast_stroke counted the rise too.)
11. The run then stopped itself: the right arm's way home was refused (wrist_roll 1686, 2 counts inside the 30 count margin), it asked r/h and the
   left arm waited 120 s for it. Both arms were brought home by the operator.
12. Fix (17:32): the push goals run ahead of each arm's measured lag, friction and sag (`configs/hu_fast_lag.json`, fitted to that run to 1 to 4
   counts rms). The push is sent only if the predicted real stroke is at least 15 mm past the face and 22 to 28.5 mm high, otherwise the slow steps.
   Predicted for all tiles: 17 to 18 mm past, 25 mm high, also right for the first tile of a run. About 1.2 s more per tile. No limit changed.
13. Fix: the way home keeps the wrist roll inside the range, an arm that holds and asks r/h stops the other at once, and h works for both
   arms after a stop.
14. Simulator with the real lag (job 581): x1, x1.3 and x0.7 of the measured lag, 17 of 17 each, 121.5 to 124.3 s, smallest gap 86 mm, no slow
   steps. One fault case: both arms stopped. Cases 1 and 2 of that job started before the last edit: their right arm used the slow steps (17 of 17,
   257 s), because the build up was too fast without a known sag. Fixed (longer build up): the four cases that started after the
   edit used no slow steps, also on the right arm's first tile. Cases 1 and 2 are queued again (job 583, waiting for a GPU), not yet confirmed. 248
   tests passed. The simulated arm follows the same lag model the planner uses, so only the next real run can confirm the model.
15. Pictures of the real run: all 15 pushed tiles ended face up (H06 partly hidden behind the standing H07).
16. Second real fast run 17:46 (20261217-174601-hu-both): 17 of 17 pushed in 172 s, no stop. Strokes 15.9 to 18.2 mm past the face
   (predicted 17.4 to 18.3), right 23.8 to 25.7 mm high. The left came lower toward the middle (22 mm at H11, 20.2 at H07, predicted 25): to
   check. The right was done after 96 s and stood idle for 76 s.
17. Operator: "left arm starts from center and the right arm starts from the most right". `dual_hu_plan.same_way_plan`: right H01 to H09,
   left H10 up to H17 (the split with the shortest expected run, each slot well in reach). RightGate: the right never pushes within 5 slots
   of a tile the left still has to do, the left never waits. Tiles one arm pushed count as lying for the other. The old plan is the fallback.
   Both arms also go straight between rest and the row when that path stays 50 mm up and clear of the other arm (the left went over the
   middle, 12.6 s instead of 4.6 s, and waited 16 s for the right there in the simulator).
18. Simulator job 586 (real lag x0.7 to x1.3, shifted and squeezed rows): 17 of 17 each, 101.5 to 104.4 s (was 121.5 to 124.3), smallest
   gap 83 mm, no waits, no slow steps. Fault case: both stopped. 268 tests passed. Real run owed. Needs a dashboard restart (the hu plan is
   worked out again, about 2.5 minutes).
19. Real run 19:41 with the same way plan (20261217-194151-hu-both, left H10 up to H17, right H01 up to H09). Outcome per tile from the
   wrist and overhead pictures: right H01 to H08 face up, H09 not pushed (stop, below). Left H10 and H13 face up. H11 slid back still
   standing, and the same push knocked H12 face up (turned), so the wrist camera rightly saw H12 empty and skipped it. H14 to H17 slid back
   standing or ended leaning on the tile before. Heights at the face: left 21.8 to 24.4 mm, right 22.8 to 25.3 (predicted 25, lower toward
   the middle as at 17:46). Strokes 15.9 to 18.1 mm past the face.
20. Why: height does not explain it (at 17:46 the left pushed as low as 20.2 mm and all 11 lay flat, today's failed H14 to H17 were 23.7
   to 24.4). The order does. During every push the jaw tips drift 1 to 4 mm sideways toward the arm's own base (left toward H17, right toward
   H01, measured from the joint logs of both runs, the shoulder pan trails). Working toward its base, the arm presses each tile into the
   standing neighbour, so it slides instead of tipping. Working away from its base, the drift goes toward the tiles already down. The left
   from H17 down (17:46) and the right from H01 up (both runs) always worked away from their bases. The fingers lean only 2.5 to 5 deg from
   vertical, and the finger meets the tile within 4 mm of its middle in both runs.
   Second candidate, not ruled out: the row line up. The failed left tiles were placed by a guess (H11, H16, H17) or with the tiles 4 and
   7 mm away from the printed layout (H14, H15). The two that flipped were lined up by edge or tile with no disagreement. At 17:46 every
   left tile was lined up on tiles. A 4 to 7 mm miss along the row puts the finger near the tile's edge, so it twists and slides. The
   order decides which tiles the wrist camera sees, so both causes go with the order. What is certain: the order of 17:46 worked.
21. Right H08 and H09: the fast push was refused because the wrist settled at 1686, 2 counts under the plan roll at the range edge (1688),
   and the slow steps were used. H08 worked (41 s). H09 stopped while lowering with a contact reading at 62 mm (lag of 22 and 28 counts at
   full stretch, nothing under the jaws): a false contact of the slow steps. The arm held and asked for r or h.
22. Fixes: `dual_hu_plan.SAME_WAY = False` (both arms again from their own end toward the middle, the 17:46 plan), and `hu_fast.line` starts
   from the measured roll clamped into the range (offline replay of H08 and H09 with the wrist at 1686: refused before, planned now).
   Tests: 138 passed (hu_fast, web_dual_hu, hu_push, web_turn). Each arm still has to stay 5 slots from the other, so with arms that
   converge the middle tiles are pushed one arm at a time and the run takes about as long as at 17:46 (172 s).
   Simulator job 590 (same cases as job 586): orders again left H17 down to H07 and right H01 up to H06, 17 of 17 in all five complete
   cases, 119.0 to 121.3 s, smallest gap between the arms 64 to 70 mm, no slow steps, no waits. Fault case: both stopped. The
   simulator's tiles do not slide, so it checks the order and the timing, not the flips.
23. Real run 20:41 (20261217-204114-hu-both), order of 17:46 again. All 10 pushed tiles lie flat and face up (left H16 to H12, right H01 to H05,
   wrist and overhead pictures). H17 was empty. Strokes 14.3 to 17.1 mm past the face, heights 23.0 to 24.7 mm. Stopped by the software after 95 s,
   before the push of H06.
24. Why it stopped: the coordinator held its lock while it compared the right's H06 push with the left's H12 push (2.25 s when replayed alone, about
   8 s in the dashboard). The page's status waited for that lock, the watchdog took the browser for lost and stopped both arms. A pressed STOP would
   have waited for the same lock before it reached the motors.
25. Fix: the path check runs without the lock (judged again when the other arm reserved or finished something meanwhile), `first_below` builds each
   pose's shapes once (0.10 s, same answers on 1500 random pose pairs), STOP goes to the motors before the coordinator, and the page status takes no
   lock. Distances, speeds and the 2 s heartbeat unchanged. 215 tests passed. Simulator job 596: 17 of 17 in five cases (119.0 to 121.3 s), fault case
   stopped both. The simulator keeps the lock, so the lock change itself is covered by unit tests only. Real run owed.
26. Correction to item 20 (19:41 failures): the sideways drift does not explain them. The largest drift was at 17:46 on H07 to H09, which flipped, and
   the failed H15 to H17 had the smallest. What did differ: the left arm pushed with its fixed finger at 19:41 (2 of 7 pushed tiles flat) and with its
   moving finger at 17:46 and 20:41 (16 of 16 flat). The right arm pushes with its fixed finger and that works, so why the left's does not is open.
   Guessed line ups (H11, H16, H17) are a second candidate. Order and finger changed together, so this is a correlation, not a proof.
   Offline check with the 19:41 surroundings: going up from the center, the moving finger fits only at H16 and H17. At H10 to H15 only the fixed
   finger fits, because the other finger would stand in the tiles still standing.
27. Correction to items 16 and 20: at 17:46 all 17 tiles were pushed but 16 lay flat. The right's H04 was left standing, turned (end_overhead and
   H06_pushed_wrist of that run). Flat per finger over the three runs: left moving 16 of 16, right fixed 18 of 19, left fixed 2 of 7.
28. Real run 21:12 (20261217-211254-hu-both): left H16 to H12 and right H01 to H06 pushed, H17 empty. The freeze of item 24 did not come back. After its last
   tile the right went home and stopped 39 counts before rest: "shoulder_lift goal 829 outside reviewed range [832, 2204]", and that stopped the left at
   H11. Both went home with h and released torque.
29. Why: right rest has shoulder_lift 833, 1 count inside its range. A settle correction had left the motor goal 31 counts ahead of the arm. The motor
   server's smoothing then runs beside the planned path and passes its end by up to 14 counts. It stopped instead of holding at the range end.
30. Fix (operator: "we should just clamp it or have some correction not making it stopped"): `stream_motion.Core.step` in the so101 workspace holds the
   goal at the range end when the overshoot is no more than the stopping distance (34 counts at 200/600), and writes `clamped` in the summary. Further out
   still stops. While the arm works, the hu push accepts goals up to 5 counts from the range end (RUN_MARGIN, the plans before torque on keep 30). A glide
   may start from a joint resting just past its range end. No range, speed or threshold in motion.json changed.
   Check: 1446 replays of recorded real trajectories with goals up to 90 counts off: old code 6 stops, new code none, no goal outside a range.
   The simulator does not run this server code, which is why it never showed the fault. Simulator job 599 (hu order and timing, with the settle
   recovery edits of the other session in place): 17 of 17 in five cases, fault case stopped both. 11 of 11 tiles of the 21:12 run lie flat. Real run owed.
31. Real run 20261217-214825-hu-both (21:48): 10 tiles pushed (left H16 to H12, right H01 to H05), all flat in the end picture, the tile at H02 lies
   turned. Stopped at 97 s, "Browser heartbeat lost". Not the arms: the computer was out of memory (swap full) and froze, the camera recording
   has a 4.2 s gap at 21:50:01. Load: the browser's developer tools (about 12 MB per second in a test page, because every camera frame was a data: URL),
   two large model processes, and a mock game of another session. Other sessions agreed to run no mocks or planners while play_table.py runs.
32. Website: toasts for every press and run (scripts/dashboard/cameras.html: toast, postToast, runToasts), and camera frames as short lived blobs
   (setJpeg). In the test page the developer tools then stay at about 210 MB instead of 1030 MB after a minute. Tested on the mock dashboard with a fake
   arm, not yet seen during a real run. Open: play_table.py itself grew about 4 MB per second, cause unknown. The 2 s heartbeat limit is unchanged.
33. Correction of 31: the dashboard program did not freeze at 21:50, both arms' threads kept logging. The page's status polls did not arrive for 2 s while
   memory was short (the tile detector took 4.2 s for one picture). Whether the browser stalled or a poll waited for the lock is not proven.
34. Operator 2026-12-17: "yes to both, the freeze grace and the settle retry". scripts/web_motion.py: a poll counts when it arrives, before the lock.
   The page gets 2 s more (4 s in all) only while Linux reports programs waiting for memory (0.3 s within 4 s) or the watchdog itself is 0.5 s late.
   A closed page on a healthy computer still stops the arms after 2 s. The run log notes heartbeat_grace and heartbeat_lost_s. The page polls with high
   priority and retries sooner. two_arm_approved was already true since 21:40 (other session).
35. Hu with both arms was refused (409) while the motors held the arms at the default position. The same press now folds the held arms first, one after
   the other, with a countdown before each motion. Refused presses are written to outputs/integration/web_motion/refusals.jsonl. Tested on the mock and
   in unit tests, not yet on the real arms.
36. Real run 20261217-222411-hu-both (22:24): complete without a stop, 16 of 17 pushed in 173 s (H17 empty), both arms back at rest. 15 flat, H07 slid back
   and stayed upright (pictures), H08 lies a little behind the row. The left arm pushed lower toward the center: 21.8 mm at H16, 18.3 at H08, 16.4 at H07
   (planned 25). At 17:46 H07 was pushed at 20.2 mm and fell. A low push is the likely cause, not proven. The right arm was at 26 mm on every tile.
37. Sounds: "Hu!" and the win jingle now play when the hu run starts, then the lift music (operator: "should be at start not in the end"). Mock only.
38. Why the left pushes sank at 22:24: since the 21:42 dashboard start the left shoulder_lift follows its goals while rising with about 0 to 56 ms of
   lag, against 100 to 190 ms in the earlier runs and in configs/hu_fast_lag.json. The planner still sends goals ahead for the old lag, so the jaws come
   in low. The right arm did the same at 21:48 but not at 22:24. Ordinary moves still show the old lag. The range clamp is not involved (lift far inside
   its range). The physical reason is not known. Fix approved by the operator ("sure"): a learning lag in scripts/hu_fast.py. After each push it fits a
   factor on tau and delay for lift, elbow and wrist_flex from the server's stream log, and plans that arm's next push with it. The first push of each
   arm still uses the stored lag. A failed fit is logged (lag_scale_off) and never stops the run. Offline replay of the real pushes with the factor
   learned from the tile before: left 22:24 from 21.8 to 16.4 mm to 24.3 to 25.2 mm, right 21:48 from about 22 mm to about 25 mm, stroke and push time
   unchanged. tests/test_hu_fast.py 40 passed. The simulated arm returned no motor log before, so the push was never measured in the sim
   (job 616 learned nothing). demos/speed_model.py now writes one when --real-lag is set. Job 618 (jobs/fast_hu_learn_cases.txt): 3 of 3 cases
   17 of 17 pushed. Lag factor 1.3: learned lift 1.25 to 1.3, tip height at the face 24.4 to 25.5 mm. Factor 0.7: learned lift 0.1, 25.2 to 25.8 mm.
   Factor 1: learned 1.0, 25.0 to 25.2 mm. The sim scales friction and sag too and the fit puts all of it into tau and delay, so the
   factors are not the true ones (elbow 2.4 for 1.3, lift at the grid floor 0.1 for 0.7). The sim arm follows the planner's own model, so this
   shows the wiring works, not that it works on the real arm. The real evidence is the offline replay above.
   The clamp is not the cause: in every real push log, before and after the 21:18 server change, the written goal equals the planner's target
   (0 counts difference). Only the servo's following of its written goal changed (left lift 142 to 172 ms before 21:42, 52 at 21:48, 38 at
   22:24; right 177 to 192, 76 at 21:48, 183 at 22:24). Open check (read only, bus free): motion_preflight.py shows each motor's P gain now.
   Not yet run on the real arms.

## Next action button (2026-12-17 evening, fake arms and mock page only)

One button at the top of "Pick and move": **Next action**. The system looks at the table and works out what HuBot does next (scripts/next_action.py). A press, then the usual 3 s countdown, starts it through scripts/web_turn.py, the "Full turn" of the other session, with all its checks, locks, STOP and heartbeat.

How it decides (practice, no hand being recorded):
1. A flipped tile still standing behind the hand, or a tile on DH01: a person clears that first. The button says so and nothing starts.
2. A face down tile already on a turn spot (an earlier turn stopped after the draw): the left arm flips it from there.
3. Otherwise the next wall tile from the W01 end, read from the overhead wall heights: top tile first, then the bottom one, then the next stack. The same order as the game record (checked against table_advisor.wall_tile for all 80 tiles). A stack the camera is not sure about is never skipped. The button names it and waits.
4. W01 to W20 right arm, W21 to W40 left arm. "Only show it, nothing moves" gives the action and whether the arm may do it now, with the reason when not.

A press is refused when the table changed since the action was shown ("The table changed. The next action is now ..."). The 4 mm balls box and the countdown stay with the operator.

"One motion per press" (default): the press is the go for the first motion it named, and every later motion waits for the next press (draw, flip, discard push). A run's own "press c" becomes "Continue" on the same button. Questions that need words (which tile, done by hand, did the push go well) are answered in the Full turn tab. Unticked, one press plays the whole turn and asks only when something is not clear.

While a hand is being recorded (`--auto-turns`) the button only shows the game's own next action (for example "HuBot: Take W03 upper, then ...") and starts nothing. web_turn plays from its own practice copy of the hand and does not write into the record yet. The "robot_turn" link is planned by the other session.

Measured, no hardware:
1. tests/test_next_action.py: 16 passed. Related suites (web_turn, web_take, hu_push, web_flip, turn_flow, turn_cycle, live_dashboard, next_action): 157 passed, 1 failed (test_live_dashboard::test_mixed_telemetry_replays_the_same_game_events, failing before these changes too).
2. Mock page with saved frames and fake arms (tmp_tests/turn/walk_next.sh, own Chrome port 9347). Looking takes about 4 s. Run e, 9m drawn: draw (right arm, W01 top), flip, read, choose 9m, push onto DH01, camera check passed, one press per motion, 0 page errors, all in its own turns.jsonl. Run f, 9p drawn: draw, flip, read, then HuBot chose 1z from H15, and the button showed "Put 1z from H15 face up on DH07, then stand the new 9p in H15" and waited for the person, as it should.
3. Run a: the first draw paused at once with "Working out what the right arm can reach". Since the other session's change (Turn.draw waits up to 180 s for such checks) the draw in run f waited 75 s and went on by itself.
4. Not evidence: an earlier walk (run d) shared one Chrome tab with the other session's page walk (both drivers used port 9333) and is discarded. The mock also stubs the wrist line ups at W39, F and B, so a mock pass says nothing about placing a tile at F or B on the real table.

Not done: never pressed on the real arms. Needs a dashboard restart to load. The push of the flipped tile has never run on a real arm, so the first one asks before it touches the tile.

### 2026-12-17 19:36 real stop at the shared spot B, and what blocks autonomous play

Run 20261217-193417-grasp (right arm, W01 top to B (-40, 16), started by the Full turn): gripped and carried, then stopped holding the tile above B: "the printed layout around the destination lines up almost as well 6+ mm elsewhere (margin 0.10 mm, need 0.20; best shift -6, +23, rival -0, +20)". The operator returned it with h.

Cause: the right arm model is off by 15 to 20 mm since the afternoon. Every wrist correction of the right arm was 0 to 4 mm on 12-16 (runs 221534 to 224314), and 13 to 21 mm in all four right runs of 12-17 (hu-right 145532, 171707, 174601 and this grasp). The left arm stayed at 1 to 4 mm. The right model, its servo calibration and the camera survey are unchanged since 12-16 13:25. A turn of 4.3 deg about the right base plus (4, 3) mm explains all 19 measurements with 1.6 mm rms (a pure shift: 3.7 mm). That is about 49 counts of shoulder pan, so the base turned on the table or the pan joint slipped. At B the fit predicts (-11, +19) mm, between the two line ups the check could not tell apart. B also lies on the black marker, where the wrist camera sees few printed edges. The check did its job. Its limits are unchanged.

Until the right arm is checked and recalibrated, its carry and clearance checks (also the two arm coordinator and the hu pushes) plan with an arm that really stands 15 to 20 mm elsewhere.

Reach of the turn (website pre-torque checks, arm models of 12-17, /mnt/hdd/mahjongbot/tmp_tests/reach_table.json): the right arm takes W01 to W06 to B, the left arm W32 to W40 to F. W07 to W31 (50 of 80 wall tiles) no arm reaches.

Next action now (scripts/next_action.py, tests 20 passed):
1. A stack no arm reaches: it asks a person to put that tile face down on the flip spot (half over the edge of DH01 that faces HuBot, long side pointing away from HuBot). The next press flips it from there with the left arm.
2. The right arm is not sent while the median of its last six wrist corrections under its current calibration exceeds 10 mm (on today's logs: right 16.0 mm, left 2.2 mm). The same person step is offered, with the reason.

### 2026-12-17 20:02 right arm calibration sweep: the installed model fits again

New plan outputs/calibration/right/plan_ede735cf62db.json (60 poses, made on the installed right model, simulator job 589 passed 9 of 9 variants including two new ones with today's measured error, pan plus or minus 50 counts and (4, 3) mm, 0 weak frames). Operator ran it: grasp_runs/20261217-200223-dry, 60 of 60 poses, back at rest.

Fit (scripts/calib_balanced, outputs/calibration/right/fit_20261217-200223): the INSTALLED model is off by 2.27 mm median on 42 marker views (max 6.1) and 3.08 mm on 6 held out low poses (max 6.0), as good as at its install on 12-16 (1.8 and 2.6). Refits move shoulder pan by 1 to 8 counts only, not 49. The 19:34 W01 frames still disagree by 8 to 10 mm with every model. So the arm was about 2 cm off at 19:34 and is not at 20:02 (most likely put back at the base clamp check). Nothing installed, no calibration file changed.

next_action.model_off now ignores runs before the arm's latest finished calibration sweep. On the real logs: right no evidence yet (allowed), left 2.2 mm. The first right arm runs after the sweep build new evidence, and more than 10 mm blocks it again. Still owed: a right arm wall dry run to show the correction at the wall is back to a few mm.

### 2026-12-17 20:30 start ready to play (`--start-at-default`)

New start flag. The first website page after the start runs the existing "Both arms to saved position" sequence by itself: left arm, then right arm, each after its 3 s countdown, then held by the motors. The server hands this out once per start (action auto_default), so a reload or a second tab moves nothing. Mock page with fake arms: left then right reached their saved positions in about 7 s, card showed "Ready", second page moved nothing, 0 page errors. tests/test_next_action.py 21 passed. Not yet run on the real arms. Needs a restart with the flag.

### 2026-12-17 21:00 first real results after the right arm sweep

1. Automatic start (`--start-at-default`) ran on the real arms: 20261217-205653-default-left, then 20261217-205707-default-right. Both arrived and are held by the motors.
2. Right arm at the wall: run 20261217-205858-grasp, W01, printed layout 2 mm correction (21 mm at 19:34). Carried to (-27.3, -58.8), place check margin 0.364, 4 mm correction, set down, back and held. The owed wall check is done. This was the Pick tab, not the Full turn, and not spot B.
3. Full turn draw at 20:21 (20261217-202158-grasp) stopped above W01: shoulder_pan 5 counts off, tolerance 4. The settle recovery in grasp_tile (approved by the operator, configs/settle_recovery.json) covers this. Not yet needed in a real run since.
4. The full turn now ends with the left arm moving the discard from DH01 to DH07, then DH14 (other session), so DH01 is free for the next turn until both are used. Never run on the real arm. next_action's tests and its DH01 message follow this (22 passed).
5. Next action moves no arm once "Start the hand" was pressed. Its message now names the way back to practice: Stop this hand, Give up this hand.

### 2026-12-17 22:00 Next action plays into a recorded hand (simulation and fake arms only)

Operator's request: "make next action move the arms during a recorded hand too". New scripts/robot_turn.py, small optional hooks in web_turn.py (default off, practice unchanged), next_action.py, turn_flow.py, table_advisor.active, commissioning.Replay, turn_cycle.py (an error while deciding now pauses the turn), turn_bridge.py and the page. Backups: outputs/integration/robot_turn_backup_20261217/.

How it works:
1. The game flow stays the only writer of the record. A tile the arm drew never enters the rack, so its draw is recorded with `held`. Every rack check is now hand = rack + held, and only HuBot's own draw may carry it.
2. The flow records the draw when the turn read the face (or the operator named it), the rack is clear and unchanged, and the right tile left the wall. The arm then discards the game's own decision, never a second opinion.
3. The discard is recorded only after the turn's own camera check of DH01. Right after an arm's draw, a tile "on" DH02, DH09, DH10 or DH11 is never recorded without a person, because the flipped tile standing there reads as DH10.
4. The old discard leaves DH01 only after the claim answers are recorded, as a press of its own. Its new cell is kept in the session's moves.json, the recorded event does not change. The camera notices a tile moved by hand, and asks when it cannot see it. "Off the table" keeps the tile in the public history without a cell.
5. An arm starts only for the tile the game expects (head or tail), when the camera sees that stack the same way and the rack matches the recorded hand.

Checks:
1. scripts/simulate_turns.py --arms (synthetic): 80 of 80 hands complete, 9712 of 9712 events right, with real, hard and fast settings. 103 turns were stopped on purpose and finished by hand.
2. tests/test_next_action.py 28 passed (real flow, fake arm runs: full round with move and second draw, stopped push, hand tile swap, flower and tail draw, win, wall or rack that disagrees). test_turn_flow 33, test_web_turn and test_turn_cycle passed. Three old failures stay (test_automatic_turn, test_live_dashboard, test_table_twin), the same with the old code.
3. 57 older recorded histories replay to the same state with the old and the new code.

4. The page's button code sends the right request in both modes (node with a fake page). The full page walk in a recorded hand was NOT finished: its mock was stopped because the real dashboard needed the memory.

5. A late review found that the page's strict check (table_advisor.evaluate) still read two discards on DH01 as a duplicate after the first one moved. Fixed, with a test. The old supervised coordinator does not follow moved discards and refuses its own task then.

Not shown: nothing of this ran on the real arms. Set down at B, the left draw to F, the push to DH01 and the move to DH07 or DH14 have never run on the real arms either. W07 to W31 need a person for every draw.

At 21:50 the test load of this work (mock dashboard, its Chrome, pytest) was part of what froze the machine for about 4 s and stopped the operator's real two arm hu run with "Browser heartbeat lost". Mocks and large suites now wait while the real dashboard runs.

Prepared for the arm insert step of the other session (new tile into the free hand cell first, then the discard out to the flip spot and onto DH01): turn_flow.robot_win accepts the new tile inside or outside the rack, and the texts after a stopped turn fit both moments. test_next_action 29 passed, rule tests of test_turn_flow 27 passed. Fakes only.

### 2026-12-17 23:00 Next action moved into Follow the game

Report: "it feels like the current button dont do anything now". Evidence from the 22:09 and 22:33 sessions (no arm ran then, nothing was changed on the arms):

1. No Next action press reached a turn. grasp_runs/turns.jsonl has no turn after 20:21, and refusals.jsonl has no next_start refusal after 21:08. Only both default positions ran at 22:33.
2. The server would have started one. The saved 22:33 frame through the real twin and flow, with fake arms: the flow said "HuBot draws W01 upper", next_plan was ready ("Take the top tile of W01 with the right arm"), and next_start launched the turn.
3. So every press ended on the page, and the page wrote its answers only into the card in "Pick and move", away from "Follow the game" where the operator watches. The ticked 4 mm balls box is required and empty after every restart, and that answer had no toast and no countdown. A "not ready" reason had no toast before 22:31. Which of these it was is not known: nothing logged the answers.
4. Not old code: the last recorded hand edits landed at 22:07:18, and the dashboard started about 22:09 (session 22:09:34, automatic default runs from 22:09:42) and again at 22:33.

Fix (page and scripts/next_action.py, fake arms and a fake page only):

1. The card moves into "Follow the game" whenever that section is shown, else it stays in "Pick and move". One card, the same ids.
2. Idle, it names HuBot's part from the flow ("HuBot's part: HuBot draws W01 upper"). While a turn waits for its go, the button reads Continue and answers it. A run's Continue key is pressed the same way. Other questions of the turn (tile face, try again, done by hand, end) get their answer buttons in the card, and the Full turn tab no longer switches and scrolls away while the card is in Follow the game. While an arm moves, the card shows the step and why it waits.
3. Every ending says something: not ready (toast and the reason), balls box empty (toast, highlighted box, nothing moves), Cancel, refused start.
4. next_action.command keeps one line per press in outputs/integration/web_motion/next_action.jsonl. The page adds "balls not ticked" and "cancelled" through a new next_note action (web_motion.py routes it).

Checks: test_next_action 31 passed (2 new for the log), test_web_turn and test_web_motion 72 passed, a node harness of the page block (12 checks: placement, idle words, ready start with kind and sequence, not ready, balls, cancel, refusal, Continue, answer buttons, running step, Continue key, no arms), all 4 page scripts parse, no duplicate ids. Not shown: the card on the real page in a browser, and any real arm motion. The Python part needs a dashboard restart. The page part needs only a reload.


### 2026-12-18 Simulation follows the insert first order

scripts/simulate_turns.py --arms now plays HuBot's hand discard in web_turn's order: the new tile goes into the free hand cell nearest the discard (TurnCycle.free_cell), the hand tile goes out to the flip spot (it stands there and reads as DH10), and it is pushed onto DH01. Only H07 to H15 go by arm (hand_insert.CELLS). A person does the other cells, counted as "insert by hand" and "take out by hand". A stopped turn (15 %) now stops before the insert, before the take out or before the push. The rack keeps its places as the real one does (no more re-sorting). The mode without --arms is unchanged.

Smoke test, 2 hands inline (seed 0, real noise): 192 of 192 events right, both by arm and by hand cases ran, 17 s. Full batch: jobs/turn_sim_arms.sh (80 hands: real 40, hard 20, fast 20), queue job 623, results in /mnt/hdd/mahjongbot/turn_sim/arms_insert_20261218.

Results, run inline on 2026-12-18 at the user's request (GPU queue busy with job 622; job 623 removed before it started), memory capped at 2 GB, peak 0.22 GB:

1. real noise, 40 hands: 40 of 40 complete, 4658 of 4658 events right, wall count right in 40. Discard recorded after 1.2 s median, 3.0 s p95. 1.63 operator presses per discard.
2. hard noise, 20 hands: 20 of 20 complete, 2405 of 2405 events right, wall count right in 19. The other one (hand 219): a person's flower replacement taken just before Left won was never noticed (4 taken, 3 recorded). The simulation counts such takes late on purpose. People's flowers, not the arms.
3. fast people, 20 hands: first run 20 of 20 events right but hand 301 "stalled". The wall ran out while HuBot's old discard lay on DH01. The simulated HuBot looked at the page view one scan before it said "The wall is finished", tried to move the tile off, and the flow (rightly) asks nothing more once nobody can draw. Rerun after the fix: 20 of 20 complete, 2385 of 2385 events right, wall count right in 20, hand 301 "wall finished".

Insert by arm 164, by hand 171. Take out by arm 132, by hand 182 (cells outside H07 to H15 go to a person).

Fix in scripts/next_action.py: next_action.over(records, state). Next action now refuses with "The hand is over: ... Press Next hand in Follow the game" once nobody can draw, from the record itself, so no arm tidies DH01 at the end of a hand. Before, it offered "Move HuBot's old tile from DH01" there. Test test_no_arm_tidies_dh01_once_the_wall_is_finished (test_next_action 33 passed). The simulation's move_on uses the same check. Needs a dashboard restart.

jobs/turn_sim_arms.sh: progress lines now pass through a bash read loop (mawk held them back in the pipe), and a second argument runs one set: all, real, hard or fast. Results: /mnt/hdd/mahjongbot/turn_sim/arms_insert_20261218 and arms_insert_20261218_fast2.

### 2026-12-18 11:37 Left default position moved closer (pose E, user approved)

User: "the start-at-default left arm position is a bit too far, can we change it but still making it not blocking the rgbd perception view", then "yes save pose E as the left default".

Old left default (backup outputs/integration/web_motion/default_pose_backup_20261218_113753.json): pan 1467, lift 2189, elbow 1741, wrist_flex 1977, roll 2976, gripper 2077. Jaw tips at (6, 461, 291) mm, about 185 mm past the table's left edge.
New left default, pose E: pan 1252, lift 1965, elbow 1078, wrist_flex 3065, roll 2976, gripper 2077. Jaw tips at (-154, 369, 359) mm, about 95 mm past the edge, 207 mm sideways from the left base instead of 378 mm. Saved through default_pose.save with its own range and path checks (all ok, jaws at least 79 mm up on the way out). The right default is unchanged.

Found offline (outputs/integration/web_motion/default_view_check_20261218): the arm model's shapes projected into the overhead D435i with marker_pose.json (origin within 3 px of the marker, outlines still on the tiles in the 12-17 22:33 live frame). Pose E hides no wall stack, hand place, discard cell, flower box, F or B. Every footprint can grow 40 mm before it would (the old default: 25 mm). Lowest arm part 346 mm up. Every joint at least 100 counts inside its reviewed range (wrist_flex closest). The right arm's moves to B and over W01, W03, W06 keep 100 mm or more from it (as before). Not shown: the first real move to it. Watch for people near the left corner.

### 2026-12-18 15:23 First right arm placement at the shared spot B (real, run 20261218-152327-grasp)

Operator pressed Full turn, W02 upper, "Ask before each motion" ticked, dashboard started 15:18 without `--start-at-default`.

1. 15:20 the first press (W01) was refused while planning, nothing moved: "The right arm cannot set the tile down there: the gripper would touch something 15 mm high at (-68, 24) mm". Cause: the overhead camera stands on HuBot's side, the standing hand hides a strip in front of it, and the edges of the hand tops leave false depth points there (26 mm at x -96 falling to 5 mm at x -64, single 13 to 15 mm points near x -82 in about half the frames). The real hand tops stand at x -112 to -96, 29 mm from the jaw.
2. 15:23 the second press (W02) planned, drew and placed. Draw step 95 s (run 89.9 s), wall correction 3 mm, residual before grip 2.5 mm. Above B the wrist place check accepted "agrees with the pick" (margin 0.144, shift (0, 0), prior (0.05, 3.0)), 0 mm correction. The tile lies at (-46.5, 15.5) at about -33 deg, 6.5 mm from B, inside the 14 mm the turn accepts. This is the first success at B (0 of 2 before).
3. The turn then stopped at "Check where it was set down": "the camera does not see the tile at (-40, 16) mm" (twice, once by the operator's retry). Cause: tile_back_fit's green range (hue 30 to 90, saturation 40+, brightness 30+) let the black ArUco marker through (hue 81 to 100, saturation 46 to 62, brightness 32 to 48), the tile's shape merged with the marker and the fit gave up.

Fixes (need a dashboard restart, not yet run live):
1. scripts/tile_back_fit.py OVERHEAD_GREEN_HSV with a brightness floor 52, used only by web_turn.find_back (placed check and the flip from B or F). Saved pictures: the tile at B found in 8 of 8 (end_overhead and live frames, (-46.2 to -46.8, 15.5 to 15.9)), the two old flip tiles off the marker found as before; every floor from 45 to 60 passes all of them. Wrist fits keep the old range. Watch item: a brightness floor depends on the light.
2. scripts/web_turn.py hand_shadow, used only by check_place (F and B): depth points whose ray from the depth camera passes the hand row below its tops plus 3 mm are left out (the hand is still counted from its boxes). Replay on 39 saved frames (W01, W02, W03 to B, the drawn tile's points removed): the false hit showed once (W03, "15 mm at (-67, 25)") and the filter removed it. A synthetic tile lying on DH12 or DH13 still refuses with the filter on (440 of its 682 points kept). The 15:20 frames themselves were gone (rolling frame folder). tests/test_hand_shadow.py (3), test_tile_back_fit, test_web_turn, test_web_flip: 76 passed.

## 2026-12-18 Both arms to saved position: at the same time, no countdown on a press

Operator: "can both arms to saved position to be running together in parallel? and we can remove the 3 seconds countdown".

1. New server action go_default_both (scripts/web_motion.py `_go_default_both`) and run class scripts/web_dual_hu.py `WebDualDefault` (the combined hu run with a simpler sequence). Each arm runs its usual default move (route checked against the table and the other arm at its default, motors hold it there). Every motion command of both goes through the two arm coordinator. STOP, the heartbeat, or a stop on one arm stops both, and each holds and asks r or h.
2. Only with `--two-arm-coordinator`. Without it the button still moves the left arm, then the right arm.
3. Page: the button starts at once, no countdown. `--start-at-default` keeps one 3 s countdown, because nobody pressed anything there. Every other countdown (single arm default, fold, pick, flip, hu, turn) is unchanged.
4. Offline check with the coordinator's gap function: from rest, from folded, and with one arm already at its default, the left path (to pose E) and the right path stay at least 100 mm apart over their whole length (the coordinator needs 40 mm). So neither arm should wait for the other.
5. Tests with fake motor servers: both arms' moves overlap in time and both end held, held arms are taken over without a new motor server, refused without the coordinator or a saved position, a stop holds both. One test puts the real coordinated client over the fake servers (real arm models and collision shapes, from the folded poses, right elbow 3139): every move of both arms was checked by the coordinator, none waited, none was refused. test_default_hold, test_web_dual_hu, test_motion_guide, test_travel, test_coordinated_client 88 passed, test_web_turn 45 passed. Page scripts parse, page harness passes.
   A page reloaded before the dashboard restart gets "Unknown action" from the old server and then moves one arm after the other, as before.
6. Needs a dashboard restart (server) and a page reload. Not yet run on the real arms.
7. Same day, operator: "yes remove the start countdown too". The `--start-at-default` move now starts as soon as the first page opens, with no countdown. SPACE and STOP ARM still stop both arms. Page only (reload). Page scripts parse, page harness passes.

### 2026-12-18 15:55 Second B placement found by the overhead camera, left arm stopped planning the carry

Dashboard restarted 15:53 with the 15:37 fixes. Full turn W01 upper (turn 056f662fc619):
1. Right arm draw to B passed in 103.8 s (run 20261218-155554-grasp). "Check where it was set down" passed: tile at (-50.4, 13.7), -30.6 deg. The overhead colour fix works live.
2. Left arm flip from B (run 20261218-155741-flip) moved from its default above the tile, wrist size fit (-46.1, 12.9) at -32 deg (5 reads, spread 0), then stopped before touching it: "carrying the tile: the gripper would touch something 15 mm high at (-70, -27) mm". Same false depth trail behind the hand, now in the flip planner's map (web_motion._flip_choice), which the 15:37 filter did not cover.
Fix (restart needed): hand_shadow moved to web_flip and used in _flip_choice too, keeps the hand's own points and 6 mm in front of it. On the 12 latest real frames the 5 to 16 false points (9 to 12 mm) within 12 mm of (-70, -27) are all removed. tests/test_hand_shadow.py 3 passed.
8. Same day, operator: "add both arm return torgue button that also run together without 3 seconds cooldown". New button "Both arms fold and torque off" (top of Pick and move, and the Default position tab), server action fold_both. It is the same combined run (WebDualDefault mode fold-both, `_both_to`): both arms fold at the same time through the coordinator, then torque goes off, as the single arm Fold. One press, no countdown. Without the coordinator, left then right. Offline: folding from both defaults, from one default and one rest, folded, or parked, the two whole paths stay at least 100 mm apart. Tests: held arms taken over, fold together, torque off at the fold, refused without the coordinator, and through the real coordinated client (default then fold, no wait, no refusal). 168 passed over test_default_hold, test_web_dual_hu, test_motion_guide, test_travel, test_coordinated_client, test_web_turn, test_next_action. Needs a dashboard restart. Not yet run on the real arms.

### 2026-12-18 16:05 First left arm retrieval from B (real, run 20261218-160457-flip), stopped before the flip

1. 16:04:19 Full turn "from the tile on its spot" refused: "The camera sees no face down tile by itself at (-40, 16) mm". The camera's white balance drifted, the white paper read hue 87 to 89, saturation 27 to 36, and the green range took the whole window. Fix: OVERHEAD_GREEN_HSV hue cap 75 (tile hue 47 to 58), 38 of 46 saved pictures found against 32 (the rest have the arm over the tile).
2. 16:04:57 operator started a Flip run on the tile at B. The left arm took the tile from B (wrist fit (-46.5, 12.6), -32 deg, grip at the width limit 2266, no squeeze), carried it and set it down near F at (-41.5, 68). First left retrieval from B, so the first complete physical transfer right arm to B to left arm. Then it stopped before the flip: "tile is turned -14 deg (limit 12 deg)". Pictures fetch_grab_wrist (square in the jaws) and fetch_placed_wrist (turned about 15 deg in the jaws): the tile pivoted during the 22 deg wrist turn. A second Flip run stopped the same way (the overhead judged the angle fine, only the wrist saw -14).
3. Fix: flip_tile.flip_here, --auto runs only, not in --loop: a tile up to 40 deg off picks itself up once more where it lies (the m relocate) and sets down straight, then lines up again. One try (STRAIGHTEN_TRIES). Never run on the real arm.
4. scripts/turn_preflight.py (operator: "write a test script ... then we know which one work and doesnt"): the turn's planning checks on the newest saved live frame, no motion. 16:12 with F and B assumed empty (outputs/integration/preflight_20261218_1612_assume_FB_empty.md): right draw to B 12 of 12 (W01 to W06 both layers), left draw to F 15 of 18 (W32 both and W33 upper refused: jaw near the hand at H11), flip from B at -40, -32, -25 deg pass, -15 and 0 refuse (the right arm always leaves about -31), flip at F pass. 10 to 21 s.
Tests: test_hand_shadow 3, test_tile_back_fit 8 pass alone. test_flip_flow::test_set_down_raised_when_the_grab_stopped_short fails with and without today's changes (older). Two tile_back_fit tests fail only after test_flip_flow in the same process ("second copy of the motor code").

### 2026-12-18 16:32 Left relocate rolled the tile face up (real, run 20261218-163159-flip). Relocate now drags it

1. Turn 0c4d84cc521d: right arm W02 to B in 98 s, PLACE_IN_BUFFER passed (-50.2, 14.0, -33.3). FLIP_TILE run 20261218-163159-flip: the left arm took the tile from B at the jaws' width limit (no squeeze), lifted it 6 cm and carried it. In fetch_placed_wrist.png the tile lies FACE UP: it rolled over on the balls during the lift and carry, and its face was shown to the table. The run then stopped ("wrist camera found no tile at the clicked tile") and the arm was returned home (16:34). Operator: "this is an extreme failure. can we just use drag to move it to the proper space first then flip it? dont pull it too high or we will show to other people".
2. Change (restart needed): the relocate of every left arm flip run (flip_tile.Flip, so the Flip tab, the Full turn's FLIP_TILE and the straighten retry) now drags. Grab as before, lift 4 mm (DRAG_LIFT), then a straight line to the flip spot at that height through waypoints 8 mm apart (DRAG_STEP), the jaws' direction turning a little at each, speed cap 60 counts/s (DRAG_SPEED), then the usual slow set down. That close to the table the tile can not roll over: its ends meet the table first. Refusals: a wrist roll swing over 25 deg between two waypoints (end of the roll range), jaws more than 20 deg off square at a middle waypoint (8 at the grab, the last waypoint and the set down), and, in the dashboard planner, the held tile's own footprint along the path touching anything the overhead depth sees (a discard, a hand tile). A grab that stops short raises the lift and the whole drag by the shortfall (replan_set_down). The 6 cm lift carry is kept only for flip_tile.py tests and runs given no_drag. The flip itself is unchanged.
3. Offline, no motion, newest live frame (16:49) with F and B assumed empty within 50 mm: left flip from B to F at -40, -33, -25, -15, 0 deg all plan as drags, 9 waypoints, tile 4.5 to 5.0 mm above the table the whole way, tilt at most 1.9 deg, wrist roll change at most 5.5 deg per waypoint, set down 0.5 to 1.0 mm up. Preflight PASS 34, REFUSE 5 (W32, W33 to F near the hand, and no tile at B now) in outputs/integration/preflight_20261218_drag_r50.md. With only 25 mm assumed empty, every flip from B refuses: a face down tile lies about 24 mm from F at (-26, 74) on the table now, and the dragged tile's end would reach it. It must be cleared before the next turn.
4. Fixed on the way: web_flip.planner (the dashboard's pre check, and the preflight) builds its job without Flip.__init__, so it would have kept planning the 6 cm lift while the run dragged. It now plans the drag too.
5. Tests: test_web_flip 27 passed (4 new: drag height B to F, the old carry still 6 cm, a tile in the way refuses, a 3 mm short grab raises the lift and the drag). test_flip_flow 11 passed, 1 failed (test_set_down_raised_when_the_grab_stopped_short, older). test_stand_flow 28 passed, 2 failed (test_planning_offset_differs_between_spots, test_finds_tile_on_white_paper, both also fail with the original stand_tile.py). test_web_turn 45, test_glide 14, test_hand_insert 6, test_settle_recovery 14, test_stack_height 14, test_one_motor_copy 6, test_tile_back_fit 8, test_wrist_glare 6, test_hand_shadow 3 passed. Never run on the real arm.
6. Checks after review (read only): in run 163159 the settled moves landed within 1.3 mm of plan (loaded lift 66.0 planned, 66.5 reached), but during the streamed carry (fast profile) the jaw tip ran up to 14.5 mm below the commanded path (shoulder_lift lag 63 counts). The drag streams at a 60 counts/s cap, so the lag should be much smaller, but the tile may still touch and slide on the table during the drag. That can not roll it over, but it may turn it in the loose grip as at 16:05. The straighten retry (now a drag in place, 4 waypoints of wrist turn) plans at F and at the 16:05 landing spot for -30 to +20 deg, tile 4.1 to 4.9 mm up. +30 deg refuses (the gripper would reach the hand).

### 2026-12-18 17:05 to 18:06 Two Full turns stopped at the flip start, drag worked from the Flip tab, camera moved

1. Turn 2c66975f1ddc (17:06): W03 drawn to B in 97 s, PLACE_IN_BUFFER passed, FLIP_TILE refused "The flip spot of the turn is not empty". The saved 17:13 frames show a face down tile on F (the 16:49 leftover). Correct refusal, but found only after the 97 s draw, and the words did not say what lay where.
2. Turn bdd1fab00c60 (17:53): W01 drawn to B in 97 s, PLACE_IN_BUFFER found the tile at (-47.8, 15.0) -32 deg, then FLIP_TILE refused twice (17:56:08 and 17:56:13, 0.01 s each): "the camera does not see the green back of the drawn tile on its spot". find_back looked at ONE picture. Replayed on the run's own overhead pictures of 17:55:06 and 17:57:51 it finds the tile (8.3 and 8.9 mm from B, limit 14). The 17:56 frames were not kept (rolling frame folder), so the cause of that one picture is not known (a camera reopen gives no picture at all).
3. 17:57:41 Flip tab run 20261218-175741-flip from the click: FIRST real drag. Grip at the width limit 2266, shortfall 0.18 mm, "Lifting 4 mm and dragging it along the table", drag 29 s, flip (hang), tile stood, 139 s. Then the hu reveal 18:00, 16 of 17 pushed.
4. Fixes (restart needed): find_back now tries new pictures for 3 s (BACK_LOOK_S) and a miss saves the last picture to grasp_runs/turn_pictures. A right arm turn checks with depth that F is empty before the draw (flip_spot_problem), and both that check and the flip say what lies where ("something 16 mm high lies at (x, y) mm. Clear it", or that depth does not see it). The push and hand carry height maps use the hand shadow filter too.
5. scripts/turn_preflight.py now plans the whole turn on a saved frame: right draw W01..W06 to B, left draw W32..W40 to F, the tile at B, left drag and flip from B (5 angles) and at F (3), the push from the flipped tile onto DH01, the new tile into H07..H15, a hand tile out of H07..H15 onto F, and DH01 on to DH07 and DH14, each built by the dashboard's own job code with no motor server. 17:52 frames (clean table): PASS 56, REFUSE 4 (W32 and W33 to F, no tile at B then) on 3 of 3 frames. 17:13 frames: everything at B and F refused (tiles lay there), every hand carry passed. Reads each frame with the camera pose of its own session.
6. 18:20 the D435i moved (8.4 mm, 0.9 deg, 2 to 3 px at the table). Operator adopted table_20261218_181958 with recalibrate_d435i --activate (stand_setup.json, backup kept). play_table then refused: "Arm survey is for a different camera pose". New outputs/lack_d435i/table_20261218_181958/survey.json: camera fields computed as commission_table computes them, arms block copied unchanged from the 12-14 survey (commission_table itself now stops in its simulation scene on a park pose joint limit, unrelated to the camera). Its calibration hash matches the new pose, 6 table edges within 1 to 6 mm.
7. What the camera move resets: the per survey locks (pick dry run per arm, hu dry run per arm, flip ok, push ok, move ok, hand carry ok). What it does not touch: arm calibration, motion.json, default poses, wall slot priors (wrist camera), the drag.
Tests: test_web_turn 49 (4 new), test_next_action 33, test_web_flip 27, test_hand_shadow 3 passed.
8. 18:46 operator in chat: "we dont have time to do dry run anymore. i want to test full turn". The right and left pick approvals and the left flip approval were moved from the old pose (fba8b480...) to table_20261218_181958 in outputs/integration/web_motion/state.json (backup state_backup_20261218_184624.json, carried_over field holds the words). Hu unlocks stay locked. No new dry run was made on the new pose.

### 2026-12-18 18:51 First Full turn through IDENTIFY and DECIDE on the new camera pose; the push plan refused

Turn 1942e3779f23 (W01 upper): DRAW_TILE 102 s, PLACE_IN_BUFFER (-50.2, 14.3) -30 deg, FLIP_TILE 130 s (run 185347-flip: drag B to F, the wrist camera then saw the tile at (-51.5, 78.8) -6 deg, 7 mm short of F, flipped and stood), IDENTIFY 8p (25 of 25 pictures, confidence 0.40, confirmed by the operator), DECIDE: discard the drawn 8p. DISCARD_TILE refused twice while planning, no torque, no motion (runs 185618 and 185640-hu-left): "the gripper would touch something 30 mm high at (-86, 62) mm". The tile stood at (-61, 82), 5 mm nearer the hand than (-56, 87). No wrist roll passed the 4 mm map. Measured exactly on the 18:56 frame, the best roll (-50 deg) keeps 6.6 mm from the hand boxes (tile + 2 mm) and 6.8 mm from the nearest depth point on the hand: the map's rounding (box and points out to whole cells, then two more cells) asked for about 12 mm.
Fix (restart needed): web_turn.HandRow, an exact check of the push against the hand (x below -85): the same SIDE_CLEAR 5 mm from the hand boxes (+2 mm) and from depth points there, ABOVE_CLEAR 4 mm above them. The rest of the table stays on the map. Replay on 4 frames of 18:56: (-61.1, 82.4) and (-60.6, 82.4) pass with 6.6 and 7.2 mm, (-56, 87) with 12.7 mm, a tile standing at x -66 or -70 refuses (3.3 and 2.7 mm). test_web_turn 50 passed (1 new).
Operator asked why the discard does not reuse the hu movement: it does (TurnPush is the hu push and its planner). Only the extra check for the hand behind the gripper is new, because the flipped tile stands in front of the hand and the gripper works in the gap between them.

### 2026-12-18 19:19 Turn 1942...: second turn on the new pose, keep the drawn 7s, the hand's free cell is H17

Turn (W01 upper, 19:19): DRAW 114 s, PLACE (-49.2, 13.7), FLIP (run 192116-flip), IDENTIFY 7s (21 of 25, operator confirmed), DECIDE: keep 7s, discard 8p from H09. INSERT_HAND_TILE went to a person: the hand stood in H01..H16, so the only free cell was H17. Planned on the 19:26 frame: H05, H06, H07, H15 plan in and out, H16 refuses ("jaws close 15 deg off the tile's thickness"), H17 refuses ("no wrist turn closes the jaws across the tile"): the end of the row is out of the wrist roll range, not a missing rule. After this turn the free cell is H09, so the next turns of this hand insert there.
Changes (restart needed): choose_physical takes a copy of the face inside H07..H15 first when the hand holds it twice (it took the lowest numbered copy). The person prompt now says why and that the next turn is the arm's, and to set the hand up with its empty cell between H07 and H15. test_web_turn 51 (1 new), test_turn_cycle 11 passed. test_next_action 31 passed, 2 failed (test_a_win_with_the_tile_the_arm_holds_out_is_a_persons_word, both fail with the morning files too; they passed at 18:40).

## 2026-12-18 Call sounds as soon as HuBot sees them

Operator: "so is our chi pong kong hu detection can be proactive? and play the audio when our system notice it".

What already happened before this change:
1. A discard on offer: as soon as the camera records it, the engine answers for HuBot. If HuBot calls Chi, Pong, Kong or Hu, the page shows the call and plays its voice (chi.mp3, peng.mp3, gang.mp3, hu.mp3 with the win jingle) before any person answers. If HuBot could call but passes, a quiet tone and a notice say why.
2. A person's call can not be known in advance (their hands are hidden). It plays when it is recorded, after their answer on the page.

Gaps found and fixed (scripts/turn_flow.py, page reload plus dashboard restart):
1. HuBot's own draw Hu never played any sound: robot_win recorded HU_CONFIRMED without adding it to the page's call list. Now derive() adds `call` (kind HU, the draw's event id, the tile) to "HuBot can win with its own draw. Check the hand", so "Hu!" plays the moment the hand is complete, and robot_win adds the recorded call with the same source, so it does not play twice.
2. HuBot's own draw Kong (engine choice KONG, which the camera flow still can not record) now plays "Kong!" too.
3. tests/test_next_action.py: the self draw test checks the call is shown before the hand check and that the recorded call has the same source. test_next_action and test_turn_flow: 67 passed, 1 failed once and passed 5 reruns (test_the_arms_play_into_a_recorded_hand reads the Next action text at one moment, unrelated). Page scripts parse, page harness passes.
19:35 operator: "we can just discard it and we will use human to help the hubot to put the new tile into our row". web_turn.INSERT_BY_PERSON = True: when HuBot keeps the drawn tile, a person stands it into the free cell (one prompt, no "go" question, no arm run, no dry run), then the arm takes the chosen hand tile out to the flip spot (its own one time dry run, H07..H15) and pushes it. Set INSERT_BY_PERSON = False to give the insert back to the arm. Restart needed. test_web_turn 52 passed (1 new).

## 2026-12-19 · Turn voice, hints and the arm path in the 3D table twin (software only, nothing moved)

Operator: "can you give hint and use audio to tell us what to do? and give visualization inside the 3d map trajecotry".

1. Voice and hints (scripts/dashboard/cameras.html, `turnVoice`). Every question of a running turn shows a pop up and is read out (Sound and Pop up boxes). A step a person does by hand is said again after 40 s, twice at most. Each new arm step is said with "keep hands clear", except right after a Continue (that question already said it). The end of the turn is said. Questions already open when the page loads stay quiet. Logic checked in node with stand-in functions (13 checks).
2. Arm path (scripts/grasp_tile.py `note_goal`, scripts/web_motion.py `_paths_view`). Just before a move or traj goes to the motor server, its goal joints are noted on the run (only recorded, wrapped so it can never stop a motion). The status poll turns them into jaw tip mm with the dashboard's own arm model (built in the background, so the poll never waits) and keeps the last 6 runs. This is the path as sent, one motion at a time, not the whole step planned ahead.
3. 3D twin (scripts/dashboard/twin.js, layer "Arm path and turn"). Older runs thin, the newest in its arm colour, the motion going now thick yellow with "going here". The turn route numbered: wall slot, B, F, the hand's free cell, the hand tile out, DH01, the river cell. A pink arrow "You: 7s F → H17" when a person must move a tile (web_turn questions now carry `move`, the run view carries `free`). Rendered in headless Chrome with real cell positions and a fake turn: draws as intended.
4. Tests: tests/test_arm_paths.py 6 new, test_web_turn adds the move and free checks. 100 passed in test_arm_paths, test_web_turn, test_turn_cycle, test_web_motion. 2 failures there come from the test venv missing the `engine` module (maijong-engine), not from this change.
5. Not tried live. The page parts load on a page reload, the Python parts need a dashboard restart.

Venv: the machine rebooted at 13:26 and systemd clears /tmp at boot (`D /tmp` in /usr/lib/tmpfiles.d/tmp.conf), so /tmp/mahjongbot-venv was deleted. scripts/setup.sh installs only requirements.lock and the package itself, not maijong-engine (requirements-maijong.txt, the `engine` module that src/xlerobot_mahjong/player_table.py and others import; its wheel is in ~/.cache/pip). Live YOLO is not needed there: jobs/live_yolo.sh runs it in /mnt/linux-data/edoardo/venvs/mahjongbot-yolo. Checked for the 3D path: held connections pass the run's own log (default_hold), map paths and pose hashes match the twin's manifest for both arms. The path models are now built at dashboard start (start_prefill), not during a run.

2026-12-19, operator "yes": dashboard venv rebuilt at /mnt/linux-data/edoardo/venvs/mahjongbot (requirements.lock via Aliyun, maijong-engine from the cached wheel, project editable). play_table.py --help runs. 165 passed (test_arm_paths, test_web_turn, test_turn_cycle, test_web_motion, test_web_flip, test_hand_shadow, test_next_action). command.txt now uses it (backup command.txt.bak-20261219). jobs/*.sh still name /tmp/mahjongbot-venv.

## 2026-12-19 afternoon · 14:03 turn result, flip landing, no presses, tile pictures (software only, nothing moved)

14:03 turn 163ef11f4490 (real): draw W01 upper 88 s OK, flip (drag) 108 s OK, IDENTIFY failed "readable in 0 of 193 pictures", operator typed 8s, person stood it into H17, then the arm's hand removal (first real run, after its approved dry run 141000) stopped: "the jaws closed to 2110 without a tile between them" (limit 2150, so at most about 6 mm caught instead of 14). The closed wrist picture shows the tile tipped in the jaws. Cause not proven, not changed.

Why the read failed: YOLO saw the standing tile as 8s at 0.81 (14:09 saved frames), standing at (-51.3, 73.2) mm, 14.5 mm from where the turn looked (window 14 mm). The two 12-18 reads failed on the confidence rule (8p 25/25 at 0.40) and the share rule (7s 21/25). Each time the camera's top answer was what the operator typed.

Why the flip lands off: every drag B to F left the tile short by the same amount (flip line up offsets 175741 (-4,-8), 185347 (-4,-8), 192116 (-3,-8), 140454 (-3,-8) mm). stand_tile.drag_aim now aims 8 mm further along the drag (drags of 30 mm or more). The 3.4 mm side part is left uncorrected: on the three real stands the push miss from DH01 would be 4.5, 16.9, 14.6 mm with it, 2.9, 13.4, 11.6 without, 5.1, 14.7, 17.3 before (limit 9). The flips scatter about 13 mm along the push by themselves, so the push can still refuse on some turns. Preflight on the 14:02 frame: all 5 drag flips from B and 3 flips at F still PASS (refusals as before: W32/W33 to F, no tile at B).

Changes (operator: "the discard we dont need to do dry run anymore. just make it run for all the trial without i need to press anything"):
1. Read: window 20 mm, up to 50 pictures, a face counts at 95 % share and confidence 0.35, or 80 % share and confidence 0.6. A 60 % split still asks.
2. turn.json: push_ok and move_ok set with the operator's words (carry_ok_remove was already true). Backup turn_backup_20261219_*.json.
3. Real hand carry and river move runs now pass their "Press c" checks by themselves when "ask before each motion" is off (auto and direct, never for dry runs). STOP still stops them.
4. The person's insert answers itself: the camera must read the whole rack as expected (old hand plus the new tile in the free cell, nothing unsure) and nothing on the flip spot, in 2 readings in a row. A hand anywhere over the rack blocks it. Fake motor server tests show the real gates of the carry and the move passing by themselves with auto (one auto_continue per gate) and dry runs still waiting. Then the page says "Thank you. The left arm starts in 5 seconds. Keep hands clear." and waits 5 s.
5. "One motion per press" and "Ask before each motion" now start unticked.
6. Tile pictures: play_table serves tiles/<face>.jpg from assets/textures/mahjong_scanned. The page shows them in the face question (picture grid, camera guesses first), the rack candidates (H01 to H17 cards), the YOLO box list, over each YOLO box on the image (switch "Our tile pictures on the YOLO image"), and next to tile names in the Next action card, the turn note, the steps and the pop ups. Rendered in headless Chrome with the 14:09 frame.
7. Tests: 212 passed across arm paths, web turn, turn cycle, web motion, web flip, flip flow, stand flow, next action, hand shadow. 3 failures known from before (one confirmed against the old stand_tile.py).
Not yet tried on the real arms: the drag aim, the auto checks of carry and move, the auto Done.

### 2026-12-19 15:30: the 14:51 turn, flip falls, hand push discard (software only, no arm moved)

1. Flip 20261219-145243-flip: the tile did not swing down to hang straight in the ball pinch. It stayed tilted, landed on an edge and fell back face down when the jaws opened. A person stood it up, so the 25 of 25 reading at IDENTIFY was helped. Last 5 real flips: 12-18 17:57 and 18:53 stood (tile hung face to the camera), 12-18 19:21 and 12-19 14:52 fell back, 12-19 14:04 a hand held the tile while it was lowered. So 2 of 5 stood unaided. The waits (hang 2.6 to 3.2 s, on end 1.3 to 2.9 s) do not separate good from bad. Cause not known.
2. Hand removal 20261219-145446-hand-remove stopped at hand_insert's camera look: "the wrist camera does not see both sides of it" (H09 edges at -11.4 and +13.2 mm, 24.6 mm, not counted as one tile, and the second picture lost the +13.2 edge).
3. Built in scripts/web_turn.py: FLIP_TILE passes only when the camera sees the tile standing (STOOD_MIN 5 pictures in 6 s). A tile lying face down near F gives "fell back face down", Try again flips once more, Done means a person stood it.
4. Built: HAND_PUSH = True. A hand tile discard is the hu push of its own slot (hu_push.HuPush, one slot, H05 to H17, plans for every slot with the row standing, slack 0.1 to 3.3 mm). The tile then lies face up about 32 mm behind its slot, near the back row cells DH09 to DH16. It stays there unless it lies within 48 mm of the B to F drag or the flip push (H09 to H14), then the river move takes it on. No push onto a tile already lying there.
5. Open: in a recorded game the flow can not see a tile behind the rack and asks for it on DH01 (tests/test_next_action.py xfail). The dashboard restarted at 15:20 with this code. Tests: test_web_turn 89 passed, test_next_action 32 passed plus the old by hand test, test_web_take 8, test_arm_paths 7.
6. 15:30, operator: "dont lock flip in next action button". The turn's plan no longer needs flip_ok (it was false in state.json after a "no" flip review), and the turn's flip runs its steps by itself. The Flip tab keeps its lock. Hand push slots cut to H05 to H15 (H16 and H17 would land 30 and 19 mm from wall stack W40). Restart needed.
7. 15:34 turn a86d317a69f8: FLIP_TILE refused twice before any motion, "carrying the tile: the gripper would touch something 27 to 29 mm high at (-82, -20) mm". Cause: web_flip.hand_shadow kept every depth point up to 6 mm in front of the hand (HAND_FRONT_MM) as the hand's own, and false trail points 25 to 29 mm high sat at x -94 to -90 in front of H07 to H09. Grown by the 5 mm margin they blocked the carry from B. Now HAND_FRONT_MM = 2. On three live frames the old code refuses exactly as the turn did and the new code plans the -36 deg tile from B to F. tests/test_hand_shadow.py 5 passed. Restart needed.
8. 15:46 turn 3b4e800c9b7a, FIRST real hand push in a turn (run 20261219-154616-hu-left): 8p from H09 face up at (-72.4, 2.7) mm, camera 12 of 12, VERIFY passed, the game recorded it on DH13 (the overhead camera reads that back row cell after all). Same turn: the flip at 15:42 again did not leave a standing tile (camera 0 of 59), a person stood it, the read then saw nothing in 195 pictures and the operator typed 7p.
9. 15:56 operator: the pushed discard blocks the shared spot B for the next draw. next_action.settled now also returns HuBot's discard that lies in B's or F's way (web_turn.blocks_next_turn on its recorded flat_xy_mm), not only the one on DH01. Once nobody claims it, Next action moves it with the left arm (MoveOn, FlatTake) from its cell to DH07 (DH14 is in B's way, so not used for these). Arm model: H09 to H14 landings pick and set down on DH07 at -8 to +8 deg. When DH07 is used or the move fails, a person is asked to put it on DH08, DH16 or DH15 or off the table. Practice turns do the same at once. Restart needed. FlatTake has never run on the real arm.
10. 16:35 run 20261219-163529-handmove-left: FIRST real river move (FlatTake). HuBot's 1m from DH01 (-32.3, 89.8) to DH07: wrist line up 4 mm at the tile and 1 mm at the cell, grip at 2266, completed, the game saw the tile on DH07 at 16:37.
11. 16:40 the game stuck at "Left probably took 9m, they discarded next" although the operator answered Left KONG 11 times: Far had no answer and the flow needs every player ("Nobody else claimed" is a second button). turn_flow.derive now counts the others as no claim once the tile has left its cell and a person named one player's claim. A later discard by another player still stops it. tests/test_turn_flow.py 36 passed. Restart needed. Without restart: press "Nobody else claimed 9m" (N).
12. 16:50 turn ec436d8b8e81, DISCARD_TILE: the push of the standing 2s (run 20261219-165013-hu-left) stopped above the tile with "two corrections both fit the printed layout: -5, +2 and -6, +5" and held the arm for r or h, so the turn waited 11 minutes. The two candidates were the same correction (3.2 mm apart, the "same answer" distance is 6 mm). hu_push.first_registration now counts self consistent answers closer than 6 mm as one and keeps the better line up. On the saved wrist picture it gives -5, +2 at margin 0.103 (limit 0.1, so a near pass). An overlay puts the printed DH01 and DH02 crosses within about 3 mm with that answer, while no correction and the 16:14 correction are about 5 mm off. The 16:14 picture gives the same answer as before. A person pressed h, laid 2s on DH01 and pressed Done. VERIFY saw it at 17:02.
13. 16:55 operator: "in follow the game we dont want to have stopped case. we only want the hubot to do it autonomously or ask human assistance". New web_turn.ReturnsOnRefusal for the push of the flipped tile and the hand push. A refusal while the arm only hovers (line up refused after two pictures, plan or hand clearance refused after the correction, no route for the correction) now goes back to the default position by itself, the way h does. The turn then tries the push once more and after that asks a person: "Try again, or lay 2s from the flip spot face up on DH01 by hand and press Done". The turn's question now shows the real stop reason (it said "The motors hold the left arm here" after h). Stops in contact, tracking stops, the stop button and a failed way back still hold the arm for the operator. Flip, draw and river move runs are unchanged. Not run on the real arm. Restart needed.
14. 17:13 turn 4910c0a0616e, DECIDE: "the draw of 7p is not in the game record yet. The wall changed in an unexpected place (W02)". The right arm drew W03 lower, which is exactly what the record expected. Cause: after "the wall is fine" at 16:56 the flow took the camera's wall reading as its base right when Far's draw from W02 lower was recorded, and the camera still read W02 one tile high until after 16:58. Every later check then called W02 an unexpected change (also at Left's 9s). turn_flow.wall_reading now accepts a stack whose height equals the record's count after the candidate draws. A stack the record still counts full that loses a tile stays unexpected. Also a timing race in tests/test_next_action.py (it read Next action before the flow's next camera step) now waits. Restart needed.
15. 17:40 operator: "yes build the discard after a claim turn, since we did this movement in hu movement then it should be doable". After HuBot's own Pong or Chi it discards from the hand without a draw. Next action now offers that discard to the left arm: it pushes the chosen tile over from its hand slot, face up, with the same hand push as the hu (web_turn.ClaimDiscard, Game kind "discard"). It checks the hand row with the camera against the record first. It picks a copy of the tile in H05 to H15, preferring one whose landing keeps B free. A tile outside H05 to H15 stays a person's job, with the words of the game. A failed push asks the person to retry, or to lay the tile face up by hand and press Done. In the model the gripper passes about 8 mm above the meld tiles behind the hand. Tested in the fake game only (3 tests). Not run on the real arm. Restart needed.
16. 18:05 operator saw after HuBot's Hu on Right's 6s: "Take the 1p off DH01 first ... it already used DH07 and DH14". Cause: an ended hand counts as no recorded hand, so Next action fell back to practice and wanted DH01 free for a new draw. next_action.ended now names the end instead: "The hand is over: HuBot won. Show its hand with the Hu reveal tab (Arm tools and evidence), then press Next hand in Follow the game". A practice turn from the Full turn tab stays open after a hand as before. Suites: next_action 40, web_turn 94, turn_flow 37, hu_push 57 passed. Restart needed.
17. 19:50 operator: "during chi or pong or gang is it possible to push which tiles that is needed to be a group? and then human will help him put it on the inner hubot m side? if the robot spots hu then we can start dual arm hu", then "yes build both, one press hu is fine".
    1. Claim push. Once people have answered HuBot's own Chi, Pong or Kong, Next action offers the claim tiles to the left arm (web_turn.ClaimShow). It pushes each one over face up with the hu's hand push, from the outer end inward, as the hu's left arm does. A tile outside H05 to H15 is left to the person. The next push plans without the tile that was just pushed. A tile this run laid next to the next landing does not count as a stranger (the hu lays tiles side by side too). The flow is told where each laid tile lies (TurnFlow.arm_shown). While the run goes on it records nothing. Afterwards it leaves those tiles out of the discards until they are gone: not seen for 5 s with the cells around them read empty, or 20 s when the camera can not see those cells. A hand over the row keeps them known (tested by hiding them for 7 s). Until they are gone, Next action offers no discard or draw and asks the person to finish the meld. After a restart, the hu offer is skipped when the camera sees no standing tile in the hand row. Next action then gives the person's words: take the claimed tile, the tiles lying face up and any tile still in the rack, and put all of them on the meld cells. The claim is recorded as before, once the claimed tile has left its cell and the rack lacks the tiles. After a Pong or Chi the discard push follows (entry 15). The laid tiles are not kept across a dashboard restart.
    2. One press hu. After HuBot's recorded Hu, Next action offers "Hu with both arms". The page folds the held arms and counts down as the Hu reveal tab's button does. Then web_motion._hu_both_start does all of that button's checks. Before that, if a tile still stands at the flip spot (a win with its own draw), Next action asks a person to stand it in the free place of the hand. Once the reveal has finished, Next action says to press Next hand. If the reveal stopped, it is offered again.
    3. Tests in the fake game: Pong with both 6s in reach, through to the discard. Unit tests for Chi with one tile out of reach, Kong with none in reach, and the hu press. Suites: next_action 44, turn_flow 37, web_turn 94 passed. The page passed only a syntax check, because the dashboard was running. Nothing has run on the real arm. Restart needed.
18. Evening, operator: "for the other people chi pong gang we dont need to put the voice effect. only do this on hubot turn". The other players' Chi, Pong and Kong now only show the pop up. HuBot's calls and every Hu still play their sound. Page reload only.
19. 20:02 operator: "for flip movement in the next action we dont need to press action to let him continue". Turn 2b7a9c3dc7e5, flip run 20261219-200042-flip: every flip step went on by itself except one. At "Tile on the start spot. Press c to let go and rise", the run waited 15 s for a press. Cause: web_flip asks once whenever the jaws close to their width limit ("maybe nothing is held"). The confirmed ball pinch is at that limit (2256), so a good grip almost always asked (relocate grip 2266, stopped_at_limit true). The same rule asks when the green back looks too small. A full turn's flip (web_motion._flip_start with only and auto=True, which only web_turn passes) now sets never_ask: it logs "not_asked" with the prompt and goes on. The wrist camera still lines up on the tile at the flip spot, and the turn's overhead check (Turn.stood) still asks a person when the tile does not stand. The Flip tab keeps its question. Test added to tests/test_web_flip.py, not yet run because the arms were playing. Restart needed.
20. 20:18 operator: "why does hubot dont do the hu movement after saying hu? check the flow right now". Hand of session 20261219_200447: HU_CONFIRMED for HuBot (6s from Right) at 20:16:47. At 20:16:57, Next hand put the hand aside (turn.json became hands/hand_01.json). With no hand on record any more, Next action at 20:17 fell back to practice ("A flipped 1p still stands behind HuBot's hand") and never offered the hu. Follow the game only said "The hand is over" next to its Next hand button. Now after HuBot's win it says "HuBot won. Press Next action: both arms show its hand. Then press Next hand" (turn_flow.derive, hubot_won), the Next action card says the same, and Next hand asks for a confirmation first. A hu with both arms started at 20:18:54 (runs 20261219-201854-hu-left/right). Test added to tests/test_turn_flow.py, not run while the arms moved. The flip change of entry 19 was made after the 20:04:46 restart, so it is not loaded yet either. Restart and page reload needed.
21. 20:25 operator: "we should remove 3s wait for all the movements already it's too slow". The page's countdown before a run now returns at once and only plays the GO sound (cameras.html countdown with seconds 0). That covers Next action, the Hu reveal buttons and the other arm buttons. Kept: AUTO_GO_S 5 s, the wait after a person stands a tile into the hand before the arm goes on. Page reload only.
22. Same message: "when we start hu, do we need to start from torgue off? and can the left and right arm move in parallel to the starting position of hu directly". At 20:18 the folds before the hu took 26 s (20:18:27 to 20:18:53), one arm after the other. Now the hu with both arms starts from where the motors hold each arm (web_motion._hu_both_start: no torque off needed for the right arm, the page no longer folds first). Each arm's run takes its held connection over (default_hold.Holds) and ends held at the pose it started in. Both arms start at the same time when the plan has no door (the cached plan has none). Simulation, job 13 and 14 (jobs/web_dual_hu_default_cases.txt and jobs/web_dual_hu_default_fair_cases.txt, demos/web_dual_hu_sim.py --start-default): from the saved default poses with the real arm lag model, 7 of 7 runs pushed 17 of 17 tiles flat and both arms came back to their start (seeds 0 to 4, lag 0.7 to 1.3, sag, row shift, blind 2 mm), robot time about 123 s, least arm gap 73 to 92 mm. The old folded start with the same settings: 2 of 2, 120 s. Runs without the lag model stop on a collision from either start (the folded baseline too), so that mode is not used as evidence. Tests: web_dual_hu 37 passed. Not run on the real arms. Restart needed.
23. 20:30 operator: "for chi pong kang hubot needs to discard which tiles to make a group first ... both arm doing task in parallel depending on which tiles is closer to who but keep in mind not to let them crash. then after that a person will help hubot to move the group tiles into the M area". The flow already did this with the left arm (entry 17). I built a two arm version (each tile to the arm whose hu share holds it, one run of both arms under the coordinator, mode claim-both), then checked it and turned it off:
    1. Plan check with the arm models (hu_push.plan_slot, the rest of the hand standing). Right arm: fits H01 (slack 3.7 mm) and H09 to H12 (slack 0.1 to 0.7 mm) only. At H02 to H08 its gripper reaches 26 to 30 mm into a standing neighbour, and H15 to H17 are out of reach. Left arm: fits H01 and H03 to H17 (slack 0.7 to 3.2 mm), not H02. The right arm's hu share works only because it goes up from H01 with each lower neighbour already down.
    2. Simulation agreed: the three claim runs that gave the right arm a tile (H04, H03 H05 H06, H06) stopped with "no sideways position fits". Left only claims from its default pose passed 3 of 3 (H11 H12 H13, H08 H09 H14, H07 H15), with nothing else moved.
    3. So HuBot's claim tiles stay with the left arm alone, H05 to H15 (next_action.CLAIM_BOTH_ARMS = False, web_turn.RIGHT_PUSH_SLOTS empty). Tiles outside that range and the move of the group to the M cells stay a person's job. The two arm code stays in place, switched off, with its fake run tests. Parallel claim pushes would need a new way for the right arm to approach a tile between standing neighbours. Tests: next_action 47, web_turn 94, turn_flow 38, web_flip 28 passed, page scripts pass node --check.
24. 21:06, a new hand: HuBot's first hand push (5z from H08) went to a person with "A tile already lies where the push would lay 5z". The saved river record still held DH07 and DH14 from the 17:25 hand, and DH14 lies 11 mm from where H08's push lays its tile. The overhead camera can not see DH09 to DH16, so the record decides there. Fix: next_action.fresh_river empties the river record when a Next action starts in a recorded hand where HuBot has no discard and no meld yet. Test: test_a_river_left_from_an_earlier_hand_is_dropped_at_hubots_first_turn. Still open: DH14 sits on the landing spots of H08 and H09 (11 and 12 mm), so once the arm moves a discard there those two pushes go to a person.
25. 21:16, the H08 push stopped before it touched anything: the wrist camera's first line up won by 0.08 mm, 0.10 needed (best shift -2, -2, the same as the 15:46 H09 push). Today's passes had 0.14 to 0.28. Unchanged, a change was offered.
26. 21:27, after HuBot's Chi (3s 4s 5s on M11 to M13) the game waited for "a clear view of HuBot's rack". The lying meld tiles hide the lower half of H14 to H16 from the overhead camera, and H14 (3p) read 7p in 18 of 20 pictures at about 0.55. Operator: "build the covered slot fix, maybe we can be not this strict". turn_flow.covered: a hand slot with a lying tile 8 to 75 mm in front of it (toward HuBot) and within 17 mm along the row is covered. Reader keeps the face a covered slot last voted clearly, unless it now reads empty, and the page hint names it. A robot draw record carries rack_covered, and turn_evidence.publish puts those faces into its frame's rack before comparing. On the 479 kept pictures of that hand the rule fires only on the meld frames (H14 to H16). Tests: turn_flow 40, next_action 48, commissioning 11 passed. Restart needed.
27. 21:40 to 21:43, the H08 discard push stopped three times on its first wrist line up (margins 0.08, 0.03, 0.08, need 0.10, best shifts -2 -1, -3 -1, -2 -1). The H08 picture is weak each time (standing tiles and jaws cover most of the printed cells), while the answer stays the same few mm. Operator: "fix this. why cant we just do it without aligning everytime for discard tile?". hu_push now remembers every accepted hand slot line up per arm and calibration in grasp_runs/hu_prior.json (filled from today's runs: left 18, right 6). A first line up that is refused then (1) still counts when its best answer is within 3 mm of a correction this arm measured at a slot within 3 of it (its last 5, within 12 h) and its runner up is not, else (2) uses the median of those corrections as a run already reuses the previous slot's, when they spread at most 5 mm, else stops as before. Near H08 the left arm showed two groups, about (1, 1) and (-2, -2). The tile edges in the same wrist picture still set the tile's place along the row. Tests: hu_push 60 (5 new), web_turn 94 passed. Restart needed.
28. 21:56, HuBot won on Right's 6s, and the operator saw no hu button. The 21:54 move of 1p to DH07 lost the browser heartbeat on its way back, so its run stopped with the left arm held, and the move turn waits for that arm (Return or Release) before it ends. The Next action card showed "Now: Move the discard to DH07 · Moving" with the button off. Also, once a turn has ended, the card said "The turn ended." ahead of HuBot's win. Operator: "after hu it should be more direct and just do the dual arm hu directly". Changes (page and wording, restart and reload needed): the card names HuBot's win ahead of an older turn's end, and once the Hu is confirmed in Follow the game the page starts Hu with both arms by itself, once per win, through next_plan and next_start with every check of the press (it looks again every 3 s, 20 times at most, quietly). A stopped reveal is not started again by itself. Log note "auto hu" in next_action.jsonl. Tests: turn_flow 40, next_action 48 passed, page scripts pass node --check.
29. 22:10, operator: "yes build the mp4 recording". Before, the dashboard kept PNG bundles at about 5 a second (only the last 90 s plus the game's evidence with --auto-turns), and arm runs kept stills (video only in flip runs). New scripts/session_video.py, started with every --record-session (off with --no-record-video): H.264 MP4 of the overhead colour, overhead depth (in colour, 300 to 1700 mm), left and right wrist cameras at a constant 10 frames a second, in <session>/video, cut every 10 minutes as fragmented MP4 (a crash loses only seconds), with <camera>_t.jsonl giving each video frame's camera time (time.monotonic, the clock of events.json and the arm logs) and whether it was new. ffmpeg libx264 in its own process at nice 19 and ionice idle, never the GPU encoder. It stops by itself below 20 GB free. Load check with real saved frames at full size for 20 s: ffmpeg 0.5 cores, the dashboard side 0.2 cores, about 1.7 GB an hour for all four (107 GB free on /mnt/hdd now). Tests: test_session_video 3 passed. Restart needed, not yet run live.
30. 22:16, FLIP_TILE refused before moving: the drawn tile lay on B at (-52, 10) turned -34 deg, and every left grip swung the gripper over the standing hand near H07 and H08 (29 to 32 mm high at about (-88, -24) mm). Cause: the right arm swings its base about 47 deg from W01 to B with the wrist roll unchanged, so all 15 draws that day lay on B at -26 to -34 deg, and the most turned ones could not be flipped (15:34 and 22:16). Operator: "just fix it directly now". The right arm's draw to B now sets the tile down as straight as its wrist reaches (web_turn.BUFFER_YAW_DEG 0 through web_motion._start place_yaw to grasp_tile args.place_yaw_deg, plan_place turns the wrist on the carry), and check_place plans the same carry before the grip (carry_plan_check place_yaw_deg). Checks with the real arm models: the right carry check passes from W01 to W06, both layers, landing at -7.3 deg (wrist roll -59 instead of -87 deg at B). The left flip check rebuilt offline from the 22:18 depth picture: the 22:16 tile is refused as it was live, the same tile at -7.3 deg is carried to the flip spot; over 9 landing spots on B, 22 of 27 flips pass at today's angles and 36 of 36 at -12 to +2 deg. Tests: carry_check 6, web_turn 95, next_action 48 passed. The dashboard restarted at 22:29:42 already runs it. Not yet seen on the real arm: the next draw's run log shows place_yaw want and got.

31. 2026-12-19 23:14, hand push discard recorded where it lies. The left arm's hand push laid 5z face up in front of H07 at (−71.3, −47.6), and the wrist camera confirmed it in 12 of 12 pictures. The overhead camera cannot see behind the rack, so the game asked a person to put 5z on DH01, and Next action then planned to carry it on to DH07. Operator: "this movement is not needed". Now the turn gives the game the spot the wrist camera checked (robot_turn.landed(xy), TurnFlow.arm_landed and laid_by_arm). The game records the discard on the nearest free cell of HuBot's (DH15 here) with the real spot, so nobody has to move it and Next action leaves it alone (it is clear of B and F). A discard that lands in the drag from B to F (in front of H09 to H14) still moves on, and so does a drawn tile pushed onto DH01, because the next flip lands there. Replayed on the real 23:14 record: DH15, no move. Tests: turn_flow 41, next_action 50, web_turn 95, commissioning 11. Needs a dashboard restart, not yet run live.

32. 2026-12-20 00:00, a discard on DH01 stays there. Operator: "yes leave it on dh01, ask a person only when needed". No arm carries a discard off DH01 any more (web_turn.KEEP_ON_PUSH_CELL, used by Turn.tidy in practice turns and next_action.settled in the recorded game). Every HuBot turn flips at F, and F overlaps DH01, so the tile must leave before HuBot's next turn. Next action then says "Please take the X off DH01 by hand and put it face up on DH07", naming the first free cell of web_turn.KEEP_CELLS (DH07, DH06, DH08, DH16, DH15, all clear of B, F and both pushes), or "off the table" when none is free. The game notices the tile on its new cell by itself. A hand push discard that lands in the drag from B to F (in front of H09 to H14) is still moved on by the arm. Tests: next_action 50, web_turn 96 (one new, the older move tests keep the arm move on through a fixture), turn_flow 41, commissioning 11. Needs a dashboard restart, not yet run live.

33. 2026-12-20, "Hu" played once only. Operator: "why do we call hu twice? one is during noticing and the second is during starting movement. it should only be done during the first detection". The page played "Hu!" with the win jingle when the game first saw the Hu (callShow), and again when the hu run started (runSounds, the 12-17 rule "the sound effect hu should be at start"). Since the hu now starts by itself seconds later, both played. cameras.html now remembers the time of the last Hu call (localStorage hubot_huCall, so a reload keeps it) and a hu run that starts within 10 minutes of it only starts the lift music. A hu started by hand with no Hu call before it still starts with "Hu!". The sound test button does not count. Page reload needed, no restart.

34. 2026-12-20, H07 in the hu with both arms. Operator: "h07 always fail when left arm hubot try to push it down during dual arm hu movement". H07 is the left arm's last slot and the only one pushed with both neighbours already down (H06 by the right arm, H08 just before). With nothing standing, best_shift placed the gripper nearly centred (bias -3.5 mm, another finger, about 2 mm lower) instead of the +18.5 to +20.5 mm of every other slot. Real runs at -3.5: H07 stayed standing or leaning in 5 of 6 (12-17 22:24, 12-18 18:00, 12-19 20:18, 22:02, 22:43, 23:39, fell at 12-18 18:31). At +18.5 (12-17 17:46, H06 still standing) it fell. Fix: hu_push.SWEEP_ROOM plans a push with no standing neighbour as if the slot the arm sweeps toward still stood (SWEEP_NEAR_MM 10, what a standing neighbour gives), falling back to the open room only when that does not plan. Both planning paths use it: HuPush.plan_push and the fast path hu_fast.plan_lower_push (request field toward). The real left model plans H07 at +18.5 with it (−3.5 without), the same as H08. Logs show hu_plan planned_room. Tests: hu_push 63, hu_fast 41, web_dual_hu 37, settle 14, default hold 17, travel 8, hand insert 6. The dual hu sim never showed this fault (H07 flat in every seed), so it can not prove the fix. Sim job 31 (two seeds) is queued to check the run still completes. Needs a dashboard restart and a real hu with both arms to confirm.
