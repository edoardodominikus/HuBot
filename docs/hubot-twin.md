# HuBot table twin, audit and commissioning plan

16 December 2026. Scope of this pass is offline evidence and observation only. No calibration promotion, physical trial, new inference or automatic game commit.

## 1. Existing system and readiness

| Path | What is established | Missing evidence or connection |
|---|---|---|
| `play_table.CameraDebugHandler`, `player_debug`, `dashboard/cameras.html` | Actual physical dashboard from command.txt. Local token URL, four previews, surface inspection, advisor, optional motion widgets. `play.html` runs the virtual room. `dashboard.py` reviews runs. | The virtual referee sees a dealt wall. Keep its state out of physical observations. |
| `camera_feeds`, `physical_session`, `sync_feedback` | Recorded on hardware. `outputs/integration/combined_1713/summary.json` reports 2,965 accepted, 21 rejected, 2,631 scans, worst arrival spread 79.997 ms. | Host arrivals only. No synchronized dual encoder stream in this session. USB identity needs checking after a cable change. |
| `live_yolo`, `session_scan`, `live_perception`, `overhead_perception`, `stack_height`, `depth_fusion` | One queued worker. Current checkpoint is hubot_with_real3_1280.pt. SAM 3 outlines, not a SAM2 tracker. Existing fusion uses paper scaling and tilt correction. Saved CPU evaluation in `/mnt/hdd/mahjongbot/calib_logs/moge_test/vconf_fused_v2.txt` has 689/696 D435i decisions, 695/696 fused, zero wrong among decisions. | Only empty and double stacks in that subset. `labelled_eval.txt` separately reports 12 discrepancies in 1,440 labels under an index based labeling rule. Reconcile the changing layout manually. No general accuracy claim. No reliable human clearance channel. |
| `RealArmModel`, `motion_guide`, `web_motion`, `grasp_tile`, `layout_register`, `hand_row` | Per arm IK, FK, path screens, wrist alignment, dry reviews, motor replies. In `/mnt/hdd/mahjongbot/grasp_runs`, 20261216-141706-grasp (right) and 200518-grasp (left) report tile moved. 202150-flip returned to rest. | These logs establish physical operation, not independent placement or repeatability. 162802-grasp rejected W01 registration. 200413-default-right timed out. 201448-hu-left stopped on H05. Verify new trim, actual jaw contact and placement separately. |
| `game_state`, `commissioning`, `practice_strategy`, `turn_evidence`, `table_advisor`, `claim_observation` | Implemented event replay, stable scans, public state, Taiwanese 16 tile response choices, shanten and improving tiles. `hand_advice` is a separate live rack estimate. | Physical observations require review. Special hands, ting, pass locks, added and concealed Kong, human priority and attribution need adjudicated fixtures. |
| `collaborative_turn`, `execution_supervisor` | Offline sequential task and verification checks. Supervisor supports explicit local evidence and a whole table reservation. | Default dashboard supervisor has no transport. WebMotion has its own operator gates and watchdog. These are separate paths. No proven supervised autonomous turn or ten turn streak. |
| `connected_sim`, `demos/connected_hu.py`, `demos/player_contact.py` | Simulated kinematic tiles and MJCF contacts, separate belief and truth. See `outputs/connected_sim/hu/nominal_v15/report.json` and packed v15c. Earlier simulated refill failure in `outputs/integration/turn24.jsonl`. | Friction, bounce, tip compliance, actual parked peer and joint sag remain risks. No live predictive clearance certificate. |

No subsystem above has established physical reliability for a complete game. Earlier November audits and the December 13 milestone predate the installed maps and later motion work.

## 2. Active inputs and rollback

Versions below are SHA256 prefixes. Check the full digest before use. The active selection is by `real_arm_model.calibrated_map` and the explicit dashboard arguments. No candidate directory is searched by date.

| Input | Version and evidence |
|---|---|
| `outputs/lack_d435i/table_20261214_170338_034161/marker_pose.json` | fba8b480d16136a1. Marker 0, DICT_4X4_50, 96 mm. 30 samples, RMS 0.0944 px, maximum corner shift 0.351 px. Lens in table mm (−465.016, 77.192, 371.244). The file flags arm offset unverified. `stand_setup.json` still names a November pose. Never use it to replace this survey. |
| `outputs/integration/d435i_factory_20261214.json` | 7478b45e3121beb6. Serial 244222072754. RGB 1280 × 720, native Z16 848 × 480, 1.0000000475 mm per unit. Factory transform, no independent RGB to depth residual series found. |
| `configs/wrist_camera.json`, `wrist_camera_right.json` | a751765ff07fc820 and 6a01011de88dbd18. Sonix 1280 × 720 with five distortion coefficients each. 25 views each. Reprojection RMS 0.4025 and 0.4671 px. Configured left USB 9.3.1, right 9.3.3. The December 13 recording used different paths. |
| `configs/real_joint_map_calibrated.yaml` | 991c32190c640842, M3 balanced installed 14:00:04. Left base mm (−255.79, 188.65, 10.11). Servo bc6e90535b4b4c30, motion 47b84adc92510a75. `outputs/calibration/left/fit_20261216-132738-dry/report.json` recommends M3. |
| `configs/real_joint_map_right_calibrated.yaml` | a0c7230381eef97e, M3 balanced installed 12:59:20. Right base mm (−252.22, −185.16, 9.45). Servo e105ff99110d9e86, motion 5796c4cfcc441cdd. The nested fit supersedes the inherited December 15 note. `fit_20261216_balanced/candidate.yaml` is labeled candidate but its values match the installed map and run logs. The separate `fit_20261216_tool/report.json` recommends against installation on marker and wall errors. |

Servo and hardware files live in `hardware/configs` under `calibration/so101_{left,right}.json`, and `{,right/}hardware.json` and `motion.json`. Both servo digests match. Original maps, right backups and `real_arm_corrections.yaml` remain intact. Do not add the old left correction to the fitted base. The controller has a legacy fallback. The twin must withhold invalid arm models. The December 14 audit limits predate subsequent profile changes. Saved poses are historical.

| Fit evidence in mm | n | mean | median | p95 | maximum |
|---|---:|---:|---:|---:|---:|
| Left marker |38|2.90|2.50|5.08|11.56|
| Left low validation |6|2.40|2.53|3.84|4.12|
| Left wall |1|5.00|5.00|5.00|5.00|
| Right marker cross validation |unknown|unknown|1.80|unknown|unknown|
| Right low validation |unknown|unknown|2.80|unknown|5.10|
| Right wall |unknown|unknown|2.20|unknown|4.20|

These are camera and reference fit statistics. Independent TCP translation, rotation, backlash, repeatability and physical jaw accuracy remain unmeasured for both arms. Base rotation follows the MJCF convention with no fitted yaw field. No additional gear correction is documented. The left jaw attachments in the simulator need physical confirmation.

## 3. Transform contract

Table origin is marker center. X points away from HuBot, Y to its left, Z up. Use mm externally, metres in RealArmModel, radians internally. Column vectors below. `Survey` already incorporates TABLE_TO_MARKER.

```text
native (u,v,Z16) → K_depth inverse × scaled Z → depth optical mm
    → R_factory (column major) × p + 1000 t_factory → RGB optical mm
    → R_registration transpose × (p − t_registration) → table mm
RGB pixel → undistorted ray → measured depth or explicit support plane → table mm
printed (left, inward) → (inward − 275, 275 − left) → registered sheet cells
servo reply → sign × (raw − calibrated zero) × 2π / 4096 → named MJCF joints
    → body FK + fitted base → fixed tip, moving jaw and wrist mount → table mm
    → wrist optical pose × fit correction → distorted wrist projection
```

Homing is already reflected in returned counts. Never subtract it again. Use `stack_height.Registration` from the same fusion result, including its print corrections. A changed fit invalidates projection caches. Refuse incompatible resolutions. Crop and resize require transformed intrinsics or inverse pixel mapping before use. A monocular box alone supplies no metric range.

## 4. Shared state, dashboard and event boundary

Use a versioned read model with session, observation key, monotonic source times, calibration manifest, table frame, observed inputs, estimated objects and robot FK, separately confirmed game state, intended task, authorization evidence and nullable prediction. Every estimate needs source, time, units and a reason when missing. Keep full camera data out of JSON. Use immutable result references, a bounded binary cloud cache and an exact frame token. The existing local camera page owns orbit, inspection and overlay. It must never refresh a motion lease by observing state. The controller remains authoritative. A future controller consumer must validate the same snapshot version and freshness before planning.

A tile track holds an ID, class evidence, pose or unknown, dimensions, zone, layer, supporting pixels, spread, visibility, last observation, ownership and role. Separate a physical track from a printed slot. Preserve occlusion, expire to unknown, and require evidence for removal. Do not assign faces to buried tiles. Treat planned, encoder, independently observed and simulated poses as separate fields. Keep saved audits out of live frames.

For human turns, compare a confirmed baseline to three distinct ordered clear views. Match old tiles first. Reject moved discards, inconsistent class, overlapping boxes, gaps and changes of multiple slots. Attribute by surveyed row and motion evidence, never solely by expected seat. Shared DX, incomplete coverage and conflicts need operator confirmation. Reuse `public_discard`, `table_advisor` and `ClaimObserver`. Commit only reviewed events through `turn_evidence.publish`. After each confirmed discard display legal Pass, Chi, Pong, Kong and Hu choices from `commissioning.decision` and strategy separately. Collect an explicit response per eligible seat tied to the discard ID, adjudicate with the rules engine and record the winner or confirmed passes. A timer cannot resolve claims. Handle flowers and replacements before normal draw. Verified game state must never depend on simulated hidden tiles.

## 5. Dual arm plan, order and estimates

Estimates are engineering days for one developer after prerequisites, excluding operator availability and hardware rework.

| Phase | Estimate | Deliverable and dependency |
|---|---:|---|
| 0 and 1 | 2 to 4 | Audit, replay, shared projection, controller feedback, dashboard. Need independent survey, wrist attribution and actual telemetry for commissioning. |
| 2 | 2 to 4 | Persistent tracks, coverage masks, observed walls, occlusions, confidence and removal evidence. Need labeled multi view sequences. |
| 3 | 3 to 5 | Automatic event proposals first, then confirmed turns and priority tests. Need marked seats, reviewed passes, human occlusion and claim fixtures. |
| 4 | 5 to 10 | Sequential ordinary play. Recheck both IK paths with real peer and payload, reserve table, draw at W01 with right, verify buffer, left flip and identify, insert, select and verify discard, refill and park. Mirror only where reach and grasp are validated. |
| 5 | 3 to 6 in parallel | Separate MuJoCo shadow and predictive copies. Load only observations. Sweep uncertainty and test finger, peer, wall, table and neighbor contacts. No motion authority. |
| 6 | 4 to 8 | Bounded storage, failure replay, repeated trials, ten turns and demonstration rehearsal. Depends on observed placement and supervised recovery. |

Use `CollaborativeTurn` dependencies and the existing coordinator. Compare both arms for each target using whole path joint margin, jaw alignment, clearance and need for a transfer. One workspace owner until verified release and park. On failure keep the reservation and reconcile. Concurrent execution requires validated joint trajectories for both arms. Separate upper and lower draws, then flip, insertion, discard, flowers and meld operations. An acknowledged command cannot advance a turn.

## 6. Commissioning

1. Replay hashed recordings, inject mismatches and prove no serial, subprocess, command or sensor acquisition in replay. Compare measured marker pixels to projections. Survey independent points at corners and stack heights and compare RGB, depth and both wrists. Record mean, median, p95, max and signed bias separately per arm, region and height.
2. Verify joint identity, signs, homing, mechanical limits, base heading and tool attachments against current hardware. Compare encoder FK, commanded poses and independent jaw landmarks over repeated approaches in both directions. Report orientation separately. Freeze and archive every accepted file with hashes and rollback copies.
3. Label public transitions, empty, single and double stacks, real identities, occlusions and hand entries. Count misses, duplicates, wrong players, false commits, ID switches, position and yaw errors. Compare every legal set and priority against adjudicated games.
4. Benchmark producer rates, host skew, capture to display latency, redraw FPS, CPU, GPU, VRAM, RSS, disk rate and servo timing under supervision. Targets are 20 to 30 Hz telemetry, 10 Hz semantics, 5 to 10 Hz clouds and 30 to 60 FPS interaction. The current fusion worker period is 2 s. Dashboard polling cannot raise it. The external volume had 81 GB free at 96% used, the data HDD 209 GB free. Keep continuous recording off until retention, space and write throughput are verified.
5. For a specifically approved supervised trial require legal state, resolved claims, fresh calibrated target and both encoders, verified park, independent stop, human clearance, validated trajectory, reservation and local approval. Verify source change, grasp, destination identity and neighbor stability on fresh observations before commit. Log every failure, intervention and recovery. Repeat G0 through G8 in the project progress ledger. No gate is promoted by a render.

## 7. Open the recorded table

Run this from the repository root on the workstation. Open the local URL printed by the existing camera dashboard. This review uses stored images, detections, model outputs and motor replies. It does no new model inference. The installed Python environment is under `/tmp` and may need to be replaced after a reboot.

```bash
OPENBLAS_NUM_THREADS=1 .venv/bin/python -u scripts/play_table.py \
  --camera-debug --review-session outputs/integration/combined_1713 \
  --grid-registration outputs/integration/d435i_factory_20261214.json \
  --twin-perception /mnt/hdd/mahjongbot/calib_logs/moge_test/labelled.json \
  --twin-profile right hardware/configs/right/motion.json.bak-20261216-220635-stream100 \
  --twin-run /mnt/hdd/mahjongbot/grasp_runs/20261216-201448-hu-left/events.json \
  --twin-run /mnt/hdd/mahjongbot/grasp_runs/20261216-141706-grasp/events.json
```

1. Open **Table twin** and choose **Saved fusion frames**. Select `803327816262622`. Toggle Native depth, MoGe 2 and Fused separately. The frame contains 5,193, 9,592 and 9,695 displayed points respectively. The 63 YOLO candidates have no independent identity labels. Use **RGB overlay** to compare the marker, boxes and printed zones to the actual image.
2. Drag to orbit, hold Shift and drag to pan, scroll to zoom. Select a tile, wall slot, joint or TCP to inspect its evidence. **Calibration and residuals** shows the file inventory, camera models and projection checks. **Game and strategy** separates proposals from confirmed history. Missing evidence stays unknown.
3. Choose the left controller log. Event 37 withholds the wrist image because of its 151 ms offset. Event 55 shows the recorded H05 clearance stop. Choose the right log and **Right wrist** at events 20 and 36. Compare the reply path and command ghost. The timeline counts from one. Separate logs are never superimposed on an unrelated overhead observation.
4. The right controller log uses the saved motion profile with hash prefix `5796c4cfcc441cdd`. The installed right profile changed on December 16 at 22:06. The new hash starts with `506d04b902410154`. The replay option reads the matching backup without installing it. For a camera only review omit both `--twin-run` arguments and `--twin-profile`. The perception archive is optional. Stop the review server with Ctrl+C.

### What is connected

The camera page loads `dashboard/twin.js` only as an observer. `table_twin.TableTwin` reads matching results already produced by the dashboard or saved by the recorder. `twin_geometry.Calibration` binds the survey, factory geometry, installed arm maps, model and related files. `twin_objects` associates table observations. No twin request opens another bus, starts a detector, refreshes a motion watchdog, commits an event or authorizes a command. The existing diagnostic grasp preview now checks the map it actually uses and retains the fitted base when installed. Historical fixtures use their matching archived map.

All routes below use GET relative to the local room URL. A snapshot has schema `hubot.table.v1`, frame `table_mm`, calibration version, source session, mode, warnings and `motion_allowed=false`. Source clocks are local monotonic times. Run time belongs to the selected log. The structured state is a read model. The controller does not yet consume it for execution.

| Route | Evidence |
|---|---|
| `twin/index` | Calibration manifest, available archives and controller timelines |
| `twin/frame/<bundle>` | Recorded bundle, matched perception and any confirmed event at or before that observation |
| `twin/live`, `twin/fusion` | Existing sensor buffers and completed perception outputs. The fused view may be older. Inspect the source times and warnings. |
| `twin/arms` | Latest measured tool poses when `--twin-feedback` is enabled. Unavailable during replay. |
| `twin/audit`, `twin/run/<log>/<event>` | Historical counts or a separate logged event. Route indices start at zero. |
| `twin/cloud/<asset>` | Little endian float32 XYZ in mm, 12 bytes per point. Read successive blocks in the order of the snapshot's cloud counts. |
| `twin/rgb/<asset>`, `twin/left/<asset>`, `twin/right/<asset>` | JPEG for the matching token. Wrist images have their own tokens. Refresh the snapshot when a bounded cache entry expires. |

By default live feedback uses existing controller replies or supervisor samples. Section 13 describes the optional continuous display. Data older than 500 ms is withheld. A camera overlay requires a preceding sample within 80 ms. These checks use host timestamps. They cannot establish physical synchronization or detect a remounted camera. A missing arm remains absent. The visualization uses separate MuJoCo FK models and selected collision boxes. Lines connect available replies and can miss motion between samples. The tip gap comes from model geometry. Independent jaw observations require a matching validation report. Predictive simulation remains empty.

IDs persist only over the sequence inspected. Rewinding or skipping more than one second resets association. Ambiguous matches break continuity and a missed detection gives no removal evidence. A discard proposal needs a unique changed slot and stable evidence before and after the change. A printed row suggests a seat. The advisor requires reviewed evidence to assign the player and advance the game. Human motion attribution, clearance, long term identity and automatic commits remain open. Neither a provisional surface point nor an inferred support plane specifies a validated grasp.

New recordings with the twin calibration attached retain its version. The older recording lacks a complete hardware manifest. Archived model outputs were joined by frame ID and lack input hashes. The dashboard flags these limits and the different saved detector checkpoint. Changes to files covered by the manifest invalidate the loaded twin. Actual mount and tool changes still need inspection.

## 8. Reproduce the measurements

The batch report (`outputs/integration/twin_20261216.json`, lab computer only) lists all sampled frames and both log hashes. The [progress ledger](reports/HUBOT_REAL_WORLD_PROGRESS.md) summarizes results. Choose a fresh output path for each run.

```bash
PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 .venv/bin/python -m scripts.verify_twin \
  outputs/integration/combined_1713 outputs/integration/d435i_factory_20261214.json \
  /tmp/twin-new.json --archive /mnt/hdd/mahjongbot/calib_logs/moge_test/labelled.json \
  --twin-profile right hardware/configs/right/motion.json.bak-20261216-220635-stream100 \
  --run /mnt/hdd/mahjongbot/grasp_runs/20261216-201448-hu-left/events.json \
  --run /mnt/hdd/mahjongbot/grasp_runs/20261216-141706-grasp/events.json
```

The sample is the first 24 scanned bundles outside the archive and all 60 archive frames. Of those 60, 52 had retained YOLO candidates. Median binary cloud payloads were 64,092 and 298,386 bytes. Build times include CPU geometry and JPEG encoding. They exclude network transfer, rendering, model inference and motor communication. Printed grid preprocessing came from the original survey. Reprojection against the marker cannot validate depth or TCP accuracy across the workspace.

The offline regression run passed 226 tests and 6 subtests. It covered replay isolation, invalid inputs, calibration and time mismatches, wrist association, cache expiry, read only routes, mock feedback, synthetic discard proposals and existing game and motion checks. A local HTTP review and a JavaScript canvas harness exercised real recorded data. The follow up browser measurement is below. No live hardware test was performed.

## 9. Camera and encoder evidence

The existing supervisor keeps the latest 192 samples per arm. The recorder and viewer look up the most recent position reply preceding RGB arrival. The camera and joint pairing window is 80 ms. For WebMotion replies logged to two decimal places, the full 5 ms clock rounding allowance must fit on both sides. A command alone cannot supply a measured pose. Live FK disappears above 500 ms of age. **Execution evidence** lists paired and missing arms, source timestamps and camera spread. These are host arrival times. Physical exposure time and servo latency remain unknown.

A calibrated recording stores the matched arm samples in each eligible bundle's `feedback.json`. The bundle includes a digest. On replay the viewer checks the session, calibration, RGB digest, time and device routing before using that evidence. Missing feedback stays missing. Archived single arm logs remain separate from the RGBD timeline. The viewer only reads buffered evidence. Section 13 describes the optional WebMotion readers and how they yield each serial port.

### Independent tool center point checks

Use a completed calibrated recording with matching feedback. Select stationary frames where the actual fixed jaw tip is visible. Review landmarks without looking at FK or the command target. Save a JSON object with `session` and `version` copied from the recording's `id` and `twin_version`, plus an `observations` list. Each observation includes the following fields.

| Fields | Meaning |
|---|---|
| `bundle`, `arm`, `rgb_sha256` | Numeric bundle ID as a string, left or right, and the digest from bundle.json |
| `reviewer`, `stationary` | Reviewer identity and boolean true after independent stationarity review |
| `method` equal to `rgbd`, `fixed_tip_px` | Original 1280 × 720 image coordinates [u, v] of the fixed jaw landmark |
| `method` equal to `external_survey`, `table_mm`, `stamp_ns`, `instrument`, `reference` | Independently measured XYZ in the table frame with a matching host monotonic timestamp and measurement provenance |
| Optional `rotation` for the external survey | A proper 3 × 3 rotation from the gripper frame into the table frame |

Choose one method per bundle and arm. Use a new report path.

```bash
PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 .venv/bin/python -m scripts.validate_tcp \
  SESSION outputs/integration/d435i_factory_20261214.json LABELS.json NEW_REPORT.json
```

RGBD requires a valid surveyed marker, at least 10 native returns within four RGB pixels, and a depth spread of at most 5 mm between the 10th and 90th percentiles. Mixed surfaces are rejected. This observation shares the overhead survey. Only the external method can test against separate metrology and supply orientation. Signed bias is observed position minus FK. Check rejects, sample counts and individual residuals before drawing conclusions.

Add `--twin-tcp NEW_REPORT.json` to the matching recorded review. The camera dashboard shows the observed point in pink and the line to FK. The report checks its bundle digest and FK against the replay. A synthetic fixture reproduced a 5 mm offset. A separate geometry test reproduced a 90 degree rotation. Both physical arms still need real reference measurements.

## 10. Turn proposals, declarations and supervision

1. The advisor observer reads already completed detections even with the page closed. The saved detection key selects the exact camera bundle when the worker also supplies newer preview frames. No extra inference runs. Replay builds history in the order frames are inspected.
2. **Game and strategy** shows three clear scans before and three after a change. A discard needs metric support, one consistent face and track, and at most 6 mm of movement. The observer can bridge a brief unknown cell for up to one second between clear views. It resets after a backward jump, excessive frame gap, model change or confirmed sequence change. A draw proposal needs a change of one layer at the expected wall end. An offered tile disappearing may indicate a claim. These observations cannot identify an unseen player.
3. An unresolved surface change goes into a separate review list with its supporting scans and face readings. An alert can bridge up to one second from the first unknown frame. Review alerts carry no turn or authorization. The last 32 alerts and 32 proposals are retained. Replay cannot establish clear human access, actor identity or concealed hand legality.
4. In **Advisor**, the local reviewer records a response for each of the three other seats. Each selector starts empty and belongs to the specific discard. HuBot can pass or follow its selected engine response. Hu has priority, with ties resolved by the installed engine's seat order. Pong and Kong outrank Chi. Conflicting declarations, missing responses or a result inconsistent with the visible board block publication. The reviewer must check human declarations, including hidden hand legality. No elapsed time counts as a pass.
5. **Execution evidence** displays the planned arm order, pending claims and blockers. The local `SupervisedTurn` adapter binds a task to a separately approved supervisor plan and exact observation. It checks game history, both fresh arm replies, marker alignment and the initial wall layer. It advances only after a matching completion receipt, return to surveyed park and three new station observations. The mock test exercised right arm delivery to the buffer, left arm flip, insertion, discard and refill. A trusted local process still has to provide validated paths, station evidence and explicit approvals. The default viewer has no such transport. The adapter does not publish physical events by itself.

## 11. Browser and temporal replay measurements

The browser report (`outputs/integration/twin_browser_final_20261216.json`, lab computer only) uses Chrome 147 in headless mode with GPU rendering disabled. It loads the camera dashboard, moves the orbit through the canvas pointer handler and measures 120 samples after 15 warmup frames per setting. The 953 × 590 canvas was ready in 3.95 seconds. The benchmark uses saved observation `803327816262622` and the installed profile manifest `9c5de4d3c34a5203`.

| Layers | Redraw FPS | Median interval (ms) | p95 interval (ms) |
|---|---:|---:|---:|
| Native depth | 60.01 | 16.7 | 18.91 |
| Fused | 59.49 | 16.8 | 18.91 |
| Native, MoGe 2 and fused | 51.00 | 16.7 | 38.11 |

These are cached scene redraw speeds. They do not measure the live camera rate, model latency, cloud rebuild rate or motion controller timing. The standalone viewer (`outputs/preview/HuBot-3D.html`, lab computer only) remains an earlier offline snapshot. Use the camera dashboard for the updated review tools.

```bash
PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 .venv/bin/python -m scripts.benchmark_twin_browser \
  outputs/integration/combined_1713 outputs/integration/d435i_factory_20261214.json \
  /mnt/hdd/mahjongbot/calib_logs/moge_test/labelled.json /tmp/twin-browser-new.json
PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 .venv/bin/python -m scripts.verify_turn_watch \
  outputs/integration/combined_1713 outputs/integration/d435i_factory_20261214.json \
  /tmp/twin-turns-new.json
```

The full recording audit (`outputs/integration/twin_public_changes_20261216.json`, lab computer only) covers all 2,631 scanned bundles in `combined_1713`. Median camera arrival spread was 45.75 ms and p95 was 78.21 ms. The archive contained no synchronized arm samples or confirmed events. There were three uncertain changes and zero turn proposals. These observations have no ground truth labels. They cannot establish recall or precision.

| Last supporting observation | Cell | Review finding |
|---|---|---|
| 803405971654077 | DR06 | Cleared after three 6f readings |
| 803607111142393 | DR08 | Cleared after three 4p readings |
| 803607919600194 | DL06 | Occupied with conflicting 1f, 6f and 6f readings |

The earlier 4 pixel radius around box centers often yielded fewer than 15 native depth points. The viewer now samples a 6 pixel radius and keeps the original minimum and spread checks. The separate fixed tip validator uses its own landmark test. The last two transitions are covered by a recorded regression test. Positive turn proposals and task completions have only been verified with constructed fixtures. The extended regression suite passed 239 tests and 6 subtests.

## 12. Assigned discard rows

The agreed layout has 72 marked cells. The advisor, row classifier and twin use the same assignments in `scripts/discard_layout.py`. View the recorded example (`outputs/preview/hubot-discard-rows.png`, lab computer only) or append `#rows=803363738254851` to the local replay room URL from section 7. The viewer reads two preceding detector observations and the requested frame. Choose **Game and strategy** to inspect the supporting observations. Select a colored cell to check its assigned player and table coordinates.

| Printed cells | Assigned seat |
|---|---|
| DH01 through DH16 | 0, HuBot |
| DR01 through DR16 | 1, Right |
| DF01 through DF16 | 2, Far |
| DL01 through DL16 | 3, Left |
| DX01 through DX08 | Shared overflow, manual attribution |

The observed seat comes from the printed cell. Turn order is a separate consistency check. The assignment assumes each person uses their own row. It cannot identify a person who reaches across the table. A stable tile already in a cell appears in `discard_board`. Only a change from clear to occupied can count as a new discard.

The optional `--auto-human-discards` mode belongs to the live recording advisor. It defaults to off. It needs the existing live detector, calibrated RGBD capture and an empty grid reference. Replay rejects the option. Loading the viewer or sending a browser request cannot turn it on. The operator still establishes the hand, confirms draws and adjudicates claim declarations.

After a confirmed turn enters `awaiting_discard`, the observer checks three baseline scans, one newly occupied assigned cell and three stable supporting scans. It checks the original RGBD evidence, marker alignment, detector identity, raised surface, earlier discard locations, rack, flowers and game sequence. Uncertain observations, missed evidence, an unexpected seat or shared overflow require manual review. A validated event enters the normal game log with `confirmed_by` set to `automatic assigned row` and the evidence stored under `row_evidence`. The game then enters `awaiting_response` and calculates HuBot's legal actions. No pass or claim is inferred from a row or a timeout. No motor command is sent.

The three recorded observations (`outputs/integration/twin_discard_rows_20261216.json`, lab computer only) consistently showed 4p at DR08, assigned to Right. The minimum recorded face confidence was 0.8549. The tile was already present. This archive uses a previous detector checkpoint and lacks a live game history. It validates row assignment only. Tests with constructed evidence covered each human player, the claim window, duplicate prevention, wrong rows and shared overflow. Physical automatic acceptance remains untested.


## 13. Both end effectors in the live viewer

Open the offline preview (`outputs/preview/dual-tcp.png`, lab computer only). It combines a recorded table scene with simulated feedback from separately archived joint readings.

On the next approved live WebMotion launch, add `--twin-feedback` to the existing dashboard arguments. Keep the calibrated pickup check and audited arm snapshot. Leave `--joint-feedback` off. The new option defaults to off. A standalone HTML snapshot or an earlier dashboard process cannot receive this feed.

1. Open **Table twin** and choose **Orbit**, **Top**, **Side** or either base view. Enable **Left arm**, **Right arm** and **TCP**. Blue marks the left tool and orange marks the right. Each white point marks the fixed jaw tip. The colored point marks the moving jaw. The bar shows XYZ in table millimetres, tip separation, sample age and source. Select an arm in the inspector for orientation, joint readings and limits.
2. The viewer requests the latest readings up to 20 times per second while visible. Each arm expires separately at 500 ms. A missing jaw reading hides the moving finger and gap. The fixed tip can be calculated from the other five joints. A jaw reading alone cannot refresh an older arm pose. Brief gaps can occur during a controller handoff.
3. The latest arm positions can be newer than the table geometry. RGB, depth and wrist projections keep the image timing checks. Recording uses complete feedback from the preceding 80 ms, including the jaw. These times use host clocks. The tip positions come from calibrated forward kinematics. Independent validation still requires measured landmarks.

Each idle arm has a torque off reader. Before WebMotion takes its port, that reader must exit cleanly and the port must pass the busy check. The other reader continues. During a command the adapter copies the existing controller reads into a nonblocking pipe. Between commands the same controller can read positions while waiting for input. It yields to a pending command. An unverified controller exit prevents automatic reconnection. The viewer cannot send commands, renew a control heartbeat or provide supervisor authorization.

Chrome tests used mock feedback and a recorded scene. Physical refresh rate, controller timing under load, handoff behavior on hardware and independent TCP error remain unmeasured.


## 14. Follow the game

See the panel (`outputs/preview/follow-the-game.png`, lab computer only). Start the dashboard with `--auto-turns` ([command](reports/HUBOT_CAMERA_RUNBOOK.md#follow-the-game-17-december)). It replaces `--auto-human-discards`, which still works alone. The twin shows the same status under **Scene summary** and **Game and strategy**.

### What happens by itself and what needs a person

| Event | Recorded when |
|---|---|
| A human draws | The expected wall tile is gone, or the player's own discard proves it |
| A human takes a flower or Kong replacement | A tile is gone from the W40 end |
| A human discards | One new readable tile lies in that player's own row, during their turn |
| HuBot draws, shows a flower, discards | Its rack and flower row changed by exactly that tile, and the discard is the one the engine chose |
| Nobody claimed | A person presses **Nobody claimed** or the N key |
| Pong, Kong, Chi, Hu | A person presses the claim, and the tile has left its cell (Hu needs a checked hand) |
| A tile in a shared DX cell | A person names the player |

HuBot's own answer is filled in by the engine. Competing claims follow `claim_review`: Hu first (closest seat), then Pong or Kong, then Chi. "Nobody claimed" stays open until the next person draws, so a late Pong can still be entered. If the tile disappears first, the page asks who took it and suggests the player who discarded next.

### How it decides

1. `turn_flow.Reader` votes over the last six detector results (about 1.2 s). Four must agree and no other answer may appear twice. Printed cells are removed by the paper check. A real tile needs 7 to 19 mm of height and a picture that differs from the print.
2. `turn_flow.derive` compares that table with the confirmed game and returns the legal events that explain it, a question, or a disagreement. It has no files or clock, so every rule is unit tested.
3. The same answer must come twice in a row. Then `turn_evidence.publish` checks the hashes, the legality and the claim answers again and adds the events to `turn.json`.
4. People may be up to several turns ahead of the answers. The events are then recorded in order.
5. The wall is compared with the counted wall. A change in the wrong place stops the flow with a message. **The wall is right, continue** accepts the wall as it lies.

### When something is wrong

1. **Wrong tile?** corrects the face while the tile is on offer. The first reading stays in the history.
2. **Type a tile** enters a tile the camera can not see, for example DR09 and 5p.
3. **Take the answers back** clears the answers for this discard.
4. **Next hand** stores the finished hand in `hands/` and waits for the next deal. **Give up this hand** does the same with an unfinished one.

### HuBot's task

`turn_bridge.task` turns HuBot's decision into a plan: source, suggested arm, rack places and destination. The button **Fill in the pick form** copies a wall tile or a claimed tile into "Pick a tile". It starts nothing. `turn_bridge.refresh` creates the `SupervisedTurn` for each HuBot draw once every earlier claim is answered. A task still needs an approved supervisor plan, as described in section 10, and `motion_allowed` stays false.

### Test it without the table

```bash
export PYTHONPATH=src:. PY=.venv/bin/python
"$PY" scripts/simulate_turns.py --hands 5 --noise real            # whole synthetic hands
"$PY" scripts/replay_live.py --port 8799 --out /mnt/hdd/mahjongbot/auto_turns/try1   # the page with recorded frames, type "tile"
```
