# HuBot camera and calibration checks

Run in Bash from the MahjongBot root on the physical machine. These steps do not authorize a motor command. Begin with both arms stationary, supported and torque off. Keep the D435i fixed. Avoid other camera clients. Use one shell for the variables below.

## 1. Preview

```bash
export PYTHONPATH="$PWD:$PWD/src"
export PY=/tmp/mahjongbot-venv/bin/python
mkdir -p outputs/commissioning
export RUN="$(mktemp -d "$PWD/outputs/commissioning/run.XXXXXXXX")"
export SESSION="$RUN/capture"
printf '%s\n' "$RUN"
ls -l /dev/v4l/by-path/
"$PY" scripts/play_table.py --camera-debug
```

Open the printed Camera debug URL on this machine. Expect four changing images, recent host arrivals, distinct nodes, nonempty native depth and marker 0 with a yellow table outline. Verify each wrist by showing a card to that lens separately. Check the full black marker is visible. Compare physical edges and axes. Stop if labels swap, frames freeze or devices are missing. Ctrl+C releases the cameras. The URL changes each start. No YOLO job starts here.

### If the RGB feed times out

Close the server with Ctrl+C. From the project root run the read only load check.

```bash
/tmp/mahjongbot-venv/bin/python -m scripts.check_camera_load | tee "$RUN/camera-load.log"
```

It tests all feeds at 15 requested fps first, then 30 if needed. If both fail it isolates RGB, depth and wrist combinations. Each sample runs for 12 seconds after startup. The check requires no retries, at least 5 measured fps and no observed frame age of one second or more. This is a diagnostic screen only. Check usb_speed_mbps for the D435i and retain the log. The website now defaults to 15 requested fps. Use --camera-fps 30 if that profile alone succeeds.


Stop the previous preview and calibration processes with Ctrl+C in their terminals. Start the updated preview. Look for rgb receiving frames followed by depth and each wrist. Failed readers retry automatically. If it stalls, run these separately and stop each with Ctrl+C before the next. Use the first failing combination to isolate the conflict. Check ownership of the current camera node with fuser -v /dev/video4 if still assigned to RGB.

```bash
"$PY" scripts/play_table.py --camera-debug --camera-set rgb
"$PY" scripts/play_table.py --camera-debug --camera-set rgbd
"$PY" scripts/play_table.py --camera-debug --camera-set rgbd-left
"$PY" scripts/play_table.py --camera-debug --camera-set rgbd-right
```

## 2. Candidate and short recording

Use the same D435i with the existing RGB settings. Leave the table clear during calibration. Do not edit stand_setup.json.

```bash
"$PY" scripts/d435i_table_pose.py --saved-intrinsics --output-dir "$RUN/table"
export POSE="$RUN/table/marker_pose.json"
"$PY" -m scripts.commission_table "$POSE" "$RUN/survey.json" --reference shoulder_centerline
"$PY" scripts/play_table.py --camera-debug --record-session "$SESSION" --pose "$POSE" --seconds 30
```

Expect 30 usable marker frames and a new overlay.png. Check against the December reference, XYZ roughly (−459, 48, 373) mm. Review any change before using it. Recording starts immediately. Keep the marker visible initially. Wait for stopped and accepted counts, then Ctrl+C. Allow disk space for up to 150 four image bundles. Use a fresh session path each time.

```bash
"$PY" -m scripts.verify_capture "$SESSION" | tee "$RUN/capture-check.json"
"$PY" scripts/play_table.py --camera-debug --review-session "$SESSION"
```

Expect unique_nodes true, multiple distinct images per feed, usable_marker_frames above zero, worst_skew_ms at most 80, nonzero median_depth_valid and consistent median_shift_mm. Review rejected frames, missing labels and any systematic shift. verified stays false for human review. Select saved bundles to inspect all views. The colored depth image is a preview of depth.png. The stored file is 848 by 480 unsigned 16 bit. RGB is 1280 by 720. Use Ctrl+C between servers.

## 3. Independent metrology

Check each center marker to edge distance against 275 mm. Measure offsets from both corners along each axis. With the arms stationary, place thin marks at surveyed locations across the visible table including the rack, buffer, flip area, wall and corner insets. Do not cover marker corners. Prefer nine or more independent points. Click the marks on a fixed saved RGB image in review. Enter measured table XYZ in mm and pixel u,v. Leave arm columns empty until independent tool measurements are available. Compare positions at the same physical datum and height.

```bash
printf '%s\n' 'x,y,z,u,v,left_x,left_y,left_z,right_x,right_y,right_z' > "$RUN/checkpoints.csv"
nano "$RUN/checkpoints.csv"
"$PY" -m scripts.commission_table "$POSE" "$RUN/checked.json" --reference shoulder_centerline --points "$RUN/checkpoints.csv"
"$PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["checkpoints"])' "$RUN/checked.json"
```

Expect count, signed bias, RMS and maximum distance per available comparison. Retain uncorrected values. A better optical fit alone does not validate a correction to the arm. Compare each arm to the points and to the optical estimates. Require errors smaller than actual grasp, slot and collision margins throughout the workspace. Resurvey if errors change by location. Nothing here activates a pose.

## 4. Arm survey and offline refit

Only for a supervised operator with torque off, arms supported, known port assignments and free serial buses. Confirm identity from hardware files and cabling first. Do not assume the right port from enumeration or the presence of a config. Stop on any conflict, unexpected torque, tracking or bus error. Do not run the server during wrist capture.

```bash
export WS=/mnt/linux-data/edoardo/Projects/S0101-ARM/so101_workspace
pgrep -af "arm_server|move_pose|stand_tile|grasp_tile|stream_|jog_panel|lerobot|joint_stream|joint_monitor"
ls -l /dev/serial/by-id/ /dev/serial/by-path/
cat "$WS/configs/hardware.json" "$WS/configs/right/hardware.json"
cat "$WS/configs/motion.json" "$WS/configs/right/motion.json"
```

If the bus is free and identity confirmed, perform read only checks one arm at a time. Review every result before continuing. The stored approval fields do not authorize motion.

```bash
sg dialout -c 'cd "$WS" && SO101_ARM=left ./scripts/run.sh python scripts/motion_preflight.py'
sg dialout -c 'cd "$WS" && SO101_ARM=right ./scripts/run.sh python scripts/motion_preflight.py'
```

Use only new files. For separately supervised manual calibration with torque off, the existing capture tool reads joint values and marker pixels. It issues no motion trajectory. Collect varied stable views with a fully visible marker, one arm per session. Target 40 views per arm. Stop if not safe to support the arm or if a lens or port is wrong.

```bash
sg dialout -c 'test ! -e "$RUN/left.jsonl" && "$PY" scripts/wrist_marker_capture.py --arm left --target 40 --output "$RUN/left.jsonl"'
sg dialout -c 'test ! -e "$RUN/right.jsonl" && "$PY" scripts/wrist_marker_capture.py --arm right --target 40 --output "$RUN/right.jsonl"'
```

Offline fit only. Use the nominal starts below only if flush mounting and headings check out. Empty touch checks exclude earlier mounting points.

```bash
for side in left right; do
  y=185
  if [ "$side" = right ]; then y=-185; fi
  test ! -e "$RUN/map-$side.yaml" || break
  "$PY" scripts/fit_wrist_joint_map.py --arm "$side" --poses "$RUN/$side.jsonl" --base-mm -252.635 "$y" 2.4 --fit-base --touch-check --output "$RUN/map-$side.yaml" || break
done
```

Review held out errors, camera mount and pan zero. Validate independent points before considering any activation. No activation or powered movement is included here.

## 5. Perception and dashboard review

Use a new short recording for each labelled layout. Include the full upright hand, isolated then grouped discards, exposed melds, flowers, wall tops and stacks, transfer buffer and flip station. Repeat with independently verified park and observation poses when separately authorized. Record occlusions and unknowns. Do not label hidden opponents or unseen faces as observed.

```bash
printf 'Shared socket %s\n' "$TS_SOCKET"
gpu-status
tsp -S
nvidia-smi
```

Proceed only when the central socket, shared reservation service and GPU process checks work, the queue has two slots and the wrapper is installed. Do not change the socket or queue. Submit one bounded job per desired session. No direct model invocation.

```bash
JOB=$(tspgpu -L hubot-rig-scan bash jobs/session_scan.sh "$SESSION" --count 30)
printf 'Job %s\n' "$JOB"
tsp -o "$JOB"
tsp -c "$JOB"
"$PY" scripts/play_table.py --camera-debug --review-session "$SESSION"
```

Expect progress N/TOTAL in the job log. The worker uses the first available bundles up to 30. For a running recording use the same submission with --follow added instead, in a second terminal with SESSION set to the absolute capture path. It waits up to 15 seconds for each new bundle and may miss the recording if queued. Always compare bundle IDs. Dashboard boxes refer to the saved image. Camera preview runs independently.

Label frames independently following outputs/integration/annotations.json. Include the bundle ID, rgb_sha256 from bundle.json, category and all visible truth boxes in pixel xyxy. For full racks add expected_rack (17 ordered codes including null vacancies). For flat targets add surveyed flat_xy_mm to each relevant truth entry. Review per category metrics and paired distances.

```bash
"$PY" -m scripts.physical_metrics "$SESSION" --truth "$RUN/truth.json"
"$PY" -m scripts.physical_metrics outputs/integration/november --truth outputs/integration/annotations.json
"$PY" scripts/play_table.py --camera-debug --review-session outputs/integration/november
```

## 6. Confirmed turn evidence

For manual review create a JSON list in history.json. Copy the exact numeric observation ID as a string. Each record needs observation, confirmed_by, drawable (public remaining count), and event. Start with event_type HAND_STARTED, event_id h1, sequence 1, seat equal to dealer, robot_seat 0, robot_hand equal to the 16 observed faces. Include rack at record level in observed order without vacant slots. For a robot dealer append a later observation with event_type DRAW_CONFIRMED, event_id d1, sequence 2, seat 0, tile_type equal to the observed draw and updated rack at record level. Both observations need matching detections. See tests/test_commissioning.py for event examples. Each update republishes the complete list with new records appended. Do not invent an unobserved hand, claim or verification.

```bash
"$PY" -m scripts.turn_evidence "$SESSION" "$RUN/history.json"
```

For an opponent in awaiting_discard, inspect the public area in one baseline observation after draw confirmation and three subsequent detections. Use frames no more than one second apart. Confirm the area is clear of hands and occlusions. Supply their numeric IDs and the surveyed discard rectangle in table mm. The following command prompts for those values.

```bash
read -r -p 'Baseline and three later bundle IDs ' BASE F1 F2 F3
read -r -p 'Public rectangle minX minY maxX maxY in mm ' X0 Y0 X1 Y1
"$PY" -m scripts.public_discard "$SESSION" "$BASE" "$F1" "$F2" "$F3" --zone "$X0" "$Y0" "$X1" "$Y1" --reviewed-clear
```

A stable new face produces discard_candidate.json and unconfirmed_discard in the dashboard. Inspect the face and seat. After confirmation append DISCARD_CONFIRMED with the final observation and rerun turn_evidence to open responses. Document the resolution before the next draw. NO_CLAIM_CONFIRMED uses the discarding seat and the source_event_id of that discard. No automatic pass is inferred.

Review turn.json and events.jsonl with the original bundles. Begin and finish records represent previously observed tasks only. Include skill, command_id, arm, target identity, measured pose, planned joints, outcome and reason in annotations. A future telemetry source must supply two independently tagged episode logs with session and arm matching this capture. After capture and review, export once with

```bash
"$PY" -m scripts.sync_feedback "$SESSION" --left "$RUN/left-feedback.json" --right "$RUN/right-feedback.json"
```

Expect samples.jsonl and feedback.json with missing counts. No joint log is produced by the camera server itself.

## 7. Offline simulation

```bash
export MUJOCO_GL=egl LIBGL_ALWAYS_SOFTWARE=1
export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json
"$PY" -m scripts.check_rig "$POSE" "$RUN/rig"
"$PY" -m scripts.audit_collaboration "$RUN/turn24.jsonl" --seed 24
tail -6 "$RUN/turn24.jsonl"
```

A helper request returns exit code 2. Only a final completed event counts as a completed simulated contact sequence. The audit uses simulation referee labels and cannot pass physical or perception gates.

## Table advisor

Use the numbered positions in HUBOT_DISCARD_ROWS.pdf. Use a clear table and stationary supported arms with torque off. The new mode only logs reviewed observations. The default camera server still rejects every POST.

For the existing 16:12 session, job 301 covers the first 30 overhead images. Do not resubmit it. These scattered tiles can test detection and projection. A strategy test needs a visible 16 tile upright hand. The physical recording shows some left marks behind the arm. Use only unobstructed areas for a test.

```bash
PY=/tmp/mahjongbot-venv/bin/python
"$PY" scripts/play_table.py --camera-debug --advisor --review-session outputs/commissioning/20261213_161232/capture
```

### New live test

Prepare 16 regular tiles in H01 through H16 with their faces visible to the overhead camera. Leave H17 and the discard rows empty. For a controlled Pong example use 1m 1m 3m 4m 5m 6s 7s 8s 1p 2p 3p 7p 8p 1z 1z 2z. Test with Right drawing first and a 1z discarded at DR01. The confirmed hand and detector boxes must match. This is a test setup. No labels are injected.

Check the shared queue and GPU reservations as in section 5. If both GPUs are occupied, record first and scan the completed recording later. Start the camera session in terminal one. The following uses the December candidate only if the setup has stayed fixed. Allow about 2 GB for 60 seconds.

```bash
export PY=/tmp/mahjongbot-venv/bin/python
export RUN="$(mktemp -d "$PWD/outputs/commissioning/advisor.XXXXXXXX")"
export SESSION="$RUN/capture"
printf 'Session directory  %s\n' "$SESSION"
"$PY" scripts/play_table.py --camera-debug --advisor --record-session "$SESSION" --seconds 60 --pose outputs/lack_d435i/table_20261213_155415_513254/marker_pose.json
```

In terminal two, from the repo root, paste the printed session path when prompted. Check the shared socket, two slots, process and reservation status before submitting. For a live run use this command after accepted frames start and if a GPU is available. The worker follows the latest 100 distinct bundles. If it starts late or runs out of frames it can stop short. Results persist for review.

```bash
read -r -p 'Session directory ' SESSION
gpu-status
tsp -S
nvidia-smi
```

```bash
JOB=$(tspgpu -L hubot-live-advisor bash jobs/session_scan.sh "$SESSION" --count 100 --follow)
echo "$JOB"
tsp -t "$JOB"
```

Alternatively, for recorded review, omit --follow and choose --count 300 after capture finishes to cover the whole minute. Run only one scanner per session. Reopen the completed recording with the same --advisor --review-session command using "$SESSION". Use First scan and Next scan to step in order. Select later observations to continue published history. Every confirmation is tied to one exact bundle, with three consecutive detector observations required. No simulation labels are used.

1. Verify the 16 face codes and empty discard areas. Select the actual first player and drawable count before their draw. Click Start hand.
2. After the draw confirm on a later scan. A human draw has no observable identity. For HuBot the observed rack must gain one tile.
3. Place one tile on the expected player's next clear numbered mark and withdraw hands. Check the yellow box and proposed response. Confirm discard only after verifying seat and face.
4. Resolve any competing claims at the table. A green box is a suggestion only. Verify HuBot meld requires the offered tile to disappear, the correct tiles to leave the rack and manual verification of the actual meld. For an opponent claim remove the offered tile after adjudication and enter all exposed faces and the claimant. All players passed must only be used when everyone actually passed. HuBot may instead confirm an observed win.
5. Inspect turn.json and events.jsonl. Continue with a new session for a new hand. Do not use the separate history CLI as a concurrent writer.

Current limits include manual draw and claim confirmation, no automatic competing claim adjudication, no automatic hand segmentation, no opponent flower or concealed kong workflow and no measured grasp pose. A human must verify each exposure and reject occluded views. Positions outside the numbered marks are not tracked. Live evidence expires after two seconds. Review advice describes only the selected recording. The first camera session is independent of the new arm calibration.

## Connected layout and reviewed HuBot flowers

Use the updated HUBOT_CONNECTED_WALL.pdf, HUBOT_CONNECTED_MARKS.csv and HUBOT_DISCARDS.csv. The connected layout reserves the area between the arms for HuBot. Do not use these marks for other players. Keep physical arms stationary. Restart the advisor after updating the files. Use the camera and queued scanner procedure above with a fresh session.

1. Start with a standard post deal wall of 40 double stacks before replacements. Finish opening replacements manually for all seats. Lay HuBot flowers face up in FL1 through FL8 in exposure order. Keep the codes distinct. Start with 16 regular tiles. Set the drawable count to 64 minus all opening replacements, including opponents. Choose HuBot as first draw for the isolated test.
2. On a HuBot draw test, place one flower on the next FL center without changing the regular hand. Wait for three consistent scans. Review the face and click Confirm flower. The advisor expects the same player to draw again. No discard should be suggested yet.
3. Check the displayed tail estimate against the last occupied stack. Without earlier replacements the first is W40 upper, then W40 lower, then W39 upper. Stop on disagreement. The estimate uses the opening count and reviewed replacement history. It does not measure the wall or track subsequent opponent flowers. Stop the trial if those occur.
4. Expose another flower in the next space to test repeated replacements. Otherwise put one regular tile in the spare rack slot. Check all 17 tiles for this opening test and click Confirm draw. Inspect turn.json and events.jsonl. Last drawable flowers and seven or more HuBot flowers require manual adjudication. Also stop for any opponent flower win or robbery.
5. Use M11 to M14 for group one, through M51 to M54 for group five. Keep the fourth space empty except for Kong. Markers are visual guides. Continue to verify exposed groups manually. No physical manipulation or automatic scoring is authorized by these steps.

## Optional four row slide layout

Use HUBOT_SLIDE_LAYOUT.pdf and HUBOT_SLIDE_MARKS.csv together. The previous layout is the default. Run this only with the December candidate if the stand has not moved and after inspecting the projected edges. Keep the arms stationary. Stop other camera servers first.

```bash
PY=/tmp/mahjongbot-venv/bin/python
export RUN="$(mktemp -d "$PWD/outputs/commissioning/slide.XXXXXXXX")"
export SESSION="$RUN/capture"
"$PY" scripts/play_table.py --camera-debug --advisor --slide-layout --record-session "$SESSION" --seconds 60 --pose outputs/lack_d435i/table_20261213_155415_513254/marker_pose.json
```

Use the existing shared queue procedure above for detection. Reopen recorded results with the same layout.

```bash
"$PY" scripts/play_table.py --camera-debug --advisor --slide-layout --review-session "$SESSION"
```

Verify the centers on the overhead image. Test with real flowers, especially FL1 and FL8, plus four tiles in M5. Look for occlusion, close detections merging and misplaced labels. Reject unclear results. Markings use centimeters to tile centers. Leave the right side of each row empty for the simulated push. An added Kong in an earlier group can be blocked by later tiles. The advisor only displays marks and accepts reviewed events. It does not control arms. A hand that has confirmed events must be reopened with the same layout.

## Continuous RGB detection without recording

For live observation only, start the camera server in terminal one. Stop any previous preview holding the cameras first. This does not enable physical motion or start the game.

```bash
/tmp/mahjongbot-venv/bin/python scripts/play_table.py --camera-debug --live-yolo
```

Open the printed URL. In terminal two run gpu-status. Confirm the centrally configured Task Spooler socket, two slots, available reservations and compute processes. For an authorized GPU 0 session, paste the current Live YOLO socket printed by the preview. This private RGB channel is independent of the shared Task Spooler socket. Do not change TS_SOCKET.

```bash
gpu-status
read -r -p 'Live YOLO socket path: ' RGB_SOCKET
JOB=$(tsp0 --ram-gib 4 -L hubot-live-rgb bash jobs/live_yolo.sh "$RGB_SOCKET" outputs/lack_d435i/table_20261213_155415_513254/marker_pose.json --seconds 1800)
tsp -t "$JOB"
```

Use the pose file only if the physical stand and rack are unchanged. Live results use RGB without waiting for a synchronized four camera bundle. The worker skips duplicates and old frames. Results expire after one second. No annotated history or game confirmations are saved by this mode. The worker runs for up to 30 minutes with the command above. Stop the server with Ctrl+C to end both, or leave it running for another explicitly authorized GPU session. The preview itself can stay active after inference stops.

## Check a stack with the center marker covered

Use the same stationary D435i and mounting. Stop any other camera preview before starting a new one. No GPU job is needed for RGB clicks.

```bash
PY=/tmp/mahjongbot-venv/bin/python
POSE=outputs/lack_d435i/table_20261213_155415_513254/marker_pose.json
REG=outputs/integration/d435i_factory_20261214.json
$PY scripts/play_table.py --camera-debug --pickup-check "$POSE" "$REG"
```

Confirm the printed serial matches the camera. Open the local link. Select Upper or Single or lower and click the center of a stationary tile in D435i RGB. Inspect the fresh snapshot and blue circle. A changed scene requires another click. With an existing queued live detector and a preview started with --live-yolo, Mark actual stack also checks the pin. A layer match only indicates consistent height. The XYZ estimate is the sampled surface in table coordinates. No motion is available. A missing or uncertain result needs investigation. Never use the native depth image as a resized RGB overlay.

Replay the example without opening any devices.

```bash
$PY -m scripts.pickup_check outputs/commissioning/gpu0.dhn0bQZi/capture/frames/783608932814777 "$REG" 770 308 upper
```

Expected height 29.7 mm, motion_allowed false. To export factory geometry again using an environment with pyrealsense2, run python -m scripts.d435i_registration NEW_FILE.json. Existing files are never replaced.

### Physical session checks

The website's Save target observation downloads a review JSON. Example using the actual blocked observation and matching survey. This opens no serial devices.

```bash
PY=/tmp/mahjongbot-venv/bin/python
D=outputs/integration/arm_check_1797227002583350825
POSE=outputs/lack_d435i/table_20261213_155415_513254/marker_pose.json
$PY scripts/grasp_tile.py --inspect-target --target "$D/pickup-check-updated.json" --survey outputs/integration/survey_155415.json --table-pose "$POSE" --arm right
```

The result must show motion_allowed false. Both --grasp and --dry-run are motion modes. Dashboard evidence is insufficient for either. During live preview use the current local debug URL including its trailing slash as URL, then run `$PY -m scripts.live_marker_check "$URL" "$POSE"` to compare fresh marker readings without taking ownership of the camera. The marker check never changes active calibration.

### Connected wall browser preview

Start the camera debug server with both --pickup-check and --arm-snapshot as below when no preview owns the cameras. This loads a historical snapshot for visualization. Never use its positions as current motor readings.

```bash
/tmp/mahjongbot-venv/bin/python -u scripts/play_table.py --camera-debug --live-yolo --pickup-check outputs/lack_d435i/table_20261213_155415_513254/marker_pose.json outputs/integration/d435i_factory_20261214.json --arm-snapshot outputs/integration/survey_155415.json outputs/integration/arm_check_1797229120590765696
```

Open the printed URL. Under Connected wall pickup choose Select tile, then click the green top face in D435i RGB. Select Upper for a double stack and Single or lower for one tile. Select the arm and grip, optionally select a destination in RGB, then Plan grasp within 60 seconds. The planner compares against a fresh pair. Auto ranks modeled options, including blocked options. No ranking grants motion permission. Preview movement draws the modeled fixed jaw path. Individual stages can be reviewed separately. STOP preview or Space stops only the animation. No browser action controls or stops physical motors. A live detector is optional and requires its own shared queue submission.

## Automatic grip preview for green wall tiles (14 December)

With the fixed camera mount unchanged, check that D435i serial 244222072754 matches the registration. Run from the repository root. This opens the camera dashboard without YOLO or motors.

```bash
/tmp/mahjongbot-venv/bin/python -u scripts/play_table.py \
  --camera-debug \
  --pickup-check outputs/lack_d435i/table_20261213_155415_513254/marker_pose.json outputs/integration/d435i_factory_20261214.json \
  --arm-snapshot outputs/integration/survey_155415.json outputs/integration/arm_check_1797230342952283453
```

Open the printed local URL. Select Upper for two tiles, or Single or lower for one. Leave Arm and Grip on Auto and Calculate grip on selection checked. Click inside one visible green back in D435i RGB. Keep it still until the planner finishes. The white cross is your input. A blue outline and center indicate a fitted face. If the click falls on a seam, move it inside the intended face. A preview can show a blocked path. It never sends motor commands. The audit and camera pose are historical inputs.

To check a saved example without cameras, run

```bash
/tmp/mahjongbot-venv/bin/python -m scripts.pickup_check outputs/commissioning/gpu0.dhn0bQZi/capture/frames/783608932814777 outputs/integration/d435i_factory_20261214.json 760 309 upper
```

Expect geometry, face_samples at least 2, pin near (771, 310) and motion_allowed false.

## Printed grid calibration, 14 December

Stop the preview before taking a new calibration. With the same D435i and the 96 mm black square visible, use the following command. Leave a clean white border around the marker.

```bash
/tmp/mahjongbot-venv/bin/python scripts/d435i_table_pose.py --saved-intrinsics --printed-grid
```

The printed option separates the dark ink during detection, then refines corners on the original frame. Use scripts.check_printed_layout with the new marker_pose.json path and --layout slide for the sheet with the flowers between meld rows. Compare the projected outlines to paper, not elevated tile faces. Never apply an inferred constant depth offset from one point.

The preview launched on 14 December used these temporary USB paths and historical snapshots. Recheck identities after reconnection. It does not control motors.

```bash
HUBOT_LEFT_WRIST_CAMERA=/dev/v4l/by-path/pci-0000:00:14.0-usb-0:9.3.1:1.0-video-index0 HUBOT_RIGHT_WRIST_CAMERA=/dev/v4l/by-path/pci-0000:00:14.0-usb-0:9.3.3:1.0-video-index0 /tmp/mahjongbot-venv/bin/python -u scripts/play_table.py --camera-debug --pickup-check outputs/lack_d435i/table_20261214_164628_597887/marker_pose.json outputs/integration/d435i_factory_20261214.json --arm-snapshot outputs/lack_d435i/table_20261214_164628_597887/survey.json outputs/integration/arm_check_1797238065045479023
```

## Follow the game, 17 December

This opens the cameras and the website arm control. It does not move an arm by itself. Stop the running dashboard first. Use a new folder name for every start.

```bash
cd "/media/edoardo/Crucial X6/NTU/Term 2/Robotics/MahjongBot"
POSE=outputs/lack_d435i/table_20261214_170338_034161
/tmp/mahjongbot-venv/bin/python -u scripts/play_table.py --camera-debug --camera-fps 10 --live-yolo \
  --web-motion --twin-feedback \
  --pickup-check $POSE/marker_pose.json outputs/integration/d435i_factory_20261214.json \
  --arm-snapshot $POSE/survey.json outputs/integration/arm_check_1797243647124174481 \
  --advisor --slide-layout --auto-turns --empty-grid outputs/integration/aruco_e04l6qyg/0.png \
  --record-session /mnt/hdd/mahjongbot/live/$(date +%Y%m%d_%H%M%S) --pose $POSE/marker_pose.json --seconds 14400
```

1. Deal, replace all flowers and put HuBot's 16 tiles in the rack and its flowers in FL1, FL2 and so on. Keep all discard cells empty.
2. In **Follow the game** choose who draws first. Set the tiles left to draw to 64 minus every replacement already taken by anyone. Press **Start the hand**.
3. Each person discards on the next free cell of their own row. Right should skip DR09.
4. After every discard press N when nobody claims, or press the claim.
5. Take a new empty grid reference if the paper or the camera moved.
6. The game is read with the saved camera position, so the table marker may be covered by an arm, a hand or tiles. If the overhead camera or the table is really moved, take a new survey. The page only hints at a large shift (12 px, about 8 mm).
7. Click once anywhere on the page after it opens. Browsers play sound only after a click. Press **Test** next to "Sound and voice" to hear the calls.
8. When anyone calls Chi, Pong, Kong or Hu a big popup shows it with a chime and a voice. HuBot's own call shows the moment its engine decides, so the table hears it like a spoken call. A person's call shows when it is recorded. When HuBot is allowed a call but its engine turns it down, a small notice in the top right says so and why ("HuBot could Pong 8p 8p 8p, but passes"), with one soft tone and no voice. The same line stays in the panel while the question is open.
9. "HuBot's thinking" under the task shows, after each discard, every option HuBot weighed with its scores and which one it chose.
10. Every HuBot move also shows a popup and is read out: which wall place to take, which rack place to take a tile from, and which cell to put it on (for example "Take 3z from the rack at H03. Put it face up on DH01"). If the arm can not do a move, a helper does it by hand from these words. Nothing moves an arm by itself.
11. **Next action** (inside "Follow the game" when the dashboard runs with --auto-turns, otherwise at the top of "Pick and move"; reload the page after an update): "Only show it, nothing moves" says what HuBot does next. Tick the 4 mm balls box (it is empty after every restart), press Next action, wait for the countdown. With "One motion per press" ticked, the button turns into **Continue** for every next motion (flip, discard). Word questions of the turn (which tile, try again, done by hand) show their answer buttons in the same card. STOP ends the turn.
    Every press leaves one line in outputs/integration/web_motion/next_action.jsonl: what was shown, why it was not ready, refused or started, and also "balls not ticked" and "cancelled" from the page. Look there first when a press seems to do nothing. This log needs a dashboard restart after the 2026-12-17 23:00 update.
    During a recorded hand (`--auto-turns`, after "Start the hand") the same button plays HuBot's real turn and the record follows by itself:
    a. HuBot's draw: the arm takes the tile the game expects, flips it, the camera reads it, the draw is recorded, and the game's own choice is discarded on DH01 and recorded.
    b. Answer "Did anyone claim it?" in Follow the game. Nothing counts as a pass until you press it.
    c. Once nobody claimed, the next press moves the old discard from DH01 to DH07, later DH14. When both are used, take it off DH01 yourself (DH08, DH16, DH15, or off the table) and tell the game where it went if it asks.
    d. Still yours: a hand tile swap, flowers, Chi, Pong, Kong, Hu, and every wall tile no arm reaches (W07 to W31): put that tile face down on the flip spot, then press again.
    e. After a stopped turn, finish it by hand. The game waits and records what it sees. It never takes the tile standing by the flip spot for a discard.
12. **Start ready to play:** add `--start-at-default` to the start command. When the website is first opened, both arms go to their saved default positions by themselves at once, with no countdown (2026-12-18), and stay held there. Be at the table with nobody near the arms before you open the page. SPACE or STOP ARM stops them. With `--two-arm-coordinator` they move at the same time, without it the left arm first. Pressing "Both arms to saved position" yourself has no countdown (2026-12-18): the press is the go. "Both arms fold and torque off" folds both arms at the same time, then turns their torque off, also with no countdown. Then the card says "Ready. Both arms are held at their saved positions." Once per start: reloading the page or a second tab moves nothing. Save both default positions first.

## Integrated physical review, 14 December

The monitor is read only. In this mode a browser stop request latches the software state but cannot physically hold either arm. Stop preview only stops animation. No browser endpoint grants authority, requests torque or resets a fault. A new run requires a new local operator go and a verified independent stop. Never start another serial client while joint feedback owns the ports.

1. Before startup, verify mounts, support, clearance, controller identities and that there are no competing readers. Run the register checks in section 4. Do not release a supported arm or enable torque to clear a range fault. A transport handshake does not establish motor clearance.
2. Capture a fresh torque off audit with the SO101 workspace environment. Use the new folder printed by the audit. Confirm both wrist labels after USB changes. The following example uses the observed 17:13 USB topology and diagnostic pose for preview only. Use a new pose and matching survey if the rig changed.

```bash
export WS=/mnt/linux-data/edoardo/Projects/S0101-ARM/so101_workspace
export PY=/tmp/mahjongbot-venv/bin/python
export HUBOT_LEFT_WRIST_CAMERA=/dev/v4l/by-path/pci-0000:00:14.0-usb-0:9.3.1:1.0-video-index0
export HUBOT_RIGHT_WRIST_CAMERA=/dev/v4l/by-path/pci-0000:00:14.0-usb-0:9.3.3:1.0-video-index0
POSE=outputs/lack_d435i/table_20261214_170338_034161
REG=outputs/integration/d435i_factory_20261214.json
RUN=outputs/integration/review_$(date +%Y%m%d_%H%M%S)
if ! fuser /dev/ttyACM* /dev/video*; then
  (source "$WS/scripts/env.sh" && python scripts/check_arm_start.py)
fi
```

Set AUDIT to the printed folder. This example expects an empty reference image of the same printed layout with all public discard regions empty. Invalidate it if the paper or camera moves.

```bash
"$PY" -u scripts/play_table.py --camera-debug --camera-fps 10 \
  --pickup-check "$POSE/marker_pose.json" "$REG" \
  --arm-snapshot "$POSE/survey.json" "${AUDIT:?set the new audit directory}" \
  --joint-feedback --record-session "$RUN" --seconds 600 \
  --pose "$POSE/marker_pose.json" --live-yolo --advisor --slide-layout \
  --empty-grid outputs/integration/aruco_e04l6qyg/0.png
```

Use a second terminal in the repository for the detector. Verify gpu-status, TS_SOCKET and two slots first. Check that the camera is fresh before submitting. Use the actual socket printed at startup. Only submit within the approved GPU session.

```bash
gpu-status
echo "$TS_SOCKET"
tsp -S
tsp0 --ram-gib 4 -L hubot-grid jobs/live_yolo.sh "${SOCK:?set the live socket}" outputs/lack_d435i/table_20261214_170338_034161/marker_pose.json --seconds 530
```

3. Keep hands clear for observation. Verify the rack and table before confirming any phase. When a person needs access, maintain the motion lock and release the workspace only after independent confirmation of both stationary arms. Wait for fresh evidence after access. Never use the camera alone for person exclusion. Confirm turn and claim decisions from the visible board. Green only means a back was observed. With a moved row, use the actual stack instead of the printed W01 guide.
4. For the support survey, record independently verified park and observation poses before use. Check the planning margin on both arms, wrist views, loads and swept paths. No new park pose passed this check. Use separate padded supports under rigid forearm housings, clear of jaws, cables, cameras and joint rotation. Size the saddle to the measured casing width plus pad thickness on both sides. Measure height at the approved pose with pads compressed. No measured housing dimensions or rated load are available yet. Obtain lab review before using a support. Never rely on gravity to park a robot.
5. On loss of feedback, camera or clearance, latch stop, use the independent physical stop and reconcile both measured states before any new authorization. No automatic retry. For shutdown secure the supported arms first, confirm torque off through the lab procedure and recheck positions after settling. End the read only server with Ctrl+C. Record post shutdown drift separately. Never use a disconnected monitor to claim a verified park.

These offline commands inspect evidence without moving anything. The wrist extractor emits inputs for the existing wrist fit, never an active transform. It requires synchronized views over varied stationary poses. A static hand cannot establish a new base transform.

```bash
"$PY" -m scripts.verify_capture "$RUN"
"$PY" -m scripts.park_evidence "$AUDIT" "${STREAM:?set supervisor log folder}" "$RUN/parking.json"
"$PY" -m scripts.wrist_evidence "$RUN" "$STREAM" "$RUN/wrist-review"
```

For recorded review only, open the printed URL and select observation 803363738254851 to inspect the right discard. Never use replay results to authorize a movement.

```bash
/tmp/mahjongbot-venv/bin/python -u scripts/play_table.py --camera-debug --review-session outputs/integration/combined_1713 --advisor --slide-layout --empty-grid outputs/integration/aruco_e04l6qyg/0.png --grid-registration outputs/integration/d435i_factory_20261214.json
```
