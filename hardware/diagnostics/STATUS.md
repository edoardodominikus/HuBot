# Physical and software test status

Updated: 2026-11-13, workstation timezone Asia/Taipei. Earlier installation and camera checks retain their original scope and timestamps in the linked reports.

| Test | Result | Evidence or limitation |
| --- | --- | --- |
| Ubuntu, kernel and Python inventory | PASS | Ubuntu 24.04.4, kernel 7.0.0-42-generic, system Python 3.12.3 |
| Host NVIDIA diagnostics | PASS | Two RTX 3090 GPUs, 24576 MiB each, driver 595.99.02 |
| GPU training or inference | NOT TESTED | Not authorized or started |
| USB serial enumeration | PASS | QinHeng 1a86:55d3, stable path recorded in ignored local configuration |
| Serial account access | PASS | Controller reconnected, stable serial path resolves to ttyACM0, current user read/write ACL verified |
| Serial process inspection | PASS | No process reported using the serial port at inspection time |
| Six expected motor IDs and model responses | PASS | IDs 1..6, model 777 matching STS3215, firmware 3.10 |
| Voltage, temperature, positions and faults | PASS | 12.3 to 12.4 V, 38 to 40 degrees Celsius, status 0 on all six |
| Read-only joint monitor | PASS | Post-calibration five second test, 25 complete samples, measured 4.996 Hz, no read errors |
| Torque state readback | PASS | All six report Torque_Enable 0, no torque writes sent |
| Physical joint-to-ID mapping and gearing | NOT TESTED | Names assigned from the standard kit mapping, no motion used to validate them |
| Servo voltage variant confirmation | PASS | Operator confirmed 12 V DC for the kit and explicitly approved calibration. Exact label suffix was not independently inspected |
| Calibration file and backup | PASS | so101_left.json contains all six valid entries, SHA256 matches the user-reported backup |
| Robot calibration | PASS | Official procedure saved calibration on 2026-11-13 at 20:57:54, all six offsets and limits match motor register readback |
| Current torque and fault state | PASS | All six motors report torque disabled, position mode and fault status zero |
| Current positions within recorded intervals | PASS | All six current positions are inside their saved encoder intervals. This does not certify collision clearance |
| Read-only motion preflight | PASS | 2026-11-13 21:12 local. All six model, ID, mode, torque, phase and motion-register reads passed, torque off, faults zero. See `motion-preflight.json` |
| First joint test command | FAIL | User entered `ARM shoulder_pan`. The baseline position 2047 was written, then the torque enable acknowledgement failed with `Checksum error`. The nudge target was never sent |
| Corrected shoulder pan nudge | FAIL | Target 2059 was sent from position 2047. Readings reached 2055, then 2057 after timeout and cleanup. The software timeout expired before the target was reached |
| Shoulder pan 50-count nudge and return | PASS, 2026-11-19 | Origin 2226, settled 2268 (target 2276) and back to 2231. Other five joints unchanged, torque off afterwards. Settles 5-8 counts short (P=16, I=0). 12-count attempt earlier the same day stalled 6 short, see motion-attempt-20261119-*.json |
| Wrist roll 50-count nudge and return | PASS, 2026-11-19 | Range [2150, 4000] (cable and encoder-seam safe). Origin 2974, settled 3017 (target 3024) and back to 2980. Other joints unchanged, torque off. + is counter-clockwise seen from behind the robot. Shoulder pan + turns the arm to its right, matching the sim axis |
| Wrist flex 50-count nudge and return | FAIL (sag), 2026-11-19 | + moves gripper down. Out 2346 to 2388 (target 2396). Return stalled at 2360, 14 short lifting against gravity, timeout. No fault, torque off, other joints unchanged. Gravity sag with P=16, I=0 |
| Wrist flex retest with settle-and-correct | PASS, 2026-11-19 | Origin 2360, out to 2402 (target 2410). Return stopped 14 short at 2374 (gravity), one correction (goal 2346) brought it to 2365. Torque off afterwards |
| Elbow flex 50-count nudge and return | PASS, 2026-11-19 | - raises the forearm. 2832 to 2790 (target 2782) and back to 2825, torque off, others unchanged. Corrections fired too early during the slow start; settle logic fixed (1.5 s minimum, 0.5 s still window) |
| Shoulder lift 50-count nudge and return | PASS, 2026-11-19 | + moves the arm down. 1031 to 1072 (target 1081, drifted to 1080), back stalled at 1042, one correction to 1040. Fixed settle logic worked |
| Gripper 50-count open and close | PASS (functional), 2026-11-19 | Run by the assistant with the operator supervising. Opened and closed; close stopped at 2058 on jaw contact (2047 is hand-squeezed closed), timeout because the goal was already at the range limit. Torque off, no faults. All six joints have now moved under power |
| Whole-arm 10 s hold at rest pose (move_pose.py) | PASS, 2026-11-19 | All five arm joints torque on together at a 30% cap, 99 samples, zero drift on every joint, no read errors. Torque off and settings restored afterwards, voltage 12.3-12.4 V, status 0. Log move-20261119T081754Z.json |
| Whole-arm move to hover_test and back | PASS, 2026-11-19 | Reached within 8 counts on every joint (pan -7, lift -3, elbow +8, wrist flex -4), returned within 8. Overhead camera shows the jaw tips about 1-1.5 cm from the joint-map prediction (-170, 60, 80) mm. Elbow lagged up to 58 counts (limit 60) while lifting the forearm; elbow tracking limit raised to 90 with operator approval. Log move-20261119T090024Z.json |
| Whole-arm move hover_test -> hover_tile and back | PASS, 2026-11-19 | Waypoints reached within 6 counts; overhead and wrist cameras put the jaws about 1-1.5 cm from directly above the tile (wrist view: 9.6 mm). Arm held at hover_tile for about 18 min by mistake: elbow reached 45 C (others 34-37 C), no faults. Grasp script will cap holds at 2 min and stop above 55 C. Log move-20261119T101928Z.json |
| grasp_tile.py dry run (MahjongBot) | PASS, 2026-11-19 | Second attempt (first stopped on a false contact from the shoulder's direction reversal; fixed). Wrist-camera alignment 9.2 mm to 1.1 mm at hover height, wrist turned 45 deg to match the tile, descended to 60 mm and aligned to 3.7 mm (servo resolution at full reach). Operator confirmed the tile looked centred. Torque off afterwards |
| grasp_tile.py grasp attempt 1 | STOPPED (software), 2026-11-19 | Aligned to 2.1 mm at 60 mm, gripper opened 55 mm, fixed jaw moved beside the tile; then the planner reported an unreachable pose. Cause: the GUI thread and the planner shared one MuJoCo scratch buffer (race). Fixed with a per-model lock and a separate GUI model; regression test fails without the lock. Operator released torque and lowered the arm; no faults |
| grasp_tile.py grasp attempt 2 | STOPPED (operator), 2026-11-19 | Aligned 0.6 mm at hover, 2.1 mm at 60 mm, wrist turned 40 deg, gripper opened 55 mm and straddled the tile. Operator stopped the descent because the jaws touched the table at a model height of 15 mm. Measured with the arm resting limp on the table: model jaw height was 15.3 mm too high. Added MahjongBot configs/real_arm_corrections.yaml (base -15.3 mm). Torque off, no faults |
| **First real tile pick (grasp_tile.py --grasp)** | **PASS, 2026-11-19** | No height offset (operator's call, correct). Two-joint contact rule. Aligned 1.1 mm at hover, 3.6 mm at 60 mm, wrist turned to the tile, gripper opened 55 mm with the fixed jaw beside the tile, descended to jaw height 8 mm (model), closed and stalled on the tile at 2095, lifted about 2 cm (wrist photo shows the tile held between the jaws), put it down (contact rule stopped the lowering when the tile met the table: lift -21, elbow -25), opened, returned to rest. Torque off, no faults, max 39 C. Run outputs/grasp_runs/20261119-194632-grasp |
| Post timeout torque and register state | PASS | All six report torque disabled and status 0. Shoulder pan speed, acceleration and torque limit are restored to their previous values. See `motion-preflight.json` and `motion-attempt-20261113-timeout.json` |
| Other joints stayed in place | FAIL | Shoulder lift changed 1027 to 1288, elbow flex 2835 to 2551, wrist flex 2916 to 2922 between read only checks. Cause is unknown. They may have been repositioned or sagged while torque was disabled |
| Gripper physical test | NOT TESTED | Requires completed joint tests and separate approval |
| V4L2 capabilities | PASS | video0/video2 are capture, video1/video3 are metadata |
| Camera supported formats | PASS | Both advertise MJPG 1920x1080 at up to 30 FPS |
| Camera 9.3.2 stream capture | PASS | 640x480 MJPG, about 30 FPS, no failed reads in the bounded test |
| Camera 9.3.1 stream capture | NOT TESTED | Device disconnected before its stream test |
| Local browser preview and image capture | PASS | HTTP page, MJPEG, statistics, save-image endpoint and clean Ctrl+C exit verified |
| Camera wrist identity | NOT TESTED | Operator needs to identify the mounted camera |
| Camera driver dropped frame count | NOT TESTED | OpenCV does not expose V4L2 sequence numbers |
| Isolated LeRobot installation | PASS | Python 3.12.3, LeRobot 0.7.0, pip check clean, exact package freeze saved |
| LeRobot CLI verification | PASS | calibrate --help and find-port entrypoint plus enumeration function verified |
| Interactive unplug port procedure | NOT TESTED | Controller already identified using USB and stable serial metadata |
| TorchCodec and OpenCV imports | PASS | Decoder and camera imports succeeded in the isolated environment |
| PyTorch GPU detection | PASS | NVML-based detection reports both GPUs, no numerical workload executed |
| Existing calibration backup | PASS | Completed calibration and inventory backup checksums verified, including manifest 20261113T125755_498863Z |
| Fake bus safety tests | PASS | Six checks passed, logs/software-tests.log |
| Python and shell syntax, C warnings | PASS | compileall, bash -n, C compiler with -Wall -Wextra -Werror |
| Dataset recording | NOT TESTED | Not started |

Software test logs deliberately contain simulated model mismatch errors and must not be mistaken for real hardware observations.

The user applied the approved temporary per-user serial ACL. Read and write access was then verified. The earlier sudo authentication failure is resolved and was not an automatic approval rejection. The ACL will be lost if the device is recreated.

The first physical joint test stopped after the torque enable acknowledgement returned a checksum error. FEETECH documents that a Goal_Position write can enable torque itself, so the duplicate enable was removed. On the corrected attempt, shoulder pan moved about 10 counts, from 2047 to 2057, toward target 2059, then timed out. The later read confirms all six motors torque disabled and fault free, with the original shoulder pan speed, acceleration and torque limit restored. Shoulder lift and elbow positions changed substantially between preflight checks. The cause is unknown and could be manual repositioning or sag while unpowered. The motion profile is disabled. Support and inspect the unpowered joints before any further motion.

An earlier calibration failed on 2026-11-12 at 21:24:35 after a motor communication timeout. Its history is retained in `calibration-session.json`. The controller was later reconnected and the user successfully completed the official manual calibration on 2026-11-13 at 20:57:54. The saved calibration, checksum backup and all six motor register values were verified afterward without writes. The latest verification is `calibration-verification.json`. No powered joint control, gripper test or position target has been executed by the assistant.

Pre-calibration inventory results are in `motors.json`, and their initial full encoder limits are historical data. Current measured ranges and offsets are in `calibration-verification.json` and match `../configs/calibration/so101_left.json`. The post-calibration monitor summary is `joint-monitor-postcalibration.json`, with samples in `../logs/joint-monitor-postcalibration.log`. All five manually recorded joints have nonzero spans. Wrist roll remains the official full encoder interval and still needs a physically reviewed cable-safe range before movement. Measured range validity does not independently establish that the operator covered every mechanical endpoint.

The first preview run exposed a reporting bug: Ctrl+C interrupting a blocking camera read was counted as a failed frame. The code now recognizes a requested stop before counting read failures. The repeated live preview test passed with 94 frames, 30.08 FPS, zero failed reads, zero estimated missing intervals and exit code 0. The original interrupted-run evidence remains in logs. Exact driver dropped frames remain unmeasured.

The saved image was inspected and contains a clear desk scene with a gripper visible. This is consistent with a wrist view, but the association with the first physical arm still needs operator confirmation. The latest snapshot path is recorded in `preview-http-verified.json`.

## 2026-11-30: session servo P gain test (left arm, in air)

Read-only preflight: all six motors P 16, I 0, D 32, dead zone 1/1. Added `scripts/servo_gains.py` + arm_server hook:
session-only P from `motion.json` `servo_gains` (torque off, read-back, restored after release on exit). Operator
approved P 24 on the five arm joints ("yes approve 24"); gripper stays 16.

`stream_air_test.py --lift` at 100 counts/s, both PASS: A = P 16 `stream_tests/20261130-215618-air`,
B = P 24 `stream_tests/20261130-215909-air`.
- shoulder_pan max lag 50-56 -> 9-10 counts, wrist_flex 50-61 -> 9-15 (about 5x less)
- elbow_flex 82-83 -> 68-72, shoulder_lift 56-59 -> 51-54 (gravity-loaded: little change; torque cap 300 likely the limit)
- elbow end error on the stream lift up -32 -> -17; settle corrections 4 -> 2; 1 s after trajectories final errors <= 9
- no sign of oscillation in the logs; temperatures unchanged (37-41 C)
- after the run the preflight read P 16 on all motors again (restore verified)
Open: contact detection (lag change 20 counts) was tuned at P 16; re-check contact stops before relying on them at P 24.
