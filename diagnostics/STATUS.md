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
