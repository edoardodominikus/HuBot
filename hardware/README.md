# First SO101 workspace

> **Current status, December 2026.** Both arms are calibrated and were used for the final demo. The text below was written in November for the first arm and is kept as the detailed manual. For the order of the steps on a new rig, see [How to reproduce HuBot](../docs/reproduce.md). Our final limits are in `configs/motion.left-validated.json` and `configs/right/motion.right-validated.json`.

For the concise handoff and current test status, see [HANDOFF.md](HANDOFF.md). The last live motor checks were on 2026-11-13. Real motion is paused after a shoulder pan nudge timed out and other unpowered joint readings changed between checks. Do not start a real hardware control program until the arm has been inspected and a new motion test is explicitly approved.

This project uses only the first connected arm. Do not connect the second arm during initial testing. The official manual calibration completed on 2026-11-13 at 20:57:54 and was verified against all six motor IDs, offsets and limits by read only register checks. A five second read only monitor test also passed. The first shoulder pan command failed at torque enable with a checksum error. After correcting a redundant torque enable write, the operator ran a 12 count nudge. The encoder moved 10 counts, from 2047 to 2057, then the program timed out before reaching 2059. The last post check on 2026-11-13 confirmed torque off on every motor, no faults and restored temporary settings. Shoulder lift and elbow positions also changed between checks, with cause unknown. The motion profile is disabled pending inspection. No gripper test, dataset recording, training or policy inference has been done.

The project uses an isolated virtual environment. Existing Conda and research environments are unchanged. See [HANDOFF.md](HANDOFF.md) for the latest verified progress and next steps.

## Environment

Use the launcher so ROS or Conda Python paths do not contaminate this environment:

```bash
cd /path/to/so101_workspace
source scripts/env.sh
```

Alternatively, from the parent project directory:

```bash
so101_workspace/scripts/run.sh python scripts/joint_monitor.py --help
```

The launcher preserves `CUDA_VISIBLE_DEVICES`. It clears inherited `PYTHONPATH` and `PYTHONHOME`, disables user site packages, and keeps temporary files and LeRobot caches inside the workspace.

For a fresh checkout, make local hardware configuration files from the examples:

```bash
cp configs/hardware.example.json configs/hardware.json
cp configs/motion.example.json configs/motion.json
```

Set the stable serial path in `configs/hardware.json` after identifying the connected controller. Keep `hardware_confirmed` and the voltage confirmation false until the inventory and supply have actually been checked. The motion profile example is intentionally disabled and has no motion values. Do not fill it with guessed limits or settings. Calibration data is created only by the official calibration procedure and stays local.

Install or recreate with `bash scripts/install.sh`. The direct pins are in `requirements.txt`. The completed installation is frozen in `requirements-installed.txt`. Installation logs are in `logs/`. The installer does not install training policy extras or run a GPU workload.

Chosen versions are Python 3.12.3, LeRobot 0.7.0, PyTorch 2.10.0+cu128, torchvision 0.25.0+cu128, TorchCodec 0.10.0 from the CPU wheel index, and Feetech servo SDK 1.0.0. LeRobot 0.7.0 itself uses Rustypot for Feetech communication. The separate SDK is installed as requested, but our tools use the supported LeRobot bus interface.

PyTorch includes CUDA 12.8 runtime libraries in this isolated environment and includes `sm_86`, the RTX 3090 architecture. The system CUDA compiler is 12.0 and was not changed. NVIDIA driver 595.99.02 responds on the host. The two GPUs each report 24576 MiB. Their runtime status was inspected, but no GPU numerical workload, training or policy inference has run.

## Hardware findings

The OS is Ubuntu 24.04.4 LTS with kernel `7.0.0-42-generic`. Exactly one QinHeng `1a86:55d3` USB serial controller using `cdc_acm` was found. Its stable device path is recorded in the local `configs/hardware.json` and is intentionally not published. The operator confirmed the connected supply is 12 V DC, 8 A. Readback confirmed responses at all six expected IDs, model number 777 matching STS3215, firmware 3.10, position mode, torque disabled and no faults on 2026-11-13. Model numbers alone cannot confirm physical joint mapping, gearing or the electrical variant suffix of a servo.

| Expected joint | Expected ID | Expected model |
| --- | --- | --- |
| shoulder_pan | 1 | sts3215 |
| shoulder_lift | 2 | sts3215 |
| elbow_flex | 3 | sts3215 |
| wrist_flex | 4 | sts3215 |
| wrist_roll | 5 | sts3215 |
| gripper | 6 | sts3215 |

The port initially required a temporary per user ACL, which was applied and verified during setup. No process was reported using the serial port before the diagnostics. This observation is not a port reservation. If the controller is reconnected and access is lost, check the configured stable path and grant only the current user read and write access to that device. Do not use `chmod 666`, run robot tools as root, or change permissions on every serial port.

The Codex shell sandbox hides hardware nodes. Hardware diagnostics require approved host execution. A failing `nvidia-smi` inside that sandbox is not evidence of a broken host driver. Do not create alternate device nodes or bypass sandbox controls.

## Read-only diagnostics and monitoring

```bash
bash scripts/hardware_diagnostics.sh
python scripts/motor_diagnostics.py --help
python scripts/motor_diagnostics.py --power-spec-confirmed
```

The last command is only for after checking the actual kit and power supply labels, ensuring the arm is supported and the controller port is free. It sends model and register READ requests at 1000000 baud, the expected configuration. It does not scan arbitrary baud rates, change IDs, change firmware, write calibration, set targets, or change torque. It checks expected IDs 1 through 6 and stops on the first unexplained error. Unchecked joints remain `NOT TESTED` in its JSON report. Duplicate IDs or additional motors cannot be ruled out by six successful responses. Do not run setup-motors automatically if an expected motor does not respond.

Measured positions are encoder counts, not calibrated joint angles. They must not be treated as radians, degrees or safe mechanical travel. For a matching STS3215 model, voltage is reported as raw value times 0.1 V and temperature in degrees Celsius, following the FEETECH STS memory table. Raw registers are retained. The servo status is also read. Alarm weights 1, 2, 4, 8 and 32 represent voltage, magnetic encoder, temperature, current and load faults. A nonzero status byte is a failure even if a value arrives. A timeout can mean missing motor power, a cable or bus problem, a different ID or baud rate, or a wrong model. Diagnose these possibilities without sending configuration writes.

The inventory has passed and `hardware_confirmed` in `configs/hardware.json` is now true. This gate confirms bus inventory, not calibration, physical joint mapping or the motor voltage suffix. The following five second monitor test passed with 25 complete samples and about 5 Hz:

```bash
python scripts/joint_monitor.py --hz 5 --seconds 10
```

The monitor reads all six raw positions and monotonic timestamps. Ctrl+C exits. It closes the serial port with `disable_torque=False`, so even shutdown does not change the motor torque state. Ordinary `SO101Follower.connect()` is deliberately avoided because it configures motor registers and can trigger calibration.

The installed `lerobot-calibrate --help` was verified successfully. The `lerobot-find-port` executable is registered and its noninteractive port enumeration function was verified on the host. This release's find-port command starts an unplug prompt even when passed `--help`, so its interactive unplug procedure was not run unnecessarily.

## Completed calibration and verification

The completed calibration is `configs/calibration/so101_left.json`. All six saved homing offsets and position limits match the motor registers, and all five manually measured joints have nonzero recorded spans. The user-reported backup `calibration_backups/20261113T125755_498863Z` was verified by checksum. The initial pre-calibration inventory in `diagnostics/motors.json` is historical data, current values are in `diagnostics/calibration-verification.json`. No calibration JSON existed before this setup. Use `python scripts/backup_calibration.py` before any future changes, it creates a new timestamped directory and checksum manifest.

To repeat the read-only verification without changing motor settings or torque:

```bash
python scripts/verify_calibration.py
```

The official command used for calibration was:

```bash
PORT="$(python3 -c 'import json; print(json.load(open("configs/hardware.json"))["port"])')"
lerobot-calibrate \
  --robot.type=so101_follower \
  --robot.port="$PORT" \
  --robot.id=so101_left \
  --robot.calibration_dir="$SO101_ROOT/configs/calibration"
```

There is no need to repeat a successful calibration. For a future explicitly requested recalibration, use `bash scripts/calibrate.sh`. The wrapper checks the operator's voltage confirmation gate, backs up existing files and current motor calibration registers, requires all motors initially torque disabled, uses the official interactive procedure, backs up the result even after failure, and preserves failure status. It never invokes setup-motors. The earlier failed attempt is recorded in `diagnostics/calibration-session.json`.

Before approval, confirm a secure bench mount, a clear workspace, the correct connected supply, no payload, only one connected arm, physical presence and an immediately reachable motor power disconnect. Support the arm before torque is disabled. Follow the official prompt and diagram to place the joints near the middle of their mechanical travel, without software commanding a pose. When asked, move each joint gently through its usable travel, one at a time. Do not force mechanical stops, fight enabled torque, pinch fingers, collide with the bench, or twist wrist camera cables. Press Enter only as the official prompts request.

In this release, the official connection configures registers. The calibration routine then disables torque, configures position mode, asks for manual centering, writes homing offsets, records ranges, and saves them. The wrist roll is treated as a full turn by the official routine. That does not establish a safe cable rotation range for this particular assembly. Review it separately before motion. Do not invent offsets or ranges. If calibration fails, stop and diagnose rather than repeatedly retrying.

## Manual control and gripper, disabled pending validation

`scripts/manual_joint_control.py` is prepared and guarded. It is not physically tested. A read-only preflight now confirms the live phase and register settings for all six servos. Edoardo approved only the first shoulder pan nudge and return. The program still requires an in-terminal `ARM shoulder_pan` confirmation before sending any motor settings or target.

One shoulder pan test was attempted. Its measured start was 2047 counts and its saved calibration interval is 814 to 3379 counts. The target was 2059, about 1.05 degrees from the start. Encoder feedback reached 2055 during the three second timeout and 2057 in the post check. The program stopped and disabled torque. All six motors read torque disabled and status 0, with the original shoulder pan speed, acceleration and torque cap restored. Shoulder lift and elbow positions also changed between checks. Their cause is unknown. The motion profile is now disabled. Support and inspect the arm before any further motor command. Do not try to pick up the cube yet.

The program allows one nudge and one return to the initial measured position, within a 12 count window and the saved calibration interval. It checks all six motors are torque disabled, compares device calibration with the file, checks the phase and acceleration ceiling, then requires the operator to type `ARM shoulder_pan` before any writes. Secure the mount and support the other unpowered joints. Keep the workspace clear, stay beside the arm, and keep the 12 V motor power disconnect reachable. If software cannot confirm torque off, disconnect motor power immediately. Power removal releases holding torque, so support the arm first when safe.

Only after explicit movement approval, with the operator present:

```bash
python scripts/manual_joint_control.py --joint shoulder_pan --allow-motion
```

The command above is only for a future approved test. The operator chooses `+` or `-` for the nudge, then `r` to return or `q` to release torque. The software shows current and target encoder counts, polls for tracking and faults, and releases torque after the return. It does not command a startup pose or move multiple joints together. Do not run it until the explicit physical test approval is recorded.

The gripper test is not approved and its physical limits and opening direction have not been validated. Do not run the command below until the joint tests pass, the opening direction and limits are reviewed, and separate explicit approval is given. Remove all objects before any future gripper test:

```bash
bash scripts/gripper_test.sh --allow-motion
```

Type the requested approval phrase. Enter `o` for one small opening step and `c` for one small closing step. There is no automatic open or close sequence. Test without an object first.

For a normal stop, support the arm, enter `q` or press Ctrl+C, and verify the selected joint torque is off. Releasing torque can make the arm fall. For unexpected movement, a collision, excessive force, or failed communication, immediately disconnect motor power using the accessible physical switch or connector. Software stop requests cannot guarantee delivery over a failed bus. USB unplugging alone may leave motor power connected. Software limits provide no collision protection. Do not reach into an unsafe motion to save the arm.

## Jog panel (browser, experimental)

`scripts/jog_panel.py` serves a local page at http://127.0.0.1:8780. Only use simulation mode at this stage:

```bash
python scripts/jog_panel.py --simulate
```

The real hardware mode is not approved for use. The shoulder pan test timed out before reaching its target, and other joint readings changed between checks while torque was off. Physical safety has not been validated. Do not pass `--allow-motion` until the arm has been inspected and a new motion test is explicitly approved.

The interface and its fake bus tests do not validate physical movement. The panel can show camera sources in simulation mode, but that does not establish which camera is mounted on the wrist.

## Cameras

Two Sonix `05a3:9230` cameras were connected during the initial inventory. Their `/dev/v4l/by-id` links collided, so use `/dev/v4l/by-path` device links and confirm which one is the wrist camera:

```text
/dev/v4l/by-path/<camera-device-path>
```

At the time of inspection, the capture nodes supported MJPEG up to 1920 by 1080 at 30 FPS. Their YUYV 1080p mode advertised 5 FPS. USB topology links depend on keeping the same physical hub ports.

At the later streaming check, the camera at path 9.3.1 had disconnected, so only the camera at 9.3.2 remained. It passed a five second 640 by 480 capture near 30 FPS. The local browser preview, save-image endpoint and clean interruption were also verified. A snapshot was inspected and contains a clear gripper and desk view. Wrist mounting identity remains for the operator to confirm. Neither full resolution 1080p streaming nor long duration capture has been tested.

An Intel RealSense D435i is also visible on USB but has no bound video driver or V4L2 nodes in the inspected topology. It is not required for the initial wrist camera setup.

OBS initially held both camera streams. The user reported releasing them. Our preview refuses a camera reported as already in use. It uses OpenCV headless and a browser preview bound only to 127.0.0.1, so no conflicting desktop OpenCV wheel is installed.

```bash
python scripts/camera_preview.py \
  --device "$CAMERA_DEVICE" \
  --width 640 --height 480 --fps 30
```

Set `CAMERA_DEVICE` to the confirmed wrist camera link shown by `ls -l /dev/v4l/by-path/`.

Open http://127.0.0.1:8765 and use Save test image. Ctrl+C stops capture and releases the device. Use `--seconds 5` for a bounded headless test that saves a final test image and report. The report includes real frame dimensions, achieved FPS, failed reads and estimated missing frame intervals. OpenCV does not expose V4L2 frame sequence numbers, so timing estimates cannot prove a zero driver drop count. Identify the wrist camera visually before setting `wrist_camera` in the config.

## Verification and future work

Software safety tests use fake buses only and are separate from physical test results:

```bash
python -m unittest discover -s tests -v
```

They check that unapproved motion never opens a bus, gripper testing cannot bypass the joint test gate, read-only monitoring never changes torque even on failure, a wrong model stops inventory reads, and motor alarm bits are not hidden. Syntax checks and C compiler warnings are also checked. Passing these does not validate physical motion safety.

See `diagnostics/STATUS.md` for actual results, `teleoperation/PLAN.md` for the XLeRobot review, and `datasets/PLAN.md` for the future synchronized RGB, joint state, target action, timestamp and task schema. For smooth demonstrations, prefer a future validated analog Xbox adapter if you already own a controller. Use keyboard control for initial isolated joint checks. No recording or training has started.

References:

The requested stepankandrushin fork was reviewed separately. Its `auto-calibration` branch drives powered joints into mechanical stops and is not installed in this environment. See `diagnostics/AUTO_CALIBRATION_REVIEW.md` for the pinned source review and compatibility findings. It has not been run on this arm.

1. https://huggingface.co/docs/lerobot/installation
2. https://huggingface.co/docs/lerobot/so101
3. https://github.com/huggingface/lerobot
4. https://github.com/Vector-Wangel/XLeRobot
5. https://ftservo.github.io/ftservo-wiki/en/reference/parameter/memory-sts/
