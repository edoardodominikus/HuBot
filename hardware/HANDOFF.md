# SO-101 workspace handoff

Prepared 2026-11-17. Hardware results below were last checked on 2026-11-13. No live hardware check was run while preparing this handoff, so the recorded torque and device state are historical.

## Current state

The isolated LeRobot environment is installed. The official manual calibration for `so101_left` completed and was verified against all six motor register values. The first connected follower arm responded on the expected six motor IDs. A read only joint monitor and a USB camera preview both passed their recorded checks.

The first physical shoulder pan nudge did not complete. The command targeted 2059 counts from 2047. Feedback reached 2055 during the three second timeout and 2057 in the post check. The program stopped without issuing a return target. Post check readings showed all six motors torque disabled and fault free. Shoulder lift and elbow readings had changed substantially between checks. The cause is unknown. It may be manual repositioning or sag while torque was disabled.

**Real arm motion is paused.** `configs/motion.json` has `approved: false` and `joint_tests_passed: false`. Do not run a real hardware mode from `manual_joint_control.py` or `jog_panel.py` until the arm and its support have been inspected and a new motion test is explicitly approved. The arm may move or fall when torque is disabled. Support it before changing power or torque state. Keep motor power disconnect within reach during any later approved test.

Only the first follower arm was connected during the recorded checks. Keep the second arm disconnected during initial testing.

## Progress

| Area | Result | Evidence and limits |
| --- | --- | --- |
| Ubuntu and Python | PASS | Ubuntu 24.04.4, kernel 7.0.0-42-generic, Python 3.12.3 |
| Isolated environment | PASS | Python 3.12.3, LeRobot 0.7.0, PyTorch 2.10.0+cu128, torchvision 0.25.0+cu128, Feetech SDK 1.0.0 |
| GPU detection | PASS | Two RTX 3090 GPUs were detected. Training and inference were not run. |
| Serial controller and motor reads | PASS | One QinHeng USB serial adapter. IDs 1 through 6 responded as model 777, matching STS3215. The stable device path is stored only in the local `configs/hardware.json`. |
| Calibration | PASS | Official manual calibration saved as `so101_left` and matched motor registers on 2026-11-13. Backups exist locally. |
| Read only joint monitoring | PASS | A five second post calibration sample completed at about 5 Hz without read errors. |
| Shoulder pan movement test | FAIL | The 12 count target stopped 2 counts short after timeout. A prior torque enable attempt also returned a checksum error. No return command was sent. |
| Post timeout safety read | PASS, last checked 2026-11-13 | All six torque states read off, status bytes were zero, temporary shoulder pan settings were restored. This is not a live status check for today. |
| Gripper movement and cube pickup | NOT TESTED | No gripper target or object grasp was attempted. |
| Camera detection and preview | PASS, prior check | One Sonix camera stream delivered 640 by 480 MJPEG at about 30 FPS. The identity of the wrist mounted camera still needs operator confirmation. The second camera stream was not tested after it disconnected. |
| Dataset recording | NOT TESTED | No demonstrations or dataset episodes have been recorded. |
| Training and policy inference | NOT TESTED | No ACT, flow matching, or other model workload has run. |
| Browser jog panel | SIMULATION ONLY | The interface has fake bus tests. Physical arm control has not been validated. |

See [`diagnostics/STATUS.md`](diagnostics/STATUS.md) for the detailed test record. Detailed per machine JSON reports are kept locally and ignored by Git.

## Environment commands

From the project checkout directory:

```bash
pwd
```

Run project commands through the launcher to use the isolated environment:

```bash
./scripts/run.sh python scripts/joint_monitor.py --help
./scripts/run.sh lerobot-calibrate --help
```

The environment can be recreated with:

```bash
bash scripts/install.sh
```

Pinned direct requirements are in [`requirements.txt`](requirements.txt). The installed package freeze is in [`requirements-installed.txt`](requirements-installed.txt). Existing system CUDA and research environments were left unchanged.

The serial device may need the already approved temporary per user ACL again after reconnect. Do not run robot commands as root. Do not run `lerobot-setup-motors`, change motor IDs, or flash firmware as part of routine checks.

## Safe next steps

1. With motor power disconnected and the arm physically supported, inspect the mount, joints, cables, and workspace. Determine why the unpowered shoulder lift and elbow readings changed. Do not force joints against stops.
2. Before any further powered motion, perform a fresh read only inventory and position check. Confirm the arm is mechanically supported, the correct supply is connected, and the physical power disconnect is immediately reachable.
3. Request and record new explicit approval for one small, single joint test. Do not assume the previous approval remains valid after the timeout. Stop if register reads, torque acknowledgement, temperature, voltage, or movement feedback are unexpected.
4. Only after isolated joint tests pass, request separate approval for the gripper test. Test slowly with no object before considering a cube.
5. Confirm which camera is mounted on the wrist, then verify a longer capture before recording demonstrations.

Do not use the browser jog panel on real hardware at this stage. Its simulated tests do not establish physical safety. The read only monitor remains the appropriate software check while motion is paused.

## Future imitation learning plan

Once physical control and camera identity are verified, record each episode with synchronized camera RGB frames, measured joint positions, commanded action targets, monotonic timestamps, episode start and end markers, and a short task description. Keep calibration and hardware configuration with the local machine. Export datasets through the installed LeRobot recording tools only after the observation and action fields have been checked on a short, approved recording.

The current teleoperation note recommends keyboard control for initial isolated checks. For smoother demonstrations, evaluate a compatible analog Xbox controller after single joint motion is reliable. A second follower arm is not automatically a leader arm and should remain disconnected during this setup.

## GitHub handoff status

This workspace now has a local Git repository on branch `main` and an initial commit. No remote is configured and no push has been made. `configs/hardware.json` and `configs/motion.json` contain local device and calibration details and stay local. Calibration files, backups, logs, camera images, and detailed diagnostic JSON are also local and ignored. The destination GitHub repository and its visibility are still needed to push.
