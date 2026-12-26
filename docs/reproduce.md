# How to reproduce HuBot

There are three levels. Each one works without the next.

1. **Simulation and game logic.** Any Ubuntu computer. Section 1 only.
2. **Our exact rig.** You have the same two arms, camera and table. Sections 1 to 3, then restore our calibration and check it.
3. **A new rig.** You build your own copy. Sections 1 to 3, then the full calibration in section 4.

**A calibration belongs to one physical arm.** Our files will not fit another SO-101, even from the same kit. Using them on another arm can drive it into the table.

## 1. Software

Tested on Ubuntu 24.04 with Python 3.12 and two NVIDIA RTX 3090 cards. The detector needs one NVIDIA GPU. The full program uses three separate environments, because LeRobot, MuJoCo and the detector need different package versions.

```bash
sudo apt install python3.12-venv build-essential ffmpeg v4l-utils libosmesa6
bash scripts/setup.sh                                         # .venv: dashboard, planning, simulation
.venv/bin/python -m pip install -r requirements-maijong.txt   # rules engine, pinned commit
bash scripts/setup_vision.sh                                  # .venv-yolo: detector
bash hardware/scripts/install.sh                              # hardware/.venv: LeRobot 0.7.0 and Feetech
```

| Environment | Versions |
| --- | --- |
| `.venv` | `requirements.lock` (exact) |
| `.venv-yolo` | `requirements-yolo.txt`, plus `requirements-perception.txt` for the optional models |
| `hardware/.venv` | `hardware/requirements.txt`. The full list from our machine is `hardware/requirements-installed.txt` |

Your user needs access to the serial ports: `sudo usermod -aG dialout $USER`, then log in again.

Reading the D435i factory geometry needs Intel `pyrealsense2`. It is used only in step 4.3 and may live in any Python environment. The live program reads the camera through FFmpeg and does not need it.

### Optional models

MoGe-2 and SAM 3 give a second opinion on tile heights and outlines. HuBot works without them.

```bash
bash scripts/setup_vision.sh --perception      # adds the packages and the pinned MoGe code
```

Then put the weights in place yourself. They are too large for this repository.

| File | Source | SHA256 |
| --- | --- | --- |
| `models/moge/moge-2-vitl-normal.pt` | MoGe-2 ViT-L with normals, by Microsoft. On 26 December 2026 the page `Ruicheng/moge-2-vitl-normal` on Hugging Face no longer listed the weight file, so check the [MoGe repository](https://github.com/microsoft/MoGe) for the current link | `280741fd09bc3f403ccff9967784c2a391b52d2c0742ae3efdb21d9f90cc1a01` |
| `models/sam/sam3.pt` | [facebook/sam3](https://huggingface.co/facebook/sam3) on Hugging Face, access must be requested | `9999e2341ceef5e136daa386eecb55cb414446a00ac2b55eb2dfd2f7c3cf8c9e` |

Set `MAHJONG_MODELS` to use another folder.

## 2. Hardware

| Part | What we used |
| --- | --- |
| Table | IKEA LACK side table, 55 × 55 cm, 45 cm high |
| Arms | Two SO-ARM101 follower arms with 12 V Feetech STS3215 servos, one 12 V 8 A supply for each arm |
| Mounting | G clamps on the robot's edge. Arm bases near 17 cm left and right of the middle |
| Fingertips | Small balls on the jaw tips, 4.5 mm in the simulation model |
| Overhead camera | Intel RealSense D435i on a Benro TSL08AS2CSH tripod, about 37 cm above the table |
| Wrist cameras | Two USB cameras (Sonix 05a3:9230), 640 × 480 at 30 fps |
| Tiles | Taiwanese set, 144 tiles, 22 × 30 × 14 mm |
| Table sheet | [HUBOT_SLIDE_A4.pdf](layout/HUBOT_SLIDE_A4.pdf), printed at 100 percent, with the 96 mm ArUco marker (DICT_4X4_50, ID 0) uncovered |

See [lack-setup.md](lack-setup.md) for the clamp positions and the camera mount. The servo ids are 1 to 6 from shoulder pan to gripper.

## 3. Settings

### If this is our rig

```bash
bash scripts/restore_rig.sh --this-is-the-team7-rig
```

This copies the survey, arm check, default pose and settings from [rig/](../rig/README.md) to the places the programs read. It never overwrites a file, and it approves no motion. Then check that nothing moved since December, with torque off:

```bash
cd hardware && source scripts/env.sh
SO101_ARM=left  python scripts/verify_calibration.py
SO101_ARM=right python scripts/verify_calibration.py
```

**Switching motion on.** The demo ran with these `approved` flags set to true. Read the limits, stand next to the arms, then change them yourself:

| File | Flags |
| --- | --- |
| `hardware/configs/motion.json` (left) | `approved`, `multi_joint`, `grasp`, `servo_gains`, `streaming`, and `fast` inside `streaming` |
| `hardware/configs/right/motion.json` (right) | `approved`, `multi_joint`, `grasp`, `streaming` |

The dry run confirmations of our operator are not restored either, so the dashboard asks for new dry runs before the first real pick, flip and Hu.

If the camera or table was moved at all, repeat steps 4.3, 4.4 and 4.7.

### If this is a new rig

```bash
cp hardware/configs/hardware.example.json hardware/configs/hardware.json
cp hardware/configs/hardware.example.json hardware/configs/right/hardware.json
cp configs/stand_setup.example.json configs/stand_setup.json
ls -l /dev/serial/by-id/ /dev/v4l/by-path/      # find your ports and cameras
```

Set `robot_id` in the right arm file to `so101_right`. Check the motor supply on the label of your servos (ours are 12 V), and only then set `servo_voltage_variant_confirmed` and `hardware_confirmed` to true. The calibration script stops without them.

Fill in the serial port and robot id (`so101_left`, `so101_right`) for each arm, and the two wrist camera paths. Both wrist cameras report the same name, so only the USB port tells them apart.

## 4. Calibration of a new rig

Do the steps in this order. Each one depends on the steps before it. A person must stand next to the arms the whole time.

### 4.1 Servo calibration with LeRobot

```bash
cd hardware
SO101_ARM=left  bash scripts/calibrate.sh
SO101_ARM=right bash scripts/calibrate.sh
source scripts/env.sh
SO101_ARM=left  python scripts/verify_calibration.py
SO101_ARM=right python scripts/verify_calibration.py
```

The script backs up the motor registers, then runs the official `lerobot-calibrate`. You move each joint by hand through its range. The results are `hardware/configs/calibration/so101_left.json` and `so101_right.json`. Our own files are in the same place, so move them away first.

### 4.2 Motion limits

Start from `hardware/configs/motion.example.json`. Our tested limits are in `motion.left-validated.json` and `right/motion.right-validated.json`, but the raw joint ranges are only valid for our arms. Test one joint at a time with [hardware/README.md](../hardware/README.md), and switch on each `approved` flag only after its test.

### 4.3 Overhead camera

```bash
.venv/bin/python scripts/d435i_registration.py outputs/integration/d435i_factory.json   # needs pyrealsense2
.venv/bin/python scripts/recalibrate_d435i.py               # measures the pose, changes nothing
.venv/bin/python scripts/recalibrate_d435i.py --activate    # adopts it in configs/stand_setup.json
```

The new folder under `outputs/lack_d435i/` holds `marker_pose.json` and `rgb.png`.

### 4.4 Table survey

```bash
.venv/bin/python -m scripts.commission_table POSE_FOLDER/marker_pose.json POSE_FOLDER/survey.json
```

The calibration sweep and the Hu push read the survey from a fixed place, so copy it there too: `cp POSE_FOLDER/survey.json outputs/integration/survey.json`.

### 4.5 Wrist cameras and joint map

1. `scripts/wrist_intrinsics.py` measures the lens from a ChArUco board on a screen. Results go to `configs/wrist_camera.json` and `configs/wrist_camera_right.json`.
2. `scripts/wrist_marker_capture.py --arm left` records the table marker while you move the arm by hand, with torque off.
3. `scripts/fit_wrist_joint_map.py` fits the joint directions, zeros and base. Results are `configs/real_joint_map.yaml` and `configs/real_joint_map_right.yaml`.

### 4.6 Automatic calibration sweep

This made our arms accurate enough to pick tiles. Repeat it for each arm.

```bash
CUDA_VISIBLE_DEVICES=0 bash jobs/calib_plan_check.sh --arm right   # plans the sweep and tests it in simulation
.venv/bin/python -m scripts.run_calibration --arm right --plan outputs/calibration/right/plan_ID.json
PYTHONPATH=src:. .venv/bin/python -m scripts.calib_balanced --arm right RUN_FOLDER
```

`calib_balanced` is the fit that we installed on both arms. The older `calib_fit` failed on our real data. Read the validation error in `report.json`. If it is better than the installed map, install the candidate:

```bash
PYTHONPATH=src:.:scripts .venv/bin/python -c "from scripts.calib_fit import install; print(install('FIT_FOLDER/candidate.yaml', 'FIT_FOLDER/report.json'))"
```

This writes `configs/real_joint_map_calibrated.yaml` or the right arm version, and ties it to the servo calibration by hash. Our reports are in `rig/calibration/fits/`.

### 4.7 Arm check and default position

```bash
mkdir -p outputs/integration
hardware/.venv/bin/python scripts/check_arm_start.py      # read only, prints the folder it wrote
```

This only reads the motors, so support the arms with torque off. It uses the LeRobot environment. Save the default position of each arm from the dashboard page.

## 5. Run

Check that every file is there. This moves nothing:

```bash
bash scripts/start_hubot.sh --check
```

First look at the cameras only, with no motion:

```bash
.venv/bin/python scripts/play_table.py --camera-debug
```

Then the full demo. **Both arms move to their default position as soon as the page opens.**

```bash
bash scripts/start_hubot.sh
```

Stop it with Ctrl+C and wait for the arms to fold. For your own rig, set the three folders first:

```bash
POSE=outputs/lack_d435i/table_DATE REGISTRATION=outputs/integration/d435i_factory.json \
ARM_CHECK=outputs/integration/arm_check_NUMBER bash scripts/start_hubot.sh
```

On our lab computer the detector goes through a shared GPU queue (`tspgpu`). When that command does not exist, `start_hubot.sh` starts the detector directly on the GPU number in `GPU`. This direct start has not been tried on the real table.

## 6. Tests

```bash
bash jobs/tests.sh                                                            # simulation and robot program
cd hardware && source scripts/env.sh && python -m unittest discover -s tests  # safety limits, fake motors
```

Many tests read the rig files. On a computer with no arms attached, run `bash scripts/restore_rig.sh --simulation-only` first.

We ran both suites on a fresh clone on 26 December 2026. About 1,000 tests passed. The failures that remain have these causes:

1. **Motion approvals are off.** The motion profile tests, the simulated 17 tile Hu sweep, and two hardware tests need approved motion files. The simulator follows the same approvals as the real arm.
2. **Simulated player room** (`test_player_table.py`). Nine tests want an overhead to arm correction for the 18 December survey, which was never measured. The real demo does not use this room. One more test fails there for a reason we did not look into.
3. **Older known failures.** Two tests stop with "Invalid opening flowers", and one or two each fail in `test_flip_flow.py`, `test_stand_flow.py` and `test_carry_lift.py`. They also failed before this repository was made. We did not look into the cause.
4. **Order of the tests.** `test_hand_insert.py` and `test_wrist_glare.py` can fail with "a second copy of the motor code" when they share a run with some other files. They pass on their own.

Tests that need our large recordings skip themselves.

## What is not in this repository

| Item | Why | What it means for you |
| --- | --- | --- |
| Labels of the real photos, and the photos of 14 December | The labels are with the vision member. The 14 December photos show hands and legs of people | The trained weights and 152 of the 252 original photos are included ([projects/vision/photos/](../projects/vision/photos/README.md)). The last training steps cannot be repeated exactly without the labels |
| Raw run logs, frames and videos (over 60 GB) | Too large | The numbers in the paper come from these logs |
| MoGe-2 and SAM 3 weights | Too large, separate licences | Optional, see above |
| Slides and presentation files | Too large | Not needed to run HuBot |
