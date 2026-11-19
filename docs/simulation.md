# Simulation details (MuJoCo)

This is the detailed reference for the simulation. Start with the [main README](../README.md).

A working MuJoCo preparation environment for two SO-101 follower arms. The physical robot is not required. Physics runs on the CPU. NVIDIA EGL renders the camera images on one reserved GPU.

The verified demonstrations include physical single tile relocation, four tile sorting with two arms, a two tile row, and RGB driven relocation. Tiles move through contact forces. There are no grasp welds or tile pose assignments during a manipulation sequence.

## Installation

Use Ubuntu with Python 3.12 and an existing working NVIDIA EGL installation. No system CUDA, driver or Python changes are needed.

```bash
bash scripts/setup.sh
```

This creates `.venv` in the repository with the exact versions from `requirements.lock` and installs the project in editable mode. Set `MAHJONG_VENV` to use a different location, and `MAHJONG_PYTHON` to point the job scripts at another interpreter.

## Run

All GPU rendering and manipulation verification runs use the existing shared queue and reservation wrappers. First inspect availability, reservations and queue slots.

```bash
gpu-status
tspgpu -L mahjong-scene bash jobs/demo.sh view_scene --headless
tspgpu -L mahjong-joints bash jobs/demo.sh single_arm_control --headless
tspgpu -L mahjong-pick bash jobs/demo.sh single_arm_pick_place --headless --video
tspgpu -L mahjong-dual bash jobs/demo.sh dual_arm_sort --headless --video
tspgpu -L mahjong-vision bash jobs/demo.sh single_arm_pick_place --headless --mode vision --video
tspgpu -L mahjong-row bash jobs/demo.sh single_arm_pick_place --headless --task row --video
```

Each submission prints a job ID. Inspect it with `tsp -s JOB_ID`, read logs with `tsp -c JOB_ID`, or follow logs with `tsp -t JOB_ID`. Do not replace the centrally configured `TS_SOCKET`. Cancel your own job with `tsp -k JOB_ID`, then confirm its workers and reservation have stopped with `gpu-status`.

The wrappers select either free physical GPU. Each demonstration requests one GPU. `jobs/demo.sh` preserves `CUDA_VISIBLE_DEVICES` and selects the matching physical EGL device. It preserves the working directory and process exit status. Training and neural inference are not part of this project.

For a live RGB preview, omit `--headless`. In the scene preview, `1` selects overhead, `2` selects front, space pauses physics and `q` exits. The viewer runs for the configured `--seconds` duration. In a manipulation preview, `q` interrupts the task. The RGB preview event loop, X window creation and clean exit were tested. Desktop screen capture was inconclusive, so visibility on the current remote desktop still needs confirmation. Native MuJoCo GLFW viewing stalls while creating a window on this workstation. Use the verified screenshots and MP4 videos for the reproducible demonstration.

## Verification

```bash
gpu-status
tspgpu -L mahjong-tests bash jobs/tests.sh
```

Run the repeated benchmark with:

```bash
tspgpu -L mahjong-benchmark bash jobs/benchmark.sh
```

Tests cover MJCF compilation, tile gravity and settling, pushing, stacking, tile collision, deterministic resets, face down poses, bounds queries, RGB rendering, plane projection, image localization, arm control, gripper motion, dual arm independence, FK, position and pose IK, unreachable poses, joint limits, lane allocation, arm collision rejection, actual contact pickup, and all four public demo commands.

See [the measured results](results.md), `outputs/tests.xml` and `outputs/benchmark/report.json`. Benchmark seeds vary source positions by only 1 mm around the fixtures. These measurements establish a repeatable demonstration, not general clutter or real robot performance.

## Outputs

1. `outputs/mahjong_scene.png`, the tabletop scene.
2. `outputs/single_arm_pick_place.mp4`, physical relocation.
3. `outputs/dual_arm_sort.mp4`, four physical placements by two arms.
4. `outputs/single_arm_pick_place_vision.mp4`, RGB driven relocation.
5. `outputs/row.mp4`, two tiles placed in a row.
6. Matching JSON files record pickup evidence, final poses, placement errors, detected forbidden contacts and joint limit violations.
7. `outputs/benchmark/overhead.png`, `front.png`, `left_wrist.png` and `right_wrist.png` show the virtual camera views.
8. `outputs/environment.json` records workstation and rendering details.

## Configuration and source

`configs/simulation.yaml` sets table dimensions, tile dimensions, mass, friction, count, timestep and seed. Tile dimensions initially approximate 24 × 32 × 16 mm and mass is 14 g. Change these after measuring the actual tiles. Optional `tile_poses` contains one `[x,y,z,qw,qx,qy,qz]` pose per tile before model compilation. `Scene.set_tile_pose` and `Scene.reset` support explicit initialization and diagnostic resets. They are not used to move tiles during a grasp.

`configs/robot.yaml` sets base mounting positions and grasp heights. These mounts are tabletop test fixtures, not measured XLeRobot cart transforms. `configs/cameras.yaml` sets named camera extrinsics and vertical field of view. `configs/tasks.yaml` defines initial scenes and task destinations. All demonstration motion targets are solved with IK. There are no per tile joint angle fixtures.

`src/xlerobot_mahjong/scene.py` generates MJCF before compilation. `robot.py` composes the pinned robot model with name prefixes and implements control and kinematics. `manipulation.py` exposes the simulation backend and measured grasp execution. `planning.py` is a small coordinator that accepts scene observations and robot backends without importing MuJoCo. `perception.py` localizes colored tile faces from RGB pixels. `viewer.py` provides the RGB preview fallback.

The real backend raises `NotImplementedError`. It has no connection, servo control or safety functionality.

## Frames and perception

World coordinates use metres, radians, Z up, and the table surface at Z = 0. Both bases face +X. The left arm occupies negative world Y, the right arm positive world Y. Quaternions in scene state and MJCF use scalar first order `(w,x,y,z)`. The controller returns rotation matrices whose columns are local axes expressed in world coordinates.

The upstream `gripperframe` X axis points along the fingers. Top down grasps point that axis along world negative Z. The five arm pose joints restrict the available tool orientations. Grasp orientation is chosen from the radial approach direction, with wrist roll solved by IK. The jaw centre offset depends on the tile width projected onto the closing direction.

MuJoCo cameras look along local negative Z with local Y up. Calibration explicitly changes this to the OpenCV convention, positive Z forward and Y down. It derives a pinhole intrinsic matrix from image dimensions and vertical field of view. Pixel rays intersect a known horizontal plane. Tile localization uses the known tile top height, not a depth sensor.

Oracle mode reads simulator tile poses. Vision mode receives RGB images and camera calibration only. It segments four colored procedural suit markers, estimates centres and yaw, and returns observations. Simulator object poses are used separately for evaluation and grasp verification. This is not recognition of a complete Mahjong tile set. The numeral and honor letter textures are simple procedural demonstration marks. Occluded, repeated color, face down or heavily cluttered tile identification is not implemented.

## Current limits

Sequential coordination and separated lanes are implemented. Simultaneous manipulation, handover and general motion planning are not implemented. Each joint trajectory is sampled for table and other arm collision before execution. Contact monitoring checks the same pairs during movement. This is not continuous collision detection and does not guarantee safety for arbitrary configurations. Robot self collision and unintended contact with neighboring tiles are not comprehensively planned around. Source spacing is deliberately sufficient for the open jaw sweep.

A grasp passes only when the tile is still above 35 mm after lifting and both jaws have contacted it. Placement requires final horizontal error below 15 mm and settled height within 3 mm of the expected 8 mm. The row task also requires yaw error below 5 degrees. Final poses are checked again after all moves. Forbidden collision metrics count simulation steps with arm/table or arm/arm penetration above 0.5 mm. Joint limit metrics count steps exceeding a model limit by more than 0.01 rad. Intended gripper/tile contacts and tile/table contacts are not forbidden collisions.

There is no automatic retry recovery, no full Mahjong gameplay, no learned policy and no hardware connection. The upstream actuator assumptions are simulation parameters, not measurements of the ordered 12 V hardware. Simulation gains, friction and contact results require physical validation.

See [upstream provenance](upstream.md) and [physical and laptop integration](deployment.md).

## Normal game table layouts and pretrained detector

The requested YOLO11 small Mahjong checkpoint is downloaded under `assets/models/mahjong-yolo11s`, with a pinned revision and checksum. It is now loaded and tested through a MuJoCo RGB camera adapter. Run `tspgpu -L mahjong-yolo-eval bash jobs/yolo_benchmark.sh` for annotated images, a video, accuracy metrics and synchronized GPU timing. The detector is an optional environment separate from physics. It does not yet drive robot grasps. See [the evaluation protocol and setup](yolo-testing.md).

Full table presets now separate initial walls, dealt hands and a playing snapshot. They conserve all physical tile counts and use upright hands, face down walls, face up discards and exposed melds. Taiwanese and Riichi presets are separate. These larger table fixtures have no arms and do not establish full table reachability. See [the layout research and commands](mahjong-table-layout.md).

## Requested tile selection tests

The coordinator can select a named face such as Five Dots, Seven Bamboo or East Wind, distinguish duplicate physical copies and refuse missing or unreachable requests. Run `jobs/tile_selection.sh` through `tspgpu` for tests and recorded demonstrations. These are explicitly oracle based selection and physical manipulation tests. They do not run YOLO. See [case definitions, success criteria and commands](tile-selection-tests.md).

## Draw and discard playing turn

A turn demo now draws a physical tile, discards a requested tile and inserts the new tile into the freed hand slot. It also supports immediately discarding the drawn tile. Physical hand sizes of 13 and 16 are supported. Two hand tiles are laid face up in reachable work slots, with the remainder upright in a reserve row. The draw tile is presented at a face up station. Wall extraction, flipping, dense upright hand manipulation and game strategy remain future work. See [the turn sequence, limits and commands](playing-turn.md).

## Physical LACK table preview

The [LACK setup](lack-setup.md) models one edge mounted SO-101, the measured 22 × 30 × 15 mm two color tiles, and a proposed overhead RGB‑D camera. The demo saves camera coverage, aligned depth, and the result of a physical tile relocation.
