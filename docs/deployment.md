# Physical integration and portability

## When the SO-101 arms arrive

The physical backend is intentionally unavailable. `RealSO101Backend` raises `NotImplementedError`. The current software must not be connected to powered arms as if it were a validated controller.

1. Record the actual follower arm revision, servo models, supply voltage, controller interfaces and serial identities. Match those to the supported LeRobot hardware revision before choosing dependencies. Keep each arm on a stable USB device path. Verify electrical ratings from the supplied hardware documentation.
2. Measure the base transforms, table plane, tile dimensions, mass and jaw contact surfaces. Update the configuration, then compare simulated FK against measured tool poses. The current arm mounts are independent tabletop fixtures and do not reproduce the XLeRobot cart.
3. Calibrate joint zero offsets, directions and safe ranges with the supported manufacturer procedure. Simulation radians must be converted explicitly into calibrated motor units. Never send simulation joint coordinates directly to raw servo registers.
4. Implement a hardware adapter with state feedback, timestamped joint commands, velocity and acceleration limits, communication timeouts, emergency stop handling and the documented torque disable command. Make the safe state on process interruption explicit. Validate torque disable and stop behavior before autonomous motion.
5. Begin with one unloaded arm, low speed and a clear workspace. Check each joint direction and joint limit. Test the second arm separately. Confirm a physical stop can interrupt either controller independently.
6. Calibrate the real RGB camera intrinsics and its transform to the table frame. The current geometric plane intersection can be reused. Account for distortion before intersecting rays. Validate localization against measured table markers before using it for a grasp.
7. Test open jaw clearance without a tile, then static grasps near the table. Use measured jaw friction and conservative grip force. Add grasp feedback and a bounded retry or safe retreat strategy before expanding workspace coverage.
8. Reintroduce the robot independent task coordinator only after motion and stop behavior pass on hardware. Simulation collision checking is a planning aid and does not establish physical safety.

Separate camera processing from the time critical motor loop. The motor loop should consume validated, bounded trajectories and stop safely when observations or commands become stale. Large neural model inference is not required for this demonstration.

## RTX 4060 laptop

The current pipeline needs no neural model and no second GPU. The workstation benchmark records process RAM and whole device GPU memory in `outputs/benchmark/report.json`. These are workstation measurements, not a promise of identical laptop use or latency.

1. Copy the whole repository, including `assets`, `configs` and the pinned lock file. Use Ubuntu and Python 3.12 for the closest tested environment. A persistent virtual environment should live on a filesystem supporting symlinks.
2. Run `bash scripts/setup.sh`, or set `MAHJONG_VENV` to the desired Linux filesystem location. Set `MAHJONG_PYTHON` to that environment's Python when submitting jobs.
3. Check the existing GPU driver and EGL support. Do not replace drivers or CUDA merely to match the workstation version. A CUDA toolkit and PyTorch are not needed by standard MuJoCo physics or this OpenCV detector.
4. If the shared queue wrappers are already installed, use their configured single queue and reservation system. On a laptop without those wrappers, their setup is a separate explicit infrastructure task. Do not silently create another queue or bypass reservations.
5. Run the tests, then the four headless demonstrations and the benchmark through that machine's approved wrapper. Inspect the recorded renderer name, timings and memory. Reduce rendering frequency or image resolution if needed, and revalidate localization if camera settings change.
6. Calibrate the physical camera and arm on the laptop independently. Passing workstation simulation tests does not validate physical control timing.

The source package is currently installed in editable mode from the repository. Asset and configuration lookup expects that repository layout. A standalone wheel with bundled assets has not been implemented or tested. Python 3.13 and other operating systems have not been validated.

## Jetson Nano

No Nano deployment has been attempted. It is not required for the December demonstration. Check its installed JetPack, Ubuntu, Python, CUDA, ARM64 package availability and available memory before planning a port. The workstation's Python 3.12 dependency lock is not an assertion of compatibility with the original Nano. Start with lightweight OpenCV and hardware control. Consider TensorRT only after checking support in the installed JetPack stack. Modern PyTorch wheels must not be assumed available.

## GPU queue observations

All workstation runs used the existing `/tmp/socket-ts.1000` shared socket and its two slots. No queue configuration, driver or CUDA changes were made. Each job requested one GPU using `tspgpu`. Both GPUs were used only for independent validation jobs when the wrapper allocated them.

The installed wrapper coordinates reservation acquisition and waits for workload workers before releasing reservations. It does not filter GPU eligibility before Task Spooler grants a slot. Jobs waiting for specific occupied GPUs could therefore occupy both slots and block otherwise eligible jobs. This project used `tspgpu` and short sequential submissions, which avoided that pattern in the observed runs. Efficient scheduling for every possible mixture of queued GPU requirements is not claimed. Shared infrastructure was not modified.

Desktop graphics processes are excluded from compute occupancy by the existing wrapper's configured policy. Unmanaged processes can still start outside the reservation system. The benchmark's GPU memory is whole device usage, including desktop services and any other device users. Short GPU activity can be missed by the 0.2 second sampling interval.
