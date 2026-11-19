# Future LeRobot demonstrations

No dataset recording has been started or implemented in this session.

After reliable single arm control and camera verification, use the installed LeRobot dataset API and recording workflow. Build an adapter that returns the exact six joint action features expected by `so101_follower`. Preserve the calibration and normalization convention with the dataset metadata.

Each synchronized step should eventually contain:

1. RGB images under `observation.images.wrist` and an optional fixed camera key. Specify the actual RGB color order, dimensions and frame rate. Do not silently mix OpenCV BGR with RGB.
2. Measured joint positions under `observation.state`, with the six motor names and their order in feature metadata.
3. The six action targets actually accepted by the control loop under `action`, after clamping or rejection. Do not substitute measured states for commanded actions.
4. An episode-relative timestamp and frame index. Use a monotonic clock for alignment, retain capture and command timing in diagnostics, and document camera latency. The dataset writer manages episode and task indices.
5. A clear task description, an episode boundary, and a success or failure annotation.

Start with one simple task and repeatable camera placement. Review synchronization and a sample episode before collecting a larger dataset. Retain the exact package lock, calibration hashes, motor inventory and camera configuration with every collection session.

Future ACT and flow matching policy work will be separate tasks. Installing hardware software does not authorize training. All future training and policy inference commands must live in `jobs/*.sh`, report whole-job `progress N/TOTAL`, and be submitted through the existing shared reservation-aware GPU wrappers. Inspect the shared queue, its two slots, reservations and compute processes before any submission. Do not create a new socket or queue.
