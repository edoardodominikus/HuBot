# Verified results

Measured on November 7, 2026, using pinned MuJoCo 3.3.7 and one reserved RTX 3090 for rendering. Physics used the CPU. The machine report is in `outputs/environment.json`.

The final benchmark completed 14 of 14 trials successfully, with 26 of 26 verified grasps and 26 successful placements. Maximum horizontal placement error was 0.996 mm. There were 0 detected forbidden collision steps and 0 joint limit violation steps under the thresholds documented in the README.

| Task | Seeds | Successful trials | Placements | Maximum error (mm) |
| --- | --- | ---: | ---: | ---: |
| relocate, oracle | 21, 22, 23, 24, 25 | 5/5 | 5 | 0.802 |
| dual_sort, oracle | 21, 22, 23 | 3/3 | 12 | 0.812 |
| relocate, vision | 21, 22, 23 | 3/3 | 3 | 0.996 |
| row, oracle | 21, 22, 23 | 3/3 | 6 | 0.813 |

Source positions vary by only 1 mm in each planar direction around configured fixtures. This is a repeatability check in a deliberately simple workspace. It is not a success estimate for arbitrary positions, rotations, clutter, different tile sizes or real hardware.

## Physics and rendering

| Scene | Simulated time (s) | Physics wall time (s) | Steps per second |
| --- | ---: | ---: | ---: |
| 0 arms, 4 tiles | 10 | 0.0462 | 108124 |
| 1 arms, 4 tiles | 10 | 0.1013 | 49358 |
| 2 arms, 4 tiles | 10 | 0.1603 | 31191 |

At 640 × 480, the first RGB frame took 79.38 ms. The mean of 30 warm frames was 0.348 ms. A combined tabletop physics and RGB loop rendered 90 frames over 3.06 simulated seconds in 0.0453 wall seconds. These are offscreen timings without display pacing.

The whole benchmark used 45.01 wall seconds and 45.10 process CPU seconds. Mean process CPU utilization was 100.2% of one logical core. Peak process resident RAM was 1224.8 MiB across the repeated in-process trials. Sampled peak whole device GPU memory was 640 MiB, including desktop services. Sampled peak utilization was 26%. The sampling interval was 0.2 seconds, so short peaks can be missed.

## Perception and cameras

The unoccluded four tile camera benchmark detected all four suit markers. Maximum planar localization error was 0.226 mm. Maximum yaw error, modulo 180 degrees, was 4.93 degrees. This evaluation uses simulator poses only as a separate reference, not as detector input.

Example overhead, front, left wrist and right wrist images are saved under `outputs/benchmark`. The wrist cameras were rendered at the initial robot pose. Their usefulness for grasping has not been evaluated.

## Tests and display

The original manipulation suite contained 14 passing tests. The suite now contains 37 passing tests, including seven full table layout checks, nine requested tile selection checks and seven playing turn checks. It includes subprocess execution of all four public manipulation and scene demonstration commands. Results are stored in `outputs/tests.xml`. A fresh virtual environment installation also completed successfully.

Native GLFW window creation stalled and was terminated by a timeout. The EGL window attempt also reported DRI3 display errors. Offscreen NVIDIA EGL rendering is verified. The OpenCV RGB preview loop created an X window and exited cleanly. Desktop screenshot capture did not reliably verify its visible pixels, so remote desktop display quality remains unresolved.

## Failures resolved and remaining limitations

The initial dual arm fixture placed source tiles too close to the opening jaw sweep. Two placements ended on their edges and failed validation. Source spacing was increased before the successful trials. A row fixture needed radial initial alignment to avoid corner interference. The green detector initially confused bright table reflections with tile faces. Geometric contour checks fixed the tested scenes. An area moment orientation estimate reduced the final RGB placement error.

The simulator still has no general clutter collision planner, simultaneous manipulation, automatic retry recovery, complete Mahjong character recognition, hardware backend or validated real robot safety. No learned model, ROS integration, Nano deployment or multi GPU training was attempted.
