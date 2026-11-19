# Review of the requested automatic calibration fork

Reviewed 2026-11-13. This is a static source review. No fork modules, tests or hardware commands were executed. The installed environment remains LeRobot 0.7.0.

Later update on 2026-11-13: the controller was reconnected and the official manual calibration succeeded. Its saved file and all six motor offsets and limits were verified by read-only checks. The connection failure described below is the historical state at review time. See `STATUS.md` for current results. Automatic calibration remains untested.

Repository: https://github.com/stepankandrushin/lerobot

The feature is on branch `auto-calibration`, commit `d55915e610c8df8987a85faf33e495eb73ae3de0`. The default `main` branch inspected points to `d8a09caa9fbae5218bec26239367bad40d7070c7`. A partial Git clone is retained under `vendor/lerobot-stepankandrushin`, and source excerpts under `vendor/auto-calibration-review`. They are reference material and are not installed.

## What the feature does

The branch adds `--auto=true` to its calibration CLI and adds a powered calibration engine plus a model-specific SO101 motion plan. An operator still places the arm manually into a particular folded start pose. The routine then enables torque on all six servos, moves the arm itself, and discovers travel from stalls against mechanical stops.

The plan first unfolds the wrist, shoulder lift and elbow. It then sweeps the shoulder lift and elbow together, later sweeps wrist roll, gripper and wrist flex together, and eventually sweeps the base before folding the arm again. Other joints actively hold their positions. A wrist roll without a stopper can turn a complete revolution and back. This is substantially broader powered motion than the requested first isolated joint test.

The default software goal progression is 200 encoder steps per second, about 17.6 degrees per second for a 4096-step turn. The follower plan requests torque limit 500 in units of 0.1 percent, capped to each servo's saved maximum torque limit. These are the author's settings, not settings validated for this assembled arm. Hardware Goal_Velocity is set to zero, meaning no hardware speed cap in the implementation. Motion speed is controlled by the software target loop, with the default goal lead bounded to three times a four degree stall lag. That bound is not zero motion after an interpreter stall or a lost connection.

## Safeguards and limits found in the code

1. It writes measured positions as initial targets, reads the targets back, and then enables torque. Unexpected movement at torque enable aborts the run.
2. It includes transfer retries, movement timeouts, stall detection, expected range checks and load-based external contact checks. It attempts to restore changed registers and disable torque on failure.
3. Cleanup is still serial communication. It can fail if the cable, controller or motor power is lost, as occurred in our manual calibration. Source descriptions of guaranteed torque off must not be interpreted as a physical guarantee.
4. `_clear_overload()` cycles torque off and on to clear the overload status, then resumes holding. This behavior needs specific review against the user's requirement not to bypass hardware protection errors. It has not been accepted for this setup.
5. The motion plan assumes standard assembly directions, mechanical travel, folded pose and clearance. The supplied kit has an upgraded TPU gripper and a wrist camera. Its actual clearances, travel and cable routing are unverified. The fixed gripper range expectation is 128 to 152 degrees. Do not disable range or contact checks just to accept this kit.
6. The author describes firmware 3.10 mode-switching and goal-profile behavior, which is relevant because our motors reported firmware 3.10. Those behavioral claims were not independently tested on our arm. The implementation switches operating mode with torque off, then performs its sweeps in position mode.
7. The test file uses a simulated `SimArm` and mock buses. Its presence is useful review evidence, but the tests were not run and do not validate our physical robot.

## Compatibility

The branch declares LeRobot 0.6.2 and uses the Python Feetech SDK bus implementation. This project is installed with LeRobot 0.7.0 and Rustypot's serial motor bus. The installed calibration CLI configuration only contains `teleop` and `robot`, so `--auto=true` is not available here. Copying a CLI flag or one source file is not a verified integration. Some bus API names overlap, but runtime, register persistence and error-handling compatibility have not been validated.

The fork's dependencies also cap some packages below versions in the existing environment. Any evaluation should use a separate environment with a pinned commit rather than replacing this working environment. An offline simulated test review should precede any request to run the powered procedure.

## Current hardware blocker

Our official manual calibration failed at 2026-11-12 21:24:35, during a sync position read from motor 1. Subsequent torque-off cleanup requests timed out for all six motors. No completed calibration JSON was saved. The original on-motor settings were backed up before calibration, but homing offsets and standard configuration had already been changed by the approved procedure before the failure.

On the 2026-11-13 host check, `/dev/ttyACM0` and the recorded stable serial link are absent. This proves the controller is not currently enumerated at that path. It does not establish why communication was lost during calibration. No automatic retry or additional motor requests were sent.

Restore controller USB enumeration, check the actual motor supply and bus cabling, reapply the temporary serial ACL if needed, and verify read-only communication before considering either calibration method. The first-arm recommendation remains to complete the official manual calibration once communication is stable. Powered automatic calibration requires separate explicit approval after its exact motion plan and safety behavior have been reviewed for this kit.

## Status

| Check | Result |
| --- | --- |
| Requested fork and feature branch identified | PASS |
| Implementation, plan, CLI, documentation and test source reviewed | PASS |
| Fork installed or integrated | NOT TESTED |
| Fork simulation tests executed | NOT TESTED |
| Automatic calibration on the physical arm | NOT TESTED |
| Previous official manual calibration | FAIL |
| Current controller enumeration | FAIL |

Source links at the reviewed commit:

1. https://github.com/stepankandrushin/lerobot/blob/d55915e610c8df8987a85faf33e495eb73ae3de0/docs/source/so101.mdx
2. https://github.com/stepankandrushin/lerobot/blob/d55915e610c8df8987a85faf33e495eb73ae3de0/src/lerobot/motors/feetech/auto_calibration.py
3. https://github.com/stepankandrushin/lerobot/blob/d55915e610c8df8987a85faf33e495eb73ae3de0/src/lerobot/robots/so_follower/auto_calibration_plan.py
4. https://github.com/stepankandrushin/lerobot/blob/d55915e610c8df8987a85faf33e495eb73ae3de0/tests/motors/test_feetech_auto_calibration.py
