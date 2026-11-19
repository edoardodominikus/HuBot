# Upstream selection and provenance

The selected model is the `robotstudio_so101` MJCF shipped by [LeRobot SO-101 tabletop](https://huggingface.co/lerobot/so101-tabletop-mujoco/tree/43a427cc783cd2c09445cf341bea6bb5bd9c22d1). The pinned snapshot is `43a427cc783cd2c09445cf341bea6bb5bd9c22d1`. Its model card identifies the robot as a MuJoCo Menagerie model derived from TheRobotStudio. The original README, changelog and Apache 2.0 license are preserved next to the model. Every vendored file has a SHA256 in `assets/robots/manifest.json`. No upstream robot mesh or XML was modified.

This was the most practical starting point because it already contains arm inertias, calibrated joint ranges, position actuators, collision primitives, segmented jaw collision meshes, a gripper frame and a wrist camera. The tabletop package itself pins MuJoCo 3.3.7. This project uses the same MuJoCo version and directly composes models using `MjSpec.attach`, which the upstream environment also uses. The full LeRobot environment server, Docker and learning packages are not required.

The two arms are independently attached with `left_` and `right_` prefixes. The original contact geometry and actuator force limits remain in place. Only the enclosing tabletop solver settings differ, using a 2 ms timestep and 100 solver iterations for stable small tile contacts. These are simulation choices, not measured servo specifications.

## Resources inspected

1. [XLeRobot repository](https://github.com/Vector-Wangel/XLeRobot), inspected commit `b017b5e6354bd9f61f4247a920c72622ca0aade0`. The current repository includes native MuJoCo XML in `simulation/mujoco`, as well as URDF and ManiSkill models. Its full MuJoCo robot includes mobile base joints and uses joint names such as `Rotation_L`, `Pitch_L` and `Jaw_L`. Its limits and conventions are different from the selected tabletop SO-101 model. It was not treated as a drop in equivalent. The full cart was unnecessary for the initial tabletop contact demonstration. Saved XML copies and a file tree are in `outputs/research`.
2. [XLeRobot documentation](https://xlerobot.readthedocs.io/en/latest/), accessible through the web research tool. Direct workstation HTTP requests returned 403. This difference is recorded in `outputs/research/urls.json`.
3. [LeRobot repository](https://github.com/huggingface/lerobot), inspected commit `d490e472a5d1a207cfe0255caaaf74b6d66e4656`. Its hardware, calibration and EnvHub APIs are relevant to future integration. LeRobot was not installed, and compatibility of the future physical backend with that API has not been tested.
4. [SO-101 tabletop model](https://huggingface.co/lerobot/so101-tabletop-mujoco), the selected source described above. Its source and robot model declare Apache 2.0 licensing. Robot license text is vendored. Only the robot assets were reused for the simulation. The original upstream environment source is archived for research, not executed.
5. [MuJoCo repository](https://github.com/google-deepmind/mujoco), inspected current commit `7b2ef804ae01b8bd62679ecda7eb0afdf73ad4f7`. The actual runtime is the pinned Python wheel 3.3.7, not this current source checkout.
6. [MuJoCo documentation](https://mujoco.readthedocs.io/en/stable/), reachable through the web tool, although its landing page had no extracted text and direct workstation HTTP requests returned 403.

There was no verified drop in solver found in the selected tabletop assets. Position IK therefore uses MuJoCo site Jacobians with bounded SciPy least squares. Full pose IK uses the same FK with numerical rotation derivatives and a weighted orientation residual. It reports unreachable poses explicitly. Five pose joints do not provide arbitrary six dimensional tool poses.

## Joint convention

All joint values and limits below are radians copied from the pinned model. Prefix names with the desired arm name when addressing the composed simulation.

| Joint | Lower | Upper |
| --- | ---: | ---: |
| shoulder_pan | -1.91986 | 1.91986 |
| shoulder_lift | -1.7453293 | 1.7453293 |
| elbow_flex | -1.69 | 1.69 |
| wrist_flex | -1.658063 | 1.658063 |
| wrist_roll | -2.7438473 | 2.8412063 |
| gripper | -0.174533 | 1.7453292 |

The gripper is one fixed jaw and one hinged jaw. It is not a true parallel linkage. Tests verify opening, closing and physical frictional pickup. The 12 V ordered hardware may require different torque limits and calibration. None of these model values is a verified specification of that particular kit.

Procedural texture generation is in `scripts/generate_textures.py`. Those demonstration textures were created for this repository. Bamboo strokes, a numeral, dots and an honor letter provide four simple suit cues. They do not reproduce a complete set of Mahjong characters.
