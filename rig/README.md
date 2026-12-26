# The Team 7 rig

These files describe **one physical setup**: our two SO-101 arms, our D435i and our table, as they stood on 21 December 2026. On other hardware they are examples only. `bash scripts/restore_rig.sh` copies them to the places the programs read. See [How to reproduce HuBot](../docs/reproduce.md).

| Path | What it is |
| --- | --- |
| `../hardware/configs/calibration/` | **The LeRobot servo calibration in use**, `so101_left.json` and `so101_right.json` |
| `../hardware/configs/motion.left-validated.json`, `right/motion.right-validated.json` | The final speeds and joint limits, with every approval switched off |
| `../configs/real_joint_map*_calibrated.yaml` | The fitted arm models in use |
| `../configs/wrist_camera*.json` | Wrist camera lens calibration |
| `table_survey/` | Overhead camera pose, table survey, reference picture (18 December) and D435i factory geometry |
| `recorded/` | Earlier surveys (13 and 14 December). The simulated table and the tests need them |
| `arm_check/` | Read only joint check of both arms, needed at startup |
| `web_motion/default_pose.json` | Saved default position of each arm |
| `settings/` | Serial ports, camera ports and arm identity |
| `corrections/` | Small position corrections learned during the last runs. For reference only, they are not restored |
| `calibration/backups/` | Every LeRobot calibration and motor register backup since 12 November |
| `calibration/verification/` | Reports that the saved calibration matches the motors |
| `calibration/joint_tests/` | First powered tests of each joint |
| `calibration/plans/`, `calibration/fits/` | Plans and fit reports of the automatic calibration sweeps |

Some details to know:

1. **Do not edit `table_survey/marker_pose.json`.** `survey.json` stores its SHA256. That is why it still contains a path from the lab computer.
2. `settings/right/hardware.json` had an old calibration hash from 25 November. It was corrected here to the 14 December calibration. Nothing else was changed.
3. The approvals and confirmations inside `settings/` were given by our operator for our arms. They do not apply to yours.
4. The learned corrections are tied to the exact motion file that was active. Switching approvals on changes that file, so the program starts learning again from zero.
