import argparse
import json

import cv2
import numpy as np

from xlerobot_mahjong.robot import ArmController
from xlerobot_mahjong.scene import Scene


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--headless", action="store_true")
    args = p.parse_args()
    s = Scene(arms=1)
    a = ArmController(s)
    q = np.array([0, -0.6, 0.8, 0.9, 0, 1.2])
    a.move_joints(q, 2)
    target = a.forward(q)[0]
    solved = a.inverse(target, seed=q)
    np.testing.assert_allclose(a.get_joint_positions(), q, atol=0.003)
    a.close_gripper()
    a.open_gripper()
    cv2.imwrite(
        "outputs/single_arm_control.png",
        cv2.cvtColor(s.rgb("front"), cv2.COLOR_RGB2BGR),
    )
    print(
        json.dumps(
            {
                "success": True,
                "joint_positions": a.get_joint_positions().tolist(),
                "fk_position": target.tolist(),
                "ik_position_error_m": float(
                    np.linalg.norm(a.forward(solved)[0] - target)
                ),
            }
        )
    )
    if not args.headless:
        from xlerobot_mahjong.viewer import preview

        preview(s, 3)
    s.close()


if __name__ == "__main__":
    main()
