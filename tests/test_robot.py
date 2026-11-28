import numpy as np
import pytest

from demos.lack_clamps import configure_direct_clamps, measure_base_alignment
from demos.lack_upright_grip import grip_fixture
from xlerobot_mahjong.manipulation import MujocoRobotBackend, OraclePerception
from xlerobot_mahjong.robot import ArmController
from xlerobot_mahjong.scene import Scene


def test_control_fk_ik_limits_and_gripper():
    s = Scene(arms=1)
    a = ArmController(s)
    q = np.array([0, -0.6, 0.8, 0.9, 0, 1.2])
    target = a.forward(q)[0]
    solved = a.inverse(target, seed=q)
    np.testing.assert_allclose(a.forward(solved)[0], target, atol=0.002)
    a.move_joints(q, 2)
    np.testing.assert_allclose(a.get_joint_positions(), q, atol=0.003)
    np.testing.assert_allclose(a.get_end_effector_pose()[0], target, atol=0.002)
    a.close_gripper()
    assert a.get_joint_positions()[-1] < 0.0
    a.open_gripper()
    assert a.get_joint_positions()[-1] > 1
    with pytest.raises(ValueError):
        a.inverse([5, 0, 0])
    with pytest.raises(ValueError):
        a.move_joints([8] * 6)


def test_dual_independent():
    s = Scene(arms=2)
    a = ArmController(s, "left")
    b = ArmController(s, "right")
    q = np.array([0, -0.6, 0.8, 0.9, 0, 1.2])
    b.move_joints(q, 2)
    before = b.get_joint_positions()
    a.move_joints(q, 2)
    np.testing.assert_allclose(b.get_joint_positions(), before, atol=0.003)
    assert not np.intersect1d(a.aids, b.aids).size


def test_lack_clamps_align_stock_flanges():
    config, _ = grip_fixture(17.1, 0, dual=True)
    configure_direct_clamps(config)
    scene = Scene(config, arms=2)
    try:
        for side, expected_y in (("left", 0.17), ("right", -0.17)):
            alignment = measure_base_alignment(scene.model, scene.data, side)
            assert alignment["flange_rear_offset_m"] == pytest.approx(0, abs=1e-6)
            assert alignment["flange_bottom_offset_m"] == pytest.approx(0, abs=1e-6)
            assert alignment["flange_inside_tabletop"]
            assert scene.data.body(side + "_base").xpos[1] == pytest.approx(expected_y)
    finally:
        scene.close()


def test_physical_pick_place():
    s = Scene(arms=1)
    s.set_tile_pose(0, [-0.07, -0.14, 0.008, 1, 0, 0, 0])
    s.step(0.5)
    result = MujocoRobotBackend(s).pick_place(
        OraclePerception(s).observe()[0], [-0.015, -0.14, 0.007]
    )
    assert result["grasp_success"] and result["placement_success"], result
    assert result["forbidden_collision_steps"] == 0
    assert result["joint_limit_violation_steps"] == 0


def test_pose_ik_and_arm_collision_guard():
    s = Scene(arms=2)
    a = ArmController(s)
    R = np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0.0]])
    q = a.inverse([-0.06, -0.14, 0.012], R)
    pos, rot = a.forward(q)
    np.testing.assert_allclose(pos, [-0.06, -0.14, 0.012], atol=0.002)
    np.testing.assert_allclose(rot, R, atol=0.01)
    s.model.body("right_base").pos[:] = s.model.body("left_base").pos
    assert not a.collision_free(np.zeros(6), np.zeros(6))


def test_lane_coordinator_rejects_conflict():
    from xlerobot_mahjong.planning import TaskCoordinator

    s = Scene(arms=1)
    s.set_tile_pose(0, [-0.07, -0.14, 0.008, 1, 0, 0, 0])
    coordinator = TaskCoordinator({"left": MujocoRobotBackend(s)})
    with pytest.raises(ValueError, match="separated"):
        coordinator.execute(OraclePerception(s).observe()[0], [0, 0.1, 0.007])
