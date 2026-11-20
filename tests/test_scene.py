import numpy as np

from demos.lack_d435i import create_scene
from xlerobot_mahjong.scene import Scene


def test_fall_settle_and_reset():
    s = Scene()
    z = s.tile_pose(0)[2]
    s.step(0.04)
    assert s.tile_pose(0)[2] < z
    s.step(3)
    for i in range(s.config["count"]):
        assert abs(s.tile_pose(i)[2] - 0.008) < 0.001
    assert np.max(np.abs(s.data.qvel)) < 0.001
    s.reset(3)
    a = s.data.qpos.copy()
    s.step(0.2)
    s.reset(3)
    np.testing.assert_allclose(a, s.data.qpos)
    assert not s.outside_workspace()


def test_push_collision_stack():
    s = Scene()
    s.set_tile_pose(0, [0, 0, 0.008, 1, 0, 0, 0])
    s.set_tile_pose(1, [0.05, 0, 0.008, 1, 0, 0, 0])
    s.set_tile_pose(2, [0, 0, 0.025, 1, 0, 0, 0])
    s.step(2)
    assert abs(s.tile_pose(2)[2] - 0.024) < 0.002
    s.set_tile_pose(2, [-0.1, 0.1, 0.008, 1, 0, 0, 0])
    j = s.model.joint("tile_0_free")
    s.data.qvel[j.dofadr[0]] = 1
    s.step(0.3)
    assert s.tile_pose(0)[0] > 0.005
    assert s.tile_pose(1)[0] > 0.051
    assert s.tile_pose(0)[2] > 0.006


def test_rgb():
    s = Scene()
    s.step(1)
    try:
        rgb = s.rgb()
        assert rgb.shape == (480, 640, 3)
        assert rgb.std() > 10
    finally:
        s.close()


def test_facedown_tile_and_workspace_detection():
    s = Scene()
    s.set_tile_pose(0, [0, 0, 0.06, 0, 1, 0, 0])
    s.step(1)
    assert abs(s.tile_pose(0)[2] - 0.008) < 0.001
    assert abs(s.tile_pose(0)[4]) > 0.99
    s.set_tile_pose(0, [0.5, 0, 0.008, 1, 0, 0, 0])
    assert 0 in s.outside_workspace()


def test_empty_lack_scene_keeps_both_arms_and_cameras():
    scene, arms, hand = create_scene(empty=True)
    try:
        assert scene.config["count"] == 0
        assert hand == []
        bodies = [scene.model.body(i).name for i in range(scene.model.nbody)]
        assert not any(name.startswith("tile_") for name in bodies)
        assert set(arms) == {"left", "right"}
        np.testing.assert_allclose(scene.model.geom("table").size, [0.275, 0.275, 0.025])
        cameras = ("rgbd", "d435i_ir_left", "d435i_ir_right", "left_wrist_cam", "right_wrist_cam")
        for camera in cameras:
            assert scene.model.camera(camera).id >= 0
    finally:
        scene.close()
