import numpy as np

from xlerobot_mahjong.perception import CameraCalibration, VisionPerception
from xlerobot_mahjong.scene import Scene


def test_projection_roundtrip_and_rgb_localization():
    s = Scene()
    s.step(1)
    try:
        cal = CameraCalibration.from_mujoco(s.model, s.data)
        points = np.array([[0, 0, 0], [0.1, 0.05, 0], [-0.1, -0.1, 0]])
        np.testing.assert_allclose(
            cal.pixel_to_plane(cal.world_to_pixel(points)), points, atol=1e-10
        )
        detected = VisionPerception(cal).observe(s.rgb())
        assert len(detected) == 4, [(t.identity, t.position.tolist()) for t in detected]
        for t in detected:
            assert np.linalg.norm(t.position[:2] - s.tile_pose(t.identity)[:2]) < 0.002
    finally:
        s.close()
