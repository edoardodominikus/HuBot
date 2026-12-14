from pathlib import Path

import cv2
import numpy as np
import pytest

from scripts.pickup_check import replay
from scripts.tile_face import fit_face


@pytest.mark.parametrize("angle", [-78, -42, 0, 22, 54, 89])
def test_face_rotation(angle):
    patch = np.full((161, 161, 3), 190, np.uint8)
    cv2.fillConvexPoly(
        patch,
        cv2.boxPoints(((77, 88), (44, 60), -angle)).round().astype("i"),
        (55, 94, 61),
    )
    delta, yaw, _ = fit_face(patch)
    assert np.linalg.norm(delta - [-4, 1.5]) < 1
    assert abs((yaw - angle + 90) % 180 - 90) <= 3


def test_no_edges():
    with pytest.raises(ValueError):
        fit_face(np.full((161, 161, 3), [50, 100, 50], np.uint8))


def test_connected_clicks():
    folder = Path("outputs/commissioning/gpu0.dhn0bQZi/capture/frames/783608932814777")
    reg = Path("outputs/integration/d435i_factory_20261214.json")
    if not folder.exists() or not reg.exists():
        pytest.skip("Recorded camera evidence unavailable")
    for pin in [(770, 308), (760, 309), (779, 311), (770, 300)]:
        result = replay(folder, reg, pin, "upper")
        assert np.linalg.norm(np.array(result["pin"]) - [770, 310]) <= 3
        assert result["face_samples"] >= 2 and not result["motion_allowed"]
        assert result["clicked_pixel"] == list(pin)
    assert replay(folder, reg, (740, 309), "upper")["pin"][0] < 750
    for pin, layer in [
        ((753, 308), "upper"),
        ((690, 275), "upper"),
        ((770, 308), "lower"),
    ]:
        assert "geometry" not in replay(folder, reg, pin, layer)
