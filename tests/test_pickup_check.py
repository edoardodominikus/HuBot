import json
import time
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.d435i_table_pose import TABLE_TO_MARKER
from scripts.pickup_check import PickupCheck


@pytest.fixture
def check(tmp_path):
    K = [[900, 0, 640], [0, 900, 360], [0, 0, 1]]
    pose = dict(
        marker_id=0,
        marker_black_width_mm=96,
        rgb_size_px=[1280, 720],
        marker_dictionary="DICT_4X4_50",
        camera_matrix=K,
        distortion_coefficients=[0] * 5,
        marker_to_camera_rotation=(np.diag([1, -1, -1]) @ TABLE_TO_MARKER.T).tolist(),
        marker_to_camera_translation_m=[0, 0, 0.6],
    )
    geometry = dict(
        serial="test",
        depth_K=[[450, 0, 424], [0, 450, 240], [0, 0, 1]],
        rgb_K=K,
        rotation_column_major=np.eye(3).flatten().tolist(),
        translation_m=[0.015, 0, 0],
        mm_per_unit=1,
    )
    a, b = tmp_path / "pose", tmp_path / "geometry"
    a.write_text(json.dumps(pose))
    b.write_text(json.dumps(geometry))
    return PickupCheck(a, b)


def test_registration_and_wrong_layer(check):
    depth = np.zeros((480, 848), np.uint16)
    depth[235:246, 407:418] = 572
    result = check.inspect(depth, [640, 360], "upper", 1, 2)
    assert result["projected_surface_mm"] == [0, 0, 28]
    assert not result["motion_allowed"] and not result["calibration_verified"]
    assert "disagrees" in check.inspect(depth, [640, 360], "lower", 1, 2)["reason"]
    depth[:] = 586
    assert check.inspect(depth, [640, 360], "lower", 1, 2)["height_mm"] == 14
    depth[240:] = 572
    assert "Mixed" in check.inspect(depth, [640, 360], "upper", 1, 2)["reason"]
    depth[:] = 0
    assert "Insufficient" in check.inspect(depth, [640, 360], "lower", 1, 2)["reason"]
    with pytest.raises(ValueError, match="80 ms"):
        check.inspect(depth, [640, 360], "upper", 0, 81000000)
    with pytest.raises(ValueError, match="outside table"):
        check.inspect(depth, [0, 0], "upper", 0, 1)


def test_live_fail_closed(check):
    def feed(image):
        return SimpleNamespace(
            device={"usb_port": "1"}, error=None, get=lambda: (image, time.monotonic())
        )

    feeds = dict(
        rgb=feed(np.zeros((720, 1280, 3), np.uint8)),
        depth=feed(np.full((480, 848), 572, np.uint16)),
    )
    assert check.live(feeds, (640, 360), "upper")["jpeg"]
    feeds["depth"].error = "timeout"
    with pytest.raises(ValueError, match="stale"):
        check.live(feeds, (640, 360), "upper")
    feeds["depth"].device["usb_port"] = "2"
    with pytest.raises(ValueError, match="USB"):
        check.live(feeds, (640, 360), "upper")


@pytest.mark.parametrize("layer,height", [("lower", 14), ("upper", 28)])
@pytest.mark.parametrize("bias", [-8, 4])
def test_local_table(check, layer, height, bias):
    """Render a flat tabletop with an independent depth bias and one face."""
    from scripts.tile_face import select_face

    rgb = np.full((720, 1280, 3), 188, np.uint8)
    rgb[337:384, 623:658] = [55, 100, 62]
    depth = np.full((480, 848), 600 - bias, np.uint16)
    depth[229:252, 405:422] -= height
    d = select_face(check, rgb, depth, (640, 360), layer, 0, 50000000)
    assert d["reference_count"] >= 8
    assert d["raw_height_mm"] == bias + height
    assert d["raw_surface_mm"][2] == bias + height
    assert d["tabletop_mm"] == bias
    assert d["corrected_height_mm"] == height
    assert d["geometry"]["center_mm"][2] == height
    assert d["uncertainty_mm"] == 0
    assert d["layer_consistent"] and not d["motion_allowed"]
    assert not d["calibration_verified"]
    assert d["reference_surrounds_target"]
    # A surface outside the original 4 mm tolerance is never accepted.
    depth[229:252, 405:422] += 5
    d = select_face(check, rgb, depth, (640, 360), layer, 0, 50000000)
    assert not d["layer_consistent"] and "geometry" not in d
    assert "disagrees" in d["depth_status"]
    depth[:] = 0
    missing = select_face(check, rgb, depth, (640, 360), layer, 0, 50000000)
    assert "geometry" not in missing and missing["reference_count"] == 0


def test_reference_plane_guardrails():
    from scripts.local_table import fit_table

    a = np.arange(16) * np.pi / 8
    points = np.column_stack([50 * np.cos(a), 50 * np.sin(a), np.full(16, -5.0)])
    points[:, 2] += points[:, 0] * 0.035
    points[[2, 5, 9], 2] = 7
    table = fit_table(points, np.zeros(2))
    assert table.intercept == pytest.approx(-5)
    assert table.slope[0] == pytest.approx(0.035)
    assert len(table.samples) == 13
    with pytest.raises(ValueError):
        fit_table(points[:7], np.zeros(2))
    points[:, 2] = -5
    assert fit_table(points[:8], np.zeros(2)).margin < 0
    points[:8, 2] = 7
    with pytest.raises(ValueError):
        fit_table(points, np.zeros(2))


def test_printed_one_sided_depth_shadow():
    from pathlib import Path

    from scripts.pickup_check import replay

    folder = Path("outputs/integration/printed_trial_1654/frames/802500490295314")
    reg = Path("outputs/integration/d435i_factory_20261214.json")
    if not folder.exists() or not reg.exists():
        pytest.skip("Printed wall capture not available")
    row = replay(folder, reg, (987, 372), "upper")
    assert not row["reference_surrounds_target"]
    assert not row["layer_consistent"]
    assert row["reference_count"] >= 8
    assert row["corrected_height_mm"] == pytest.approx(
        row["raw_height_mm"] - row["tabletop_mm"], abs=0.02
    )
    assert "geometry" not in row and not row["motion_allowed"]
