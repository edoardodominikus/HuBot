import json
import sys

import cv2
import numpy as np
import pytest

from scripts import d435i_table_pose as pose


@pytest.fixture
def saved():
    folder = pose.ROOT / "outputs/lack_d435i/first_pick_camera"
    original = json.loads((folder / "marker_pose.json").read_text())
    frame = cv2.imread(str(folder / "rgb.png"))
    return (
        frame,
        np.array(original["camera_matrix"]),
        np.array(original["distortion_coefficients"]),
        original,
    )


def test_pose_consensus_and_axes(saved):
    frame, k, d, original = saved
    report, _ = pose.estimate([frame] * 30, 96, k, d)
    assert report["sample_count"] == 30
    np.testing.assert_allclose(
        report["camera_position_in_marker_m"],
        original["camera_position_in_marker_m"],
        atol=0.002,
    )
    camera = np.array(report["camera_position_in_table_m"])
    rotation = np.array(report["camera_to_table_rotation"])
    np.testing.assert_allclose(
        rotation.T @ camera + report["marker_to_camera_translation_m"], 0, atol=1e-9
    )
    assert camera[0] < 0 and camera[2] > 0 and 38 < report["downward_angle_deg"] < 41


def test_reject_missing_or_unstable_marker(saved):
    frame, k, d, _ = saved
    with pytest.raises(RuntimeError, match="usable frames"):
        pose.estimate([frame] * 19 + [np.zeros_like(frame)] * 11, 96, k, d)
    with pytest.raises(RuntimeError, match="Unstable"):
        pose.estimate([frame] * 20 + [np.roll(frame, 10, axis=1)] * 10, 96, k, d)


def test_capture_writes_candidate_once(saved, monkeypatch, tmp_path):
    frame, *_ = saved
    monkeypatch.setattr(
        sys,
        "argv",
        ["d435i_table_pose.py", "--saved-intrinsics", "--output-dir", str(tmp_path)],
    )
    monkeypatch.setattr(pose, "live_frames", lambda: iter([frame] * 30))
    pose.main()
    output = tmp_path / "marker_pose.json"
    initial = output.read_bytes()
    assert not json.loads(initial)["arm_offset_verified"]
    assert (tmp_path / "overlay.png").exists()
    with pytest.raises(SystemExit) as error:
        pose.main()
    assert error.value.code == 1 and output.read_bytes() == initial


def test_printed_grid_keeps_stability_limits():
    folder = pose.ROOT / "outputs/integration/aruco_wvmbdst8"
    if not folder.exists():
        pytest.skip("Printed grid batch not present")
    frames = [cv2.imread(str(folder / f"{n}.png")) for n in range(30)]
    k, d, _ = pose.saved_intrinsics()
    result, _ = pose.estimate(frames, 96, k, d, printed=True)
    assert result["sample_count"] >= 20 and result["printed_grid"]
    assert result["reprojection_rms_px"] <= 1
    frames[-5:] = [np.roll(frame, 10, axis=1) for frame in frames[-5:]]
    with pytest.raises(RuntimeError, match="Unstable"):
        pose.estimate(frames, 96, k, d, printed=True)
