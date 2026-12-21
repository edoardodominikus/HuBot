"""Slot check on real right-arm hover frames (2026-12-15 W02 dry runs that stopped at hover).

In both frames the W02 tile sits between the printed W01 and W03 crosses (W01, W03 empty), while the
arm model reads it about 16 mm toward W03. The old absolute check accepted that tile for W03.
"""

from pathlib import Path

import cv2
import numpy as np
import pytest

from scripts import layout_register as lr
from scripts.layout_target import WALL
from scripts.real_arm_model import RealArmModel

RUNS = Path("/mnt/hdd/mahjongbot/grasp_runs")
FRAMES = {
    "20261215-012455-dry": {"shoulder_pan": 2043, "shoulder_lift": 1526, "elbow_flex": 2570, "wrist_flex": 2759, "wrist_roll": 2172},
    "20261215-000211-dry": {"shoulder_pan": 2071, "shoulder_lift": 1596, "elbow_flex": 2548, "wrist_flex": 2759, "wrist_roll": 2181},
    "20261215-004324-dry": {"shoulder_pan": 2043, "shoulder_lift": 1525, "elbow_flex": 2570, "wrist_flex": 2759, "wrist_roll": 2178},
}
MATCH = dict(across_mm=8.0, along_mm=15.0)


def old_right_model():
    """The right arm model before the 2026-12-16 calibration (original map, survey base): the 9 to 16 mm error
    these frames were saved with. The tests below check that the slot check copes with such a model."""
    model = RealArmModel(map_path=RealArmModel.__init__.__globals__["ROOT"] / "configs/real_joint_map_right.yaml", arm="right")
    model.base = np.array([-252.635, -185.0, 2.4]) / 1000
    return model


def _setup(run, name="hover_wrist"):
    path = RUNS / run / f"{name}.png"
    if not path.exists():
        pytest.skip("saved run not on this machine")
    model = old_right_model()
    frame = cv2.imread(str(path))
    from scripts.real_arm_model import fit_tile_wrist
    q = model.q(FRAMES[run])
    tiles, _, _ = fit_tile_wrist(model, frame, q, z=0.014)
    return model, frame, q, tiles


@pytest.mark.parametrize("name", ["hover_wrist", "stopped_wrist"])
@pytest.mark.parametrize("run", sorted(FRAMES))
def test_w02_tile_is_found_on_w02_and_not_on_its_neighbours(run, name):
    model, frame, q, tiles = _setup(run, name)
    assert len(tiles) == 1
    xy, yaw = WALL["W02"]
    t, info = lr.slot_gate(lr.register(model, frame, q, xy), tiles, xy, yaw, MATCH)
    assert t is tiles[0]
    assert info["margin_mm"] >= lr.MARGIN_MIN_MM
    assert np.hypot(*(np.array(info["table_mm"]) - xy)) < 8      # within the slot after correction
    assert abs(t["x_mm"] - xy[0]) > 6                               # the returned tile stays in the model frame
    for other in ("W01", "W03"):
        oxy, oyaw = WALL[other]
        with pytest.raises(ValueError, match="nothing on the slot"):
            lr.slot_gate(lr.register(model, frame, q, oxy), tiles, oxy, oyaw, MATCH)


def test_old_absolute_check_would_take_the_w02_tile_for_w03():
    model, frame, q, _ = _setup("20261215-004324-dry")
    from scripts.real_arm_model import detect_tile_wrist
    tiles, _, _ = detect_tile_wrist(model, frame, q, z=0.014, tile_size_mm=(30.0, 22.0))
    (x, y), _ = WALL["W03"]
    assert any(abs(t["x_mm"] - x) <= 8 and abs(t["y_mm"] - y) <= 15 for t in tiles)


def test_no_tiles_or_no_paper_refuses():
    reg = dict(centre=[0.0, 0.0], hypotheses=[])
    with pytest.raises(ValueError, match="printed layout"):
        lr.slot_gate(reg, [{"x_mm": 0, "y_mm": 0, "yaw_deg": 90}], (0, 0), 90, MATCH)
    reg = dict(centre=[0.0, 0.0], hypotheses=[(1.0, 0.0, 0.0, 0.0, 500)])
    with pytest.raises(ValueError, match="no tile"):
        lr.slot_gate(reg, [], (0, 0), 90, MATCH)


def test_close_rival_slot_refuses():
    tiles = [{"x_mm": -31.0, "y_mm": -185.0, "yaw_deg": 90.0}]
    hyps = [(2.00, 0.0, 0.0, 0.0, 500), (2.05, 0.0, 22.0, 0.0, 500)]   # same score one pitch over
    with pytest.raises(ValueError, match="another slot"):
        lr.slot_gate(dict(centre=[-31.0, -185.0], hypotheses=hyps), tiles, (-31.0, -185.0), 90.0, MATCH)
    hyps = [(2.00, 0.0, 0.0, 0.0, 500), (2.60, 0.0, 22.0, 0.0, 500)]
    t, info = lr.slot_gate(dict(centre=[-31.0, -185.0], hypotheses=hyps), tiles, (-31.0, -185.0), 90.0, MATCH)
    assert info["margin_mm"] == pytest.approx(0.6)


def test_size_fit_keeps_the_tile_when_the_jaws_hide_more_of_it():
    """Run 01:24: detect_tile_wrist found nothing (jaw mask plus the 25 mm dark-object rule removed 53% of the
    tile). The known-size fit finds it, and moves under 2 mm when 25 more pixels above the jaws are hidden,
    as when the arm is centred over the tile."""
    from scripts.real_arm_model import (
        FINGER_MASK_BY_ARM,
        detect_tile_wrist,
        fit_tile_wrist,
    )
    model, frame, q, tiles = _setup("20261215-012455-dry")
    assert detect_tile_wrist(model, frame, q, z=0.014, tile_size_mm=(30.0, 22.0))[0] == []
    assert len(tiles) == 1 and abs(tiles[0]["yaw_deg"]) > 80
    mask = FINGER_MASK_BY_ARM["right"].copy()
    mask[mask[:, 1] < 690, 1] -= 25
    model.finger_mask = mask
    hidden, _, _ = fit_tile_wrist(model, frame, q, z=0.014)
    assert len(hidden) == 1 and hidden[0]["visible"] < 0.6
    assert np.hypot(hidden[0]["x_mm"] - tiles[0]["x_mm"], hidden[0]["y_mm"] - tiles[0]["y_mm"]) < 2


def test_hand_in_view_is_refused():
    """Run 23:06: the operator's hand was adjusting the W02 tile during the hover."""
    path = RUNS / "20261214-230617-dry" / "hover_wrist.png"
    if not path.exists():
        pytest.skip("saved run not on this machine")
    from scripts.real_arm_model import fit_tile_wrist
    model = old_right_model()
    frame = cv2.imread(str(path))
    q = model.q({"shoulder_pan": 2073, "shoulder_lift": 1597, "elbow_flex": 2549, "wrist_flex": 2759, "wrist_roll": 2186})
    tiles, _, _ = fit_tile_wrist(model, frame, q, z=0.014)
    xy, yaw = WALL["W02"]
    with pytest.raises(ValueError):
        lr.slot_gate(lr.register(model, frame, q, xy), tiles, xy, yaw, MATCH)


@pytest.mark.parametrize("run", sorted(FRAMES))
def test_calibrated_model_puts_the_w02_tile_on_w02(run):
    """2026-12-16: with the installed calibration the same frames need a smaller correction and the tile lands
    within 3 mm of its slot."""
    from scripts.real_arm_model import fit_tile_wrist
    path = RUNS / run / "hover_wrist.png"
    model = RealArmModel(arm="right")
    if not path.exists() or not model.calibration_file:
        pytest.skip("saved run or calibration not on this machine")
    frame, q = cv2.imread(str(path)), model.q(FRAMES[run])
    tiles = fit_tile_wrist(model, frame, q, z=0.014, yaw_deg=90.0)[0]
    xy, yaw = WALL["W02"]
    t, info = lr.slot_gate(lr.register(model, frame, q, xy), tiles, xy, yaw, MATCH)
    assert np.hypot(*(np.array(info["table_mm"]) - xy)) < 3 and np.hypot(*info["shift_mm"]) < 8
