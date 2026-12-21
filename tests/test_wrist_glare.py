"""2026-12-17 21:09, run 20261217-210909 (left arm flip): the lamp washed out a third of the tile's green, so the wrist
camera measured the green tops of the standing hand instead, 32 mm away. The same picture, the same arm position."""
import types
from pathlib import Path
from unittest import mock

import cv2
import numpy as np
import pytest

from scripts import grasp_tile as gt
from scripts.web_flip import flip_module

st = flip_module().st
PICTURE = Path(__file__).resolve().parent / "data/flip_reflection/wrist_c.png"
POS = dict(shoulder_pan=2654, shoulder_lift=2486, elbow_flex=1338, wrist_flex=3134, wrist_roll=3416, gripper=2062)
SEEN = (-69.9, -37.9)          # where the overhead camera saw it


def job(tmp_path, expected, picture=None):
    j = st.Stand.__new__(st.Stand)
    j.model, j.events, j.stop_requested, j.out = gt.RealArmModel(arm="left"), [], False, tmp_path
    j.L, j.W, j.T = 0.030, 0.022, 0.014
    j.q, j.fetch_from, j.log = j.model.q(POS), (np.array(expected) / 1000, -6.0), j.events.append
    j.client = types.SimpleNamespace(call=lambda cmd, **kw: {"ok": True, "pos": dict(POS)})
    frame = cv2.imread(str(PICTURE)) if picture is None else picture
    j.wrist = types.SimpleNamespace(wait_newer=lambda t, timeout=5: frame)
    return j


def test_the_washed_out_tile_is_measured_not_the_hand(tmp_path):
    with mock.patch.object(st.time, "sleep", lambda s: None):
        t, how = job(tmp_path, SEEN).measure_wrist()
    assert how == "washed" and np.hypot(t["x_mm"] - SEEN[0], t["y_mm"] - SEEN[1]) < 5 and abs(t["yaw_deg"]) < 6, t


@pytest.mark.parametrize("expected", [(-75.0, -10.0), (-78.0, 20.0), (-80.0, -62.0)])
def test_a_hand_tile_is_never_measured_even_close_to_the_expected_place(tmp_path, expected):
    """Within 30 mm the old check trusted the reading: the arm would have gone down on a hand tile."""
    with mock.patch.object(st.time, "sleep", lambda s: None):
        m = job(tmp_path, expected).measure_wrist()
    assert m is None or m[0]["x_mm"] > -85, m


def test_without_a_hand_a_tile_may_lie_where_it_stands(tmp_path):
    j, t = job(tmp_path, (-95.0, 34.0)), [dict(x_mm=-93.0, y_mm=34.0)]
    assert j.off_the_hand(t) == t
    j.fetch_from = (np.array(SEEN) / 1000, 0.0)
    assert j.off_the_hand(t) == []
    assert j.off_the_hand([dict(x_mm=-150.0, y_mm=0.0)]) and j.off_the_hand([dict(x_mm=-100.0, y_mm=230.0)])


def test_an_empty_printed_cell_is_no_washed_tile(tmp_path):
    j = job(tmp_path, (-70.0, -12.0))        # DH14, empty, beside the tile: a 30 x 22 mm outline without green
    assert j.washed_tile(cv2.imread(str(PICTURE)), (30.0, 22.0)) == []
