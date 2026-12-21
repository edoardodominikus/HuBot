"""The face down tile of 2026-12-17, as both cameras really saw it. Two runs: a (16:18) and b (16:48, with a lamp
reflection on its corner, where the flip used the click as the centre and a wrist reading 7 mm off)."""
import json
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import cv2
import numpy as np
import pytest

from scripts import grasp_tile as gt
from scripts import layout_target as lt
from scripts import web_flip as wf
from scripts.pickup_check import PickupCheck
from scripts.tile_back_fit import fit_back, fit_back_wrist

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "tests/data/flip_reflection"
CHECK = PickupCheck(str(ROOT / "outputs/lack_d435i/table_20261214_170338_034161/marker_pose.json"),
                    str(ROOT / "outputs/integration/d435i_factory_20261214.json"))
MODEL = gt.RealArmModel(arm="left")
Q = dict(a=dict(shoulder_pan=2369, shoulder_lift=2318, elbow_flex=1594, wrist_flex=3146, wrist_roll=3184),
         b=dict(shoulder_pan=2335, shoulder_lift=2250, elbow_flex=1674, wrist_flex=3120, wrist_roll=3180))
CLICK_B = [556, 341]          # the operator's click: 5 mm off the centre


def picture(name):
    return cv2.imread(str(DATA / f"{name}.png"))


def at(t):
    return np.array([t["x_mm"], t["y_mm"]])


@pytest.mark.parametrize("run", ["a", "b"])
def test_both_cameras_find_the_same_tile(run):
    over = fit_back(picture(f"overhead_{run}"), CHECK.s.project, (-28, 85))
    wrist, = fit_back_wrist(MODEL, picture(f"wrist_{run}"), MODEL.q(Q[run]), (-28, 85))
    assert np.linalg.norm(at(over) - at(wrist)) < 2.5, (over, wrist)
    assert abs(over["yaw_deg"]) < 4 and abs(wrist["yaw_deg"]) < 4


def test_it_agrees_with_the_known_size_fit_where_that_one_works():
    image, q = picture("wrist_a"), MODEL.q(Q["a"])
    known = gt.fit_tile_wrist(MODEL, image, q)[0][0]
    assert np.linalg.norm(at(known) - at(fit_back_wrist(MODEL, image, q, (-28, 85))[0])) < 2.0


def test_the_answer_does_not_depend_on_where_the_tile_was_clicked():
    image = picture("overhead_b")
    got = np.array([at(fit_back(image, CHECK.s.project, (-28 + dx, 83 + dy))) for dx in (-9, 0, 9) for dy in (-7, 0, 7)])
    assert np.ptp(got, axis=0).max() < 1.5


def test_other_things_are_refused():
    image = picture("overhead_b")
    for where in ((-14, 127), (10, 127), (-60, 40), (0, 0)):           # two face up tiles, empty table, the marker
        assert fit_back(image, CHECK.s.project, where) is None, where
    for slot in ("W03", "W05", "W08", "W34", "W37"):                       # wall backs touch each other
        assert fit_back(image, CHECK.s.project, lt.WALL[slot][0]) is None, slot
    assert fit_back(np.full_like(image, 200), CHECK.s.project, (-28, 85)) is None


def test_the_click_becomes_the_tiles_own_place():
    with pytest.raises(ValueError):
        lt.rgb_face(CHECK, picture("overhead_b"), np.array([-32.7, 80.4]), 14.0)       # still how it fails
    row = lt.locate(CHECK, picture("overhead_b"), None, CLICK_B, "lower")
    assert row["layout"]["slot"] is None and row["layout"]["source"] == "shape of the green back"
    assert np.linalg.norm(np.array(row["geometry"]["center_mm"][:2]) - [-28.5, 82.9]) < 1.5
    assert abs(row["geometry"]["yaw_deg"]) < 4


def test_that_tile_is_now_flipped_where_it_lies():
    """Real heights around it (the picture right after run a). Carrying it was what stopped run b."""
    row = lt.locate(CHECK, picture("overhead_b"), None, CLICK_B, "lower")
    own = np.array(row["geometry"]["center_mm"][:2])
    heights = wf.look(CHECK, picture("rgb_after_a"), cv2.imread(str(DATA / "depth_after_a.png"), -1), own)
    around = wf.Around(heights, wf.Gripper(MODEL, wf.flip_module().st.OPEN_RAW))
    hover = json.loads((gt.WS / gt.POSES_BY_ARM["left"]).read_text())["hover_test"]["raw"]
    choice = wf.choose(MODEL, around, own, row["geometry"]["yaw_deg"], hover)
    assert choice["spot"] is None and choice["why"] == ""


def lining_up(frame, q, tip):
    """The flip's own line up step on one saved wrist picture. Returns the tile it would go for."""
    from scripts import web_motion as wm
    job = wf.flip_class(wm._BrowserGate).__new__(wf.flip_class(wm._BrowserGate))
    job.model, job.q, job.top_m, job.arm, job.events = MODEL, q, 0.014, "left", []
    job.goal, job.stop_requested, job.frame_seq = (np.array([-0.0285, 0.0829]), -1.0), False, 1
    job.__dict__.update(selected=None, layout=None, progress=None, a=SimpleNamespace(auto=False))
    job.log = job.events.append
    job.say = lambda s: None
    job.wrist_frame = lambda what: frame
    job.tip_mm = lambda: np.array(tip)
    with mock.patch.object(gt.time, "sleep", lambda s: None):
        return job.align(0.094, 45.0, 1, tile_size_mm=(30.0, 22.0))


def test_the_wrist_line_up_survives_the_reflection():
    assert gt.fit_tile_wrist(MODEL, picture("wrist_b"), MODEL.q(Q["b"]))[0] == []      # what used to end it
    t = lining_up(picture("wrist_b"), MODEL.q(Q["b"]), (-28.0, 84.0))
    assert np.linalg.norm(at(t) - [-27.8, 83.7]) < 1.5 and t["method"] == "back_fit"
    t = lining_up(picture("wrist_a"), MODEL.q(Q["a"]), (-28.0, 88.0))                                 # the usual fit still comes first
    assert t["method"] == "size_fit"
