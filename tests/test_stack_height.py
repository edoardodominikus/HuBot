"""scripts/stack_height.py and its use by layout_target / web_motion (2026-12-16 W04 'upper' incident)."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import layout_target as lt
from scripts import stack_height as sh

SURVEY = Path("outputs/lack_d435i/table_20261214_170338_034161")
REGISTRATION = Path("outputs/integration/d435i_factory_20261214.json")
FRAMES = Path("outputs/integration/combined_1713/frames")


def test_depth_count_thresholds_and_mixed_windows():
    assert sh.depth_count((1.0, 80, -1.0, 2.0))[0] == 0
    assert sh.depth_count((11.0, 80, 10.0, 12.0))[0] == 1        # a 14 mm top reads about 3 mm low
    assert sh.depth_count((26.0, 80, 24.0, 28.0))[0] == 2
    assert sh.depth_count((16.0, 80, 15.0, 17.0))[0] == 1
    assert sh.depth_count((20.0, 80, 19.0, 21.0))[0] is None     # between the layers
    assert sh.depth_count((None, 10, None, None))[0] is None     # hidden
    assert sh.depth_count((8.0, 80, 1.0, 13.0))[0] is None       # half table, half tile


def test_layer_refusal_messages():
    assert sh.layer_refusal("W04", "upper", dict(height=1)) == "W04 has one tile. Choose Single or bottom"
    assert "W05 has two tiles" in sh.layer_refusal("W05", "lower", dict(height=2))
    assert "W06 is empty" in sh.layer_refusal("W06", "lower", dict(height=0))
    assert sh.layer_refusal("W04", "lower", dict(height=1)) == ""
    assert sh.layer_refusal("W04", "upper", dict(height=None)) == ""
    assert sh.layer_refusal("W04", "upper", None) == ""


def _row(n, margin=500.0, seen=1.0):
    return dict(height=n, margin=margin, second=None, seen=seen, offset_mm=[1.0, -2.0])


def test_combine_depth_decides_picture_only_informs():
    r = _row(1)
    sh._combine("W04", r, (11.5, 90, 10.8, 12.0), True, True)
    assert r["height"] == 1 and r["top_layer"] == "lower" and r["confidence"] > 0.9 and r["offset_mm"] == [1.0, -2.0]
    r = _row(2)
    sh._combine("W04", r, (11.5, 90, 10.8, 12.0), True, True)     # picture disagrees: depth stands, said so
    assert r["height"] == 1 and r["confidence"] <= 0.5 and "picture suggests 2" in r["reason"]
    r = _row(2)
    sh._combine("W04", r, None, False, True)                       # no depth: the picture alone does not decide
    assert r["height"] is None and r["top_layer"] is None and "unsure" in r["reason"]
    r = _row(1)
    sh._combine("W04", r, (None, 3, None, None), True, True)       # hidden from depth
    assert r["height"] is None and "only 3 points" in r["reason"]


def _synthetic_check_and_reg():
    """Depth camera = RGB camera; image column u maps to table x = u - 424 mm, rows 215..265 to the right wall,
    camera 1000 mm above the table (table z = 1000 - depth)."""
    K = np.array([[1000.0, 0, 424], [0, 1000.0, 240], [0, 0, 1]])
    check = SimpleNamespace(K=K, R=np.eye(3), t=np.zeros(3), scale=1.0)
    reg = SimpleNamespace(R=np.diag([1.0, -1.0, -1.0]), tvec=np.array([0.0, -185.0, 1000.0]))
    return check, reg


def test_depth_tops_takes_points_by_their_own_position_not_by_pixel():
    """W04 holds one tile, W05 a stack: the stack's points can not leak into W04 (the 22.7 mm incident)."""
    check, reg = _synthetic_check_and_reg()
    depth = np.zeros((480, 848), np.uint16)
    x = np.arange(848) - 424.0
    h = np.where((x >= 2) & (x < 24), 14.0, 0.0) + np.where((x >= 24) & (x < 46), 28.0, 0.0)
    depth[200:280] = np.round(1000 - h)[None]
    tops = sh.depth_tops(check, reg, depth, {k: lt.WALL[k][0] for k in ("W03", "W04", "W05")})
    assert sh.depth_count(tops["W03"])[0] == 0
    assert sh.depth_count(tops["W04"])[0] == 1 and abs(tops["W04"][0] - 14) < 1.5
    assert sh.depth_count(tops["W05"])[0] == 2


class _FakeCheck:
    """Vertical rays (as in test_layout_target) plus a projection, so locate asks stack_height."""

    def __init__(self, xy):
        self.s = SimpleNamespace(plane=lambda uv, z: np.array([[xy[0], xy[1], float(np.ravel(z)[i] if np.ndim(z) else z)]
                                                              for i in range(len(uv))]),
                                 project=lambda p: np.asarray(p, float)[:, :2] + [1000, 300],
                                 R=np.eye(3), t=np.array([0.0, 0.0, 1000.0]), K=np.eye(3), version="survey")
        self.R = np.eye(3)

    def points(self, depth, uv, radius):
        return np.column_stack([np.zeros(20), np.zeros(20), np.full(20, 22.7)])   # the old misleading reading


def test_locate_refuses_upper_on_a_one_tile_slot_and_names_the_layer(monkeypatch):
    c = _FakeCheck([15.0, -182.0])
    state = dict(height=1, top_layer="lower", confidence=0.95, depth_mm=11.6, offset_mm=[0.5, 1.0],
                 reason="W04 has one tile (depth 12 mm)")
    monkeypatch.setattr(lt, "stack_state", lambda check, image, depth, slot: dict(state))
    with pytest.raises(lt.LayerRefusal, match=r"^W04 has one tile\. Choose Single or bottom$") as e:
        lt.locate(c, object(), object(), [900, 300], "upper")
    assert e.value.slot == "W04" and e.value.top_layer == "lower" and len(e.value.top_pixel) == 2
    row = lt.locate(c, object(), object(), [900, 300], "lower")   # the old depth (22.7) is not asked any more
    assert row["layout"]["top_layer"] == "lower" and row["layout"]["depth_mm"] == 11.6
    assert row["layout"]["stack"]["height"] == 1


def test_locate_keeps_the_old_depth_check_when_unsure_and_says_so(monkeypatch):
    c = _FakeCheck([15.0, -182.0])
    monkeypatch.setattr(lt, "stack_state", lambda *a: dict(height=None, top_layer=None, depth_mm=None,
                                                          reason="W04 unsure: an arm hides it"))
    row = lt.locate(c, object(), object(), [900, 300], "upper")   # old check: 22.7 mm passes as a stack
    assert row["layout"]["top_layer"] is None and row["layout"]["depth_mm"] == 22.7
    assert "unsure" in row["layout"]["stack_note"] and "Old depth check used" in row["layout"]["stack_note"]


def test_web_locate_returns_the_real_top_layer_on_a_refusal(monkeypatch):
    from scripts import web_motion as wm
    m = wm.WebMotion(SimpleNamespace(pickup_check=SimpleNamespace(survey={"calibration": "survey"}), feeds={}))
    try:
        def refuse(body):
            raise lt.LayerRefusal("W04 has one tile. Choose Single or bottom", "W04", "lower", [960, 318])

        monkeypatch.setattr(m, "_layout_row", refuse)
        out = m._locate(dict(action="locate", arm="right", pin=[958, 297], layer="upper"))
        assert out["located"]["error"] == "W04 has one tile. Choose Single or bottom"
        assert out["located"]["layout"] == dict(slot="W04", top_layer="lower", top_pixel=[960, 318])
    finally:
        m.closed.set()


def _real():
    if not (SURVEY / "marker_pose.json").exists() or not FRAMES.exists():
        pytest.skip("survey or recorded RGBD frames not on this machine")
    import cv2

    from scripts.pickup_check import PickupCheck
    check = PickupCheck(SURVEY / "marker_pose.json", REGISTRATION)
    frames = sorted(FRAMES.iterdir(), key=lambda p: int(p.name))
    load = lambda i: (cv2.imread(str(frames[i] / "rgb.png")), cv2.imread(str(frames[i] / "depth.png"), -1))
    return check, frames, load


def test_parallax_is_almost_one_slot_on_the_right_wall():
    """Root cause: the 28 mm top of W04 and the 14 mm top one slot further are on nearly the same pixel."""
    check, _, _ = _real()
    pin = lt.slot_pixel(check, "W04", "upper")
    shift = check.s.plane([pin], 14.0)[0][0] - check.s.plane([pin], 28.0)[0][0]
    assert 17 < shift < 22
    assert lt.ray_wall_hit(check, pin, 14.0)[0] == "W05"


def test_a_click_on_a_tile_top_names_that_tile_whatever_layer_is_selected(monkeypatch):
    """W03 empty, W04 one tile, W05 two, W06 empty. Without the stack heights the ray snaps one slot off
    (W04 single clicked with Top selected became 'W03 is empty')."""
    check, _, _ = _real()
    heights = dict(W03=0, W04=1, W05=2, W06=0)
    monkeypatch.setattr(lt, "stack_state", lambda c, image, depth, slot: dict(
        height=heights.get(slot, 2), top_layer={0: None, 1: "lower", 2: "upper"}[heights.get(slot, 2)],
        depth_mm=14.0 * heights.get(slot, 2), confidence=0.95, reason="test"))
    with pytest.raises(lt.LayerRefusal, match="W04 has one tile") as e:
        lt.locate(check, object(), None, lt.slot_pixel(check, "W04", "lower"), "upper")
    assert e.value.slot == "W04" and e.value.top_layer == "lower"
    with pytest.raises(lt.LayerRefusal, match="W05 has two tiles") as e:
        lt.locate(check, object(), None, lt.slot_pixel(check, "W05", "upper"), "lower")
    assert e.value.slot == "W05" and e.value.top_layer == "upper"
    assert lt.locate(check, object(), None, lt.slot_pixel(check, "W04", "lower"), "lower")["layout"]["slot"] == "W04"
    assert lt.locate(check, object(), None, lt.slot_pixel(check, "W05", "upper"), "upper")["layout"]["slot"] == "W05"
    # W04 single behind a W03 stack: its centre pixel shows W03's top, a slot button still means W04
    heights.update(W03=2)
    pin = lt.slot_pixel(check, "W04", "lower")
    with pytest.raises(lt.LayerRefusal, match="W03 has two tiles"):
        lt.locate(check, object(), None, pin, "lower")
    assert lt.locate(check, object(), None, pin, "lower", slot="W04")["layout"]["slot"] == "W04"
    with pytest.raises(ValueError, match="Unknown wall slot"):
        lt.locate(check, object(), None, pin, "lower", slot="W99")
    # unsure everywhere: the old snap, the selected layer decides how tall the blocks are
    monkeypatch.setattr(lt, "stack_state", lambda *a: None)
    assert lt.ray_wall_hit(check, lt.slot_pixel(check, "W04", "lower"), 28.0, lambda k: None)[0] == "W03"


def test_recorded_frames_full_and_emptied_right_wall():
    """combined_1713: right wall two high (frame 1500), later slid off its slots (frame 2500), left wall empty."""
    check, frames, load = _real()
    est = sh.StackHeight(check)
    image, depth = load(1500)
    out = est.estimate(image, depth)
    assert est.reg.fitted and est.reg.rms_px < 2.0
    assert [out[f"W{i:02}"]["height"] for i in range(1, 12)] == [2] * 11
    assert out["W12"]["height"] in (2, None)      # far end: about 25 depth points, sometimes too few to decide
    assert all(out[f"W{i}"]["height"] in (0, None) for i in range(29, 41))
    with pytest.raises(lt.LayerRefusal, match="W04 has two tiles") as e:
        lt.locate(check, image, depth, lt.slot_pixel(check, "W04", "upper"), "lower")   # its visible top
    assert e.value.top_layer == "upper"
    image, depth = load(2500)
    with pytest.raises(lt.LayerRefusal, match="W04 is empty"):
        lt.locate(check, image, depth, lt.slot_pixel(check, "W04", "upper"), "upper")


def test_speed_after_warm_up():
    import time
    check, frames, load = _real()
    est = sh.StackHeight(check)
    image, depth = load(1400)
    est.estimate(image, depth)
    took = []
    for i in (1450, 1500, 1550):
        image, depth = load(i)
        t = time.perf_counter()
        est.estimate(image, depth)
        took.append(time.perf_counter() - t)
    assert np.median(took) < 0.3     # 0.13 to 0.14 s here, also at load 12 (BLAS pinned to one thread)


def test_web_layout_row_passes_a_slot_button_slot(monkeypatch):
    import time

    from scripts import physical_session
    from scripts import web_motion as wm
    monkeypatch.setattr(physical_session, "synchronized",
                        lambda feeds, keys, prev: {"rgb": (object(), time.monotonic())})
    seen = []
    monkeypatch.setattr(lt, "locate", lambda check, image, depth, pin, layer, slot=None: seen.append(slot) or {})
    m = wm.WebMotion(SimpleNamespace(pickup_check=SimpleNamespace(survey={"calibration": "survey"}), feeds={}))
    try:
        m._layout_row(dict(pin=[958, 297], layer="lower", slot="W04"))
        m._layout_row(dict(pin=[958, 297], layer="lower"))
        assert seen == ["W04", None]
        with pytest.raises(ValueError, match="wall slot"):
            m._layout_row(dict(pin=[958, 297], layer="lower", slot="DR3"))
    finally:
        m.closed.set()



def test_web_locate_request_accepts_the_optional_slot_field(monkeypatch):
    """2026-12-16 live: every click failed with "Expected arm, pin and layer" because the page sends slot."""
    import time

    from scripts import physical_session
    from scripts import web_motion as wm
    monkeypatch.setattr(physical_session, "synchronized",
                        lambda feeds, keys, prev: {"rgb": (object(), time.monotonic())})
    seen = []
    monkeypatch.setattr(lt, "locate", lambda check, image, depth, pin, layer, slot=None: seen.append(slot) or
                        {"layout": {"slot": slot}})
    m = wm.WebMotion(SimpleNamespace(pickup_check=SimpleNamespace(survey={"calibration": "survey"}), feeds={}))
    monkeypatch.setattr(m, "_reach_check", lambda row, model: None)
    monkeypatch.setattr(m, "_model", lambda arm: None)
    monkeypatch.setattr(m, "status", lambda heartbeat=False: {})
    try:
        m._locate(dict(action="locate", arm="right", pin=[951, 314], layer="upper", slot="W05"))
        m._locate(dict(action="locate", arm="right", pin=[951, 314], layer="upper"))
        assert seen == ["W05", None]
        with pytest.raises(ValueError, match="Expected arm, pin and layer"):
            m._locate(dict(action="locate", arm="right", pin=[951, 314], layer="upper", extra=1))
    finally:
        m.closed.set()


def test_speed_part_a_is_on_for_the_dashboard_grasp_only():
    from scripts import grasp_tile as gt
    from scripts import web_motion as wm
    assert gt.Grasp.fast_for("right", gt.Grasp) and gt.Grasp.fast_for("right", wm.WebGrasp)
    assert gt.Grasp.fast_for("left", wm.WebGrasp)          # 2026-12-16 evening: left too (sag measured, not worse)
    import scripts.stand_tile as st
    import scripts.hu_push as hp
    assert not gt.Grasp.fast_for("right", st.Stand) and not gt.Grasp.fast_for("right", hp.HuPush)
    assert not gt.Grasp.fast_for("right", wm.WebHuPush)
