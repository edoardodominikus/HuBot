"""Layout targets from the ArUco pose and printed coordinates. No cameras or motors."""

import queue
from types import SimpleNamespace

import json

import numpy as np
import pytest

from scripts import grasp_tile as gt
from scripts import layout_target as lt


def test_wall_slots_and_snapping():
    xy, yaw = lt.WALL["W04"]
    assert xy.tolist() == [13.0, -185.0] and yaw == 90.0      # W01 to W12 lie left to right
    assert lt.WALL["W13"][1] == 0.0                           # W13 to W28 point away from HuBot
    assert lt.snap_wall(xy + [5, 4])[0] == "W04"
    assert lt.snap_wall(xy + [10.5, 0])[0] == "W04"
    assert lt.snap_wall(xy + [12, 0])[0] == "W05"             # nearer the next slot
    assert lt.snap_wall(np.array([20.0, -120.0])) is None     # discard area: a free tile


def test_depth_only_answers_empty_one_tile_or_stack():
    assert lt.layer_interlock("lower", 11.2) == ""            # a 14 mm tile reading 3 mm low is fine
    assert lt.layer_interlock("upper", 25.0) == ""
    assert lt.layer_interlock("lower", None) == ""            # no depth: the operator's choice stands
    assert "Nothing there" in lt.layer_interlock("lower", 2.0)
    assert "No top tile" in lt.layer_interlock("upper", 11.0)
    assert "full stack" in lt.layer_interlock("lower", 24.0)


class Check:
    def __init__(self, xy):
        # A vertical ray: every height lands on the same table point.
        self.s = SimpleNamespace(plane=lambda uv, z: np.array([[xy[0], xy[1], float(np.ravel(z)[i] if np.ndim(z) else z)]
                                                              for i in range(len(uv))]),
                                 R=np.eye(3), t=np.array([0.0, 0.0, 1000.0]), K=np.eye(3), version="survey")
        self.h = None

    def points(self, depth, uv, radius):
        return np.column_stack([np.zeros(20), np.zeros(20), np.full(20, self.h)])


def test_locate_wall_and_free(monkeypatch):
    c = Check([15.0, -182.0])
    row = lt.locate(c, None, None, [900, 300], "upper")
    assert row["layout"]["slot"] == "W04" and row["layout"]["grip_mm"] == 30.0
    assert row["geometry"]["center_mm"] == [13.0, -185.0, 28.0] and row["geometry"]["yaw_deg"] == 90.0
    c.h = 11.0
    with pytest.raises(ValueError, match="No top tile"):
        lt.locate(c, None, object(), [900, 300], "upper")
    free = Check([20.0, -120.0])
    with pytest.raises(ValueError, match="only for wall"):
        lt.locate(free, None, None, [1, 1], "upper")
    monkeypatch.setattr(lt, "rgb_face", lambda check, image, xy, z: (np.asarray(xy) + [1.5, -2.0], 4.0))
    row = lt.locate(free, None, None, [1, 1], "lower")
    assert row["layout"]["kind"] == "free" and row["layout"]["grip_mm"] is None
    assert row["geometry"]["center_mm"] == [21.5, -122.0, 14.0] and row["geometry"]["yaw_deg"] == 4.0

    def no_edges(*a):
        raise ValueError("Pin is not on a clear green back")

    monkeypatch.setattr(lt, "rgb_face", no_edges)
    row = lt.locate(free, None, None, [1, 1], "lower")      # face-up tile: the wrist camera decides
    assert row["geometry"]["yaw_deg"] is None and "wrist camera decides" in row["layout"]["source"]


def bare(selected):
    g = gt.Grasp.__new__(gt.Grasp)
    g.selected, g.layout = selected, selected["layout"]
    g.events = []
    g.log = g.events.append
    g.say = lambda s: g.events.append({"status": s})
    g.a = SimpleNamespace(tile_width=22.0)
    return g


WALL_ROW = {"target_id": "W04/upper/1/1", "geometry": {"center_mm": [13.0, -185.0, 28.0], "yaw_deg": 90.0},
            "layout": {"kind": "wall", "slot": "W04", "layer": "upper", "grip_mm": 30.0,
                       "match": {"across_mm": 8.0, "along_mm": 15.0}}}


def det(x, y, yaw=90.0):
    return {"x_mm": x, "y_mm": y, "yaw_deg": yaw, "size_mm": [30, 22]}


def test_free_tile_wrist_match_stays_on_the_clicked_spot():
    free = {**WALL_ROW, "layout": {**WALL_ROW["layout"], "kind": "free", "slot": None}}
    g = bare(free)
    got = g.layout_match([det(-9, -185), det(17, -174), det(35, -185)])
    assert got == [det(17, -174)]
    with pytest.raises(gt.Halt, match="no tile at the clicked tile"):
        g.layout_match([det(-9, -185), det(35, -185), det(22.5, -185)])   # 9.5 mm across: refuse
    with pytest.raises(gt.Halt, match="no tile at the clicked tile"):
        g.layout_match([det(13, -185, yaw=40.0)])                       # wrong angle
    with pytest.raises(gt.Halt, match="equally well"):
        g.layout_match([det(13, -180), det(13, -190.5)])


def test_wall_match_uses_the_layout_check_once_then_follows_that_tile(monkeypatch):
    """2026-12-15: the right arm model reads the W02 tile 16 mm toward W03, so the first wall decision comes
    from the printed layout in the wrist frame; later frames follow the accepted tile in the model frame."""
    calls = []

    def check(model, frame, q, tiles, xy, yaw, match, prior_mm=None):
        calls.append(frame)
        return tiles[1], dict(score_mm=1.0, yaw_deg=0.0, shift_mm=[-12.0, 3.0], points=500, margin_mm=0.5,
                              table_mm=[13.0, -185.0])

    monkeypatch.setattr(gt, "wall_slot_check", check)
    from scripts import layout_register as lr
    shifts = iter([(-11.0, 3.5), (-30.0, 3.0), (-30.0, 3.0), (-30.0, 3.0)])
    def register(model, frame, q, centre):
        tx, ty = next(shifts)
        return dict(centre=list(centre), hypotheses=[(2.0, 0.0, tx, ty, 400)])
    monkeypatch.setattr(lr, "register", register)
    g = bare(WALL_ROW)
    g.model, g.q, g.slot_lock, g.arm, g.top_m = None, None, None, "right", 0.028
    g.wall_occupancy = lambda frame, xy, yaw: dict(visible=0.8, green=0.9)
    far = [det(3, -185), det(25, -182), det(47, -185)]        # model frame: 12 mm off, neighbours 22 mm away
    assert g.layout_match(far, "frame") == [det(25, -182)]
    assert calls == ["frame"]
    # Later frames (real run 20261215-212437: a hidden stack's fit slid along the row): the target is fixed in the
    # table frame and mapped with each frame's print registration; the slid fit (33) is ignored.
    t = g.layout_match([det(5, -185), det(33, -183), det(49, -185)], "next")[0]
    assert (t["x_mm"], t["y_mm"]) == pytest.approx((24.0, -188.5))   # model = table (13, -185) - shift (-11, +3.5)
    assert calls == ["frame"]                                  # identity not checked again
    # the print jumps 19 mm (another slot's lines): not believed; the previous registration stands in twice
    for _ in range(2):
        t = g.layout_match([det(25, -182)], "next")[0]
        assert (t["x_mm"], t["y_mm"]) == pytest.approx((24.0, -188.5))
    with pytest.raises(gt.Halt, match="not recognised near the last correction"):
        g.layout_match([det(25, -182)], "next")
    # a visible but empty target stops the run
    g2 = bare(WALL_ROW)
    g2.model, g2.q, g2.slot_lock, g2.arm, g2.top_m = None, None, None, "right", 0.028
    shifts = iter([(-12.0, 3.0)])
    g2.layout_match(far, "frame")
    g2.wall_occupancy = lambda frame, xy, yaw: dict(visible=0.8, green=0.1)
    with pytest.raises(gt.Halt, match="no tile seen where the printed layout puts the stack"):
        g2.layout_match(far, "next")


def test_wall_match_refusal_names_the_slot(monkeypatch):
    def refuse(*a, **kw):
        raise ValueError("after lining up the printed layout the wrist camera sees nothing on the slot")
    monkeypatch.setattr(gt, "wall_slot_check", refuse)
    g = bare(WALL_ROW)
    g.model, g.q, g.slot_lock, g.arm = None, None, None, "right"
    with pytest.raises(gt.Halt, match="W04: after lining up"):
        g.layout_match([det(13, -185)], "frame")


def test_right_arm_grips_wall_tiles_across_their_length():
    model = gt.RealArmModel(arm="right")
    model.base = np.array([-252.635, -185.0, 2.4]) / 1000
    g = bare(WALL_ROW)
    g.model = model
    for above in gt.HOVER_CHOICES:  # as grasp_tile: 80 mm tilts past 30 deg over a stack top, 65 mm does not
        g.q, err, tilt = model.ik(np.array([0.013, -0.185, 0.028 + above]), model.limits()[4].mean(),
                                  np.r_[0, 0, 0.5, 1.0, -1.6])
        if err < 0.002 and tilt <= 30:
            break
    assert err < 0.002 and tilt <= 30
    roll, resid = g.choose_grip(90.0)
    assert g.grip_width == 30.0 and resid <= gt.ROLL_RESID_MAX_DEG


def test_web_reach_check_follows_the_hover_fallback():
    from scripts import web_motion as wm
    model = gt.RealArmModel(arm="right")
    model.base = np.array([-252.635, -185.0, 2.4]) / 1000
    m = wm.WebMotion.__new__(wm.WebMotion)
    m._reach_check(WALL_ROW, model)          # W04 top: reachable with a lower hover and the 30 mm grip
    far = {**WALL_ROW, "geometry": {"center_mm": [167.0, -185.0, 28.0], "yaw_deg": 90.0},
           "layout": {**WALL_ROW["layout"], "slot": "W11"}}
    with pytest.raises(ValueError, match="cannot reach W11"):
        m._reach_check(far, model)


def test_click_on_the_side_of_a_real_wall_stack_names_that_stack():
    from pathlib import Path

    from scripts.pickup_check import PickupCheck
    d = Path("outputs/lack_d435i/table_20261214_170338_034161")
    if not (d / "marker_pose.json").exists():
        pytest.skip("survey not on this machine")
    check = PickupCheck(d / "marker_pose.json", "outputs/integration/d435i_factory_20261214.json")
    # 2026-12-14: this click on the front of W01 was 12.6 mm from the slot when cast onto the top face.
    assert lt.ray_wall_hit(check, [978, 390], 14.0)[0] == "W01"
    for k in ("W04", "W20", "W33"):
        xy, _ = lt.WALL[k]
        for z, layer in ((28.0, "upper"), (14.0, "lower")):
            px = check.s.project([[xy[0] + 5, xy[1] - 4, z]])[0].round().astype(int).tolist()
            assert lt.ray_wall_hit(check, px, z)[0] == k


def test_graspable_map_draws_on_the_live_frame(monkeypatch):
    from pathlib import Path

    import cv2

    from scripts import physical_session
    from scripts import web_motion as wm
    from scripts.pickup_check import PickupCheck
    d = Path("outputs/lack_d435i/table_20261214_170338_034161")
    if not (d / "rgb.png").exists():
        pytest.skip("survey not on this machine")
    import json
    import time
    check = PickupCheck(d / "marker_pose.json", "outputs/integration/d435i_factory_20261214.json")
    check.survey = json.loads((d / "survey.json").read_text())
    image = cv2.imread(str(d / "rgb.png"))
    monkeypatch.setattr(physical_session, "synchronized",
                        lambda feeds, keys, prev: {"rgb": (image, time.monotonic())})
    m = wm.WebMotion(SimpleNamespace(pickup_check=check, feeds={}))
    with pytest.raises(ValueError, match="arm and layer"):
        m.command(dict(action="map", arm="right", layer="middle"))
    assert m.command(dict(action="map", arm="right", layer="upper"))["state"] == "computing"
    for _ in range(600):
        if m.reach["right"]["state"] != "computing":
            break
        time.sleep(0.1)
    out = m.command(dict(action="map", arm="right", layer="upper"))
    assert out["state"] == "ready" and not out["depth"]
    ok = [s["slot"] for s in out["slots"] if s["state"] == "graspable"]
    assert ok == ["W01", "W02", "W03", "W04", "W05", "W06", "W07"]  # W07 top since the 35 deg finger limit of 2026-12-16
    w04 = next(s for s in out["slots"] if s["slot"] == "W04")
    assert lt.ray_wall_hit(check, w04["pixel"], 28.0)[0] == "W04"     # a slot button selects its own slot
    assert len(out["jpeg"]) > 1000
    lower = m.command(dict(action="map", arm="right", layer="lower"))
    assert lower["free_spots"] > 20
    m.closed.set()


def test_slot_prior_only_breaks_ties_near_the_usual_model_error(monkeypatch):
    """2026-12-15 evening (real run 20261215-201231, W04 upper): the best answer was the arm's usual (-9, +2) mm
    error, but a hypothesis one slot over scored only 0.09 mm worse. The remembered error drops that rival;
    when the best answer is far from the remembered error, the check stays as strict as before."""
    from scripts import layout_register as lr
    tiles = [dict(x_mm=22.0, y_mm=-187.0, yaw_deg=90.0)]
    hyps = [(2.21, 0.0, -9.0, 2.0, 460),      # tile lands on W04 (13, -185)
            (2.30, 0.0, -9.0, 24.0, 450)]     # tile lands 22 mm over: another slot
    monkeypatch.setattr(lr, "register", lambda *a, **k: dict(centre=[13.0, -185.0], hypotheses=list(hyps)))
    args = (None, None, None, tiles, np.array([13.0, -185.0]), 90.0, dict(across_mm=8.0, along_mm=15.0))
    with pytest.raises(ValueError, match="another slot"):
        gt.wall_slot_check(*args)
    t, info = gt.wall_slot_check(*args, prior_mm=[-8.0, 2.0])
    assert t is tiles[0] and info["prior_mm"] == [-8.0, 2.0] and info["margin_mm"] == float("inf")
    with pytest.raises(ValueError, match="another slot"):
        gt.wall_slot_check(*args, prior_mm=[-8.0, 20.0])     # best answer 18 mm from the prior: not used


def test_slot_prior_is_the_median_of_recent_accepted_checks(tmp_path):
    g = bare(WALL_ROW)
    g.arm, g.out, g.events = "right", tmp_path / "run1", []
    g.log = g.events.append
    g.calibration = dict(key="cal-A")
    assert g.slot_prior() is None
    for s in ([-8.0, 1.0], [-7.9, 2.3], [-9.0, 2.2]):
        g.remember_slot_shift(dict(shift_mm=s, margin_mm=0.5), "W02")
    assert g.slot_prior() == [-8.0, 2.2]
    g.calibration = dict(key="cal-B")          # recalibrated or a new table survey: the old errors do not apply
    assert g.slot_prior() is None
    g.calibration = dict(key="cal-A")
    g.arm = "left"
    assert g.slot_prior() is None


def test_empty_slot_offers_the_next_slot_only_with_a_prior_and_a_confirm(monkeypatch):
    """2026-12-15 real run 20261215-203846: W06 clicked, W06 empty, stacks from W07. With the remembered model
    error the detected tile lines up on W07: the operator is asked, and only c switches the target."""
    from scripts import layout_register as lr
    w06 = {"target_id": "W06/upper/1/1", "geometry": {"center_mm": [57.0, -185.0, 28.0], "yaw_deg": 90.0},
           "layout": {"kind": "wall", "slot": "W06", "layer": "upper", "grip_mm": 30.0,
                      "match": {"across_mm": 8.0, "along_mm": 15.0}, "source": "layout slot"}}
    tiles = [det(87, -186)]                    # model frame; table = model + (-8, +2) -> (79, -184): W07
    hyps = [(2.2, 0.0, 14.0, 2.0, 500),        # best overall: puts the tile on nothing (as on the real arm)
            (2.4, 0.0, -8.0, 2.0, 480)]        # near the remembered error: tile on W07
    monkeypatch.setattr(lr, "register", lambda *a, **k: dict(centre=[57.0, -185.0], hypotheses=list(hyps)))

    def make(answer, prior):
        g = bare(json.loads(json.dumps(w06)))
        g.model, g.q, g.slot_lock, g.arm, g.out = None, None, None, "right", None
        g.slot_prior = lambda: prior
        g.asked = []
        g.gate = lambda prompt, keys=("c",), **k: (g.asked.append((prompt, keys)), answer)[1]
        return g

    accepted = {}
    def check(model, frame, q, tiles, xy, yaw, match, prior_mm=None):
        if abs(xy[0] - 57.0) < 1:
            raise ValueError("after lining up the printed layout the wrist camera sees nothing on the slot (shift +14, +2 mm)")
        accepted["xy"] = list(xy)
        return tiles[0], dict(score_mm=2.4, yaw_deg=0.0, shift_mm=[-8.0, 2.0], points=480, margin_mm=0.4, table_mm=[79.0, -184.0])
    monkeypatch.setattr(gt, "wall_slot_check", check)

    g = make("c", [-8.0, 2.0])
    assert g.layout_match(tiles, "frame") == tiles
    assert g.asked and g.asked[0][1] == ("c", "h") and "W07" in g.asked[0][0]
    assert g.layout["slot"] == "W07" and accepted["xy"] == [79.0, -185.0] and g.retarget_extra_mm == gt.NEIGHBOUR_MAX_MM
    g = make("h", [-8.0, 2.0])
    with pytest.raises(gt.Halt, match="W06: after lining up"):
        g.layout_match(tiles, "frame")
    assert g.layout["slot"] == "W06"
    g = make("c", None)                          # no remembered error: no offer, the old refusal
    with pytest.raises(gt.Halt, match="W06: after lining up"):
        g.layout_match(tiles, "frame")
    assert g.asked == []


def _left_row(drifts, slots=("W36", "W37", "W38", "W39")):
    """Model frame detections for left wall stacks, each `drift` mm along the row from its printed cell
    (identity layout hypothesis, so model = table)."""
    out = []
    for k, d in zip(slots, drifts):
        xy, yaw = lt.WALL[k]
        a = np.deg2rad(yaw)
        across = np.array([-np.sin(a), np.cos(a)])
        p = np.asarray(xy, float) + d * across
        out.append(dict(x_mm=float(p[0]), y_mm=float(p[1]), yaw_deg=float(yaw)))
    return out


def _reg(rival_score=2.6):
    return dict(centre=[-9.0, 185.0], hypotheses=[(2.2, 0.0, 0.0, 0.0, 400), (2.3, 0.0, 4.0, 0.0, 400),
                                                  (rival_score, 0.0, 22.0, 0.0, 400)])


MATCH = dict(across_mm=8.0, along_mm=15.0)


def test_row_drift_accepts_an_evenly_shifted_row_and_takes_the_stack_on_the_slot():
    """2026-12-15 real left W38 frame: W36 to W39 all sat about 9 mm along the row from the print."""
    from scripts import layout_register as lr
    w38 = np.asarray(lt.WALL["W38"][0], float)
    tiles = _left_row([8.8, 8.8, 8.8, 4.8])
    with pytest.raises(ValueError, match="nothing on the slot"):
        lr.slot_gate(_reg(), tiles, w38, 90.0, MATCH)
    t, info = lr.row_drift_gate(_reg(), tiles, w38, 90.0, MATCH)
    assert t is tiles[2] and info["row_drift_mm"] == 8.8 and len(info["row_stacks"]) == 4


def test_row_drift_refuses_uneven_large_few_ambiguous_or_empty():
    from scripts import layout_register as lr
    w38 = np.asarray(lt.WALL["W38"][0], float)
    with pytest.raises(ValueError, match="not shifted evenly"):
        lr.row_drift_gate(_reg(), _left_row([8.8, 2.0, 8.8, -3.0]), w38, 90.0, MATCH)
    with pytest.raises(ValueError, match="only 2 stacks"):
        lr.row_drift_gate(_reg(), _left_row([8.8, 8.8], ("W37", "W38")), w38, 90.0, MATCH)
    with pytest.raises(ValueError, match="no stack on W38"):
        lr.row_drift_gate(_reg(), _left_row([8.8, 8.8, 8.8], ("W36", "W37", "W39")), w38, 90.0, MATCH)
    with pytest.raises(ValueError, match="half a slot"):
        lr.row_drift_gate(_reg(rival_score=2.25), _left_row([8.8, 8.8, 8.8, 4.8]), w38, 90.0, MATCH)
    # 12 mm along the row is past half a pitch: those stacks are nearest the NEXT cells, so this reads as a
    # -10 mm drift of a row that skips W38, and W38 is refused rather than taking a neighbour.
    with pytest.raises(ValueError):
        lr.row_drift_gate(_reg(), _left_row([12.0, 12.0, 12.0, 12.0], ("W35", "W36", "W37", "W39")), w38, 90.0, MATCH)


def test_wall_slot_check_falls_back_to_the_row_drift_check(monkeypatch):
    from scripts import layout_register as lr
    monkeypatch.setattr(lr, "register", lambda *a, **k: _reg())
    w38 = np.asarray(lt.WALL["W38"][0], float)
    tiles = _left_row([8.8, 8.8, 8.8, 4.8])
    t, info = gt.wall_slot_check(None, None, None, tiles, w38, 90.0, MATCH)
    assert t is tiles[2] and info["row_drift_mm"] == 8.8
    with pytest.raises(ValueError, match=r"nothing on the slot .*row drift check: the stacks are not shifted evenly"):
        gt.wall_slot_check(None, None, None, _left_row([8.8, 2.0, 8.8, -3.0]), w38, 90.0, MATCH)


def test_real_motor_server_refused_inside_a_simulation(monkeypatch):
    """2026-12-15 incident: a sim run started the real left arm server through a second grasp_tile import."""
    import sys
    from types import ModuleType
    fake = ModuleType("connected_sim")
    fake.ACTIVE = object()
    monkeypatch.setitem(sys.modules, "connected_sim", fake)
    started = []
    monkeypatch.setattr(gt.subprocess, "Popen", lambda *a, **k: started.append(a))
    with pytest.raises(RuntimeError, match="inside a simulation"):
        gt.ArmClient(print, "left")
    assert started == []
