"""Calibration sweep and temperature re-check rules (2026-12-16). No cameras or motors."""

import pytest

from scripts import calib_sweep as csw
from scripts import connected_wall as cw
from scripts import grasp_tile as gt


def grasp(readings):
    g = gt.Grasp.__new__(gt.Grasp)
    g.events, g.temps = [], {}
    g.log, g.say = g.events.append, (lambda s: g.events.append({"status": s}))
    it = iter(readings)
    g.client = type("C", (), {"calls": 0})()

    def call(cmd):
        g.client.calls += 1
        r = next(it)
        return dict(ok=False) if r is None else dict(ok=True, temps=r)
    g.client.call = call
    return g


OK = dict(elbow_flex=40, gripper=39)


def hot(v, j="gripper"):
    return dict(OK, **{j: v})


def test_one_false_reading_is_ignored_and_logged():
    g = grasp([hot(58), OK, OK])
    g.check_temps()
    assert g.client.calls == 3 and g.temps == OK
    assert any(e.get("temperature_misread") == {"gripper": 58} for e in g.events)


@pytest.mark.parametrize("readings", [
    [hot(55), hot(55)],                          # really hot: confirmed at once
    [hot(58), OK, hot(55)],                      # either re-read at the limit returns to rest
    [hot(58), None],                             # a failed re-read is not trusted
    [hot(58), dict(elbow_flex=40)],              # the suspect motor does not answer
    [hot(58), hot(56, "elbow_flex")],            # another motor at the limit
])
def test_a_confirmed_or_doubtful_reading_returns_to_rest(readings):
    with pytest.raises(gt.AutoReturn, match="temperature limit"):
        grasp(readings).check_temps()


def test_normal_readings_are_read_once_and_the_limit_is_unchanged():
    g = grasp([hot(54)])
    g.check_temps()
    assert g.client.calls == 1 and gt.TEMP_LIMIT_C == 55


def test_resume_only_at_a_low_pose():
    poses = [dict(low=False), dict(low=True), dict(low=False)]
    csw.check_start_at(poses, 0)
    csw.check_start_at(poses, 1)
    for k in (2, 3, -1):
        with pytest.raises(ValueError):
            csw.check_start_at(poses, k)


def test_layout_is_the_sheet_on_the_table():
    cells = {k: (x, y) for k, x, y, *_ in cw.marks()}
    assert cw.TABLE_SHEET == "slide" and cells["FL1"] == (150, 77) and cells["M11"] == (110, 143)
    assert {k for k, *_ in cw.marks(cw.exposed)} == set(cells)      # the other print: same cells, other places


def test_a_calibrated_model_starts_with_a_zero_error_prior():
    g = gt.Grasp.__new__(gt.Grasp)
    g.arm, g.out, g.calibration = "right", None, dict(key="x")
    g.model = type("M", (), {"calibration_file": "cal.yaml"})()
    assert g.slot_prior() == [0.0, 0.0]
    g.model.calibration_file = None
    assert g.slot_prior() is None


def _hyps(*rows):
    return lambda *a, **k: dict(centre=[0.0, -66.0], hypotheses=[(s, 0.0, x, y, 400) for s, x, y in rows])


def test_place_check_near_tie_is_settled_only_by_the_error_seen_at_the_pick(monkeypatch):
    """Real run 20261216-140751: best (0, +2), rival (+2, +8) scoring the same, pick error (-2, +3)."""
    from types import SimpleNamespace

    from scripts import layout_register as lr
    monkeypatch.setattr(lr, "register", _hyps((2.00, 0.0, 2.0), (2.02, 2.0, 8.0)))
    cal, uncal = SimpleNamespace(calibration_file="cal.yaml"), SimpleNamespace(calibration_file=None)
    xy, info = gt.destination_check(cal, None, None, (0.0, -66.0), None, [-1.9, 3.0])
    assert info["accepted_by"] == "agrees with the pick" and tuple(xy) == (0.0, -68.0)
    with pytest.raises(ValueError, match="almost as well"):
        gt.destination_check(uncal, None, None, (0.0, -66.0), None, [-1.9, 3.0])
    with pytest.raises(ValueError, match="almost as well"):       # the best line-up disagrees with the pick
        gt.destination_check(cal, None, None, (0.0, -66.0), None, [7.0, 3.0])


RUN = "/mnt/hdd/mahjongbot/grasp_runs/20261216-141520-grasp"     # operator asked W04 upper; W04 one tile, W05 two


def _real_job(slot, top_mm, answers=()):
    import json
    from pathlib import Path

    import cv2
    from real_arm_model import RealArmModel

    from scripts.layout_target import WALL
    run = Path(RUN)
    model = RealArmModel(arm="right")
    if not (run / "events.json").exists() or not model.calibration_file:
        pytest.skip("saved run or calibration not on this machine")
    rec = next(e["frame"] for e in json.loads((run / "events.json").read_text()) if "frame" in e)
    g = gt.Grasp.__new__(gt.Grasp)
    g.arm, g.model, g.q, g.out, g.events, g.slot_lock = "right", model, model.q(rec["q_raw"]), None, [], None
    g.calibration, g.top_m, g.asked = dict(key="x"), top_mm / 1000, []
    g.layout = dict(kind="wall", slot=slot, layer="upper" if top_mm > 20 else "lower", match=dict(across_mm=8.0, along_mm=15.0))
    g.selected = dict(geometry=dict(center_mm=[*map(float, WALL[slot][0]), float(top_mm)], yaw_deg=90.0), layout=g.layout)
    g.log, g.say = g.events.append, (lambda s: None)
    it = iter(answers)
    g.gate = lambda prompt, keys=("c",), **k: (g.asked.append(prompt), next(it))[1]
    frame = cv2.imread(str(run / rec["file"]))
    tiles = gt.fit_tile_wrist(model, frame, g.q, z=g.top_m, tile_size_mm=(30.0, 22.0), yaw_deg=90.0)[0]
    return g, frame, tiles


def test_upper_on_a_one_tile_slot_offers_that_tile():
    g, frame, tiles = _real_job("W04", 28, ["c"])
    t = g.wall_match(tiles, frame)[0]
    assert "only ONE tile" in g.asked[0] and g.top_m == gt.TILE_TOP and g.layout["layer"] == "lower"
    x, y = (g.wall_target["xy"] - g.selected["geometry"]["center_mm"][:2])
    assert abs(x) < 4 and abs(y) < 4 and t["yaw_deg"] is not None       # the tile itself, not its neighbour
    g, frame, tiles = _real_job("W04", 28, ["h"])
    with pytest.raises(gt.Halt, match="only one tile"):
        g.wall_match(tiles, frame)


def test_bottom_tile_under_a_stack_is_refused_and_a_true_upper_tile_is_accepted():
    g, frame, tiles = _real_job("W05", 14)
    with pytest.raises(gt.Halt, match="two tiles"):
        g.wall_match(tiles, frame)
    g, frame, tiles = _real_job("W05", 28)
    assert g.wall_match(tiles, frame) and g.asked == [] and g.top_m == 0.028
    assert next(e["stack_layers"]["seen"] for e in g.events if "stack_layers" in e) == 2


def test_a_calibrated_arm_is_not_one_slot_off_unless_the_print_clearly_says_so(monkeypatch):
    from types import SimpleNamespace

    import numpy as np

    from scripts import layout_register as lr
    tile = [dict(x_mm=13.0, y_mm=-185.0, yaw_deg=90.0)]
    args = (None, None, tile, np.array([13.0, -185.0]), 90.0, dict(across_mm=8.0, along_mm=15.0))
    cal, uncal = SimpleNamespace(calibration_file="c"), SimpleNamespace(calibration_file=None)

    def reg(far):
        return lambda *a, **k: dict(centre=[13.0, -185.0], hypotheses=sorted([(2.10, 0.0, -1.0, 2.0, 300), (far, 0.0, -27.0, 3.0, 300)]))
    monkeypatch.setattr(lr, "register", reg(2.07))
    t, info = gt.wall_slot_check(cal, *args, prior_mm=[0.0, 0.0])
    assert t is tile[0] and info["shift_mm"] == [-1.0, 2.0]
    with pytest.raises(ValueError):
        gt.wall_slot_check(uncal, *args, prior_mm=[0.0, 0.0])
    monkeypatch.setattr(lr, "register", reg(1.80))          # clearly better one slot over: something moved
    with pytest.raises(ValueError):
        gt.wall_slot_check(cal, *args, prior_mm=[0.0, 0.0])
