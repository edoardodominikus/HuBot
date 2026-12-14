import time
from types import SimpleNamespace

import pytest

from scripts import web_grasp as web


def row(stamp, x=0):
    return dict(
        target_id=str(stamp),
        rgb_ns=stamp,
        geometry=dict(center_mm=[x, 0, 28], yaw_deg=0),
        expected_mm=28,
        pin=[710, 300],
        pose="p",
        registration="r",
        jpeg="image",
        skew_ms=5,
        reason="observed",
    )


def test_recheck_and_reject_changed_target(monkeypatch):
    desk = web.PlanningDesk()
    t = time.monotonic_ns()
    old = row(t)
    desk.remember(old)
    new = row(t + 1)
    server = SimpleNamespace(
        pickup_check=SimpleNamespace(live=lambda *args: new), arm_snapshot={}, feeds={}
    )
    body = dict(target=str(t), arm="left", grip="auto", drop=None)
    monkeypatch.setattr(web, "plan", lambda *args: dict(motion_allowed=False))
    assert not desk.request(server, body)["motion_allowed"]
    for bad in [
        dict(body, arm="other"),
        dict(body, grip=22),
        dict(body, drop=[-1, 0]),
        dict(body, motion_allowed=True),
        dict(body, target="wrong"),
    ]:
        with pytest.raises(ValueError):
            desk.request(server, bad)
    for changes in [
        dict(rgb_ns=t),
        dict(registration="other"),
        dict(pose="other"),
        dict(geometry=row(t, 22)["geometry"]),
        dict(geometry=None),
    ]:
        new = dict(row(t + 1), **changes)
        if new["geometry"] is None:
            del new["geometry"]
        with pytest.raises(ValueError):
            desk.request(server, body)
    monkeypatch.setattr(web.time, "monotonic_ns", lambda: t + 61_000_000_000)
    with pytest.raises(ValueError, match="fresh"):
        desk.request(server, body)


def test_real_model_screen():
    import json
    from pathlib import Path

    from scripts.pickup_check import PickupCheck

    directory = Path("outputs/integration/arm_check_1797229120590765696")
    if not (directory / "connected.json").is_file():
        pytest.skip("Requires recorded connected wall")
    check = PickupCheck(
        "outputs/lack_d435i/table_20261213_155415_513254/marker_pose.json",
        "outputs/integration/d435i_factory_20261214.json",
    )
    check.survey = json.loads(
        Path("outputs/integration/survey_155415.json").read_text()
    )
    obs = next(
        r
        for r in json.loads((directory / "connected.json").read_text())["537_298"]
        if r.get("geometry")
    )
    data = json.loads((directory / "left.json").read_text())
    audit = {
        "left": dict(
            positions={k: v["Present_Position"] for k, v in data["motors"].items()},
            blocks=[],
        )
    }
    result = web.plan(check, audit, obs, "left", "auto", [690, 380])
    assert not result["motion_allowed"]
    assert "Possible finger overlap" in result["blocks"]
    assert len(result["alternatives"]) == 2
    assert [s["stage"] for s in result["path"]] == [
        "Approach",
        "Grab",
        "Lift",
        "Transport",
        "Place",
        "Retract",
    ]
    assert all(len(s["uv"]) == len(s["xyz"]) == 21 for s in result["path"])


def test_shifted_wall_keeps_clearance_flags():
    import json
    from pathlib import Path
    from scripts.pickup_check import PickupCheck

    base = Path("outputs/integration")
    file = base / "shift_check_1797239938466827062.json"
    if not file.exists():
        pytest.skip("Shifted W01 recording unavailable")
    pose = Path("outputs/lack_d435i/table_20261214_170338_034161")
    check = PickupCheck(pose / "marker_pose.json", base / "d435i_factory_20261214.json")
    check.survey = json.loads((pose / "survey.json").read_text())
    obs = json.loads(file.read_text())[0]
    audit = json.loads((base / "arm_check_1797239563703575522/right.json").read_text())
    snap = dict(
        positions={k: v["Present_Position"] for k, v in audit["motors"].items()},
        blocks=["elbow margin"],
    )
    row = web.plan(check, {"right": snap}, obs, "right", "auto", None)
    assert row["motion_allowed"] is False and "elbow margin" in row["blocks"]
    assert "Possible finger overlap" in row["blocks"]
    assert len(row["alternatives"]) == 2
    assert any(x["width"] == 30 and x["hover_mm"] == 45 for x in row["alternatives"])
