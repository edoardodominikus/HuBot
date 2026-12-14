import time
from types import SimpleNamespace

import pytest

from scripts import verify_wall_transfer as wall


def test_traces_three_new_pairs_per_stage(monkeypatch):
    check = SimpleNamespace(s=SimpleNamespace(version="v"), registration="reg")

    def feed():
        return SimpleNamespace(
            get=lambda: (1, time.monotonic()), error=None, device={"usb_port": "x"}
        )

    feeds = dict(rgb=feed(), depth=feed())
    plan = dict(
        calibration="v", registration="reg", source_xy_mm=[0, 160], buffer_xy_mm=[0, 0]
    )
    witness = dict(gripper_loaded=False, wrist_tile_held=False)

    def guard():
        return dict(witness, wrist_ns=time.monotonic_ns())

    verify = wall.WallVerifier(check, feeds, plan, guard)
    monkeypatch.setattr(wall, "inspect_spot", lambda *args: dict(height_mm=args[-1]))

    def run(stage):
        return verify(wall.digest(plan), stage, time.monotonic_ns())

    for stage, expected in [
        ("approach", (28, 0)),
        ("grab", (14, 0)),
        ("place", (14, 14)),
    ]:
        witness.update(gripper_loaded=stage == "grab", wrist_tile_held=stage == "grab")
        result = run(stage)
        assert len(set(row["depth_ns"] for row in result["views"])) == 3
        assert all(
            (row["source"]["height_mm"], row["buffer"]["height_mm"]) == expected
            for row in result["views"]
        )
    with pytest.raises(ValueError, match="gripper"):
        run("grab")
    feeds["depth"].device["usb_port"] = "y"
    with pytest.raises(ValueError, match="Different"):
        run("place")
    check.registration = "changed"
    with pytest.raises(ValueError, match="changed"):
        run("place")


def test_recorded_stack_is_never_validated_as_empty_buffer():
    from pathlib import Path

    import cv2

    from scripts.pickup_check import PickupCheck, replay

    folder = Path("outputs/commissioning/gpu0.dhn0bQZi/capture/frames/783608932814777")
    reg = Path("outputs/integration/d435i_factory_20261214.json")
    if not folder.exists() or not reg.exists():
        pytest.skip("Recorded camera evidence unavailable")
    check = PickupCheck(folder.parent.parent / "pose.json", reg)
    row = replay(folder, reg, (770, 308), "upper")
    source = row["geometry"]["center_mm"][:2]
    with pytest.raises(ValueError, match="occupied or uncertain"):
        wall.inspect_spot(
            check,
            cv2.imread(str(folder / "rgb.png")),
            cv2.imread(str(folder / "depth.png"), -1),
            row["rgb_ns"],
            row["depth_ns"],
            source,
            0,
        )
