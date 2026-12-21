from scripts import check_rest_pose as cr


def test_ranges_are_widened_only_inside_the_calibrated_travel():
    ok = dict(a=(100, 900), b=(100, 900), c=(100, 900), d=(100, 900))
    travel = dict(a=(50, 1000), b=(50, 905), c=(50, 1000), d=(50, 1000))
    r = cr.judge(dict(a=950, b=903, c=1010, d=500), ok, travel)
    assert r["a"]["proposed"] == [100, 965] and r["b"]["proposed"] == [100, 905]
    assert r["c"]["state"] == "beyond the calibrated travel" and r["c"]["proposed"] is None
    assert r["d"]["state"] == "ok"


def test_the_last_known_rest_positions_pass():
    left = dict(shoulder_pan=2079, shoulder_lift=1201, elbow_flex=2830, wrist_flex=1977, wrist_roll=2914, gripper=2062)
    right = dict(shoulder_pan=2138, shoulder_lift=969, elbow_flex=3138, wrist_flex=1898, wrist_roll=2048, gripper=1926)
    for arm, raw in dict(left=left, right=right).items():
        r = cr.check(arm, raw)
        assert r["path"]["ok"] and all(v["state"] == "ok" for v in r["joints"].values())


def test_a_stuck_reader_gives_up(tmp_path, monkeypatch):
    import time

    import pytest

    from scripts import check_rest_pose as cr
    (tmp_path / "scripts").mkdir()
    run = tmp_path / "scripts/run.sh"
    run.write_text("#!/bin/sh\nsleep 60\n")
    run.chmod(0o755)
    monkeypatch.setattr(cr, "WS", tmp_path)
    monkeypatch.setattr(cr, "READ_TIMEOUT_S", 0.5)
    t = time.monotonic()
    with pytest.raises(RuntimeError, match="no answer"):
        cr.read_arm("left")
    assert time.monotonic() - t < 8
