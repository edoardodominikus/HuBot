"""Fast hu sweep (scripts/hu_sweep.py): arm models and the kinematic simulator only, no motors, no GPU."""
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from scripts import hu_sweep as hs

ROOT = Path(__file__).resolve().parents[1]


class Straight:
    """joint angles = counts / CPR, so the timing can be checked without an arm"""
    zero, sign = np.zeros(5), np.ones(5)


def seq(*rows):
    return [(n, np.array(c, float) / hs.gt.CPR) for n, c in rows]


@pytest.mark.parametrize("v,a", [(100, 100), (200, 600)])
def test_timing_keeps_the_limits_and_completes_every_push(v, a):
    s = seq(("front H02", [0] * 5), ("push H02", [0, 150, -90, 0, 0]), ("back H02", [0] * 5),
            ("front H01", [120, 10, 0, 0, 0]), ("push H01", [120, 160, -90, 0, 0]), ("back H01", [120, 10, 0, 0, 0]))
    x, part, T = hs.timed(Straight, s, v, a)
    z = np.vstack([x[:1], x, x[-1:]])
    assert np.abs(np.diff(z, axis=0)).max() / hs.STREAM_DT <= v + 1e-6
    assert np.abs(np.diff(z, 2, axis=0)).max() / hs.STREAM_DT ** 2 <= a + 1e-3
    assert np.allclose(x[0], 0) and np.allclose(x[-1], [120, 10, 0, 0, 0], atol=0.5)
    for _, q in (s[1], s[4]):                  # the full stroke is reached before turning back
        assert np.abs(x - np.asarray(q) * hs.gt.CPR).max(1).min() < 2.5


def test_the_left_arm_lays_all_17_tiles_face_up_in_the_simulator():
    r = subprocess.run([sys.executable, "demos/hu_sweep_sim.py", "pytest", "1", "-1", "22.3", "22.3", "1", "0", "0", "0.7"],
                       cwd=ROOT, capture_output=True, text=True, timeout=300, env=dict(os.environ, OMP_NUM_THREADS="2"))
    assert "pytest ok True" in r.stdout and "up 17 /17" in r.stdout, r.stdout[-800:] + r.stderr[-800:]


# air sweep -------------------------------------------------------------------------------------------------------
SURVEY = ROOT / "outputs/lack_d435i/table_20261214_170338_034161/survey.json"
RIGHT = dict(shoulder_pan=2510, shoulder_lift=1638, elbow_flex=2490, wrist_flex=2052, wrist_roll=2125, gripper=1925)
LEFT = dict(shoulder_pan=1467, shoulder_lift=2189, elbow_flex=1741, wrist_flex=1977, wrist_roll=2976, gripper=2077)


def web_model(arm):
    """As web_motion._model builds it."""
    import json
    m = hs.gt.RealArmModel(arm=arm)
    if not m.calibration_file:
        m.base = np.asarray(json.loads(SURVEY.read_text())["arms"][arm]["nominal_table_from_base"], float)[:3, 3] / 1000
    return m


@pytest.fixture(scope="module")
def planned(tmp_path_factory):
    import json
    out = {}
    for v, a in ((100, 100), (200, 600)):
        air = hs.AirSweep.__new__(hs.AirSweep)
        air.arm, air.model, air.other_model = "left", web_model("left"), web_model("right")
        air.out, air.stop_requested = tmp_path_factory.mktemp("air"), False
        hover = json.loads((hs.gt.WS / hs.gt.POSES_BY_ARM["left"]).read_text())["hover_test"]["raw"]
        out[v, a] = air, air.plan_outside(dict(start=LEFT, hover=hover, v=v, a=a, other=RIGHT))
    return out


def server_validate(points, v, a):
    """The motor server's own trajectory check, without a port."""
    import json
    sys.path.insert(0, str(hs.gt.WS / "scripts"))
    from types import SimpleNamespace

    import stream_motion as sm
    prof = json.loads((hs.gt.WS / "configs/motion.json").read_text())
    m = sm.Motion.__new__(sm.Motion)
    m.cfg = dict(prof["streaming"], max_speed_raw_per_s=v, max_accel_raw_per_s2=a)
    m.grasp, m.grip = prof["grasp"], SimpleNamespace(torque_may_be_on=True)
    m.arm = SimpleNamespace(ranges={j: prof["validated_ranges_raw"][j] for j in hs.ARM})
    m.io = SimpleNamespace(read=lambda: dict(zip(hs.ARM, points[0])))
    return m.validate_traj(dict(dt=hs.STREAM_DT, points=[dict(q=dict(zip(hs.ARM, map(float, p)))) for p in points]))


@pytest.mark.parametrize("va", [(100, 100), (200, 600)])
def test_the_air_sweep_is_high_joined_up_and_passes_the_motor_servers_check(planned, va):
    air, (first, parts, lowest) = planned[va]
    assert lowest > 85
    assert np.abs(hs.counts(air.model, first) - parts[0][1][0]).max() < 1
    for (_, x, _, T), (_, y, _, _) in zip(parts, parts[1:]):
        assert np.abs(x[-1] - y[0]).max() < 0.5
    for _, x, names, T in parts:
        assert T <= hs.PART_S and len(names) == len(x)
        rng = np.random.default_rng(0)
        for lead in [[0] * 5, [-3, 9, -1, -2, -3], *rng.uniform(-25, 25, (40, 5)), *rng.integers(-12, 13, (40, 5))]:
            sent = air._from_here(x, np.array(lead, float), *va)
            assert np.abs(sent[0] - x[0] - lead).max() < 1e-9 and np.allclose(sent[-1], x[-1])
            server_validate(sent, *va)
    pushed = {n.split()[1] for p in parts for n in p[2] if n.startswith("push")}
    assert pushed == set(hs.hp.ALL_HAND_SLOTS)


def test_the_report_tells_a_good_run_from_one_that_lags(planned, tmp_path):
    import json

    from scripts.hu_sweep_log import follow
    air, (_, parts, _) = planned[200, 600]
    s = json.loads((hs.gt.WS / "configs/motion.json").read_text())["streaming"]

    def run(delay, sag):
        res = []
        for n, (_, x, names, _) in enumerate(parts):
            x = np.vstack([x[:1], x, np.repeat(x[-1:], 15, 0)])
            late = x[np.clip(np.arange(len(x)) - delay, 0, None)] + np.array([0, sag, sag, sag, 0.0])
            f = tmp_path / f"{delay}_{sag}_{n}.json"
            f.write_text(json.dumps(dict(rows=[[i * hs.STREAM_DT, g.tolist(), p.tolist(), None, None, None]
                                               for i, (g, p) in enumerate(zip(x, late))])))
            res.append((dict(log=str(f)), names))
        return follow(air.model, res, s)
    good = run(5, 3)                  # 0.1 s late, 3 counts of sag
    assert good["ok"], good["text"]
    assert len(good["past_face_mm"]) == 17
    assert not run(40, 0)["ok"] and run(40, 0)["lag_ratio"] > good["lag_ratio"]


def test_the_website_starts_one_air_sweep_for_the_left_arm_and_unlocks_nothing(tmp_path, monkeypatch):
    import json
    import time
    from types import SimpleNamespace

    from scripts import web_motion as wm
    monkeypatch.setattr(wm, "STATE", tmp_path / "state.json")
    monkeypatch.setattr(wm, "other_arm_processes", lambda: [])
    monkeypatch.setattr(wm, "grasp_approved", lambda arm: (True, ""))
    monkeypatch.setattr(hs.gt, "runs_dir", lambda: tmp_path)
    started = []
    monkeypatch.setattr(wm.WebAirSweep, "start", lambda self: started.append(self))
    survey = json.loads(SURVEY.read_text())
    server = SimpleNamespace(pickup_check=SimpleNamespace(survey=survey, s=SimpleNamespace(version="v")),
                             feeds=dict(rgb=None, left=None, right=None))
    m = wm.WebMotion(server)
    with pytest.raises(ValueError, match="heartbeat"):
        m.command(dict(action="hu_air", ack=True))
    m.last_poll = time.monotonic()
    with pytest.raises(ValueError, match="acknowledged"):
        m.command(dict(action="hu_air", ack=False))
    out = m.command(dict(action="hu_air", ack=True))
    assert len(started) == 1 and started[0].arm == "left" and out["job"]["mode"] == "hu-air"
    assert started[0].other_model.arm == "right" and started[0].client is None      # nothing opened yet
    m.last_poll = time.monotonic()
    with pytest.raises(ValueError, match="still active"):
        m.command(dict(action="hu_air", ack=True))
    started[0].completed = started[0].finished = True
    assert not out["job"]["review_pending"] and not m.hu_unlocked("left")


def test_after_a_stop_the_way_home_starts_where_the_arm_really_is(planned):
    import json
    from types import SimpleNamespace
    air, (_, parts, _) = planned[200, 600]
    mid = parts[0][1][len(parts[0][1]) // 2]
    job = hs.AirSweep.__new__(hs.AirSweep)
    job.model, job.other_model, job.other_raw, job.avoid = air.model, air.other_model, RIGHT, None
    job.poses = json.loads((hs.gt.WS / hs.gt.POSES_BY_ARM["left"]).read_text())
    job.q, seen = air.model.q(LEFT), []              # stale: the start of the part
    pos = dict(zip(hs.ARM, (int(round(x)) for x in mid)), gripper=2077)
    job.client = SimpleNamespace(hello=dict(ranges=dict(gripper=[2047, 3048])), call=lambda cmd, **k: dict(ok=True, pos=pos))
    job.say = job.log = lambda *a, **k: None
    job.top_m, job.hover_above, job.extended = 0.014, hs.gt.HOVER_ABOVE, True
    job.gripper = lambda *a, **k: seen.append("gripper")
    job.move = lambda raw, what, **k: seen.append(what)
    job.release = lambda: seen.append("release")
    job.rest = {j: LEFT[j] for j in hs.ARM}
    job.go_home("after stop")
    assert np.abs(hs.counts(job.model, job.q) - mid).max() < 1
    assert seen[-1] == "release" and any("hover_test" in x for x in seen) and not any("rise" in x for x in seen)


def test_an_arm_that_sank_while_planning_is_not_moved(planned, monkeypatch):
    """Real run 2026-12-16 23:25: lift 2189 and elbow 1741 when planned, 1645 and 2822 at torque on."""
    import json
    from types import SimpleNamespace

    import pytest
    air, (first, parts, _) = planned[200, 600]
    job = hs.AirSweep.__new__(hs.AirSweep)
    job.model, job.other_model, job.arm, job.avoid, job.stop_requested = air.model, air.other_model, "left", None, False
    job.poses = json.loads((hs.gt.WS / hs.gt.POSES_BY_ARM["left"]).read_text())
    start = dict(shoulder_pan=1467, shoulder_lift=2189, elbow_flex=1741, wrist_flex=1977, wrist_roll=2976, gripper=2077)
    sank, sent = dict(start, shoulder_lift=1645, elbow_flex=2822), []

    def call(cmd, **k):
        sent.append(cmd)
        return dict(ok=True, pos=sank)
    hello = dict(ok=True, pos=start, ranges=dict(gripper=[2047, 3048]),
                 streaming=dict(max_speed_raw_per_s=200, max_accel_raw_per_s2=600))
    monkeypatch.setattr(hs.gt, "ArmClient", lambda log, arm: SimpleNamespace(hello=hello, call=call))
    job.say = job.log = job.gate = lambda *a, **k: None
    job.read_other = lambda: RIGHT
    job.plan_outside = lambda j: (first, parts, 95.0)
    with pytest.raises(hs.gt.Halt, match="shoulder_lift -544, elbow_flex \\+1081"):
        job.sequence()
    assert sent == ["enable", "release"] and job.torque_on is False


def test_a_sagging_lift_does_not_stop_the_sweep_between_two_parts(planned, monkeypatch):
    """Real run 2026-12-17 00:04: after part 2 the lift rested 34 counts under its goal and part 3 was refused."""
    import json
    from types import SimpleNamespace
    air, (first, parts, _) = planned[100, 100]
    job = hs.AirSweep.__new__(hs.AirSweep)
    job.model, job.other_model, job.arm, job.stop_requested = air.model, air.other_model, "left", False
    job.poses = json.loads((hs.gt.WS / hs.gt.POSES_BY_ARM["left"]).read_text())
    pos, ran = dict(LEFT, gripper=2062), []

    def call(cmd, goal=None, points=None, settle=True, label=None, **k):
        end = goal if cmd == "move" else points[-1]["q"] if cmd == "traj" else None
        if cmd == "traj":
            assert all(abs(points[0]["q"][j] - pos[j]) <= 20 for j in hs.ARM)      # the server's START_TOL_RAW
            ran.append(label)
        if end:
            pos.update({j: int(round(end[j])) + (0 if settle or j != "shoulder_lift" else 34) for j in hs.ARM})
        return dict(ok=True, pos=dict(pos), temps={})
    hello = dict(ok=True, pos=dict(pos), ranges=dict(gripper=[2047, 3048]),
                 streaming=dict(max_speed_raw_per_s=100, max_accel_raw_per_s2=100, rates_hz=[30, 50],
                                max_points=3000, max_duration_s=60))
    monkeypatch.setattr(hs.gt, "ArmClient", lambda log, arm: SimpleNamespace(hello=hello, call=call))
    job.say = job.log = job.gate = job.go_home = job.check_temps = lambda *a, **k: None
    job.move = lambda raw, what, **k: pos.update({j: int(raw[j]) for j in hs.ARM})
    job.read_other, job.plan_outside = lambda: RIGHT, lambda j: (first, parts, 95.0)
    job.other_raw = RIGHT
    job.report, job.out = lambda *a: dict(text="done"), "x"
    job.sequence()
    # 2026-12-17: rest to hover_test to above the row is one trajectory now, then the sweep parts
    assert ran == ["move_above_the_row"] + [f"air_sweep_{i}" for i in range(1, len(parts) + 1)] and len(ran) == 4
    assert job.completed


def test_the_measured_sag_is_taken_off_and_the_arm_ends_on_the_plan(planned, tmp_path, monkeypatch):
    """Air sweep logs made with a trailing, sagging arm: the sag is found again, and taking it off fixes the strokes."""
    import json

    from scripts import hu_sweep_log as log
    air, _ = planned[100, 100]
    sag = {k: np.array([-1, 8, 15 + i / 3, 4, 3.0]) for i, k in enumerate(hs.ORDER)}
    start = {j: LEFT[j] for j in hs.ARM}
    hover = json.loads((hs.gt.WS / hs.gt.POSES_BY_ARM["left"]).read_text())["hover_test"]["raw"]
    streaming = json.loads((hs.gt.WS / "configs/motion.json").read_text())["streaming"]

    def sweep(name, trim):
        job = hs.AirSweep.__new__(hs.AirSweep)
        job.arm, job.model, job.other_model, job.stop_requested = "left", air.model, air.other_model, False
        job.out, job.sag = tmp_path / name, trim
        job.out.mkdir()
        _, parts, lowest = job.plan_outside(dict(start=start, hover=hover, v=100, a=100, other=RIGHT))
        assert lowest >= hs.AIR_FLOOR_MM
        res = []
        for n, (_, x, names, _) in enumerate(parts, 1):
            x = np.vstack([x, np.repeat(x[-1:], 40, 0)])
            off = np.array([sag[(names[i] if i < len(names) else names[-1]).split()[-1]] for i in range(len(x))])
            f = job.out / f"stream-air_sweep_{n}-x.json"
            f.write_text(json.dumps(dict(rows=[[i * hs.STREAM_DT, g.tolist(), p.tolist()]
                                               for i, (g, p) in enumerate(zip(x, log.trail(x, hs.STREAM_DT) + off))])))
            res.append((dict(log=str(f)), names))
        (job.out / "events.json").write_text(json.dumps([dict(air_sweep=dict(v=100, a=100))]))
        return job, log.follow(air.model, res, streaming, trim)
    monkeypatch.setattr(hs, "SAG_FILE", tmp_path / "sag.json")
    job, plain = sweep("plain", {})
    found = log.save_sag(job.out)
    assert max(np.abs(np.array(found[k]) - sag[k]).max() for k in hs.ORDER) < 1.5
    loaded = hs.load_sag()
    assert set(loaded) == set(hs.ORDER) and hs.load_sag("right") == {}
    job, fixed = sweep("fixed", loaded)
    assert min(fixed["past_face_mm"].values()) > min(plain["past_face_mm"].values()) + 2
    assert fixed["push_height_mm"][0] > plain["push_height_mm"][0] + 5 and fixed["ok"], fixed["text"]
    again = log.measure_sag(job.out)           # a run with the sag taken off still measures the whole sag
    assert max(np.abs(np.array(again[k]) - sag[k]).max() for k in hs.ORDER) < 1.5
