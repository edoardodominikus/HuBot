"""The 3D table twin's arm path (2026-12-19): goals noted just before they go to the arm, turned into table mm."""
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from scripts import grasp_tile as gt
from scripts import web_motion as wm

ARM = gt.ARM


def raw(v):
    return {j: float(v + i) for i, j in enumerate(ARM)}


class Job:
    def __init__(self, out="run1"):
        self.events, self.arm, self.out, self.mode, self.finished = [], "left", Path(out), "flip", False

    def log(self, ev):
        self.events.append(ev)


def test_move_and_traj_goals_are_noted_on_the_run():
    job = Job()
    gt.note_goal(job.log, "move", dict(goal=raw(100)))
    assert job.sent_goals == [[100.0, 101.0, 102.0, 103.0, 104.0]] and job.sent_total == 1 and job.sent_leg == 1
    pts = [{"q": raw(k)} for k in range(100)]
    gt.note_goal(job.log, "traj", dict(points=pts, dt=0.02))
    assert job.sent_goals[-1][0] == 99.0                       # the end of the trajectory is always kept
    assert 2 <= job.sent_leg <= 30 and job.sent_total == 1 + job.sent_leg


def test_noting_never_gets_in_the_way():
    job = Job()
    for cmd, kw in [("positions", {}), ("gripper", dict(goal=2000)), ("move", dict(goal={"x": 1})),
                    ("move", dict(goal=None)), ("traj", dict(points=[])), ("traj", dict(points=[{"q": "bad"}]))]:
        gt.note_goal(job.log, cmd, kw)
    assert not hasattr(job, "sent_goals")
    gt.note_goal(lambda ev: None, "move", dict(goal=raw(1)))     # a log that is not a run's: nothing, no error
    gt.note_goal(print, "move", dict(goal=raw(1)))
    keep = gt.SENT_KEEP
    for k in range(keep + 50):
        gt.note_goal(job.log, "move", dict(goal=raw(k)))
    assert len(job.sent_goals) == keep and job.sent_total == keep + 50


class Model:
    map_path = Path("maps/left.json")

    def q(self, r):
        return np.array([r[j] for j in ARM] if isinstance(r, dict) else r, float)

    def tip(self, q):
        return q[:3] / 1000.0


def motion(models=None):
    m = object.__new__(wm.WebMotion)
    m.server = SimpleNamespace(pickup_check=SimpleNamespace(s=SimpleNamespace(version="pose-sha"),
                                                            survey={"calibration": "survey-1"}))
    m._path_models = {("left", "survey-1"): Model()} if models is None else models
    return m


def test_paths_in_table_mm_with_the_motion_going_now():
    m, job = motion(), Job()
    for k in (10, 20):
        gt.note_goal(job.log, "move", dict(goal=raw(k)))
    out = m._paths_view(job)
    assert len(out) == 1 and out[0]["active"] and out[0]["leg"] == 1 and out[0]["survey"] == "pose-sha"
    assert out[0]["path_mm"] == [[10.0, 11.0, 12.0], [20.0, 21.0, 22.0]]
    assert out[0]["map_file"] == str(Model.map_path)
    gt.note_goal(job.log, "move", dict(goal=raw(30)))
    assert m._paths_view(job)[0]["path_mm"][-1] == [30.0, 31.0, 32.0]     # only the new goal is worked out
    job.finished = True
    assert m._paths_view(job)[0]["active"] is False
    assert m._paths_view(None)[0]["path_mm"][-1] == [30.0, 31.0, 32.0]    # kept after the run, for a look afterwards


def test_only_the_last_runs_are_kept():
    m = motion()
    for n in range(wm.PATH_RUNS + 3):
        job = Job(f"run{n}")
        gt.note_goal(job.log, "move", dict(goal=raw(n)))
        m._paths_view(job)
    out = m._paths_view(None)
    assert [p["run"] for p in out] == [f"run{n}" for n in range(3, wm.PATH_RUNS + 3)]


def test_a_model_still_being_built_never_holds_the_poll():
    gate = threading.Event()
    m = motion(models={})
    m._model = lambda arm: (gate.wait(5), Model())[1]
    job = Job()
    gt.note_goal(job.log, "move", dict(goal=raw(5)))
    t = time.monotonic()
    assert m._paths_view(job) == []                       # no points yet, and no wait
    assert time.monotonic() - t < 0.5
    gate.set()
    for _ in range(100):
        if m._path_models.get(("left", "survey-1")) is not None:
            break
        time.sleep(0.02)
    assert m._paths_view(job)[0]["path_mm"] == [[5.0, 6.0, 7.0]]      # the next poll has it


def test_both_arm_runs_are_left_out():
    m, job = motion(), Job()
    job.arm = "both"
    gt.note_goal(job.log, "move", dict(goal=raw(5)))
    assert m._paths_view(job) == []


def test_the_drag_aims_past_the_spot_by_what_real_drags_fell_short():
    from scripts import stand_tile as st
    src, spot = np.array([-0.049, 0.016]), np.array([-0.048, 0.085])           # B to F, arm frame, m
    cls = st.Stand
    aim = cls.drag_aim(src, spot)
    u = (spot - src) / np.linalg.norm(spot - src)
    assert abs(np.dot(aim - spot, u) * 1000 - 8.0) < 0.01                   # 8 mm further along the drag
    # the real drags left the tile at (-3, -8) .. (-4, -8) mm from the spot: only the 8 mm along the drag is corrected
    assert np.allclose((aim - spot) * 1000, [0.1, 8.0], atol=0.2)
    near = spot + np.array([0.0, 0.02])
    assert np.array_equal(cls.drag_aim(near, spot), spot)                   # short drags: no change (not measured)
