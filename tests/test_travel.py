"""Travel legs as one trajectory (grasp_tile.Grasp.travel, 2026-12-17). Fake motor servers that run the real
server's trajectory check. Nothing real is opened."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
import test_default_hold as tdh      # noqa: E402  (web fixture and fake server)
from test_default_hold import web    # noqa: E402,F401
from scripts import grasp_tile as gt          # noqa: E402
from scripts import hu_push as hp             # noqa: E402
from scripts import hu_sweep as hs            # noqa: E402
from scripts.real_arm_model import RealArmModel   # noqa: E402

LIVE = dict(approved=True, rates_hz=[30, 50], max_speed_raw_per_s=150, max_accel_raw_per_s2=300, max_points=3000,
            max_duration_s=60, track_base_raw=60, track_per_speed_s=0.4,
            track_limit_overrides_raw=dict(shoulder_lift=100, elbow_flex=110))
SWEEP_END = dict(shoulder_pan=2914, shoulder_lift=2575, elbow_flex=894, wrist_flex=2642, wrist_roll=3240)  # run 003900
LEFT_REST = dict(shoulder_pan=1467, shoulder_lift=2189, elbow_flex=1741, wrist_flex=1977, wrist_roll=2976)
RIGHT_REST = dict(shoulder_pan=2510, shoulder_lift=1638, elbow_flex=2490, wrist_flex=2052, wrist_roll=2125)


def server_check(points, s):
    """The motor server's own trajectory check (stream_motion.Motion.validate_traj), without a port."""
    sys.path.insert(0, str(gt.WS / "scripts"))
    import stream_motion as sm
    prof = json.loads((gt.WS / "configs/motion.json").read_text())
    m = sm.Motion.__new__(sm.Motion)
    m.cfg = dict(prof["streaming"], **{k: s[k] for k in ("max_speed_raw_per_s", "max_accel_raw_per_s2")})
    m.grasp, m.grip = prof["grasp"], SimpleNamespace(torque_may_be_on=True)
    m.arm = SimpleNamespace(ranges={j: prof["validated_ranges_raw"][j] for j in gt.ARM})
    first = points[0]["q"]
    m.io = SimpleNamespace(read=lambda: {j: first[j] for j in gt.ARM})
    return m.validate_traj(dict(dt=1 / 50, points=points))


class Arm:
    """Positions, moves and trajectories. Each trajectory must start within 20 counts and pass the server check."""

    def __init__(self, pos, streaming):
        self.pos, self.calls, self.trajs = dict(pos, gripper=2062), [], []
        self.hello = dict(ok=True, pos=dict(self.pos), ranges=dict(gripper=[2047, 3048]), streaming=streaming,
                          grasp=dict(gripper_speed_raw=100))

    def call(self, cmd, **kw):
        self.calls.append((cmd, kw.get("label") or kw.get("goal")))
        if cmd == "traj":
            p = kw["points"]
            assert all(abs(p[0]["q"][j] - self.pos[j]) <= 20 for j in gt.ARM)
            server_check(p, self.hello["streaming"])
            self.trajs.append(kw)
            self.pos.update({j: int(round(p[-1]["q"][j])) for j in gt.ARM})
            if "g" in p[-1]:
                self.pos["gripper"] = p[-1]["g"]
        if cmd == "move":
            self.pos.update({j: int(kw["goal"][j]) for j in gt.ARM})
        return dict(ok=True, pos=dict(self.pos), temps={})


def sweep_job(streaming, avoid=True):
    job = hs.AirSweep.__new__(hs.AirSweep)
    job.arm, job.model, job.other_model = "left", RealArmModel(arm="left"), RealArmModel(arm="right")
    job.poses = json.loads((gt.WS / gt.POSES_BY_ARM["left"]).read_text())
    job.other_raw, job.stop_requested, job.events = RIGHT_REST, False, []
    job.avoid = hp.OtherArm(job.model, job.other_model, RIGHT_REST) if avoid else None
    job.client = Arm(SWEEP_END, streaming)
    job.say = lambda *a, **k: None
    job.log = job.events.append
    job.check_temps = lambda: None
    job.release = lambda: job.client.calls.append(("release", None))
    job.out, job.a, job.rest = Path("/nonexistent"), SimpleNamespace(), dict(LEFT_REST)
    job.top_m, job.hover_above, job.extended = 0.014, gt.HOVER_ABOVE, True
    job.max_move, job.pos_raw = 800, None
    return job


def test_the_end_of_an_air_sweep_goes_home_in_one_motion_within_the_limits():
    job = sweep_job(dict(LIVE))
    job.completed = True
    job.go_home("air sweep complete")
    traj, = job.client.trajs
    assert traj["label"] == "return_to_rest" and not any(c == "move" for c, _ in job.client.calls)
    assert job.client.calls[-1][0] == "release" and max(abs(job.client.pos[j] - LEFT_REST[j]) for j in gt.ARM) <= 1
    assert job.client.pos["gripper"] == 2047                     # the jaws closed on the way
    tips = [job.model.tip(job.model.q(p["q"]))[2] * 1000 for p in traj["points"]]
    assert min(tips) >= gt.MIN_TIP_PATH_MM - 1
    seconds = (len(traj["points"]) - 1) / 50
    assert seconds < 22, seconds                 # the stop and go way took 48.5 s on the real arm (run 003900)


def test_after_a_stop_and_without_fast_streaming_the_plain_moves_stay():
    job = sweep_job(dict(LIVE))
    job.completed = False                        # a stop: the plain way, as before
    job.go_home("after stop")
    assert not job.client.trajs and [c for c, _ in job.client.calls].count("move") >= 2
    slow = sweep_job(dict(LIVE, max_speed_raw_per_s=20))   # the right arm's streaming today
    slow.completed = True
    slow.go_home("air sweep complete")
    assert not slow.client.trajs and [c for c, _ in slow.client.calls].count("move") >= 2


def test_a_blended_path_too_near_the_other_arm_falls_back_before_anything_moves():
    job = sweep_job(dict(LIVE))
    job.completed = True
    seen = []

    def check(qs, what="", extra_mm=0.0):
        seen.append(len(qs))
        raise ValueError("camera_mount / right upper_arm would be 9 mm from the resting right arm (need 15)")
    job.avoid = SimpleNamespace(check=check, check_path=lambda *a, **k: None)
    job.go_home("air sweep complete")
    assert seen and seen[0] > 20                 # the whole blended path was sampled
    assert not job.client.trajs and any("glide_off" in e for e in job.events)
    assert [c for c, _ in job.client.calls].count("move") >= 2


def test_going_to_the_default_position_is_one_motion(web):
    tdh.Server.start = {"left": dict(SWEEP_END), "right": dict(tdh.dh.FOLDED["right"])}
    orig = tdh.Server.__init__

    def init(self, log, arm="left", twin_feed=None):
        orig(self, log, arm, twin_feed)
        self.hello["streaming"] = dict(LIVE)
        self.trajs = []
    real_call = tdh.Server.call

    def call(self, cmd, **kw):
        if cmd == "traj":
            assert self.torque
            p = kw["points"]
            assert all(abs(p[0]["q"][j] - self.pos[j]) <= 20 for j in gt.ARM)
            server_check(p, self.hello["streaming"])
            self.trajs.append(kw["label"])
            self.calls.append(cmd)
            self.pos.update({j: int(round(p[-1]["q"][j])) for j in gt.ARM})
            return dict(ok=True, pos=dict(self.pos))
        return real_call(self, cmd, **kw)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(tdh.Server, "__init__", init)
        mp.setattr(tdh.Server, "call", call)
        job = tdh.go(web, "go_default", "left")
    s, = tdh.Server.made
    assert job.completed and s.trajs == ["move_to_the_default_position"] and "move" not in s.calls
    assert tdh.near(s.pos, tdh.DEFAULT["left"]) and s.torque


def hu_job(streaming, completed=True):
    job = hp.HuPush.__new__(hp.HuPush)
    src = sweep_job(streaming)
    for k in ("arm", "model", "poses", "stop_requested", "events", "avoid", "client", "say", "log", "check_temps",
              "release", "out", "a", "rest", "extended", "max_move", "pos_raw"):
        setattr(job, k, getattr(src, k))
    job.client.call("positions")
    job.q, job.completed = job.model.q(SWEEP_END), completed
    return job


def test_a_hu_push_that_ended_normally_goes_home_in_one_motion():
    job = hu_job(dict(LIVE))
    job.go_home("hu reveal complete")
    traj, = job.client.trajs
    assert traj["label"] == "return_to_rest" and job.client.calls[-1][0] == "release"
    assert not any(c == "move" for c, _ in job.client.calls)
    stopped = hu_job(dict(LIVE), completed=False)
    stopped.go_home("after stop")
    assert not stopped.client.trajs and [c for c, _ in stopped.client.calls].count("move") >= 2


def test_a_refused_way_home_holds_and_h_then_takes_the_plain_way():
    job = sweep_job(dict(LIVE))
    job.completed = True

    def bad(*a, **k):
        raise ValueError("wrist / right upper_arm would be 5 mm from the resting right arm (need 15)")
    rest_q = job.model.q(LEFT_REST)       # only the hover_test to rest leg is refused
    job.avoid = SimpleNamespace(check=lambda *a, **k: None,
                                check_path=lambda qa, qb, what="": bad() if np.allclose(qb, rest_q) else None)
    with pytest.raises(gt.Halt, match="the way home"):
        job.go_home("air sweep complete")
    assert not any(c in ("move", "traj") for c, _ in job.client.calls)        # nothing moved, the arm holds
    job.avoid = SimpleNamespace(check=lambda *a, **k: None, check_path=lambda *a, **k: None)
    job.go_home("after stop")                                                 # the operator pressed h
    assert not job.client.trajs and [c for c, _ in job.client.calls].count("move") >= 2


def test_without_the_other_arm_known_the_plain_moves_stay():
    job = sweep_job(dict(LIVE), avoid=False)
    floor = gt.MIN_TIP_PATH_MM / 1000
    moved = []
    job.travel([(job.poses["hover_test"]["raw"], floor, None), (LEFT_REST, floor, 0)], "return to rest",
               lambda: moved.append("plain"))
    assert moved == ["plain"] and not job.client.trajs and any("glide_off" in e for e in job.events)


def test_the_automatic_fold_keeps_the_plain_moves(web):
    tdh.Server.start = {"left": dict(SWEEP_END), "right": dict(tdh.dh.FOLDED["right"])}
    orig = tdh.Server.__init__

    def init(self, log, arm="left", twin_feed=None):
        orig(self, log, arm, twin_feed)
        self.hello["streaming"] = dict(LIVE)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(tdh.Server, "__init__", init)
        web.status()
        web._drive_to("left", tdh.dh.folded("left"), "folded position", unattended=True, why="test")
        web.job.join(20)
    s, = tdh.Server.made
    assert web.job.finished and "traj" not in s.calls and s.calls.count("move") >= 1
