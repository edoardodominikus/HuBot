"""Offline tests for streaming motion (traj / stream) in the motor server. No hardware.

Step 1 of the test plan in docs/STREAMING_MODE_DESIGN.md.
"""
import io
import json
import math
import random
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import atexit
import shutil

import arm_server as srv
import move_pose as mp
import stream_motion as sm
from test_arm_server import FULL, GripBus
from test_move_pose import CAL, HOVER, REST

ARM = mp.ARM
STREAMING = {"approved": True, "rates_hz": [30, 50], "max_speed_raw_per_s": 100, "max_accel_raw_per_s2": 300,
             "track_base_raw": 60, "track_per_speed_s": 0.4,
             "track_limit_overrides_raw": {"shoulder_lift": 100, "elbow_flex": 110},
             "watchdog_ms": 100, "max_points": 3000, "max_duration_s": 60, "tick_miss_stop": 3}
PROFILE = dict(FULL, multi_joint=dict(FULL["multi_joint"], servo_speed_raw=150, max_speed_raw_per_s=100),
               grasp=dict(FULL["grasp"], descend_speed_raw_per_s=20, gripper_speed_raw=100), streaming=STREAMING)
DT = 0.02


class SimIO:
    """SyncIO on the simulated bus. status: {joint: byte} to inject an alarm; slow: extra seconds per read."""
    def __init__(self, bus):
        self.bus, self.status, self.slow = bus, {}, 0.0
    def read(self):
        if self.slow:
            self.bus.t += self.slow
        for j, st in self.status.items():
            if st:
                raise mp.Stop(f"{j} reported status 0x{st:02x} (overload)")
        return {j: self.bus.reg[j]["Present_Position"] for j in list(ARM) + ["gripper"]}
    def write(self, goals):
        for j, v in goals.items():
            self.bus.write("Goal_Position", j, int(v))
    def temperature(self, j):
        return 36


class TimedReader:
    """Lines that arrive at given simulated times; a line in the past is 'ready'."""
    def __init__(self, bus, timed, eof_at=None):
        self.bus, self.timed, self.eof_at = bus, sorted(timed, key=lambda x: x[0]), eof_at
    def ready(self, timeout=0.0):
        if self.timed and self.timed[0][0] <= self.bus.t + 1e-9:
            return True
        return self.eof_at is not None and self.bus.t >= self.eof_at
    def readline(self):
        if self.timed and self.timed[0][0] <= self.bus.t + 1e-9:
            return self.timed.pop(0)[1]
        if not self.timed:
            return ""  # end of input
        # serve() between commands blocks until the next line: jump the clock to it
        t, line = self.timed.pop(0)
        self.bus.t = max(self.bus.t, t)
        return line


def plan(a, b, v=100.0, acc=300.0, dt=DT, extra_rest=0):
    """Synchronised trapezoid from a to b, unrounded floats, inside v and acc."""
    d = max(abs(b[j] - a[j]) for j in ARM)
    v = min(v, math.sqrt(d * acc)) if d else v
    ta = v / acc
    T = (d / v + ta) if d else 0.0
    n = max(1, math.ceil(T / dt))
    T = n * dt
    # re-fit v for the rounded-up duration: d = v*(T - v/acc) -> v^2/acc - vT + d = 0
    v = (T - math.sqrt(max(0.0, T * T - 4 * d / acc))) * acc / 2 if d else 0.0
    ta = v / acc if d else 0.0
    out = []
    for k in range(n + 1 + extra_rest):
        t = min(k * dt, T)
        if t < ta:
            s = 0.5 * acc * t * t
        elif t < T - ta:
            s = 0.5 * acc * ta * ta + v * (t - ta)
        else:
            s = d - 0.5 * acc * (T - t) ** 2
        f = s / d if d else 0.0
        out.append({j: a[j] + (b[j] - a[j]) * f for j in ARM})
    return out


def pts(qs, g=None):
    return [{"q": q} if g is None else {"q": q, "g": g} for q in qs]


class Rig:
    def __init__(self, profile=PROFILE, bus=None):
        self.bus = bus or GripBus(REST, gripper=2058)
        self.profile = profile
        self.g, rng = srv.check_grasp(profile)
        mj, ranges = mp.check_profile(profile, CAL)
        tick = lambda dt: self.bus.tick(dt)  # late-bound, so a test can replace bus.tick
        self.arm = mp.Arm(self.bus, profile, mj, ranges, clock=lambda: self.bus.t, sleep=tick)
        self.grip = srv.Gripper(self.bus, profile, self.g["gripper_torque_limit_raw"], rng, clock=lambda: self.bus.t,
                                sleep=tick, speed=self.g.get("gripper_speed_raw"))
        self.io = SimIO(self.bus)
        cfg = sm.check_streaming(profile)
        self.motion = sm.Motion(self.arm, self.grip, cfg, self.g, self.io) if cfg and cfg["approved"] else None
        self.logdir = tempfile.mkdtemp(prefix="stream_test_")
        atexit.register(shutil.rmtree, self.logdir, True)

    def serve(self, reader):
        out = io.StringIO()
        bus = self.bus
        with mock.patch.object(sm, "ROOT", Path(self.logdir)), \
                mock.patch.object(srv, "OUT", out), mock.patch.object(srv, "read_status", lambda b, j, r: bus.read(j, r)), \
                mock.patch.object(mp, "read_status", lambda b, j, r: bus.read(j, r)), mock.patch("builtins.print"):
            srv.serve(self.arm, self.grip, self.g, stream=reader, motion=self.motion)
        return [json.loads(l) for l in out.getvalue().splitlines()]

    def run(self, cmds, stop_after=None):
        from test_arm_server import FakeReader
        lines = [json.dumps(dict(c, id=i + 1)) + "\n" for i, c in enumerate(cmds)]
        return self.serve(FakeReader(lines, stop_after))

    def goal_series(self, j):
        return [v for reg, jj, v in self.bus.writes if reg == "Goal_Position" and jj == j]


def traj(points, **kw):
    return dict({"cmd": "traj", "dt": DT, "points": points}, **kw)


class LimiterTests(unittest.TestCase):
    def test_bounds_hold_for_any_targets(self):
        rnd = random.Random(1)
        v_max, a_max = 100.0, 300.0
        for dt in (0.02, 1 / 30):
            x, v = 2000.0, 0.0
            for k in range(3000):
                if k % 7 == 0:
                    target = rnd.uniform(1000, 3000)  # wild jumps, like a broken policy
                x2, v2 = sm.limit_step(x, v, target, 0.0, v_max, a_max, dt)
                self.assertLessEqual(abs(v2), v_max + 1e-9)
                self.assertLessEqual(abs(v2 - v), a_max * dt + 1e-9)
                self.assertAlmostEqual(x2 - x, v2 * dt)
                x, v = x2, v2

    def test_reaches_a_fixed_target_without_real_overshoot(self):
        for dist in (1, 7, 50, 400):
            x, v, worst = 2000.0, 0.0, 0.0
            for _ in range(800):
                x, v = sm.limit_step(x, v, 2000.0 + dist, 0.0, 100.0, 300.0, DT)
                worst = max(worst, x - (2000 + dist))
            self.assertAlmostEqual(x, 2000 + dist, places=3)
            self.assertLess(worst, 0.5, dist)

    def test_follows_a_valid_trajectory_exactly(self):
        path = plan(REST, HOVER)
        x = {j: float(REST[j]) for j in ARM}
        v = {j: 0.0 for j in ARM}
        for k, q in enumerate(path):
            for j in ARM:
                ff = (q[j] - path[k - 1][j]) / DT if k else 0.0
                x[j], v[j] = sm.limit_step(x[j], v[j], q[j], ff, 100.0, 300.0, DT)
                self.assertAlmostEqual(x[j], q[j], places=6)


class ConfigTests(unittest.TestCase):
    def test_live_profile_streaming_phase1(self):
        # 2026-11-25: operator approved phase 1 with acceleration 100 ('approve accel 100, go step 3').
        live = json.loads((Path(__file__).resolve().parents[1] / "configs/motion.json").read_text())
        s = sm.check_streaming(live)
        self.assertIs(s["approved"], True)
        self.assertEqual(s["max_accel_raw_per_s2"], 100)
        # 2026-11-25 step 5a: 150 approved and tried in the air (servo topped out ~117); back to the step-4 value.
        self.assertEqual(s["max_speed_raw_per_s"], 100)
        self.assertGreaterEqual(live["multi_joint"]["servo_speed_raw"], 1.2 * s["max_speed_raw_per_s"])
        # 2026-11-26: operator approved teleop stage 1 ('yes'): fast live streams 300 / 600, servo 360 / register 6;
        # lowered to 200 ('approve') after the lift-up tracking stop at 300.
        f = s["fast"]
        self.assertEqual((f["approved"], f["max_speed_raw_per_s"], f["max_accel_raw_per_s2"], f["servo_speed_raw"],
                          f["acceleration_raw"]), (True, 200, 600, 360, 6))

    def test_bad_values_are_refused(self):
        bad = [("rates_hz", [100]), ("max_speed_raw_per_s", 140), ("max_accel_raw_per_s2", 0),
               ("track_base_raw", 500), ("track_per_speed_s", 2), ("watchdog_ms", 1000),
               ("tick_miss_stop", 0), ("approved", "yes"), ("track_limit_overrides_raw", {"elbow_flex": 300})]
        for key, value in bad:
            with self.assertRaises(ValueError, msg=key):
                sm.check_streaming(dict(PROFILE, streaming=dict(STREAMING, **{key: value})))

    def test_unapproved_streaming_refuses_and_nothing_moves(self):
        rig = Rig(dict(PROFILE, streaming=dict(STREAMING, approved=False)))
        self.assertIsNone(rig.motion)
        replies = rig.run([{"cmd": "enable"}, traj(pts(plan(REST, HOVER)))])
        self.assertFalse(replies[1]["ok"])
        self.assertIn("not approved", replies[1]["error"])
        self.assertTrue(all(v == REST[j] for j in ARM for v in rig.goal_series(j)))

    def test_traj_before_enable_is_refused(self):
        rig = Rig()
        replies = rig.run([traj(pts(plan(REST, HOVER)))])
        self.assertTrue(replies[0].get("stop"))
        self.assertTrue(all(rig.bus.reg[j]["Torque_Enable"] == 0 for j in ARM))


class TrajectoryTests(unittest.TestCase):
    def test_plays_a_trajectory_smoothly(self):
        rig = Rig()
        path = plan(REST, HOVER)
        replies = rig.run([{"cmd": "enable"}, traj(pts(path), label="t1", log_dir=rig.logdir)])
        self.assertTrue(all(r["ok"] for r in replies), replies)
        r = replies[1]
        self.assertEqual(r["summary"]["reason"], "done")
        self.assertLessEqual(max(abs(r["pos"][j] - HOVER[j]) for j in ARM), 10)
        self.assertEqual(rig.arm.goal, {j: round(HOVER[j]) for j in ARM})
        for j in ARM:  # never more than v_max * dt per tick (plus rounding)
            s = rig.goal_series(j)
            self.assertLessEqual(max(abs(b - a) for a, b in zip(s, s[1:])), 100 * DT + 1, j)
        self.assertLess(r["summary"]["duration_s"], len(path) * DT + 0.2)
        log = json.loads(Path(r["summary"]["log"]).read_text())
        self.assertGreaterEqual(len(log["rows"]), len(path))
        self.assertEqual(log["summary"]["reason"], "done")

    def test_ordinary_move_after_a_trajectory(self):
        rig = Rig()
        nxt = dict(HOVER, shoulder_pan=HOVER["shoulder_pan"] - 20)
        replies = rig.run([{"cmd": "enable"}, traj(pts(plan(REST, HOVER))), {"cmd": "move", "goal": nxt},
                           {"cmd": "release"}])
        self.assertTrue(all(r["ok"] for r in replies), replies)
        self.assertLessEqual(max(abs(replies[2]["pos"][j] - nxt[j]) for j in ARM), 10)

    def test_refusals_move_nothing(self):
        far = dict(REST, shoulder_pan=REST["shoulder_pan"] + 50)
        rounded = [{j: round(q[j]) for j in ARM} for q in plan(REST, HOVER)]
        slow = plan(REST, dict(REST, shoulder_lift=REST["shoulder_lift"] + 60), v=15)
        cases = {
            "speed": traj(pts([REST, far])),
            "acceleration": traj(pts(rounded)),
            "outside reviewed range": traj(pts(plan(REST, dict(REST, shoulder_lift=900)))),
            "max_points": traj(pts([REST] * 3001)),
            "approved rates": dict(traj(pts(plan(REST, HOVER))), dt=0.01),
            "first point": traj(pts(plan(far, HOVER))),
            "needs slow_from": traj(pts(slow), contact={"joints": ["shoulder_lift"]}),
            "slow (contact-checked) segment": traj([{"q": q, "g": 2058 + 2 * k} for k, q in enumerate(slow)],
                                                   slow_from=1, contact={"joints": ["shoulder_lift"]}),
            "exceeds 20": traj(pts(plan(REST, HOVER)), slow_from=1),
        }
        for why, cmd in cases.items():
            rig = Rig()
            replies = rig.run([{"cmd": "enable"}, cmd])
            self.assertFalse(replies[1]["ok"], why)
            self.assertIn(why, replies[1]["error"], why)
            self.assertTrue(all(v == REST[j] for j in ARM for v in rig.goal_series(j)), why)

    def test_any_line_stops_it(self):
        rig = Rig()
        replies = rig.run([{"cmd": "enable"}, traj(pts(plan(REST, HOVER)))], stop_after=40)
        self.assertTrue(replies[1].get("stop"), replies[1])
        pan = replies[1]["pos"]["shoulder_pan"]
        self.assertTrue(REST["shoulder_pan"] < pan < HOVER["shoulder_pan"])
        self.assertEqual(rig.bus.reg["shoulder_pan"]["Goal_Position"], pan)  # frozen where it was

    def test_tracking_stop(self):
        rig = Rig(bus=GripBus(REST, stuck=("elbow_flex", 0.5)))
        replies = rig.run([{"cmd": "enable"}, traj(pts(plan(REST, HOVER)))])
        self.assertTrue(replies[1].get("stop"), replies[1])
        self.assertIn("elbow_flex", replies[1]["reason"])

    def test_motor_alarm_stops(self):
        rig = Rig()
        orig = rig.bus.tick
        def tick(dt):
            orig(dt)
            if rig.bus.t > 1.0:
                rig.io.status["wrist_flex"] = 0x20
        rig.bus.tick = tick
        replies = rig.run([{"cmd": "enable"}, traj(pts(plan(REST, HOVER)))])
        self.assertTrue(replies[1].get("stop"), replies[1])
        self.assertIn("wrist_flex", replies[1]["reason"])

    def test_late_ticks_stop(self):
        rig = Rig()
        orig = rig.bus.tick
        def tick(dt):
            orig(dt)
            if rig.bus.t > 1.0:
                rig.io.slow = 0.05  # the bus suddenly takes 50 ms per read
        rig.bus.tick = tick
        replies = rig.run([{"cmd": "enable"}, traj(pts(plan(REST, HOVER)))])
        self.assertTrue(replies[1].get("stop"), replies[1])
        self.assertIn("late", replies[1]["reason"])

    def test_contact_in_slow_segment(self):
        rig = Rig()
        low = dict(REST, shoulder_lift=REST["shoulder_lift"] + 120)
        orig = rig.bus.tick
        def tick(dt):
            orig(dt)
            r = rig.bus.reg["shoulder_lift"]
            r["Present_Position"] = min(r["Present_Position"], REST["shoulder_lift"] + 50)  # the table
        rig.bus.tick = tick
        path = plan(REST, low, v=20, acc=100)
        replies = rig.run([{"cmd": "enable"}, traj(pts(path), slow_from=1, contact={"joints": ["shoulder_lift"]}),
                           {"cmd": "release"}])
        self.assertTrue(replies[1].get("contact"), replies[1])
        self.assertTrue(replies[2]["ok"])

    def test_slow_segment_without_contact_completes(self):
        rig = Rig()
        mid = dict(REST, shoulder_lift=REST["shoulder_lift"] + 200)
        fast = plan(REST, mid)
        low = dict(mid, shoulder_lift=mid["shoulder_lift"] + 40)
        slow = plan(mid, low, v=20, acc=300)[1:]
        replies = rig.run([{"cmd": "enable"}, traj(pts(fast + slow), slow_from=len(fast),
                                                   contact={"joints": ["shoulder_lift", "elbow_flex"]})])
        self.assertTrue(replies[1]["ok"], replies[1])
        s = rig.goal_series("shoulder_lift")
        tail = s[-len(slow):]
        self.assertLessEqual(max(abs(b - a) for a, b in zip(tail, tail[1:])), 20 * DT + 1)

    def test_gripper_moves_with_the_trajectory(self):
        rig = Rig()
        path = plan(REST, HOVER)
        replies = rig.run([{"cmd": "enable"}, traj(pts(path, g=2400))])
        self.assertTrue(replies[1]["ok"], replies[1])
        self.assertEqual(replies[1]["gripper"]["goal"], 2400)
        s = rig.goal_series("gripper")
        self.assertLessEqual(max(abs(b - a) for a, b in zip(s, s[1:])), 100 * DT + 1)

    def test_arm_only_trajectories_run_and_contact_segments_are_refused(self):
        # 2026-11-25 right-arm air test: traj failed with TypeError because the slow-speed limit read the
        # (absent) grasp section even for a trajectory without a slow segment.
        rig = Rig()
        rig.motion.grasp = None
        q = plan(REST, HOVER)
        n = len(q)
        replies = rig.run([{"cmd": "enable"}, traj(pts(q)),
                           traj(pts(plan(HOVER, REST)), slow_from=n // 2, contact={"joints": ["shoulder_lift"]})])
        self.assertTrue(replies[1]["ok"], replies[1])
        self.assertFalse(replies[2]["ok"])
        self.assertIn("grasp section", replies[2]["error"])

    def test_recording_has_every_tick_with_all_six_joints(self):
        path = str(Path(rig_dir := tempfile.mkdtemp(prefix="rec_")) / "arm_state.json")
        atexit.register(shutil.rmtree, rig_dir, True)
        rig = Rig()
        q = plan(REST, HOVER)
        replies = rig.run([{"cmd": "record_start", "path": path}, {"cmd": "enable"}, traj(pts(q, g=2400)),
                           {"cmd": "record_stop"}])
        self.assertTrue(all(r["ok"] for r in replies), replies)
        rows = json.loads(Path(path).read_text())["rows"]
        ticks = [r for r in rows if r[1] == "traj"]
        self.assertGreaterEqual(len(ticks), len(q))
        self.assertTrue(all(None not in r[2] for r in ticks))          # positions of all six joints
        self.assertEqual(ticks[-1][3][:5], [round(HOVER[j]) for j in ARM])
        self.assertEqual(ticks[-1][3][5], 2400)                        # gripper goal written by the trajectory
        dts = [b[0] - a[0] for a, b in zip(ticks, ticks[1:])]
        self.assertAlmostEqual(sorted(dts)[len(dts) // 2], DT, places=3)


class RangeEdgeTests(unittest.TestCase):
    """2026-12-17 21:14: the right arm's way home ended 1 count inside the shoulder_lift range. A settle correction had
    left the goal 31 counts ahead of the arm, the limiter passed the end by 4 counts, and the hu stopped."""
    FAST = dict(PROFILE, multi_joint=dict(PROFILE["multi_joint"], servo_speed_raw=300),
                streaming=dict(STREAMING, max_speed_raw_per_s=200, max_accel_raw_per_s2=600))

    def home(self, ahead):
        j = "shoulder_lift"
        way = 1 if REST[j] > HOVER[j] else -1
        start = dict(REST, **{j: REST[j] - way * 600})      # the lift alone, at full speed most of the way
        rig = Rig(profile=self.FAST, bus=GripBus(start, gripper=2058))
        rig.run([{"cmd": "enable"}])
        lo, hi = rig.arm.ranges[j]
        rig.arm.ranges[j] = (REST[j] - 1, hi) if way < 0 else (lo, REST[j] + 1)
        rig.arm.goal = dict(rig.arm.goal, **{j: start[j] + way * ahead})
        return rig, rig.run([traj(pts(plan(start, REST, v=200, acc=600)), log_dir=rig.logdir, settle=True)])[0]

    def test_the_goal_is_held_at_the_range_end_and_the_arm_gets_home(self):
        held = 0
        for ahead in (0, 10, 18, 31, 60):
            rig, r = self.home(ahead)
            self.assertTrue(r["ok"], (ahead, r))
            lo, hi = rig.arm.ranges["shoulder_lift"]
            self.assertTrue(all(lo <= g <= hi for g in rig.goal_series("shoulder_lift")), ahead)
            self.assertLessEqual(abs(r["pos"]["shoulder_lift"] - REST["shoulder_lift"]), 10)
            held += bool(r["summary"].get("clamped"))
        self.assertGreater(held, 0)                # the case really happened

    def test_a_goal_far_outside_still_stops(self):
        rig = Rig()
        rig.run([{"cmd": "enable"}])
        core = sm.Core(rig.motion, DT, rig.arm.goal)
        lo, hi = rig.arm.ranges["shoulder_lift"]
        core.x["shoulder_lift"] = lo - 40.0
        n = len(rig.bus.writes)
        with self.assertRaisesRegex(mp.Stop, "outside reviewed range"):
            core.step(rig.arm.goal)
        self.assertEqual(len(rig.bus.writes), n)


class StreamTests(unittest.TestCase):
    def stream_lines(self, targets, t0=0.0, dt=1 / 30, end=True, g=None):
        out = [(t0, json.dumps({"id": 2, "cmd": "stream_start", "dt": dt, "gripper": g is not None}) + "\n")]
        for k, q in enumerate(targets):
            line = {"q": q} if g is None else {"q": q, "g": g}
            out.append((t0 + 0.01 + k * dt, json.dumps(line) + "\n"))
        if end:
            out.append((t0 + 0.01 + len(targets) * dt, json.dumps({"cmd": "stream_end"}) + "\n"))
        return out

    def start(self, rig, timed, after=()):
        enable = [(0.0, json.dumps({"id": 1, "cmd": "enable"}) + "\n")]
        tail = [(t, json.dumps(dict(c, id=10 + i)) + "\n") for i, (t, c) in enumerate(after)]
        return rig.serve(TimedReader(rig.bus, enable + timed + tail))

    def final(self, replies, mid=2):
        return [r for r in replies if r.get("id") == mid][-1]

    def test_follows_targets_and_ends_at_rest(self):
        rig = Rig()
        targets = [{j: q[j] for j in ARM} for q in plan(REST, HOVER, dt=1 / 30)]
        replies = self.start(rig, self.stream_lines(targets, t0=0.5))
        start = [r for r in replies if r.get("id") == 2][0]
        self.assertEqual(start["stream"], "started")
        states = [r for r in replies if "state" in r]
        self.assertGreater(len(states), len(targets))
        fin = self.final(replies)
        self.assertTrue(fin["ok"], fin)
        self.assertEqual(fin["summary"]["reason"], "end")
        self.assertLessEqual(max(abs(fin["pos"][j] - HOVER[j]) for j in ARM), 12)

    def test_watchdog_stops_smoothly(self):
        rig = Rig()
        targets = [{j: q[j] for j in ARM} for q in plan(REST, HOVER, dt=1 / 30)][:60]  # client dies mid-move
        replies = self.start(rig, self.stream_lines(targets, t0=0.5, end=False))
        fin = self.final(replies)
        self.assertTrue(fin["ok"], fin)
        self.assertEqual(fin["summary"]["reason"], "watchdog")
        for j in ARM:
            s = rig.goal_series(j)
            steps = [b - a for a, b in zip(s, s[1:])]
            self.assertLessEqual(max(abs(x) for x in steps), 100 / 30 + 1)
            self.assertLessEqual(max(abs(b - a) for a, b in zip(steps, steps[1:])), 300 / 900 + 2)

    def test_a_jump_target_becomes_a_bounded_move(self):
        rig = Rig()
        jump = dict(REST, shoulder_pan=REST["shoulder_pan"] + 300)
        replies = self.start(rig, self.stream_lines([jump] * 120, t0=0.5))
        fin = self.final(replies)
        self.assertTrue(fin["ok"], fin)
        s = rig.goal_series("shoulder_pan")
        self.assertLessEqual(max(abs(b - a) for a, b in zip(s, s[1:])), 100 / 30 + 1)
        self.assertLessEqual(abs(fin["pos"]["shoulder_pan"] - jump["shoulder_pan"]), 10)

    def test_any_other_line_is_an_immediate_stop(self):
        for bad in ({"cmd": "stop"}, {"cmd": "move", "goal": REST}, "not json"):
            rig = Rig()
            timed = self.stream_lines([{j: q[j] for j in ARM} for q in plan(REST, HOVER, dt=1 / 30)], t0=0.5, end=False)
            line = bad if isinstance(bad, str) else json.dumps(bad)
            timed.insert(30, (timed[29][0] + 0.001, line + "\n"))
            replies = self.start(rig, timed[:31])
            fin = self.final(replies)
            self.assertTrue(fin.get("stop"), (bad, fin))
            j = "shoulder_pan"
            self.assertEqual(rig.bus.reg[j]["Goal_Position"], fin["pos"][j])

    def test_out_of_range_target_stops(self):
        rig = Rig()
        replies = self.start(rig, self.stream_lines([dict(REST, shoulder_lift=900)], t0=0.5))
        fin = self.final(replies)
        self.assertTrue(fin.get("stop"), fin)
        self.assertIn("outside reviewed range", fin["reason"])

    def test_input_closed_stops(self):
        rig = Rig()
        targets = [{j: q[j] for j in ARM} for q in plan(REST, HOVER, dt=1 / 30)][:20]
        timed = self.stream_lines(targets, t0=0.5, end=False)
        reader = TimedReader(rig.bus, [(0.0, json.dumps({"id": 1, "cmd": "enable"}) + "\n")] + timed,
                             eof_at=timed[-1][0] + 0.03)
        fin = self.final(rig.serve(reader))
        self.assertTrue(fin.get("stop"), fin)

    def test_duration_limit(self):
        rig = Rig(dict(PROFILE, streaming=dict(STREAMING, max_duration_s=2)))
        replies = self.start(rig, self.stream_lines([REST] * 200, t0=0.5, end=False))
        fin = self.final(replies)
        self.assertEqual(fin["summary"]["reason"], "timeout")

    def test_gripper_target_is_rate_limited_and_clamped(self):
        rig = Rig()
        replies = self.start(rig, self.stream_lines([REST] * 360, t0=0.5, g=5000))
        fin = self.final(replies)
        self.assertTrue(fin["ok"], fin)
        s = rig.goal_series("gripper")
        self.assertEqual(max(s), 2998)
        self.assertLessEqual(max(abs(b - a) for a, b in zip(s, s[1:])), 100 / 30 + 1)


FAST = {"approved": True, "max_speed_raw_per_s": 300, "max_accel_raw_per_s2": 600, "servo_speed_raw": 360,
        "acceleration_raw": 6}
FAST_PROFILE = dict(PROFILE, streaming=dict(STREAMING, fast=FAST))


class FastBus(GripBus):
    """Joints follow up to 15 counts per tick (a servo with the fast ceiling)."""
    def tick(self, dt):
        for _ in range(3):
            super().tick(dt / 3)


class FastStreamTests(unittest.TestCase):
    stream_lines, start, final = StreamTests.stream_lines, StreamTests.start, StreamTests.final

    def fast_lines(self, targets, t0=0.5, end=True):
        out = self.stream_lines(targets, t0=t0, end=end)
        out[0] = (t0, json.dumps({"id": 2, "cmd": "stream_start", "dt": 1 / 30, "fast": True}) + "\n")
        return out

    def regs(self, rig, reg):
        return [(jj, v) for r, jj, v in rig.bus.writes if r == reg and jj in ARM]

    def test_bad_fast_values_are_refused(self):
        bad = [("max_speed_raw_per_s", 700), ("max_speed_raw_per_s", 50), ("servo_speed_raw", 300),
               ("acceleration_raw", 5), ("max_accel_raw_per_s2", 100), ("approved", "yes")]
        for key, value in bad:
            with self.assertRaises(ValueError, msg=key):
                sm.check_streaming(dict(PROFILE, streaming=dict(STREAMING, fast=dict(FAST, **{key: value}))))

    def test_fast_needs_approval_and_nothing_moves(self):
        for prof in (PROFILE, dict(PROFILE, streaming=dict(STREAMING, fast=dict(FAST, approved=False)))):
            rig = Rig(prof, bus=FastBus(REST, gripper=2058))
            fin = self.final(self.start(rig, self.fast_lines([HOVER] * 30)))
            self.assertFalse(fin["ok"])
            self.assertIn("fast streaming is not approved", fin["error"])
            self.assertTrue(all(v == REST[j] for j in ARM for v in rig.goal_series(j)))
            self.assertFalse(any(v == 360 for _, v in self.regs(rig, "Goal_Speed")))

    def test_fast_stream_uses_fast_limits_and_restores_the_servo_settings(self):
        rig = Rig(FAST_PROFILE, bus=FastBus(REST, gripper=2058))
        jump = dict(REST, shoulder_pan=REST["shoulder_pan"] + 400)
        replies = self.start(rig, self.fast_lines([jump] * 90))
        start = [r for r in replies if r.get("id") == 2][0]
        self.assertEqual((start["v_max"], start["a_max"]), (300, 600))
        fin = self.final(replies)
        self.assertTrue(fin["ok"], fin)
        s = rig.goal_series("shoulder_pan")
        steps = [b - a for a, b in zip(s, s[1:])]
        self.assertLessEqual(max(abs(x) for x in steps), 300 / 30 + 1)
        self.assertGreater(max(abs(x) for x in steps), 100 / 30 + 2)        # faster than ordinary streams
        self.assertLessEqual(max(abs(b - a) for a, b in zip(steps, steps[1:])), 600 / 900 + 2)
        self.assertLessEqual(abs(fin["pos"]["shoulder_pan"] - jump["shoulder_pan"]), 10)
        for reg, fast, normal in (("Goal_Speed", 360, 150), ("Acceleration", 6, PROFILE["acceleration_raw"])):
            vals = self.regs(rig, reg)
            self.assertIn(fast, [v for _, v in vals])
            for j in ARM:
                self.assertEqual(rig.bus.reg[j][reg], normal, (reg, j))

    def test_a_stop_brakes_with_the_fast_settings_before_restoring(self):
        rig = Rig(FAST_PROFILE, bus=FastBus(REST, gripper=2058))
        far = dict(REST, shoulder_pan=REST["shoulder_pan"] + 600)
        timed = self.fast_lines([far] * 30, end=False)
        timed.append((timed[-1][0] + 0.001, json.dumps({"cmd": "stop"}) + "\n"))
        fin = self.final(self.start(rig, timed))
        self.assertTrue(fin.get("stop"), fin)
        w = rig.bus.writes
        first_fast = next(k for k, x in enumerate(w) if x[0] == "Acceleration" and x[2] == 6)
        restore = next(k for k, x in enumerate(w) if k > first_fast and x[0] == "Goal_Speed" and x[2] == 150)
        # the hold goal (freeze) is written right before the restore, while Acceleration is still the fast value
        self.assertEqual([(r, j) for r, j, _ in w[restore - 5:restore]], [("Goal_Position", j) for j in ARM])
        last_fast = max(k for k, x in enumerate(w[:restore]) if x[0] == "Acceleration")
        self.assertEqual(w[last_fast][2], 6)       # no ordinary Acceleration write before the hold goal
        self.assertEqual(rig.bus.reg["shoulder_pan"]["Acceleration"], PROFILE["acceleration_raw"])

    def test_fast_stream_returns_only_once_the_arm_has_settled(self):
        class LaggingBus(FastBus):
            """Each joint reaches its goal 0.4 s late: still well behind when the limiter stops."""
            def tick(self, dt):
                self.t += dt
                self.hist = getattr(self, "hist", []) + [(self.t, {j: self.reg[j]["Goal_Position"] for j in ARM})]
                old = [g for t, g in self.hist if t <= self.t - 0.4]
                if old:
                    for j in ARM:
                        if self.reg[j]["Torque_Enable"]:
                            self.reg[j]["Present_Position"] = old[-1][j]
        rig = Rig(FAST_PROFILE, bus=LaggingBus(REST, gripper=2058))
        jump = dict(REST, shoulder_pan=REST["shoulder_pan"] + 300)
        fin = self.final(self.start(rig, self.fast_lines([jump] * 40)))
        self.assertTrue(fin["ok"], fin)
        self.assertTrue(fin["settled"])
        self.assertLessEqual(abs(fin["pos"]["shoulder_pan"] - rig.arm.goal["shoulder_pan"]), sm.SETTLE_TOL_RAW)
        self.assertEqual(rig.bus.reg["shoulder_pan"]["Acceleration"], PROFILE["acceleration_raw"])

    def test_trajectories_never_use_the_fast_limits(self):
        rig = Rig(FAST_PROFILE, bus=FastBus(REST, gripper=2058))
        fast_path = plan(REST, HOVER, v=250, acc=500)
        replies = rig.run([{"cmd": "enable"}, traj(pts(fast_path))])
        self.assertFalse(replies[1]["ok"])
        self.assertTrue(all(v == REST[j] for j in ARM for v in rig.goal_series(j)))


if __name__ == "__main__":
    unittest.main()
