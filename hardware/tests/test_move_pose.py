"""Offline tests for the whole-arm controller. No hardware."""
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import move_pose as mp

ARM = mp.ARM
PROFILE = {"approved": True, "joint_tests_passed": True, "speed_raw": 50, "acceleration_raw": 1,
           "tracking_tolerance_raw": 10, "settle_timeout_seconds": 5.0,
           "validated_ranges_raw": {"shoulder_pan": [814, 3379], "shoulder_lift": [1015, 3198],
                                    "elbow_flex": [701, 2841], "wrist_flex": [1583, 3130], "wrist_roll": [2150, 4000]},
           "multi_joint": {"approved": True, "max_speed_raw_per_s": 23, "torque_limit_raw": 300,
                           "track_limit_raw": 60, "max_move_raw": 800,
                           "track_limit_overrides_raw": {"elbow_flex": 90}}}
CAL = {j: {"range_min": 0, "range_max": 4095} for j in ARM}
REST = {"shoulder_pan": 2176, "shoulder_lift": 1039, "elbow_flex": 2833, "wrist_flex": 2364, "wrist_roll": 2980}
HOVER = {"shoulder_pan": 2864, "shoulder_lift": 1654, "elbow_flex": 2282, "wrist_flex": 3070, "wrist_roll": 2980}


class SimBus:
    """Joints with torque move up to 5 counts per 0.1 s toward goal and rest at goal + sag."""
    def __init__(self, pos, sag=None, stuck=None):
        self.t = 0.0
        self.reg = {j: {"Present_Position": pos[j], "Goal_Position": pos[j], "Torque_Enable": 0, "Operating_Mode": 0,
                        "Torque_Limit": 1000, "Acceleration": 0, "Goal_Speed": 0} for j in ARM}
        self.sag = sag or {}
        self.stuck = stuck  # (joint, time) after which the joint stops following
        self.writes = []

    def write(self, reg, j, value, normalize=False):
        self.writes.append((reg, j, value))
        self.reg[j][reg] = value
        if reg == "Goal_Position":
            self.reg[j]["Torque_Enable"] = 1

    def enable_torque(self, joints):
        for j in joints:
            self.reg[j]["Torque_Enable"] = 1

    def disable_torque(self, joints, num_retry=0):
        for j in joints:
            self.reg[j]["Torque_Enable"] = 0

    def read(self, j, reg):
        return self.reg[j][reg]

    def tick(self, dt):
        self.t += dt
        for j in ARM:
            r = self.reg[j]
            if not r["Torque_Enable"] or (self.stuck and self.stuck[0] == j and self.t >= self.stuck[1]):
                continue
            rest = r["Goal_Position"] + self.sag.get(j, 0)
            r["Present_Position"] += max(-5, min(5, rest - r["Present_Position"]))


class FakeOperator:
    def __init__(self, press_at=None):
        self.press_at, self.n, self.waits = press_at, 0, []
    def confirm(self, prompt):
        return mp.CONFIRM
    def pressed(self):
        self.n += 1
        return self.press_at is not None and self.n == self.press_at
    def wait(self, prompt, monitor=None):
        self.waits.append(prompt)
        if monitor:
            for _ in range(5):
                monitor()


def make(bus, profile=PROFILE):
    mj, ranges = mp.check_profile(profile, CAL)
    return mp.Arm(bus, profile, mj, ranges, clock=lambda: bus.t, sleep=bus.tick)


def patched(bus):
    return mock.patch.object(mp, "read_status", lambda b, j, reg: bus.read(j, reg))


class MovePoseTests(unittest.TestCase):
    def setUp(self):
        self.out = mock.patch("builtins.print")
        self.out.start()

    def tearDown(self):
        self.out.stop()

    def test_joint_resting_just_past_its_range_starts_just_inside(self):
        # 2026-12-14: the right arm's folded shoulder_lift read 831 with the calibrated (and reviewed) end at 832.
        lo = PROFILE["validated_ranges_raw"]["shoulder_lift"][0]
        bus = SimBus(dict(REST, shoulder_lift=lo - mp.START_TOLERANCE_RAW))
        arm = make(bus)
        with patched(bus):
            start = arm.enable()
        self.assertEqual(start["shoulder_lift"], lo)                        # the in-range start pose
        self.assertEqual(bus.reg["shoulder_lift"]["Goal_Position"], lo)     # held just inside, away from the stop
        self.assertEqual(start["elbow_flex"], REST["elbow_flex"])           # others hold where they are
        bus = SimBus(dict(REST, shoulder_lift=lo - mp.START_TOLERANCE_RAW - 1))
        arm = make(bus)
        with patched(bus), self.assertRaisesRegex(RuntimeError, "No torque applied"):
            arm.enable()
        self.assertFalse(any(reg == "Goal_Position" for reg, _, _ in bus.writes))

    def test_unapproved_multi_joint_is_refused(self):
        p = dict(PROFILE, multi_joint=dict(PROFILE["multi_joint"], approved=False))
        with self.assertRaisesRegex(RuntimeError, "not approved"):
            mp.check_profile(p, CAL)

    def test_peak_speed_must_stay_below_servo_speed(self):
        p = dict(PROFILE, multi_joint=dict(PROFILE["multi_joint"], max_speed_raw_per_s=40))
        with self.assertRaisesRegex(ValueError, "Peak interpolation speed"):
            mp.check_profile(p, CAL)

    def test_hover_and_return_with_gravity_sag(self):
        bus = SimBus(REST, sag={"shoulder_lift": -12, "wrist_flex": 14})
        arm = make(bus)
        with patched(bus):
            res = mp.session(arm, FakeOperator(), target=HOVER)
        self.assertEqual(res["status"], "PASS")
        for j in ARM:
            self.assertLessEqual(abs(res["reached"][-1][j] - HOVER[j]), 10)
            self.assertLessEqual(abs(res["returned"][j] - REST[j]), 10)
        self.assertTrue(all(bus.reg[j]["Torque_Enable"] == 0 for j in ARM))
        self.assertTrue(all(bus.reg[j]["Torque_Limit"] == 1000 for j in ARM))  # restored
        # no commanded goal ever left its range
        for reg, j, v in bus.writes:
            if reg == "Goal_Position":
                lo, hi = PROFILE["validated_ranges_raw"][j]
                self.assertTrue(lo <= v <= hi)

    def test_commanded_speed_never_exceeds_limit(self):
        bus = SimBus(REST)
        arm = make(bus)
        with patched(bus):
            mp.session(arm, FakeOperator(), target=HOVER)
        last = dict(REST)
        for reg, j, v in bus.writes:
            if reg == "Goal_Position":
                self.assertLessEqual(abs(v - last[j]), 50 * mp.TICK + 1, f"{j} jumped {v - last[j]}")
                last[j] = v

    def test_operator_stop_freezes_then_releases(self):
        bus = SimBus(REST)
        arm = make(bus)
        op = FakeOperator(press_at=40)
        with patched(bus):
            res = mp.session(arm, op, target=HOVER)
        self.assertEqual(res["status"], "STOPPED")
        self.assertIn("operator", res["reason"])
        self.assertTrue(any("Support it" in w for w in op.waits))
        self.assertTrue(all(bus.reg[j]["Torque_Enable"] == 0 for j in ARM))

    def test_stuck_joint_triggers_tracking_stop(self):
        bus = SimBus(REST, stuck=("elbow_flex", 3.0))
        arm = make(bus)
        with patched(bus):
            res = mp.session(arm, FakeOperator(), target=HOVER)
        self.assertEqual(res["status"], "STOPPED")
        self.assertIn("elbow_flex", res["reason"])
        self.assertTrue(all(bus.reg[j]["Torque_Enable"] == 0 for j in ARM))

    def test_start_outside_range_applies_no_torque(self):
        start = dict(REST, elbow_flex=2900)
        bus = SimBus(start)
        arm = make(bus)
        with patched(bus):
            res = mp.session(arm, FakeOperator(), target=HOVER)
        self.assertEqual(res["status"], "STOPPED")
        self.assertFalse(any(reg == "Goal_Position" for reg, _, _ in bus.writes))
        self.assertTrue(all(bus.reg[j]["Torque_Enable"] == 0 for j in ARM))

    def test_elbow_lag_under_override_does_not_stop(self):
        bus = SimBus(REST, sag={"elbow_flex": 70})   # 70 > 60 default, < 90 elbow override
        arm = make(bus)
        with patched(bus):
            with self.assertRaises(mp.Stop):         # settle can't fix 70 with 40 max correction...
                arm.enable(); arm.move(HOVER, FakeOperator())
        lags = [abs(x["pos"]["elbow_flex"] - x["goal"]["elbow_flex"]) for x in arm.samples if x["goal"]]
        self.assertTrue(max(lags) > 60)

    def test_override_bounds_are_checked(self):
        p = dict(PROFILE, multi_joint=dict(PROFILE["multi_joint"], track_limit_overrides_raw={"elbow_flex": 500}))
        with self.assertRaises(ValueError):
            mp.check_profile(p, CAL)

    def test_too_large_move_is_refused_before_motion(self):
        far = dict(HOVER, shoulder_pan=3300)
        bus = SimBus(REST)
        arm = make(bus)
        with patched(bus):
            res = mp.session(arm, FakeOperator(), target=far)
        self.assertEqual(res["status"], "STOPPED")
        self.assertIn("max_move_raw", res["reason"])
        moved = [v for reg, j, v in bus.writes if reg == "Goal_Position" and v != REST[j]]
        self.assertEqual(moved, [])

    def test_waypoints_out_and_back_in_reverse(self):
        tile = {"shoulder_pan": 2727, "shoulder_lift": 2217, "elbow_flex": 1721, "wrist_flex": 3090, "wrist_roll": 2980}
        bus = SimBus(REST, sag={"shoulder_lift": -12, "elbow_flex": 30})
        arm = make(bus)
        with patched(bus):
            res = mp.session(arm, FakeOperator(), waypoints=[HOVER, tile])
        self.assertEqual(res["status"], "PASS")
        self.assertLessEqual(max(abs(res["reached"][1][j] - tile[j]) for j in ARM), 10)
        self.assertLessEqual(max(abs(res["returned"][j] - REST[j]) for j in ARM), 10)
        # the return passed back through HOVER: some pan goal near HOVER after the tile was reached
        goals = [x["goal"] for x in arm.samples if x["goal"]]
        i_tile = next(i for i, g in enumerate(goals) if g == tile)
        self.assertTrue(any(g == HOVER for g in goals[i_tile:]))

    def test_direct_leg_over_limit_is_refused(self):
        tile = {"shoulder_pan": 2727, "shoulder_lift": 2217, "elbow_flex": 1721, "wrist_flex": 3090, "wrist_roll": 2980}
        bus = SimBus(REST)
        arm = make(bus)
        with patched(bus):
            res = mp.session(arm, FakeOperator(), waypoints=[tile])
        self.assertEqual(res["status"], "STOPPED")
        self.assertIn("max_move_raw", res["reason"])

    def test_faster_profile_needs_matching_servo_cap(self):
        fast = dict(PROFILE["multi_joint"], max_speed_raw_per_s=40)
        with self.assertRaisesRegex(ValueError, "Peak interpolation speed"):
            mp.check_profile(dict(PROFILE, multi_joint=fast), CAL)
        mp.check_profile(dict(PROFILE, multi_joint=dict(fast, servo_speed_raw=80)), CAL)
        with self.assertRaises(ValueError):
            mp.check_profile(dict(PROFILE, multi_joint=dict(fast, servo_speed_raw=500)), CAL)

    def test_servo_speed_written_from_multi_joint(self):
        bus = SimBus(REST)
        p = dict(PROFILE, multi_joint=dict(PROFILE["multi_joint"], max_speed_raw_per_s=40, servo_speed_raw=80))
        arm = make(bus, p)
        with patched(bus):
            arm.enable()
        self.assertTrue(all(bus.reg[j]["Goal_Speed"] == 80 for j in ARM))
        with patched(bus):
            arm.release()
        self.assertTrue(all(bus.reg[j]["Goal_Speed"] == 0 for j in ARM))

    def test_stay_releases_at_final_pose(self):
        bus = SimBus(REST)
        target = dict(REST, wrist_flex=REST["wrist_flex"] - 300)
        arm = make(bus)
        with patched(bus):
            res = mp.session(arm, FakeOperator(), waypoints=[target], stay=True)
        self.assertEqual(res["status"], "PASS")
        self.assertNotIn("returned", res)
        self.assertLessEqual(abs(bus.reg["wrist_flex"]["Present_Position"] - target["wrist_flex"]), 10)
        self.assertTrue(all(bus.reg[j]["Torque_Enable"] == 0 for j in ARM))

    def test_per_joint_torque_caps(self):
        bus = SimBus(REST)
        p = dict(PROFILE, multi_joint=dict(PROFILE["multi_joint"], torque_limit_overrides_raw={"shoulder_lift": 500, "elbow_flex": 450}))
        arm = make(bus, p)
        with patched(bus):
            arm.enable()
        self.assertEqual(bus.reg["shoulder_lift"]["Torque_Limit"], 500)
        self.assertEqual(bus.reg["elbow_flex"]["Torque_Limit"], 450)
        self.assertEqual(bus.reg["wrist_flex"]["Torque_Limit"], 300)
        with patched(bus):
            arm.release()
        self.assertTrue(all(bus.reg[j]["Torque_Limit"] == 1000 for j in ARM))   # originals restored
        with self.assertRaises(ValueError):
            mp.check_profile(dict(PROFILE, multi_joint=dict(PROFILE["multi_joint"], torque_limit_overrides_raw={"elbow_flex": 900})), CAL)

    def test_large_sag_settles_with_wider_correction(self):
        # 2026-11-20 stand-up lift: shoulder_lift sagged ~55 counts at full reach; a 40-count correction left it 12 short.
        target = dict(REST, shoulder_lift=REST["shoulder_lift"] + 300)
        for max_raw, n_max, expect in ((40, 3, False), (90, 4, True)):
            bus = SimBus(REST, sag={"shoulder_lift": 55, "elbow_flex": 31})
            p = dict(PROFILE, settle_correction_max_raw=max_raw, settle_corrections_max=n_max)
            arm = make(bus, p)
            with patched(bus):
                arm.enable()
                if expect:
                    pos = arm.move(target, FakeOperator())
                    self.assertLessEqual(abs(pos["shoulder_lift"] - target["shoulder_lift"]), 10)
                    final_goal = arm.samples[-1]["goal"]["shoulder_lift"]
                    self.assertLessEqual(target["shoulder_lift"] - final_goal, 90)     # correction never more than 90 past
                    self.assertGreater(target["shoulder_lift"] - final_goal, 40)       # it needed more than the old 40
                else:
                    with self.assertRaisesRegex(mp.Stop, "did not settle"):
                        arm.move(target, FakeOperator())

    def test_hold_reports_drift(self):
        bus = SimBus(REST, sag={"shoulder_lift": -8})
        arm = make(bus)
        with patched(bus):
            res = mp.session(arm, FakeOperator(), hold_seconds=3)
        self.assertEqual(res["status"], "PASS")
        self.assertEqual(res["hold_max_drift"]["shoulder_lift"], 8)


if __name__ == "__main__":
    unittest.main()
