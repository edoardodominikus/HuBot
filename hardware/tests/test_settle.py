"""Offline tests for settle-and-correct. No hardware."""
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import manual_joint_control as manual

PROFILE = {"tracking_tolerance_raw": 10, "settle_timeout_seconds": 5.0}


class SimJoint:
    """Moves 5 counts per 0.1 s tick and comes to rest at goal + sag (gravity pulls toward higher counts),
    like wrist_flex: return target 2346 rested at 2360."""
    def __init__(self, pos, sag, jammed=False, start_delay=0.0):
        self.pos, self.goal, self.sag, self.jammed, self.t = pos, pos, sag, jammed, 0.0
        self.start_delay, self.moving_since = start_delay, 0.0
        self.writes = []
    def write(self, reg, joint, value, normalize=False):
        assert reg == "Goal_Position"
        self.goal = value
        self.moving_since = self.t
        self.writes.append(value)
    def tick(self, dt):
        self.t += dt
        if self.jammed:
            return
        if self.t - self.moving_since < self.start_delay:
            self.pos += 1 if self.goal > self.pos else -1 if self.goal < self.pos else 0  # creeping start
            return
        rest = self.goal + self.sag
        step = max(-5, min(5, rest - self.pos))
        self.pos += step


def run(sim, target, lo=0, hi=4095, profile=PROFILE):
    sim.write("Goal_Position", "j", target)
    sim.writes.clear()
    with mock.patch.object(manual, "read_status", lambda bus, j, reg: sim.pos), \
         mock.patch("builtins.print"):
        return manual.settle(sim, "j", target, lo, hi, profile, clock=lambda: sim.t, sleep=sim.tick)


class SettleTests(unittest.TestCase):
    def test_reaches_without_correction_when_no_sag(self):
        sim = SimJoint(2346, sag=0)
        self.assertLessEqual(abs(run(sim, 2396) - 2396), 10)
        self.assertEqual(sim.writes, [])

    def test_gravity_sag_is_corrected(self):
        sim = SimJoint(2394, sag=14)          # the wrist_flex return case
        final = run(sim, 2346)
        self.assertLessEqual(abs(final - 2346), 10)
        self.assertEqual(len(sim.writes), 1)
        self.assertLessEqual(abs(sim.writes[0] - 2346), 40)

    def test_large_sag_is_bounded_and_times_out(self):
        sim = SimJoint(2394, sag=80)
        with self.assertRaises(RuntimeError):
            run(sim, 2346)
        self.assertLessEqual(len(sim.writes), 3)
        self.assertTrue(all(abs(w - 2346) <= 40 for w in sim.writes))

    def test_jammed_joint_times_out_with_bounded_goals(self):
        sim = SimJoint(2300, sag=0, jammed=True)
        with self.assertRaises(RuntimeError):
            run(sim, 2350)
        self.assertLessEqual(len(sim.writes), 3)
        self.assertTrue(all(abs(w - 2350) <= 40 for w in sim.writes))

    def test_slow_start_does_not_trigger_correction(self):
        sim = SimJoint(2832, sag=0, start_delay=1.0)   # the elbow_flex case: ~1 s creeping start
        final = run(sim, 2782)
        self.assertLessEqual(abs(final - 2782), 10)
        self.assertEqual(sim.writes, [])

    def test_goal_never_leaves_range(self):
        sim = SimJoint(1650, sag=30)
        try:
            run(sim, 1600, lo=1583, hi=3130)
        except RuntimeError:
            pass
        self.assertTrue(all(1583 <= w <= 3130 for w in sim.writes))


if __name__ == "__main__":
    unittest.main()
