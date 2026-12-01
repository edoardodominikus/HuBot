"""Offline tests for session servo P gains (scripts/servo_gains.py). No hardware."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import servo_gains as sg

MOTORS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]


class FakeBus:
    def __init__(self, p=16, torque=0, ignore_writes=(), fail_on=()):
        self.reg = {m: {"P_Coefficient": p, "Torque_Enable": torque} for m in MOTORS}
        self.ignore_writes, self.fail_on, self.writes = set(ignore_writes), set(fail_on), []


def read(bus, name, reg):
    return bus.reg[name][reg]


def write(bus, name, reg, value):
    if name in bus.fail_on:
        raise RuntimeError("bus error")
    bus.writes.append((name, reg, value))
    if name not in bus.ignore_writes:
        bus.reg[name][reg] = value


ARM24 = {m: 24 for m in MOTORS[:5]}


class GainTests(unittest.TestCase):
    def test_not_approved_or_missing_means_no_change(self):
        self.assertIsNone(sg.check_gains({}, MOTORS))
        self.assertIsNone(sg.check_gains({"servo_gains": {"approved": False, "p_coefficient_raw": ARM24}}, MOTORS))

    def test_bad_values_are_refused(self):
        for p in ({"shoulder_pan": 40}, {"shoulder_pan": 4}, {"shoulder_pan": 20.5}, {"nose": 20}, {}):
            with self.assertRaises(ValueError, msg=p):
                sg.check_gains({"servo_gains": {"approved": True, "p_coefficient_raw": p}}, MOTORS)

    def test_apply_then_restore(self):
        bus = FakeBus()
        orig = sg.apply_gains(bus, ARM24, read, write)
        self.assertEqual(orig, {m: 16 for m in ARM24})
        self.assertTrue(all(bus.reg[m]["P_Coefficient"] == 24 for m in ARM24))
        self.assertEqual(bus.reg["gripper"]["P_Coefficient"], 16)          # not listed: untouched
        self.assertEqual(sg.restore_gains(bus, orig, read, write), [])
        self.assertTrue(all(bus.reg[m]["P_Coefficient"] == 16 for m in MOTORS))

    def test_refuses_with_torque_on_and_writes_nothing(self):
        bus = FakeBus(torque=1)
        with self.assertRaisesRegex(RuntimeError, "torque is on"):
            sg.apply_gains(bus, ARM24, read, write)
        self.assertEqual(bus.writes, [])

    def test_failed_read_back_rolls_back_what_was_changed(self):
        bus = FakeBus(ignore_writes={"elbow_flex"})     # a servo that does not take the value
        with self.assertRaisesRegex(RuntimeError, "elbow_flex P reads 16"):
            sg.apply_gains(bus, ARM24, read, write)
        self.assertTrue(all(bus.reg[m]["P_Coefficient"] == 16 for m in MOTORS))

    def test_restore_reports_problems_but_tries_every_motor(self):
        bus = FakeBus()
        orig = sg.apply_gains(bus, ARM24, read, write)
        bus.fail_on = {"shoulder_lift"}
        problems = sg.restore_gains(bus, orig, read, write)
        self.assertEqual(len(problems), 1)
        self.assertIn("shoulder_lift", problems[0])
        self.assertEqual(bus.reg["wrist_roll"]["P_Coefficient"], 16)


if __name__ == "__main__":
    unittest.main()
