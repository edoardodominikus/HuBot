"""Jog panel logic against simulated servos. No device nodes are opened."""
import argparse
import json
import sys
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import jog_panel as jp
from common import hardware


def make(**over):
    args = dict(simulate=True, margin=40, wrist_roll_window_deg=45, torque_limit=500, gripper_torque_limit=300,
                servo_speed=800, servo_acceleration=50, max_speed_deg=30, tracking_limit=120, watchdog=1.0,
                max_temp=55, hz=25)
    args.update(over)
    cal = jp.load_calibration(hardware())
    hw = jp.SimHardware(cal)
    start = {n: hw.read(n, "Present_Position") for n in cal}
    return jp.Controller(hw, cal, argparse.Namespace(**args), start), hw, cal


class JogPanelTests(unittest.TestCase):
    def test_targets_clamped_inside_calibration_margin(self):
        c, hw, cal = make()
        c.enable("elbow_flex")
        c.handle({"op": "target", "joint": "elbow_flex", "value": 10**6})
        self.assertEqual(c.j["elbow_flex"]["desired"], cal["elbow_flex"]["range_max"] - 40)
        c.handle({"op": "target", "joint": "elbow_flex", "value": -10**6})
        self.assertEqual(c.j["elbow_flex"]["desired"], cal["elbow_flex"]["range_min"] + 40)

    def test_wrist_roll_window_around_start(self):
        c, hw, _ = make()
        lo, hi = c.limits["wrist_roll"]
        self.assertLessEqual(hi - lo, 2 * round(45 * jp.COUNTS_PER_DEG))

    def test_enable_holds_current_position(self):
        c, hw, _ = make()
        p = hw.reg["shoulder_pan"]["Present_Position"]
        c.enable("shoulder_pan")
        self.assertEqual(hw.reg["shoulder_pan"]["Goal_Position"], p)
        self.assertEqual(hw.reg["shoulder_pan"]["Torque_Limit"], 500)

    def test_ramp_limits_step_per_tick(self):
        c, hw, _ = make()
        c.enable("shoulder_pan")
        start = c.j["shoulder_pan"]["commanded"]
        c.handle({"op": "target", "joint": "shoulder_pan", "value": start + 1000})
        c.ramp(0.04)
        self.assertLessEqual(abs(c.j["shoulder_pan"]["commanded"] - start), 30 * jp.COUNTS_PER_DEG * 0.04 + 1)

    def test_alarm_status_faults_and_blocks_targets(self):
        c, hw, _ = make()
        c.enable("shoulder_pan")
        hw.reg["shoulder_pan"]["Status"] = 32
        c.read_sensors(); c.check_safety(time.monotonic())
        self.assertIn("load", c.fault)
        with self.assertRaises(RuntimeError):
            c.handle({"op": "target", "joint": "shoulder_pan", "value": 2000})

    def test_tracking_error_faults(self):
        c, hw, _ = make()
        c.enable("shoulder_pan")
        c.j["shoulder_pan"]["commanded"] += 500
        now = time.monotonic()
        c.read_sensors(); c.check_safety(now)
        c.last_seen = now + 1.0
        c.check_safety(now + 1.0)
        self.assertIn("tracking", c.fault)

    def test_watchdog_freezes_without_releasing(self):
        c, hw, _ = make()
        c.enable("shoulder_pan")
        c.handle({"op": "target", "joint": "shoulder_pan", "value": 3000})
        c.last_seen -= 5
        c.read_sensors(); c.check_safety(time.monotonic())
        self.assertEqual(c.frozen_reason, "browser heartbeat lost")
        self.assertEqual(hw.reg["shoulder_pan"]["Torque_Enable"], 1)
        self.assertEqual(c.j["shoulder_pan"]["desired"], c.j["shoulder_pan"]["present"])

    def test_single_temperature_glitch_does_not_fault(self):
        c, hw, _ = make()
        c.enable("gripper")
        hw.reg["gripper"]["Present_Temperature"] = 60
        c.tick = 0; c.read_sensors()
        hw.reg["gripper"]["Present_Temperature"] = 41
        c.tick = 5; c.read_sensors(); c.check_safety(time.monotonic())
        self.assertIsNone(c.fault)
        self.assertEqual(c.j["gripper"]["temp_max"], 60)

    def test_sustained_temperature_faults(self):
        c, hw, _ = make()
        c.enable("gripper")
        hw.reg["gripper"]["Present_Temperature"] = 60
        for k in range(3):
            c.tick = 5 * k; c.read_sensors()
        c.check_safety(time.monotonic())
        self.assertIn("temperature", c.fault)

    def test_shutdown_releases_and_restores(self):
        c, hw, _ = make()
        c.enable("shoulder_pan")
        self.assertTrue(c.shutdown())
        self.assertEqual(hw.reg["shoulder_pan"]["Torque_Enable"], 0)
        self.assertEqual(hw.reg["shoulder_pan"]["Torque_Limit"], 1000)

    def test_real_mode_preflight_refuses_torque_on(self):
        c, hw, cal = make()
        hw.reg["elbow_flex"]["Torque_Enable"] = 1
        class Bus:
            def read_calibration(self):
                from lerobot.motors import MotorCalibration
                return {n: MotorCalibration(**v) for n, v in cal.items()}
        with self.assertRaisesRegex(RuntimeError, "already has torque"):
            jp.preflight(hw, Bus(), cal)


if __name__ == "__main__":
    unittest.main()
