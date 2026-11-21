"""Software safety checks use fake buses only. No device nodes are opened."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import common
import joint_monitor
import manual_joint_control as manual
import motor_diagnostics

class FakeBus:
    def __init__(self):
        from types import SimpleNamespace
        self.motors = {k: SimpleNamespace(id=v, model="sts3215") for k, v in common.hardware()["motors"].items()}
        self._models = {"sts3215": (777, None)}
        self.closed = []
        self.writes = []
    def disconnect(self, disable_torque=True):
        self.closed.append(disable_torque)
    def write(self, *args, **kwargs):
        self.writes.append(args)
        raise AssertionError("Unexpected motor WRITE")
    def enable_torque(self, *args, **kwargs):
        raise AssertionError("Unexpected torque enable")
    def disable_torque(self, *args, **kwargs):
        raise AssertionError("Unexpected torque disable")

class SafetyTests(unittest.TestCase):
    def test_unapproved_motion_never_opens_bus(self):
        with patch.object(sys, "argv", ["control", "--joint", "shoulder_pan", "--allow-motion"]), patch.object(manual, "open_bus") as opener:
            with self.assertRaisesRegex(RuntimeError, "not reviewed"):
                manual.main()
            opener.assert_not_called()

    def test_gripper_cannot_skip_joint_test_approval(self):
        profile = dict(approved=True, specification_source="test fixture only", reviewed_by="test", speed_raw=1,
                       acceleration_raw=1, torque_limit_raw=1, step_raw=1, max_step_raw=1, max_session_displacement_raw=1,
                       max_motion_commands=2, tracking_tolerance_raw=1,
                       settle_timeout_seconds=1, validated_ranges_raw={"gripper": [1, 2]}, joint_tests_passed=False)
        with self.assertRaisesRegex(ValueError, "completed joint tests"):
            manual.validated_profile(profile, "gripper", True)

    def test_monitor_disconnect_does_not_change_torque(self):
        bus = FakeBus()
        with patch.object(sys, "argv", ["monitor", "--seconds", "0.001"]), patch.object(joint_monitor, "open_bus", return_value=bus), patch.object(joint_monitor, "read_status", return_value=123):
            joint_monitor.main()
        self.assertEqual(bus.closed, [False])
        self.assertFalse(bus.writes)

    def test_monitor_fault_closes_without_torque_write(self):
        bus = FakeBus()
        with patch.object(sys, "argv", ["monitor"]), patch.object(joint_monitor, "open_bus", return_value=bus), patch.object(joint_monitor, "read_status", side_effect=RuntimeError("overload")):
            with self.assertRaisesRegex(RuntimeError, "overload"):
                joint_monitor.main()
        self.assertEqual(bus.closed, [False])
        self.assertFalse(bus.writes)

    def test_inventory_wrong_model_stops_before_further_reads(self):
        bus = FakeBus()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "report.json"
            with patch.object(sys, "argv", ["diagnose", "--power-spec-confirmed", "--output", str(path)]), patch.object(motor_diagnostics, "open_bus", return_value=bus), patch.object(motor_diagnostics, "read_status", return_value=999) as read:
                self.assertEqual(motor_diagnostics.main(), 1)
            report = json.loads(path.read_text())
        self.assertEqual(read.call_count, 1)
        self.assertEqual(report["motors"][0]["status"], "FAIL")
        self.assertTrue(all(x["status"] == "NOT TESTED" for x in report["motors"][1:]))
        self.assertEqual(bus.closed, [False])
        self.assertFalse(bus.writes)

    def test_alarm_status_is_not_hidden(self):
        from types import SimpleNamespace
        bus = FakeBus()
        bus._connected_bus = SimpleNamespace(read_register_with_error=lambda *a, **k: (123, 0x20))
        with self.assertRaisesRegex(RuntimeError, "status 0x20"):
            common.read_status(bus, "shoulder_pan", "Present_Position")

if __name__ == "__main__":
    unittest.main()
