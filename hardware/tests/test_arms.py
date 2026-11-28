"""Left/right arm selection: each arm only ever opens with its own config, calibration and port. No hardware."""
import json
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import common

REAL = Path(__file__).resolve().parents[1]


class ArmTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp(prefix="arms_"))
        self.addCleanup(shutil.rmtree, self.root, True)
        (self.root / "configs/calibration").mkdir(parents=True)
        (self.root / "configs/right").mkdir()
        shutil.copy(REAL / "configs/hardware.json", self.root / "configs/hardware.json")
        p = mock.patch.object(common, "ROOT", self.root); p.start(); self.addCleanup(p.stop)
        e = mock.patch.dict(os.environ); e.start(); self.addCleanup(e.stop)
        os.environ.pop("SO101_ARM", None)

    def right_hw(self, **kw):
        cfg = json.loads((REAL / "configs/hardware.json").read_text())
        cfg.update(dict(robot_id="so101_right", port="/dev/serial/by-id/usb-1a86_USB_Single_Serial_5B90149753-if00"), **kw)
        (self.root / "configs/right/hardware.json").write_text(json.dumps(cfg))

    def test_default_is_the_left_arm_with_unchanged_paths(self):
        self.assertEqual(common.arm_side(), "left")
        self.assertEqual(common.config_path("motion.json"), self.root / "configs/motion.json")
        self.assertEqual(common.calibration_path(), self.root / "configs/calibration/so101_left.json")
        self.assertEqual(common.hardware()["robot_id"], "so101_left")

    def test_right_arm_uses_its_own_folder(self):
        common.select_arm("right")
        self.assertEqual(os.environ["SO101_ARM"], "right")          # inherited by the server it starts
        self.assertEqual(common.config_path("motion.json"), self.root / "configs/right/motion.json")
        self.assertEqual(common.calibration_path(), self.root / "configs/calibration/so101_right.json")
        with self.assertRaisesRegex(FileNotFoundError, "No hardware config for the right arm"):
            common.hardware()
        self.right_hw()
        self.assertEqual(common.hardware()["robot_id"], "so101_right")

    def test_wrong_robot_id_or_shared_port_is_refused(self):
        common.select_arm("right")
        self.right_hw(robot_id="so101_left")
        with self.assertRaisesRegex(RuntimeError, "not so101_right"):
            common.hardware()
        left_port = json.loads((REAL / "configs/hardware.json").read_text())["port"]
        self.right_hw(port=left_port)
        with self.assertRaisesRegex(RuntimeError, "same serial port"):
            common.hardware()
        common.select_arm("left")
        with self.assertRaisesRegex(RuntimeError, "same serial port"):
            common.hardware()

    def test_profile_must_name_the_selected_arms_calibration(self):
        (self.root / "configs/right/motion.json").write_text(json.dumps({"calibration_file": "configs/calibration/so101_left.json"}))
        common.select_arm("right")
        with self.assertRaisesRegex(ValueError, "not the right arm's"):
            common.load_profile()
        (self.root / "configs/right/motion.json").write_text(json.dumps({"calibration_file": "configs/calibration/so101_right.json"}))
        self.assertEqual(common.load_profile()["calibration_file"], "configs/calibration/so101_right.json")

    def test_bad_arm_name_is_refused(self):
        with self.assertRaises(ValueError):
            common.select_arm("middle")
        os.environ["SO101_ARM"] = "both"
        with self.assertRaises(ValueError):
            common.arm_side()

    def test_live_left_profile_still_loads(self):
        with mock.patch.object(common, "ROOT", REAL):
            self.assertEqual(common.load_profile()["calibration_file"], "configs/calibration/so101_left.json")


if __name__ == "__main__":
    unittest.main()
