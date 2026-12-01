"""Episode discovery and time windows of scripts/build_lerobot_dataset.py (no LeRobot, no hardware)."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import build_lerobot_dataset as b

JOINTS6 = [2000] * 6


def write_ep(d, task, success, window=None, t0=100.0, t1=104.0):
    d.mkdir(parents=True)
    rows = [[t0 + 0.02 * i, "read", JOINTS6, JOINTS6] for i in range(int((t1 - t0) / 0.02))]
    (d / "arm_state.json").write_text(json.dumps({"rows": rows}))
    times = [t0 + i / 30 for i in range(int((t1 - t0) * 30))]
    (d / "overhead_t.json").write_text(json.dumps(times))
    meta = {"task": task, "success": success, "cameras": {"overhead": {"file": "overhead.mp4", "times": "overhead_t.json",
                                                                         "frames": len(times), "shape": [360, 640, 3]}}}
    if window:
        meta["window"] = window
    (d / "episode.json").write_text(json.dumps(meta))


class EpisodeTests(unittest.TestCase):
    def test_single_and_loop_episodes_are_found_and_windowed(self):
        runs = Path(tempfile.mkdtemp())
        write_ep(runs / "20261125-1-grasp/episode", "Stand the mahjong tile upright on the table.", True)
        (runs / "20261125-1-grasp/events.json").write_text(json.dumps([
            {"t": 100.5, "call": {"cmd": "enable"}, "reply": {"ok": True}}, {"t": 103.5, "call": {"cmd": "release"}, "reply": {}}]))
        write_ep(runs / "20261201-1-grasp/episodes/001_flip", "Flip the face-down mahjong tile.", True, window=[101.0, 103.0])
        write_ep(runs / "20261201-1-grasp/episodes/001_lay", "Lay the standing mahjong tile face down.", True, window=[101.0, 102.0])
        (runs / "20261201-1-grasp/events.json").write_text("[]")   # no torque window: the episode's own is used
        dirs = b.episode_dirs(runs)
        self.assertEqual([d.name for d in dirs], ["episode", "001_flip", "001_lay"])
        ep, why = b.load_episode(dirs[1], ["overhead"], 10)
        self.assertIsNone(why)
        self.assertAlmostEqual(ep["times"][0], 101.0)
        self.assertEqual(len(ep["times"]), 20)
        ep, why = b.load_episode(dirs[0], ["overhead"], 10)
        self.assertAlmostEqual(ep["times"][0], 100.5)
        self.assertEqual(len(ep["times"]), 30)


if __name__ == "__main__":
    unittest.main()
