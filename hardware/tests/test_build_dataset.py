"""Offline tests for build_lerobot_dataset.py (raw MahjongBot episodes -> LeRobot dataset). No hardware."""
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import build_lerobot_dataset as b

CAL = json.loads((Path(__file__).resolve().parents[1] / "configs/calibration/so101_left.json").read_text())


def row(t, src, pos, goal):
    return [t, src, pos, goal]


class HelperTests(unittest.TestCase):
    def test_normalize_matches_lerobot_so101_units(self):
        lo = [CAL[j]["range_min"] for j in b.JOINTS]
        hi = [CAL[j]["range_max"] for j in b.JOINTS]
        mid = [(x + y) / 2 for x, y in zip(lo, hi)]
        out = b.normalize(np.array([lo, hi, mid], float), CAL)
        np.testing.assert_allclose(out[0], [-100] * 5 + [0])
        np.testing.assert_allclose(out[1], [100] * 5 + [100])
        np.testing.assert_allclose(out[2], [0] * 5 + [50])
        # outside the calibrated range clips, as LeRobot does
        np.testing.assert_allclose(b.normalize(np.array([[x - 50 for x in lo]], float), CAL)[0], [-100] * 5 + [0])

    def test_state_interpolates_and_action_holds_the_last_command(self):
        rows = [row(0.0, "move", [100] * 6, [None] * 6),
                row(1.0, "move", [200] * 5 + [None], [300] * 5 + [None]),
                row(1.5, "grip", [None] * 5 + [500], [None] * 5 + [600]),
                row(2.0, "move", [300] * 5 + [None], [300] * 5 + [None])]
        times = np.array([0.5, 1.0, 1.25, 1.75, 2.0])
        state, action, gap = b.resample(rows, times)
        np.testing.assert_allclose(state[:, 0], [150, 200, 225, 275, 300])
        np.testing.assert_allclose(state[:, 5], [233.333, 366.667, 433.333, 500, 500], atol=1e-3)
        np.testing.assert_allclose(action[:, 0], [150, 300, 300, 300, 300])   # before any command: the state
        np.testing.assert_allclose(action[:, 5], [233.333, 366.667, 433.333, 600, 600], atol=1e-3)
        self.assertAlmostEqual(gap, 1.0)   # gripper: no read between 0.5 and 1.5

    def test_frames_never_come_from_the_future(self):
        ft = [0.00, 0.033, 0.066, 0.1]
        idx = b.frame_indices(ft, np.array([-0.1, 0.0, 0.05, 0.0659, 0.066, 0.5]))
        self.assertEqual(idx.tolist(), [0, 0, 1, 1, 2, 3])

    def test_window_is_torque_on_to_torque_off(self):
        ev = [{"call": {"cmd": "enable"}, "reply": {"ok": False}, "t": 5.0},
              {"call": {"cmd": "enable"}, "reply": {"ok": True}, "t": 10.0},
              {"call": {"cmd": "move"}, "reply": {"ok": True}, "t": 12.0},
              {"call": {"cmd": "release"}, "reply": {"ok": True}, "t": 20.0}]
        self.assertEqual(b.window(ev), (10.0, 20.0))
        self.assertIsNone(b.window(ev[:3]))


def make_episode(run_dir, success=True, t0=1000.0, seconds=3.0, cams=("wrist_left", "overhead")):
    import cv2
    ep = run_dir / "episode"
    ep.mkdir(parents=True)
    rows, t = [], t0 - 0.5
    while t < t0 + seconds + 0.5:
        p = 2000 + 100 * (t - t0)
        rows.append([round(t, 4), "traj", [p] * 5 + [2100], [p + 5] * 5 + [2100]])
        t += 0.02
    (ep / "arm_state.json").write_text(json.dumps({"rows": rows}))
    meta_cams = {}
    for c in cams:
        w = cv2.VideoWriter(str(ep / f"{c}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 30, (64, 48))
        times, t = [], t0 - 0.5
        k = 0
        while t < t0 + seconds + 0.5:
            img = np.full((48, 64, 3), k % 250, np.uint8)
            w.write(img)
            times.append(round(t, 4))
            t += 1 / 30
            k += 1
        w.release()
        (ep / f"{c}_t.json").write_text(json.dumps(times))
        meta_cams[c] = {"file": f"{c}.mp4", "times": f"{c}_t.json", "frames": len(times), "shape": [48, 64, 3]}
    (ep / "episode.json").write_text(json.dumps({"task": "Stand the mahjong tile upright on the table.",
                                                 "success": success, "outcome": "completed", "cameras": meta_cams}))
    events = [{"call": {"cmd": "enable"}, "reply": {"ok": True}, "t": t0},
              {"call": {"cmd": "release"}, "reply": {"ok": True}, "t": t0 + seconds}]
    (run_dir / "events.json").write_text(json.dumps(events))


class EndToEndTests(unittest.TestCase):
    def test_builds_a_loadable_lerobot_dataset_from_successful_episodes_only(self):
        tmp = Path(tempfile.mkdtemp(prefix="ds_test_"))
        self.addCleanup(shutil.rmtree, tmp, True)
        make_episode(tmp / "runs/r1", success=True)
        make_episode(tmp / "runs/r2", success=False, t0=2000.0)
        make_episode(tmp / "runs/r3", success=True, t0=3000.0, seconds=2.0)
        out = tmp / "ds"
        cmd = [sys.executable, str(Path(b.__file__)), "--runs", str(tmp / "runs"), "--out", str(out), "--fps", "10",
               "--size", "32", "24", "--cameras", "wrist_left", "overhead"]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("skip r2", r.stdout)
        from lerobot.datasets.lerobot_dataset import LeRobotDataset
        ds = LeRobotDataset("local/mahjong_stand_tile", root=out)
        self.assertEqual(ds.num_episodes, 2)
        self.assertEqual(ds.num_frames, 30 + 20)
        item = ds[5]
        self.assertEqual(tuple(item["observation.images.wrist_left"].shape), (3, 24, 32))
        s, act = item["observation.state"].numpy(), item["action"].numpy()
        self.assertEqual(s.shape, (6,))
        # state at t0 + 0.5 s = raw 2050 on every arm joint; the commanded goal is 5 counts ahead
        expect = b.normalize(np.array([[2050] * 5 + [2100]], float), CAL)[0]
        np.testing.assert_allclose(s, expect, atol=0.2)
        self.assertTrue(np.all(act[:5] > s[:5]))
        # rebuilding needs --overwrite
        r2 = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        self.assertNotEqual(r2.returncode, 0)
        self.assertIn("--overwrite", r2.stdout + r2.stderr)


if __name__ == "__main__":
    unittest.main()
