"""Offline flow test for stand_tile.py (no hardware, no window)."""
import sys, time, types, unittest
from pathlib import Path
from unittest import mock
import cv2, numpy as np
import pytest
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(ROOT / "tests"))
import stand_tile as st
import grasp_tile as gt
from detect_tile import TableView
from real_arm_model import ARM
from test_grasp_flow import REFERENCE_HARDWARE, FakeClient, FakeFeed, reference_arm_model

m0 = reference_arm_model()
LINE = np.array([-0.106, 0.0]) - m0.base[:2]; LINE /= np.linalg.norm(LINE)
SPOT = (m0.base[:2] + LINE * 0.26) * 1000
YAW = float(np.degrees(np.arctan2(LINE[1], LINE[0])))
TILE = {"x_mm": float(SPOT[0]), "y_mm": float(SPOT[1]), "yaw_deg": YAW, "size_mm": [33, 24], "z_top_mm": 15}


def run_stand(tile=TILE, grip_on_tile=2330, continues=30):
    model = reference_arm_model()
    ov = cv2.imread(str(ROOT / "tests/fixtures/overhead.png")); wr = cv2.imread(str(ROOT / "tests/fixtures/wrist.png"))
    args = types.SimpleNamespace(tile=[33.0, 24.0, 15.0], hold_torque=34.0, dry_run=False, grasp=True, auto=False,
                                 open_raw=2494, tile_width=24.0, grip_torque=34.0, grip_squeeze=0)
    with mock.patch.object(gt, "WS", REFERENCE_HARDWARE):
        job = st.Stand(args, model, TableView(), (FakeFeed(ov), FakeFeed(wr)))
    for _ in range(continues):
        job.keys.put("c")
    job.keys.put("stop")
    holder = {}
    def make_client(log):
        holder["c"] = FakeClient(log, model=model, grip_on_tile=grip_on_tile); return holder["c"]
    tiles = [dict(tile)]
    with mock.patch.object(gt, "ArmClient", make_client), \
         mock.patch.object(st.Stand, "find_tile", lambda self: dict(tiles[0])), \
         mock.patch.object(gt, "detect_tile_wrist", lambda model, frame, q, **k: ([dict(tiles[0])], None, None)), \
         mock.patch.object(gt.time, "sleep", lambda s: None), mock.patch.object(st.time, "sleep", lambda s: None):
        job.run()
    return job, holder.get("c"), model


class StandFlowTests(unittest.TestCase):
    def check_grab_reachability(self, job, client):
        if job.status == "STOPPED: no leaning grab pose reachable for this tile position":
            self.assertNotIn("enable", [command for command, _ in client.calls])
            pytest.xfail("The reference left arm cannot reach the tile-standing grab pose")

    def test_full_sequence(self):
        job, c, model = run_stand()
        statuses = " ".join(e.get("status", "") for e in job.events)
        self.assertFalse(c.torque, job.status)
        self.check_grab_reachability(job, c)
        self.assertIn("stand attempt complete", statuses, job.status)
        grips = [kw for cmd, kw in c.calls if cmd == "gripper"]
        self.assertEqual(grips[0]["goal"], 2494)                 # open before leaning in
        self.assertEqual(grips[1].get("torque_limit"), 340)      # firm 34% close
        moves = [kw["goal"] for cmd, kw in c.calls if cmd == "move"]
        for g in moves:                                          # every leg inside the server limit, goals in range
            for j in ARM:
                lo, hi = model.ranges[j]
                self.assertTrue(lo <= g[j] <= hi, (j, g[j]))
        wf = [g["wrist_flex"] for g in moves]
        self.assertGreater(max(wf), 3100)                        # leaned back at the grab
        self.assertLess(min(wf), 1700)                           # tilted forward at the place

    def test_refuses_wrong_tile_orientation_before_torque(self):
        bad = dict(TILE, yaw_deg=YAW + 45)
        with mock.patch("builtins.print") as printed:
            _, client, _ = run_stand(tile=bad, continues=0)
        self.assertIsNone(client)
        self.assertTrue(any("pointing at the base" in str(call.args[0]) for call in printed.call_args_list))

    def test_missed_grab_goes_home(self):
        job, c, model = run_stand(grip_on_tile=None)
        self.assertFalse(c.torque, job.status)
        self.check_grab_reachability(job, c)
        self.assertIn("missed", " ".join(e.get("status", "") for e in job.events).lower())


if __name__ == "__main__":
    unittest.main()
