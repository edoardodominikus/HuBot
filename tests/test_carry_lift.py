"""2026-12-16, run 20261216-192005: the right arm gripped W01's top tile, could not lift it the usual 60 mm (fingers
32 deg from vertical) and stopped in the air. Real arm model, recorded poses, no motors."""
import json
import unittest
from types import SimpleNamespace

import numpy as np

from scripts import grasp_tile as gt

J = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
STOPPED = dict(zip(J, (1983, 1749, 2601, 2756, 2161)))


def job(q_raw=None, tip=None):
    m = gt.RealArmModel(arm="right")
    g = gt.Grasp.__new__(gt.Grasp)
    g.model, g.arm, g.fast, g.top_m, g.hover_above = m, "right", True, 0.028, 0.05
    g.poses = json.loads((gt.WS / gt.POSES_BY_ARM["right"]).read_text())
    g.stop_requested, g.grip_width, g.rest, g.moves, g.said, g.logs = False, 30.0, STOPPED, [], [], []
    g.say, g.log, g.snapshot, g.gate = g.said.append, g.logs.append, lambda n: None, lambda *a, **k: "c"
    g.correct_destination, g.release = (lambda *a: None), (lambda: g.moves.append(("release", None)))
    g.a = SimpleNamespace(open_raw=2300)
    g.client = SimpleNamespace(hello=dict(ranges=dict(gripper=[1857, 2400]),
                                          grasp=dict(descend_speed_raw_per_s=20, contact_lag_delta_raw=30)))

    def move(raw, what, **k):
        g.q = m.q(raw)
        g.moves.append((what, m.tip(g.q) * 1000))
        return dict(ok=True)

    def grip(goal, what, **k):
        g.moves.append((what, None))
        return dict(pos=goal)
    g.move, g.gripper = move, grip
    q = m.q(STOPPED)
    g.q = q if tip is None else m.ik(np.asarray(tip, float) / 1000, q[4], q)[0]
    return g


class CarryLift(unittest.TestCase):
    def test_lifts_keep_the_tile_over_a_two_tile_wall(self):
        for top in (0.014, 0.028):
            self.assertEqual(gt.carry_lifts(top)[0], (gt.LEAN_GOOD_DEG - 1, gt.CARRY_ABOVE))   # upright and high first
            self.assertLess(max(lean for lean, _ in gt.carry_lifts(top)), gt.LEAN_MAX_DEG)
            ups = [up for _, up in gt.carry_lifts(top)]
            self.assertGreaterEqual(min(ups) + top - 0.014, gt.CARRY_BOTTOM_MIN - 1e-9)

    def test_w01_top_is_carried_with_a_lower_lift(self):
        g = job(tip=[-60.0, -167.1, 20.8])
        g.place_mm, g.holding = [-24.5, -89.6], True
        _, R = g.model.gripper_pose(g.q)
        f, mv = g.model.jaw_tips(g.q, 2022)
        u = (mv - f)[:2] / np.linalg.norm((mv - f)[:2])
        self.assertTrue(g.carry_and_place(R.T @ np.r_[u * 0.015, 0], g.model.tip(g.q)[2], 2400))
        lift = next(t for w, t in g.moves if w == "lift to carry height")
        self.assertGreater(lift[2] - 20.8 + 14, 45 - 1)
        self.assertLess(lift[2], 80)
        self.assertTrue(any("carry_lift_mm" in e for e in g.logs))

    def test_return_works_from_the_pose_where_the_arm_stopped(self):
        g = job()
        g.holding = True
        g.go_home("after stop")
        names = [w for w, _ in g.moves]
        self.assertEqual(names, ["rise", "move to hover_test", "move to rest", "release"])   # no hard close on the tile

    def test_nothing_leaves_the_wall_when_no_lift_works(self):
        g = job(tip=[-60.0, -167.1, 20.8])
        g.place_mm = [600.0, 600.0]
        self.assertFalse(g.carry_and_place(np.zeros(3), 0.0208, 2400))
        self.assertEqual(g.moves, [])
        self.assertIn("Destination not reachable", g.said[-1])


if __name__ == "__main__":
    unittest.main()
