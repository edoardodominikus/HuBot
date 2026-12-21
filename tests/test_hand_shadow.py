"""web_turn.hand_shadow: false depth points behind the hand row go, a tile really lying there stays (2026-12-18)."""
import unittest
from types import SimpleNamespace

import numpy as np

from scripts import web_turn

CAM = np.array([-465.0, 62.0, 372.0])          # the real depth camera centre, table mm (marker_pose of 2026-12-14)
HAND = {f"H{i:02}": np.array([-104.0, -184.0 + 23.0 * i]) for i in range(1, 18)}


def check():
    return SimpleNamespace(t=CAM, s=SimpleNamespace(t=np.zeros(3), R=np.eye(3)))


class HandShadow(unittest.TestCase):
    def setUp(self):
        self.keep = web_turn.hand_shadow(check(), HAND)

    def test_trail_on_grazing_rays_goes(self):
        top = np.array([-97.0, 24.0, 30.0])                       # front edge of a hand tile's top
        trail = np.array([CAM + s * (top - CAM) for s in (1.03, 1.05, 1.07)])    # further along the same rays, past the hand front
        self.assertTrue((trail[:, 0] > -97).all() and (trail[:, 2] > 0).all())
        self.assertEqual(len(self.keep(trail)), 0)

    def test_lying_tile_in_front_of_the_hand_stays(self):
        tile = np.array([[x, y, 14.0] for x in np.arange(-85, -54, 1.0) for y in np.arange(2, 25, 1.0)])
        kept = self.keep(tile)
        self.assertGreater(len(kept), len(tile) / 2)
        self.assertLessEqual(kept[:, 0].min(), -74)

    def test_the_trail_2_to_6_mm_in_front_of_the_hand_goes(self):
        """2026-12-19 15:34: false points 25 to 29 mm high at x -94 to -90 stayed as "the hand's own" (6 mm allowance)
        and blocked every carry from B. They lie on rays that graze the tops (real tops end at -96)."""
        trail = []
        for y in (-30.0, -20.0, -10.0):
            top = np.array([-96.0, y, 31.0])
            for x in (-93.5, -92.0, -90.5):
                s_ = (x - CAM[0]) / (top[0] - CAM[0])
                trail.append(CAM + s_ * (top - CAM) - [0, 0, 2.0])
        trail = np.array(trail)
        self.assertTrue((trail[:, 2] > 20).all() and (trail[:, 2] < 31).all() and (trail[:, 0] > -94).all())
        self.assertEqual(len(self.keep(trail)), 0)

    def test_a_hand_tile_standing_forward_keeps_its_front_edge(self):
        """A tile 6 mm forward: its top runs to -91. The part on grazing rays goes, its front edge stays."""
        top = np.array([[x, -20.0, 30.0] for x in np.arange(-104.0, -90.5, 0.5)])
        kept = self.keep(top)
        self.assertGreaterEqual(kept[:, 0].max(), -91.5)

    def test_hand_and_open_table_stay(self):
        pts = np.array([[-104.0, 23.0, 30.0], [-40.0, 16.0, 1.0], [-40.0, 16.0, 14.0]])
        self.assertEqual(len(self.keep(pts)), 3)


if __name__ == "__main__":
    unittest.main()
