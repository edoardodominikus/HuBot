"""Offline tests for scripts/yolo_eval.py (no camera, no model)."""
import json
import sys
import unittest
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import yolo_eval as ye

NAMES = sorted(json.loads((ROOT / "projects/vision/classes.json").read_text(encoding="utf-8")))
CORNERS = [[300, 200], [900, 210], [1000, 400], [200, 390]]


def det(c, tile, conf=0.9):
    return dict(tile=tile, confidence=conf, box=[c[0] - 10, c[1] - 10, c[0] + 10, c[1] + 10])


class EvalTests(unittest.TestCase):
    def setUp(self):
        self.scene = next(s for s in ye.make_plan(1, NAMES) if s["kind"] == "tiles")
        self.scene["corners"] = CORNERS
        self.good = [det(c, f) for c, f in zip(ye.slot_centres(CORNERS), self.scene["faces"])]

    def test_plan_shows_every_face_once_per_orientation(self):
        plan = ye.make_plan(3, NAMES)
        for turn in ye.TURNS:
            faces = [f for s in plan if s["turn"] == turn for f in s["faces"]]
            self.assertEqual(Counter(faces), Counter(NAMES))
        self.assertEqual(len(plan), 15)
        self.assertEqual(plan, ye.make_plan(3, NAMES))

    def test_slots_hit_the_clicked_corners(self):
        c = ye.slot_centres(CORNERS)
        for i, k in zip((0, 6, 13, 7), range(4)):
            self.assertTrue(abs(c[i] - CORNERS[k]).max() < 0.01)

    def test_all_correct_in_any_order(self):
        rows, extra = ye.score_scene(self.scene, self.good[::-1])
        self.assertEqual({r["status"] for r in rows}, {"correct"}); self.assertEqual(extra, 0)

    def test_wrong_missed_swapped_duplicate_and_stray(self):
        d = list(self.good)
        d[0], d[1] = dict(d[0], tile=d[1]["tile"]), dict(d[1], tile=d[0]["tile"])   # swapped faces are two errors
        d.append(dict(d[3], tile="1z", confidence=0.5))                             # second box on one tile
        d.append(det((50, 650), "9s")); del d[5]
        rows, extra = ye.score_scene(self.scene, d)
        self.assertEqual(Counter(r["status"] for r in rows), Counter(correct=11, wrong=2, missed=1))
        self.assertEqual(extra, 2)

    def test_negative_scene_counts_every_box(self):
        self.assertEqual(ye.score_scene(dict(kind="negative"), self.good[:2]), ([], 2))

    def test_layout_draws_and_intervals_are_sane(self):
        for s in ye.make_plan(1, NAMES):
            self.assertEqual(ye.layout_image(s).shape, (720, 640, 3))
        lo, hi = ye.wilson(168, 168)
        self.assertTrue(0.97 < lo < 1 and hi == 1)
        rows = [dict(r, session="a") for r in ye.score_scene(self.scene, self.good)[0]]
        self.assertEqual(ye.summarise(rows, 0, 0, 0)["overall"]["correct"], 14)


if __name__ == "__main__":
    unittest.main()
