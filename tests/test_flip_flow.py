"""flip_tile.py with fake motors and cameras: pick the tile up where it lies (m), set it down at the flip spot,
then flip it. No hardware."""
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(ROOT / "tests"))
os.environ.setdefault("MAHJONG_RUNS_DIR", tempfile.mkdtemp(prefix="mahjong_flip_runs_"))
import flip_tile as ft
import grasp_tile as gt
import stand_tile as st
from detect_tile import TableView
from real_arm_model import ARM
from test_grasp_flow import FakeClient, FakeFeed, reference_arm_model

MARKER_TILE = {"x_mm": -57.0, "y_mm": 63.0, "yaw_deg": 0.0, "size_mm": [30.0, 22.0], "z_top_mm": 14.0, "fill": 0.56,
               "on_marker": True}   # detect_on_marker() on the 2026-11-30 overhead frame
OV_TO_ARM = np.array([0.026, -0.0013])
SRC = np.array([MARKER_TILE["x_mm"], MARKER_TILE["y_mm"]]) / 1000 + OV_TO_ARM


def run_flip(keys, grip_on_tile=2330, mode="arc", auto=False, streaming=None, stop_after=None, client_hook=None, back=0.92,
             **extra):
    # These tests carry the tile to the old far flip spot (y 210 mm). The wrist roll can not follow a drag that
    # far (its range ends), so they keep the 6 cm lift carry. The drag is tested in test_web_flip.py.
    extra.setdefault("no_drag", True)
    model = reference_arm_model()
    ov = cv2.imread(str(ROOT / "tests/fixtures/overhead.png")); wr = cv2.imread(str(ROOT / "tests/fixtures/wrist.png"))
    args = types.SimpleNamespace(tile=[30.0, 22.0, 14.0], spot=None, hold_torque=34.0, dry_run=False, grasp=True,
                                 record=False, open_raw=st.OPEN_RAW, tile_width=22.0, grip_torque=20.0, grip_squeeze=0,
                                 pinch_cap=20.0, pinch_squeeze=25, target=None, no_stream=False, mode=mode,
                                 auto=auto, **extra)
    job = ft.Flip(args, model, TableView(), (FakeFeed(ov), FakeFeed(wr)))
    job.ov_to_arm = OV_TO_ARM.copy()
    for k in keys:
        job.keys.put(k)
    job.keys.put("stop"); job.keys.put("r")
    holder = {}

    def make_client(log):
        holder["c"] = FakeClient(log, model=model, grip_on_tile=grip_on_tile, streaming=streaming)
        if client_hook:
            client_hook(job, holder["c"])
        if stop_after:   # press SPACE once the named step starts (log() sees it before the step runs)
            orig = job.log
            def log(e):
                orig(e)
                if stop_after in str(e):
                    job.request_stop()
            job.log = log
        return holder["c"]

    job.test_spot = job.flip_spot
    job.test_back = back            # wrist face check: share of the tile top that looks like its green back
    orig_fetch = job.fetch

    def fetch(q, spot, **kw):     # the wrist camera then sees the tile where it was set down
        job.test_spot = np.asarray(spot, float)     # (set first: with then= the arm goes on above it at once)
        ok = orig_fetch(q, spot, **kw)
        job.test_spot = np.asarray(spot, float)
        return ok
    job.fetch = fetch

    def marker_wrist(*a, **kw):   # above the tile to relocate (first: on the marker; --loop: where it was laid)
        src = job.fetch_from[0] if job.fetch_from is not None else SRC
        return [{"x_mm": src[0] * 1000, "y_mm": src[1] * 1000, "yaw_deg": 0.0, "size_mm": [30.0, 22.0], "fill": 0.5,
                 "method": "marker"}], None

    def detect_wrist(*a, **kw):   # after the relocate the wrist camera sees the tile on the flip spot
        return [{"x_mm": float(job.test_spot[0] * 1000), "y_mm": float(job.test_spot[1] * 1000), "yaw_deg": 0.0,
                 "size_mm": [30, 22]}], None, None

    with mock.patch.object(gt, "ArmClient", make_client), \
         mock.patch.object(gt, "detect", return_value=([], None)), \
         mock.patch.object(st, "detect_on_marker", return_value=dict(MARKER_TILE)), \
         mock.patch.object(st, "detect_tile_on_marker_wrist", side_effect=marker_wrist), \
         mock.patch.object(st, "detect_tile_edges_wrist", return_value=([], None)), \
         mock.patch.object(gt, "detect_tile_wrist", side_effect=detect_wrist), \
         mock.patch.object(gt.time, "sleep", lambda s: None), mock.patch.object(st.time, "sleep", lambda s: None), \
         mock.patch.object(ft.time, "sleep", lambda s: None), mock.patch("builtins.print"), \
         mock.patch.object(ft, "back_fraction", side_effect=lambda *a_, **k_: (job.test_back, 420)):
        job.run()
    return job, holder.get("c"), model


class FlipFlowTests(unittest.TestCase):
    def test_tile_on_marker_is_refused_for_c_but_can_be_relocated(self):
        job, c, _ = run_flip(["c"])
        self.assertIsNone(c)   # c alone: never started the motor server
        self.assertFalse(any("overhead_tile" in e for e in job.events))   # nothing was accepted for a flip

    def test_relocate_then_flip(self):
        job, c, model = run_flip(["m"] + ["c"] * 30)
        statuses = " ".join(e.get("status", "") for e in job.events)
        self.assertFalse(c.torque, job.status)
        self.assertIn("Relocate: tile at", statuses)
        self.assertIn("flip attempt complete", statuses, job.status)
        moves = [kw["goal"] for cmd, kw in c.calls if cmd == "move"]
        tips = [model.tip(model.q(g)) for g in moves]
        low = [i for i, t in enumerate(tips) if t[2] < 0.03]
        near_src = [i for i in low if np.linalg.norm(tips[i][:2] - SRC) < 0.03]
        near_spot = [i for i in low if np.linalg.norm(tips[i][:2] - job.flip_spot) < 0.04]
        self.assertTrue(near_src, "never went down to the tile on the marker")
        self.assertTrue(near_spot, "never went down at the flip spot")
        self.assertLess(near_src[0], near_spot[0])
        # set down with its long side along +X: the relocate place pose closes the jaws across X (along Y)
        grips = [kw for cmd, kw in c.calls if cmd == "gripper"]
        self.assertTrue(any(kw.get("torque_limit") == 300 for kw in grips))   # relocate close at 30%
        # the balls never get pressed together: no gripper goal (alone or with a move) below BALL_CLOSE_RAW
        goals = [kw["goal"] for cmd, kw in c.calls if cmd == "gripper"] + \
                [kw["gripper"] for cmd, kw in c.calls if cmd == "move" and kw.get("gripper") is not None]
        self.assertTrue(goals)
        self.assertGreaterEqual(min(goals), ft.BALL_CLOSE_RAW)
        self.assertTrue(any(kw.get("torque_limit") == 200 for kw in grips))   # light flip pinch at 20%
        for g in moves:
            for j in ARM:
                lo, hi = model.ranges[j]
                self.assertTrue(lo <= g[j] <= hi, (j, g[j]))

    def test_tile_grips_never_close_past_the_reference_width(self):
        # Operator's reference grip (2026-11-30): balls pinching the 22 mm width at raw 2256. Whether the jaws stall
        # just above it (2262) or would close further (a soft tile, 2200), no tile grip goal goes below it.
        for contact in (2262, 2200, 2335):
            job, c, _ = run_flip(["m"] + ["c"] * 30, grip_on_tile=contact)
            statuses = " ".join(e.get("status", "") for e in job.events)
            self.assertIn("flip attempt complete", statuses, (contact, job.status))
            calls = [kw for cmd, kw in c.calls if cmd == "gripper"]
            tile_grips = [kw["goal"] for i, kw in enumerate(calls)
                          if kw.get("torque_limit") or (i and calls[i - 1].get("torque_limit"))]
            self.assertGreaterEqual(len(tile_grips), 4, contact)   # relocate close + hold, flip contact + pinch
            self.assertGreaterEqual(min(tile_grips), ft.TILE_GRIP_MIN_RAW, contact)
            # this tile is relocated with a grip across its 30 mm length: the same squeeze sits ~70 counts further open
            fetch = [e["relocate_grip"] for e in job.events if "relocate_grip" in e][0]
            mode = [e["relocate_grip_mode"] for e in job.events if "relocate_grip_mode" in e][0]
            self.assertEqual(fetch["width_limit"], job.tile_grip_floor(mode))
            if mode == "length":
                self.assertAlmostEqual(fetch["width_limit"], 2327, delta=5)
            self.assertGreaterEqual(fetch["hold_goal"], fetch["width_limit"])
            pinch = [e["pinch"] for e in job.events if "pinch" in e][0]
            self.assertEqual(pinch["width_limit"], ft.TILE_GRIP_MIN_RAW)
            self.assertGreaterEqual(pinch["goal"], ft.TILE_GRIP_MIN_RAW)
            self.assertGreaterEqual(pinch["pos"], ft.TILE_GRIP_MIN_RAW)

    def test_hang_mode_lifts_straight_up_then_sets_down_on_its_end(self):
        job, c, model = run_flip(["m"] + ["c"] * 30, mode="hang")
        statuses = " ".join(e.get("status", "") for e in job.events)
        self.assertIn("hang attempt complete", statuses, job.status)
        self.assertFalse(c.torque)
        saved = {f.name for f in Path(job.out).iterdir()}
        self.assertIn("hanging_wrist.png", saved)          # paused at the top so the operator can look
        self.assertIn("set_down_held_wrist.png", saved)
        plan = ft.plan_hang(model, job.flip_spot, [1.0, 0.0])
        tips = [model.tip(q) for q in plan["arc"]]
        xy = np.array([t[:2] for t in tips])
        self.assertLess(np.abs(xy - xy[0]).max(), 0.001)               # straight up and down, fingers above one spot
        self.assertAlmostEqual(max(t[2] for t in tips) - tips[0][2], ft.HANG_LIFT, delta=0.001)
        # set down with the hanging tile's far end HANG_PLACE_GAP above the table
        self.assertAlmostEqual(tips[-1][2] + ft.BALL_FROM_TIP - (0.030 - ft.GRIP_IN), ft.HANG_PLACE_GAP, delta=0.0005)
        self.assertTrue(all(model.lowest_body(q) >= st.NEAR_CLEAR for q in plan["arc"]))

    def test_auto_hang_runs_through_after_the_start_prompts(self):
        from test_stand_flow import STREAMING
        for streaming in (None, STREAMING):
            job, c, model = run_flip(["m", "c"], mode="hang", auto=True, streaming=streaming)   # m, then the one start prompt
            statuses = " ".join(e.get("status", "") for e in job.events)
            self.assertIn("hang attempt complete", statuses, job.status)
            self.assertFalse(c.torque)
            skipped = [e["auto_continue"] for e in job.events if "auto_continue" in e]
            self.assertTrue(any("swing" in p for p in skipped))          # the look-at-the-hanging-tile pause
            # the jaws are fully open before the slow contact descent (the server refuses gripper motion there)
            calls = c.calls
            slow = [i for i, (cmd, kw) in enumerate(calls) if cmd == "move" and kw.get("contact")]
            opens = [i for i, (cmd, kw) in enumerate(calls) if cmd == "gripper" and kw.get("goal") == st.OPEN_RAW]
            pinch_desc = slow[-1]
            self.assertTrue(any(i < pinch_desc for i in opens))
            pinch = [e["pinch"] for e in job.events if "pinch" in e][0]
            self.assertGreaterEqual(pinch["goal"], ft.TILE_GRIP_MIN_RAW)

    def test_auto_hang_space_stops_while_lifting(self):
        job, c, _ = run_flip(["m", "c"], mode="hang", auto=True, stop_after="pinch")
        statuses = " ".join(e.get("status", "") for e in job.events)
        self.assertIn("STOPPED", statuses)
        self.assertNotIn("hang attempt complete", statuses)

    def test_camera_pose_must_be_reachable_before_any_motion(self):
        # 2026-11-30 21:34: tile 300 mm out, 94 mm up was unreachable, the old fallback aligned from 49 mm while
        # planning corrections for 94 mm, and the tile vanished behind the jaws. Now it is refused up front...
        model = reference_arm_model()
        with self.assertRaisesRegex(gt.Halt, "wrist-camera pose"):
            ft.plan_hang(model, np.array([0.038, 0.0951]), [np.cos(np.radians(-16.7)), np.sin(np.radians(-16.7))])
        # ...and where it plans, the camera pose is at least MIN_HOVER up with the fingers straight down
        for xy in ([0.0146, 0.1273], list(ft.FLIP_SPOT)):
            p = ft.plan_hang(model, np.array(xy), [1.0, 0.0])
            z = p["details"]["hover_z_mm"] / 1000
            self.assertGreaterEqual(z, ft.MIN_HOVER - 1e-9)
            self.assertAlmostEqual(model.tip(p["hover"])[2], z, delta=0.004)

    def test_relocate_opens_wider_for_the_balls(self):
        job, _, _ = run_flip([])
        q_ht = job.model.q(job.poses["hover_test"]["raw"])
        with_balls = job.plan_fetch(SRC, 0.0, job.flip_spot, q_ht)
        job.jaw_pin_m = 0.0
        plain = job.plan_fetch(SRC, 0.0, job.flip_spot, q_ht)
        # fixed-jaw tip at the grab pose sits further from the tile centre by the ball size
        d_ball = np.linalg.norm(job.model.tip(with_balls["grab"])[:2] - SRC)
        d_plain = np.linalg.norm(job.model.tip(plain["grab"])[:2] - SRC)
        self.assertAlmostEqual(d_ball - d_plain, ft.BALL_PROTRUDE, delta=0.0015)
        # and closes low enough that the balls press the tile's side well below its top edge, even if the
        # real arm stops 3 mm short of the grab pose (as on 2026-11-30)
        tip_z = job.model.tip(with_balls["grab"])[2]
        self.assertAlmostEqual(tip_z, ft.FETCH_TIP_Z, delta=0.001)
        self.assertLess(tip_z + 0.003 + ft.BALL_FROM_TIP, job.T - 0.001)   # ball centre at least 1 mm below the top

    def test_set_down_raised_when_the_grab_stopped_short(self):
        # Real run 2026-11-30 14:38: the grab stopped about 3 mm above its goal, so the planned set-down would
        # have pressed the held tile into the table (the run stopped there). Re-planned, it lands FETCH_RELEASE_Z up.
        job, _, _ = run_flip([])
        job.say = lambda m: None
        src, yaw = np.array([-0.0589, 0.0063]), -19.7
        seed = job.model.q({"shoulder_pan": 2544, "shoulder_lift": 2309, "elbow_flex": 1598, "wrist_flex": 3129, "wrist_roll": 3105})
        plan = job.plan_fetch(src, yaw, job.flip_spot, seed)
        job.q = job.model.q({"shoulder_pan": 2540, "shoulder_lift": 2390, "elbow_flex": 1913, "wrist_flex": 2767, "wrist_roll": 3111})
        job.held = job.held_flat(job.q, src, plan["axis"])
        with self.assertRaises(gt.Halt):
            job.check_leg(plan["carry"], plan["place"], st.NEAR_CLEAR, "set it down", tile=True)
        new = job.replan_set_down(plan, job.flip_spot)
        self.assertAlmostEqual(job.tile_lowest(new["place"]), ft.FETCH_RELEASE_Z, delta=0.0005)
        job.check_leg(new["carry"], new["place"], st.NEAR_CLEAR, "set it down", tile=True)
        self.assertIs(job.replan_set_down(new, job.flip_spot), new)   # nothing left to correct


if __name__ == "__main__":
    unittest.main()


from test_stand_flow import STREAMING  # noqa: E402

LOOP = dict(loop=3, loop_radius=15.0, loop_yaw=6.0, seed=1, no_record=False, cool_at=50, resume_at=45)


class FlipLoopTests(unittest.TestCase):
    def test_loop_runs_unattended_and_records_each_flip_and_lay(self):
        job, c, model = run_flip(["m", "c"], mode="hang", auto=True, streaming=STREAMING, **LOOP)
        self.assertFalse(c.torque, job.status)
        summary = __import__("json").loads((Path(job.out) / "loop.json").read_text())
        self.assertEqual((summary["done"], summary["stood"]), (3, 3), summary)
        eps = sorted(p.name for p in (Path(job.out) / "episodes").iterdir())
        self.assertEqual(eps, ["001_flip", "001_lay", "002_flip", "002_lay", "003_flip", "003_lay"])
        import json
        meta = {n: json.loads((Path(job.out) / "episodes" / n / "episode.json").read_text()) for n in eps}
        for n in ("001_flip", "002_flip", "003_flip"):
            self.assertIs(meta[n]["success"], True, n)
            self.assertEqual(meta[n]["task"], ft.FLIP_TASK)
            self.assertLess(meta[n]["window"][0], meta[n]["window"][1])
        self.assertEqual(meta["001_lay"]["task"], ft.LAY_TASK)
        self.assertIs(meta["001_lay"]["success"], True)       # the relocate found it flat
        self.assertIsNone(meta["003_lay"]["success"])          # last cycle: nothing confirmed it
        # every start pose after the first is new, within the radius of the first, and is where the flip happened
        starts = [np.array(r["start_mm"]) / 1000 for r in summary["cycles"]]
        for xy in starts[1:]:
            self.assertLessEqual(np.linalg.norm(xy - starts[0]), 0.015 + 1e-6)
        self.assertGreater(np.linalg.norm(starts[1] - starts[2]), 1e-4)
        # tile grips never close past the reference width, balls never pressed together
        goals = [kw["goal"] for cmd, kw in c.calls if cmd == "gripper"]
        self.assertGreaterEqual(min(goals), ft.BALL_CLOSE_RAW)
        self.assertGreaterEqual(min(kw["goal"] for cmd, kw in c.calls if cmd == "gripper" and kw.get("torque_limit")),
                                ft.TILE_GRIP_MIN_RAW)
        for cmd, kw in c.calls:
            if cmd == "move":
                for j in ARM:
                    lo, hi = model.ranges[j]
                    self.assertTrue(lo <= kw["goal"][j] <= hi, (j, kw["goal"][j]))
        saved = {f.name for f in Path(job.out).iterdir()}
        self.assertIn("c002_check_wrist.png", saved)

    def test_loop_stops_at_rest_when_the_tile_did_not_stay_standing(self):
        def empty_regrab(job, c):
            orig = c.call
            light = []

            def call(cmd, **kw):   # after the first flip lets go, the tile is gone: the re-grip closes empty
                if cmd == "gripper" and kw.get("torque_limit") == 200:
                    light.append(kw["goal"])
                    if len(light) == 3:      # flip contact, flip pinch, then the re-grip check
                        c.grip_on_tile = None
                return orig(cmd, **kw)
            c.call = call
        job, c, _ = run_flip(["m", "c"], mode="hang", auto=True, streaming=STREAMING, client_hook=empty_regrab, **LOOP)
        self.assertFalse(c.torque, job.status)
        import json
        summary = json.loads((Path(job.out) / "loop.json").read_text())
        self.assertEqual((summary["done"], summary["stood"], summary.get("fell")), (1, 0, 1), summary)
        self.assertIn("did not stay standing", summary["stop_reason"])
        meta = json.loads((Path(job.out) / "episodes/001_flip/episode.json").read_text())
        self.assertIs(meta["success"], False)
        self.assertEqual(meta["label_source"], "auto: re-grip closed empty")

    def test_loop_refuses_a_face_up_tile_before_pinching(self):
        job, c, _ = run_flip(["m", "c"], mode="hang", auto=True, streaming=STREAMING, back=0.02, **LOOP)
        self.assertFalse(c.torque, job.status)
        import json
        summary = json.loads((Path(job.out) / "loop.json").read_text())
        self.assertIn("not face down", summary["stop_reason"])
        self.assertFalse([kw for cmd, kw in c.calls if cmd == "gripper" and kw.get("torque_limit") == 200])  # never pinched
        meta = json.loads((Path(job.out) / "episodes/001_flip/episode.json").read_text())
        self.assertIs(meta["success"], False)
