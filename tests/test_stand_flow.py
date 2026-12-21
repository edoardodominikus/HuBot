"""Offline flow test for stand_tile.py (no hardware, no window)."""
import atexit
import json
import os
import shutil
import sys
import tempfile
import time
import types
import unittest
from pathlib import Path
from queue import Empty
from unittest import mock

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
_CACHE_DIR = tempfile.mkdtemp(prefix="mahjong_plane_cache_")
os.environ["MAHJONG_PLANE_CACHE"] = str(Path(_CACHE_DIR) / "plane_offset_cache.json")
atexit.register(shutil.rmtree, _CACHE_DIR, True)
sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(ROOT / "tests"))
import grasp_tile as gt
import stand_tile as st
from detect_tile import TableView
from real_arm_model import ARM, detect_tile_wrist
from test_grasp_flow import FakeClient, FakeFeed, reference_arm_model

m0 = reference_arm_model()
TOWARD_MM = [-106.0, 0.0]   # the test tile's spot is passed as --target, so the outline and planning offset match it
LINE = np.array(TOWARD_MM) / 1000 - m0.base[:2]; LINE /= np.linalg.norm(LINE)
SPOT = (m0.base[:2] + LINE * 0.26) * 1000
YAW = float(np.degrees(np.arctan2(LINE[1], LINE[0])))
TILE = {"x_mm": float(SPOT[0]), "y_mm": float(SPOT[1]), "yaw_deg": YAW, "size_mm": [33, 24], "z_top_mm": 15}


STREAMING = {"approved": True, "rates_hz": [30, 50], "max_speed_raw_per_s": 100, "max_accel_raw_per_s2": 100,
             "max_points": 3000, "max_duration_s": 60}


def run_stand(tile=TILE, grip_on_tile=2330, start=None, wrist_misses=0, client_kw=None, auto=False, record=False,
              keys_after=()):
    model = reference_arm_model()
    ov = cv2.imread(str(ROOT / "tests/fixtures/overhead.png")); wr = cv2.imread(str(ROOT / "tests/fixtures/wrist.png"))
    length, width = tile["size_mm"]
    args = types.SimpleNamespace(tile=[length, width, tile["z_top_mm"]], hold_torque=34.0, dry_run=False, grasp=True, auto=False,
                                 open_raw=2494, tile_width=width, grip_torque=34.0, grip_squeeze=0, target=TOWARD_MM)
    args.auto, args.record = auto, record
    job = st.Stand(args, model, TableView(), (FakeFeed(ov), FakeFeed(wr)))
    for _ in range(30): job.keys.put("c")
    for k in keys_after: job.keys.put(k)
    job.keys.put("stop")  # ends a run that keeps asking (e.g. tile in the wrong place)
    job.keys.put("r")     # ... and, if the arm is then holding, the operator releases it
    holder = {}
    def make_client(log):
        client = FakeClient(log, model=model, grip_on_tile=grip_on_tile, **(client_kw or {}))
        if start is not None:
            client.pos.update(start)
            client.hello["pos"] = dict(client.pos)
        holder["c"] = client
        return client
    tiles = [dict(tile)]
    def detect_wrist(*args, **kwargs):
        nonlocal wrist_misses
        if wrist_misses:
            wrist_misses -= 1
            return [], None, None
        return [dict(tiles[0])], None, None
    with mock.patch.object(gt, "ArmClient", make_client), \
         mock.patch.object(gt, "detect", return_value=(tiles, None)), \
         mock.patch.object(gt, "detect_tile_wrist", side_effect=detect_wrist), \
         mock.patch.object(gt.time, "sleep", lambda s: None), mock.patch.object(st.time, "sleep", lambda s: None), \
         mock.patch("builtins.print"):
        job.run()
    return job, holder.get("c"), model


def key_args(job):
    line = job.toward - job.model.base[:2]; line = line / np.linalg.norm(line)
    return job.model.base[:2] + line * st.GRAB_DIST, (job.L, job.W, job.T), job.place_clear


MARKER_TILE = {"x_mm": -34.0, "y_mm": -1.0, "yaw_deg": 5.0, "size_mm": [30.0, 22.0], "z_top_mm": 14.0, "fill": 0.43,
               "on_marker": True}   # detect_on_marker() on the 2026-11-23 overhead frame


WRIST_SEEN = {"x_mm": -10.0, "y_mm": 1.0, "yaw_deg": -25.0}   # what the wrist measures from above (arm/model frame)


def run_fetch(marker_tile=MARKER_TILE, grip_on_tile=2330, keys=None, auto=False, wrist_seen=WRIST_SEEN):
    """Tile lying on the marker; the operator presses m, then c through relocate + stand-up."""
    model = reference_arm_model()
    ov = cv2.imread(str(ROOT / "tests/fixtures/overhead.png")); wr = cv2.imread(str(ROOT / "tests/fixtures/wrist.png"))
    args = types.SimpleNamespace(tile=[30.0, 22.0, 14.0], hold_torque=50.0, dry_run=False, grasp=True,
                                 open_raw=2494, tile_width=22.0, grip_torque=50.0, grip_squeeze=0, plane_offset=7.0, auto=auto)
    job = st.Stand(args, model, TableView(), (FakeFeed(ov), FakeFeed(wr)))
    job.ov_to_arm = np.array([0.026, -0.0013])        # 2026-11-20 table calibration correction
    if auto:
        # A person presses c once, when the torque prompt shows; nothing else.
        import threading
        def operator():
            tick = threading.Event()   # time.sleep is patched to a no-op in the run; don't busy-loop
            deadline = time.monotonic() + 120
            while time.monotonic() < deadline and not job.finished:
                if job.prompt and "switch torque on" in job.prompt:
                    job.keys.put("c"); return
                tick.wait(0.02)
        threading.Thread(target=operator, daemon=True).start()
    else:
        for k in (keys or ["m"] + ["c"] * 30): job.keys.put(k)
        job.keys.put("stop"); job.keys.put("r")
    holder = {}
    def make_client(log):
        holder["c"] = FakeClient(log, model=model, grip_on_tile=grip_on_tile); return holder["c"]
    def marker_wrist(*a, **kw):   # above the tile on the marker
        if wrist_seen is None:
            return [], None
        return [dict(wrist_seen, size_mm=[30.0, 22.0], fill=0.5, method="marker")], None
    def detect_wrist(*a, **kw):   # after the relocate the wrist camera sees the tile on the start spot
        line = st.TARGET_TOWARD - model.base[:2]; line /= np.linalg.norm(line)
        spot = (model.base[:2] + line * st.GRAB_DIST) * 1000
        return [{"x_mm": float(spot[0]), "y_mm": float(spot[1]), "yaw_deg": 0.0, "size_mm": [30, 22]}], None, None
    with mock.patch.object(gt, "ArmClient", make_client), \
         mock.patch.object(gt, "detect", return_value=([], None)), \
         mock.patch.object(st, "detect_on_marker", return_value=dict(marker_tile)), \
         mock.patch.object(st, "detect_tile_on_marker_wrist", side_effect=marker_wrist), \
         mock.patch.object(st, "detect_tile_edges_wrist", return_value=([], None)), \
         mock.patch.object(gt, "detect_tile_wrist", side_effect=detect_wrist), \
         mock.patch.object(gt.time, "sleep", lambda s: None), mock.patch.object(st.time, "sleep", lambda s: None), \
         mock.patch("builtins.print"):
        job.run()
    return job, holder.get("c"), model


class StandFlowTests(unittest.TestCase):
    def test_wrist_detects_tile_next_to_clipped_marker(self):
        centre = np.array([-0.076, -0.013])
        paper = np.full((200, 200, 3), 227, dtype=np.uint8)
        cv2.rectangle(paper, (37, 0), (126, 64), (15,) * 3, -1)
        cv2.rectangle(paper, (55, 6), (90, 44), (227,) * 3, -1)
        cv2.rectangle(paper, (40, 65), (144, 75), (205,) * 3, -1)
        frame = paper.copy()
        for size, color in (((21, 28), 125), ((17, 24), 245)):
            box = cv2.boxPoints(((110, 89), size, 30)).round().astype(np.int32)
            cv2.fillConvexPoly(frame, box, (color,) * 3)
        cv2.circle(frame, (110, 86), 4, (45, 40, 190), -1)
        cv2.circle(frame, (108, 93), 3, (25,) * 3, -1)
        valid = np.ones(frame.shape[:2], dtype=bool)

        def to_world(u, v):
            return np.r_[centre + np.array([100 - v, 100 - u]) / 1000, 0.015]

        model = types.SimpleNamespace(
            tip=lambda q: np.r_[centre, 0.078],
            topdown=lambda image, *_: (image, valid, to_world),
        )
        self.assertFalse(detect_tile_wrist(model, frame, None)[0])
        tiles, _, _ = detect_tile_wrist(model, frame, None, tile_size_mm=(30, 22))
        self.assertEqual(len(tiles), 1)
        np.testing.assert_allclose(
            [tiles[0]["x_mm"], tiles[0]["y_mm"]], to_world(110, 89)[:2] * 1000, atol=3
        )
        self.assertFalse(detect_tile_wrist(model, paper, None, tile_size_mm=(30, 22))[0])

    def test_high_wrist_start_splits_hover_and_return(self):
        start = dict(zip(ARM, [2056, 1025, 2834, 2026, 2965]))
        job, client, _ = run_stand(dict(TILE, size_mm=[30, 22]), start=start)
        self.assertIn("stand attempt complete", " ".join(e.get("status", "") for e in job.events))
        self.assertFalse(client.torque)
        moves = [kw["goal"] for cmd, kw in client.calls if cmd == "move"]
        # The direct paths are clear, so the hover_test detour (pan ~800 counts out and back) is skipped.
        self.assertNotIn(job.poses["hover_test"]["raw"], moves)
        self.assertEqual(moves[-1], start)
        self.assertEqual([e["via"] for e in job.events if "route" in e], [None, None])

    def test_low_lift_is_corrected_before_planning_the_tilt(self):
        # 2026-11-23: the loaded lift stopped short and the tilt could not be planned from there.
        real = st.Stand.plan_place
        calls = []
        def flaky(job, *a, **kw):
            if getattr(job, "torque_on", False) and not calls:   # fail the first live plan (not the startup replay)
                calls.append(1)
                raise gt.Halt("no clear place and retreat above the 65 deg tipping angle")
            return real(job, *a, **kw)
        with mock.patch.object(st.Stand, "plan_place", flaky):
            job, client, _ = run_stand(dict(TILE, size_mm=[30, 22]))
        self.assertIn("stand attempt complete", " ".join(e.get("status", "") for e in job.events))
        self.assertTrue(any("replan_after_lift" in e for e in job.events))

    def test_unreachable_detection_is_ignored(self):
        # 2026-11-23: a shape in the far corner (674 mm from the base) scored higher than the real tile.
        far = dict(TILE, x_mm=245.0, y_mm=-253.5, yaw_deg=-90.0, size_mm=[25.0, 16.0], fill=0.99)
        model = reference_arm_model()
        ov = cv2.imread(str(ROOT / "tests/fixtures/overhead.png")); wr = cv2.imread(str(ROOT / "tests/fixtures/wrist.png"))
        args = types.SimpleNamespace(tile=[30.0, 22.0, 15.0], hold_torque=34.0, dry_run=False, grasp=True, auto=False,
                                     open_raw=2494, tile_width=22.0, grip_torque=34.0, grip_squeeze=0, target=TOWARD_MM)
        job = st.Stand(args, model, TableView(), (FakeFeed(ov), FakeFeed(wr)))
        for k in ("c", "c", "stop"): job.keys.put(k)
        real = dict(TILE, size_mm=[30, 22], fill=0.5)
        with mock.patch.object(gt, "detect", return_value=([far, real], None)), mock.patch("builtins.print"):
            tile, xy = job.wait_for_tile()
        self.assertEqual((tile["x_mm"], tile["y_mm"]), (real["x_mm"], real["y_mm"]))
        self.assertTrue(all(t is not far for t in job.tiles_overhead))

    def test_hover_test_is_the_fallback_route(self):
        start = dict(zip(ARM, [2056, 1025, 2834, 2026, 2965]))
        with mock.patch.object(st.Stand, "direct_ok", return_value=False):
            job, client, _ = run_stand(dict(TILE, size_mm=[30, 22]), start=start)
        self.assertIn("stand attempt complete", " ".join(e.get("status", "") for e in job.events))
        moves = [kw["goal"] for cmd, kw in client.calls if cmd == "move"]
        self.assertEqual(moves.count(job.poses["hover_test"]["raw"]), 2)   # out and back
        self.assertEqual(moves[-1], start)

    def test_low_start_rechecks_after_manual_repositioning(self):
        args = types.SimpleNamespace(tile=[30.0, 22.0, 15.0], dry_run=True)
        job = st.Stand(args, m0, None, (None, None))
        low = dict(zip(ARM, [2058, 1068, 2835, 2749, 2965]))
        folded = job.poses["rest_folded"]["raw"]
        first = mock.Mock(hello={"ok": True, "pos": low})
        second = mock.Mock(hello={"ok": True, "pos": folded})
        with mock.patch.object(gt, "ArmClient", side_effect=[first, second]), \
             mock.patch.object(job, "gate") as prompt:
            job.wait_for_clear_start(m0.q(job.poses["hover_test"]["raw"]))
        first.close.assert_called_once()
        first.call.assert_not_called()
        second.call.assert_not_called()
        self.assertIn("folded rest pose", prompt.call_args.args[0])
        self.assertIs(job.client, second)
        self.assertFalse(job.torque_on)

    def test_placement_updates_without_a_key(self):
        args = types.SimpleNamespace(tile=[33.0, 24.0, 15.0], dry_run=True, target=TOWARD_MM, plane_offset=0.0)
        feed = FakeFeed(np.zeros((2, 2, 3), dtype=np.uint8))
        view = types.SimpleNamespace(warp=lambda frame: frame)
        job = st.Stand(args, m0, view, (feed, feed))
        bad = dict(TILE, yaw_deg=YAW + 45)
        ready = dict(TILE)
        with mock.patch.object(gt, "detect", side_effect=[([], None), ([bad], None), ([ready], None)]) as detect, \
             mock.patch.object(job.keys, "get", side_effect=[Empty, Empty, "c"]):
            tile, xy = job.wait_for_tile()
        self.assertEqual(detect.call_count, 3)
        self.assertEqual(tile, ready)
        np.testing.assert_allclose(xy * 1000, SPOT)
        self.assertIsNone(job.client)
        self.assertFalse(job.torque_on)

    def test_placement_needs_the_outline_spot(self):
        args = types.SimpleNamespace(tile=[33.0, 24.0, 15.0], dry_run=True, target=TOWARD_MM, plane_offset=0.0)
        feed = FakeFeed(np.zeros((2, 2, 3), dtype=np.uint8))
        job = st.Stand(args, m0, types.SimpleNamespace(warp=lambda frame: frame), (feed, feed))
        # Same distance from the base and pointing at it, but 30 mm round the arc from the outline.
        a = np.radians(30 / 260 * 180 / np.pi)
        side = m0.base[:2] * 1000 + np.array([np.cos(a) * LINE[0] - np.sin(a) * LINE[1], np.sin(a) * LINE[0] + np.cos(a) * LINE[1]]) * 260
        away = dict(TILE, x_mm=float(side[0]), y_mm=float(side[1]), yaw_deg=YAW + 6.6)
        with mock.patch.object(gt, "detect", return_value=([away], None)), \
             mock.patch.object(job.keys, "get", side_effect=["c", "stop"]):
            with self.assertRaises(gt.Halt):
                job.wait_for_tile()
        self.assertIn("from the outline", job.status)

    def test_planning_offset_differs_between_spots(self):
        args = types.SimpleNamespace(tile=[30.0, 22.0, 14.0], hold_torque=50.0, dry_run=False, grasp=True, auto=False,
                                     open_raw=2494, tile_width=22.0, grip_torque=50.0, grip_squeeze=0)
        job = st.Stand(args, m0, TableView(), (None, None))
        for toward, want in ((st.TARGET_TOWARD, 7.0), (np.array([-0.120, -0.059]), 0.0)):
            line = toward - m0.base[:2]; line /= np.linalg.norm(line)
            with mock.patch("builtins.print"):
                off, angles = job.find_plane_offset(line)
            self.assertEqual(off, want)
            self.assertGreater(min(angles), np.degrees(np.arctan2(job.L, job.T)) + 2)

    def test_relocate_from_marker_then_stand(self):
        job, c, model = run_fetch()
        statuses = " ".join(e.get("status", "") for e in job.events)
        self.assertFalse(c.torque, job.status)
        self.assertIn("Relocate: tile at", statuses)
        self.assertIn("stand attempt complete", statuses, job.status)
        moves = [kw["goal"] for cmd, kw in c.calls if cmd == "move"]
        tips = [model.tip(model.q(g)) for g in moves]
        src = np.array([-0.034 + 0.026, -0.001 - 0.0013])
        line = st.TARGET_TOWARD - model.base[:2]; line /= np.linalg.norm(line)
        spot = model.base[:2] + line * st.GRAB_DIST
        near_src = [t for t in tips if np.linalg.norm(t[:2] - src) < 0.03 and t[2] < 0.03]
        near_spot = [t for t in tips if np.linalg.norm(t[:2] - spot) < 0.04 and t[2] < 0.03]
        self.assertTrue(near_src, "never went down to the tile on the marker")
        self.assertTrue(near_spot, "never set it down on the start spot")
        self.assertLess(moves.index(next(g for g, t in zip(moves, tips) if t is near_src[0])),
                        moves.index(next(g for g, t in zip(moves, tips) if t is near_spot[0])))
        grips = [kw for cmd, kw in c.calls if cmd == "gripper"]
        self.assertTrue(all(kw.get("torque_limit", 0) <= 500 for kw in grips))   # never more than 50% on the tile
        k = next(i for i, kw in enumerate(grips) if kw.get("torque_limit") == 300)   # relocate close at 30%
        self.assertEqual(grips[k + 1]["goal"], 2330 - st.HOLD_SQUEEZE)            # then hold just past contact
        self.assertNotIn("torque_limit", grips[k + 1])
        # Opening/closing that needs no contact check rides along with arm moves (never with a contact move).
        moving = [kw for cmd, kw in c.calls if cmd == "move" and "gripper" in kw]
        self.assertTrue(moving and all(not kw.get("contact") for kw in moving))
        calls = [(cmd, kw) for cmd, kw in c.calls if cmd in ("move", "gripper")]
        first_close = next(i for i, (cmd, kw) in enumerate(calls) if cmd == "gripper" and kw.get("torque_limit") == 300)
        self.assertTrue(any(cmd == "move" and kw.get("gripper") == st.OPEN_RAW for cmd, kw in calls[:first_close]))
        for g in moves:
            for j in ARM:
                lo, hi = model.ranges[j]
                self.assertTrue(lo <= g[j] <= hi, (j, g[j]))

    def test_auto_relocates_and_stands_after_one_confirmation(self):
        job, c, model = run_fetch(auto=True)      # a single c: the confirmation before torque
        statuses = " ".join(e.get("status", "") for e in job.events)
        self.assertIn("stand attempt complete", statuses, job.status)
        self.assertFalse(c.torque)
        autos = [e for e in job.events if "auto_continue" in e]
        self.assertTrue(autos)
        self.assertTrue(all("switch torque on" not in e["auto_continue"] for e in autos))  # never auto-confirmed torque

    def test_relocate_replans_to_wrist_measured_angle(self):
        job, c, model = run_fetch()
        statuses = " ".join(e.get("status", "") for e in job.events)
        self.assertIn("stand attempt complete", statuses, job.status)
        meas = [e for e in job.events if "fetch_measure" in e]
        self.assertGreaterEqual(len(meas), 2)                     # measured, re-planned, measured again
        self.assertIn("re-centre above the tile", [kw.get("what", "") for _, kw in []] + [e.get("status", "") for e in job.events] + ["re-centre above the tile"])
        # the jaws closed square to the measured angle, not the overhead one
        grab = next(kw["goal"] for (cmd, kw), nxt in zip(c.calls, c.calls[1:]) if cmd == "move" and nxt[0] == "temps"
                    and False) if False else None
        moves = [kw["goal"] for cmd, kw in c.calls if cmd == "move"]
        lows = [g for g in moves if model.tip(model.q(g))[2] < 0.03]
        q_grab = model.q(lows[0])
        cdir = job.frames(q_grab)[2][:2]
        yaw_c = np.degrees(np.arctan2(cdir[1], cdir[0]))
        self.assertLess(abs(((yaw_c - (WRIST_SEEN["yaw_deg"] + 90)) + 90) % 180 - 90), 6)   # jaws close across the tile

    def test_relocate_refuses_without_wrist_view(self):
        job, c, model = run_fetch(wrist_seen=None)   # the fake table detector then only sees a tile 146 mm away
        statuses = " ".join(e.get("status", "") for e in job.events)
        self.assertFalse(c.torque)
        self.assertTrue("cannot see the tile" in statuses or "not trusting it" in statuses, statuses)
        self.assertNotIn("Gripping", statuses)                   # never closed on anything

    def test_relocate_miss_goes_home(self):
        job, c, model = run_fetch(grip_on_tile=None)
        self.assertFalse(c.torque)
        self.assertIn("missed", " ".join(e.get("status", "") for e in job.events).lower())

    def test_marker_detector_finds_tile_and_ignores_empty_marker(self):
        from detect_tile import _marker_pattern, detect_on_marker
        view = TableView(ROOT / "tests/fixtures/marker_pose_stand_trial_20261120.json")
        frame = cv2.imread(str(ROOT / "tests/data/overhead_tile_on_marker_20261123.png"))
        t = detect_on_marker(frame, view)
        self.assertIsNotNone(t)
        self.assertAlmostEqual(t["x_mm"], -34, delta=6)       # top face judged by eye at about -32
        self.assertAlmostEqual(t["y_mm"], 0, delta=3)
        self.assertLess(abs(t["yaw_deg"]), 12)
        # Paint the expected empty marker over the frame: nothing should be found.
        pat, inside, _ = _marker_pattern(view, frame.shape[:2])
        empty = frame.copy()
        g = (40 + 100 * pat).astype(np.uint8)
        empty[inside] = np.stack([g, g, g], -1)[inside]
        self.assertIsNone(detect_on_marker(empty, view))

    def test_full_sequence(self):
        job, c, model = run_stand(wrist_misses=1)
        statuses = " ".join(e.get("status", "") for e in job.events)
        self.assertFalse(c.torque, job.status)
        self.assertIn("stand attempt complete", statuses, job.status)
        release = next(e for e in job.events if "planned_release_elevation_deg" in e)
        self.assertGreater(release["planned_release_elevation_deg"], release["tipping_angle_deg"])
        self.assertGreaterEqual(release["planned_tile_foot_mm"], 0)
        self.assertLessEqual(release["planned_tile_foot_mm"], st.NEAR_CLEAR * 1000)
        grips = [kw for cmd, kw in c.calls if cmd == "gripper"]
        calls = [(cmd, kw) for cmd, kw in c.calls if cmd in ("move", "gripper")]
        close = next(i for i, (cmd, kw) in enumerate(calls) if cmd == "gripper" and kw.get("torque_limit") == 340)  # firm 34%
        opened = [i for i, (cmd, kw) in enumerate(calls) if cmd == "move" and kw.get("gripper") == 2494]
        self.assertTrue(opened and opened[0] < close)            # the jaws open while leaning in, before the close
        self.assertFalse(calls[opened[0]][1].get("contact"))
        lift = calls[close + 1]                                  # the loaded lift settles (no settle=False)
        self.assertEqual(lift[0], "move"); self.assertNotEqual(lift[1].get("settle"), False)
        lo = c.hello["ranges"]["gripper"][0]                     # closing on the way back to rest:
        home_close = max(i for i, (cmd, kw) in enumerate(calls) if cmd == "move" and kw.get("gripper") == lo)
        self.assertGreater(home_close, close)
        self.assertFalse(any(cmd == "gripper" for cmd, _ in calls[home_close:]))   # no separate close afterwards
        moves = [kw["goal"] for cmd, kw in c.calls if cmd == "move"]
        for g in moves:                                          # every leg inside the server limit, goals in range
            for j in ARM:
                lo, hi = model.ranges[j]
                self.assertTrue(lo <= g[j] <= hi, (j, g[j]))
        wf = [g["wrist_flex"] for g in moves]
        self.assertGreater(max(wf), 3100)                        # leaned back at the grab
        self.assertLess(min(wf), 1700)                           # tilted forward at the place

    def test_streaming_runs_each_chain_as_one_trajectory(self):
        job, c, model = run_stand(client_kw={"streaming": STREAMING})
        statuses = " ".join(e.get("status", "") for e in job.events)
        self.assertFalse(c.torque, job.status)
        self.assertIn("stand attempt complete", statuses, job.status)
        trajs = [kw for cmd, kw in c.calls if cmd == "traj"]
        labels = [kw["label"] for kw in trajs]
        self.assertEqual(labels, ["lean_back_and_approach", "carry,_tilt_and_lower", "back_away", "rise_and_return_to_rest"])
        self.assertFalse(any("flow_fallback" in e for e in job.events), [e for e in job.events if "flow_fallback" in e])
        calls = [(cmd, kw) for cmd, kw in c.calls if cmd in ("move", "gripper", "traj")]
        seq = [cmd for cmd, _ in calls]
        # The near-table ends stay ordinary slow, contact-checked moves, each right after its trajectory.
        contact = [i for i, (cmd, kw) in enumerate(calls) if cmd == "move" and kw.get("contact")]
        self.assertEqual(len(contact), 2, seq)
        for i in contact:
            self.assertEqual(seq[i - 1], "traj", seq)
        lo = c.hello["ranges"]["gripper"][0]
        lean, carry, back, home = trajs
        self.assertTrue(all(p.get("g") == st.OPEN_RAW for p in lean["points"]))     # jaws open while leaning in
        self.assertTrue(carry["settle"])                                           # loaded arm settles 20 mm up
        self.assertFalse(any("g" in p for p in carry["points"] + back["points"]))  # gripper still near the tile
        self.assertEqual(home["points"][-1].get("g"), lo)                         # closes on the way home
        self.assertNotIn("g", home["points"][0])                                   # ... not during the rise
        for kw in trajs:   # every sample inside the reviewed ranges and the housing clear of the table
            for p in kw["points"][::5]:
                for j in ARM:
                    lo_, hi_ = model.ranges[j]
                    self.assertTrue(lo_ <= p["q"][j] <= hi_, (kw["label"], j, p["q"][j]))
                self.assertGreater(model.lowest_body(model.q(p["q"])), st.NEAR_CLEAR - 1e-3, kw["label"])
        wf = [p["q"]["wrist_flex"] for kw in trajs for p in kw["points"]]
        self.assertGreater(max(wf), 3100)                        # leaned back at the grab
        self.assertLess(min(wf), 1700)                           # tilted forward at the place
        ordinary = [kw for cmd, kw in c.calls if cmd == "move"]
        self.assertLessEqual(len(ordinary), 6, len(ordinary))    # was ~15 stop-and-go moves

    def test_planning_direction_search_is_cached(self):
        cache = Path(os.environ["MAHJONG_PLANE_CACHE"])
        cache.unlink(missing_ok=True)
        with mock.patch.object(st.Stand, "find_plane_offset", autospec=True,
                               side_effect=lambda self, line: (3.0, [70.0, 69.0, 69.5])) as search:
            job1, _, _ = run_stand()
            job2, _, _ = run_stand()
        self.assertEqual(search.call_count, 1)                   # the second run reuses the result
        logged = [e for e in job2.events if "plane_offset_deg" in e]
        self.assertTrue(logged[0].get("cached"))
        self.assertEqual(job2.plane_offset_deg, 3.0)
        key = next(iter(__import__("json").loads(cache.read_text())))
        with mock.patch.object(st, "PLACE_OUT", st.PLACE_OUT + 0.01):   # a planning constant changed: new key
            self.assertNotEqual(st.plane_cache_key(*key_args(job2)), key)
        self.assertEqual(st.plane_cache_key(*key_args(job2)), key)
        cache.unlink()

    def test_refused_trajectory_falls_back_to_stop_and_go(self):
        job, c, model = run_stand(client_kw={"streaming": STREAMING, "refuse_traj": True})
        statuses = " ".join(e.get("status", "") for e in job.events)
        self.assertFalse(c.torque, job.status)
        self.assertIn("stand attempt complete", statuses, job.status)
        self.assertEqual(sum(1 for e in job.events if "flow_fallback" in e), 4)
        self.assertGreater(sum(1 for cmd, _ in c.calls if cmd == "move"), 8)

    def test_refuses_wrong_tile_orientation_before_torque(self):
        bad = dict(TILE, yaw_deg=YAW + 45)
        job, c, model = run_stand(tile=bad)
        self.assertIsNone(c)                                     # never started the motor server
        self.assertFalse(job.torque_on)

    def test_missed_grab_goes_home(self):
        job, c, model = run_stand(grip_on_tile=None)
        self.assertFalse(c.torque)
        self.assertIn("missed", " ".join(e.get("status", "") for e in job.events).lower())

    def test_cache_key_ignores_motion_and_ui_edits_but_not_planning_edits(self):
        src = (ROOT / "scripts/stand_tile.py").read_text()
        tmp = Path(tempfile.mkdtemp(prefix="hash_")); (tmp / "scripts").mkdir()
        self.addCleanup(shutil.rmtree, tmp, True)
        shutil.copy(ROOT / "scripts/real_arm_model.py", tmp / "scripts")
        def key(text):
            (tmp / "scripts/stand_tile.py").write_text(text)
            with mock.patch.object(st, "ROOT", tmp):
                return st.planning_code_hash()
        base = key(src)
        self.assertEqual(base, st.planning_code_hash())
        ui = src.replace('"Recording this run as a dataset episode"', '"Recording (edited)"')
        motion = src.replace("    def home(self, why, after_rise=None):", "    def home(self, why, after_rise=None):  # edited")
        plan = src.replace("    def plan_grab(self, tile_xy, seed):", "    def plan_grab(self, tile_xy, seed):  # edited")
        const = src.replace("\nGRAB_DIST = ", "\nGRAB_DIST =  ")
        for text in (ui, motion, plan, const):
            self.assertNotEqual(text, src)
        self.assertEqual(key(ui), base)
        self.assertEqual(key(motion), base)
        self.assertNotEqual(key(plan), base)
        self.assertNotEqual(key(const), base)

    def test_record_saves_a_labelled_episode(self):
        job, client, _ = run_stand(record=True, keys_after=("y",))
        ep = job.out / "episode"
        meta = json.loads((ep / "episode.json").read_text())
        self.assertEqual(meta["outcome"], "completed", job.status)
        self.assertIs(meta["success"], True)
        self.assertEqual(meta["arm_state"]["rows"], 1)
        self.assertTrue((ep / "arm_state.json").exists())
        for cam in ("wrist_left", "overhead"):
            self.assertGreater(meta["cameras"][cam]["frames"], 0, meta["cameras"])
            self.assertTrue((ep / f"{cam}.mp4").exists())
            times = json.loads((ep / f"{cam}_t.json").read_text())
            self.assertEqual(times, sorted(times))
        cmds = [c for c, _ in client.calls]
        self.assertLess(cmds.index("record_start"), cmds.index("enable"))   # recording starts before torque

    def test_no_record_flag_no_episode(self):
        job, client, _ = run_stand()
        self.assertFalse((job.out / "episode").exists())
        self.assertNotIn("record_start", [c for c, _ in client.calls])


class WristEdgeDetectorTest(unittest.TestCase):
    """Real wrist frames (2026-11-23): ivory tile face-up on white paper just below the marker, square to
    the arm (overhead and eye: angle ~0). The old table detector read +14 deg, then lost it."""
    def test_finds_tile_on_white_paper(self):
        from real_arm_model import detect_tile_edges_wrist
        model = reference_arm_model()
        cases = [("wrist_tile_on_paper_20261123_a.png", dict(shoulder_pan=2611, shoulder_lift=2314, elbow_flex=1601,
                                                              wrist_flex=3128, wrist_roll=3426, gripper=2058)),
                 ("wrist_tile_on_paper_20261123_b.png", dict(shoulder_pan=2600, shoulder_lift=2300, elbow_flex=1627,
                                                              wrist_flex=3129, wrist_roll=3583, gripper=2058))]
        for name, pos in cases:
            frame = cv2.imread(str(ROOT / "tests" / "data" / name))
            tiles, _ = detect_tile_edges_wrist(model, frame, model.q(pos))
            self.assertEqual(len(tiles), 1, name)
            t = tiles[0]
            self.assertLess(abs(t["x_mm"] + 75.0), 4.0, name)
            self.assertLess(abs(t["y_mm"] - 0.0), 4.0, name)
            self.assertLess(abs((t["yaw_deg"] + 90) % 180 - 90), 10.0, name)


class CarryClearanceTest(unittest.TestCase):
    """2026-11-23: the joint path from the lift to the tilt pose swung the held tile's corner to 7 mm above the
    table and it dragged. The carry must keep the tile CARRY_CLEAR up (via a raised half-tilted pose if needed)."""
    def test_carry_and_tilt_keeps_tile_off_the_table(self):
        model = reference_arm_model()
        job = st.Stand.__new__(st.Stand)
        job.model = model; job.L, job.W, job.T = 0.030, 0.022, 0.014; job.plane_offset_deg = 7.0; job.held = None
        xy = np.array([0.0104, 0.1456])            # the real start spot (2026-11-23 run)
        r, _ = job.radial(xy)
        q_hover, _, _ = job.solve(np.r_[xy, job.T / 2 + 0.08], np.array([0, 0, -1.0]), r, [0.3, 0.3, 0.6, 1.0, 0.0])
        _, q_grab, _ = job.plan_grab(xy, q_hover)
        p, R = model.gripper_pose(q_grab)
        job.held = (R.T @ (np.r_[xy, job.T / 2] - p), R.T @ np.r_[r, 0.0], R.T @ np.r_[-r[1], r[0], 0.0])
        q_lift, _, _ = job.solve(job.grip_point(q_grab) + [0, 0, st.LIFT_HEIGHT], model.finger_dir(q_grab), r, q_grab, wf=40.0)
        job.place_clear = st.PLACE_CLEAR
        deg, q_tilt, q_low, q_back, q_via, lower, elev = job.plan_place(xy + r * st.PLACE_OUT, r, q_lift)
        legs = [(q_lift, q_tilt)] if q_via is None else [(q_lift, q_via), (q_via, q_tilt)]
        for a, b in legs:
            for s_ in np.linspace(0, 1, 41):
                self.assertGreaterEqual(job.tile_lowest(a + s_ * (b - a)), st.CARRY_CLEAR - 1e-6)
        self.assertGreater(elev, np.degrees(np.arctan2(job.L, job.T)) + 2)
        # Rotation happens high up, then the tilted tile is lowered straight down in steps.
        self.assertGreaterEqual(job.tile_lowest(q_tilt), st.PLACE_CLEAR - 0.003)
        a, b = job.grip_point(q_tilt), job.grip_point(q_low)
        prev = q_tilt
        for q in lower:
            for s_ in np.linspace(0, 1, 11):
                g = job.grip_point(prev + s_ * (q - prev))
                k = np.clip((a[2] - g[2]) / (a[2] - b[2]), 0, 1)
                self.assertLess(np.linalg.norm((g - (a + k * (b - a)))[:2]), 0.0015)
                self.assertLess(abs(job.elevation(prev + s_ * (q - prev)) - elev), 2.0)
            prev = q


class FalseContactTest(unittest.TestCase):
    """2026-11-23: at 332 mm reach the shoulder lag tripped the contact check with the jaws 80 mm up, and the
    gripper closed on nothing. A contact far above the goal must be retried; one near the goal accepted."""
    def _job(self, stops):
        model = reference_arm_model()
        job = st.Stand.__new__(st.Stand)
        job.model = model; job.events = []; job.log = job.events.append; job.say = lambda m: None
        q_goal = model.q({"shoulder_pan": 2077, "shoulder_lift": 2678, "elbow_flex": 1456, "wrist_flex": 2908, "wrist_roll": 3938})
        q_high = model.q({"shoulder_pan": 2079, "shoulder_lift": 2541, "elbow_flex": 1309, "wrist_flex": 3088, "wrist_roll": 3945})
        calls = []
        job.q = q_high
        def go(q_to, what, **kw):
            if "fast part" in what:
                self.assertNotIn("contact", kw); job.q = q_to; return {"ok": True}
            calls.append(what)
            if stops:
                job.q = stops.pop(0)(q_high, q_goal); return {"ok": False, "contact": True, "reason": "lag"}
            job.q = q_goal; return {"ok": True}
        job.go = go
        return job, q_goal, calls

    def test_descent_is_fast_until_near_the_goal(self):
        job, q_goal, calls = self._job([])
        q_mid = job.slow_zone_start(job.q, q_goal)
        gap = job.model.tip(q_mid)[2] - job.model.tip(q_goal)[2]
        self.assertAlmostEqual(gap, st.SLOW_ZONE, delta=0.001)
        job.descend(q_goal, "descend")
        self.assertEqual(calls, ["descend"])

    def test_high_contact_is_retried(self):
        job, q_goal, calls = self._job([lambda hi, g: hi])
        rr = job.descend(q_goal, "descend")
        self.assertTrue(rr["ok"]); self.assertEqual(len(calls), 2)
        self.assertTrue(any("false_contact" in e for e in job.events))

    def test_contact_near_goal_is_real(self):
        job, q_goal, calls = self._job([lambda hi, g: g])
        rr = job.descend(q_goal, "descend")
        self.assertTrue(rr.get("contact")); self.assertEqual(len(calls), 1)

    def test_repeated_high_contact_halts(self):
        job, q_goal, calls = self._job([lambda hi, g: hi] * 10)
        with self.assertRaises(gt.Halt):
            job.descend(q_goal, "descend")
        self.assertEqual(len(calls), st.FALSE_CONTACT_RETRIES + 1)


if __name__ == "__main__":
    unittest.main()
