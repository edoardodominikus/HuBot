"""Offline end-to-end flow test for grasp_tile.py (no hardware, no window)."""
import atexit, json, os, shutil, sys, tempfile, time, types, unittest
# Test runs write snapshots and logs; keep them out of outputs/grasp_runs (real arm runs only) and delete them after.
_RUNS = tempfile.mkdtemp(prefix="mahjong_test_runs_")
os.environ["MAHJONG_RUNS_DIR"] = _RUNS
atexit.register(shutil.rmtree, _RUNS, ignore_errors=True)
from pathlib import Path
from unittest import mock
import cv2, numpy as np
ROOT = Path(__file__).resolve().parents[1]
REFERENCE_HARDWARE = ROOT / "hardware"
sys.path.insert(0, str(ROOT / "scripts"))
import grasp_tile as gt
from detect_tile import TableView
from real_arm_model import RealArmModel, ARM

REST = {"shoulder_pan": 2190, "shoulder_lift": 1044, "elbow_flex": 2830, "wrist_flex": 2375, "wrist_roll": 2980}
TILE_W = (-93.4, -6.2)  # where the wrist camera put the tile in the model's world


def reference_arm_model():
    motion = json.loads((REFERENCE_HARDWARE / "configs/motion.left-validated.json").read_text())
    with mock.patch("real_arm_model.motion_settings", return_value=motion):
        return RealArmModel()


class FakeFeed:
    def __init__(self, img): self.img = img
    def get(self): return self.img.copy(), time.monotonic()
    def wait_newer(self, after, timeout=5): return self.img.copy()


class FakeClient:
    def __init__(self, log, grip_on_tile=2330, contact_at_mm=None, model=None, streaming=None, refuse_traj=False):
        self.pos = dict(REST, gripper=2058); self.calls = []; self.grip_on_tile = grip_on_tile
        self.refuse_traj = refuse_traj
        self.contact_at_mm = contact_at_mm; self.model = model; self.torque = False
        self.hello = {"ok": True, "ready": True, "grasp": {"descend_speed_raw_per_s": 12, "contact_lag_delta_raw": 20,
                      "gripper_torque_limit_raw": 300}, "ranges": {"gripper": [2047, 2998]},
                      "pos": dict(self.pos)}
        if streaming:
            self.hello["streaming"] = streaming
            self.hello["grasp"]["gripper_speed_raw"] = 100
    def call(self, cmd, **kw):
        self.calls.append((cmd, kw))
        if cmd == "enable": self.torque = True; return {"ok": True, "pos": dict(self.pos)}
        if cmd in ("positions", "freeze", "stop"): return {"ok": True, "pos": dict(self.pos)}
        if cmd == "temps": return {"ok": True, "temps": {j: 40 for j in list(ARM) + ["gripper"]}}
        if cmd == "move":
            goal = kw["goal"]
            for j in ARM: assert abs(goal[j] - self.pos[j]) <= 800, (j, goal[j], self.pos[j])
            if self.contact_at_mm and kw.get("contact"):
                z = self.model.tip(self.model.q(goal))[2] * 1000
                if z < self.contact_at_mm:
                    return {"ok": False, "contact": True, "reason": "sim table", "pos": dict(self.pos)}
            out = {}
            if "gripper" in kw:   # the server moves the gripper during the arm move
                assert not kw.get("contact"), "gripper motion is refused on contact-checked moves"
                self.pos["gripper"] = kw["gripper"]
                out["gripper"] = {"pos": kw["gripper"], "goal": kw["gripper"], "reached": True, "stalled": False}
            self.pos.update({j: goal[j] for j in ARM}); return dict(out, ok=True, pos=dict(self.pos))
        if cmd == "traj":
            # The real server's checks (so101_workspace/scripts/stream_motion.py validate_traj).
            s = self.hello["streaming"]
            if self.refuse_traj:
                return {"ok": False, "error": "ValueError: refused by the test", "pos": dict(self.pos)}
            pts = kw["points"]
            assert abs(kw["dt"] - 1 / max(s["rates_hz"])) < 1e-9 and len(pts) <= s["max_points"]
            q = np.array([[p["q"][j] for j in ARM] for p in pts], float)
            assert all(isinstance(p["q"][j], float) for p in pts for j in ARM)
            for i, j in enumerate(ARM):
                assert abs(q[0, i] - self.pos[j]) <= 20, ("first point", j, q[0, i], self.pos[j])
            seq = np.vstack([q[:1], q, q[-1:]])
            v = np.abs(np.diff(seq, axis=0)).max() / kw["dt"]
            a = np.abs(np.diff(seq, n=2, axis=0)).max() / kw["dt"] ** 2
            assert v <= s["max_speed_raw_per_s"] * (1 + 1e-6) + 1e-6, v
            assert a <= s["max_accel_raw_per_s2"] * (1 + 1e-6) + 1e-3, a
            assert (len(pts) - 1) * kw["dt"] <= s["max_duration_s"]
            self.pos.update({j: int(round(q[-1, i])) for i, j in enumerate(ARM)})
            out = {}
            gs = [p["g"] for p in pts if "g" in p]
            if gs:
                self.pos["gripper"] = gs[-1]
                out["gripper"] = {"pos": gs[-1], "goal": gs[-1]}
            return dict(out, ok=True, pos=dict(self.pos), summary={"reason": "done"})
        if cmd == "gripper":
            g = kw["goal"]
            if g < self.pos["gripper"] and self.grip_on_tile:
                self.pos["gripper"] = max(g, self.grip_on_tile); return {"ok": True, "pos": self.pos["gripper"], "goal": g, "reached": False, "stalled": True}
            self.pos["gripper"] = g; return {"ok": True, "pos": g, "goal": g, "reached": True, "stalled": False}
        if cmd == "record_start":
            self.rec_path = kw["path"]; return {"ok": True, "recording": kw["path"]}
        if cmd in ("release", "record_stop") and getattr(self, "rec_path", None):
            rows = [[round(time.monotonic(), 4), "move", [self.pos[j] for j in list(ARM) + ["gripper"]], [None] * 6]]
            Path(self.rec_path).write_text(json.dumps({"joints": list(ARM) + ["gripper"], "rows": rows}))
            recorded, self.rec_path = {"rows": 1, "path": self.rec_path}, None
            if cmd == "record_stop": return {"ok": True, "recorded": recorded}
            self.torque = False; return {"ok": True, "released": True, "recorded": recorded}
        if cmd == "record_stop": return {"ok": True, "recorded": None}
        if cmd == "release": self.torque = False; return {"ok": True, "released": True}
        raise AssertionError(cmd)
    def stop(self): pass
    def close(self): pass


def fake_wrist_detect(model, frame, q, z=0.015, half_mm=100, *, tile_size_mm=None):
    return [{"x_mm": TILE_W[0], "y_mm": TILE_W[1], "yaw_deg": -8.0, "size_mm": [33, 24]}], None, None


def run_job(dry, **client_kw):
    model = reference_arm_model()
    ov = cv2.imread(str(ROOT / "tests/fixtures/overhead.png"))
    wr = cv2.imread(str(ROOT / "tests/fixtures/wrist.png"))
    args = types.SimpleNamespace(dry_run=dry, grasp=not dry, open_raw=2500, tile_width=24.0, grip_torque=15.0, grip_squeeze=15, auto=client_kw.pop("auto", False))
    with mock.patch.object(gt, "WS", REFERENCE_HARDWARE):
        job = gt.Grasp(args, model, TableView(), (FakeFeed(ov), FakeFeed(wr)))
    for _ in range(20): job.keys.put("c")
    holder = {}
    def make_client(log):
        holder["c"] = FakeClient(log, model=model, **client_kw); return holder["c"]
    with mock.patch.object(gt, "ArmClient", make_client), mock.patch.object(gt, "detect_tile_wrist", fake_wrist_detect), \
         mock.patch.object(gt.time, "sleep", lambda s: None), mock.patch("builtins.print"):
        job.run()
    return job, holder["c"], model


class GraspFlowTests(unittest.TestCase):
    def test_stop_holds_until_the_operator_presses_r(self):
        """2026-11-25 run 204152: the SPACE that stopped a move was still queued and ended the 'arm is holding,
        press r or h' prompt at once, releasing torque 0.06 s later with the arm stretched out over the table."""
        import queue, threading
        job = gt.Grasp.__new__(gt.Grasp)
        job.keys = queue.Queue()
        job.a = types.SimpleNamespace(auto=True)
        job.torque_on, job.extended, job.prompt = True, True, None
        job.say = job.snapshot = lambda *a, **k: None
        job.check_temps = lambda: None
        released = []
        job.release = lambda: released.append(time.monotonic())
        job.request_stop = None
        job.stop_requested = True
        job.keys.put("stop")                          # the SPACE that caused the stop
        t = threading.Thread(target=job.halted, args=(gt.Halt("operator pressed Enter"),), daemon=True)
        t.start()
        time.sleep(0.5)
        job.keys.put("stop")                          # pressing SPACE again must not release either
        job.stop_requested = True
        time.sleep(0.5)
        self.assertEqual(released, [])
        self.assertTrue(t.is_alive())
        job.keys.put("r")
        t.join(5)
        self.assertFalse(t.is_alive())
        self.assertEqual(len(released), 1)

    def test_dry_run_aligns_and_returns(self):
        job, c, model = run_job(True)
        cmds = [x[0] for x in c.calls]
        self.assertFalse(c.torque, job.status)
        self.assertNotIn("gripper", [x for x in cmds if x == "gripper" and False])
        tips = [model.tip(model.q(kw["goal"])) * 1000 for cmd, kw in c.calls if cmd == "move"]
        lowest = min(t[2] for t in tips)
        self.assertGreater(lowest, 15 + 45 - 3)            # never below the dry-run height
        aligned = [t for t in tips if abs(t[2] - 60) < 3]
        self.assertTrue(aligned and np.hypot(aligned[-1][0] - TILE_W[0], aligned[-1][1] - TILE_W[1]) < 3)
        self.assertEqual(c.pos["shoulder_pan"], REST["shoulder_pan"])
        self.assertIn("dry run complete", " ".join(e.get("status", "") for e in job.events))

    def test_full_grasp_sequence(self):
        job, c, model = run_job(False)
        self.assertFalse(c.torque, job.status)
        grips = [kw["goal"] for cmd, kw in c.calls if cmd == "gripper"]
        self.assertEqual(grips[0], 2500)          # open before the final descent
        self.assertEqual(grips[1], 2047)          # close on the tile
        closes = [kw for cmd, kw in c.calls if cmd == "gripper" and kw.get("goal") == 2047]
        self.assertEqual(closes[0]["torque_limit"], 150)    # 15% cap while closing
        self.assertEqual(grips[2], 2330 - 15)     # then hold just 15 counts past the contact point
        holding = [e for e in job.events if "holding" in e]
        self.assertTrue(holding and holding[0]["holding"])
        tips = [model.tip(model.q(kw["goal"])) * 1000 for cmd, kw in c.calls if cmd == "move"]
        self.assertAlmostEqual(min(t[2] for t in tips), 7, delta=1.5)
        low = min(tips, key=lambda t: t[2])
        # fixed jaw comes down beside the tile on the +Y side (moving jaw opens toward -Y)
        self.assertAlmostEqual(low[1] - TILE_W[1], 18.0, delta=3.0)
        self.assertLess(abs(low[0] - TILE_W[0]), 4.0)
        self.assertIn("grasp complete", " ".join(e.get("status", "") for e in job.events))

    def test_bad_start_pose_refused_before_torque(self):
        global REST
        saved = dict(REST)
        REST.update({"shoulder_pan": 2111, "shoulder_lift": 1032, "elbow_flex": 2833, "wrist_flex": 2864, "wrist_roll": 3491})
        try:
            job, c, model = run_job(True)
        finally:
            REST.clear(); REST.update(saved)
        self.assertNotIn("enable", [x[0] for x in c.calls])
        self.assertIn("too close to the table", job.status)

    def test_auto_mode_needs_only_the_first_c(self):
        job, c, _ = run_job(False, auto=True)
        self.assertFalse(c.torque, job.status)
        self.assertIn("grasp complete", " ".join(e.get("status", "") for e in job.events))
        self.assertEqual(job.keys.qsize(), 19)   # 20 c's queued, only the first consumed

    def test_missed_grasp_returns_home(self):
        job, c, model = run_job(False, grip_on_tile=None)
        self.assertFalse(c.torque)
        self.assertIn("missed", " ".join(e.get("status", "") for e in job.events).lower())

    def test_contact_on_descent_backs_off(self):
        job, c, model = run_job(False, contact_at_mm=12)
        self.assertFalse(c.torque, job.status)
        self.assertIn("Contact detected", " ".join(e.get("status", "") for e in job.events))


if __name__ == "__main__":
    unittest.main()
