"""Offline tests for the grasp motor server. No hardware."""
import io
import json
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import arm_server as srv
import move_pose as mp
from test_move_pose import CAL, HOVER, PROFILE, REST, SimBus

ARM = mp.ARM
GRASP = {"approved": True, "gripper_torque_limit_raw": 300, "descend_speed_raw_per_s": 12, "contact_lag_delta_raw": 20}
FULL = dict(PROFILE, grasp=GRASP, validated_ranges_raw=dict(PROFILE["validated_ranges_raw"], gripper=[2047, 2998]))


class GripBus(SimBus):
    def __init__(self, pos, gripper=2058, tile_at=None, **kw):
        super().__init__(pos, **kw)
        self.reg["gripper"] = {"Present_Position": gripper, "Goal_Position": gripper, "Torque_Enable": 0,
                               "Operating_Mode": 0, "Torque_Limit": 500, "Acceleration": 0, "Goal_Speed": 0}
        self.tile_at = tile_at  # gripper raw where the jaws meet the tile when closing
        self.block = None       # (joint, raw) a hard stop, e.g. the table

    def tick(self, dt):
        super().tick(dt)
        g = self.reg["gripper"]
        if g["Torque_Enable"]:
            nxt = g["Present_Position"] + max(-5, min(5, g["Goal_Position"] - g["Present_Position"]))
            if self.tile_at and g["Goal_Position"] < g["Present_Position"]:
                nxt = max(nxt, self.tile_at)
            g["Present_Position"] = nxt
        if self.block:
            j, limit = self.block
            self.reg[j]["Present_Position"] = max(self.reg[j]["Present_Position"], limit)


class FakeReader:
    """Feeds command lines; a 'stop' can be made to appear after N polls while moving."""
    def __init__(self, lines, stop_after_polls=None):
        self.lines, self.polls, self.stop_after = list(lines), 0, stop_after_polls
    def ready(self, timeout=0.0):
        self.polls += 1
        if self.stop_after is not None and self.polls >= self.stop_after:
            self.lines.insert(0, json.dumps({"cmd": "stop"}) + "\n")
            self.stop_after = None
            return True
        return False
    def readline(self):
        return self.lines.pop(0) if self.lines else ""


def run(bus, cmds, stop_after=None):
    g, rng = srv.check_grasp(FULL)
    mj, ranges = mp.check_profile(FULL, CAL)
    arm = mp.Arm(bus, FULL, mj, ranges, clock=lambda: bus.t, sleep=bus.tick)
    grip = srv.Gripper(bus, FULL, g["gripper_torque_limit_raw"], rng, clock=lambda: bus.t, sleep=bus.tick)
    out = io.StringIO()
    lines = [json.dumps(dict(c, id=i + 1)) + "\n" for i, c in enumerate(cmds)]
    with mock.patch.object(srv, "OUT", out), mock.patch.object(srv, "read_status", lambda b, j, r: bus.read(j, r)), \
            mock.patch.object(mp, "read_status", lambda b, j, r: bus.read(j, r)), mock.patch("builtins.print"):
        srv.serve(arm, grip, g, stream=FakeReader(lines, stop_after))
    return [json.loads(l) for l in out.getvalue().splitlines()], arm, grip


def run_arm_only(bus, cmds):
    """The server as main() builds it for an arm with no approved grasp section."""
    prof = {k: v for k, v in FULL.items() if k != "grasp"}
    mj, ranges = mp.check_profile(prof, CAL)
    arm = mp.Arm(bus, prof, mj, ranges, clock=lambda: bus.t, sleep=bus.tick)
    grip = srv.Gripper(bus, prof, 1, tuple(prof["validated_ranges_raw"]["gripper"]), clock=lambda: bus.t,
                       sleep=bus.tick, disabled=True)
    out = io.StringIO()
    lines = [json.dumps(dict(c, id=i + 1)) + "\n" for i, c in enumerate(cmds)]
    with mock.patch.object(srv, "OUT", out), mock.patch.object(srv, "read_status", lambda b, j, r: bus.read(j, r)), \
            mock.patch.object(mp, "read_status", lambda b, j, r: bus.read(j, r)), mock.patch("builtins.print"):
        srv.serve(arm, grip, None, stream=FakeReader(lines))
    return [json.loads(l) for l in out.getvalue().splitlines()]


class ArmOnlyTests(unittest.TestCase):
    """2026-11-25: the right arm has no grasp section yet; the server must still run its arm, gripper unpowered."""

    def test_arm_moves_and_the_gripper_is_never_powered_or_written(self):
        bus = GripBus(REST, gripper=2058)
        replies = run_arm_only(bus, [{"cmd": "enable"}, {"cmd": "move", "goal": HOVER}, {"cmd": "positions"},
                                     {"cmd": "gripper", "goal": 2300}, {"cmd": "move", "goal": REST, "gripper": 2300},
                                     {"cmd": "move", "goal": HOVER, "speed": 12,
                                      "contact": {"joints": ["shoulder_lift"], "delta": 20}},
                                     {"cmd": "release"}])
        ok = [r["ok"] for r in replies]
        self.assertEqual(ok, [True, True, True, False, False, False, True], replies)
        self.assertIn("not approved", replies[3]["reason"])
        self.assertIn("not approved", replies[4]["reason"])
        self.assertIn("grasp section", replies[5]["error"])
        self.assertEqual(replies[2]["pos"]["gripper"], 2058)                       # still read
        self.assertEqual(bus.reg["gripper"]["Torque_Enable"], 0)
        self.assertFalse([w for w in bus.writes if w[1] == "gripper"], "nothing may be written to the gripper")
        self.assertLessEqual(max(abs(replies[1]["pos"][j] - HOVER[j]) for j in ARM), 10)

    def test_enable_refuses_a_powered_gripper_it_is_not_approved_to_drive(self):
        bus = GripBus(REST, gripper=2058)
        bus.reg["gripper"]["Torque_Enable"] = 1
        replies = run_arm_only(bus, [{"cmd": "enable"}])
        self.assertFalse(replies[0]["ok"])
        self.assertIn("not approved", replies[0]["error"])


class ServerTests(unittest.TestCase):
    def test_read_retries_a_lone_timeout_and_reports_it(self):
        # 2026-11-25 runs 17:51 and 21:04: one late reply at torque-on stopped the run; the next read worked.
        import common
        class Conn:
            def __init__(self, fails): self.fails, self.calls = fails, 0
            def read_register_with_error(self, mid, reg, retries=0):
                self.calls += 1
                if self.calls <= self.fails:
                    raise RuntimeError("Operation timed out")
                return 0, 0
        bus = mock.Mock(); bus.motors = {"shoulder_pan": mock.Mock(id=1)}
        bus._connected_bus = Conn(1)
        err = io.StringIO()
        with mock.patch("sys.stderr", err):
            self.assertEqual(common.read_status(bus, "shoulder_pan", "Torque_Enable"), 0)
        self.assertIn("shoulder_pan (id 1) Torque_Enable read failed", err.getvalue())
        bus._connected_bus = Conn(3)
        with mock.patch("sys.stderr", io.StringIO()), \
                self.assertRaisesRegex(RuntimeError, r"shoulder_pan \(id 1\): reading Torque_Enable failed 3 times"):
            common.read_status(bus, "shoulder_pan", "Torque_Enable")
        bus._connected_bus = Conn(0)
        bus._connected_bus.read_register_with_error = lambda *a, **k: (0, 0x20)
        with self.assertRaisesRegex(RuntimeError, "status 0x20"):   # alarms are never retried away
            common.read_status(bus, "shoulder_pan", "Torque_Enable")

    def test_gripper_speed_is_its_own_setting(self):
        # 2026-11-23: operator approved grasp.gripper_speed_raw 100; single-joint speed_raw stays 50.
        g, rng = srv.check_grasp(dict(FULL, grasp=dict(GRASP, gripper_speed_raw=100)))
        bus = GripBus(REST)
        grip = srv.Gripper(bus, FULL, g["gripper_torque_limit_raw"], rng, clock=lambda: bus.t, sleep=bus.tick,
                           speed=g.get("gripper_speed_raw"))
        with mock.patch.object(srv, "read_status", lambda b, j, r: bus.read(j, r)):
            grip.enable()
        self.assertEqual(bus.reg["gripper"]["Goal_Speed"], 100)
        self.assertEqual(FULL["speed_raw"], PROFILE["speed_raw"])
        for bad in (0, 151, 100.0, "100"):
            with self.assertRaisesRegex(ValueError, "gripper_speed_raw"):
                srv.check_grasp(dict(FULL, grasp=dict(GRASP, gripper_speed_raw=bad)))
        # Without the setting the gripper keeps the single-joint speed.
        grip2 = srv.Gripper(GripBus(REST), FULL, 300, rng)
        self.assertEqual(grip2.speed, FULL["speed_raw"])

    def test_live_profile_passes_checks(self):
        live = json.loads((Path(__file__).resolve().parents[1] / "configs/motion.json").read_text())
        g, _ = srv.check_grasp(live)
        self.assertEqual(g["gripper_speed_raw"], 100)
        self.assertEqual(live["multi_joint"]["max_speed_raw_per_s"], 100)
        self.assertLessEqual(live["multi_joint"]["max_speed_raw_per_s"] * mp.SMOOTHSTEP_PEAK, live["multi_joint"]["servo_speed_raw"])

    def test_move_with_gripper_runs_both(self):
        bus = GripBus(REST, gripper=2058)
        replies, arm, grip = run(bus, [{"cmd": "enable"}, {"cmd": "move", "goal": HOVER, "gripper": 2300},
                                       {"cmd": "release"}])
        self.assertTrue(all(r["ok"] for r in replies), replies)
        self.assertTrue(replies[1]["gripper"]["reached"])
        self.assertLessEqual(abs(replies[1]["pos"]["gripper"] - 2300), 10)
        self.assertLessEqual(max(abs(replies[1]["pos"][j] - HOVER[j]) for j in ARM), 10)

    def test_recording_keeps_every_read_and_is_written_on_release(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            path = str(Path(d) / "arm_state.json")
            bus = GripBus(REST, gripper=2058)
            replies, arm, grip = run(bus, [{"cmd": "record_start", "path": path}, {"cmd": "enable"},
                                           {"cmd": "move", "goal": HOVER, "gripper": 2300}, {"cmd": "release"}])
            self.assertTrue(all(r["ok"] for r in replies), replies)
            self.assertEqual(replies[-1]["recorded"]["path"], path)
            rec = json.loads(Path(path).read_text())
        self.assertEqual(rec["joints"], list(ARM) + ["gripper"])
        srcs = {r[1] for r in rec["rows"]}
        self.assertEqual(srcs, {"move", "grip"})
        times = [r[0] for r in rec["rows"]]
        self.assertEqual(times, sorted(times))
        last_move = [r for r in rec["rows"] if r[1] == "move"][-1]
        self.assertLessEqual(max(abs(last_move[2][i] - HOVER[j]) for i, j in enumerate(ARM)), 10)
        self.assertEqual(last_move[3][:5], [HOVER[j] for j in ARM])          # commanded goal
        self.assertIn(2300, [r[3][5] for r in rec["rows"] if r[1] == "grip"])  # gripper goal
        self.assertIsNone(arm.recorder)

    def test_record_path_must_be_absolute_json_in_existing_dir(self):
        for bad in ("rel.json", "/nonexistent-dir-xyz/a.json", "/tmp/a.txt"):
            replies, arm, _ = run(GripBus(REST), [{"cmd": "record_start", "path": bad}])
            self.assertFalse(replies[0]["ok"])
            self.assertIsNone(arm.recorder)

    def test_record_stop_without_recording_is_harmless(self):
        replies, _, _ = run(GripBus(REST), [{"cmd": "record_stop"}])
        self.assertTrue(replies[0]["ok"])
        self.assertIsNone(replies[0]["recorded"])

    def test_gripper_not_allowed_on_contact_moves(self):
        bus = GripBus(REST, gripper=2058)
        replies, _, _ = run(bus, [{"cmd": "enable"},
                                  {"cmd": "move", "goal": HOVER, "gripper": 2300,
                                   "contact": {"joints": ["shoulder_lift"], "delta": 20}}])
        self.assertFalse(replies[1]["ok"])
        self.assertIn("contact-checked", replies[1]["error"])
        self.assertEqual(bus.reg["gripper"]["Goal_Position"], 2058)

    def test_stop_during_move_also_stops_gripper(self):
        bus = GripBus(REST, gripper=2058)
        replies, _, _ = run(bus, [{"cmd": "enable"}, {"cmd": "move", "goal": HOVER, "gripper": 2900}], stop_after=8)
        self.assertTrue(replies[1].get("stop"), replies[1])
        g = bus.reg["gripper"]
        self.assertLess(g["Goal_Position"], 2900)
        self.assertLessEqual(abs(g["Goal_Position"] - g["Present_Position"]), 5)

    def test_bus_timeout_names_motor_and_register(self):
        # 2026-11-25: enable failed with a bare "RuntimeError: Operation timed out" (no motor or register named).
        bus = GripBus(REST)
        orig = bus.write
        def write(reg, j, value, normalize=False):
            if (reg, j) == ("Torque_Limit", "wrist_flex"):
                raise RuntimeError("Operation timed out")
            return orig(reg, j, value, normalize)
        bus.write = write
        replies, *_ = run(bus, [{"cmd": "enable"}])
        self.assertFalse(replies[0]["ok"])
        self.assertIn("wrist_flex: writing Torque_Limit=300 failed: Operation timed out", replies[0]["error"])

    def test_grasp_needs_approval(self):
        with self.assertRaisesRegex(RuntimeError, "not approved"):
            srv.check_grasp(dict(FULL, grasp=dict(GRASP, approved=False)))

    def test_move_grip_on_tile_and_release(self):
        bus = GripBus(REST, tile_at=2200)
        replies, arm, grip = run(bus, [{"cmd": "enable"}, {"cmd": "move", "goal": HOVER},
                                       {"cmd": "gripper", "goal": 2500}, {"cmd": "gripper", "goal": 2047},
                                       {"cmd": "release"}])
        self.assertTrue(all(r["ok"] for r in replies), replies)
        self.assertLessEqual(max(abs(replies[1]["pos"][j] - HOVER[j]) for j in ARM), 10)
        self.assertTrue(replies[2]["reached"])
        self.assertTrue(replies[3]["stalled"])
        self.assertEqual(replies[3]["pos"], 2200)
        self.assertTrue(all(bus.reg[j]["Torque_Enable"] == 0 for j in list(ARM) + ["gripper"]))
        self.assertEqual(bus.reg["gripper"]["Torque_Limit"], 500)

    def test_gripper_torque_can_only_be_lowered(self):
        bus = GripBus(REST, tile_at=2095)
        replies, *_ = run(bus, [{"cmd": "enable"}, {"cmd": "gripper", "goal": 2047, "torque_limit": 150},
                                {"cmd": "gripper", "goal": 2080, "torque_limit": 900}, {"cmd": "release"}])
        self.assertEqual(replies[1]["torque_limit"], 150)
        self.assertEqual(replies[2]["torque_limit"], 300)      # clamped to the approved cap
        self.assertEqual(bus.reg["gripper"]["Torque_Limit"], 500)  # original restored on release

    def test_gripper_goal_is_clamped_to_range(self):
        bus = GripBus(REST)
        replies, *_ = run(bus, [{"cmd": "enable"}, {"cmd": "gripper", "goal": 1500}, {"cmd": "release"}])
        self.assertEqual(replies[1]["goal"], 2047)

    def test_stop_during_move_holds_in_place(self):
        bus = GripBus(REST)
        replies, arm, _ = run(bus, [{"cmd": "enable"}, {"cmd": "move", "goal": HOVER}, {"cmd": "release"}],
                              stop_after=30)
        self.assertTrue(replies[1].get("stop"), replies[1])
        self.assertTrue(replies[2]["ok"])  # release afterwards
        pan = replies[1]["pos"]["shoulder_pan"]
        self.assertTrue(REST["shoulder_pan"] < pan < HOVER["shoulder_pan"])

    def test_contact_during_slow_descent(self):
        bus = GripBus(REST)
        low = dict(REST, shoulder_lift=REST["shoulder_lift"] + 120)
        bus.block = None
        cmds = [{"cmd": "enable"},
                {"cmd": "move", "goal": low, "speed": 12, "settle": False,
                 "contact": {"joints": ["shoulder_lift"], "delta": 20}},
                {"cmd": "release"}]
        # the "table" stops shoulder_lift going below REST+40 in this sim: present can't exceed it
        orig_tick = bus.tick
        def tick(dt):
            orig_tick(dt)
            r = bus.reg["shoulder_lift"]
            r["Present_Position"] = min(r["Present_Position"], REST["shoulder_lift"] + 40)
        bus.tick = tick
        replies, arm, _ = run(bus, cmds)
        self.assertTrue(replies[1].get("contact"), replies[1])
        self.assertLess(replies[1]["pos"]["shoulder_lift"], REST["shoulder_lift"] + 70)

    def test_contact_delta_cannot_exceed_profile(self):
        bus = GripBus(REST)
        low = dict(REST, shoulder_lift=REST["shoulder_lift"] + 120)
        orig_tick = bus.tick
        def tick(dt):
            orig_tick(dt)
            r = bus.reg["shoulder_lift"]
            r["Present_Position"] = min(r["Present_Position"], REST["shoulder_lift"] + 40)
        bus.tick = tick
        replies, *_ = run(bus, [{"cmd": "enable"}, {"cmd": "move", "goal": low, "speed": 12, "settle": False,
                                 "contact": {"joints": ["shoulder_lift"], "delta": 500}}, {"cmd": "release"}])
        self.assertTrue(replies[1].get("contact"), replies[1])  # clamped to the profile's 20

    def test_contact_during_settle_corrections(self):
        bus = GripBus(REST, sag={"shoulder_lift": 15})
        low = dict(REST, shoulder_lift=REST["shoulder_lift"] + 60)
        orig_tick = bus.tick
        def tick(dt):
            orig_tick(dt)
            r = bus.reg["shoulder_lift"]
            r["Present_Position"] = min(r["Present_Position"], REST["shoulder_lift"] + 45)  # table
        bus.tick = tick
        replies, *_ = run(bus, [{"cmd": "enable"}, {"cmd": "move", "goal": low, "speed": 12, "settle": True,
                                 "contact": {"joints": ["shoulder_lift"], "delta": 20}}, {"cmd": "release"}])
        self.assertTrue(replies[1].get("contact") or replies[1].get("stop"), replies[1])

    def test_direction_reversal_lag_shift_is_not_contact(self):
        # 2026-11-19 dry run: shoulder_lift lag shifted by -21 at the start of a descent, nothing touching.
        bus = GripBus(REST)
        low = dict(REST, shoulder_lift=REST["shoulder_lift"] + 60)
        orig_tick = bus.tick
        def tick(dt):
            moving = bus.reg["shoulder_lift"]["Goal_Position"] != REST["shoulder_lift"]
            bus.sag["shoulder_lift"] = -21 if moving else 0
            orig_tick(dt)
        bus.tick = tick
        replies, *_ = run(bus, [{"cmd": "enable"}, {"cmd": "move", "goal": low, "speed": 12, "settle": False,
                                 "contact": {"joints": ["shoulder_lift"], "delta": 20}}, {"cmd": "release"}])
        self.assertTrue(replies[1]["ok"], replies[1])

    def test_single_joint_friction_jump_of_21_is_not_contact(self):
        # 2026-11-19 grasp attempts 3 and 4: shoulder_lift alone changed by -21 mid-descent.
        with self.assertRaises(mp.Contact):
            mp.check_contact({"shoulder_lift": -21, "elbow_flex": -22, "wrist_flex": 3}, 20)
        mp.check_contact({"shoulder_lift": -21, "elbow_flex": 5, "wrist_flex": -3}, 20)  # no raise
        with self.assertRaises(mp.Contact):
            mp.check_contact({"shoulder_lift": -41, "elbow_flex": 0, "wrist_flex": 0}, 20)

    def test_move_before_enable_is_refused(self):
        bus = GripBus(REST)
        replies, *_ = run(bus, [{"cmd": "move", "goal": HOVER}])
        self.assertTrue(replies[0].get("stop"))
        self.assertTrue(all(bus.reg[j]["Torque_Enable"] == 0 for j in ARM))


if __name__ == "__main__":
    unittest.main()
