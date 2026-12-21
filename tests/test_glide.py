"""Straight lines and one trajectory per free-air stretch in the pick and place (2026-12-16 evening, "glide")."""
import sys
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
import test_grasp_flow as tg          # noqa: E402  (its FakeClient checks every trajectory like the server)

gt, ARM = tg.gt, tg.ARM
LEFT = {"approved": True, "rates_hz": [30, 50], "max_speed_raw_per_s": 100, "max_accel_raw_per_s2": 100,
        "max_points": 3000, "max_duration_s": 60}
DEST = [tg.TILE_W[0] - 40.0, tg.TILE_W[1] + 50.0]


def trajs(c):
    return [kw for cmd, kw in c.calls if cmd == "traj"]


def tips(model, kw):
    return np.array([model.tip(model.q(p["q"])) * 1000 for p in kw["points"]])


def test_left_pick_and_place_glides_between_the_contact_moves():
    job, c, model = tg.run_job(False, place_mm=DEST, streaming=dict(LEFT))
    statuses = " ".join(e.get("status", "") for e in job.events)
    assert not c.torque and "tile moved" in statuses, statuses
    labels = [kw["label"] for kw in trajs(c)]
    assert labels == ["move_above_the_tile", "descend_to_7_mm", "lift_the_tile", "carry_the_tile", "descend_to_9_mm",
                      "rise_and_return_to_rest"], labels
    # 2026-12-17: the contact checked descents are trajectories whose slow part (the server checks it runs at the
    # descent speed, 12 here) carries the contact check; no contact checked stop and go move is left
    assert not [kw for cmd, kw in c.calls if cmd == "move" and kw.get("contact")]
    assert len(c.slow_trajs) == 2 and all(kw["contact"]["delta"] == 20 for kw in c.slow_trajs)
    assert not any(e.get("glide_off") for e in job.events), [e for e in job.events if "glide_off" in e]


WALL_TOP = {"target_id": "W99/upper/1/1",
            "geometry": {"center_mm": [tg.TILE_W[0], tg.TILE_W[1], 28.0], "yaw_deg": -8.0},
            "layout": {"kind": "wall", "slot": "W99", "layer": "upper", "grip_mm": 30.0,
                       "match": {"across_mm": 8.0, "along_mm": 15.0}, "source": "layout slot", "depth_mm": 25.0}}


def test_a_wall_tile_goes_straight_up_and_settles_before_it_moves_sideways():
    """On the arm the shoulder and elbow lag the base turn by up to about 20 mm of jaw height: a blended corner would
    start a wall tile sideways into its neighbours. Lift and carry are two motions, the lift settled at the top."""
    job, c, model = tg.run_job(False, place_mm=DEST, streaming=dict(LEFT), selected=WALL_TOP)
    assert "tile moved" in " ".join(e.get("status", "") for e in job.events)
    calls = [kw for cmd, kw in c.calls if cmd == "traj"]
    labels = [kw["label"] for kw in calls]
    i = labels.index("lift_the_tile")
    lift, carry = calls[i], calls[i + 1]
    assert carry["label"] == "carry_the_tile" and lift["settle"] is True and carry["settle"] is True
    t = tips(model, lift)
    assert np.hypot(*(t[:, :2] - t[0, :2]).T).max() < 1.0      # straight up, no sideways motion at all
    # the carry starts where the tile bottom (top tile gripped 14 mm up) is well above a two tile neighbour (28 mm)
    z_grip = t[0, 2]
    bottom = carry_start = tips(model, carry)[0, 2] - z_grip + (28.0 - 14.0)
    assert bottom >= 28.0 + 10.0, bottom
    # and across stays at that height within the blend
    t2 = tips(model, carry)
    assert t2[:, 2].min() > t2[0, 2] - 15


def test_the_carry_goes_straight_across_at_the_carry_height():
    job, c, model = tg.run_job(False, place_mm=DEST, streaming=dict(LEFT))
    t = tips(model, next(k for k in trajs(c) if k["label"] == "carry_the_tile"))
    end = np.asarray(DEST) - t[-1, :2]
    assert np.abs(t[:, 2] - t[0, 2]).max() < 3                 # level
    d = t[:, :2] - t[0, :2]
    line = (t[-1, :2] - t[0, :2]) / np.linalg.norm(t[-1, :2] - t[0, :2])
    off = np.abs(d[:, 0] * line[1] - d[:, 1] * line[0])
    assert off.max() < 3, off.max()                            # straight in the table plane


def test_the_return_rises_straight_before_turning_home_and_closes_the_jaws_on_the_way():
    job, c, model = tg.run_job(False, place_mm=DEST, streaming=dict(LEFT))
    kw = next(k for k in trajs(c) if k["label"] == "rise_and_return_to_rest")
    t = tips(model, kw)
    sideways = np.hypot(*(t[:, :2] - t[0, :2]).T)
    near = t[:, 2] < t[0, 2] + 20
    assert sideways[near].max() < 3.5
    g = [p.get("g") for p in kw["points"]]
    assert g[0] is None and g[-1] == 2047        # closes only after the rise starts


def test_right_arm_streaming_at_20_keeps_the_ordinary_moves():
    job, c, model = tg.run_job(False, place_mm=DEST, streaming=dict(LEFT, max_speed_raw_per_s=20))
    assert not trajs(c)
    assert "tile moved" in " ".join(e.get("status", "") for e in job.events)


def test_a_refused_trajectory_falls_back_to_the_moves():
    job, c, model = tg.run_job(False, place_mm=DEST, streaming=dict(LEFT), refuse_traj=True)
    statuses = " ".join(e.get("status", "") for e in job.events)
    assert not c.torque and "tile moved" in statuses, statuses
    offs = [e["glide_off"] for e in job.events if "glide_off" in e]
    assert offs == ["move above the tile", "descend", "lift the tile", "descend", "rise and return to rest"], offs


def test_the_held_tile_never_moves_sideways_low():
    """A blend that cut the corner between up and across would drag the tile through its wall neighbours."""
    job, c, model = tg.run_job(False, place_mm=DEST, streaming=dict(LEFT))
    with mock.patch.object(gt, "HELD_CLEAR", 0.5):        # impossible: must refuse, and the moves take over
        job2, c2, _ = tg.run_job(False, place_mm=DEST, streaming=dict(LEFT))
    offs = [e for e in job2.events if e.get("glide_off") in ("lift the tile", "carry the tile")]
    assert offs and "held tile" in offs[0]["why"]
    assert "tile moved" in " ".join(e.get("status", "") for e in job2.events)


def test_line_refuses_an_ik_branch_swap():
    job = gt.Grasp.__new__(gt.Grasp)
    job.model = tg.RealArmModel()
    q0 = job.model.q(tg.REST)
    with mock.patch.object(gt, "GLIDE_JUMP", 1e-6):
        try:
            job.line(q0, job.model.tip(q0) + [0.0, 0.0, 0.02])
        except gt.GlideOff as exc:
            assert "another way" in str(exc)
        else:
            raise AssertionError("no refusal")


def test_tonights_flip_wrist_reads_refuse_instead_of_guessing_the_angle():
    """Run 20261216-202150-flip: five 'table' reads, one of them the next tile 40 mm away, angles -24 to 45 deg."""
    import types
    import stand_tile as st
    reads = [dict(x_mm=15.0, y_mm=122.6, yaw_deg=-24.0), dict(x_mm=20.9, y_mm=118.3, yaw_deg=-8.1),
             dict(x_mm=20.1, y_mm=123.1, yaw_deg=45.0), dict(x_mm=23.6, y_mm=160.2, yaw_deg=5.0),
             dict(x_mm=23.7, y_mm=121.3, yaw_deg=38.7)]
    it = iter(reads)
    job = st.Stand.__new__(st.Stand)
    job.model, job.events, job.stop_requested = tg.RealArmModel(), [], False
    job.L, job.W, job.T = 0.030, 0.022, 0.014
    job.out = Path(tg._RUNS)
    job.log = job.events.append
    job.client = types.SimpleNamespace(call=lambda cmd, **kw: {"ok": True, "pos": dict(tg.REST, gripper=2062)})
    job.wrist = types.SimpleNamespace(wait_newer=lambda t, timeout=5: np.zeros((720, 1280, 3), np.uint8))
    nothing = lambda *a, **k: ([], None)
    with mock.patch.object(st, "fit_tile_wrist", lambda *a, **k: ([], None, None)), \
         mock.patch.object(st, "detect_tile_on_marker_wrist", nothing), mock.patch.object(st, "detect_tile_edges_wrist", nothing), \
         mock.patch.object(st.gt, "detect_tile_wrist", lambda *a, **k: ([dict(next(it), fill=0.7)], None, None)), \
         mock.patch.object(st.time, "sleep", lambda s: None), mock.patch.object(st.cv2, "imwrite", lambda *a: True):
        try:
            job.measure_wrist()
        except gt.Halt as exc:
            assert "disagree" in str(exc)
        else:
            raise AssertionError("guessed an angle")
    assert any(e.get("fetch_reads_dropped") == 1 for e in job.events)


def test_without_knowing_the_other_arm_the_way_goes_via_hover_test():
    job, c, model = tg.run_job(False, place_mm=DEST, streaming=dict(LEFT))
    assert [e["route"] for e in job.events if "route" in e][0] == "via hover_test"   # the test sets no avoid


def test_an_arm_glides_only_once_its_air_test_passed():
    job = gt.Grasp.__new__(gt.Grasp)
    job.fast, job.a, job.arm = True, types_ns(), "right"
    job.client = types_ns(hello={"streaming": dict(LEFT)})
    assert job.glide_limits() is not None          # right air test PASS 2026-12-16 22:10
    with mock.patch.object(gt, "GLIDE_ARMS", ("left",)):
        assert job.glide_limits() is None
    job.client = types_ns(hello={"streaming": dict(LEFT, max_speed_raw_per_s=20)})
    assert job.glide_limits() is None              # slower than the moves


def types_ns(**kw):
    import types
    return types.SimpleNamespace(**kw)


def test_a_contact_during_a_descent_stops_it_like_the_stepped_descent():
    """Contact 15 mm above the grip height: the slow part's contact check stops the descent there and the pick goes on
    as after a stepped contact (back off 3 mm, grip)."""
    job, c, model = tg.run_job(False, place_mm=DEST, streaming=dict(LEFT), contact_at_mm=22.0)
    said = " ".join(e.get("status", "") for e in job.events)
    assert "Contact detected at jaw-tip height 22 mm" in said and "tile moved" in said, said
    seq = [(cmd, kw.get("label")) for cmd, kw in c.calls if cmd in ("traj", "move")]
    i = seq.index(("traj", "descend_to_7_mm"))
    assert seq[i + 1][0] == "move"                  # backs off 3 mm, then closes the gripper, as before


def test_the_descent_saves_time_against_the_steps():
    """Same pick and place: seconds of the slow descents, stop and go steps (average 2/3 of the speed, a stop each)
    against one trajectory each."""
    import smooth_path   # noqa: F401  (on the path through grasp_tile)
    job, c, model = tg.run_job(False, place_mm=DEST, streaming=dict(LEFT))
    slow = sum((len(kw["points"]) - 1 - kw["slow_from"]) * kw["dt"] for kw in c.slow_trajs)
    with mock.patch.object(gt.Grasp, "descend_glide", lambda self, z, fast_to=None: (_ for _ in ()).throw(gt.GlideOff("test"))):
        job2, c2, _ = tg.run_job(False, place_mm=DEST, streaming=dict(LEFT))
    steps = [kw for cmd, kw in c2.calls if cmd == "move" and kw.get("contact")]
    assert steps and slow > 0
    pos = None
    stepped = 0.0
    for cmd, kw in c2.calls:
        if cmd == "move" and kw.get("contact") and pos is not None:
            stepped += 1.5 * max(abs(kw["goal"][j] - pos[j]) for j in ARM) / kw["speed"]
        if cmd in ("move",):
            pos = kw["goal"]
    assert slow < 0.8 * stepped, (slow, stepped)


def test_the_motor_servers_own_check_accepts_the_descents():
    import json
    import sys
    from types import SimpleNamespace
    job, c, model = tg.run_job(False, place_mm=DEST, streaming=dict(LEFT))
    sys.path.insert(0, str(gt.WS / "scripts"))
    import stream_motion as sm
    prof = json.loads((gt.WS / "configs/motion.json").read_text())
    for kw in c.slow_trajs:
        m = sm.Motion.__new__(sm.Motion)
        m.cfg = dict(prof["streaming"], max_speed_raw_per_s=LEFT["max_speed_raw_per_s"],
                     max_accel_raw_per_s2=LEFT["max_accel_raw_per_s2"])
        m.grasp = dict(prof["grasp"], descend_speed_raw_per_s=12)
        m.grip = SimpleNamespace(torque_may_be_on=True)
        m.arm = SimpleNamespace(ranges={j: prof["validated_ranges_raw"][j] for j in ARM})
        first = kw["points"][0]["q"]
        m.io = SimpleNamespace(read=lambda f=first: dict(f))
        m.validate_traj(dict(dt=kw["dt"], points=kw["points"], slow_from=kw["slow_from"], contact=kw["contact"]))
