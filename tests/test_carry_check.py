"""One carry plan before the grip, after it and on the website (2026-12-16, run 20261216-221534).

That run gripped W03's top tile on the right arm, lifted it 2 cm and then gave up: "Destination not reachable:
fingers would be 37 deg from vertical". Only the release pose leaned too far (tip 7 mm up, with the tile centre,
not the jaw tip, on the destination), and the website had checked a different pose (tip on the destination, 9 mm,
mid wrist roll). Now the same Grasp.plan_tile_carry is used everywhere, and the release may go up to RELEASE_RAISE_MAX
higher instead of giving up."""
import sys
import types
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
import test_grasp_flow as tg          # noqa: E402

gt = tg.gt
from real_arm_model import RealArmModel  # noqa: E402

PLACE = [63.3, -116.0]
GRIP_RAW = {"shoulder_pan": 2007, "shoulder_lift": 2112, "elbow_flex": 2275, "wrist_flex": 2758, "wrist_roll": 2006}
LOW_RAW = {"shoulder_pan": 2069, "shoulder_lift": 1817, "elbow_flex": 2381, "wrist_flex": 2759, "wrist_roll": 2006}
TILE_MM = [-7.8, -191.7]       # where the wrist camera saw the tile from LOW_RAW
OPEN = 2294


def right_job(q_raw, place=PLACE):
    m = RealArmModel(arm="right")
    job = gt.Grasp.__new__(gt.Grasp)
    job.model, job.arm, job.top_m, job.grip_width = m, "right", 0.028, 30.0
    job.place_mm, job.a, job.layout = list(place), types.SimpleNamespace(), {"slot": "W03", "grip_mm": 30.0}
    job.events = []
    job.log = job.events.append
    job.say = lambda *a, **k: None
    job.q = m.q(q_raw)
    return job, m


def held_local(job, m):
    fixed, moving = m.jaw_tips(job.q, OPEN)
    u = (moving - fixed)[:2]
    u /= np.linalg.norm(u)
    _, R = m.gripper_pose(job.q)
    return R.T @ np.r_[u * job.grip_width / 2000, 0.0]


def test_221534_after_the_grip_the_carry_plans_with_a_slightly_higher_release():
    job, m = right_job(GRIP_RAW)
    z_grip = m.tip(job.q)[2]
    usual = z_grip - (job.top_m - gt.TILE_TOP) + gt.PLACE_ABOVE
    plan = job.plan_tile_carry(held_local(job, m), z_grip, m.tip(job.q)[:2])
    raised = plan["z_low"] - usual
    assert 0.002 <= raised <= gt.RELEASE_RAISE_MAX + 1e-9, raised   # 37 deg at the usual height


def test_221534_the_check_before_the_grip_passes_and_predicts_the_real_grip():
    job, m = right_job(LOW_RAW)
    tile = np.array(TILE_MM) / 1000
    q, local, z_grip = job.grip_prediction(tile, OPEN)
    real, _ = right_job(GRIP_RAW)
    assert np.linalg.norm(m.tip(q)[:2] - m.tip(real.q)[:2]) < 0.006
    assert np.allclose((m.gripper_pose(q)[1] @ local)[:2], (m.gripper_pose(real.q)[1] @ held_local(real, m))[:2],
                       atol=0.002)
    assert z_grip <= m.tip(real.q)[2] + 1e-3     # never above the real grip: a lower grip means a lower release
    job.carry_check(tile, OPEN)                 # no Halt


def test_the_website_refuses_what_the_run_would_refuse_before_the_grip():
    from scripts import layout_target
    xy, yaw = layout_target.WALL["W03"]
    for place in ([63.3, -116.0], [0, -100], [30, -110], [60, -140], [50, -60], [100, -130], [80, -100]):
        try:
            gt.carry_plan_check(RealArmModel(arm="right"), [*xy, 28.0], yaw, {"slot": "W03", "grip_mm": 30.0},
                                place, 2300)
            web_ok = True
        except gt.Halt:
            web_ok = False
        job, m = right_job(LOW_RAW, place)
        try:
            job.carry_check(np.array(TILE_MM) / 1000, OPEN)
            run_ok = True
        except gt.Halt:
            run_ok = False
        assert run_ok or not web_ok, place          # accepted on the website: accepted by the run as well
    for place in ([50, -60], [100, -130]):          # clearly out of reach: both refuse
        job, m = right_job(LOW_RAW, place)
        try:
            job.carry_check(np.array(TILE_MM) / 1000, OPEN)
            raise AssertionError(place)
        except gt.Halt:
            pass


def test_an_unreachable_destination_stops_the_run_before_the_jaws_touch_the_tile():
    job, c, model = tg.run_job(False, place_mm=[230.0, -230.0], streaming=dict(tg_left_streaming()))
    statuses = " ".join(e.get("status", "") for e in job.events)
    assert "The tile was not touched" in statuses, statuses
    assert not c.torque, "torque still on"
    assert not [kw for cmd, kw in c.calls if cmd == "gripper" and kw.get("torque_limit")], "the jaws closed"
    assert not [kw for cmd, kw in c.calls if cmd == "move" and kw.get("contact")], "it descended onto the tile"


def tg_left_streaming():
    return {"approved": True, "rates_hz": [30, 50], "max_speed_raw_per_s": 100, "max_accel_raw_per_s2": 100,
            "max_points": 3000, "max_duration_s": 60}


def test_a_correction_out_of_reach_low_down_sets_the_tile_down_at_the_planned_spot():
    """The wrist layout check above the destination moves the spot a few mm. 4 mm further out from 221534's spot the
    fingers would lean 42 deg at the release: set it down at the spot planned before the grip, never hold it there."""
    job, m = right_job(GRIP_RAW)
    local = held_local(job, m)
    z_grip = m.tip(job.q)[2]
    z_usual = z_grip - (job.top_m - gt.TILE_TOP) + gt.PLACE_ABOVE
    job.fast = True
    job.place_correction_pending = False
    job.q, _ = job.plan_place(local, z_grip + 0.06)

    def correct(local_, z_carry):
        job.place_table_mm = list(job.place_mm)
        job.place_mm = [PLACE[0] + 4.0, PLACE[1]]
        job.place_correction_pending = True
    lowered = []

    class Done(Exception):
        pass
    job.correct_destination = correct
    job.snapshot = job.gate = lambda *a, **k: None
    job.move = lambda raw, what, **kw: lowered.append(m.tip(m.q(raw)))
    job.descend_to = lambda z: (lowered.append(z), (_ for _ in ()).throw(Done()))
    try:
        job.lower_and_release(local, z_grip + 0.06, z_usual, 2567)
        raise AssertionError("did not reach the release")
    except Done:
        pass
    assert job.place_mm == PLACE
    assert any("place_correction_dropped" in e for e in job.events)
    assert z_usual <= lowered[-1] <= z_usual + gt.RELEASE_RAISE_MAX + 1e-9


def test_the_draw_to_b_sets_the_tile_down_nearly_straight():
    """2026-12-19 22:16: with the wrist roll unchanged a W01 tile lay on B turned -26 to -34 deg, and the left arm found no
    safe grip for the most turned ones. place_yaw_deg 0 turns the right wrist on the carry: the check plans that carry."""
    from scripts import layout_target
    xy, yaw = layout_target.WALL["W01"]
    for want, near in ((None, None), (0.0, 15.0)):
        plans = []
        gt.carry_plan_check(RealArmModel(arm="right"), [*xy, 28.0], yaw, {"slot": "W01", "grip_mm": 30.0},
                            [-40.0, 16.0], 2300, plans=plans, place_yaw_deg=want)
        got = [p.get("place_yaw_got") for p in plans]
        if near is None:
            assert got == [None]
        else:
            assert got and all(abs(((g + 90) % 180) - 90) <= near for g in got), got
