"""Hu reveal (scripts/hu_push.py, 2026-12-15): planning, allocation, YOLO check, the simulator's tip model and the
website's hu interlocks. No cameras, serial ports or motors."""

import json
import time
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import hu_push as hp
from scripts import web_motion as wm


def bare_job():
    """A HuPush without arm, cameras or planner process, with the state __init__ sets for the row and the sag."""
    from scripts.hand_row import HandRow
    j = hp.HuPush.__new__(hp.HuPush)
    j.planner, j.shift, j.frame, j.empty = None, None, None, []
    j.row = HandRow({hp.slot_no(k): float(hp.slot_xy(k)[1]) for k in hp.ALL_HAND_SLOTS})
    j.trim, j.pan_lead, j.pan_goal = {k: 0.0 for k in hp.TRIM_JOINTS}, 0, None
    return j


def reach_row(ok, robust=None, tilt=5.0, why=""):
    return dict(ok=ok, robust=ok if robust is None else robust, tilt_deg=tilt if ok else None, why=why)


def test_push_starts_in_front_of_the_face_and_ends_past_it():
    a, s, e, b = hp.push_points([-104.0, 23.0], front_mm=10.0, lat_mm=0.0)
    face = -104.0 - hp.TILE_THICK_MM / 2
    assert s[2] == hp.PUSH_Z_MM and a[2] == b[2] == hp.ABOVE_Z_MM
    assert s[0] == pytest.approx(face - hp.FACE_GAP_MM - 10.0)     # jaws reach 10 mm ahead of the tip
    assert e[0] == pytest.approx(face + hp.PUSH_PAST_MM)
    assert s[1] == e[1] == 23.0


def test_push_moves_the_tip_so_the_jaws_are_centred_on_the_tile():
    # jaws centred 4 mm to +y of the fixed tip: the tip goes 4 mm to -y
    _, s, e, _ = hp.push_points([-104.0, 23.0], lat_mm=4.0)
    assert s[1] == pytest.approx(19.0) and e[1] == pytest.approx(19.0)


def test_allocation_splits_shared_slots_and_names_the_ones_nobody_reaches():
    slots = ["H03", "H04", "H05", "H06", "H07", "H08"]
    reach = {
        "left": {"H03": reach_row(False, why="too close"), "H04": reach_row(True), "H05": reach_row(True),
                 "H06": reach_row(True), "H07": reach_row(True), "H08": reach_row(True, robust=False, why="edge")},
        "right": {"H03": reach_row(False, why="too close"), "H04": reach_row(True), "H05": reach_row(True),
                  "H06": reach_row(True), "H07": reach_row(False), "H08": reach_row(False)},
    }
    plan = hp.allocate(reach, slots)
    assert plan["helper"] == ["H03"]
    assert "H03" in hp.helper_message(plan) and "by hand" in hp.helper_message(plan)
    assert "H07" in plan["left"] and "H08" in plan["left"] and "H08" in plan["marginal"]
    assert set(plan["left"]) | set(plan["right"]) == set(slots) - {"H03"}
    assert not set(plan["left"]) & set(plan["right"])
    assert abs(len(plan["left"]) - len(plan["right"])) <= 1 + len(plan["marginal"])
    assert plan["left"] == sorted(plan["left"], key=lambda k: -hp.slot_xy(k)[1])    # outer end first
    assert plan["right"] == sorted(plan["right"], key=lambda k: hp.slot_xy(k)[1])


def test_no_helper_message_when_every_slot_has_an_arm():
    reach = {a: {"H09": reach_row(True)} for a in ("left", "right")}
    plan = hp.allocate(reach, ["H09"])
    assert plan["helper"] == [] and hp.helper_message(plan) == ""


def test_yolo_check_matches_a_face_where_the_tile_should_land():
    land = hp.slot_xy("H09") + hp.PUSH_DIR * hp.LAND_MM

    def project(p):
        return np.array([p[0] * 2 + 600, p[1] * 2 + 300])     # any fixed projection

    px = project([land[0], land[1], 14])
    dets = [("5m", 0.9, [px[0] - 10, px[1] - 12, px[0] + 10, px[1] + 12]),
            ("7z", 0.95, [0, 0, 20, 20])]
    out = hp.verify_faces(dets, project, ["H09", "H10"])
    assert out["H09"]["revealed"] and out["H09"]["face"] == "5m"
    assert not out["H10"]["revealed"]
    low = hp.verify_faces([("5m", 0.2, dets[0][2])], project, ["H09"])
    assert not low["H09"]["revealed"]          # below the confidence floor


# Simulator tip model -----------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def tip_sim():
    from scripts import connected_sim as cs
    tiles = [dict(name=k, identity="5m", xy=cs.CELLS[k]["xy"], pose="stand", facing=180.0) for k in ("H09", "H10")]
    sim = cs.ConnectedSim(tiles, out=cs.OUT / "test_tip", tip_physics=True)
    plan = hp.plan_slot(sim.belief["left"], hp.slot_xy("H09"),
                        sim.belief["left"].q(sim.poses["left"]["hover_test"]["raw"]), "free")
    return cs, sim, plan


def drive(cs, sim, arm, qa, qb, steps=40):
    for s in np.linspace(0, 1, steps):
        for j in cs.ARM:
            sim.raw[arm][j] = int(round(qa[j] + (qb[j] - qa[j]) * s))
        sim.apply()
        sim.resolve_pushes()


def test_a_short_push_leans_the_tile_and_it_stands_again(tip_sim):
    cs, sim, plan = tip_sim
    i = sim.tile_index("H09")
    start, end = plan["raw"][1], plan["raw"][2]
    part = {j: int(round(start[j] + (end[j] - start[j]) * 0.3)) for j in cs.ARM}
    drive(cs, sim, "left", start, part)
    assert 0 < np.degrees(sim.tips[i]["theta"]) < cs.TIP_FALL_DEG
    drive(cs, sim, "left", part, start)
    assert sim.tips[i]["theta"] == 0.0 and sim.tile_state(i)["state"] == "stand"


def test_a_full_push_lays_the_tile_face_up_in_front_of_its_slot(tip_sim):
    cs, sim, plan = tip_sim
    i = sim.tile_index("H09")
    drive(cs, sim, "left", plan["raw"][1], plan["raw"][2])
    st = sim.tile_state(i)
    land = hp.slot_xy("H09") + hp.PUSH_DIR * hp.LAND_MM
    assert st["state"] == "up"
    assert np.linalg.norm(np.array(st["xyz_mm"][:2]) - land) < 1.0
    assert sim.tile_state(sim.tile_index("H10"))["state"] == "stand"      # the neighbour is untouched
    assert sim.tip_events[-1]["tile"] == "H09" and not sim.tip_events[-1]["landed_on_tile"]


def replay(slot, truth_error, goals):
    """Contacts and end state of one recorded push against one tile, in the 2 count servo steps of SimArm."""
    from scripts import connected_sim as cs
    sim = cs.ConnectedSim([dict(name=slot, identity="5m", xy=cs.CELLS[slot]["xy"], pose="stand", facing=180.0)],
                          out=cs.OUT / "test_replay", tip_physics=True, truth_error=truth_error)
    goals = [dict(zip(cs.ARM, g)) for g in goals]
    sim.raw["right"]["shoulder_pan"] = 966
    sim.raw["left"].update(goals[0])
    sim.apply()
    hits = []
    for goal in goals[1:]:
        start = {j: sim.raw["left"][j] for j in cs.ARM}
        n = int(np.ceil(max(abs(goal[j] - start[j]) for j in cs.ARM) / 2))
        for k in range(1, n + 1):
            for j in cs.ARM:
                sim.raw["left"][j] = int(round(start[j] + (goal[j] - start[j]) * k / n))
            sim.apply()
            sim.resolve_pushes()
            hits += sim.touching("left")
    return hits, sim


def test_a_touch_on_the_top_edge_does_not_hide_the_push():
    # 2026-12-16 both8_v10, H04: a 0.8 mm touch on the top edge hid the 0.77 mm push on the face for one step,
    # though at every arm pose a free tile angle existed (growing steadily from 0 to 9 deg)
    hits, sim = replay("H04", {"left": {"base_mm": [8.0, 0.0, 0.0]}},
                       [(2869, 2910, 968, 3056, 3746), (2848, 2912, 968, 3043, 3746)])
    assert hits == [] and 5 < np.degrees(sim.tips[0]["theta"]) < 15


def test_a_finger_sliding_down_the_side_is_still_reported():
    # 2026-12-16 nominal_v9, H02: the real fault behind 4 stopped runs must stay visible in the simulator
    hits, _ = replay("H02", None, [(2882, 2950, 968, 2818, 3746), (2857, 2955, 968, 2796, 3746),
                                   (2832, 2961, 968, 2770, 3746)])
    assert ("left_gripper", "H02") in hits


def test_tip_model_is_off_unless_asked(tip_sim):
    cs, _, _ = tip_sim
    import inspect
    assert inspect.signature(cs.ConnectedSim).parameters["tip_physics"].default is False


# Website interlocks -------------------------------------------------------------------------------------
def web(tmp_path, monkeypatch, plan=None):
    monkeypatch.setattr(wm, "STATE", tmp_path / "state.json")
    server = SimpleNamespace(pickup_check=SimpleNamespace(survey={"calibration": "survey"}), feeds={})
    m = wm.WebMotion(server)
    m.last_poll = time.monotonic()
    if plan is not None:
        m.hu = plan
    return m


def done_job(tmp_path, mode):
    return SimpleNamespace(out=tmp_path, mode=mode, completed=True, finished=True, torque_on=False, arm="left",
                           events=[], log=lambda ev: None, status="done", prompt=None, prompt_keys=(),
                           prompt_id=None, temps={}, offset_mm=None, slots=["H10"], pushed=[], skipped={})


def ready_plan(**kw):
    return dict(dict(state="ready", survey="survey", slots=["H09", "H10"], left=["H10"], right=["H09"], helper=[],
                     marginal=[], reasons={}, message="", time="12:00:00"), **kw)


def test_hu_start_needs_a_plan_for_this_survey(tmp_path, monkeypatch):
    m = web(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match="Plan the hu reveal"):
        m.command(dict(action="hu_start", arm="left", mode="hu-dry", ack=True))
    m.hu = ready_plan(survey="old camera pose")
    with pytest.raises(ValueError, match="Plan the hu reveal"):
        m.command(dict(action="hu_start", arm="left", mode="hu-dry", ack=True))
    m.hu = ready_plan(left=[])
    with pytest.raises(ValueError, match="no slots"):
        m.command(dict(action="hu_start", arm="left", mode="hu-dry", ack=True))
    m.closed.set()


def test_hu_push_is_locked_until_that_arms_hu_dry_run_is_confirmed(tmp_path, monkeypatch):
    m = web(tmp_path, monkeypatch, ready_plan())
    with pytest.raises(ValueError, match="locked"):
        m.command(dict(action="hu_start", arm="left", mode="hu", ack=True))
    with pytest.raises(ValueError, match="acknowledged"):
        m.command(dict(action="hu_start", arm="left", mode="hu-dry", ack=False))
    with pytest.raises(ValueError, match="hu-dry or hu"):
        m.command(dict(action="hu_start", arm="left", mode="grasp", ack=True))
    (tmp_path / "state.json").write_text(json.dumps({"left": {"survey": "survey", "dry_run_ok": True}}))
    m.job = done_job(tmp_path, "hu-dry")
    m.command(dict(action="review", run=str(tmp_path), centred=True))
    assert m.hu_unlocked("left") and not m.hu_unlocked("right")
    assert m.grasp_unlocked("left")                           # the grasp unlock is kept
    m.server.pickup_check.survey["calibration"] = "moved camera"
    assert not m.hu_unlocked("left")
    m.closed.set()


def test_grasp_review_keeps_the_hu_unlock(tmp_path, monkeypatch):
    m = web(tmp_path, monkeypatch)
    (tmp_path / "state.json").write_text(json.dumps({"left": {"hu_survey": "survey", "hu_dry_ok": True}}))
    m.job = done_job(tmp_path, "dry")
    m.command(dict(action="review", run=str(tmp_path), centred=True))
    assert m.grasp_unlocked("left") and m.hu_unlocked("left")
    m.closed.set()


def test_hu_plan_rejects_slots_outside_the_hand(tmp_path, monkeypatch):
    m = web(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match="hand slots"):
        m.command(dict(action="hu_plan", slots=["W01"]))
    with pytest.raises(ValueError, match="hand slots"):
        m.command(dict(action="hu_plan", slots=["H18"]))
    m.closed.set()


def test_a_planning_failure_after_lowering_starts_is_a_stop_not_a_skip(tmp_path):
    from scripts import grasp_tile as gt
    j = bare_job()
    j.on_slot, j.slots, j.jaw, j.q, j.side = None, ["H09"], "free", np.zeros(5), {}
    j.hand, j.down, j.pushed, j.dry_down = ["H09"], set(), [], set()
    j.preview_push = lambda *a: None
    j.locate = lambda k, physical: (hp.slot_xy(k), dict(how="printed", off=0.0))
    j.tip_mm = lambda: np.array([-117.0, 0.0, hp.ABOVE_Z_MM])
    j.snapshot = j.say = j.log = lambda *a, **k: None
    j.gate = lambda *a, **k: "c"
    calls = []

    def go_tip(p, roll, what, **kw):
        calls.append(what)
        if what.startswith("lower") and "(2/" in what:
            raise hp.PlanError(f"{what}: cannot reach")
        return {"ok": True}

    j.go_tip = go_tip
    plan = dict(roll=0.0, front_mm=0.0, bias_mm=0.0, room=hp.OPEN_ROOM, lying=())
    with pytest.raises(gt.Halt) as e:
        j.push_slot(1, "H09", plan, dry=False)
    assert not isinstance(e.value, hp.PlanError) and "during the push" in str(e.value)
    assert any(c.startswith("lower") for c in calls)


def test_slots_outside_any_reach_are_named_never_dropped():
    reach = {a: {"H01": reach_row(False, why="too close"), "H09": reach_row(True)} for a in ("left", "right")}
    plan = hp.allocate(reach, ["H01", "H09"])
    assert plan["helper"] == ["H01"] and "H01" in hp.helper_message(plan)


def test_every_push_starts_next_to_a_free_cell_when_it_can():
    # left arm's share after the plan: H17 end first, then the H03 end (H02 empty), H07 still standing
    order = hp.push_order(["H17", "H16", "H15", "H06", "H05", "H04", "H03"],
                          [f"H{i:02}" for i in range(3, 18)])
    assert [k for k, _ in order] == ["H17", "H16", "H15", "H03", "H04", "H05", "H06"]
    assert all(side != 0 for _, side in order)
    assert dict(order)["H17"] == 1 and dict(order)["H16"] == 1 and dict(order)["H04"] == -1
    # right arm after the left: H06 and H13 are already down, so both ends of H07..H12 are free
    right = hp.push_order(["H07", "H08", "H12"], [f"H{i:02}" for i in range(7, 13)])
    assert right[0] == ("H07", -1)


def box(lo, hi, front=0.0, back=-20.0):
    """One finger seen from above: lateral lo..hi, its front edge at front (mm from the fixed tip)."""
    return (lo, hi, np.array([[back, lo], [front, lo], [front, hi], [back, hi]], float))


def test_room_is_measured_to_the_nearest_standing_tile():
    free = hp.OPEN_ROOM[0]
    keep = hp.PITCH_MM - hp.TILE_HALF_MM - hp.NEIGHBOUR_KEEP_MM
    assert hp.room_mm("H05", {"H04", "H06"}) == (keep, keep)
    assert hp.room_mm("H05", {"H03", "H07", "H09"}) == (keep + 23, keep + 23)
    assert hp.room_mm("H01", {"H02"}) == (free, keep) and hp.room_mm("H09", set()) == hp.OPEN_ROOM
    assert hp.lying_cols("H05", {"H06", "H07"}, ["H04", "H05", "H06", "H07"]) == (-23.0,)


def test_no_finger_may_slide_along_the_side_of_the_tile():
    # 2026-12-16: one finger pushed H02's face while the fixed one slid down its side and stopped 4 of 8 runs
    pusher = box(-8.0, 8.0)
    beside = lambda edge: [pusher, box(edge, edge + 10)]
    assert "side of the tile" in hp.placement([beside(11.6)], hp.OPEN_ROOM, 0.0)
    assert "side of the tile" in hp.placement([beside(9.5)], hp.OPEN_ROOM, 0.0)
    slack, contact = hp.placement([beside(16.0)], hp.OPEN_ROOM, 0.0)
    assert slack == pytest.approx(2.0) and contact == 0.0         # 16 is 2 past the 11 + 3 mm that are kept free


def test_placement_keeps_clear_of_standing_tiles_and_pushes_near_the_middle():
    assert "standing tile" in hp.placement([[box(-8, 12)]], (10.0, 10.0), 0.0)
    assert "middle of the tile" in hp.placement([[box(-40, -2)]], hp.OPEN_ROOM, 0.0)
    assert "no finger" in hp.placement([[box(20, 30)]], hp.OPEN_ROOM, 0.0)
    shift, slack, contact = hp.best_shift([[box(0, 16)]], (10.0, 10.0))     # an off centre finger is centred
    assert shift == pytest.approx(-8.0) and slack == pytest.approx(2.0) and contact == 0.0
    with pytest.raises(ValueError, match="no sideways position"):
        hp.best_shift([[box(0, 21)]], (10.0, 10.0))


def _fake_registration(monkeypatch, answers):
    """place_check stand in: the answer depends only on where the tile masks were drawn (their shift)."""
    import scripts.layout_register as lr

    def place_check(model, frame, q, xy, hide_px=None, window_mm=None, margin_min=None, **kw):
        shift, margin, rival = answers[tuple(hide_px)]
        return np.asarray(xy, float) - shift, dict(shift_mm=list(shift), margin_mm=margin,
                                                   rival=None if rival is None else [2.3, 0.0, *rival])
    monkeypatch.setattr(lr, "place_check", place_check)
    job = hp.HuPush.__new__(hp.HuPush)
    job.planner = None
    job.model, job.q = None, None
    job.hide_polygons = lambda q, shift=None: (0.0, 0.0) if shift is None else tuple(float(v) for v in shift)
    return job


def test_first_registration_takes_the_only_self_consistent_correction(monkeypatch):
    # masks at zero favour zero (the 2026-12-15 failure); with its own masks -11 wins and zero's masks agree
    job = _fake_registration(monkeypatch, {(0.0, 0.0): ([-11.0, 0.0], 0.15, [0.0, 0.0]),
                                           (-11.0, 0.0): ([-11.0, 0.0], 0.19, [0.0, 0.0])})
    xy, info = job.first_registration(None, [-104.0, 0.0])
    assert info["shift_mm"] == [-11.0, 0.0] and xy == pytest.approx([-93.0, 0.0])


def test_first_registration_refuses_two_self_consistent_corrections(monkeypatch):
    job = _fake_registration(monkeypatch, {(0.0, 0.0): ([0.0, 0.0], 0.3, [-11.0, 0.0]),
                                           (-11.0, 0.0): ([-11.0, 0.0], 0.3, [0.0, 0.0])})
    with pytest.raises(ValueError, match="two corrections"):
        job.first_registration(None, [-104.0, 0.0])


def test_first_registration_counts_two_answers_closer_than_6_mm_as_one(monkeypatch):
    # 2026-12-19 16:50 (run 20261219-165013-hu-left): candidates -5, +5 and -6, -1 settled at -5, +2 and -6, +5 with
    # their own masks, 3.2 mm apart. One correction: the better line up is kept, its margin counts against the rival
    # 19 mm away. Run on the saved wrist picture this gives -5, +2, which puts the printed DH01 and DH02 crosses
    # within about 3 mm (no correction and the 16:14 one are about 5 mm off).
    job = _fake_registration(monkeypatch, {(0.0, 0.0): ([-5.0, 5.0], 0.138, [-6.0, -1.0]),
                                           (-5.0, 5.0): ([-5.0, 2.0], 0.103, [-4.67, -19.08]),
                                           (-6.0, -1.0): ([-6.0, 5.0], 0.119, [-6.0, -18.0])})
    xy, info = job.first_registration(None, [-61.2, 88.7])
    assert info["shift_mm"] == [-5.0, 2.0] and xy == pytest.approx([-56.2, 86.7])


def test_first_registration_refuses_a_thin_margin(monkeypatch):
    job = _fake_registration(monkeypatch, {(0.0, 0.0): ([-11.0, 0.0], 0.05, [0.0, 0.0]),
                                           (-11.0, 0.0): ([-11.0, 0.0], 0.05, [0.0, 0.0])})
    with pytest.raises(ValueError, match="margin"):
        job.first_registration(None, [-104.0, 0.0])


def test_jittered_hand_tiles_never_overlap():
    from demos.connected_hu import _half_width_mm, separate_hand
    rng = np.random.default_rng(2)
    hand = list(hp.HAND_SLOTS)
    tiles = [dict(name=k, xy=np.asarray(hp.slot_xy(k)) + [0.0, rng.uniform(-3, 3)], facing=180 + rng.uniform(-4, 4))
             for k in hand]
    separate_hand(tiles, hand)
    row = sorted(tiles, key=lambda t: t["xy"][1])
    gaps = [b["xy"][1] - a["xy"][1] - _half_width_mm(a["facing"]) - _half_width_mm(b["facing"])
            for a, b in zip(row, row[1:])]
    assert min(gaps) >= 0.29


def test_the_section_counts_shapes_that_cross_the_height_band(tip_sim):
    # 2026-12-16: a housing with no corner inside the band was missed (H01: 8 mm reported toward H02, 36 mm true)
    cs, sim, plan = tip_sim
    m, q = sim.belief["left"], plan["q"][1]
    shapes = hp._section_shapes(m)
    tip = m.tip(q) - m.base
    band = hp.TILE_TALL_MM + 3 - hp.PUSH_Z_MM
    _, lo, hi = hp.jaw_footprint(m, q)
    rng = np.random.default_rng(0)
    m._fk(q)
    m.d.qpos[m.m.joint("gripper").qposadr[0]] = m.gripper_sign * (hp.closed_grip_raw("left") - m.gripper_zero) / hp.CPR
    import mujoco
    mujoco.mj_kinematics(m.m, m.d)
    n = 0
    for g, _, v, _ in shapes:                    # random points inside every shape, kept when inside the band
        w = rng.dirichlet(np.full(len(v), 0.1), 4000) @ v @ m.d.geom_xmat[g].reshape(3, 3).T + m.d.geom_xpos[g]
        w = (w - tip) * 1000
        inside = w[w[:, 2] <= band]
        n += len(inside)
        assert (inside[:, 1] >= lo - 0.1).all() and (inside[:, 1] <= hi + 0.1).all()
    assert n > 1000


BAD_AT_H03 = dict(roll_deg=-108)      # 2026-12-15: the left camera mount meets the resting right shoulder


def bad_h03(m, seed):
    """Joints in front of H03 with the wrist rolled into the resting right arm (no planner rule involved)."""
    q, err, _ = m.ik(hp.push_points(hp.slot_xy("H03"), front_mm=10.0)[1] / 1000, np.deg2rad(BAD_AT_H03["roll_deg"]), seed)
    assert err < 0.004
    return q


def test_other_arm_clearance_is_a_real_distance(tip_sim):
    cs, sim, _ = tip_sim
    m = sim.belief["left"]
    oa = hp.OtherArm(m, sim.belief["right"], dict(sim.raw["right"]))
    seed = m.q(sim.poses["left"]["hover_test"]["raw"])
    assert oa.clearance_mm(seed)[0] > hp.OTHER_ARM_CLEAR_MM
    gap, pair = oa.clearance_mm(bad_h03(m, seed))
    assert gap <= 0 and "shoulder" in pair
    with pytest.raises(ValueError, match="resting right arm"):
        oa.check([bad_h03(m, seed)])


def test_sim_reports_contact_with_the_other_arms_shoulder(tip_sim):
    cs, sim, _ = tip_sim
    m = sim.belief["left"]
    seed = m.q(sim.poses["left"]["hover_test"]["raw"])
    sim.raw["left"].update(m.raw(bad_h03(m, seed)))
    sim.apply()
    assert any("right arm right_shoulder" in other for _, other in sim.touching("left"))


def test_hull_gap_matches_known_distances():
    box = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float) * 0.01
    assert hp.hull_gap(box, box + [0.03, 0, 0]) == pytest.approx(0.01, abs=2e-6)
    assert hp.hull_gap(box, box + [0.03, 0.03, 0]) == pytest.approx(0.01 * np.sqrt(2), abs=2e-6)
    assert hp.hull_gap(box, box + [0.015, 0, 0]) == 0.0           # overlapping
    assert hp.hull_gap(np.zeros((1, 3)), box + [0.0, 0.02, 0.0]) == pytest.approx(0.01, abs=2e-6)


def test_other_arm_clearance_changes_smoothly_along_a_lowering(tip_sim):
    # 2026-12-16: mj_geomDistance dropped from 16 to 2 mm between samples 0.1 mm apart and stopped every v6 run
    cs, sim, _ = tip_sim
    m = sim.belief["left"]
    oa = hp.OtherArm(m, sim.belief["right"], dict(sim.raw["right"]))
    qa = m.q(dict(shoulder_pan=2887, shoulder_lift=2783, elbow_flex=1087, wrist_flex=3135, wrist_roll=2777))
    qb = m.q(dict(shoulder_pan=2887, shoulder_lift=2838, elbow_flex=1052, wrist_flex=3135, wrist_roll=2777))
    gaps = np.array([oa.clearance_mm(qa + (qb - qa) * t)[0] for t in np.linspace(0, 1, 200)])
    assert np.abs(np.diff(gaps)).max() < 0.3


def test_a_clash_on_any_step_is_found_before_lowering():
    j = bare_job()
    j.on_slot, j.slots, j.jaw, j.q, j.side = None, ["H09"], "free", np.zeros(5), {}
    j.hand, j.down, j.pushed, j.dry_down = ["H09"], set(), [], set()
    j.locate = lambda k, physical: (hp.slot_xy(k), dict(how="printed", off=0.0))
    j.tip_mm = lambda: np.array([-117.0, 0.0, hp.ABOVE_Z_MM])
    j.snapshot = j.say = j.log = lambda *a, **k: None
    j.gate = lambda *a, **k: "c"
    j.go_tip = lambda p, roll, what, **kw: pytest.fail("moved: " + what)
    j.model = SimpleNamespace(q=lambda raw: np.zeros(5))

    def solve_tip(qa, p, roll, what, low=None, extra=0.0):
        if what.startswith("push") and "(2/" in what:
            raise hp.PlanError(f"{what}: too near the other arm")
        return np.zeros(5), {}

    j.solve_tip = solve_tip
    with pytest.raises(hp.PlanError, match="push H09"):           # PlanError: skipped, the operator is told
        j.push_slot(1, "H09", dict(roll=0.0, front_mm=0.0, bias_mm=0.0, room=hp.OPEN_ROOM, lying=()), dry=False)


def test_a_skipped_neighbour_still_counts_as_standing():
    hand = {"H04", "H05", "H06"}
    assert hp.free_side("H04", hand - {"H05", "H06"}) == 2
    assert hp.free_side("H04", hand - {"H06"}) == -1              # H05 was skipped: only the H03 side is free


def test_a_push_is_planned_again_when_the_neighbours_are_not_as_planned(monkeypatch):
    # planned with H08 down, but H08 was skipped and still stands
    j = bare_job()
    j.on_slot, j.side, j.log, j.model, j.q, j.jaw, j.avoid = None, {}, lambda ev: None, None, None, "free", None
    j.hand, j.down, j.pushed, j.dry_down = ["H08", "H09", "H10"], set(), [], set()
    j.locate = lambda k, physical: pytest.fail("went on to the tile")
    seen = []

    def plan_slot(model, xy, q, jaw, avoid=None, room=None, lying=None):
        seen.append((room, lying))
        raise ValueError("too wide")
    monkeypatch.setattr(hp, "plan_slot", plan_slot)
    plan = dict(roll=0.0, front_mm=0.0, bias_mm=0.0, room=hp.room_mm("H09", {"H10"}), lying=(-23.0,))
    with pytest.raises(hp.PlanError, match="neighbours as they are now"):
        j.push_slot(1, "H09", plan, dry=False)
    assert seen == [(hp.room_mm("H09", {"H08", "H10"}), ())]


def test_a_dry_run_checks_the_planned_sequence():
    # nothing falls in a dry run: the slots it has passed count as down, else every later plan is refused
    j = bare_job()
    j.on_slot, j.slots, j.jaw, j.side, j.avoid = None, ["H08", "H09"], "free", {}, None
    j.hand, j.down, j.pushed, j.dry_down = ["H08", "H09"], set(), [], set()
    j.q, j.model = np.zeros(5), None
    j.locate = lambda k, physical: (hp.slot_xy(k), dict(how="printed", off=0.0))
    j.tip_mm = lambda: np.array([-117.0, hp.slot_xy(j.slots[len(j.dry_down)])[1], hp.ABOVE_Z_MM])
    j.snapshot = j.say = j.log = lambda *a, **k: None
    j.preview_push = j.go_tip = j.go_above = lambda *a, **k: None
    base = dict(roll=0.0, front_mm=0.0, bias_mm=0.0)
    j.push_slot(1, "H08", dict(base, room=hp.room_mm("H08", {"H09"}), lying=()), dry=True)
    j.push_slot(2, "H09", dict(base, room=hp.OPEN_ROOM, lying=(-23.0,)), dry=True)      # would replan if H08 stood
    assert j.dry_down == {"H08", "H09"} and j.pushed == []


def test_a_17_tile_hand_still_deals_144_tiles():
    from demos.connected_slice import post_deal
    tiles = post_deal(0, hand=tuple(hp.HAND_SLOTS))
    assert len(hp.HAND_SLOTS) == 17 and len(tiles) == 144
    assert len({t["name"] for t in tiles}) == 144
    assert len(post_deal(0)) == 144 and sum(t["name"].startswith("W") for t in post_deal(0)) == 80


def test_slots_turned_by_the_operator_first_give_the_neighbours_a_free_side():
    hand = [f"H{i:02}" for i in range(3, 18)]
    standing = [k for k in hand if k not in ("H03", "H05")]
    order = dict(hp.push_order(["H17", "H16", "H15", "H14", "H13", "H12", "H07", "H06", "H04"], standing))
    assert all(order.values())
    assert "BEFORE the arms start" in hp.helper_message(dict(helper=["H03", "H05"]))


# Parking (2026-12-16) ----------------------------------------------------------------------------------
class FakeArmServer:
    def __init__(self, pos):
        self.pos, self.calls, self.torque = dict(pos, gripper=2050), [], False
        self.hello = dict(ok=True, pos=dict(self.pos), grasp={}, ranges={"gripper": [2047, 2998]})

    def call(self, cmd, **kw):
        self.calls.append((cmd, kw))
        if cmd == "enable":
            self.torque = True
        if cmd == "release":
            self.torque = False
        if cmd == "move":
            self.pos.update(kw["goal"])
        return dict(ok=True, pos=dict(self.pos), temps={})

    def stop(self):
        pass

    def close(self):
        pass


def park_job(monkeypatch, arm, pos, to="park", avoid=None):
    from scripts import grasp_tile as gt
    from scripts.real_arm_model import RealArmModel
    server = FakeArmServer(pos)
    monkeypatch.setattr(gt, "ArmClient", lambda log, arm: server)
    j = hp.ParkArm.__new__(hp.ParkArm)
    j.a = SimpleNamespace(auto=False)
    j.arm, j.to, j.model, j.avoid, j.on_done = arm, to, RealArmModel(arm=arm), avoid, None
    j.torque_on = j.stop_requested = False
    j.pos_raw, j.start_goal, j.final_raw, j.completed, j.temps = None, None, None, False, {}
    j.max_move = 10000
    j.snapshot = j.say = j.log = lambda *a, **k: None
    j.gate = lambda *a, **k: "c"
    return j, server


def test_park_turns_only_the_base_away_and_lets_go(monkeypatch):
    rest = hp.rest_raw("right")
    j, server = park_job(monkeypatch, "right", rest)
    j.sequence()
    moves = [kw["goal"] for c, kw in server.calls if c == "move"]
    assert moves and all(g["shoulder_pan"] == hp.park_pan(j.model) for g in moves[-1:])
    for g in moves:
        assert {k: v for k, v in g.items() if k != "shoulder_pan"} == {k: v for k, v in rest.items() if k in g and k != "shoulder_pan"}
    assert not server.torque and j.completed and j.final_raw["shoulder_pan"] == hp.park_pan(j.model)
    lo, hi = j.model.ranges["shoulder_pan"]
    assert hp.park_pan(j.model) == lo + 30                       # right: bottom of its reviewed range
    from scripts.real_arm_model import RealArmModel
    left = RealArmModel(arm="left")
    assert hp.park_pan(left) == 1300                       # left: turns outward, never over the hand
    lo, hi = left.ranges["shoulder_pan"]
    assert lo + 30 <= 1300 <= hi - 30


def test_park_refuses_an_arm_that_is_not_folded(monkeypatch):
    from scripts import grasp_tile as gt
    poses = json.loads((gt.WS / gt.POSES_BY_ARM["left"]).read_text())
    j, server = park_job(monkeypatch, "left", poses["hover_test"]["raw"])
    with pytest.raises(gt.Halt, match="not folded"):
        j.sequence()
    assert not any(c == "enable" for c, _ in server.calls)


def test_hu_start_needs_the_other_arm_parked(tmp_path, monkeypatch):
    m = web(tmp_path, monkeypatch, ready_plan())
    (tmp_path / "state.json").write_text(json.dumps({"left": {"hu_survey": "survey", "hu_dry_ok": True}}))
    with pytest.raises(ValueError, match="Park the right arm first"):
        m.command(dict(action="hu_start", arm="left", mode="hu-dry", ack=True))
    with pytest.raises(ValueError, match="park or rest"):
        m.command(dict(action="hu_park", arm="left", to="away", ack=True))
    with pytest.raises(ValueError, match="acknowledged"):
        m.command(dict(action="hu_park", arm="left", to="park", ack=False))
    assert m.status()["hu_parked"] == {"left": False, "right": False}
    m.closed.set()


def test_the_planned_sequence_turns_the_whole_row_without_a_wrong_contact():
    """The regression test for the 2026-12-16 runs (gripper down on H03, finger sliding down H02, jaw low on H10):
    every push of the planned order, in the simulator with all 17 tiles, may only touch the face it pushes."""
    from scripts import connected_sim as cs
    hand = list(hp.HAND_SLOTS)
    order = [("left", ["H05", "H04", "H03", "H02", "H01", "H06", "H17", "H16", "H15", "H14", "H13"]),
             ("right", ["H07", "H08", "H09", "H10", "H11", "H12"])]
    tiles = [dict(name=k, identity="5m", xy=cs.CELLS[k]["xy"], pose="stand", facing=180.0) for k in hand]
    sim = cs.ConnectedSim(tiles, out=cs.OUT / "test_row", tip_physics=True)
    standing, wrong = set(hand), []
    for arm, slots in order:
        other = "left" if arm == "right" else "right"
        m, o = sim.belief[arm], sim.belief[other]
        avoid, seed = hp.OtherArm(m, o, hp.park_raw(o)), m.q(sim.poses[arm]["hover_test"]["raw"])
        sim.raw[other]["shoulder_pan"] = hp.park_pan(o)
        for k in slots:
            standing.discard(k)
            p = hp.plan_slot(m, hp.slot_xy(k), seed, avoid=avoid, room=hp.room_mm(k, standing),
                             lying=hp.lying_cols(k, standing, hand))
            for a, b in zip(p["raw"], p["raw"][1:]):
                for s in np.linspace(0, 1, 40):
                    for j in cs.ARM:
                        sim.raw[arm][j] = int(round(a[j] + (b[j] - a[j]) * s))
                    sim.apply()
                    sim.resolve_pushes()
                    wrong += [(k, *hit) for hit in sim.touching(arm)]
            assert sim.tile_state(sim.tile_index(k))["state"] == "up", k
            assert {t for t in hand if sim.tile_state(sim.tile_index(t))["state"] == "stand"} == standing, k
        sim.raw[arm].update(hp.rest_raw(arm))
        sim.apply()
    assert wrong == [] and not any(e["landed_on_tile"] for e in sim.tip_events)


def test_a_push_that_fails_in_one_order_is_tried_in_another(monkeypatch):
    plan = dict(left=["H03", "H02", "H01"], right=[], helper=[], reasons={})
    down_only = hp.room_mm("H02", {"H01"})

    def fake(model, xy, seed, jaw="free", avoid=None, room=None, lying=()):
        if np.allclose(xy, hp.slot_xy("H02")) and room == down_only:
            raise ValueError("too wide")
        return {}
    monkeypatch.setattr(hp, "plan_slot", fake)
    orders = hp.check_sequence(plan, {"left": None}, {"left": None}, {"left": None}, "right", ["H01", "H02", "H03"])
    # H02 fails only with its higher side free: sweeping up from the free end H01 avoids that
    assert plan["helper"] == [] and [k for k, _ in orders["left"]] == ["H01", "H02", "H03"]
    assert dict(orders["left"])["H02"] == -1


def test_a_push_no_order_allows_goes_to_the_helper(monkeypatch):
    plan = dict(left=["H03", "H02", "H01"], right=[], helper=[], reasons={})

    def fake(model, xy, seed, jaw="free", avoid=None, room=None, lying=()):
        if np.allclose(xy, hp.slot_xy("H02")):
            raise ValueError("out of reach")
        return {}
    monkeypatch.setattr(hp, "plan_slot", fake)
    orders = hp.check_sequence(plan, {"left": None}, {"left": None}, {"left": None}, "left", ["H01", "H02", "H03"])
    assert plan["helper"] == ["H02"] and "out of reach" in plan["reasons"]["H02"]
    assert {k for k, _ in orders["left"]} == {"H01", "H03"}


def test_the_order_search_starts_a_block_between_standing_tiles_when_the_ends_fail(monkeypatch):
    # the left arm's H01 only plans with H02 down (2026-12-16): start inside the block, sweep down to H01
    plan = dict(left=["H07", "H06", "H05", "H04", "H03", "H02", "H01"], right=["H08"], helper=[], reasons={})

    def fake(model, xy, seed, jaw="free", avoid=None, room=None, lying=()):
        k = min(hp.ALL_HAND_SLOTS, key=lambda s: np.linalg.norm(hp.slot_xy(s) - xy))
        if k == "H01" and room[1] < 20:
            raise ValueError("gripper reaches H03")
        if max(room) < 20 and k not in ("H05", "H06"):
            raise ValueError("too wide between two standing tiles")
        return {}
    monkeypatch.setattr(hp, "plan_slot", fake)
    slots = [f"H{i:02}" for i in range(1, 9)]
    orders = hp.check_sequence(plan, {"left": 1, "right": 1}, {"left": 0, "right": 0}, {"left": 0, "right": 0},
                               "left", slots)
    seq = [k for k, _ in orders["left"]]
    assert plan["helper"] == [] and seq[0] in ("H05", "H06") and seq.index("H02") < seq.index("H01")
    assert dict(orders["left"])["H01"] == 2 and orders["right"] == [("H08", 2)]     # H07 down, no H09 here


def test_a_run_follows_the_planned_order():
    j = bare_job()
    args = hp.args_for("left", ["H01", "H02", "H03"], hand=["H01", "H02", "H03"], order=["H02", "H01", "H03"])
    standing = {"H01", "H02", "H03"}
    order = []
    for k in args.order:
        order.append((k, hp.free_side(k, standing)))
        standing.discard(k)
    assert order == [("H02", 0), ("H01", 2), ("H03", 2)]


@pytest.mark.parametrize("slots, arm, near", [(["H08", "H07"], "left", (10.0, 200.0)), (["H05", "H06"], "right", (200.0, 10.0)),
                                              (["H07"], "left", (10.0, 200.0))])
def test_a_push_with_no_standing_neighbour_is_planned_like_the_sweep(slots, arm, near):
    """2026-12-20: H07, the left arm's last slot in the hu with both arms, was planned centred (bias -3.5) with both
    neighbours down and stayed standing in 5 of 6 real runs. It is planned as if the next slot of the sweep stood, and
    keeps the room it was asked for so the run does not plan it again."""
    asked, logs = [], []

    def fake(xy, seed, **around):
        asked.append(tuple(around["room"]))
        if around["room"] == fail_on:
            raise ValueError("no plan")
        return dict(room=tuple(around["room"]), bias_mm=18.5)
    me = SimpleNamespace(slots=slots, arm=arm, log=logs.append, _plan_push=fake)
    me.sweep_toward = lambda: hp.HuPush.sweep_toward(me)
    fail_on = None
    p = hp.HuPush.plan_push(me, (0, 0), None, room=hp.OPEN_ROOM, lying=())
    assert asked == [near] and p["room"] == hp.OPEN_ROOM and p["planned_room"] == near
    asked.clear()
    p = hp.HuPush.plan_push(me, (0, 0), None, room=(9.6, 200.0), lying=())      # a neighbour really stands: as before
    assert asked == [(9.6, 200.0)] and "planned_room" not in p
    asked.clear()
    fail_on = near                                                              # does not plan: the open room as before
    p = hp.HuPush.plan_push(me, (0, 0), None, room=hp.OPEN_ROOM, lying=())
    assert asked == [near, hp.OPEN_ROOM] and "planned_room" not in p and "sweep_room_refused" in logs[-1]


# Planning process (2026-12-16) --------------------------------------------------------------------------
@pytest.fixture(scope="module")
def left_planner():
    from scripts import grasp_tile as gt
    from scripts.hu_plan_worker import PlanWorker
    from scripts.real_arm_model import RealArmModel
    m, r = RealArmModel(arm="left"), RealArmModel(arm="right")
    avoid = hp.OtherArm(m, r, hp.park_raw(r))
    seed = m.q(json.loads((gt.WS / gt.POSES_BY_ARM["left"]).read_text())["hover_test"]["raw"])
    stop = {"now": False}
    w = PlanWorker(m, avoid, seed, lambda: stop["now"])
    yield m, avoid, seed, w, stop
    w.close()


def test_the_planning_process_gives_the_same_plan(left_planner):
    m, avoid, seed, w, _ = left_planner
    around = dict(room=(10.0, 200.0), lying=(23.0,))
    here = hp.plan_slot(m, hp.slot_xy("H16"), seed, "free", avoid=avoid, **around)
    there = w.plan(hp.slot_xy("H16"), seed, "free", **around)
    assert there["raw"] == here["raw"] and there["room"] == here["room"] and there["lying"] == here["lying"]
    assert np.allclose(there["q"], here["q"]) and there["bias_mm"] == here["bias_mm"]
    with pytest.raises(ValueError, match="cannot reach"):
        w.plan([400.0, 0.0], seed, "free", **around)


def test_the_planning_process_refuses_another_arm_model(left_planner, monkeypatch):
    from scripts import hu_plan_worker as hw
    m, avoid, seed, _, _ = left_planner
    real = hw.fingerprint
    monkeypatch.setattr(hw, "fingerprint", lambda *a: [v + 0.5 for v in real(*a)])
    with pytest.raises(hw.WorkerError, match="same arm model"):
        hw.PlanWorker(m, avoid, seed)


def test_stop_ends_a_running_plan(left_planner):
    from scripts.hu_plan_worker import WorkerError
    _, _, seed, w, stop = left_planner          # last test on this planner: the stop ends its process
    stop["now"] = True
    t0 = time.monotonic()
    with pytest.raises(WorkerError, match="stop pressed"):
        w.plan(hp.slot_xy("H05"), seed, "free", room=(10.0, 10.0), lying=())
    assert time.monotonic() - t0 < 1.0 and w.p.poll() is not None


def test_a_path_too_near_the_other_arm_takes_a_checked_detour_or_none():
    # 2026-12-16, real geometry: dry run from above H02 to above H01 with the right arm parked
    from scripts import grasp_tile as gt
    from scripts.real_arm_model import RealArmModel
    m, r = RealArmModel(arm="left"), RealArmModel(arm="right")
    j = hp.HuPush.__new__(hp.HuPush)
    j.model, j.avoid, j.planner = m, hp.OtherArm(m, r, hp.park_raw(r)), None
    seed = m.q(json.loads((gt.WS / gt.POSES_BY_ARM["left"]).read_text())["hover_test"]["raw"])
    start, goal, r2, r1 = [-126.0, -160.0, 60.0], [-122.0, -194.0, 60.0], np.radians(-90), np.radians(-11)
    j.q = m.q(m.raw(m.ik(np.array(start) / 1000, r2, seed)[0]))
    moves, gaps, avoid = [], [], j.avoid

    def go_tip(p, roll, what, **kw):
        _, raw = j.solve_tip(j.q, p, roll, what, kw.get("low_ok_mm"))       # every part passes the normal checks
        moves.append(what)
        qb = m.q(raw)
        gaps.append(min(avoid.clearance_mm(j.q + (qb - j.q) * t)[0] for t in np.linspace(0, 1, 60)))
        j.q = qb
        return {"ok": True}
    j.go_tip = go_tip
    with pytest.raises(hp.PlanError, match="right arm"):
        j.solve_tip(j.q, goal, r1, "straight", hp.TRAVEL_LOW_MM)
    j.go_above(goal, r1, "move above H01")
    assert len(moves) > 1 and min(gaps) >= hp.OTHER_ARM_CLEAR_MM and np.allclose(j.tip_mm(), goal, atol=2.0) and abs(j.q[4] - r1) < 0.01
    moves.clear()
    j.avoid = SimpleNamespace(check_path=lambda *a, **k: (_ for _ in ()).throw(ValueError("too near")))
    with pytest.raises(hp.PlanError, match="too near"):
        j.go_above(start, r2, "back")
    assert moves == []


# Tile row, sag and push height (2026-12-16, after the first real left dry run and push) -------------------------
ROW_DATA = __import__("pathlib").Path(__file__).parent / "data" / "hu_row_20261216"


def real_row_job(slot_frames):
    """bare_job on the left arm model, fed the real wrist pictures of the 20:09 dry run."""
    import cv2
    from scripts.real_arm_model import RealArmModel
    meta = json.loads((ROW_DATA / "frames.json").read_text())
    j = bare_job()
    j.model = RealArmModel(arm="left")
    j.hand, j.pushed, j.down, j.reg_age, j.registration = list(hp.ALL_HAND_SLOTS), [], set(), 0, {}
    j.log = j.say = lambda *a, **k: None
    frames = {k: cv2.imread(str(ROW_DATA / f"{k}.png")) for k in slot_frames}
    return j, meta, frames


def test_masks_of_far_tiles_stay_small_and_fast():
    # the far end of the row projected to millions of pixels: drawing the masks above H01 took 33 s and hid all
    j, meta, _ = real_row_job([])
    q = j.model.q(meta["q_raw"]["H01"])
    t0 = time.monotonic()
    polys = j.hide_polygons(q, np.zeros(2))
    assert time.monotonic() - t0 < 1.0
    assert polys and max(np.abs(p).max() for p in polys) < 20000


def test_a_registration_that_jumps_along_the_row_is_corrected_by_the_tiles():
    j, meta, frames = real_row_job(["H03", "H02", "H01"])
    j.shift = list(meta["shift_before"]["H03"])
    got = {}
    for k in ("H03", "H02", "H01"):
        j.q = j.model.q(meta["q_raw"][k])
        j.wrist_frame = lambda *_a, k=k: frames[k]
        t0 = time.monotonic()
        xy, r = j.locate(k, set(hp.ALL_HAND_SLOTS))
        assert time.monotonic() - t0 < 2.0
        got[k] = (list(j.shift), r)
    # alone, the printed layout put H01 11 mm off (+12 against +1 at H03); the tiles keep it near the neighbours
    assert abs(got["H01"][0][1] - got["H03"][0][1]) < 3.0
    assert got["H03"][1]["how"] == "tile"
    for k in ("H03", "H02", "H01"):
        assert abs(got[k][1]["off"]) < 2.0, (k, got[k])


def test_an_empty_slot_is_seen_and_announced():
    j, meta, frames = real_row_job(["H17"])
    j.shift = list(meta["shift_before"]["H17"])
    j.q = j.model.q(meta["q_raw"]["H17"])
    j.wrist_frame = lambda *_a: frames["H17"]
    with pytest.raises(hp.EmptySlot, match="no tile stands at H17"):
        j.locate("H17", set(hp.ALL_HAND_SLOTS))
    assert j.row.off[16] == pytest.approx(-9.2, abs=1.5)        # the tile beside it, 9 mm toward lower numbers


def test_tiles_pushed_together_are_named_in_order_and_give_the_room():
    from scripts.hand_row import HandRow
    row = HandRow({hp.slot_no(k): float(hp.slot_xy(k)[1]) for k in hp.ALL_HAND_SLOTS})
    # H12 to H16 measured 22.3 mm apart, 6 to 9 mm toward lower numbers (the real row)
    seen = dict(tiles=[dict(lo=y - 11.15, hi=y + 11.15, x=0.0) for y in
                       (hp.slot_xy(f"H{n}")[1] - 6.2 - 0.7 * (n - 12) for n in range(12, 17))], cuts=[],
                cover=lambda lo, hi: (1.0, 1.0))
    r = row.read(14, seen, 0.0, set(range(1, 18)))
    assert r["how"] == "tile" and sorted(r["tiles"]) == [12, 13, 14, 15, 16]
    assert r["off"] == pytest.approx(-7.6, abs=0.05)
    assert row.apart(14, 15) == pytest.approx(22.3, abs=0.05)
    keep = 22.3 - hp.TILE_HALF_MM - hp.NEIGHBOUR_KEEP_MM
    assert hp.room_mm("H14", {"H13", "H15"}, row) == pytest.approx((keep, keep), abs=0.1)
    assert hp.room_mm("H14", {"H13", "H15"}) == (10.0, 10.0)        # printed pitch without the row


def test_only_a_finger_low_on_the_face_counts_as_pushing():
    # the pushing finger hung above the face top at 25 mm (it slid over H02's top in the row replay)
    high, low_ok = [[box(-8.0, 8.0)]], [[box(-8.0, 8.0)]]
    assert "no finger" in hp.placement(high, hp.OPEN_ROOM, 0.0, low=[[]])
    assert hp.placement(high, hp.OPEN_ROOM, 0.0, low=low_ok) == hp.placement(high, hp.OPEN_ROOM, 0.0)


class SaggingServer:
    """arm_server stand in whose joints stop short like the real left arm (lift +7, elbow +6, base 4 short)."""

    def __init__(self):
        self.hello = dict(ranges={j: [500, 3500] for j in ("shoulder_pan", "shoulder_lift", "elbow_flex",
                                                           "wrist_flex", "wrist_roll", "gripper")})
        self.sent, self.last_pan = [], None

    def move(self, goal, what, **kw):
        self.sent.append(dict(goal))
        pos = dict(goal, shoulder_lift=goal["shoulder_lift"] + 7, elbow_flex=goal["elbow_flex"] + 6)
        if self.last_pan is not None and goal["shoulder_pan"] != self.last_pan:
            pos["shoulder_pan"] = goal["shoulder_pan"] - 4 * int(np.sign(goal["shoulder_pan"] - self.last_pan))
        self.last_pan = goal["shoulder_pan"]
        return dict(ok=True, pos=pos)


def test_the_trim_brings_the_sagging_joints_to_the_plan_within_the_ranges():
    j = bare_job()
    srv = SaggingServer()
    j.client, j.move, j.log = srv, srv.move, lambda *a: None
    plan = dict(shoulder_pan=2000, shoulder_lift=2000, elbow_flex=2000, wrist_flex=2000, wrist_roll=2000)
    errs = []
    for n in range(5):
        raw = dict(plan, shoulder_pan=2000 + 50 * n)
        r = j.move_trimmed(raw, "step")
        errs.append(max(abs(r["pos"][k] - raw[k]) for k in ("shoulder_lift", "elbow_flex")))
    assert errs[0] == 7 and errs[-1] <= 1
    assert all(abs(t) <= hp.TRIM_MAX_RAW for t in j.trim.values())
    assert srv.sent[-1]["shoulder_pan"] == 2200 + hp.PAN_LEAD_RAW            # leads in the turn direction
    # never past a reviewed range less the margin
    srv.hello["ranges"]["shoulder_lift"] = [500, 2000 + hp.RANGE_MARGIN + 2]
    j.move_trimmed(dict(plan, shoulder_lift=2000), "near the end of the range")
    assert srv.sent[-1]["shoulder_lift"] <= 2002


def test_a_finished_hu_push_is_remembered_when_another_run_replaces_it(tmp_path, monkeypatch):
    # 2026-12-16: left pushed 10 tiles, 'left arm to default' replaced the run, every right arm step stayed grey
    m = web(tmp_path, monkeypatch, ready_plan(left=["H10", "H11"], right=["H09"]))
    m.job = dict_job = done_job(tmp_path, "hu")
    dict_job.pushed, dict_job.empty = ["H10"], ["H11"]
    with m.lock:
        m._retire_hu()
        m.job = done_job(tmp_path, "default")       # what any other run start does
    assert m.hu_done == {"H10", "H11"}
    from scripts import motion_guide as mg
    steps = mg.hu_guide(m.hu, {"left": True}, {"left": True}, m.hu_done)
    assert next(r for r in steps if r["state"] == "now")["title"] == "Dry run with the right arm"
    rec = json.loads((tmp_path / wm.HU_PROGRESS).read_text())
    assert rec["done"] == ["H10", "H11"] and rec["left"] == ["H10", "H11"]
    # a restarted dashboard takes it back for the same plan, and only for the same plan
    m2 = web(tmp_path, monkeypatch)
    assert m2._restored_hu_done(ready_plan(left=["H10", "H11"], right=["H09"]))[0] == {"H10", "H11"}
    assert m2._restored_hu_done(ready_plan(left=["H11", "H10"], right=["H09"]))[0] == set()
    assert m2._restored_hu_done(ready_plan(left=["H10", "H11"], right=["H09"], survey="other"))[0] == set()
    rec["saved_unix"] -= wm.HU_RESTORE_S + 1
    (tmp_path / wm.HU_PROGRESS).write_text(json.dumps(rec))
    assert m2._restored_hu_done(ready_plan(left=["H10", "H11"], right=["H09"]))[0] == set()


def test_one_press_pushes_the_whole_hand_without_a_continue_per_tile(tmp_path, monkeypatch):
    """2026-12-17 operator: "go for whole hu push". The page's one press (direct) makes the run auto: after torque on
    every tile's Continue answers itself. Without direct (an old page) every tile still asks."""
    started = []

    class Job:
        def __init__(self, args, *a):
            self.__dict__.update(vars(done_job(tmp_path, "hu")))
            self.a = args
            started.append(self)

    for direct, auto in ((True, True), (False, False)):
        m = web(tmp_path, monkeypatch, ready_plan())
        (tmp_path / "state.json").write_text(json.dumps({"left": {"hu_survey": "survey", "hu_dry_ok": True}}))
        m.server.feeds = {"rgb": object(), "left": object()}
        m.hu_parked["right"] = {"shoulder_pan": 2000}
        monkeypatch.setattr(wm, "grasp_approved", lambda arm: (True, ""))
        monkeypatch.setattr(wm, "WebHuPush", Job)
        monkeypatch.setattr(wm.hu_push, "OtherArm", lambda *a: None)
        monkeypatch.setattr(m, "_other_processes", lambda: [])
        monkeypatch.setattr(m, "_model", lambda arm: SimpleNamespace(base=np.zeros(3)))
        monkeypatch.setattr(m, "_launch_job", lambda job: None)
        m.command(dict(action="hu_start", arm="left", mode="hu", ack=True, direct=direct))
        assert started[-1].a.auto is auto and started[-1].a.direct is direct
        m.closed.set()


def test_an_auto_run_answers_continue_only_with_torque_on_and_a_stop_still_ends_it():
    from scripts import grasp_tile as gt
    j = hp.HuPush.__new__(hp.HuPush)
    logged = []
    j.a = SimpleNamespace(auto=True)
    j.log = logged.append
    j.stop_requested, j.torque_on = False, True
    assert j.gate("Above H05 (5/9). Press c to lower beside it and push it face up.") == "c"
    assert logged and "auto_continue" in logged[-1]
    j.stop_requested = True
    with pytest.raises(gt.Halt):
        j.gate("Above H06 (6/9). Press c to lower beside it and push it face up.")


def _remembering(tmp_path, monkeypatch, rows, weak=None, error=None, calibration="k"):
    """register_slot of one slot with no correction yet, and hu_prior.json holding rows (slot, shift) of this arm."""
    import time as _time
    import scripts.grasp_tile as gt
    (tmp_path / hp.HU_PRIOR_FILE).write_text(json.dumps({"left": [
        dict(calibration="k", slot=s, shift_mm=list(sh), margin_mm=0.2, time=_time.time() - 60 * i, run="r")
        for i, (s, sh) in enumerate(reversed(rows))][::-1]}))
    job = hp.HuPush.__new__(hp.HuPush)
    job.out, job.arm, job.calibration = tmp_path / "run", "left", dict(key=calibration)
    job.shift, job.reg_age, job.registration, job.q, job.model = None, 0, {}, None, None
    job.said, job.logged = [], []
    job.say, job.log = job.said.append, job.logged.append
    job.wrist_frame = lambda purpose: "frame"
    job.hide_polygons = lambda q, shift=None: None
    monkeypatch.setattr(hp, "slot_xy", lambda k: np.array([-104.0, -23.0]))

    def first(frame, xy):
        if weak is not None:
            shift, rival = weak
            info = dict(shift_mm=list(shift), margin_mm=0.08, rival=None if rival is None else [1.0, 0.0, *rival])
            raise hp.WeakLineUp("the printed layout lines up almost as well elsewhere", np.asarray(xy) - shift, info)
        if error is not None:
            raise ValueError(error)
        return np.asarray(xy) - [1.0, -1.0], dict(shift_mm=[1.0, -1.0], margin_mm=0.3)
    job.first_registration = first
    return job


def test_a_weak_first_line_up_counts_when_this_arm_measured_it_before(tmp_path, monkeypatch):
    """2026-12-19 21:40, H08: margin 0.08, best -2 -1. The left arm measured -2 -2 at H08 and 1 1 at H10 that day."""
    near = [("H09", (1.0, 1.0)), ("H10", (1.0, 1.0)), ("H08", (-2.0, -2.0)), ("H11", (-1.0, -3.0)), ("H10", (1.0, 1.0))]
    job = _remembering(tmp_path, monkeypatch, near, weak=((-2.0, -1.0), (-2.0, 21.0)))
    xy = job.register_slot("H08")
    assert xy == pytest.approx([-102.0, -22.0]) and job.shift == pytest.approx([-2.0, -1.0])
    assert job.registration["H08"]["accepted_by"] == "agrees with earlier pushes"
    assert len(json.loads((tmp_path / hp.HU_PRIOR_FILE).read_text())["left"]) == 5     # not remembered again
    # its runner up being one of them too is no answer: then the median of the five is used as a reuse
    job = _remembering(tmp_path, monkeypatch, near, weak=((-2.0, -1.0), (1.0, 0.0)))
    assert job.register_slot("H08") == pytest.approx([-105.0, -24.0])
    assert job.registration["H08"]["remembered"] and job.reg_age == hp.REG_REUSE_MAX


def test_a_refused_first_line_up_uses_the_remembered_correction_only_when_it_is_clear(tmp_path, monkeypatch):
    tight = [("H09", (-2.0, -2.0)), ("H10", (-1.0, -3.0)), ("H08", (-2.0, -2.0))]
    job = _remembering(tmp_path, monkeypatch, tight, error="two corrections both fit the printed layout")
    assert job.register_slot("H08") == pytest.approx([-102.0, -21.0])       # the median, -2 -2
    assert "last 3 pushes nearby" in job.said[-1]
    spread = [("H09", (-5.0, -5.0)), ("H10", (4.0, 4.0))]
    job = _remembering(tmp_path, monkeypatch, spread, error="two corrections both fit the printed layout")
    with pytest.raises(hp.gt.Halt, match="disagree too much"):
        job.register_slot("H08")
    other = _remembering(tmp_path, monkeypatch, tight, error="two corrections", calibration="another")
    with pytest.raises(hp.gt.Halt, match="could not line up"):
        other.register_slot("H08")
    far = _remembering(tmp_path, monkeypatch, tight, error="two corrections")
    rows = json.loads((tmp_path / hp.HU_PRIOR_FILE).read_text())
    for r in rows["left"]:
        r["time"] -= 13 * 3600
    (tmp_path / hp.HU_PRIOR_FILE).write_text(json.dumps(rows))
    with pytest.raises(hp.gt.Halt, match="could not line up"):
        far.register_slot("H08")


def test_an_accepted_line_up_is_remembered_for_the_next_runs(tmp_path, monkeypatch):
    job = _remembering(tmp_path, monkeypatch, [])
    job.register_slot("H08")
    rows = json.loads((tmp_path / hp.HU_PRIOR_FILE).read_text())["left"]
    assert [(r["slot"], r["shift_mm"], r["calibration"]) for r in rows] == [("H08", [1.0, -1.0], "k")]
