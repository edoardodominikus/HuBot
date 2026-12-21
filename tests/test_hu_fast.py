"""scripts/hu_fast.py (2026-12-17): two trajectories per tile. Arm models and fakes only, nothing real is opened."""
import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import dual_hu_plan as dhp
from scripts import grasp_tile as gt
from scripts import hu_fast as hf
from scripts import hu_push as hp

LIM = dict(v=200.0, a=600.0, dt=0.02, v_slow=20.0)
ARM = gt.ARM


@pytest.fixture(scope="module")
def arms():
    m = {a: gt.RealArmModel(arm=a) for a in ("left", "right")}
    ht = {a: json.loads((gt.WS / gt.POSES_BY_ARM[a]).read_text())["hover_test"]["raw"] for a in m}
    return m, ht


def request(m, ht, k, off=(0.0, 0.0), lead=(0, 0, 0, 0, 0), standing=()):
    xy = np.asarray(hp.slot_xy(k), float)
    around = dict(room=hp.room_mm(k, set(standing)), lying=())
    plan = hp.plan_slot(m, xy, m.q(ht), "free", **around)
    raw = [float(plan["raw"][0][j]) for j in ARM]            # standing above the printed slot
    return dict(xy=(xy + off).tolist(), roll=plan["roll"], jaw="free", raw=raw, goal=raw, lead=list(lead), lim=LIM,
                room=list(around["room"]), lying=[])


CASES = [("left", "H17", "H16"), ("left", "H07", None), ("right", "H01", "H02"), ("right", "H06", "H07")]


@pytest.mark.parametrize("arm,k,next_to", CASES)
def test_the_stroke_is_complete_and_the_slow_part_starts_above_the_tiles(arms, arm, k, next_to):
    m, ht = arms[0][arm], arms[1][arm]
    r = request(m, ht, k, off=(2.0, -3.5), standing=[next_to] if next_to else [])
    t = hf.plan_lower_push(m, None, r)
    assert "off" not in t, t.get("off")
    tip = lambda p: m.tip(m.q(dict(zip(ARM, p)))) * 1000
    low, push = t["lower"], t["push"]
    assert 31.5 <= tip(low[t["slow_from"]])[2] <= hf.SLOW_FROM_MM + 1        # still above the 30 mm tiles
    assert min(tip(p)[2] for p in low[:t["slow_from"]]) > 31.5
    want = hp.push_points(r["xy"], front_mm=t["plan"]["front_mm"], bias_mm=t["plan"]["bias_mm"])
    assert np.linalg.norm(tip(low[-1]) - want[1]) < 1.0
    assert np.linalg.norm(tip(push[t["stroke"] - 1]) - want[2]) < 1.0        # the corner is not rounded off
    stroke = np.array([tip(p) for p in push[:t["stroke"]]])
    assert np.abs(stroke[:, 2] - hp.PUSH_Z_MM).max() < 1.0 and np.abs(stroke[:, 1] - want[1][1]).max() < 1.0
    assert np.linalg.norm(tip(push[-1]) - want[3]) < 1.0


@pytest.mark.parametrize("arm,k,next_to", CASES)
def test_the_motor_servers_own_check_accepts_every_trajectory(arms, arm, k, next_to):
    sys.path.insert(0, str(gt.WS / "scripts"))
    import stream_motion
    m, ht = arms[0][arm], arms[1][arm]
    cfg = json.loads((gt.WS / gt.MOTION_BY_ARM[arm]).read_text())
    r = request(m, ht, k, off=(0, 4), standing=[next_to] if next_to else [], lead=(-1, -8, -15, -4, 0))
    t = hf.plan_lower_push(m, None, r)
    assert "off" not in t, t.get("off")
    p = hp.push_points(hp.slot_xy(k), front_mm=0)[0]
    above = hf.plan_above(m, None, dict(r, raw=list(t["push"][-1]), goal=list(t["push"][-1]), p=(p + [0, 23, 0]).tolist()
                                        if arm == "right" else (p - [0, 23, 0]).tolist()))
    assert "off" not in above, above.get("off")

    def served(pts, **kw):
        here = dict(zip(ARM, pts[0]))
        mo = stream_motion.Motion.__new__(stream_motion.Motion)
        mo.cfg, mo.grasp = cfg["streaming"], cfg["grasp"]
        mo.arm = SimpleNamespace(ranges={j: cfg["validated_ranges_raw"][j] for j in ARM}, holding=True)
        mo.io = SimpleNamespace(read=lambda: here)
        return mo.validate_traj(dict(dt=0.02, points=[{"q": {j: float(v) for j, v in zip(ARM, q)}} for q in pts], **kw))
    served(t["lower"], slow_from=t["slow_from"], contact=dict(joints=gt.CONTACT_JOINTS, delta=20))
    served(t["goals"])
    served(above["points"])


@pytest.mark.parametrize("arm,k,next_to", CASES)
def test_the_real_arms_lag_no_longer_shortens_the_push(arms, arm, k, next_to):
    """Run 20261217-171706: the right jaws came only 9 to 10 mm past the face at tile height, 4 mm low."""
    m, ht = arms[0][arm], arms[1][arm]
    r = request(m, ht, k, standing=[next_to] if next_to else [], lead=(-3, 2, -3, -3, 0))
    t = hf.plan_lower_push(m, None, r)
    assert "off" not in t, t.get("off")
    lag = hf.lag_of(arm)
    past, z_face, low = hf.stroke_of(m, hf.follow(lag, t["goals"], t["push"][0], 0.02), r["xy"])
    assert 16 < past < 20 and 23 < z_face < 27 and low > 22
    if arm == "right":                  # the same push without running ahead is the short one that was measured
        assert hf.stroke_of(m, hf.follow(lag, t["push"] + np.array([-3, 2, -3, -3, 0]), t["push"][0], 0.02), r["xy"])[0] < past - 2


def test_a_push_predicted_short_is_not_sent(arms, monkeypatch):
    m, ht = arms[0]["right"], arms[1]["right"]
    monkeypatch.setattr(hf, "stroke_of", lambda *a: (8.0, 25.0, 24.0))
    t = hf.plan_lower_push(m, None, request(m, ht, "H03"))
    assert "8 mm past" in t["off"] and "lower" not in t


def test_a_known_roll_that_no_longer_fits_is_planned_again(arms, monkeypatch):
    calls = []

    def plan_slot(model, xy, seed, jaw, rolls=None, **kw):
        calls.append(rolls)
        if rolls is not None:
            raise ValueError("no room")
        raise ValueError("nowhere")
    monkeypatch.setattr(hp, "plan_slot", plan_slot)
    with pytest.raises(ValueError, match="nowhere"):
        hf.plan_lower_push(arms[0]["left"], None, dict(xy=[0, 0], roll=0.1, jaw="free", raw=[2048] * 5, room=(9, 9), lying=()))
    assert calls == [[0.1], None]


def test_the_other_arm_too_near_gives_no_trajectory(arms):
    m, ht = arms[0]["left"], arms[1]["left"]
    r = request(m, ht, "H09")

    class Near:
        def check(self, qs, what="", extra_mm=0.0):
            raise ValueError(f"{what}: too near")
    q = m.q(dict(zip(ARM, r["raw"])))
    plan = hp.plan_slot(m, np.asarray(r["xy"]), q, "free", rolls=[r["roll"]], room=tuple(r["room"]))
    with pytest.raises(hf.FastOff, match="too near"):
        hf._trajectories(m, Near(), r, plan, np.asarray(r["xy"]), q)


class Base:
    """hu_push.HuPush as far as the fast push uses it, with a recording motor client."""

    def __init__(self, reply=None):
        self.hand, self.down, self.pushed, self.empty, self.side = list(hp.HAND_SLOTS), set(), [], [], {}
        self.slots, self.on_slot, self.shift, self.jaw, self.planner, self.avoid = ["H17"], None, [0, 0], "free", None, None
        from scripts.hand_row import HandRow
        self.row = HandRow({hp.slot_no(k): float(hp.slot_xy(k)[1]) for k in hp.ALL_HAND_SLOTS})
        self.a, self.stop_requested, self.out = SimpleNamespace(dry_run=False), False, "/tmp"
        self.sent, self.slow, self.events, self.reply = [], [], [], reply or (lambda cmd, kw: None)
        self.client = SimpleNamespace(call=self.call, hello=dict(
            grasp=dict(descend_speed_raw_per_s=20, contact_lag_delta_raw=20), ranges={j: [0, 4095] for j in ARM}))

    def call(self, cmd, **kw):
        r = self.reply(cmd, kw)
        if r is None and cmd == "traj":
            self.sent.append(kw)
            self.pos_raw = {j: int(round(v)) for j, v in kw["points"][-1]["q"].items()}
        return r or dict(ok=True, pos=dict(self.pos_raw))

    def travel_limits(self):
        return dict(max_speed_raw_per_s=200, max_accel_raw_per_s2=600, rates_hz=[30, 50])

    def check(self, r, what):
        if r.get("ok") or r.get("contact"):
            return r
        raise gt.Halt(what)

    def push_slot(self, *a):
        self.slow.append("whole push")

    def push_steps(self, *a):
        self.slow.append("steps")

    def go_above(self, *a, **kw):
        self.slow.append("above")

    def log(self, e):
        self.events.append(e)

    def locate(self, k, physical):
        return np.asarray(hp.slot_xy(k), float) + [1.0, 2.0], dict(how="tile", off=2.0)

    check_temps = say = snapshot = lambda self, *a: None
    tip_mm = lambda self: np.zeros(3)


class Fast(hf.FastPush, Base):
    pass


def ready(arms, **kw):
    m, ht = arms[0]["left"], arms[1]["left"]
    j = Fast(**kw)
    j.model = m
    plan = hp.plan_slot(m, hp.slot_xy("H17"), m.q(ht), "free", room=hp.room_mm("H17", set(j.hand) - {"H17"}))
    j.pos_raw = {a: int(plan["raw"][0][a]) for a in ARM}
    return j, plan


def test_a_tile_is_two_trajectories_and_only_the_lowering_is_contact_checked(arms):
    j, plan = ready(arms)
    j.push_slot(1, "H17", plan, False)
    assert [s["label"] for s in j.sent] == ["lower_beside_H17", "push_H17"] and not j.slow and j.pushed == ["H17"]
    assert j.sent[0]["contact"]["delta"] == 20 and j.sent[0]["slow_from"] > 0
    assert "contact" not in j.sent[1] and "slow_from" not in j.sent[1]


def test_a_contact_while_lowering_stops_before_the_push(arms):
    def reply(cmd, kw):
        if cmd == "traj" and "contact" in kw:
            return dict(ok=False, contact=True, reason="contact", pos=dict(kw["points"][-1]["q"]))
    j, plan = ready(arms, reply=reply)
    with pytest.raises(gt.Halt, match="contact while lowering"):
        j.push_slot(1, "H17", plan, False)
    assert not j.pushed and not j.sent


def test_a_refused_lowering_uses_the_slow_steps_and_a_refused_push_stops(arms):
    no = dict(ok=False, error="ValueError: too fast")
    j, plan = ready(arms, reply=lambda cmd, kw: dict(no) if cmd == "traj" else None)
    j.push_slot(1, "H17", plan, False)
    assert j.slow == ["above", "steps"] and any("fast_off" in e for e in j.events)
    j, plan = ready(arms, reply=lambda cmd, kw: dict(no) if cmd == "traj" and "contact" not in kw else None)
    with pytest.raises(gt.Halt, match="before the push"):
        j.push_slot(1, "H17", plan, False)


def test_stop_sends_nothing_more(arms):
    j, plan = ready(arms)
    j.stop_requested = True
    with pytest.raises(gt.Halt, match="stop pressed"):
        j.push_slot(1, "H17", plan, False)
    assert not j.sent


def test_the_push_carries_the_sag_measured_at_the_end_of_the_lowering(arms):
    sag = np.array([0, 10, 23, 5, 0])

    def reply(cmd, kw):
        if cmd == "traj" and "contact" in kw:
            j.sent.append(kw)
            j.pos_raw = {a: int(round(v + s)) for (a, v), s in zip(kw["points"][-1]["q"].items(), sag)}
            return dict(ok=True, pos=dict(j.pos_raw))
    j, plan = ready(arms, reply=reply)
    j.push_slot(1, "H17", plan, False)
    assert np.allclose(j.lead, -np.clip(sag, -hf.LEAD_MAX_RAW, hf.LEAD_MAX_RAW), atol=1)
    pos = np.array([v + s for v, s in zip(j.sent[0]["points"][-1]["q"].values(), sag)])
    first = np.array(list(j.sent[1]["points"][0]["q"].values()))
    assert np.abs(first - pos).max() <= 20                      # the motor server's start tolerance


def test_the_gate_comes_before_any_motion_toward_the_tile(arms):
    class Gated(dhp.GatedPush, Fast):
        gate_fn = staticmethod(lambda k: (_ for _ in ()).throw(gt.Halt("wait")))
    j, plan = ready(arms)
    j.__class__ = Gated
    with pytest.raises(gt.Halt, match="wait"):
        j.push_slot(2, "H17", plan, False)
    assert not j.sent


def test_slot_plans_are_reused_only_for_the_same_arms_and_code(tmp_path, arms):
    from scripts.hu_plan_worker import SlotPlans
    m = arms[0]["left"]
    a = SlotPlans(m, dict(arm="right"), [1.0], tmp_path)
    a.put(dict(xy=[1, 2]), dict(roll=0.5))
    assert SlotPlans(m, dict(arm="right"), [1.0], tmp_path).get(dict(xy=[1, 2])) == dict(roll=0.5)
    assert SlotPlans(m, dict(arm="right"), [1.0], tmp_path).get(dict(xy=[1, 3])) is None
    assert SlotPlans(m, dict(arm="right"), [2.0], tmp_path).get(dict(xy=[1, 2])) is None


def test_the_slow_hu_can_be_chosen(monkeypatch):
    monkeypatch.delenv("HUBOT_SLOW_HU", raising=False)
    assert hf.enabled()
    monkeypatch.setenv("HUBOT_SLOW_HU", "1")
    assert not hf.enabled()


def test_the_sag_is_read_from_a_still_arm(arms):
    """The lowering's own reply still shows the trailing joints; the lead must come from the settled reading."""
    trail = iter([30, 12, 5, 5, 5, 5, 5, 5])

    def reply(cmd, kw):
        if cmd == "traj" and "contact" in kw:
            j.sent.append(kw)
            j.end = {a: v for a, v in kw["points"][-1]["q"].items()}
        elif cmd != "positions" or not j.sent or len(j.sent) > 1:
            return None
        j.pos_raw = {a: int(round(v + (next(trail) if a == "elbow_flex" else 0))) for a, v in j.end.items()}
        return dict(ok=True, pos=dict(j.pos_raw))
    j, plan = ready(arms, reply=reply)
    j.push_slot(1, "H17", plan, False)
    assert abs(j.lead[2] + 5) <= 1 and len(j.sent) == 2


@pytest.mark.parametrize("dz,word", [(-9, "went down"), (6, "may still stand"), (0, None)])
def test_a_low_or_high_stroke_is_told_to_the_operator(arms, tmp_path, dz, word):
    m, ht = arms[0]["left"], arms[1]["left"]
    xy = np.asarray(hp.slot_xy("H12"), float)
    plan = hp.plan_slot(m, xy, m.q(ht), "free")
    pm = hp.push_points(xy, front_mm=plan["front_mm"], bias_mm=plan["bias_mm"])
    q, rows = m.ik((pm[1] + [0, 0, dz]) / 1000, plan["roll"], m.q(ht))[0], []
    for q in [q] + hf.line(m, q, pm[1] + [0, 0, dz], pm[2] + [0, 0, dz], plan["roll"], "x"):
        rows += [[0, None, hf.counts(m, q).tolist()]] * 4
    (tmp_path / "log.json").write_text(json.dumps(dict(rows=rows)))
    j, said = Fast(), []
    j.model, j.say = m, said.append
    j.measure_stroke("H12", plan, xy, dict(summary=dict(log=str(tmp_path / "log.json"))))
    assert (not said) if word is None else word in " ".join(said)
    assert any("fast_stroke" in e for e in j.events)


def test_the_way_home_rises_with_a_wrist_just_past_the_margin(arms):
    """2026-12-17 17:18: wrist_roll 1686, 2 counts past the planning margin, refused the rise and both arms stood there.
    While the arm works a goal may come RUN_MARGIN near the range end, never past it."""
    m = arms[0]["right"]
    raw = dict(shoulder_pan=1624, shoulder_lift=1834, elbow_flex=2452, wrist_flex=2931, wrist_roll=1686)
    j = hp.HuPush.__new__(hp.HuPush)
    j.model, j.q, j.avoid = m, m.q(raw), None
    tip = m.tip(j.q) * 1000
    for roll in (float(j.q[4]), j.roll_here()):
        _, goal = j.solve_tip(j.q, [tip[0], tip[1], hp.ABOVE_Z_MM], roll, "rise", tip[2] - 1)
        assert abs(goal["wrist_roll"] - 1686) < 8
    out = m.q(dict(raw, wrist_roll=1660))[4]
    with pytest.raises(hp.PlanError, match="wrist_roll"):
        j.solve_tip(j.q, [tip[0], tip[1], hp.ABOVE_Z_MM], float(out), "rise", tip[2] - 1)


def test_the_split_for_both_arms_going_the_same_way(arms):
    """2026-12-17 evening: real arm models, every slot well in reach. The left's first tile stands between two others."""
    hand = list(hp.HAND_SLOTS)
    reach = {a: {k: dict(ok=True, robust=True) for k in hand} for a in ("left", "right")}
    orders, door, block = dhp.same_way_plan(dict(helper=[], reach=reach), arms[0], hand)
    assert (door, block) == (None, []) and dhp.same_way(orders)
    assert orders["right"] == hand[:9] and orders["left"] == hand[9:]
    reach["right"]["H08"]["robust"] = False
    orders, _, _ = dhp.same_way_plan(dict(helper=[], reach=reach), arms[0], hand)
    assert orders["right"] == hand[:7]
    with pytest.raises(ValueError, match="helper"):
        dhp.same_way_plan(dict(helper=["H05"], reach=reach), arms[0], hand)


def test_the_tiles_the_other_arm_pushed_count_as_lying():
    class Base:
        def push_slot(self, n, k, plan, dry):
            self.seen = set(self.down)

    class Job(dhp.GatedPush, Base):
        down, other_run = {"H17"}, SimpleNamespace(pushed=["H10", "H11"])
    j = Job()
    j.push_slot(1, "H09", {}, False)
    assert j.seen == {"H10", "H11", "H17"} and Job.down == {"H17"}


@pytest.mark.parametrize("k,next_to", [("H08", "H09"), ("H09", None)])
def test_a_measured_roll_just_under_the_margin_still_pushes_fast(arms, k, next_to):
    """2026-12-17 19:43, right H08 and H09: the wrist settled at 1686, 2 counts under the plan roll at the edge (1688),
    so the fast push was refused and the slow steps stopped H09 with a false contact at 62 mm."""
    m, ht = arms[0]["right"], arms[1]["right"]
    r = request(m, ht, k, standing=[next_to] if next_to else [])
    assert m.raw(np.r_[np.zeros(4), r["roll"]], margin=0)["wrist_roll"] <= 1690   # the plan sits at the edge
    r["raw"][4], r["goal"][4] = 1686, 1687
    t = hf.plan_lower_push(m, None, r)
    assert "off" not in t, t.get("off")


def test_the_combined_hu_works_from_each_end_toward_the_middle(arms):
    """2026-12-17 19:41: the left going H10 up to H17 (toward its own base) left 5 of 7 tiles standing or leaning;
    from H17 down at 17:46 all the left's tiles lay face up. Each arm works from its own end."""
    hand = list(hp.HAND_SLOTS)
    reach = {a: {k: dict(ok=True, robust=True) for k in hand} for a in ("left", "right")}
    plan = dict(helper=[], reach=reach, left=hand[6:], right=hand[:6])
    assert not dhp.SAME_WAY
    orders, door, block, note = dhp.both_plan(plan, arms[0], hand)
    assert not dhp.same_way(orders)
    no = hp.slot_no
    assert [no(k) for k in orders["right"]] == sorted(no(k) for k in orders["right"])
    assert orders["left"] and no(orders["left"][0]) > no(orders["left"][-1])
    assert sorted(orders["left"] + orders["right"], key=no) == hand


# Learning lag (2026-12-17): the arm's lag time per joint is learned from the last push ---------------------------
@pytest.mark.parametrize("arm", ["left", "right"])
def test_the_lag_factor_of_a_push_is_found_again(arms, arm):
    m, ht = arms[0][arm], arms[1][arm]
    t = hf.plan_lower_push(m, None, request(m, ht, "H12" if arm == "left" else "H04"))
    goals, lag, truth = np.asarray(t["goals"]), hf.lag_of(arm), np.array([1.0, 0.35, 2.2, 1.0, 1.0])
    pos = hf.follow(hf.scaled(lag, truth), goals, goals[0] - lag["sag"], LIM["dt"])
    k = hf.fit_scale(lag, goals, np.round(pos), LIM["dt"])
    assert np.abs(k[1:4] - truth[1:4]).max() <= 0.1
    assert k[0] == k[4] == 1.0                                 # base and roll barely move in a push: never learned


@pytest.mark.parametrize("truth", [(1.0, 0.3, 2.5, 1.0, 1.0), (1.0, 1.0, 1.0, 1.0, 1.0), (1.0, 1.6, 0.6, 1.2, 1.0)])
def test_a_push_planned_with_the_learned_lag_keeps_its_height(arms, truth):
    """22:24 run: the lift followed with a third of its stored lag, H07 was pushed at 16 mm (planned 25)."""
    m, ht = arms[0]["left"], arms[1]["left"]
    lag, r = hf.lag_of("left"), request(m, ht, "H09", standing=["H08"])
    old = hf.plan_lower_push(m, None, r)
    t = hf.plan_lower_push(m, None, dict(r, lag_scale=list(truth)))
    assert "off" not in t
    real = hf.follow(hf.scaled(lag, np.array(truth)), np.asarray(t["goals"]), np.asarray(t["push"][0]), LIM["dt"])
    past, at_face, low = hf.stroke_of(m, real, r["xy"])
    assert hf.WANT_MM <= past and 23.5 <= low and at_face <= 26.5
    if truth[1] < 0.5:            # what the stored lag did with such an arm
        real = hf.follow(hf.scaled(lag, np.array(truth)), np.asarray(old["goals"]), np.asarray(old["push"][0]), LIM["dt"])
        assert hf.stroke_of(m, real, r["xy"])[1] < 21


def test_the_next_push_is_planned_with_the_lag_of_the_last_one(arms, tmp_path):
    j, plan = ready(arms)
    asked = []
    j.compute = lambda job, r: asked.append(r) or hf.JOBS[job](j.model, None, r)
    lag, truth = hf.lag_of("left"), np.array([1.0, 0.3, 2.4, 1.0, 1.0])

    def reply(cmd, kw):
        if cmd == "traj" and kw["label"].startswith("push"):
            g = np.array([[p["q"][a] for a in ARM] for p in kw["points"]])
            pos = np.round(hf.follow(hf.scaled(lag, truth), g, g[0], LIM["dt"]))
            (tmp_path / "log.json").write_text(json.dumps(dict(dt=LIM["dt"], rows=[[0, a.tolist(), b.tolist()] for a, b in zip(g, pos)])))
            j.pos_raw = {a: int(v) for a, v in zip(ARM, pos[-1])}
            return dict(ok=True, pos=dict(j.pos_raw), summary=dict(log=str(tmp_path / "log.json")))
    j.reply = reply
    j.push_slot(1, "H17", plan, False)
    first = [r for r in asked if "xy" in r][0]
    assert first["lag_scale"] is None                           # nothing measured yet: the stored lag
    got = [e["lag_scale"] for e in j.events if "lag_scale" in e]
    assert got and got[0]["slot"] == "H17" and abs(got[0]["scale"][1] - 0.3) <= 0.1
    asked.clear()
    j.slots = ["H17", "H16"]
    j.push_slot(2, "H16", hp.plan_slot(j.model, hp.slot_xy("H16"), j.model.q(j.pos_raw), "free",
                                       room=hp.room_mm("H16", set(j.hand) - {"H17", "H16"})), False)
    assert np.allclose([r for r in asked if "xy" in r][0]["lag_scale"], got[0]["scale"], atol=1e-6)


def test_a_server_log_it_can_not_learn_from_never_stops_the_run(arms, tmp_path):
    m = arms[0]["left"]
    (tmp_path / "log.json").write_text(json.dumps(dict(rows=[[0, None, [2048] * 5]] * 3)))
    j = Fast()
    j.model = m
    j.measure_stroke("H12", None, hp.slot_xy("H12"), dict(summary=dict(log=str(tmp_path / "log.json"))))
    assert j.lag_scale is None and any("lag_scale_off" in e for e in j.events)


def test_the_fast_lowering_plans_a_lone_tile_like_the_sweep(monkeypatch):
    """2026-12-20: H07 with both neighbours down was planned centred and stayed standing (hu_push.SWEEP_ROOM). The fast
    path plans the last push again in the planning process: it asks for the sweep's room first, then the open one."""
    from scripts import hu_fast as hf
    from scripts import hu_push as hp
    asked = []

    def plan(model, xy, seed, jaw, rolls=None, avoid=None, room=None, lying=None):
        asked.append(tuple(room))
        if fail and tuple(room) != hp.OPEN_ROOM:
            raise ValueError("no plan")
        return dict(room=tuple(room), bias_mm=18.5)
    monkeypatch.setattr(hp, "plan_slot", plan)
    monkeypatch.setattr(hf, "_trajectories", lambda *a, **k: {})
    model = SimpleNamespace(q=lambda raw: np.zeros(5))
    r = dict(xy=[0, 0], raw=[0] * 5, roll=0.0, jaw="free", room=list(hp.OPEN_ROOM), lying=[], toward=-1)
    fail = False
    out = hf.plan_lower_push(model, None, r)
    assert asked == [(10.0, 200.0)] and out["plan"]["room"] == hp.OPEN_ROOM and out["plan"]["planned_room"] == (10.0, 200.0)
    asked.clear()
    fail = True
    out = hf.plan_lower_push(model, None, r)
    assert asked[-1] == hp.OPEN_ROOM and "planned_room" not in out["plan"]
    asked.clear()
    fail = False
    out = hf.plan_lower_push(model, None, dict(r, toward=None))       # an old request: as before
    assert asked == [hp.OPEN_ROOM]
