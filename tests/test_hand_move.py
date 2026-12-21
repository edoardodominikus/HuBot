"""Front and back pinch: planning on the calibrated arm models and the run order against a fake motor server.
No serial ports, cameras or motors."""

from types import SimpleNamespace

import numpy as np
import pytest

from scripts import grasp_tile as gt
from scripts import hand_move as hm
from scripts import hand_pick, hu_push

SPOTS = hand_pick.hand_positions()
DISCARD_FROM = np.array([-29.0 - hu_push.LAND_MM, -62.0])     # stands here, lies on DH07 after the push


@pytest.fixture(scope="module")
def arms():
    return hand_pick.arm_models(default_pose=False)


class FakeServer:
    def __init__(self, pos, miss=False, contact_on=None):
        self.pos, self.calls, self.miss, self.contact_on = dict(pos, gripper=2050), [], miss, contact_on
        self.hello = dict(ok=True, pos=dict(self.pos), ranges={"gripper": [2047, 2998]},
                          grasp=dict(descend_speed_raw_per_s=20, contact_lag_delta_raw=20))

    def call(self, cmd, **kw):
        self.calls.append((cmd, kw))
        if cmd == "move":
            self.pos.update(kw["goal"])
            if self.contact_on and kw.get("contact") and self.contact_on():
                return dict(ok=False, contact=True, reason="lag", pos=dict(self.pos))
        if cmd == "gripper":
            closing = kw["goal"] < self.pos["gripper"]
            self.pos["gripper"] = kw["goal"] if not closing or self.miss or "torque_limit" not in kw else 2150
            return dict(ok=True, pos=self.pos["gripper"], stalled=closing and not self.miss)
        return dict(ok=True, pos=dict(self.pos), temps={})

    def stop(self):
        pass

    def close(self):
        pass


def job(monkeypatch, arms, arm="left", slot="H09", target=DISCARD_FROM, dry=False, **server_kw):
    models, others = arms
    server = FakeServer(hu_push.rest_raw(arm), **server_kw)
    monkeypatch.setattr(gt, "ArmClient", lambda log, arm: server)
    j = hm.HandMove.__new__(hm.HandMove)
    j.a, j.arm, j.model = SimpleNamespace(auto=False, dry_run=dry), arm, models[arm]
    j.setup(SPOTS[slot], target, [v for k, v in SPOTS.items() if k != slot], others[arm])
    j.poses = gt.json.loads((gt.WS / gt.POSES_BY_ARM[arm]).read_text())
    j.jaws_touch = gt.JAWS_TOUCH_BY_ARM[arm]
    j.torque_on = j.stop_requested = j.extended = False
    j.pos_raw, j.q, j.temps, j.fast, j.max_move = None, None, {}, False, 10000
    j.events = []
    j.snapshot = j.say = j.log = lambda *a, **k: None
    j.gate = lambda *a, **k: "c"
    j.go_home = lambda *a, **k: server.calls.append(("home", {}))
    return j, server


def heights(server, model):
    return [model.tip(model.q(kw["goal"]))[2] * 1000 for c, kw in server.calls if c == "move"]


def test_reach_by_arm_matches_the_report():
    rep = hand_pick.hand_report()
    ok = {a: [s for s, v in rep.items() if v[a]["ok"]] for a in ("left", "right")}
    assert {"H03", "H09", "H17"} <= set(ok["left"]) and {"H07", "H12"} <= set(ok["right"])
    assert "H01" not in ok["left"] + ok["right"] and "H16" not in ok["right"]


def test_take_and_discard_runs_in_order(monkeypatch, arms):
    j, server = job(monkeypatch, arms)
    j.sequence()
    cmds = [c for c, _ in server.calls]
    assert cmds.index("enable") < cmds.index("gripper") and j.completed and not j.holding
    lows = heights(server, j.model)
    assert min(lows) > hand_pick.PINCH_Z_MM - 4           # never far below the grip height
    slow = [kw for c, kw in server.calls if c == "move" and kw.get("speed")]
    down = [kw for kw in slow if kw.get("contact")]
    assert len(down) >= len(hm.DESCEND_MM) + 3 and len(slow) - len(down) <= 3      # only lift and rise go unchecked


def test_dry_run_never_goes_low_or_closes_on_anything(monkeypatch, arms):
    j, server = job(monkeypatch, arms, dry=True)
    j.sequence()
    assert not any(c == "gripper" for c, _ in server.calls)
    assert min(heights(server, j.model)) > hand_pick.ABOVE_Z_MM - 5


def test_a_miss_rises_and_stops_without_carrying(monkeypatch, arms):
    j, server = job(monkeypatch, arms, miss=True)
    with pytest.raises(gt.Halt, match="missed"):
        j.sequence()
    assert not j.holding and heights(server, j.model)[-1] > hand_pick.ABOVE_Z_MM - 5


def test_contact_on_the_way_down_stops_the_run(monkeypatch, arms):
    j, server = job(monkeypatch, arms, contact_on=lambda: True)
    with pytest.raises(gt.Halt, match="contact"):
        j.sequence()
    assert not any(c == "gripper" and "torque_limit" in kw for c, kw in server.calls)


def test_an_unreachable_slot_is_refused_before_torque(monkeypatch, arms):
    j, server = job(monkeypatch, arms, arm="right", slot="H16")
    with pytest.raises(gt.Halt, match="source"):
        j.sequence()
    assert not server.calls
