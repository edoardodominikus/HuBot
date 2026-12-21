"""hand_insert.HandCarry on the calibrated left arm model and a fake motor server: the dry run stays high with closed
jaws, the real run goes in order, cells out of reach are refused before torque. No serial ports, cameras or motors.
The wrist looks are replaced: they return where the tile or hole should be."""

from types import SimpleNamespace

import numpy as np
import pytest

from scripts import grasp_tile as gt
from scripts import hand_carry as hc
from scripts import hand_insert as hi
from scripts import hand_pick, hu_push
from tests.test_hand_move import FakeServer, heights

STAND = np.array([-56.0, 87.0])          # web_turn.FLIP_MM + STAND_OFF_MM
CELLS = {f"H{n:02}": np.asarray(hu_push.slot_xy(f"H{n:02}"), float) for n in range(1, 18)}


class TileServer(FakeServer):
    """Closing on a 14 mm thick tile with the 4 mm balls stalls where the real jaws would."""

    def __init__(self, pos):
        super().__init__(pos)
        self.hello["ranges"] = dict({j: [0, 4095] for j in gt.ARM}, gripper=[2047, 2998])

    def call(self, cmd, **kw):
        if cmd == "gripper" and "torque_limit" in kw and kw["goal"] < self.pos["gripper"]:
            from scripts.web_flip import flip_module
            ft = flip_module()
            self.calls.append((cmd, kw))
            self.pos["gripper"] = round(ft.BALL_TOUCH_RAW + hand_pick.THICK_MM / 1000 / ft.BALL_MM_PER_COUNT)
            return dict(ok=True, pos=self.pos["gripper"], stalled=True)
        return super().call(cmd, **kw)


@pytest.fixture(scope="module")
def arms():
    return hand_pick.arm_models(default_pose=False)


def job(monkeypatch, arms, kind="insert", cell="H10", dry=False, hole=hc.HOLE_MM):
    models, others = arms
    server = TileServer(hu_push.rest_raw("left"))
    monkeypatch.setattr(gt, "ArmClient", lambda *a, **k: server)
    j = hi.HandCarry.__new__(hi.HandCarry)
    j.a, j.arm, j.model = SimpleNamespace(auto=False, dry_run=dry, direct=False), "left", models["left"]
    j.poses = gt.json.loads((gt.WS / gt.POSES_BY_ARM["left"]).read_text())
    j.jaws_touch = gt.JAWS_TOUCH_BY_ARM["left"]
    j.torque_on = j.stop_requested = j.extended = j.completed = j.holding = False
    j.pos_raw, j.q, j.temps, j.fast, j.max_move, j.events = None, None, {}, False, 10000, []
    j.trim, j.pan_lead, j.pan_goal = {k: 0.0 for k in hu_push.TRIM_JOINTS}, 0, None
    j.avoid, j.planner = others["left"], None
    j.say = lambda *a, **k: None
    j.log = lambda e: j.events.append(e)
    j.snapshot = lambda *a, **k: None
    j.wrist_frame = lambda *a, **k: None
    j.gate = lambda *a, **k: "c"
    j.dwell = j.check_temps = lambda *a, **k: None
    j.kind = kind
    j.source_mm = STAND.copy() if kind == "insert" else CELLS[cell].copy()
    j.target_mm = CELLS[cell].copy() if kind == "insert" else STAND.copy()
    j.others = {k: v.copy() for k, v in CELLS.items() if k != cell}

    def look(name, centre_mm, roll, what, is_hole):
        c = np.asarray(centre_mm, float)
        width = hole if is_hole else hand_pick.WIDE_MM
        j.edges = (c[1] - width / 2, c[1] + width / 2)
        return c.copy(), width
    j.look = look
    return j, server


def test_dry_run_stays_high_with_closed_jaws(monkeypatch, arms):
    j, server = job(monkeypatch, arms, dry=True, hole=24.0)        # a narrow hole is not opened in a dry run
    j.sequence()
    assert j.completed
    assert all(kw["goal"] <= j.closed + 5 for c, kw in server.calls if c == "gripper")
    assert min(heights(server, j.model)) > hand_pick.ABOVE_Z_MM - 5
    assert not any("widen" in e for e in j.events)


@pytest.mark.parametrize("kind", ["insert", "remove"])
def test_a_real_run_grips_carries_and_lets_go_in_order(monkeypatch, arms, kind):
    j, server = job(monkeypatch, arms, kind=kind)
    j.sequence()
    grips = [kw for c, kw in server.calls if c == "gripper"]
    assert j.completed and not j.holding
    assert any("torque_limit" in kw for kw in grips)                  # the capped close on the tile
    close = next(i for i, kw in enumerate(grips) if "torque_limit" in kw)
    assert grips[close - 1]["goal"] > j.closed + 30                  # opened before it
    assert grips[close + 2]["goal"] > grips[close + 1]["goal"]       # and let go after the squeeze
    slow = [kw for c, kw in server.calls if c == "move" and kw.get("speed") == hi.CARRY_SPEED_RAW]
    assert slow, "the carry moves at CARRY_SPEED_RAW"


def test_a_narrow_hole_is_opened_first(monkeypatch, arms):
    j, server = job(monkeypatch, arms, hole=24.0)
    j.look = (lambda look: lambda name, *a: (look(name, *a) if name != "hole2" else
                                             (np.asarray(a[0], float), hc.HOLE_MM - 1.5)))(j.look)
    j.sequence()
    assert any("widen" in e for e in j.events) and j.completed


def test_a_hole_still_too_narrow_stops_before_the_tile_is_touched(monkeypatch, arms):
    j, server = job(monkeypatch, arms, hole=24.0)
    with pytest.raises(gt.Halt, match="still only"):
        j.sequence()
    assert not any(c == "gripper" and "torque_limit" in kw for c, kw in server.calls)


def test_a_cell_out_of_reach_is_refused_before_torque(monkeypatch, arms):
    j, server = job(monkeypatch, arms, cell="H17")
    with pytest.raises(gt.Halt):
        j.sequence()
    assert not server.calls
