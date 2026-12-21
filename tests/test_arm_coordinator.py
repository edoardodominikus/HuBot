"""scripts/arm_coordinator.py: zones, timed reservations, lockstep clocks and stop both (2026-12-17, dual arm)."""
import threading
import time

import numpy as np
import pytest

from scripts import arm_coordinator as ac


class Line:
    """A one joint 'arm' whose jaw tip is at x = q[0] mm (y = 0, z = 50)."""
    def __init__(self, arm):
        self.arm = arm

    def tip(self, q):
        return np.array([q[0], 0.0, 50.0]) / 1000


class Gap:
    """Gap between the two tips along x (mm)."""
    def gap_mm(self, q_me, q_other):
        return abs(q_me[0] - q_other[0])


def coordinator(**kw):
    co = ac.Coordinator({"left": Line("left"), "right": Line("right")},
                        zones=[ac.Zone("BUFFER", (-10, 10), (-10, 10))], pair=lambda me, o: Gap(), **kw)
    co.hold_pose("left", [-200.0])
    co.hold_pose("right", [200.0])
    co.activate("left")
    co.activate("right")
    return co


def test_a_path_into_the_zone_takes_it_and_leaving_gives_it_back():
    co = coordinator()
    co.begin("right", [0, 1], [[200.0], [0.0]], "into B")
    assert co.owner == {"BUFFER": "right"}
    co.end("right", [0.0])
    assert co.owner == {"BUFFER": "right"}       # still inside
    co.begin("right", [0, 1], [[0.0], [200.0]], "out")
    co.end("right", [200.0])
    assert co.owner == {}


def test_an_arm_waits_for_a_held_zone_and_goes_once_it_is_free():
    co = coordinator()
    co.begin("right", [0, 1], [[200.0], [5.0]], "into B")
    co.end("right", [5.0])
    got = []

    def left():
        co.begin("left", [0, 1], [[-200.0], [-5.0]], "left into B")
        got.append(co.clock["left"])

    t = threading.Thread(target=left)
    t.start()
    time.sleep(0.2)
    assert not got and co.state["left"] == "idle"        # waiting holds nobody back
    co.advance("right", 3.0)
    co.begin("right", [0, 1], [[5.0], [200.0]], "out")
    co.end("right", [200.0])
    t.join(timeout=5)
    assert got and got[0] >= 3.0 and co.owner == {"BUFFER": "left"}
    assert any(e["kind"] == "wait" for e in co.events) and any(e["kind"] == "resumed" for e in co.events)


def test_poses_are_compared_with_the_other_arms_poses_at_about_the_same_time():
    co = coordinator(clear_mm=40)
    # right sweeps from 200 down to 0 over 10 s (reserved); left wants to go to -30 within the first second: far
    co.begin("right", list(np.linspace(0, 10, 11)), [[200.0 - 20 * k] for k in range(11)], "right sweep")
    co.begin("left", [0, 1], [[-200.0], [-30.0]], "left early")          # right is still near 180 then: allowed
    co.end("left", [-30.0])
    # a left move that ends near 0 only after 9 s would meet the right arm there: refused while it runs
    assert co.conflict("left", list(np.linspace(0, 9.5, 20)), [[-30.0 + 30 * k / 19] for k in range(20)]) is not None


def test_a_blocked_path_is_refused_when_the_other_arm_has_finished():
    co = coordinator()
    co.hold_pose("right", [-150.0])
    co.idle("right", done=True)
    with pytest.raises(ac.Refused, match="finished"):
        co.begin("left", [0, 1], [[-200.0], [-160.0]], "blocked")


def test_an_arm_parked_in_the_way_gets_a_refusal_at_once_not_an_endless_wait():
    # job 532: the right carried toward a buffer 36 mm from the parked left arm and waited for ever
    co = coordinator(clear_mm=40)
    co.hold_pose("left", [-10.0])
    co.idle("left")                                       # parked, not finished
    t0 = time.time()
    with pytest.raises(ac.Refused, match="stands parked"):
        co.begin("right", [0, 1], [[200.0], [0.0]], "carry")
    assert time.time() - t0 < 1.0
    assert co.events[-1]["kind"] == "refused" and co.state["right"] == "active"


def test_two_arms_waiting_on_each_other_end_in_a_refusal():
    co = coordinator(clear_mm=40)
    co.begin("right", [0, 1], [[200.0], [5.0]], "into B")
    co.end("right", [5.0])
    got = []

    def left():
        co.begin("left", [0, 1], [[-200.0], [-5.0]], "left into B")   # waits for the zone
        got.append(co.clock["left"])

    t = threading.Thread(target=left)
    t.start()
    time.sleep(0.2)
    # the right now wants to go where the waiting left arm stands: neither could ever move
    with pytest.raises(ac.Refused, match="waits for this arm"):
        co.begin("right", [0, 1], [[5.0], [-190.0]], "into the left arm")
    co.begin("right", [0, 1], [[5.0], [200.0]], "out")                # the way out still works
    co.end("right", [200.0])
    t.join(timeout=5)
    assert got and co.owner == {"BUFFER": "left"}


def test_a_standing_arm_needs_the_still_margin_and_a_moving_one_the_full_margin():
    co = coordinator(clear_mm=40, still_mm=15)
    co.hold_pose("left", [-20.0])
    assert co.conflict("right", [0, 1], [[200.0], [0.0]]) is None              # 20 mm to an arm standing still
    co.begin("left", [0, 1], [[-20.0], [-20.0]], "hold in place")             # now a command is running
    clash = co.conflict("right", [0, 1], [[200.0], [0.0]])
    assert clash is not None and clash[3] == 40


def test_clocks_move_in_lockstep():
    co = coordinator()
    order = []

    def run(arm, steps):
        for _ in range(steps):
            co.advance(arm, 0.1)
            order.append((arm, round(co.clock[arm], 1)))
        co.idle(arm, done=True)

    ts = [threading.Thread(target=run, args=(a, 20)) for a in ("left", "right")]
    [t.start() for t in ts]
    [t.join(timeout=10) for t in ts]
    lead = 0.0
    seen = {"left": 0.0, "right": 0.0}
    for arm, t in order:
        seen[arm] = t
        lead = max(lead, abs(seen["left"] - seen["right"]))
    assert lead <= 0.11 + 1e-9                 # neither arm runs more than one step ahead


def test_stop_both_reaches_the_other_arm_at_its_next_step():
    co = coordinator()
    co.stop_all("right", "contact")
    with pytest.raises(ac.Stopped, match="right arm stopped"):
        co.advance("left", 0.1)
    with pytest.raises(ac.Stopped):
        co.begin("left", [0, 1], [[-200.0], [-190.0]], "after the stop")
    co.advance("right", 0.1)                   # the arm that stopped is not refused by its own stop


def test_a_stop_from_neither_arm_ends_both_including_one_that_waits():
    """demos/dual_hu stops a hung run as "timeout": both arms must see it, also one waiting for the other."""
    co = coordinator()
    co.begin("right", [0, 1], [[200.0], [5.0]], "into B")
    co.end("right", [5.0])
    co.activate("right")              # still busy: the waiting left is not refused as stalled
    got = []

    def left():
        try:
            co.begin("left", [0, 1], [[-200.0], [-5.0]], "left into B")
            got.append("went")
        except ac.Stopped as exc:
            got.append(str(exc))

    t = threading.Thread(target=left)
    t.start()
    time.sleep(0.2)
    assert not got and co.state["left"] == "idle"
    co.stop_all("timeout", "the arms did not finish")
    t.join(timeout=5)
    assert not t.is_alive() and got and "timeout" in got[0]
    for arm in ("left", "right"):
        with pytest.raises(ac.Stopped):
            co.advance(arm, 0.1)


class SlowGap(Gap):
    """A path check that takes a while, like the real one at 20:42 on 2026-12-17 (8 s in the dashboard)."""
    def __init__(self):
        self.started, self.go, self.calls = threading.Event(), threading.Event(), 0

    def first_below(self, mine, theirs, need):
        self.calls += 1
        self.started.set()
        assert self.go.wait(10)
        for i, q in enumerate(mine):
            for o in theirs:
                if abs(q[0] - o[0]) < need:
                    return abs(q[0] - o[0]), i
        return None


def slow_real():
    slow = SlowGap()
    co = ac.Coordinator({"left": Line("left"), "right": Line("right")}, clock_fn=time.monotonic,
                        pair=lambda me, o: slow if me == "right" else Gap())
    co.hold_pose("left", [-200.0])
    co.hold_pose("right", [200.0])
    co.activate("left")
    co.activate("right")
    got = []

    def right():
        try:
            co.begin("right", [0, 1], [[200.0], [100.0]], "push")
            got.append("reserved")
        except (ac.Stopped, ac.Refused) as exc:
            got.append(exc)
    t = threading.Thread(target=right, daemon=True)
    t.start()
    assert slow.started.wait(5)
    return co, slow, t, got


def quick(fn, *a):
    """fn must come back at once, even with a path check running."""
    t = threading.Thread(target=fn, args=a, daemon=True)
    t.start()
    t.join(1.0)
    assert not t.is_alive(), "waited for the other arm's path check"


def test_a_slow_path_check_holds_up_neither_the_other_arm_nor_the_stop():
    co, slow, t, got = slow_real()
    quick(co.end, "left", [-190.0])
    quick(co.stop_all, "operator", "stop pressed")
    slow.go.set()
    t.join(5)
    assert isinstance(got[0], ac.Stopped) and co.res["right"] is None      # checked clear, but stopped: not sent


def test_a_path_reserved_during_the_check_is_judged_too():
    co, slow, t, got = slow_real()
    quick(co.begin, "left", [0, 1], [[-200.0], [95.0]], "into the right's way")
    slow.go.set()
    time.sleep(0.5)
    assert not got and co.res["right"] is None and slow.calls >= 2          # judged again, and it waits
    co.end("left", [-200.0])
    t.join(5)
    assert got == ["reserved"]
