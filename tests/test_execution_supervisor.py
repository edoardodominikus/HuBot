import json
import threading

import pytest

from scripts.execution_supervisor import (
    ARMS,
    CHECKS,
    JOINTS,
    STAGES,
    SO101Adapter,
    Supervisor,
    clock,
    digest,
)

PARK = dict.fromkeys(JOINTS, 2000)


class FakeClient:
    def __init__(self):
        self.n = 0
        self.messages = []
        self.hold = threading.Event()
        self.hold.set()
        self.stopped = threading.Event()

    def _send(self, message):
        self.messages.append(message)

    def _reply(self, mid):
        self.hold.wait(1)
        p = self.messages[-1]["points"][-1]
        return dict(ok=True, id=mid, pos=dict(p["q"], gripper=p["g"]))

    def stop(self):
        self.stopped.set()


class MockTransport(SO101Adapter):
    mode = "mock"


def plan(side="right"):
    def segment(a, b, desc=False):
        n = 100

        def point(k):
            t = k / n
            return dict(PARK, shoulder_pan=2000 + a + (b - a) * t * t * (3 - 2 * t))

        return dict(dt=0.02, points=[point(k) for k in range(n + 1)], descent=desc)

    return dict(
        run_id=side,
        arm=side,
        calibration="v",
        decision="turn",
        target="W01",
        observation="obs",
        park={a: PARK.copy() for a in ARMS},
        stages=dict(
            approach=[segment(0, 5)],
            grab=[segment(5, 10, True)],
            place=[segment(10, 0, True)],
        ),
    )


def evidence(p, stage=None, **flags):
    poses = {a: PARK.copy() for a in ARMS}
    if stage:
        poses[p["arm"]] = p["stages"][stage][-1]["points"][-1]
    row = dict.fromkeys(CHECKS, True)
    row.update(
        positions=poses,
        digest=digest(p),
        stage=stage,
        success=True,
        observation="frame",
        stamp_ns=clock(),
        camera_ns=clock(),
    )
    row.update(flags)
    return row


def start(s, p, **flags):
    return s.authorize(
        p,
        dict(go=True, digest=digest(p), expires_ns=clock() + 20_000_000_000),
        evidence(p, **flags),
    )


@pytest.fixture
def rig(tmp_path):
    profile = dict(
        approved=True,
        joint_tests_passed=True,
        validated_ranges_raw=dict.fromkeys(JOINTS, [1000, 3000]),
        streaming=dict(
            approved=True,
            max_speed_raw_per_s=100,
            max_accel_raw_per_s2=100,
            watchdog_ms=100,
            rates_hz=[50],
            max_points=3000,
            max_duration_s=60,
        ),
        multi_joint=dict(approved=True, max_speed_raw_per_s=100),
        grasp=dict(
            approved=True,
            descend_speed_raw_per_s=20,
            gripper_speed_raw=50,
            contact_lag_delta_raw=20,
        ),
    )
    candidates = [plan(a) for a in ARMS]

    def verify(key, stage, end):
        return evidence(next(p for p in candidates if digest(p) == key), stage)

    clients = {a: FakeClient() for a in ARMS}
    for c in clients.values():
        c.hello = dict(
            ready=True,
            ok=True,
            ranges=profile["validated_ranges_raw"],
            grasp=profile["grasp"],
            streaming=profile["streaming"],
        )
    controller = MockTransport(clients, dict.fromkeys(ARMS, profile), verify)
    s = Supervisor(tmp_path / "events.jsonl", controller)
    yield s
    s.close()


def request(s, action):
    s.command(dict(action=action, plan_id=s.status()["plan_id"]))
    s.worker.join(0.5)
    return s.status()


def test_monitor_never_mints_permission(tmp_path):
    s = Supervisor(tmp_path / "events.jsonl")
    s.observe("left", PARK, [], clock())
    assert s.status()["joints"]["left"]["positions"] == PARK
    with pytest.raises(ValueError):
        s.command(dict(action="approach", plan_id="spoof"))
    assert s.command(dict(action="stop"))["state"] == "stopped"
    assert not s.status()["motion_allowed"]


def test_dual_verified_in_order(rig):
    for side in ARMS:
        p = plan(side)
        initial = start(rig, p)
        p["stages"]["approach"][0]["points"][1]["shoulder_pan"] = 9999
        assert initial["reservation"]["owner"] == side
        with pytest.raises(ValueError):
            start(rig, plan("left"))
        with pytest.raises(ValueError):
            request(rig, "grab")
        for action in STAGES:
            state = request(rig, action)
            assert state["verification"]["stage"] == action
            with pytest.raises(ValueError):
                rig.command(dict(action="approach", plan_id=initial["plan_id"]))
        assert state["state"] == "complete" and not state["reservation"]
        calls = rig.controller.clients[side].messages
        assert [m["cmd"] for m in calls] == ["traj"] * 3
        assert calls[1]["slow_from"] == 1 and calls[1]["contact"]["delta"] == 20
        with pytest.raises(ValueError):
            start(rig, plan(side))
    assert (
        sum(
            json.loads(x)["event"] == "verified"
            for x in rig.path.read_text().splitlines()
        )
        == 6
    )


@pytest.mark.parametrize("key", CHECKS)
def test_reject_missing_interlock(rig, key):
    with pytest.raises(ValueError):
        start(rig, plan(), **{key: False})
    assert not rig.status()["allowed"]


@pytest.mark.parametrize("v", [9999, 2010, float("nan")])
def test_entire_path_checked_before_dispatch(rig, v):
    p = plan()
    p["stages"]["place"][0]["points"][35]["shoulder_pan"] = v
    with pytest.raises(ValueError):
        start(rig, p)
    assert not rig.controller.clients["right"].messages


def test_lost_heartbeat_halts_while_client_blocked(rig):
    p = plan()
    c = rig.controller.clients["right"]
    c.hold.clear()
    st = start(rig, p)
    rig.command(dict(action="approach", plan_id=st["plan_id"]))
    assert c.stopped.wait(0.5)
    assert rig.status()["reservation"]["owner"] == "right"
    c.hold.set()
    rig.worker.join(0.5)
    assert rig.status()["state"] == "stopped"
    with pytest.raises(ValueError):
        start(rig, plan("left"))
    rig.recover(evidence(p, reconciled=True, stop_confirmed=True))
    assert not rig.status()["allowed"]


def test_stop_while_running(rig):
    c = rig.controller.clients["right"]
    c.hold.clear()
    st = start(rig, plan())
    rig.command(dict(action="approach", plan_id=st["plan_id"]))
    rig.command(dict(action="stop"))
    assert c.stopped.wait(0.5)
    c.hold.set()
    rig.worker.join(0.5)
    assert rig.status()["state"] == "stopped"


def test_wrong_observation_stops(rig):
    p = plan()
    rig.controller.verify = lambda *a: evidence(
        p, "approach", camera_ns=clock() - 1_000_000_000
    )
    start(rig, p)
    assert request(rig, "approach")["state"] == "stopped"
    assert rig.controller.clients["left"].stopped.wait(0.5)


def test_failed_interlock_stops(rig):
    p = plan()
    start(rig, p)
    rig.heartbeat(evidence(p))
    with pytest.raises(ValueError):
        rig.heartbeat(evidence(p, workspace_clear=False))
    assert rig.status()["state"] == "stopped"


def test_profile_changed_after_permission(rig):
    start(rig, plan())
    rig.controller.clients["right"].hello["grasp"]["gripper_speed_raw"] = 100
    assert request(rig, "approach")["state"] == "stopped"
    assert not rig.controller.clients["right"].messages


def test_camera_stale_after_stop(rig):
    p = plan()
    start(rig, p)
    old = evidence(p, reconciled=True, stop_confirmed=True)
    rig.command({"action": "stop"})
    with pytest.raises(ValueError, match="post stop"):
        rig.recover(old)


def test_unparked_peer(rig):
    p = plan()
    pos = evidence(p)["positions"]
    pos["left"]["elbow_flex"] += 10
    with pytest.raises(ValueError, match="left pose"):
        start(rig, p, positions=pos)


def test_no_launch_after_shutdown(rig):
    start(rig, plan())
    rig.close()
    assert not rig.status()["allowed"]
    assert rig.controller.clients["right"].stopped.wait(0.5)
