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
        return dict(
            ok=True, id=mid, pos=dict(p["q"], gripper=p.get("g", PARK["gripper"]))
        )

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
    s = Supervisor(
        tmp_path / "events.jsonl",
        controller,
        park_reference=dict(
            verified=True,
            calibration="v",
            positions=plan()["park"],
            profiles_digest=digest(controller.profiles),
        ),
    )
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


def test_turn_preflight_never_homes(rig):
    assert not rig.turn_start()["ready"]
    for side in ARMS:
        rig.observe(side, PARK, [], clock())
    assert rig.status()["turn_start"]["ready"]
    assert not rig.status()["allowed"]
    rig.observe("right", dict(PARK, elbow_flex=2004), [], clock())
    assert "right elbow_flex outside parking tolerance" in rig.turn_start()["blocks"]
    assert not any(c.messages for c in rig.controller.clients.values())


def test_plan_cannot_redefine_park(rig, tmp_path):
    unconfigured = Supervisor(tmp_path / "other.jsonl", rig.controller)
    with pytest.raises(ValueError, match="parking survey"):
        start(unconfigured, plan())
    p = plan()
    p["park"]["left"]["shoulder_pan"] += 1
    with pytest.raises(ValueError, match="parking survey"):
        start(rig, p)
    with pytest.raises(ValueError, match="parking survey"):
        start(rig, dict(plan(), calibration="different"))


def test_turn_start_rejects_stale_and_blocked_feedback(rig):
    rig.observe("left", PARK, [], clock() - 200_000_000)
    rig.observe("right", PARK, ["fault"], clock())
    blocks = rig.turn_start()["blocks"]
    assert "left needs fresh feedback" in blocks
    assert "right fault" in blocks


def isolated(action):
    p = plan()
    segment = p["stages"]["approach"][0]
    segment["descent"] = action == "descent"
    if action == "closure":
        for q in segment["points"]:
            q["gripper"] -= q["shoulder_pan"] - 2000
            q["shoulder_pan"] = 2000
    p.update(commission=action, joint="shoulder_pan", stages={action: [segment]})
    if action == "park":
        p["park_endpoint"] = segment["points"][-1]
    return p


@pytest.mark.parametrize(
    "action",
    ["joint", "park", "cartesian", "approach", "descent", "closure", "lift", "retreat"],
)
def test_commissioning_only_one_local_action(rig, tmp_path, action):
    from scripts.execution_supervisor import ACTION_CHECKS, required_checks

    p = isolated(action)
    ctrl = rig.controller
    profile = ctrl.profiles["right"]
    profile.update(
        gripper_open_direction=1, max_step_raw=50, max_session_displacement_raw=50
    )
    if action != "closure":
        profile["grasp"]["gripper_speed_raw"] = 100
        ctrl.clients["right"].hello["grasp"] = profile["grasp"].copy()
    ref = dict(
        verified=True,
        calibration="v",
        positions=p["park"],
        profiles_digest=digest(ctrl.profiles),
        reviewed_ranges={a: ctrl.profiles[a]["validated_ranges_raw"] for a in ARMS},
    )
    park = None
    if action == "park":
        park = dict(ref, positions=dict(p["park"], right=p["park_endpoint"]))
    s = Supervisor(
        tmp_path / "local.jsonl", ctrl, commissioning_reference=ref, park_reference=park
    )
    flags = dict.fromkeys(required_checks(action), True)
    if action in ("joint", "cartesian", "park", "approach"):
        assert "finger_clearance" not in flags
    go = dict(
        go=True, digest=digest(p), expires_ns=clock() + 10_000_000_000, action=action
    )
    for field in ("independent_stop_tested", "swept_clear", *ACTION_CHECKS[action]):
        with pytest.raises(ValueError, match=field):
            s.authorize(p, go, evidence(p, **dict(flags, **{field: False})))
    with pytest.raises(ValueError, match="Specific"):
        s.authorize(p, dict(go, action="wrong"), evidence(p, **flags))
    ctrl.verify = lambda key, stage, end: evidence(
        p, stage, physical_pose_verified=True, **flags
    )
    state = s.authorize(p, go, evidence(p, **flags))
    body = dict(action=action, plan_id=state["plan_id"])
    with pytest.raises(ValueError):
        s.command(body)
    s.command(body, local=True)
    s.worker.join(0.5)
    assert s.status()["state"] == "complete", s.fault
    assert not s.status()["allowed"]
    (msg,) = ctrl.clients["right"].messages
    assert all(("g" in point) == (action == "closure") for point in msg["points"])
    assert ("contact" in msg) == (action == "descent")
    s.close()


def test_joint_and_hover_cannot_smuggle_motion(rig):
    from scripts.execution_supervisor import validate

    profiles = rig.controller.profiles
    profiles["right"].update(max_step_raw=50, max_session_displacement_raw=50)
    p = isolated("joint")
    p["joint"] = "elbow_flex"
    with pytest.raises(ValueError, match="Multiple joints"):
        validate(p, profiles)
    p = isolated("approach")
    p["stages"]["approach"][0]["points"][-1]["gripper"] -= 1
    with pytest.raises(ValueError, match="gripper motion"):
        validate(p, profiles)
    p = isolated("descent")
    p["stages"]["descent"][0]["descent"] = False
    with pytest.raises(ValueError, match="contact mode"):
        validate(p, profiles)


def test_passive_jaw_server_requires_explicit_null_and_no_contact(rig):
    from scripts.execution_supervisor import validate

    ctrl = rig.controller
    right = ctrl.profiles["right"]
    right.update(
        max_step_raw=50, max_session_displacement_raw=50, grasp={"approved": False}
    )
    hello = ctrl.clients["right"].hello
    with pytest.raises(ValueError, match="bounded stream"):
        validate(isolated("joint"), ctrl.profiles)
    right["streaming"]["max_speed_raw_per_s"] = 20
    hello["streaming"] = right["streaming"].copy()
    hello.pop("grasp")
    with pytest.raises(ValueError, match="server settings"):
        ctrl.check_server("right")
    hello["grasp"] = None
    ctrl.check_server("right")
    validate(isolated("joint"), ctrl.profiles)
    for action in ("closure", "descent", "lift", "retreat"):
        with pytest.raises(ValueError, match="not approved"):
            validate(isolated(action), ctrl.profiles)
    with pytest.raises(ValueError, match="Gripper disabled"):
        ctrl.execute(
            "right", isolated("joint")["stages"]["joint"][0], threading.Event()
        )
    assert not ctrl.clients["right"].messages


def test_supervised_turn_receipts_and_stable_verification(rig):
    from test_collaborative_turn import CHECKS as preflight
    from test_collaborative_turn import Rig

    from scripts.supervised_turn import SupervisedTurn, workflow

    board = Rig()
    bridge = SupervisedTurn(
        board.turn.records, "demo", "pose", "v", rig, layout="slide"
    )
    advice = workflow(board.turn.records, board.turn.state, "v")
    assert [s["arm"] for s in advice["steps"]] == [
        "right",
        "left",
        "left",
        "left",
        "left",
    ]
    assert not advice["motion_allowed"]
    for i in range(5):
        task = bridge.turn.task()
        t = clock()
        frame = dict(
            mode="live",
            session="demo",
            version="v",
            stamp_ns=t,
            confirmed=dict(state=bridge.turn.state),
            marker=dict(rms_px=0.3, survey_rms_px=0.3),
            arms={k: dict(blocks=[], stamp_ns=t) for k in ARMS},
            sync=dict(paired_arms=list(ARMS), missing_arms=[]),
            walls=dict(W01=dict(top_layer="upper")),
        )
        with pytest.raises(ValueError, match="snapshot"):
            bridge.intent(dict(frame, mode="replay"))
        with pytest.raises(ValueError, match="paired"):
            bridge.intent(
                dict(frame, sync=dict(paired_arms=["left"], missing_arms=["right"]))
            )
        with pytest.raises(ValueError, match="game state"):
            bridge.intent(dict(frame, confirmed=None))
        with pytest.raises(ValueError, match="feedback"):
            display = dict(frame["arms"]["left"], display_only=True)
            bridge.intent(dict(frame, arms=dict(frame["arms"], left=display)))
        with pytest.raises(ValueError, match="feedback"):
            bridge.intent(
                dict(
                    frame,
                    arms=dict(frame["arms"], left=dict(blocks=[], stamp_ns=t + 1)),
                )
            )
        with pytest.raises(ValueError, match="alignment"):
            bridge.intent(dict(frame, marker={}))
        with pytest.raises(ValueError, match="unresolved"):
            bridge.intent(dict(frame, review=dict(event="change")))
        p = dict(plan(task["arm"]), **bridge.intent(frame))
        p["run_id"] = str(i)
        rig.controller.verify = lambda key, stage, end: evidence(p, stage)
        start(rig, p)
        checks = dict(preflight, target_verified=True, access_stop_ready=True)
        with pytest.raises(ValueError, match="differs"):
            bridge.attach(dict(frame, stamp_ns=t + 1), checks)
        bridge.attach(frame, checks)
        with pytest.raises(ValueError, match="placement"):
            bridge.finish([], True)
        for stage in STAGES:
            request(rig, stage)
        station = {}
        if i == 0:
            station.update(buffer="t1", wall_removed=task["source"])
        elif i == 1:
            station.update(upright=dict(track="t1", tile="8p", confidence=0.9))
        elif i == 2:
            board.rack[-1] = "8p"
        elif i == 3:
            index = int(task["source"][1:]) - 1
            board.slots["DH01"] = board.rack[index]
            board.rack[index] = None
        else:
            board.rack = [t for t in board.rack if t] + [None]
        scans = board.views(**station)
        with pytest.raises(ValueError, match="three new"):
            bridge.finish(scans, True)
        for row in scans:
            row.update(twin_version="v", bundle=str(clock()))
        state = bridge.finish(scans, True)
    assert state["complete"] and state["state"]["phase"] == "awaiting_response"
    assert state["state"]["last_discard"]["tile_type"] == board.slots["DH01"]
    assert not state["motion_allowed"] and len(state["log"]) == 5
    assert all(len(client.messages) > 0 for client in rig.controller.clients.values())
