"""Dual display tests use archived encoder counts and pipes. No hardware access."""

import io
import json
import os
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest
from test_table_twin import AUDIT, FACTORY, positions, read_json

from scripts import grasp_tile, play_table
from scripts import twin_feedback as tf
from scripts.table_twin import TwinEndpoint, aligned, recorded_feedback
from scripts.twin_arm_server import EncoderTap, instrument

pytest_plugins = ["test_table_twin"]


@pytest.fixture
def dual(cal):
    feedback = tf.DualFeedback.__new__(tf.DualFeedback)
    feedback.version = cal.version
    feedback.arms = {
        side: tf.ArmFeed(side, cal, read_json(AUDIT / (side + ".json")))
        for side in ("left", "right")
    }
    return feedback


def test_fast_feed_and_camera_windows(dual, cal, check, monkeypatch):
    server = SimpleNamespace(
        debug_path=None,
        recording=SimpleNamespace(twin_calibration=cal),
        pickup_check=check,
        feeds={},
        twin_feedback=dual,
        web_motion=SimpleNamespace(job=None, status=lambda: pytest.fail("heartbeat")),
    )
    endpoint = TwinEndpoint(server, FACTORY)
    twin = endpoint.get_twin()
    assert twin.index()["dual_feedback"]
    now = time.monotonic_ns()
    monkeypatch.setattr(time, "monotonic_ns", lambda: now)
    raw = positions("left")
    jaw = raw.pop("gripper")
    left, right = [dual.arms[k].samples for k in ("left", "right")]
    left.reset("Motor controller")
    left.add(now - 10_000_000, raw, dict(raw, shoulder_pan=raw["shoulder_pan"] + 10))
    right.reset("Torque off reader")
    right.add(now - 20_000_000, positions("right"))
    frame = json.loads(endpoint.get("arms")[1])
    assert frame["motion_allowed"] is False and set(frame["arms"]) == {"left", "right"}
    tip = frame["arms"]["left"]
    assert tip["display_only"]
    assert tip["moving_tip_mm"] is None and tip["tip_gap_mm"] is None
    assert all(b["link"] != "moving_jaw_so101_v1" for b in tip["boxes"])
    assert "gripper" not in tip["joints"]
    assert tip["tcp_mm"] == pytest.approx(cal.pose("left", positions("left"))["tcp_mm"])
    with pytest.raises(ValueError):
        cal.pose("left", raw)
    left.add(now - 5_000_000, {"gripper": jaw})
    assert set(recorded_feedback(server, cal, now - 7_000_000)) == {"right"}
    assert set(recorded_feedback(server, cal, now)) == {"left", "right"}
    full = twin.live_arms()["arms"]["left"]
    assert (
        full["age_ms"] == 10
        and full["tip_gap_mm"] is not None
        and full["tracking_mm"] > 0
    )
    assert not aligned(now - 6_000_000, full)
    assert not aligned(now + 80_000_000, full)
    now += 95_000_000
    left.add(now, raw)
    assert twin.live_arms()["arms"]["left"]["tip_gap_mm"] is None
    assert not recorded_feedback(server, cal, now)
    right.fail("lost")
    assert set(twin.live_arms()["arms"]) == {"left"}
    now += 500_000_000
    assert not twin.live_arms()["arms"]
    dual.version = "different"
    with pytest.raises(ValueError, match="calibration"):
        twin.live_arms()
    twin.replay = True
    with pytest.raises(ValueError, match="unavailable"):
        twin.live_arms()


def test_reject_bad_rows_and_foreign_port(dual, cal, monkeypatch):
    stamp = time.monotonic_ns()
    s = dual.arms["left"].samples
    s.add(stamp, positions("left"))
    for when, raw in [
        (stamp, positions("left")),
        (stamp + 10**9, positions("left")),
        (stamp + 1, {"elbow_flex": 200}),
        (stamp + 2, {"gripper": -1}),
    ]:
        with pytest.raises(ValueError):
            s.add(when, raw)
    audit = read_json(AUDIT / "left.json")
    with pytest.raises(ValueError):
        tf.ArmFeed("right", cal, audit)
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *a, **kw: SimpleNamespace(returncode=0, stdout=b"123", stderr=b""),
    )
    with pytest.raises(ValueError, match="exclusive"):
        tf.require_free("mock-port")


class Child:
    def __init__(self, pid):
        self.pid = pid
        self.returncode = None
        self.stdin = io.BytesIO()
        self.stdout = io.BytesIO()

    def poll(self):
        return self.returncode

    def wait(self, timeout):
        assert self.stdin.closed
        self.returncode = 0
        return 0


def idle(dual, monkeypatch):
    feed = dual.arms["left"]
    feed.idle = Child(123)
    feed.worker = SimpleNamespace(join=lambda t: None, is_alive=lambda: False)
    feed.samples.add(time.monotonic_ns(), positions("left"))
    monkeypatch.setattr(tf, "require_free", lambda port: None)
    return feed


def test_handoff_and_return(dual, monkeypatch):
    feed = idle(dual, monkeypatch)
    other = dual.arms["right"].idle = Child(456)
    assert dual.busy(["123 reader", "456 reader", "987 foreign"]) == ["987 foreign"]
    previous = feed.idle
    launched = []

    def spawn(cmd, **opts):
        launched.append(cmd)
        if len(launched) == 1:
            assert previous.poll() == 0 and previous.stdin.closed
            assert cmd[2].endswith("/twin_arm_server.py")
            fd = int(opts["env"]["HUBOT_ENCODER_FD"])
            assert opts["pass_fds"] == (fd,)
            return Child(234)
        assert cmd[2] == "scripts/joint_stream.py"
        return Child(345)

    monkeypatch.setattr(subprocess, "Popen", spawn)
    proc = feed.launch(
        ["run", "python", "server", "--allow-motion"],
        dict(env={"SO101_ARM": "left"}),
        lambda: True,
    )
    assert feed.idle is None and feed.controller is proc and not other.stdin.closed
    proc.returncode = 0
    feed.released(proc)
    assert feed.idle.pid == 345 and feed.controller is None
    feed.close()
    assert not other.stdin.closed


@pytest.mark.parametrize("reason", ["timeout", "fault", "heartbeat", "busy"])
def test_failed_handoff_never_opens_controller(dual, monkeypatch, reason):
    feed = idle(dual, monkeypatch)
    monkeypatch.setattr(
        subprocess, "Popen", lambda *a, **k: pytest.fail("controller opened")
    )
    monkeypatch.setattr(feed, "_resume", lambda: None)
    if reason == "timeout":

        def timeout(**kw):
            raise subprocess.TimeoutExpired("reader", 4)

        feed.idle.wait = timeout
    if reason == "fault":
        feed.samples.fail("read failed")
    if reason == "busy":

        def busy(port):
            raise ValueError("busy")

        monkeypatch.setattr(tf, "require_free", busy)
    with pytest.raises(ValueError):
        feed.launch([], dict(env={"SO101_ARM": "left"}), lambda: reason != "heartbeat")


def test_pipe_drops_when_full_and_disconnected():
    r, w = os.pipe()
    try:
        tap = EncoderTap(w, "left")
        tap.send(positions("left"))
        assert json.loads(os.read(r, 4096))["positions"] == positions("left")
        with pytest.raises(BlockingIOError):
            while True:
                os.write(w, b"x" * 4096)
        tap.send(positions("left"))
    finally:
        os.close(r)
    try:
        tap.send(positions("left"))
        assert tap.fd is None
    finally:
        os.close(w)


def test_controller_reads_unchanged_during_command(monkeypatch):
    raw = positions("left")
    axes = {k: raw[k] for k in tf.ARM}
    reads, events = [], []
    tap = SimpleNamespace(fd=1, send=lambda p, *args, **kw: events.append(p))
    monkeypatch.setattr(sys, "stdin", SimpleNamespace(fileno=lambda: 0))

    class Lines:
        def __init__(self, fd):
            self.tests = 0

        def ready(self, t):
            if t == 0:
                return False
            self.tests += 1
            return self.tests == 2

        def readline(self):
            return "input"

    def handle(stream):
        assert arm.positions() == axes and grip.position() == raw["gripper"]
        assert motion.io.read() == raw
        assert stream.readline() == "input" and stream.tests == 2
        return "done"

    def serve(arm, grip, g, stream, **kw):
        assert stream.readline() == "input"
        return server.handle(stream)

    def read(bus, j, reg, attempts):
        assert attempts == 1
        assert reg == "Present_Position"
        reads.append(j)
        return raw[j]

    arm = SimpleNamespace(bus=None, goal={}, positions=lambda: axes)
    grip = SimpleNamespace(position=lambda: raw["gripper"])
    motion = SimpleNamespace(io=SimpleNamespace(read=lambda: raw))
    server = SimpleNamespace(
        serve=serve, handle=handle, LineReader=Lines, ARM=tf.ARM, read_status=read
    )
    instrument(server, tap)
    assert server.serve(arm, grip, None, motion=motion) == "done"
    assert reads == [*tf.ARM, "gripper"]
    assert events == [raw, axes, {"gripper": raw["gripper"]}, raw]


def test_expired_hello_closes_before_use(monkeypatch):
    monkeypatch.setattr(grasp_tile, "simulator_active", lambda: False)
    proc = Child(15)
    proc.stdout = io.StringIO('{"id":0,"ok":true}\n')
    released = []
    feed = SimpleNamespace(launch=lambda *a: proc, released=released.append)
    with pytest.raises(grasp_tile.Halt, match="expired"):
        grasp_tile.ArmClient(None, twin_feed=feed, ready=lambda: False)
    assert proc.stdin.closed and released == [proc]


def test_flag_requires_live_web_motion(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["play_table", "--twin-feedback"])
    with pytest.raises(SystemExit):
        play_table.main()
    assert "--twin-feedback requires --web-motion" in capsys.readouterr().err
