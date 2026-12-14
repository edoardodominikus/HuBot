"""Exercise the diagnostic HTTP handler in memory with no physical devices."""

import base64
import io
import json
import time
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from scripts import play_table, player_debug


def request(path, feed, method="GET", session=None):
    output = io.BytesIO()
    sock = SimpleNamespace(
        makefile=lambda *args: io.BytesIO(
            f"{method} /debug/token/{path} HTTP/1.0\r\n\r\n".encode()
        ),
        sendall=output.write,
    )
    server = SimpleNamespace(
        room="/debug/token/",
        debug_path=session,
        recording=None,
        feeds={"rgb": feed, "depth": feed, "left": feed, "right": feed},
        intrinsics=player_debug.saved_intrinsics()[:2],
    )
    play_table.CameraDebugHandler(sock, ("127.0.0.1", 1234), server)
    header, body = output.getvalue().split(b"\r\n\r\n", 1)
    return int(header.split()[1]), body


def test_readonly():
    assert request("state", None)[0] == 404
    assert request("command", None, "POST")[0] == 405
    assert b"Camera check" in request("", None)[1]


def test_feeds():
    frame = np.zeros((720, 1280, 3), np.uint8)
    feed = SimpleNamespace(error=None, get=lambda: (frame, time.monotonic()))
    for name in ("rgb", "left", "right"):
        status, body = request(name, feed)
        assert status == 200
        assert base64.b64decode(json.loads(body)["jpeg"]).startswith(b"\xff\xd8")
    frame = np.full((480, 848), 500, np.uint16)
    assert "100.0%" in json.loads(request("depth", feed)[1])["detail"]
    frame = cv2.imread(
        str(player_debug.ROOT / "outputs/lack_d435i/first_pick_camera/rgb.png")
    )
    if frame is not None:
        assert "Marker 0" in json.loads(request("rgb", feed)[1])["detail"]
    feed.get = lambda: (
        frame if frame is not None else np.zeros(1),
        time.monotonic() - 3,
    )
    assert "Stale" in json.loads(request("left", feed)[1])["error"]
    feed.error = "Disconnected"
    assert json.loads(request("right", feed)[1]) == {"error": "Disconnected"}


def test_debug_only(monkeypatch):
    called = []
    monkeypatch.setattr(
        player_debug, "serve", lambda handler, port: called.append((handler, port))
    )
    monkeypatch.setattr("sys.argv", ["play_table", "--camera-debug"])
    play_table.main()
    assert called == [(play_table.CameraDebugHandler, 0)]
    monkeypatch.setattr(
        "sys.argv", ["play_table", "--camera-debug", "--host", "0.0.0.0"]
    )
    with pytest.raises(SystemExit):
        play_table.main()


def test_review_four_views(tmp_path):
    from scripts.physical_session import Session, atomic
    from scripts.verify_capture import check

    path = tmp_path / "record"
    pose = (
        player_debug.ROOT
        / "outputs/lack_d435i/table_20261213_150629_534161/marker_pose.json"
    )
    if not pose.exists():
        pytest.skip("Calibration fixture unavailable")
    session = Session(path, pose, device_map={})
    rgb = cv2.imread(str(pose.with_name("rgb.png")))
    depth = np.full((480, 848), 456, np.uint16)
    now = time.monotonic()
    feeds = {
        k: SimpleNamespace(error=None, get=lambda: (rgb, now))
        for k in ("rgb", "left", "right")
    }
    feeds["depth"] = SimpleNamespace(error=None, get=lambda: (depth, now))
    session.collect(feeds)
    atomic(path / "finished.json", dict(accepted=1))
    report = check(path)
    assert report["usable_marker_frames"] == 1 and not report["verified"]
    data = json.loads(request("diagnostics", None, session=path)[1])
    assert data["mode"] == "replay" and data["detection"] is None
    key = data["available"][0]
    for k in feeds:
        status, body = request(f"recorded/{key}/{k}", None, session=path)
        assert status == 200 and body.startswith(b"\x89PNG")
    assert request(f"recorded/{key}/../pose.json", None, session=path)[0] == 404
    (path / "frames" / key / "right.png").write_bytes(b"broken")
    with pytest.raises(ValueError, match="Invalid right frame"):
        check(path)


def test_debug_reader_recovers_and_staggers(monkeypatch):
    from contextlib import nullcontext
    from threading import Event

    from scripts import camera_feeds

    release = Event()
    started = []

    def read(stream, *args):
        started.append(stream)
        if len(started) == 1:
            raise RuntimeError("Timed out")
        if started.count(stream) > (2 if stream == "rgb" else 1):
            release.wait(4)
        return np.ones(1)

    monkeypatch.setattr(camera_feeds, "read_frame", read)
    rgb = camera_feeds.Feed("rgb", lambda: nullcontext("rgb"), (1,), debug_key="rgb")
    depth = camera_feeds.Feed(
        "depth", lambda: nullcontext("depth"), (1,), debug_key="depth", after=rgb.ready
    )
    try:
        assert depth.ready.wait(3)
        assert started[:2] == ["rgb", "rgb"]
        assert rgb.attempt == 2 and rgb.error is None and rgb.get()[0] is not None
    finally:
        rgb.stop()
        depth.stop()
        release.set()
        for f in (rgb, depth):
            f.thread.join(2)
            assert not f.thread.is_alive()


def test_debug_subset(monkeypatch):
    called = []
    monkeypatch.setattr(
        player_debug,
        "serve",
        lambda handler, port, args: called.append(args.camera_set),
    )
    monkeypatch.setattr(
        "sys.argv", ["play_table", "--camera-debug", "--camera-set", "rgb"]
    )
    play_table.main()
    assert called == ["rgb"]
    monkeypatch.setattr(player_debug, "overhead_feed", lambda **kwargs: object())
    assert list(player_debug.sources("rgb")) == ["rgb"]
    monkeypatch.setattr(
        "sys.argv",
        [
            "play_table",
            "--camera-debug",
            "--camera-set",
            "rgb",
            "--record-session",
            "a",
            "--pose",
            "b",
        ],
    )
    with pytest.raises(SystemExit):
        play_table.main()


def test_camera_load_plan(monkeypatch):
    from scripts import check_camera_load as load

    calls = []
    monkeypatch.setattr(load, "devices", lambda: {})
    monkeypatch.setattr(
        load, "probe", lambda mode, fps, seconds: calls.append((mode, fps))
    )
    assert load.main(6) == 2
    assert calls[:2] == [("all", 15), ("all", 30)]
    assert ("rgb-wrists", 15) in calls
    monkeypatch.setattr(load, "probe", lambda mode, fps, seconds: True)
    assert load.main(6) == 0


def test_debug_rates(monkeypatch):
    calls = []

    def source(*args, **opts):
        calls.append((opts.get("debug_key"), opts.get("fps")))
        return SimpleNamespace(ready=None)

    monkeypatch.setattr(player_debug, "overhead_feed", source)
    monkeypatch.setattr(player_debug, "wrist_feed", source)
    monkeypatch.setattr(player_debug, "Feed", source)
    assert set(player_debug.sources("rgb-wrists")) == {"rgb", "left", "right"}
    assert calls == [("rgb", 15), ("left", 15), ("right", 15)]
    assert set(player_debug.sources("all", 30)) == {"rgb", "depth", "left", "right"}
    assert calls[-1] == ("right", 30)


def test_temporary_wrist_ports(monkeypatch):
    from scripts.physical_session import camera_setup, devices

    monkeypatch.setenv("HUBOT_LEFT_WRIST_CAMERA", "/dev/test_left")
    monkeypatch.setenv("HUBOT_RIGHT_WRIST_CAMERA", "/dev/test_right")
    mapping = devices()
    for side in ("left", "right"):
        assert mapping[side]["configured"] == camera_setup()[side + "_wrist_camera"]
        assert mapping[side]["configured"] == "/dev/test_" + side


def test_synchronized_skips_skewed_latest_without_reuse():
    from scripts.physical_session import synchronized
    now = time.monotonic()
    feeds = {
        "rgb": SimpleNamespace(recent=lambda: [(1,now-.11),(2,now-.01)]),
        "depth": SimpleNamespace(recent=lambda: [(3,now-.105)]),
    }
    pair = synchronized(feeds, ("rgb","depth"), {})
    assert pair["rgb"][0] == 1
    assert not synchronized(feeds, ("rgb","depth"), {"depth":now-.105})
