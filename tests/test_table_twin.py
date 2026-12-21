"""Offline replay, calibration and observation boundaries. No device fixtures."""

import io
import json
import subprocess
import time
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from scripts import stack_height, twin_geometry
from scripts.commission_table import ROOT
from scripts.physical_session import Session, atomic, read_json
from scripts.pickup_check import PickupCheck
from scripts.play_table import CameraDebugHandler
from scripts.table_twin import (
    TableTwin,
    TwinEndpoint,
    confirmed,
    controller_sample,
    validated_bundle,
)
from scripts.twin_objects import Tracks

FACTORY = ROOT / "outputs/integration/d435i_factory_20261214.json"
POSE = ROOT / "outputs/lack_d435i/table_20261214_170338_034161/marker_pose.json"
AUDIT = ROOT / "outputs/integration/arm_check_1797243647124174481"


@pytest.fixture(scope="module")
def check():
    return PickupCheck(POSE, FACTORY)


@pytest.fixture(scope="module")
def cal(check):
    return twin_geometry.Calibration(check, FACTORY)


def positions(side):
    return {
        k: m["Present_Position"]
        for k, m in read_json(AUDIT / (side + ".json"))["motors"].items()
    }


def test_native_depth_and_height_reproject(check):
    reg = stack_height.Registration(
        check.s.K, cv2.Rodrigues(check.s.R)[0].ravel(), check.s.t
    )
    depth = np.zeros((480, 848), np.uint16)
    depth[240, 425] = 600
    xyz = twin_geometry.raw_cloud(check, reg, depth)
    assert xyz.shape == (1, 3)
    p = xyz @ reg.R.T + reg.tvec
    d = (p - check.t) @ check.R
    assert np.allclose(d[0, 2], 600 * check.scale)
    px = d @ check.K.T
    assert np.allclose(px[:, :2] / px[:, 2:], [[425, 240]])
    h = np.full((720, 1280), np.nan)
    h[360, 640] = 28
    point = twin_geometry.height_cloud(reg, h)
    assert np.allclose(point[:, 2], 28)
    assert np.allclose(check.s.project(point), [[640, 360]])
    with pytest.raises(ValueError):
        twin_geometry.raw_cloud(check, reg, depth[:200])


@pytest.mark.parametrize("side", ["left", "right"])
def test_arm_conventions_and_moving_camera(cal, side):
    if side not in cal.models:
        pytest.skip(f"Workspace model unavailable: {cal.errors[side]}")
    m = cal.models[side]
    raw = positions(side)
    a = cal.pose(side, raw)
    assert np.allclose(a["tcp_mm"], m.tip(m.q(raw)) * 1000)
    b = cal.pose(side, dict(raw, shoulder_pan=raw["shoulder_pan"] + 10))
    assert not np.allclose(a["wrist"]["origin_mm"], b["wrist"]["origin_mm"])
    assert a["independently_observed_tcp_mm"] is None
    assert len(a["joints"]) == 6 and len(a["boxes"]) > 5
    for n, j in a["joints"].items():
        c = cal.arms[side]["joints"][n]
        assert j["rad"] == pytest.approx(
            c["sign"] * (raw[n] - c["raw_at_zero"]) * 2 * np.pi / 4096
        )
    with pytest.raises(ValueError):
        cal.pose(side, {"gripper": 1})


def test_refuse_legacy_fallback(check, monkeypatch):
    monkeypatch.setattr(twin_geometry, "calibrated_map", lambda side: None)
    c = twin_geometry.Calibration(check, FACTORY)
    assert not c.models and set(c.errors) == {"left", "right"}


def test_capture_version_and_tamper(tmp_path, cal):
    session = Session(tmp_path / "record", POSE, device_map={})
    session.bind_calibration(cal)
    assert read_json(session.path / "session.json")["twin_version"] == cal.version
    assert read_json(session.path / "twin_calibration.json")["files"] == cal.files
    twin = TableTwin(SimpleNamespace(debug_path=session.path, recording=None), FACTORY)
    assert twin.cal.version == cal.version
    (session.path / "pose.json").write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed"):
        twin.snapshot("index")


def test_game_as_of_frame_and_mismatch(tmp_path):
    event = dict(observation="11", state={"phase": "awaiting_draw"})
    atomic(
        tmp_path / "turn.json",
        dict(timeline=[event, dict(observation="20")], session="s", calibration="v"),
    )
    assert confirmed(tmp_path, "s", "v", 10) is None
    assert confirmed(tmp_path, "s", "v", 17) == event
    with pytest.raises(ValueError):
        confirmed(tmp_path, "s", "wrong", 30)


def test_no_inferred_telemetry_from_command():
    assert (
        controller_sample(
            [dict(call=dict(cmd="move", goal=positions("left")), reply={"ok": True})]
        )
        is None
    )


def test_tracks_and_ambiguous_discard():
    def tile(zone="DR01"):
        return dict(
            face="1m",
            zone=zone,
            confidence=0.9,
            point_mm=[20, 30, 14],
            depth={"spread_mm": 2},
            uv=[20, 30],
            visibility="observed",
        )

    game = dict(
        sequence=2, current_seat=1, phase="awaiting_discard", discards=[[], [], [], []]
    )
    t = Tracks()
    t.update(1, [], game)
    a, event = t.update(2, [tile()], game)
    assert event["support"] == [2]
    assert t.update(2, [tile()], game)[1] == event
    t.update(3, [tile()], game)
    _, p = t.update(4, [tile()], game)
    assert p["support"] == [2, 3, 4] and p["compatible"] and not p["confirmed"]
    occluded, _ = t.update(5, [], game)
    assert occluded[0]["visibility"] == "occluded or unknown"
    assert t.update(6, [tile()], game)[0][0]["id"] == a[0]["id"]
    _, dup = t.update(7, [tile(), tile()], game)
    assert "Uncertain" in dup["reason"]
    for mark in ("DL01", "DX01"):
        t.update(1, [], game)
        _, p = t.update(2, [tile(mark)], game)
        assert not p["compatible"] and not p["confirmed"]
    assert t.update(2_000_000_000, [], game)[0] == []


def test_live_uses_existing_supervisor_only(cal, check, monkeypatch):
    side = "right"
    if side not in cal.models:
        pytest.skip("Right workspace unavailable")
    stamp = time.monotonic_ns() - 20_000_000
    rgb = np.zeros((720, 1280, 3), np.uint8)
    sample = dict(stamp_ns=stamp, positions=positions(side), blocks=[])
    feed = SimpleNamespace(
        get=lambda: (rgb, (stamp + 1_000_000) / 1e9),
        device={"configured": cal.info["routing"][side]},
    )
    server = SimpleNamespace(
        debug_path=None,
        recording=None,
        pickup_check=check,
        feeds={side: feed},
        arm_snapshot={side: dict(calibration_sha256=cal.hash("right_servo"))},
        supervisor=SimpleNamespace(
            status=lambda: dict(joints={side: sample}, blocks=["blocked"])
        ),
        web_motion=SimpleNamespace(job=None, status=lambda: pytest.fail("Heartbeat")),
    )
    monkeypatch.setattr("scripts.table_twin.Calibration", lambda *_: cal)
    twin = TableTwin(server, FACTORY)
    twin.assets["key"] = {}

    def read(delta):
        state = dict(twin.base("live"), stamp_ns=stamp + delta, asset="key")
        twin.telemetry(state)
        return state

    assert side in read(1_000_000)["cameras"]
    assert read(100_000_000)["arms"][side]["unaligned"]
    sample["stamp_ns"] = stamp - 1_000_000_000
    assert not read(0)["arms"]


def test_replay_isolation_and_http(monkeypatch):
    path = ROOT / "outputs/integration/combined_1713"
    if not path.exists():
        pytest.skip("Requires archived RGBD data")

    def fail(*args, **kwargs):
        pytest.fail("Replay attempted to acquire hardware or start a process")

    monkeypatch.setattr(subprocess, "Popen", fail)
    monkeypatch.setattr(cv2, "VideoCapture", fail)
    monkeypatch.setattr("scripts.player_debug.sources", fail)
    monkeypatch.setattr("scripts.grasp_tile.ArmClient", fail)
    monkeypatch.setattr("scripts.joint_feedback.JointFeedback", fail)
    monkeypatch.setattr("scripts.live_perception.Perception._load", fail)
    server = SimpleNamespace(
        room="/debug/test/", debug_path=path, recording=None, feeds={}
    )
    server.twin = TwinEndpoint(server, FACTORY)

    def http(route, method="GET"):
        out = io.BytesIO()
        sock = SimpleNamespace(
            makefile=lambda *a: io.BytesIO(
                f"{method} /debug/test/twin/{route} HTTP/1.0\r\n\r\n".encode()
            ),
            sendall=out.write,
        )
        CameraDebugHandler(sock, ("127.0.0.1", 1), server)
        header, body = out.getvalue().split(b"\r\n\r\n", 1)
        return int(header.split()[1]), body

    code, b = http("frame/803327816262622")
    assert code == 200
    j = json.loads(b)
    assert j["mode"] == "replay" and j["motion_allowed"] is False and not j["arms"]
    assert j["tiles"] and j["cloud"]["depth"] > 100
    assert len(http("cloud/" + j["asset"])[1]) == sum(j["cloud"].values()) * 12
    assert http("rgb/" + j["asset"])[1].startswith(b"\xff\xd8")
    server.twin.twin.assets.clear()
    refreshed = json.loads(http("frame/803327816262622")[1])
    assert refreshed["asset"] != j["asset"]
    assert http("cloud/" + refreshed["asset"])[0] == 200
    assert http("index", "POST")[0] == 405
    assert http("frame/../../pose.json")[0] == 404
    assert http("frame/0")[0] == 409
    assert http("run/0/1")[0] == 409


def test_reject_unmatched_bundle(tmp_path):
    folder = tmp_path / "frames/100"
    folder.mkdir(parents=True)
    b = dict(
        bundle="100",
        session="s",
        calibration="v",
        arrival_monotonic_ns=dict(rgb=100, depth=90_000_000),
    )
    atomic(folder / "bundle.json", b)
    with pytest.raises(ValueError, match="skew"):
        validated_bundle(tmp_path, "100", "s", "v")
    b["arrival_monotonic_ns"]["depth"] = 99
    b["image_sha256"] = dict(rgb="bad")
    atomic(folder / "bundle.json", b)
    (folder / "rgb.png").write_bytes(b"bad")
    with pytest.raises(ValueError, match="hash"):
        validated_bundle(tmp_path, "100", "s", "v")


def test_recorded_wrist_alignment_and_controller_tracking(cal):
    from pathlib import Path

    root = Path("/mnt/hdd/mahjongbot/grasp_runs")
    runs = [
        root / name / "events.json"
        for name in ("20261216-201448-hu-left", "20261216-141706-grasp")
    ]
    if not all(p.is_file() for p in runs) or len(cal.models) != 2:
        pytest.skip("Requires December controller recordings and installed calibration")
    server = SimpleNamespace(
        debug_path=ROOT / "outputs/integration/combined_1713", recording=None
    )
    if not server.debug_path.exists():
        pytest.skip("Archived session unavailable")
    backup = cal.paths["right_motion"].with_name(
        "motion.json.bak-20261216-220635-stream100"
    )
    if cal.hash("right_motion")[:16] != "5796c4cfcc441cdd":
        with pytest.raises(ValueError, match="Incompatible run calibration"):
            TableTwin(server, FACTORY, runs=runs)
        server.twin_profiles = [("right", backup)]
        with pytest.raises(ValueError, match="matching controller log"):
            TableTwin(server, FACTORY)
    twin = TableTwin(server, FACTORY, runs=runs)
    assert twin.cal.hash("right_motion")[:16] == "5796c4cfcc441cdd"
    left = twin.snapshot("run", run=0, index=36)
    assert "asset" not in left["cameras"]["left"] and "151 ms" in left["warnings"][-1]
    assert "STOPPED" in twin.snapshot("run", run=0, index=54)["stage"]
    right = twin.snapshot("run", run=1, index=19)
    camera = right["cameras"]["right"]
    assert camera["skew_ms"] == 18 and twin.assets[camera["asset"]]["right"].startswith(
        b"\xff\xd8"
    )
    assert "rgb" not in right["cameras"] and right["session"] != twin.meta["id"]
    move = twin.snapshot("run", run=1, index=9)["arms"]["right"]
    assert move["tracking_mm"] > 0 and move["command"]["tcp_mm"] != move["tcp_mm"]


def test_printed_marker_uses_survey_preprocessing(check):
    file = ROOT / "outputs/integration/combined_1713/frames/803418171659746/rgb.png"
    if not file.exists():
        pytest.skip("Requires printed sheet recording")
    reg = stack_height.Registration(
        check.s.K, cv2.Rodrigues(check.s.R)[0].ravel(), check.s.t
    )
    refs = twin_geometry.marker(check.s, reg, cv2.imread(str(file)))
    assert refs["rms_px"] < 1 and refs["measured_px"] is not None


def test_fusion_matches_exact_detection_and_never_refreshes_controller(
    cal, check, monkeypatch
):
    from scripts.overhead_perception import Overhead

    stamp = time.monotonic_ns()
    rgb = np.zeros((720, 1280, 3), np.uint8)
    depth = np.zeros((480, 848), np.uint16)
    reg = stack_height.Registration(
        check.s.K, cv2.Rodrigues(check.s.R)[0].ravel(), check.s.t
    )
    ov = Overhead(check, None)
    ov.latest = dict(
        stamp=stamp,
        registration=reg,
        rgb=rgb,
        depth=depth,
        depth_ns=stamp,
        maps={},
        counts={},
    )
    ov.detected(
        dict(stamp=stamp, pose_sha256=check.s.version, weights="matched", boxes=[])
    )
    ov.detected(
        dict(stamp=stamp + 1, pose_sha256="different", weights="newer", boxes=[])
    )
    server = SimpleNamespace(
        debug_path=None, recording=None, feeds={}, pickup_check=check, overhead=ov
    )
    monkeypatch.setattr("scripts.table_twin.Calibration", lambda *_: cal)
    twin = TableTwin(server, FACTORY)
    snapshot = twin.snapshot("fusion")
    assert snapshot["weights"] == "matched" and not snapshot["motion_allowed"]
    assert snapshot["registration"]["fitted"] is False
    assert twin.snapshot("fusion")["asset"] == snapshot["asset"]
    ov.latest = dict(ov.latest, stamp=stamp + 1)
    with pytest.raises(ValueError, match="survey mismatch"):
        twin.snapshot("fusion")
    with pytest.raises(ValueError, match="dashboard mode"):
        twin.snapshot("frame", "1")


def test_history_uses_latest_preceding_reply_not_next(tmp_path):
    from scripts.execution_supervisor import Supervisor

    s = Supervisor(tmp_path / "trace")
    t = time.monotonic_ns() - 60_000_000
    for side in ("left", "right"):
        s.observe(side, positions(side), [], t)
        s.observe(side, positions(side), [], t + 40_000_000)
    matches = s.feedback_at(t + 20_000_000)
    assert {a: r["stamp_ns"] for a, r in matches.items()} == {"left": t, "right": t}
    assert s.feedback_at(t - 1) == {}
    matches["left"]["positions"].clear()
    assert s.feedback_at(t)["left"]["positions"] == positions("left")
    assert s.status()["joints"]["right"]["stamp_ns"] == t + 40_000_000


def test_joint_capture_roundtrip_and_tamper(tmp_path, cal):
    from scripts.execution_supervisor import Supervisor
    from scripts.table_twin import recorded_feedback

    path = tmp_path / "demo"
    audit = {s: dict(calibration_sha256=cal.hash(s + "_servo")) for s in cal.models}
    server = SimpleNamespace(
        supervisor=Supervisor(tmp_path / "trace"), arm_snapshot=audit
    )
    capture = Session(
        path,
        POSE,
        device_map={k: dict(configured=v) for k, v in cal.info["routing"].items()},
    )
    capture.bind_calibration(cal)
    capture.feedback_at = lambda t: recorded_feedback(server, cal, t)
    t = time.monotonic_ns() - 100_000_000
    for s in ("left", "right"):
        server.supervisor.observe(s, positions(s), [], t - 15_000_000)
        server.supervisor.observe(s, positions(s), [], t + 15_000_000)
    image = np.zeros((720, 1280, 3), np.uint8)
    depth = np.zeros((480, 848), np.uint16)
    feeds = {
        k: SimpleNamespace(
            error=None, get=lambda k=k: (depth if k == "depth" else image, t / 1e9)
        )
        for k in ("left", "right", "rgb", "depth")
    }
    capture.collect(feeds)
    twin = TableTwin(SimpleNamespace(debug_path=path, recording=None), FACTORY)
    row = twin.snapshot("frame", str(t))
    assert set(row["arms"]) == {"left", "right"} and not row["sync"]["missing_arms"]
    for s in row["arms"]:
        assert row["arms"][s]["rgb_skew_ms"] == 15
        assert row["cameras"][s]["skew_ms"] == 15
    from scripts.session_scan import CHECKPOINT, save_result
    from scripts.validate_tcp import evaluate

    save_result(path, read_json(path / "latest.json"), image, [], 2, CHECKPOINT)
    # A newer preview result is not necessarily a saved camera bundle.
    server.debug_path = path
    server.recording = capture
    server.feeds = feeds
    server.pickup_check = PickupCheck(POSE, FACTORY)
    server.twin_profiles = [("left", cal.paths["left_motion"])]
    with pytest.raises(ValueError, match="in replay"):
        TableTwin(server, FACTORY)
    server.twin_profiles = []
    server.live_yolo = SimpleNamespace(
        server=SimpleNamespace(recorded=True, latest=dict(stamp=t + 1))
    )
    live = TableTwin(server, FACTORY)
    observed = live.snapshot()
    assert observed["stamp_ns"] == t and observed["weights"] == CHECKPOINT
    assert observed["confirmed"] is None
    atomic(
        path / "turn.json",
        dict(
            session=capture.id,
            calibration=capture.survey.version,
            timeline=[dict(observation=str(t), state=None, event="review")],
            records=[],
        ),
    )
    assert live.snapshot()["confirmed"]["event"] == "review"
    atomic(path / "finished.json", {})
    b = read_json(path / "frames" / str(t) / "bundle.json")
    xyz = row["arms"]["left"]["tcp_mm"]
    labels = dict(
        session=capture.id,
        version=cal.version,
        observations=[
            dict(
                bundle=str(t),
                arm="left",
                rgb_sha256=b["rgb_sha256"],
                reviewer="synthetic",
                stationary=True,
                method="external_survey",
                instrument="fixture",
                reference="fixture",
                rotation=row["arms"]["left"]["rotation"],
                stamp_ns=t,
                table_mm=[xyz[0] + 3, xyz[1] + 4, xyz[2]],
            )
        ],
    )
    atomic(tmp_path / "labels.json", labels)
    report = evaluate(path, FACTORY, tmp_path / "labels.json")
    atomic(tmp_path / "report.json", report)
    review = TableTwin(
        SimpleNamespace(
            debug_path=path, recording=None, tcp_report=tmp_path / "report.json"
        ),
        FACTORY,
    )
    observed = review.snapshot("frame", str(t))["arms"]["left"]
    assert observed["tcp_validation"]["distance_mm"] == pytest.approx(5)
    assert observed["tcp_validation"]["orientation_deg"] == pytest.approx(0, abs=1e-5)
    assert report["summary"]["left"]["external_survey"][
        "signed_bias_mm"
    ] == pytest.approx([3, 4, 0])
    assert (
        observed["independently_observed_tcp_mm"]
        == labels["observations"][0]["table_mm"]
    )
    (path / "frames" / str(t) / "feedback.json").write_text("{}")
    twin.cache = None
    with pytest.raises(ValueError, match="hash"):
        twin.snapshot("frame", str(t))


def test_tcp_uses_independent_native_geometry(check):
    from scripts.validate_tcp import measured_tip, residual

    depth = np.full((480, 848), 600, np.uint16)
    xyz = (
        np.array([0, 0, 600 * check.scale]) @ check.R.T + check.t - check.s.t
    ) @ check.s.R
    uv = check.s.project([xyz])[0]
    point, info = measured_tip(check, depth, uv)
    assert info["depth_samples"] >= 10 and np.linalg.norm(point - xyz) < 0.1
    p = {"tcp_mm": point + [3, 4, 0], "rotation": np.eye(3)}
    row = residual(p, point, [[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    assert row["distance_mm"] == pytest.approx(5) and row[
        "orientation_deg"
    ] == pytest.approx(90)
    depth[:, ::2] += 12
    with pytest.raises(ValueError, match="edge"):
        measured_tip(check, depth, uv)
    with pytest.raises(ValueError, match="rotation"):
        residual(p, point, np.diag([-1, 1, 1]))


def test_recorded_change_with_inconsistent_flower_is_review_only():
    path = ROOT / "outputs/integration/combined_1713"
    frames = sorted((path / "detections").glob("*.json"))
    if len(frames) < 1423 or frames[1419].stem != "803607313121213":
        pytest.skip("Requires the December public tile transition")
    twin = TableTwin(SimpleNamespace(debug_path=path, recording=None), FACTORY)
    for f in frames[1410:1423]:
        row = twin.snapshot("frame", f.stem)
        assert (
            not row["proposal"] and not row["confirmed"] and not row["motion_allowed"]
        )
    changes = [r["changes"][0] for r in row["recent_reviews"]]
    assert [(c["slot"], c["change"]) for c in changes] == [
        ("DR08", "cleared"),
        ("DL06", "occupied"),
    ]
    assert changes[-1]["faces"] == [["1f"], ["6f"], ["6f"]]


def test_existing_recorded_tile_has_a_row_but_is_not_a_new_turn():
    path = ROOT / "outputs/integration/combined_1713"
    frames = ["803363339238096", "803363536293142", "803363738254851"]
    if not (path / "detections" / (frames[-1] + ".json")).exists():
        pytest.skip("Requires the recorded DR08 sample")
    twin = TableTwin(SimpleNamespace(debug_path=path, recording=None), FACTORY)
    for i, k in enumerate(frames):
        s = twin.snapshot("frame", k)
        if i < 2:
            assert not s["discard_board"]
        assert not s["proposal"] and not s["confirmed"]
    (entry,) = s["discard_board"]
    assert (entry["seat"], entry["slot"], entry["face"]) == (1, "DR08", "4p")
    assert entry["confidence"] == pytest.approx(0.85491353)
