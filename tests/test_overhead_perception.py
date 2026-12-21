"""Fused depth second opinion for planning, its frame pairing, socket transport and the dashboard route."""
import copy
import json
import threading
import time
import urllib.request
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import layout_target, stack_height
from scripts import overhead_perception as op
from scripts.live_perception import outlines, pack_depth, unpack_depth
from scripts.live_yolo import SHAPE, LiveView, exchange


def row(k, n):
    return dict(height=n, confidence=.9, offset_mm=(0, 0), top_layer={None: None, 0: None, 1: "lower", 2: "upper"}[n],
                reason=f"{k} " + ("unsure: mixed" if n is None else "ok"), depth_mm=1.0)


def test_second_opinion_rules_and_no_mutation():
    rows = {k: row(k, n) for k, n in dict(W01=2, W02=None, W03=1, W04=None, W05=0, W06=1, W07=None, W08=2).items()}
    before = copy.deepcopy(rows)
    fused = dict(W01=(2, "depth 27 mm", 27.), W02=(1, "depth 13 mm", 13.), W03=(2, "depth 27 mm", 27.),
                 W04=(None, "mixed", None), W05=(None, "mixed", None), W06=(None, "mixed", None),
                 W07=(None, "mixed", None), W08=(2, "depth 27 mm", 27.))
    tile = dict(iou=.9, top_mm=14., offset_mm=[0, 0], yaw_deg=0)
    out = op.second_opinion(rows, fused, 2.0, dict(W01=(2, tile), W06=(0, None), W07=(1, tile), W08=(None, None)))
    assert rows == before                                   # stack_height caches these rows
    assert out["W01"]["height"] == 2 and "fused depth + D435i + SAM 3" in out["W01"]["reason"]
    assert (out["W02"]["height"], out["W02"]["top_layer"]) == (1, "lower")
    assert out["W03"]["height"] is None and out["W03"]["conflict"]
    assert out["W04"]["height"] is None and not out["W04"]["conflict"] and out["W05"]["height"] == 0
    assert out["W06"]["conflict"]                           # run 20261216-162501: D435i read a tile on empty W06
    assert out["W07"]["height"] == 1 and "SAM 3" in out["W07"]["reason"]
    assert out["W08"]["height"] == 2


def test_a_tile_sam_misses_does_not_outvote_two_agreeing_depths():
    rows, fused = dict(W05=row("W05", 2)), dict(W05=(2, "depth 27 mm", 27.))
    assert op.second_opinion(rows, fused, 1, dict(W05=(0, None)))["W05"]["height"] == 2
    tile = dict(iou=.9, top_mm=14., offset_mm=[0, 0], yaw_deg=0)
    assert op.second_opinion(rows, fused, 1, dict(W05=(1, tile)))["W05"]["conflict"]      # but a seen single tile does


def test_conflict_refuses_and_never_falls_back_to_the_old_depth_check(monkeypatch):
    monkeypatch.setattr(layout_target, "depth_height", lambda *a: 14.0)      # the old check would accept
    unsure = dict(row("W06", None))
    assert layout_target.slot_interlock(None, 1, "W06", "lower", unsure)[0] == ""
    assert "Not picked" in layout_target.slot_interlock(None, 1, "W06", "lower", dict(unsure, conflict=True))[0]


class Camera:
    """Overhead camera close to the real one: registration stand-in for the tile fit."""
    K = np.array([[907., 0, 640], [0, 907., 360], [0, 0, 1]])
    eye = np.array([-465., 84, 370])

    def __init__(self):
        z = np.array([60., -20, 0]) - self.eye
        z /= np.linalg.norm(z)
        x = np.cross(z, [0, 0, 1.])
        x /= np.linalg.norm(x)
        self.R = np.array([x, np.cross(z, x), z])
        self.tvec = -self.R @ self.eye

    def project(self, p):
        q = (np.atleast_2d(p) @ self.R.T + self.tvec) @ self.K.T
        return q[:, :2] / q[:, 2:]


@pytest.mark.parametrize("layers", [1, 2])
@pytest.mark.parametrize("shape", [0, 1, 3])
def test_tile_fit_finds_the_tile_whatever_sides_are_visible(layers, shape):
    import cv2

    from scripts import tile_fit
    reg, z = Camera(), 14.0 * layers
    pts = reg.project(tile_fit.shapes(30, -183, .08, z, reg.eye)[shape])
    poly = cv2.convexHull(pts.astype(np.float32)).reshape(-1, 2).round().astype(int).tolist()
    f = tile_fit.place(poly, reg, np.full((720, 1280), z, np.float32))
    assert f["layers"] == layers and np.hypot(*(np.array(f["xy"]) - [30, -183])) < 4
    f = tile_fit.place(poly, reg, np.full((720, 1280), 20.0, np.float32))
    assert f["layers"] is None and len(f["could_be"]) == 2
    assert tile_fit.place(poly, reg, np.full((720, 1280), 1.0, np.float32))["layers"] is None


def test_sam_counts_tell_empty_from_unknown():
    t = dict(slot="W01", layers=2, iou=.9, top_mm=27., offset_mm=[0, 0], yaw_deg=0, maybe=[])
    out = op.sam_counts([t, dict(slot=None, maybe=["W02", "W03"])], ["W01", "W02", "W04"])
    assert (out["W01"][0], out["W02"][0], out["W04"][0]) == (2, None, 0)


def overhead(age, counts):
    ov = op.Overhead(None, None)
    ov.latest = dict(counts=counts, time=time.monotonic() - age)
    return ov


def test_old_fused_answer_is_not_used():
    rows, counts = dict(W05=row("W05", None)), dict(W05=(2, "depth 27 mm", 27.))
    assert overhead(1, counts).second_opinion(rows)["W05"]["height"] == 2
    assert overhead(op.FRESH_S + 1, counts).second_opinion(rows) is rows


def test_planning_reads_the_second_opinion(monkeypatch):
    check = SimpleNamespace(R=1, s=SimpleNamespace(project=1))
    monkeypatch.setattr(stack_height, "for_check",
                        lambda c: SimpleNamespace(estimate=lambda i, d: dict(W05=row("W05", None))))
    image = np.zeros((2, 2, 3))
    assert layout_target.stack_state(check, image, None, "W05")["height"] is None
    op.attach(check, overhead(1, dict(W05=(2, "depth 27 mm", 27.))))
    try:
        assert layout_target.stack_state(check, image, None, "W05")["top_layer"] == "upper"
    finally:
        op.detach(check)
    assert op.active(check) is None


def test_depth_of_the_same_moment_is_paired():
    frames = [(np.full((2, 2), i), 10 + i / 10) for i in range(4)]
    ov = op.Overhead(None, SimpleNamespace(recent=lambda: frames))
    ov.sent(1, "rgb", 10.11)
    ov.sent(2, "rgb", 11.0)
    assert ov.ring[0][2][0, 0] == 1
    assert ov.ring[1][2] is None


def test_unknown_frame_is_reported_and_not_computed():
    ov = op.Overhead(None, None)
    ov.received(dict(stamp=5))
    assert "no longer remembered" in ov.error and not ov.busy


def test_compute_failure_is_shown_and_releases_the_worker(monkeypatch):
    ov = op.Overhead(None, None)
    monkeypatch.setattr(ov, "compute", lambda *a: 1 / 0)
    ov.sent(5, "rgb", 0)
    ov.received(dict(stamp=5))
    for _ in range(100):
        if not ov.busy:
            break
        time.sleep(.01)
    assert not ov.busy and ov.view()["state"] == "error" and "ZeroDivisionError" in ov.view()["error"]


def test_full_size_depth_map_travels_through_the_socket():
    image, t, got = np.zeros(SHAPE, np.uint8), time.monotonic(), []
    view = LiveView(SimpleNamespace(error=None, get=lambda: (image, t)))
    view.server.overhead = SimpleNamespace(sent=lambda *a: None, received=got.append)
    z = np.random.default_rng(0).uniform(.5, .9, (720, 1280)).astype(np.float16)     # worst case for compression
    try:
        stamp, _ = exchange(view.path, b"\n")
        exchange(view.path, json.dumps(dict(stamp=stamp, count=1, perception=dict(stamp=stamp, moge=pack_depth(z)))).encode() + b"\n")
        assert view.read()["count"] == 1 and "perception" not in view.read()
        assert np.array_equal(unpack_depth(got[0]["moge"]), z.astype(np.float32))
    finally:
        view.close()


def test_outlines_are_in_full_frame_pixels():
    m = np.zeros((1, 50, 100), bool)
    m[0, 10:30, 20:60] = True
    (r,) = outlines(m, [.8], (200, 300, 300, 350))
    assert np.min(r["poly"], 0).tolist() == [220, 310] and np.max(r["poly"], 0).tolist() == [259, 329]


@pytest.mark.parametrize("attached", [True, False])
def test_perception_route(attached):
    from scripts.play_table import CameraDebugHandler, GameServer
    server = GameServer.__new__(GameServer)
    from http.server import ThreadingHTTPServer
    ThreadingHTTPServer.__init__(server, ("127.0.0.1", 0), CameraDebugHandler)
    server.room, server.feeds = "/room/", {}
    if attached:
        server.overhead = op.Overhead(None, None)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        req = urllib.request.Request(f"http://127.0.0.1:{server.server_port}/room/perception")
        body = json.loads(urllib.request.urlopen(req, timeout=5).read())
        assert body["state"] == ("waiting" if attached else "off")
    finally:
        server.shutdown()
        ThreadingHTTPServer.server_close(server)
