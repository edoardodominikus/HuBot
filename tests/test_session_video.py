"""MP4 recording of the dashboard's cameras (scripts/session_video.py). Fake feeds, real ffmpeg, no cameras."""

import json
import shutil
import threading
import time

import cv2
import numpy as np
import pytest

from scripts import session_video as sv

pytestmark = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg is not installed")


class FakeFeed:
    """A camera giving a new frame every period seconds, or none after stop_at."""

    def __init__(self, frame, period=0.1, stop_at=None):
        self.frame, self.period, self.stop_at, self.t0 = frame, period, stop_at, time.monotonic()
        self.lock = threading.Lock()

    def get(self):
        now = time.monotonic()
        if self.stop_at is not None and now - self.t0 > self.stop_at:
            return self.frame.copy(), self.t0 + self.stop_at        # its last frame, getting old
        n = int((now - self.t0) / self.period)
        return self.frame.copy(), self.t0 + n * self.period


def frames_in(path):
    cap = cv2.VideoCapture(str(path))
    n, first = 0, None
    while True:
        ok, im = cap.read()
        if not ok:
            break
        first = im if first is None else first
        n += 1
    return n, first


def test_every_camera_becomes_an_mp4_with_its_frame_times(tmp_path):
    rgb = np.full((48, 64, 3), (0, 0, 200), np.uint8)
    depth = np.full((48, 64), 600, np.uint16)
    depth[:, :8] = 0                                          # no depth there: black
    feeds = dict(rgb=FakeFeed(rgb), depth=FakeFeed(depth), left=FakeFeed(rgb, 0.05), right=FakeFeed(rgb, stop_at=0.3))
    video = sv.SessionVideo(tmp_path / "video").start(feeds)
    time.sleep(2.0)
    video.close()
    st = video.status
    assert all(c["error"] is None for c in st["cameras"].values()), st
    for k in sv.CHANNELS:
        files = sorted((tmp_path / "video").glob(f"{k}_*.mp4"))
        assert len(files) == 1, (k, list((tmp_path / "video").iterdir()))
        n, first = frames_in(files[0])
        times = [json.loads(x) for x in (tmp_path / "video" / f"{k}_t.jsonl").read_text().splitlines()]
        assert 15 <= n <= 25 and n == len(times), (k, n, len(times))       # 10 a second, one time line each
        assert first.shape == (48, 64, 3)
    _, d = frames_in(next((tmp_path / "video").glob("depth_*.mp4")))
    assert d[:, :4].max() < 40 and d[:, 20:].mean() > 40              # missing depth black, the rest coloured
    _, r = frames_in(next((tmp_path / "video").glob("rgb_*.mp4")))
    assert r[..., 2].mean() > 150 and r[..., 0].mean() < 60           # BGR kept: red stays red
    right = [json.loads(x) for x in (tmp_path / "video" / "right_t.jsonl").read_text().splitlines()]
    assert right[0]["fresh"] and not right[-1]["fresh"]               # the stopped camera is marked, not hidden


def test_depth_colour_and_the_low_priority_command():
    d = np.array([[0, 300, 1000, 1700, 5000]], np.uint16)
    c = sv.depth_colour(d)
    assert c.shape == (1, 5, 3) and not c[0, 0].any() and c[0, 1].any() and (c[0, 3] == c[0, 4]).all()
    cmd = sv.ffmpeg_command("/x", "rgb", 1280, 720)
    assert cmd[:3] == ["nice", "-n", "19"] and "libx264" in cmd and "1280x720" in cmd
    assert "h264_nvenc" not in cmd                                     # the GPUs belong to the job queue


def test_a_full_drive_records_nothing(tmp_path, monkeypatch):
    monkeypatch.setattr(sv.SessionVideo, "free_gb", lambda self: 5.0)
    video = sv.SessionVideo(tmp_path / "video").start(dict(rgb=FakeFeed(np.zeros((8, 8, 3), np.uint8))))
    assert video.cameras == [] and "free" in video.stopped_why
    video.close()
