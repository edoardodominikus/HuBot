"""MP4 video of the dashboard's cameras for the whole session (2026-12-19, operator: "yes build the mp4 recording").

The recorded session (physical_session.Session) keeps PNG bundles about 5 times a second, and with --auto-turns only
the last 90 s plus the game's evidence. This records what the cameras saw all along, as H.264 video:

    video/rgb_000.mp4 ...     overhead D435i colour, 1280 x 720
    video/depth_000.mp4 ...   overhead depth in colour (TURBO, DEPTH_MM near to far, black where depth is missing)
    video/left_000.mp4 ...    left wrist camera
    video/right_000.mp4 ...   right wrist camera
    video/<camera>_t.jsonl    one line per video frame: frame number, the time it was written, the camera frame's
                              own time (time.monotonic, the clock of events.json and the arm logs), and fresh: False
                              when the camera had no new frame (the last one is repeated, or black after STALE_S)

Every camera gets a constant FPS, so video time is wall time. Files are cut every SEGMENT_S into fragmented MP4, so
a crash loses at most the few seconds being written. Encoding is ffmpeg's libx264 in its own process at the lowest
CPU and disk priority (nice 19, ionice idle): the arms' runs and the dashboard come first. The GPU encoder is not
used: the GPUs belong to the shared job queue. Recording stops by itself when the drive has less than MIN_FREE_GB.
Recording never touches an arm or a camera setting: it only copies frames the dashboard already decoded.
"""

import json
import os
import shutil
import subprocess
import threading
import time
from pathlib import Path

import cv2
import numpy as np

FPS = 10
SEGMENT_S = 600
CRF, PRESET = 27, "veryfast"
DEPTH_MM = (300.0, 1700.0)      # measured on the live table: 2 to 98 percent of depth 298 to 1640 mm
STALE_S = 1.0
MIN_FREE_GB = 20.0
CHANNELS = ("rgb", "depth", "left", "right")


def depth_colour(depth):
    """16 bit depth in mm to a BGR picture. Zero (no depth) stays black."""
    lo, hi = DEPTH_MM
    scaled = np.clip((depth.astype(np.float32) - lo) * (255.0 / (hi - lo)), 0, 255).astype(np.uint8)
    out = cv2.applyColorMap(scaled, cv2.COLORMAP_TURBO)
    out[depth == 0] = 0
    return out


def as_bgr(frame):
    if frame.dtype == np.uint16:
        return depth_colour(frame)
    if frame.ndim == 2:
        return cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    return frame


def ffmpeg_command(out, name, width, height):
    """Raw BGR frames on stdin, fragmented MP4 segments out."""
    low = ["nice", "-n", "19"] + (["ionice", "-c", "3"] if shutil.which("ionice") else [])
    return low + [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{width}x{height}", "-r", str(FPS), "-i", "pipe:0",
        "-an", "-c:v", "libx264", "-preset", PRESET, "-crf", str(CRF), "-pix_fmt", "yuv420p", "-threads", "2",
        "-g", str(FPS * 2),
        "-f", "segment", "-segment_time", str(SEGMENT_S), "-reset_timestamps", "1",
        "-segment_format", "mp4", "-segment_format_options", "movflags=frag_keyframe+empty_moov",
        str(Path(out) / f"{name}_%03d.mp4"),
    ]


class _Camera(threading.Thread):
    def __init__(self, video, name, feed):
        super().__init__(daemon=True, name=f"video-{name}")
        self.video, self.name, self.feed = video, name, feed
        self.frames = self.repeated = 0
        self.error = None
        self.proc = None

    def run(self):
        try:
            os.setpriority(os.PRIO_PROCESS, threading.get_native_id(), 19)
        except (OSError, AttributeError):
            pass
        try:
            self._run()
        except Exception as exc:      # noqa: BLE001  a recorder failure never stops the dashboard
            self.error = f"{type(exc).__name__}: {exc}"
        finally:
            self._close()

    def _run(self):
        v = self.video
        frame = None
        while frame is None and not v.stopping.is_set():       # the size comes from the camera's first frame
            frame, t = self.feed.get()
            if frame is None:
                v.stopping.wait(0.2)
        if frame is None:
            return
        last = as_bgr(frame)
        h, w = last.shape[:2]
        black = np.zeros_like(last)
        err = open(v.out / f"{self.name}_ffmpeg.log", "ab")
        self.proc = subprocess.Popen(ffmpeg_command(v.out, self.name, w, h), stdin=subprocess.PIPE, stderr=err)
        err.close()
        times = open(v.out / f"{self.name}_t.jsonl", "a", buffering=1)
        try:
            seen, tick = 0.0, time.monotonic()
            while not v.stopping.is_set():
                frame, t = self.feed.get()
                now = time.monotonic()
                fresh = frame is not None and t > seen and now - t <= STALE_S
                if fresh:
                    pic = as_bgr(frame)
                    if pic.shape[:2] != (h, w):
                        pic = cv2.resize(pic, (w, h))
                    last, seen = pic, t
                elif now - seen > STALE_S:
                    last = black
                if self.proc.poll() is not None:
                    raise RuntimeError(f"ffmpeg ended with code {self.proc.returncode}, see {self.name}_ffmpeg.log")
                self.proc.stdin.write(np.ascontiguousarray(last).tobytes())
                times.write(json.dumps(dict(i=self.frames, at=round(now, 4), src=round(seen, 4), fresh=bool(fresh))) + "\n")
                self.frames += 1
                self.repeated += not fresh
                tick += 1.0 / FPS
                wait = tick - time.monotonic()
                if wait < -1.0:          # far behind (a busy moment): skip ahead, the time file says what happened
                    tick = time.monotonic()
                elif wait > 0:
                    v.stopping.wait(wait)
        finally:
            times.close()

    def _close(self):
        p = self.proc
        if p is None:
            return
        try:
            p.stdin.close()
        except OSError:
            pass
        try:
            p.wait(timeout=20)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()


class SessionVideo:
    """Start with start(feeds), stop with close(). status for the page and the log."""

    def __init__(self, out):
        self.out = Path(out)
        self.out.mkdir(parents=True, exist_ok=True)
        self.stopping = threading.Event()
        self.cameras = []
        self.stopped_why = None
        self.guard = None

    def start(self, feeds):
        if not shutil.which("ffmpeg"):
            self.stopped_why = "ffmpeg is not installed"
            return self
        if self.free_gb() < MIN_FREE_GB:
            self.stopped_why = f"less than {MIN_FREE_GB:.0f} GB free on the drive"
            return self
        self.cameras = [_Camera(self, k, feeds[k]) for k in CHANNELS if k in feeds]
        for c in self.cameras:
            c.start()
        self.guard = threading.Thread(target=self._guard, daemon=True, name="video-guard")
        self.guard.start()
        return self

    def free_gb(self):
        return shutil.disk_usage(self.out).free / 1e9

    def _guard(self):
        while not self.stopping.wait(30):
            if self.free_gb() < MIN_FREE_GB:
                self.stopped_why = f"stopped: less than {MIN_FREE_GB:.0f} GB free on the drive"
                self.stopping.set()

    def close(self):
        self.stopping.set()
        for c in self.cameras:
            c.join(timeout=30)

    @property
    def status(self):
        size = sum(f.stat().st_size for f in self.out.glob("*.mp4")) / 1e9
        return dict(folder=str(self.out), recording=bool(self.cameras) and not self.stopping.is_set(),
                    why=self.stopped_why, gb=round(size, 2),
                    cameras={c.name: dict(frames=c.frames, repeated=c.repeated, error=c.error) for c in self.cameras})
