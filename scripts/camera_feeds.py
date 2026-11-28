"""Background readers for the overhead D435i RGB stream and the wrist camera."""

import sys
import threading
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from d435i_preview import capture, find_d435i_stream, read_frame  # noqa: E402
from wrist_intrinsics import SIZE as WRIST_SIZE  # noqa: E402
from wrist_intrinsics import find_wrist_camera, wrist_stream  # noqa: E402

OVERHEAD_SIZE = (1280, 720)


class Feed:
    """Keeps the latest frame from one camera; .get() returns (frame, monotonic time)."""

    def __init__(self, name, opener, shape):
        self.name, self.opener, self.shape = name, opener, shape
        self.frame, self.t, self.error = None, 0.0, None
        self.lock = threading.Lock()
        self.running = True
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        try:
            with self.opener() as stream:
                while self.running:
                    f = np.ascontiguousarray(read_frame(stream, self.shape, "uint8", self.name))
                    with self.lock:
                        self.frame, self.t = f, time.monotonic()
        except Exception as exc:  # shown in the window instead of crashing the app
            self.error = f"{type(exc).__name__}: {exc}"

    def get(self):
        with self.lock:
            return (None if self.frame is None else self.frame.copy()), self.t

    def wait_newer(self, after, timeout=5.0):
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            f, t = self.get()
            if f is not None and t > after:
                return f
            time.sleep(0.02)
        raise TimeoutError(f"{self.name} camera: no new frame (error: {self.error})")

    def stop(self):
        self.running = False


def overhead_feed():
    return Feed("overhead", lambda: capture(find_d435i_stream("RGB"), OVERHEAD_SIZE, "yuyv422", "bgr24"),
                (OVERHEAD_SIZE[1], OVERHEAD_SIZE[0], 3))


def wrist_feed(device=None):
    return Feed("wrist", lambda: wrist_stream(device or find_wrist_camera()), (WRIST_SIZE[1], WRIST_SIZE[0], 3))
