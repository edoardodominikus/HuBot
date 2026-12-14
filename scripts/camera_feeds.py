"""Background readers for the overhead D435i RGB stream and the wrist camera."""

import sys
import threading
import time
from collections import deque
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from d435i_preview import capture, find_d435i_stream, read_frame  # noqa: E402
from wrist_intrinsics import SIZE as WRIST_SIZE  # noqa: E402
from wrist_intrinsics import find_wrist_camera, wrist_stream  # noqa: E402

OVERHEAD_SIZE = (1280, 720)


class Feed:
    """Keeps the latest frame from one camera; .get() returns (frame, monotonic time)."""

    def __init__(
        self, name, opener, shape, dtype="uint8", *, debug_key=None, after=None
    ):
        self.dtype = dtype
        self.name, self.opener, self.shape = name, opener, shape
        self.frame, self.t, self.error = None, 0.0, None
        self.lock = threading.Lock()
        self.running = True
        self.debug_key = debug_key
        self.after = after
        self.ready = threading.Event()
        self.closed = threading.Event()
        self.attempt = 0
        self.frames = 0
        self.history = deque(maxlen=3)
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        if self.after is not None:
            while self.running and not self.after.wait(0.1):
                pass
        while self.running:
            self.attempt += 1
            if self.debug_key:
                print(f"Opening {self.debug_key} (attempt {self.attempt})", flush=True)
            try:
                with self.opener() as stream:
                    first = True
                    while self.running:
                        f = np.ascontiguousarray(
                            read_frame(stream, self.shape, self.dtype, self.name)
                        )
                        with self.lock:
                            self.frames += 1
                            self.frame, self.t, self.error = f, time.monotonic(), None
                            self.history.append((f, self.t))
                        if first:
                            if self.debug_key:
                                print(f"{self.debug_key} receiving frames", flush=True)
                            self.ready.set()
                            first = False
            except Exception as exc:
                with self.lock:
                    self.frame = None
                    self.history.clear()
                    self.error = f"{type(exc).__name__}: {exc}"
                if not self.debug_key or not self.running:
                    return
                print(f"{self.debug_key} {self.error}. Retrying.", flush=True)
                # Allow other diagnostics after a second unsuccessful startup.
                if self.attempt >= 2:
                    self.ready.set()
                self.closed.wait(min(5, self.attempt))

    def recent(self):
        with self.lock:
            return tuple(self.history)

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
        self.closed.set()


def overhead_feed(*, fps=30, **options):
    return Feed(
        "overhead",
        lambda: capture(
            find_d435i_stream("RGB"), OVERHEAD_SIZE, "yuyv422", "bgr24", fps=fps
        ),
        (OVERHEAD_SIZE[1], OVERHEAD_SIZE[0], 3),
        **options,
    )


def wrist_feed(device=None, *, fps=30, **options):
    return Feed(
        "wrist",
        lambda: (
            wrist_stream(device or find_wrist_camera())
            if fps == 30
            else capture(
                device or find_wrist_camera(), WRIST_SIZE, "mjpeg", "bgr24", fps=fps
            )
        ),
        (WRIST_SIZE[1], WRIST_SIZE[0], 3),
        **options,
    )
