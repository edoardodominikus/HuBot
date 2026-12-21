"""Private frame exchange, optionally tagging recorded RGBD bundles. No motor access."""

import argparse
import base64
import json
import socket
import socketserver
import struct
import tempfile
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from scripts.commission_table import Survey, digest
from scripts.connected_wall import stacks
from scripts.physical_session import read_json
from scripts.session_scan import CHECKPOINT, WEIGHTS, analyze, save_result

SHAPE = (720, 1280, 3)
LINE_LIMIT = 8_000_000    # a result row with a MoGe-2 depth map (1280 x 720 float16, compressed) is about 2.5 MB
HEADER = struct.Struct("!QI")


class RecordedFrames:
    """Use the same worker for preview and fully synchronized review evidence.

    Never attach a nearby unsynchronized preview frame to a recording. Retain
    the actual source while the worker handles it, and recompute geometry
    from its numeric boxes and the recorder's local calibration.
    """

    def __init__(self, recording):
        self.recording = recording
        self.pending = None
        self.last = 0

    def next(self):
        rec = self.recording
        meta = read_json(rec.path / "latest.json")
        if not meta or (rec.path / "finished.json").exists():
            return None
        stamp = meta["arrival_monotonic_ns"]["rgb"]
        if stamp <= self.last or not 0 <= time.monotonic_ns() - stamp < 1_000_000_000:
            return None
        if (
            meta["bundle"] != str(stamp)
            or meta["source"] != "live"
            or meta["session"] != rec.id
            or meta["calibration"] != rec.survey.version
            or meta["skew_ms"] > 80
        ):
            raise ValueError("Recording is not a matched live bundle")
        path = rec.path / "frames" / str(stamp) / "rgb.png"
        if digest(path) != meta["rgb_sha256"]:
            raise ValueError("Recorded RGB hash mismatch")
        frame = cv2.imread(str(path))
        if frame is None or frame.shape != SHAPE:
            raise ValueError("Invalid recorded RGB")
        self.pending = meta, frame
        self.last = stamp
        return stamp, frame

    def accept(self, result):
        if not self.pending:
            return
        meta, frame = self.pending
        self.pending = None
        if (
            str(result["stamp"]) != meta["bundle"]
            or result.get("pose_sha256") != meta["calibration"]
            or result.get("weights") != CHECKPOINT
        ):
            raise ValueError(
                "Live worker frame, pose or weights disagree with recording"
            )
        boxes = [
            {field: b[field] for field in ("box", "tile", "confidence")}
            for b in result["boxes"]
        ]
        save_result(
            self.recording.path, meta, frame, boxes, result["inference_ms"], CHECKPOINT
        )


class Exchange(socketserver.StreamRequestHandler):
    timeout = 3

    def handle(self):
        line = self.rfile.readline(LINE_LIMIT)
        if not line.endswith(b"\n"):
            return
        hub = self.server
        overhead = getattr(hub, "overhead", None)
        if hub.error:
            self.wfile.write(HEADER.pack(0, 0))
            return
        if hub.recorded and hub.recorded.pending and line == b"\n":
            # A worker restarted before returning its pending result. No
            # detection will be published for that observation.
            hub.recorded.pending = None
        if line != b"\n":
            result = json.loads(line)
            perception = result.pop("perception", None)
            hub.perception_status = result.pop("perception_status", None)
            if perception and overhead is not None:
                overhead.received(perception)
            if result["stamp"] == hub.sent and hub.sent:
                if hub.recorded:
                    try:
                        hub.recorded.accept(result)
                    except (ValueError, KeyError, TypeError, OSError) as exc:
                        hub.error = str(exc)
                        self.wfile.write(HEADER.pack(0, 0))
                        return
                if not hub.latest or result["stamp"] > hub.latest["stamp"]:
                    hub.latest = result
                    if hasattr(overhead, "detected"):
                        overhead.detected(result)
                    if getattr(hub, "first_row", None) is None:
                        hub.first_row = time.monotonic()     # the page counts down the model loading from here
        if hub.recorded:
            try:
                recorded = hub.recorded.next()
            except (ValueError, KeyError, TypeError, OSError) as exc:
                hub.error = str(exc)
                self.wfile.write(HEADER.pack(0, 0))
                return
            if recorded:
                stamp, frame = recorded
                self.wfile.write(HEADER.pack(stamp, frame.nbytes))
                self.wfile.write(frame.tobytes())
                hub.sent = stamp
                return
        frame, t = hub.feed.get()
        stamp = round(t * 1e9)
        if (
            frame is None
            or hub.feed.error
            or frame.shape != SHAPE
            or frame.dtype != np.uint8
            or not 0 <= time.monotonic() - t < 0.5
            or stamp == hub.sent
        ):
            self.wfile.write(HEADER.pack(0, 0))
            return
        self.wfile.write(HEADER.pack(stamp, frame.nbytes))
        self.wfile.write(frame.tobytes())
        hub.sent = stamp
        if overhead is not None:
            overhead.sent(stamp, frame, t)


class LiveView:
    def __init__(self, feed, recording=None):
        self.folder = tempfile.TemporaryDirectory(prefix="hubot-live-", dir="/tmp")
        self.path = Path(self.folder.name) / "rgb.sock"
        self.server = socketserver.UnixStreamServer(str(self.path), Exchange)
        self.server.feed = feed
        self.server.sent = 0
        self.server.latest = None
        self.server.error = None
        self.server.recorded = RecordedFrames(recording) if recording else None
        self.server.overhead = None          # scripts/overhead_perception.Overhead, attached by the dashboard
        self.server.perception_status = None
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def read(self):
        if self.server.error:
            return dict(error=self.server.error)
        row = self.server.latest
        if not row:
            return dict(error="Waiting for queued live YOLO")
        age = (time.monotonic_ns() - row["stamp"]) / 1e6
        if not 0 <= age < 1000:
            return dict(
                error="YOLO stopped or stale. Check the detector job and RGB feed."
            )
        return dict(row, age_ms=round(age))

    def close(self):
        self.path.unlink(
            missing_ok=True
        )  # Stop accepting new requests before shutdown.
        self.server.shutdown()
        self.thread.join()
        self.server.server_close()
        self.folder.cleanup()


def exchange(path, packet):
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
        sock.settimeout(4)
        sock.connect(str(path))
        sock.sendall(packet)
        with sock.makefile("rb") as stream:
            stamp, size = HEADER.unpack(stream.read(HEADER.size))
            if not size:
                return None, None
            if size != np.prod(SHAPE):
                raise ValueError("Invalid camera frame")
            return stamp, np.frombuffer(stream.read(size), np.uint8).reshape(SHAPE)


def wall_projection(survey):
    """Reference pixels for upper and lower tile surfaces, never observed occupancy."""
    points = [(y - 275, 275 - x, z) for _, x, y, _, _ in stacks() for z in (28, 14)]
    return survey.project(points).round().astype(int).reshape(-1, 2, 2).tolist()


def run(path, pose, seconds, perception=True):
    from xlerobot_mahjong.yolo import YoloPerception

    survey = Survey(pose)
    wall_uv = wall_projection(survey)
    if digest(WEIGHTS) != CHECKPOINT:
        raise ValueError("Unexpected checkpoint")
    model = YoloPerception(WEIGHTS, confidence=0.25, image_size=1280, agnostic_nms=True)
    extra = None
    if perception:   # MoGe-2 depth and SAM 3 outlines in a background thread (scripts/live_perception.py)
        from scripts.live_perception import Perception
        extra = Perception(survey)
        extra.start()
    packet = b"\n"
    count = 0
    start = last = time.monotonic()
    print(
        f"Live session ends at {time.ctime(time.time() + seconds)} or when preview closes",
        flush=True,
    )
    for i in range(seconds):
        print(f"progress {i + 1}/{seconds}", flush=True)
        while time.monotonic() < start + i + 1:
            try:
                stamp, frame = exchange(path, packet)
            except (ConnectionResetError, BrokenPipeError, struct.error):
                if not count or Path(path).exists():
                    raise
                print("Preview socket closed during frame exchange", flush=True)
                return
            except (FileNotFoundError, ConnectionRefusedError):
                if not count:
                    raise
                print("Preview closed", flush=True)
                return
            packet = b"\n"
            if frame is None:
                if time.monotonic() - last > 15:
                    raise RuntimeError("No fresh RGB for 15 seconds")
                time.sleep(0.01)
                continue
            last = time.monotonic()
            if extra is not None:
                extra.offer(stamp, frame)
            output = model.observe(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            ms = round(1000 * (time.monotonic() - last), 2)
            boxes = [
                dict(tile=b.tile_type, box=b.box, confidence=b.confidence)
                for b in output
            ]
            row = analyze(survey, boxes)
            image = frame.copy()
            for b in boxes:
                x, y, u, v = map(round, b["box"])
                cv2.rectangle(image, (x, y), (u, v), (40, 235, 240), 2)
                cv2.putText(
                    image,
                    f"{b['tile']} {b['confidence']:.2f}",
                    (x, max(16, y - 3)),
                    0,
                    0.48,
                    (10, 245, 220),
                    2,
                )
            ok, jpeg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 87])
            if not ok:
                raise RuntimeError("JPEG failed")
            count += 1
            row.update(
                stamp=stamp,
                weights=CHECKPOINT,
                pose_sha256=survey.version,
                seconds_left=max(0, round(start + seconds - time.monotonic())),
                wall_uv=wall_uv,
                count=count,
                inference_ms=ms,
                jpeg=base64.b64encode(jpeg).decode("ascii"),
            )
            if extra is not None:
                row["perception_status"] = dict(extra.status)
                done = extra.take()
                if done is not None:
                    row["perception"] = done
            packet = json.dumps(row, allow_nan=False).encode() + b"\n"
        if i % 10 == 0:
            print(f"Processed {count} fresh frames", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("socket_path", type=Path)
    p.add_argument("pose", type=Path)
    p.add_argument("--seconds", type=int, default=900)
    p.add_argument("--no-perception", action="store_true", help="YOLO only: skip MoGe-2 depth and SAM 3 outlines")
    args = p.parse_args()
    if not 1 <= args.seconds <= 14400:
        p.error("Use 1 to 14400 seconds")
    run(args.socket_path, args.pose, args.seconds, perception=not args.no_perception)
