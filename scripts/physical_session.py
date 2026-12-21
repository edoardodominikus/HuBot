"""Camera bundles and evidence for read only physical integration. No motor transport."""

import json
import os
import threading
import time
import uuid
from itertools import product
from pathlib import Path

import cv2

from scripts.commission_table import ROOT, Survey, digest

CHANNELS = ("rgb", "depth", "left", "right")


def atomic(path, value):
    temp = path.with_name(f".{uuid.uuid4().hex}.tmp")
    temp.write_text(json.dumps(value, allow_nan=False))
    os.replace(temp, path)


def log(path, **event):
    row = dict(time_ns=time.time_ns(), monotonic_ns=time.monotonic_ns(), **event)
    with path.open("a") as f:
        f.write(json.dumps(row, allow_nan=False) + "\n")
    return row


def camera_setup():
    """Allow temporary USB port changes without modifying the calibrated setup."""
    setup = json.loads((ROOT / "configs/stand_setup.json").read_text())
    for side in ("left", "right"):
        path = os.getenv(f"HUBOT_{side.upper()}_WRIST_CAMERA")
        if path:
            setup[side + "_wrist_camera"] = path
    return setup


def devices():
    from scripts.d435i_preview import find_d435i_stream

    setup = camera_setup()
    result = {}
    for key in CHANNELS:
        try:
            path = (
                setup[key + "_wrist_camera"]
                if key in ("left", "right")
                else find_d435i_stream("Depth" if key == "depth" else "RGB")
            )
            result[key] = dict(
                configured=path,
                node=str(Path(path).resolve()) if Path(path).exists() else None,
            )
        except RuntimeError as e:
            result[key] = dict(error=str(e), node=None)
    for key, value in result.items():
        if value.get("node"):
            n = Path(value["node"]).name
            source = Path("/sys/class/video4linux") / n / "name"
            if source.exists():
                value["model"] = source.read_text().strip()
            link = (source.parent / "device").resolve()
            for parent in link.parents:
                try:
                    value["usb_speed_mbps"] = (parent / "speed").read_text().strip()
                except OSError:
                    continue
                value["usb_port"] = parent.name
                break
    return result


def synchronized(feeds, keys, previous):
    """Newest complete bundle within the skew budget. Never reuse an accepted frame."""
    options = []
    for key in keys:
        feed = feeds[key]
        frames = feed.recent() if hasattr(feed, "recent") else [feed.get()]
        now = time.monotonic()
        options.append([(im, t) for im, t in frames if im is not None
                        and previous.get(key, 0) < t and 0 <= now - t <= 1.0])
    def rank(group):
        stamps = [t for _, t in group]
        skew = max(stamps) - min(stamps)
        return (skew > .080, -min(stamps), skew)
    chosen = min(product(*options), key=rank, default=())
    return dict(zip(keys, chosen))


class Session:
    """Samples the latest decoded frames. Depth remains native 16 bit, never aligned by resizing."""

    def __init__(self, path, pose, source="live", device_map=None, keep_s=None):
        """keep_s: drop frames older than this, except the ones the confirmed game refers to (about 30 MB each second)."""
        self.path = Path(path)
        self.survey = Survey(pose)
        self.path.mkdir(parents=True, exist_ok=False)
        (self.path / "frames").mkdir()
        self.id = uuid.uuid4().hex
        self.source = source
        (self.path / "pose.json").write_bytes(Path(pose).read_bytes())
        self.meta = dict(
            id=self.id,
            source=source,
            devices=device_map if device_map is not None else devices(),
            calibration=self.survey.version,
            verified=False,
            command_transport=False,
            created_ns=time.time_ns(),
        )
        atomic(self.path / "session.json", self.meta)
        self.stop = threading.Event()
        self.last = {}
        self.status = {"state": "starting"}
        self.worker = None
        self.accepted = 0
        self.rejected = 0
        self.twin_calibration = None
        self.feedback_at = None
        self.keep_s = keep_s
        self.pruned = 0
        self.prune_at = 0

    def bind_calibration(self, calibration):
        """Attach to a new recording only, before starting the collector."""
        if self.worker or self.accepted or calibration.hash("pose") != self.survey.version:
            raise ValueError("Calibration must match the new recording")
        self.twin_calibration = calibration
        self.meta["twin_version"] = calibration.version
        atomic(self.path / "twin_calibration.json", calibration.info)
        atomic(self.path / "session.json", self.meta)

    def collect(self, feeds):
        if self.twin_calibration:
            self.twin_calibration.verify()
        samples = synchronized(feeds, CHANNELS, self.last)
        issues = {}
        for key in CHANNELS:
            f = feeds[key]
            image, t = samples.get(key, (None, 0))
            if (
                f.error
                or image is None
                or time.monotonic() - t > 1
                or t <= self.last.get(key, 0)
            ):
                issues[key] = f.error or "missing, stale or repeated frame"
            else:
                samples[key] = (image, t)
        if issues:
            self.rejected += 1
            self.status = dict(state="blocked", issues=issues)
            return
        times = {k: round(t * 1e9) for k, (_, t) in samples.items()}
        skew = (max(times.values()) - min(times.values())) / 1e6
        if skew > 80:
            self.rejected += 1
            self.status = dict(state="unsynchronized", skew_ms=skew)
            return
        key = str(times["rgb"])
        feedback = self.feedback_at(times["rgb"]) if self.feedback_at else {}
        folder = self.path / "frames" / key
        folder.mkdir()
        for k, (image, t) in samples.items():
            if not cv2.imwrite(
                str(folder / (k + ".png")), image, [cv2.IMWRITE_PNG_COMPRESSION, 1]
            ):
                raise OSError(k + " frame write failed")
            self.last[k] = t
        hashes = {k: digest(folder / (k + ".png")) for k in CHANNELS}
        meta = dict(
            bundle=key,
            session=self.id,
            source=self.source,
            calibration=self.survey.version,
            arrival_monotonic_ns=times,
            skew_ms=skew,
            rgb_sha256=hashes["rgb"],
            image_sha256=hashes,
            saved_ns=time.time_ns(),
        )
        if self.twin_calibration:
            meta["twin_version"] = self.twin_calibration.version
            if feedback:
                atomic(folder / "feedback.json", dict(
                    bundle=key, session=self.id, version=self.twin_calibration.version,
                    rgb_sha256=hashes["rgb"], arms=feedback,
                ))
                meta["feedback_sha256"] = digest(folder / "feedback.json")
        atomic(folder / "bundle.json", meta)
        atomic(self.path / "latest.json", meta)
        log(self.path / "events.jsonl", event="observation", **meta)
        self.accepted += 1
        self.status = dict(
            state="recording",
            accepted=self.accepted,
            rejected=self.rejected,
            bundle=key,
            skew_ms=skew,
        )

    def prune(self, now_ns=None):
        """Delete this recording's own old frames and detections. Evidence named in turn.json always stays."""
        from scripts.turn_flow import referenced

        edge = (time.monotonic_ns() if now_ns is None else now_ns) - round(self.keep_s * 1e9)
        old = [p for p in (self.path / "frames").iterdir() if p.name.isdecimal() and int(p.name) < edge]
        keep = referenced(self.path)
        for folder in old:
            if folder.name in keep or folder.is_symlink():
                continue
            # The detection goes first, so nothing offers a frame that is already gone.
            (self.path / "detections" / (folder.name + ".json")).unlink(missing_ok=True)
            (self.path / "detections" / (folder.name + ".jpg")).unlink(missing_ok=True)
            for f in folder.iterdir():
                f.unlink()
            folder.rmdir()
            self.pruned += 1

    def start(self, feeds, seconds):
        def loop():
            try:
                deadline = time.monotonic() + seconds
                while not self.stop.is_set() and time.monotonic() < deadline:
                    start = time.monotonic()
                    self.collect(feeds)
                    if self.keep_s and start >= self.prune_at:
                        self.prune_at = start + 5
                        self.prune()
                    self.stop.wait(max(0, 0.2 - (time.monotonic() - start)))
                self.status = dict(state="stopped", last=self.status)
            except Exception as e:
                self.status = dict(state="error", error=str(e))
            finally:
                self.status.update(accepted=self.accepted, rejected=self.rejected)
                atomic(self.path / "finished.json", self.status)

        self.worker = threading.Thread(target=loop, daemon=True)
        self.worker.start()

    def close(self):
        self.stop.set()
        if self.worker:
            self.worker.join()


def read_json(path, default=None):
    return json.loads(path.read_text()) if path.exists() else default


def dashboard(path, bundle=None):
    meta = read_json(path / "session.json")
    if bundle and (not bundle.isdecimal() or len(bundle) > 25):
        raise ValueError("Bad bundle id")
    result = read_json(
        path / "detections" / (bundle + ".json")
        if bundle
        else path / "latest_detection.json"
    )
    available = sorted(
        p.stem for p in (path / "detections").glob("*.json") if p.stem.isdecimal()
    )
    scanned = available
    observation = (
        read_json(path / "frames" / bundle / "bundle.json")
        if bundle
        else read_json(path / "latest.json")
    )
    if meta["source"] == "live":
        available = sorted(
            (
                p.parent.name
                for p in (path / "frames").glob("*/bundle.json")
                if p.parent.name.isdecimal()
            ),
            key=int,
        )
        if observation and (
            observation["session"] != meta["id"]
            or observation["calibration"] != meta["calibration"]
        ):
            raise ValueError("Wrong observation")
    if result:
        if (
            result["session"] != meta["id"]
            or result["calibration"] != meta["calibration"]
        ):
            raise ValueError("Calibration or session mismatch")
        result["age_s"] = round((time.time_ns() - result["saved_ns"]) / 1e9, 2)
    turn = read_json(path / "turn.json")
    candidate = read_json(path / "discard_candidate.json")
    if (
        candidate
        and turn
        and turn.get("state")
        and candidate["session"] == meta["id"]
        and candidate["calibration"] == meta["calibration"]
        and turn["state"]["sequence"] == candidate["sequence"]
    ):
        turn["state"]["unconfirmed_discard"] = candidate
    feedback = read_json(path / "feedback.json")
    if turn and feedback:
        turn["coordinator"]["recorded_feedback"] = feedback
    timeline = [
        {
            k: v
            for k, v in row.items()
            if k in ("event", "observation", "stamp", "command", "evidence")
        }
        for row in (turn or {}).get("timeline", [])
    ]
    return dict(
        available=available,
        scanned=scanned,
        session=meta,
        detection=result,
        turn=turn,
        timeline=timeline,
        observation=observation,
        finished=read_json(path / "finished.json"),
    )
