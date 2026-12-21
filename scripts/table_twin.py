"""GET only projection of existing dashboard evidence, with private scratch models and bounded assets."""

import hashlib
import json
import re
import secrets
import threading
import time
from collections import OrderedDict, deque

import cv2
import numpy as np

from scripts import stack_height
from scripts.commission_table import digest
from scripts.discard_layout import DISCARD_SEATS, SEATS
from scripts.overhead_perception import FRESH_S, Overhead
from scripts.physical_session import read_json, synchronized
from scripts.pickup_check import PickupCheck
from scripts.real_arm_model import ARM
from scripts.session_scan import CHECKPOINT
from scripts.supervised_turn import workflow
from scripts.turn_watch import TurnWatch, public_surfaces
from scripts.twin_geometry import (
    Calibration,
    cameras,
    encode_clouds,
    fingerprint,
    marker,
    references,
    residual,
)
from scripts.twin_objects import Tracks, observations, wall_evidence

SKEW = 80_000_000


def validated_bundle(path, key, session, version, twin_version=None):
    if not key.isdecimal() or len(key) > 25:
        raise ValueError("Expected a numeric observation")
    folder = path / "frames" / key
    b = read_json(folder / "bundle.json")
    if (
        not b
        or b["session"] != session
        or b["calibration"] != version
        or b["bundle"] != key
        or b.get("twin_version") != twin_version
    ):
        raise ValueError("Session, calibration or frame mismatch")
    stamps = b["arrival_monotonic_ns"]
    if str(stamps["rgb"]) != key or max(stamps.values()) - min(stamps.values()) > SKEW:
        raise ValueError("Invalid RGB stamp or camera skew above 80 ms")

    def load(channel):
        file = folder / (channel + ".png")
        buf = file.read_bytes()
        if hashlib.sha256(buf).hexdigest() != b["image_sha256"][channel]:
            raise ValueError(f"{channel} hash mismatch")
        return cv2.imdecode(np.frombuffer(buf, np.uint8), cv2.IMREAD_UNCHANGED)

    scan = read_json(path / "detections" / (key + ".json"))
    if scan and (
        any(scan[k] != b[k] for k in ("session", "calibration", "bundle", "rgb_sha256"))
        or scan["rgb_sha256"] != b["image_sha256"]["rgb"]
    ):
        raise ValueError("YOLO evidence mismatch")
    rgb, depth = load("rgb"), load("depth")
    if rgb is None or depth is None:
        raise ValueError("Incomplete camera pair")
    return rgb, depth, stamps, scan


def confirmed(path, session, version, stamp):
    if not path:
        return None
    turn = read_json(path / "turn.json")
    if not turn:
        return None
    if turn["session"] != session or turn["calibration"] != version:
        raise ValueError("Game belongs to another recording or survey")
    past = [e for e in turn["timeline"] if int(e["observation"]) <= stamp]
    return past[-1] if past else None


def controller_sample(events, index=None):
    """Only complete replies. The host log clock is rounded to 10 ms."""
    for e in reversed(events if index is None else events[: index + 1]):
        reply = e.get("reply", {})
        pos = reply.get("pos")
        if not isinstance(pos, dict) or not all(k in pos for k in (*ARM, "gripper")):
            continue
        call = e["call"]
        goal = call.get("goal")
        if call.get("cmd") == "traj" and call.get("points"):
            goal = call["points"][-1].get("q")
        return dict(
            positions=pos,
            goal=goal if isinstance(goal, dict) else None,
            stamp_ns=round(e["t"] * 1e9),
            source="Controller reply",
            blocks=[]
            if reply.get("ok")
            else [reply.get("reason") or reply.get("error") or "Stopped"],
        )
    return None


def sample_pose(cal, side, sample):
    pose = cal.pose(side, sample["positions"])
    goal = sample.get("goal")
    if goal and all(k in goal for k in ARM):
        cmd = {n: round(goal[n]) for n in ARM}
        cmd["gripper"] = goal.get("gripper", sample["positions"]["gripper"])
        ghost = cal.pose(side, cmd)
        pose["command"] = dict(
            boxes=ghost["boxes"],
            tcp_mm=ghost["tcp_mm"],
            gripper_commanded="gripper" in goal,
        )
        pose["tracking_mm"] = float(
            np.linalg.norm(np.subtract(pose["tcp_mm"], ghost["tcp_mm"]))
        )
        for n, j in pose["joints"].items():
            if n in goal:
                j.update(command_raw=goal[n], error_raw=j["raw"] - goal[n])
    return dict(pose, **sample)


def feedback_samples(server, cal, stamp, notes, latest=None):
    """As of host RGB arrival. Never use a future pose as a camera measurement."""
    dual = getattr(server, "twin_feedback", None)
    if dual is not None:
        return dual.samples(cal, stamp, notes)
    supervisor = getattr(server, "supervisor", None)
    samples = {}
    if supervisor:
        if latest is None:
            latest = supervisor.status()["joints"]
        before = (
            supervisor.feedback_at(stamp) if hasattr(supervisor, "feedback_at") else {}
        )
        for side, row in latest.items():
            if side not in cal.models:
                continue
            if getattr(server, "arm_snapshot", {}).get(side, {}).get(
                "calibration_sha256"
            ) != cal.hash(side + "_servo"):
                notes.append(side + " supervisor audit does not match the servo file")
                continue
            prev = before.get(side)
            if prev and 0 <= stamp - prev["stamp_ns"] <= SKEW:
                row = prev
            samples[side] = dict(row, source="Supervisor feedback")
    job = getattr(getattr(server, "web_motion", None), "job", None)
    if job and getattr(job, "events", None):
        events = tuple(job.events)
        identity = next((e["calibration"] for e in events if "calibration" in e), {})
        side = job.arm
        if (
            side in cal.models
            and identity.get("arm") == side
            and identity.get("survey") == cal.hash("pose")
            and all(
                identity.get(k) == cal.hash(side + "_" + suffix)[:16]
                for k, suffix in (
                    ("joint_map", "map"),
                    ("lens", "lens"),
                    ("motion", "motion"),
                )
            )
        ):
            # The log rounds to 10 ms. Keep both clock boundaries conservative.
            prior = controller_sample(
                [e for e in events if round(e["t"] * 1e9) + 5_000_000 <= stamp]
            )
            reply = (
                prior
                if prior and stamp - prior["stamp_ns"] <= SKEW - 5_000_000
                else controller_sample(events)
            )
            if reply:
                samples[side] = dict(reply, clock_error_ns=5_000_000)
        else:
            notes.append("Controller map identity unavailable or changed")
    return samples


def aligned(stamp, row):
    margin = row.get("clock_error_ns", 0)
    if "jaw_ns" in row and (
        row["jaw_ns"] is None or not 0 <= stamp - row["jaw_ns"] <= SKEW
    ):
        return False
    return (
        0 <= margin <= SKEW // 2 and margin <= stamp - row["stamp_ns"] <= SKEW - margin
    )


def recorded_feedback(server, cal, stamp):
    samples = feedback_samples(server, cal, stamp, [])
    return {side: row for side, row in samples.items() if aligned(stamp, row)}


def read_feedback(path, key, meta, cal):
    folder = path / "frames" / key
    b = read_json(folder / "bundle.json")
    if "feedback_sha256" not in b:
        return {}
    data = (folder / "feedback.json").read_bytes()
    if hashlib.sha256(data).hexdigest() != b["feedback_sha256"]:
        raise ValueError("Recorded feedback hash mismatch")
    f = json.loads(data)
    if (
        f["session"] != meta["id"]
        or f["bundle"] != key
        or f["rgb_sha256"] != b["image_sha256"]["rgb"]
        or f["version"] != cal.version
        or b.get("twin_version") != cal.version
    ):
        raise ValueError("Recorded feedback identity mismatch")
    for side, row in f["arms"].items():
        if side not in cal.models or not aligned(int(key), row):
            raise ValueError("Recorded feedback outside camera window")
    return f["arms"]


class TableTwin:
    def __init__(self, server, factory, archive=None, runs=()):
        self.server = server
        self.path = server.debug_path
        self.replay = bool(self.path and not server.recording)
        self.meta = read_json(self.path / "session.json") if self.path else {}
        self.check = (
            PickupCheck(self.path / "pose.json", factory)
            if self.replay
            else server.pickup_check
        )
        if self.meta and self.meta["calibration"] != self.check.s.version:
            raise ValueError("Recording survey mismatch")
        profiles = getattr(server, "twin_profiles", ()) or ()
        if profiles:
            if (
                not self.replay
                or len(dict(profiles)) != len(profiles)
                or not set(dict(profiles)) <= {"left", "right"}
            ):
                raise ValueError("Only one archived profile per arm in replay")
            self.cal = Calibration(self.check, factory, replay_profiles=dict(profiles))
        else:
            self.cal = getattr(
                server.recording, "twin_calibration", None
            ) or Calibration(self.check, factory)
        if self.meta.get("twin_version", self.cal.version) != self.cal.version:
            raise ValueError("Recording calibration differs from the current manifest")
        self.lock = threading.Lock()
        self.assets = OrderedDict()
        self.tracks = Tracks()
        self.watch = TurnWatch()
        self.changes = deque(maxlen=32)
        self.reviews = deque(maxlen=32)
        self.cache = None
        self.archive = {}
        self.runs = []
        self.run_sources = []
        self.history = {s: deque(maxlen=120) for s in self.cal.models}
        self.encoder_lock = threading.Lock()
        self.encoder_history = {s: deque(maxlen=100) for s in self.cal.models}
        self.audit = getattr(server, "arm_snapshot", {})
        self.tcp_report = None
        if getattr(server, "tcp_report", None):
            report = read_json(server.tcp_report)
            if (
                not self.replay
                or not report
                or report["version"] != self.cal.version
                or report["session"] != self.meta["id"]
                or report["motion_allowed"] is not False
            ):
                raise ValueError("TCP report is for another capture or calibration")
            self.tcp_report = report
        if archive or runs:
            if not self.replay:
                raise ValueError("Recorded artifacts require replay mode")
            if archive:
                for row in read_json(archive).values():
                    key = row["frame"]
                    if (
                        not key.isdecimal()
                        or key in self.archive
                        or not (self.path / "frames" / key / "bundle.json").is_file()
                    ):
                        raise ValueError(
                            "Perception archive frame missing or duplicate"
                        )
                    self.archive[key] = row
                self.archive_hash = digest(archive)
                self.offline = Overhead(self.check, None)
            for path in runs:
                events = read_json(path)
                identity = next(
                    (e["calibration"] for e in events if "calibration" in e), None
                )
                if not identity:
                    raise ValueError(f"Missing controller calibration in {path}")
                side = identity["arm"]
                if (
                    side not in self.cal.models
                    or identity["survey"] != self.check.s.version
                    or any(
                        identity[k] != self.cal.hash(side + "_" + suffix)[:16]
                        for k, suffix in (
                            ("joint_map", "map"),
                            ("motion", "motion"),
                            ("lens", "lens"),
                        )
                    )
                ):
                    raise ValueError(f"Incompatible run calibration in {path}")
                self.runs.append((path.parent.name, side, events, digest(path)))
                self.run_sources.append((path.parent, identity["key"]))

        if profiles and not self.meta.get("twin_version"):
            # Legacy camera bundles have no manifest. Each supplied file must
            # therefore match an explicitly loaded, hash checked controller log.
            if not set(dict(profiles)) <= {row[1] for row in self.runs}:
                raise ValueError("Archived profile requires a matching controller log")

    def index(self):
        return dict(
            replay=self.replay,
            dual_feedback=not self.replay
            and getattr(self.server, "twin_feedback", None) is not None,
            manifest=self.cal.info,
            discard_seats=DISCARD_SEATS,
            seats=SEATS,
            tcp_summary=self.tcp_report["summary"] if self.tcp_report else None,
            version=self.cal.version,
            archive=list(self.archive),
            audit=bool(self.audit),
            runs=[
                dict(
                    name=n,
                    arm=s,
                    first_reply=next(
                        (i for i, e in enumerate(events) if controller_sample([e])), 0
                    ),
                    events=[
                        dict(
                            t=e["t"],
                            label=(e.get("frame") or {}).get("purpose")
                            or e.get("status")
                            or e.get("call", {}).get("cmd")
                            or next(iter(e)),
                        )
                        for e in events
                    ],
                )
                for n, s, events, _ in self.runs
            ],
        )

    def base(self, mode):
        return dict(
            schema="hubot.table.v1",
            frame="table_mm",
            mode=mode,
            version=self.cal.version,
            session=self.meta.get("id"),
            motion_allowed=False,
            arms={},
            warnings=[
                f"Replay uses archived {side} motion profile"
                for side in getattr(self.cal, "replay_profiles", {})
            ],
            authorization=dict(blocks=["Observation only. No motion authority."]),
            simulation=None,
            confirmed=None,
            tiles=[],
            walls={},
            cameras={},
            cells={},
        )

    def standalone(self, mode, run=0, index=0):
        state = self.base(mode)
        state["session"] = None
        if mode == "audit":
            for side, a in self.audit.items():
                if side in self.cal.models and a.get(
                    "calibration_sha256"
                ) == self.cal.hash(side + "_servo"):
                    state["arms"][side] = sample_pose(
                        self.cal, side, dict(a, source="Historical audit")
                    )
                else:
                    state["warnings"].append(side + " audit calibration mismatch")
            state["warnings"].append(
                "Historical counts with current models. Independent arm times. No camera association."
            )
        else:
            name, side, events, sha = self.runs[run]
            e = events[index]
            state.update(
                session=sha,
                run=name,
                event=index,
                events_sha256=sha,
                stamp_ns=round(e["t"] * 1e9),
                stage=next(
                    (
                        x["status"]
                        for x in reversed(events[: index + 1])
                        if "status" in x
                    ),
                    None,
                ),
            )
            sample = controller_sample(events, index)
            if sample:
                pose = sample_pose(self.cal, side, sample)
                pose["age_ms"] = round((state["stamp_ns"] - sample["stamp_ns"]) / 1e6)
                pose["trace_mm"] = [
                    (
                        self.cal.models[side].tip(
                            self.cal.models[side].q(p["positions"])
                        )
                        * 1000
                    ).tolist()
                    for x in events[: index + 1]
                    if (p := controller_sample([x]))
                ]
                state["arms"][side] = pose
            state["warnings"].append(
                "Lines join sparse replies. No synchronized overhead image."
            )
            if sample and e.get("frame"):
                folder, cal_key = self.run_sources[run]
                try:
                    self.wrist_image(state, side, sample, folder, cal_key, e["frame"])
                except (OSError, ValueError, KeyError) as err:
                    state["warnings"].append(f"Wrist overlay withheld: {err}")
        for side, a in state["arms"].items():
            state["cameras"][side] = a["wrist"]
        return state

    def wrist_image(self, state, side, sample, folder, cal_key, frame):
        """Use the recorded association, never a nearby filename or a nominal wrist pose."""
        skew = round((frame["t_frame"] - frame["t_positions"]) * 1e9)
        if (
            not 0 <= skew <= SKEW
            or abs(round(frame["t_positions"] * 1e9) - sample["stamp_ns"]) > 6_000_000
            or frame["calibration"] != cal_key
            or any(frame["q_raw"][n] != sample["positions"][n] for n in ARM)
        ):
            raise ValueError(
                f"encoder, calibration or clock mismatch ({skew / 1e6:.0f} ms)"
            )
        if not re.fullmatch(r"f[0-9]+_[A-Za-z0-9_.-]+_wrist\.png", frame["file"]):
            raise ValueError("Invalid wrist image name")
        file = folder / frame["file"]
        if file.is_symlink():
            raise ValueError("Invalid wrist image path")
        buf = file.read_bytes()
        rgb = cv2.imdecode(np.frombuffer(buf, np.uint8), cv2.IMREAD_UNCHANGED)
        if rgb is None or rgb.shape != (720, 1280, 3) or rgb.dtype != np.uint8:
            raise ValueError("Invalid wrist image resolution")
        ok, image = cv2.imencode(".jpg", rgb)
        if not ok:
            raise ValueError("Invalid wrist image")
        token = secrets.token_hex(12)
        self.assets[token] = {side: image.tobytes()}
        if len(self.assets) > 8:
            self.assets.popitem(last=False)
        state["arms"][side]["wrist"].update(
            asset=token,
            stamp_ns=round(frame["t_frame"] * 1e9),
            skew_ms=skew / 1e6,
            image_sha256=hashlib.sha256(buf).hexdigest(),
        )
        state["warnings"].append(
            f"Recorded {side} wrist available ({skew / 1e6:.0f} ms). No capture time image hash."
        )

    def live_frame(self, source):
        ov = getattr(self.server, "overhead", None)
        # The advisor sends saved bundles through a different branch of Exchange.
        # Do not attach a live depth frame to one of those delayed RGB observations.
        hub = getattr(getattr(self.server, "live_yolo", None), "server", None)
        if source != "fusion" and getattr(hub, "recorded", None) and self.path:
            # The exchange also publishes unrecorded preview results between bundles.
            # Only a persisted detection can identify the corresponding four camera set.
            latest = read_json(self.path / "latest_detection.json", {})
            stamp = int(latest.get("bundle", -1_000_000_000))
            if 0 <= time.monotonic_ns() - stamp < 1_000_000_000:
                rgb, depth, stamps, scan = validated_bundle(
                    self.path,
                    str(stamp),
                    self.meta["id"],
                    self.check.s.version,
                    self.meta.get("twin_version"),
                )
                if scan:
                    scan["pose_sha256"] = scan["calibration"]
                return rgb, depth, stamps, scan, {}
        if ov:
            with ov.lock:
                fusion = ov.latest
                if source == "fusion" and fusion:
                    stamp = fusion["stamp"]
                    scan = next(
                        (d for d in reversed(ov.detections) if d["stamp"] == stamp),
                        None,
                    )
                    return (
                        fusion["rgb"],
                        fusion["depth"],
                        dict(rgb=stamp, depth=fusion["depth_ns"]),
                        scan,
                        fusion,
                    )
                if ov.detections:
                    scan = ov.detections[-1]
                    item = next(
                        (x for x in reversed(ov.ring) if x[0] == scan["stamp"]), None
                    )
                    if item and 0 <= time.monotonic_ns() - item[0] < 1_000_000_000:
                        stamp, rgb, depth, td = item
                        return rgb, depth, dict(rgb=stamp, depth=td), scan, {}
        frames = synchronized(self.server.feeds, ("rgb", "depth"), {})
        if not frames:
            raise ValueError("Waiting for fresh RGB and depth")
        return (
            frames["rgb"][0],
            frames["depth"][0],
            {k: round(t * 1e9) for k, (_, t) in frames.items()},
            None,
            {},
        )

    def cached_scene(self, key, revision):
        # Wrist images share the bounded asset store with overhead frames.
        if (
            self.cache
            and self.cache[0] == (key, revision)
            and self.cache[1]["asset"] in self.assets
        ):
            return self.cache[1]

    def scene(self, source, key):
        # A review can update the game without advancing the RGB frame.
        try:
            revision = (
                (self.path / "turn.json").stat().st_mtime_ns if self.path else None
            )
        except FileNotFoundError:
            revision = None
        if self.replay:
            key = key or read_json(self.path / "latest.json")["bundle"]
            if cached := self.cached_scene(key, revision):
                return cached
            rgb, depth, stamps, scan = validated_bundle(
                self.path,
                key,
                self.meta["id"],
                self.check.s.version,
                self.meta.get("twin_version"),
            )
            fusion = {}
        else:
            rgb, depth, stamps, scan, fusion = self.live_frame(source)
            key = (source, stamps["rgb"], stamps.get("depth"))
            if cached := self.cached_scene(key, revision):
                return cached
            if scan and scan.get("pose_sha256") != self.check.s.version:
                raise ValueError("YOLO survey mismatch")
        stamp = stamps["rgb"]
        if rgb is None or rgb.shape != (720, 1280, 3) or rgb.dtype != np.uint8:
            raise ValueError("Expected native 1280 × 720 RGB")
        if depth is not None and (
            depth.shape != (480, 848)
            or depth.dtype != np.uint16
            or not stamps.get("depth")
            or abs(stamp - stamps["depth"]) > SKEW
        ):
            raise ValueError("Invalid or unsynchronized depth")
        state = self.base("replay" if self.replay else source)
        notes = state["warnings"]
        if self.replay and not self.meta.get("twin_version"):
            notes.append(
                "Legacy session. Verify factory serial and sheet. No capture time manifest."
            )
        if not self.replay:
            notes.append("Physical mounting and camera serial require confirmation.")
        if self.replay and key in self.archive:
            reg = stack_height.register(self.check, rgb)
            state["archive_sha256"] = self.archive_hash
            notes.append(
                "Legacy archive matched by frame ID only. No source hash in model output."
            )
            try:
                fusion = self.offline.compute(
                    (stamp, rgb, depth), self.archive[key], registration=reg
                )
            except ValueError as err:
                notes.append(f"Fusion unavailable: {err}")
        elif fusion:
            reg = fusion["registration"]
        else:
            s = self.check.s
            reg = stack_height.Registration(s.K, cv2.Rodrigues(s.R)[0].ravel(), s.t)
        if not reg.fitted:
            notes.append("Saved survey only. Print alignment unverified.")
        if not scan:
            notes.append("No matching YOLO result.")
        elif scan.get("weights") != CHECKPOINT:
            notes.append("Detector checkpoint differs from the current dashboard.")
        if not fusion:
            notes.append("No matching fusion result.")
        if depth is None:
            notes.append("No paired metric depth.")
        notes.extend(fusion.get("notes", []))
        cells = references(self.cal.cells, reg)
        refs = marker(self.check.s, reg, rgb)
        if refs["rms_px"] is None:
            notes.append("Marker not visible. Check mounting.")
        elif max(refs["rms_px"], refs["survey_rms_px"]) > stack_height.MARKER_MOVED_PX:
            notes.append("Marker discrepancy. Verify mounting before use.")
        confirmed_event = confirmed(
            self.path, self.meta.get("id"), self.check.s.version, stamp
        )
        sizes, cloud = encode_clouds(self.check, reg, depth, fusion.get("maps", {}))
        walls = wall_evidence(self.check, reg, depth, cells, fusion)
        boxes = (scan or {}).get("boxes") or []
        rows = observations(self.check, reg, depth, cells, boxes)
        game = (confirmed_event or {}).get("state")
        tiles, candidate = self.tracks.update(
            stamp, rows, (confirmed_event or {}).get("state") if scan else None
        )
        records = []
        if game:
            turn = read_json(self.path / "turn.json")
            records = [
                r
                for r in turn["records"]
                if "event" in r and int(r["observation"]) <= stamp
            ]
        if source != "fusion" and depth is not None and scan:
            surfaces = public_surfaces(self.check, reg, depth, cells)
            if self.watch.frames and stamp < self.watch.frames[-1][0]:
                self.changes.clear()
                self.reviews.clear()
            proposal = self.watch.observe(
                stamp, rows, surfaces, walls, game, records, scan.get("weights")
            )
            if proposal and (not self.changes or self.changes[-1] != proposal):
                self.changes.append(proposal)
            board = self.watch.board()
            review = self.watch.review
            if review and (not self.reviews or self.reviews[-1] != review):
                self.reviews.append(review)
        else:
            proposal = review = None
            board = []
            surfaces = {}
        token = secrets.token_hex(12)
        ok, encoded = cv2.imencode(".jpg", rgb, [cv2.IMWRITE_JPEG_QUALITY, 87])
        if not ok:
            raise ValueError("Cannot encode source frame")
        self.assets[token] = dict(cloud=cloud, rgb=encoded.tobytes())
        if len(self.assets) > 4:
            self.assets.popitem(last=False)
        state.update(
            stamp_ns=stamp,
            arrivals_ns=stamps,
            asset=token,
            cloud=sizes,
            cells=cells,
            marker=refs,
            cameras=cameras(self.check, reg),
            tiles=tiles,
            discard_board=board,
            surfaces=surfaces,
            proposal=proposal,
            review=review,
            recent_reviews=[r for r in self.reviews if r["stamp_ns"] <= stamp],
            track_hint=candidate,
            recent_proposals=[p for p in self.changes if p["support"][-1] <= stamp],
            walls=walls,
            segmentation=fusion.get("tiles_raw", []),
            confirmed=confirmed_event,
            cooperation=workflow(records, game, self.cal.version),
            weights=(scan or {}).get("weights"),
            fusion_ms=fusion.get("fusion_ms"),
            registration=dict(
                fitted=reg.fitted,
                rms_px=reg.rms_px,
                id=fingerprint([reg.R.tolist(), reg.tvec.tolist(), cells]),
            ),
        )
        if self.replay:
            self.replay_feedback(state, key)
        self.cache = (key, revision), state
        return state

    def replay_feedback(self, state, key):
        rows = read_feedback(self.path, key, self.meta, self.cal)
        if not rows:
            return
        folder = self.path / "frames" / key
        b = read_json(folder / "bundle.json")
        for side, row in rows.items():
            pose = sample_pose(self.cal, side, row)
            stamp = row["stamp_ns"]
            pose["rgb_skew_ms"] = (int(key) - stamp) / 1e6
            state["arms"][side] = pose
            if self.tcp_report:
                measurement = self.tcp_report["observations"].get(key, {}).get(side)
                if measurement:
                    if measurement["bundle_sha256"] != digest(
                        folder / "bundle.json"
                    ) or not np.allclose(
                        measurement["fk_mm"], pose["tcp_mm"], rtol=0, atol=1e-6
                    ):
                        raise ValueError("TCP observation and replay disagree")
                    xyz = measurement["observed_mm"]
                    pose["independently_observed_tcp_mm"] = xyz
                    pose["tcp_validation"] = dict(
                        measurement,
                        **residual(pose, xyz, measurement.get("observed_rotation")),
                    )
            t = state["arrivals_ns"].get(side)
            device = self.meta.get("devices", {}).get(side, {})
            if (
                not t
                or not aligned(t, row)
                or device.get("configured") != self.cal.info["routing"][side]
            ):
                state["warnings"].append(side + " wrist timing or routing unverified")
                continue
            buf = (folder / (side + ".png")).read_bytes()
            if hashlib.sha256(buf).hexdigest() != b["image_sha256"][side]:
                raise ValueError("Wrist image hash mismatch")
            image = cv2.imdecode(np.frombuffer(buf, np.uint8), cv2.IMREAD_UNCHANGED)
            if (
                image is None
                or image.shape != (720, 1280, 3)
                or image.dtype != np.uint8
            ):
                raise ValueError("Invalid recorded wrist frame")
            ok, jpeg = cv2.imencode(".jpg", image)
            if not ok:
                raise ValueError("Wrist JPEG failed")
            self.assets[state["asset"]][side] = jpeg.tobytes()
            state["cameras"][side] = dict(
                pose["wrist"],
                stamp_ns=t,
                asset=state["asset"],
                skew_ms=(t - stamp) / 1e6,
            )

    def live_arms(self):
        """Latest measured FK, independent of the RGB clock and control heartbeat."""
        dual = getattr(self.server, "twin_feedback", None)
        if self.replay or dual is None:
            raise ValueError("Live dual feedback unavailable")
        with self.encoder_lock:
            self.cal.verify()
            notes, arms = [], {}
            samples = dual.samples(self.cal, None, notes)
            now = time.monotonic_ns()
            for side, history in self.encoder_history.items():
                row = samples.get(side)
                if not row or not 0 <= now - row["stamp_ns"] < 500_000_000:
                    history.clear()
                    notes.append(f"{side} has no fresh encoder sample")
                    continue
                stamp = row["stamp_ns"]
                if row["jaw_ns"] is None:
                    pose = dict(
                        self.cal.pose(side, row["positions"], allow_missing_jaw=True),
                        **row,
                    )
                else:
                    pose = sample_pose(self.cal, side, row)
                if history and (
                    stamp - history[-1][0] > 500_000_000
                    or history[-1][2] != row["source"]
                ):
                    history.clear()
                if not history or history[-1][0] < stamp:
                    history.append((stamp, pose["tcp_mm"], row["source"]))
                oldest = min(stamp, row["jaw_ns"] or stamp)
                if now - oldest >= 500_000_000:
                    continue
                arms[side] = dict(
                    pose,
                    age_ms=(now - oldest) / 1e6,
                    trace_mm=[p for _, p, _ in history],
                )
            self.cal.verify()
            return dict(
                mode="encoders",
                version=self.cal.version,
                arms=arms,
                warnings=notes,
                motion_allowed=False,
            )

    def telemetry(self, state):
        now = time.monotonic_ns()
        flow = getattr(getattr(self.server, "advisor", None), "flow", None)
        if flow:
            state["flow"] = flow.view()
        bridge = getattr(self.server, "supervised_turn", None)
        if (
            bridge
            and self.meta.get("id") == bridge.turn.session
            and bridge.version == self.cal.version
        ):
            state["cooperation"] = bridge.view()
        supervisor = getattr(self.server, "supervisor", None)
        samples = {}
        if supervisor:
            status = supervisor.status()
            state["authorization"] = {
                k: status.get(k)
                for k in (
                    "state",
                    "blocks",
                    "reservation",
                    "mode",
                    "verification",
                    "turn_start",
                )
            }
            samples.update(status["joints"])
        samples = feedback_samples(
            self.server, self.cal, state["stamp_ns"], state["warnings"], samples
        )
        job = getattr(getattr(self.server, "web_motion", None), "job", None)
        if job:
            state.update(stage=job.status, assigned=job.arm)
        for side, sample in samples.items():
            stamp = sample["stamp_ns"]
            age = now - stamp
            if not 0 <= age <= 500_000_000:
                state["warnings"].append(f"{side} feedback stale ({age / 1e6:.0f} ms)")
                continue
            pose = sample_pose(self.cal, side, sample)
            h = self.history[side]
            if not h or h[-1][0] < stamp:
                if h and stamp - h[-1][0] > 1_000_000_000:
                    h.clear()
                h.append((stamp, pose["tcp_mm"]))
            pose.update(age_ms=round(age / 1e6), trace_mm=[p for _, p in h])
            state["arms"][side] = pose
            pose["rgb_skew_ms"] = (state["stamp_ns"] - stamp) / 1e6
            if not aligned(state["stamp_ns"], sample):
                pose["unaligned"] = True
                state["warnings"].append(
                    f"{side} feedback outside RGB window. Overlay hidden."
                )
            feed = self.server.feeds.get(side)
            if not feed or getattr(feed, "error", None):
                continue
            frames = feed.recent() if hasattr(feed, "recent") else [feed.get()]
            candidates = [
                (im, ts)
                for im, ts in frames
                if im is not None
                and aligned(round(ts * 1e9), sample)
                and 0 <= now - round(ts * 1e9) <= 500_000_000
            ]
            if not candidates:
                state["warnings"].append(side + " wrist outside encoder window")
                continue
            frame, t = min(
                candidates,
                key=lambda item: abs(round(item[1] * 1e9) - state["stamp_ns"]),
            )
            tw = round(t * 1e9)
            if (
                frame is None
                or frame.shape != (720, 1280, 3)
                or (getattr(feed, "device", None) or {}).get("configured")
                != self.cal.info["routing"][side]
            ):
                state["warnings"].append(side + " wrist routing or resolution mismatch")
                continue
            if (
                not 0 <= tw - stamp <= SKEW
                or now - tw > 500_000_000
                or pose.get("unaligned")
            ):
                continue
            state["cameras"][side] = dict(
                pose["wrist"], stamp_ns=tw, skew_ms=(tw - stamp) / 1e6
            )
            ok, image = cv2.imencode(".jpg", frame)
            if ok:
                # The RGB asset can outlive a wrist frame. Key the wrist bytes separately.
                token = secrets.token_hex(12)
                self.assets[token] = {side: image.tobytes()}
                self.assets.move_to_end(state["asset"])
                state["cameras"][side]["asset"] = token
                while len(self.assets) > 8:
                    self.assets.popitem(last=False)

    def snapshot(self, source="live", key=None, run=0, index=0):
        with self.lock:
            self.cal.verify()
            if source == "index":
                return self.index()
            if source in ("audit", "run"):
                return self.standalone(source, run, index)
            if (source == "frame") != self.replay:
                raise ValueError("Requested source does not match dashboard mode")
            start = time.monotonic()
            raw = self.scene(source, key)
            state = dict(
                raw,
                warnings=list(raw["warnings"]),
                arms=dict(raw["arms"]),
                cameras=dict(raw["cameras"]),
            )
            if not self.replay:
                self.telemetry(state)
                age = (time.monotonic_ns() - state["stamp_ns"]) / 1e9
                state["age_ms"] = round(age * 1000)
                if not 0 <= age < (FRESH_S if source == "fusion" else 1):
                    state["warnings"].append("Stale scene. Do not use for planning.")
            self.cal.verify()
            state["sync"] = dict(
                window_ms=SKEW / 1e6,
                clock="host monotonic",
                camera_span_ms=(
                    max(state["arrivals_ns"].values())
                    - min(state["arrivals_ns"].values())
                )
                / 1e6,
                paired_arms=[
                    side for side, a in state["arms"].items() if not a.get("unaligned")
                ],
                missing_arms=[
                    side
                    for side in ("left", "right")
                    if side not in state["arms"] or state["arms"][side].get("unaligned")
                ],
            )
            state["build_ms"] = round((time.monotonic() - start) * 1000, 2)
            return state


class TwinEndpoint:
    """Lazy initialization keeps camera only mode independent of arm model availability."""

    def __init__(self, server, factory, archive=None, runs=()):
        self.args = server, factory, archive, runs
        self.lock = threading.Lock()
        self.twin = None
        self.worker = None
        self.stop = threading.Event()
        self.problem = None

    def start_observer(self):
        """One bounded consumer of completed detector results. No inference or motion."""
        server = self.args[0]
        hub = getattr(getattr(server, "live_yolo", None), "server", None)
        if hub is None or (server.debug_path and not server.recording):
            return

        def follow():
            last = None
            while not self.stop.wait(0.05):
                scan = hub.latest
                if not scan or scan["stamp"] == last:
                    continue
                last = scan["stamp"]
                try:
                    twin = self.get_twin()
                    with twin.lock:
                        twin.cal.verify()
                        scene = twin.scene("live", None)
                        twin.cal.verify()
                    advisor = getattr(server, "advisor", None)
                    if getattr(advisor, "flow", None):
                        from scripts.turn_bridge import refresh

                        advisor.flow.step(scene)
                        refresh(server, twin.cal.version)
                    elif getattr(advisor, "auto_discards", False):
                        advisor.observe_discard(scene)
                    self.problem = None
                except (
                    KeyError,
                    ValueError,
                    RuntimeError,
                    OSError,
                    TypeError,
                    cv2.error,
                ) as exc:
                    self.problem = str(exc)

        self.worker = threading.Thread(
            target=follow, daemon=True, name="table-observer"
        )
        self.worker.start()

    def close(self):
        self.stop.set()
        if self.worker:
            self.worker.join()

    def get_twin(self):
        with self.lock:
            if self.twin is None:
                self.twin = TableTwin(*self.args)
            return self.twin

    def get(self, route):
        self.get_twin()
        source, *args = route.split("/")
        if source in ("cloud", "rgb", "left", "right"):
            data = self.twin.assets.get(args[0], {}).get(source)
            if data is None:
                raise ValueError("Asset expired. Refresh the observation.")
            return (
                "application/octet-stream" if source == "cloud" else "image/jpeg"
            ), data
        if source == "arms":
            row = self.twin.live_arms()
        elif source == "run":
            row = self.twin.snapshot(source, run=int(args[0]), index=int(args[1]))
        else:
            row = self.twin.snapshot(source, args[0] if args else None)
        if self.problem and "warnings" in row:
            row["warnings"].append("Observation incomplete. " + self.problem)
        return "application/json", json.dumps(
            row, allow_nan=False, separators=(",", ":")
        ).encode()
