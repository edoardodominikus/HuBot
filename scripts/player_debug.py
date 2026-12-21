"""Local camera diagnostics. No game engine, joint interface or detector jobs."""

import base64
import json
import secrets
import time
from http.server import ThreadingHTTPServer
from pathlib import Path

import cv2

from scripts.camera_feeds import Feed, overhead_feed, wrist_feed
from scripts.d435i_preview import DEPTH_SIZE, capture, depth_preview, find_d435i_stream
from scripts.d435i_table_pose import estimate, overlay, saved_intrinsics
from scripts.physical_session import Session, camera_setup, dashboard, devices

ROOT = Path(__file__).resolve().parents[1]


def sources(camera_set="all", fps=15):
    setup = camera_setup()
    feeds = {"rgb": overhead_feed(debug_key="rgb", fps=fps)}
    if camera_set == "rgb":
        return feeds
    previous = feeds["rgb"]
    if camera_set != "rgb-wrists":
        feeds["depth"] = Feed(
            "Depth",
            lambda: capture(
                find_d435i_stream("Depth"), DEPTH_SIZE, "gray16le", "gray16le", fps=fps
            ),
            DEPTH_SIZE[::-1],
            dtype="<u2",
            debug_key="depth",
            after=feeds["rgb"].ready,
        )
        previous = feeds["depth"]
    for side in ("left", "right"):
        if camera_set in ("all", "rgb-wrists", "rgbd-" + side):
            feeds[side] = wrist_feed(
                setup[side + "_wrist_camera"],
                debug_key=side,
                after=previous.ready,
                fps=fps,
            )
            previous = feeds[side]
    return feeds


YOLO_WRAPPERS = {"any": "tspgpu", "0": "tsp0", "1": "tsp1"}


def submit_live_yolo(socket_path, options):
    """Queue jobs/live_yolo.sh for this preview through the shared GPU wrapper.

    The job reads frames from this process's private socket and exits by itself
    ("Preview closed") when the dashboard stops. Returns the wrapper's output or None.
    """
    import shutil
    import subprocess

    pose = (options.pickup_check[0] if getattr(options, "pickup_check", None)
            else getattr(options, "pose", None))
    if not pose:
        print("Live YOLO not queued: no table pose (use --pickup-check). Submit jobs/live_yolo.sh by hand.", flush=True)
        return None
    name = YOLO_WRAPPERS[getattr(options, "yolo_gpu", "any")]
    wrapper = shutil.which(name) or str(Path.home() / ".local/bin" / name)
    cmd = [wrapper, "--ram-gib", "10", "-L", "hubot-live-rgb", "bash", "jobs/live_yolo.sh",
           str(socket_path), str(pose), "--seconds", str(getattr(options, "yolo_seconds", 14400))]
    try:
        out = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired) as exc:
        print(f"Live YOLO not queued ({exc}). Submit by hand: {' '.join(cmd[1:])}", flush=True)
        return None
    text = (out.stdout + out.stderr).strip()
    if out.returncode:
        print(f"Live YOLO not queued (exit {out.returncode}): {text}", flush=True)
        return None
    print("Live YOLO queued automatically:", text.replace("\n", " | "), flush=True)
    return text


def preview(name, feed, intrinsics):
    frame, stamp = feed.get()
    info = dict(device=getattr(feed, "device", None), arrival_ns=round(stamp * 1e9))
    if getattr(feed, "debug_key", None):
        info["attempt"] = feed.attempt
        if not feed.attempt:
            return {**info, "error": "Waiting for previous camera startup"}
        if feed.error:
            return {
                **info,
                "error": f"{feed.error} · Retrying automatically (attempt {feed.attempt})",
            }
    if feed.error:
        return (
            {**info, "error": feed.error} if info["device"] else {"error": feed.error}
        )
    if frame is None:
        return {**info, "error": "Waiting for the camera"}
    age = time.monotonic() - stamp
    if age > 1:
        return {
            **info,
            "error": f"Stale feed. Last frame arrived {age:.1f} seconds ago.",
        }
    detail = ""
    if name == "rgb":
        info["marker"] = None
        try:
            # One frame for live inspection only. Never write a calibration.
            pose, _ = estimate([frame], 96, *intrinsics, offline=True,
                               printed=getattr(feed, "printed_grid", False))
        except RuntimeError:
            detail = "No reliable marker 0. Check all four corners."
        else:
            info["marker"] = pose
            frame = overlay(frame, pose)
            x, y, z = pose["camera_position_in_table_m"]
            detail = f"Marker 0 · Lens in mm   X {x * 1000:+.1f}   Y {y * 1000:+.1f}   Z {z * 1000:.1f} · RMS {pose['reprojection_rms_px']:.2f} px"
    elif name == "depth":
        frame, valid = depth_preview(frame)
        detail = f"{valid:.1f}% valid pixels · Yellow is closer"
    ok, image = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 84])
    if not ok:
        return {"error": "Frame encoding failed"}
    return {
        **info,
        "jpeg": base64.b64encode(image).decode("ascii"),
        "detail": detail,
        "age_ms": round(age * 1000),
    }


def status(server, bundle=None):
    data = dict(
        mode="live",
        calibration="Preview only. Arm transforms and camera offset unverified.",
        motion_allowed=False,
        twin=hasattr(server, "twin"),
    )
    if getattr(server, "arm_snapshot", None):
        data["arm_snapshot"] = server.arm_snapshot
        data["grasp_preview"] = hasattr(server,"grasp_desk")
    if getattr(server, "pickup_check", None):
        data["pickup_check"] = server.pickup_check.s.version
    if getattr(server, "live_yolo", None):
        data["live_yolo"] = True
    if server.debug_path:
        data.update(dashboard(server.debug_path, bundle))
        if not server.recording:
            data["mode"] = "replay"
    if server.recording:
        data["recorder"] = server.recording.status
    if getattr(server, "video", None):
        data["video"] = server.video.status
    advisor = getattr(server, "advisor", None)
    if advisor:
        key = (data.get("detection") or {}).get("bundle")
        try:
            data["advice"] = advisor.describe(key)
        except (ValueError, KeyError, OSError, TypeError) as err:
            data["advice"] = dict(blocked=str(err), marks=advisor.marks, bundle=key)
    return data


def serve(handler, port, options=None):
    with ThreadingHTTPServer(("127.0.0.1", port), handler) as server:
        server.room = "/debug/" + secrets.token_urlsafe(12) + "/"
        server.intrinsics = saved_intrinsics()[:2]
        server.recording = None
        server.debug_path = None
        if options and options.review_session:
            server.debug_path = options.review_session
            dashboard(server.debug_path)
            server.feeds = {}
        else:
            fps = getattr(options, "camera_fps", 15)
            print(f"Requesting {fps} fps per camera", flush=True)
            camera_ids = devices()
            if getattr(options, "pickup_check", None):
                from scripts.pickup_check import PickupCheck

                server.pickup_check = PickupCheck(*options.pickup_check)
                if (
                    options.pose
                    and Path(options.pose).read_bytes()
                    != server.pickup_check.s.path.read_bytes()
                ):
                    raise ValueError(
                        "Recording and pickup check require the same camera pose"
                    )
                print(
                    "Check D435i serial against factory profile",
                    server.pickup_check.serial,
                )
                if getattr(options, "arm_snapshot", None):
                    survey_path, audit_dir = options.arm_snapshot
                    survey = json.loads(survey_path.read_text())
                    if survey["calibration"] != server.pickup_check.s.version:
                        raise ValueError("Arm survey is for a different camera pose")
                    server.pickup_check.survey = survey
                    from scripts.web_grasp import PlanningDesk

                    server.grasp_desk = PlanningDesk()
                    server.arm_snapshot = {}
                    from scripts.joint_feedback import check_positions

                    for arm in ("left", "right"):
                        entry = json.loads((audit_dir / f"{arm}.json").read_text())
                        if entry["arm"] != arm or entry["motion_allowed"] is not False:
                            raise ValueError("Expected a read only arm audit")
                        server.arm_snapshot[arm] = dict(
                            time_ns=entry["time_ns"],
                            calibration_sha256=entry.get("calibration_sha256"),
                            blocks=entry["blocks"],
                            positions={
                                k: v["Present_Position"]
                                for k, v in entry["motors"].items()
                            },
                        )
                        snap = server.arm_snapshot[arm]
                        snap["blocks"] = list(dict.fromkeys([
                            *snap["blocks"], *check_positions(snap["positions"], entry["limits"])
                        ]))
            for device in camera_ids.values():
                device["requested_fps"] = fps
            nodes = [v["node"] for v in camera_ids.values() if v.get("node")]
            if len(nodes) != len(set(nodes)):
                raise ValueError("Two feeds use the same camera device")
            if options and options.record_session:
                server.debug_path = options.record_session
                server.recording = Session(
                    server.debug_path, options.pose, device_map=camera_ids,
                    keep_s=90 if getattr(options, "auto_turns", False) else None,
                )
                if hasattr(server, "pickup_check"):
                    from scripts.twin_geometry import Calibration
                    server.recording.bind_calibration(Calibration(server.pickup_check, options.pickup_check[1]))
            server.feeds = sources(getattr(options, "camera_set", "all"), fps)
            if getattr(server, "pickup_check", None):
                server.feeds["rgb"].printed_grid = server.pickup_check.s.raw.get("printed_grid", False)
            for name, feed in server.feeds.items():
                feed.device = camera_ids[name]
                print(name, feed.device, flush=True)
        try:
            if hasattr(server, "grasp_desk"):
                from scripts.execution_supervisor import Supervisor
                folder = ROOT / "outputs/integration" / f"supervisor_{time.time_ns()}"
                folder.mkdir(parents=True)
                server.supervisor = Supervisor(folder / "events.jsonl")
                print("Supervisor log directory", folder, flush=True)
                if getattr(options, "joint_feedback", False):
                    from scripts.joint_feedback import JointFeedback
                    server.feedback = JointFeedback(server.supervisor, audit_dir, folder)
            if getattr(options, "web_motion", False):
                from scripts.web_motion import WebMotion

                if getattr(options, "twin_feedback", False):
                    from scripts.twin_feedback import DualFeedback
                    from scripts.twin_geometry import Calibration

                    cal = (getattr(server.recording, "twin_calibration", None)
                           or Calibration(server.pickup_check, options.pickup_check[1]))
                    server.twin_feedback = DualFeedback(cal, audit_dir)
                    print("Dual encoder display enabled. Readers yield to the active controller.", flush=True)
                server.web_motion = WebMotion(server, two_arm=getattr(options, "two_arm_coordinator", False))
                server.web_motion.start_prefill()   # graspable maps: disk cache or background calculation
                server.web_motion.auto_default = "waiting" if getattr(options, "start_at_default", False) else None
                print("Web motion ENABLED: left or right arm, dry run first per arm. Power switch is the only hardware stop.", flush=True)
            if server.recording:
                if server.recording.twin_calibration:
                    from scripts.table_twin import recorded_feedback
                    server.recording.feedback_at = lambda stamp: recorded_feedback(
                        server, server.recording.twin_calibration, stamp
                    )
                server.recording.start(server.feeds, options.seconds)
                if getattr(options, "record_video", True):     # MP4 of all four cameras (scripts/session_video.py)
                    from scripts.session_video import SessionVideo
                    server.video = SessionVideo(Path(server.debug_path) / "video").start(server.feeds)
                    print("Video", server.video.out, server.video.stopped_why or "recording", flush=True)
            if getattr(options, "live_yolo", False):
                from scripts.live_yolo import LiveView

                server.live_yolo = LiveView(server.feeds["rgb"], recording=server.recording if getattr(options,"advisor",False) else None)
                if getattr(server, "pickup_check", None) is not None and hasattr(server.pickup_check, "R"):
                    from scripts import (
                        overhead_perception,  # D435i + MoGe-2 + SAM 3, planning's second opinion
                    )
                    server.overhead = overhead_perception.Overhead(server.pickup_check, server.feeds.get("depth"))
                    server.live_yolo.server.overhead = server.overhead
                    overhead_perception.attach(server.pickup_check, server.overhead)
                from scripts.hand_advice import HandWatch
                server.hand_watch = HandWatch(server.live_yolo)   # which tiles HuBot still needs (display only)
                print("Live YOLO socket", server.live_yolo.path, flush=True)
                if getattr(options, "yolo_job", True):
                    submit_live_yolo(server.live_yolo.path, options)
            if getattr(options, "advisor", False):
                from scripts.table_advisor import Advisor

                server.advisor = Advisor(
                    server.debug_path,
                    server.recording is not None,
                    auto_discards=getattr(options,"auto_human_discards",False),
                    auto_turns=getattr(options,"auto_turns",False),
                    empty_grid=getattr(options,"empty_grid",None),
                    registration=(options.grid_registration if options.review_session else options.pickup_check[1]) if getattr(options,"empty_grid",None) else None,
                    layout="slide"
                    if getattr(options, "slide_layout", False)
                    else "connected",
                )
            factory = (getattr(options, "grid_registration", None) if getattr(options, "review_session", None)
                       else (getattr(options, "pickup_check", None) or (None, None))[1])
            if factory:
                from scripts.table_twin import TwinEndpoint
                server.twin_profiles = getattr(options, "twin_profile", None)
                server.tcp_report = getattr(options, "twin_tcp", None)
                server.twin = TwinEndpoint(server, factory, getattr(options, "twin_perception", None),
                                           getattr(options, "twin_run", ()))
                if getattr(options,"advisor",False) and server.recording:
                    server.twin.start_observer()
            print(
                f"Camera debug http://127.0.0.1:{server.server_port}{server.room}",
                flush=True,
            )
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            if hasattr(server, "twin_feedback"):
                server.twin_feedback.stopping()
            if hasattr(server,"twin"):
                server.twin.close()
            if getattr(server, "web_motion", None) is not None:
                server.web_motion.close()
            if hasattr(server, "twin_feedback"):
                server.twin_feedback.close()
            if hasattr(server, "feedback"):
                server.feedback.close()
            if hasattr(server, "supervisor"):
                server.supervisor.close()
            if getattr(server, "live_yolo", None):
                server.live_yolo.close()
            if getattr(server, "overhead", None):
                from scripts import overhead_perception
                overhead_perception.detach(server.pickup_check)
            if server.recording:
                server.recording.close()
            if getattr(server, "video", None):
                server.video.close()            # before the feeds stop, so the last segment is closed properly
            for feed in server.feeds.values():
                feed.stop()
            for feed in server.feeds.values():
                feed.thread.join(timeout=8)
