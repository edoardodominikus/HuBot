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
                    server.debug_path, options.pose, device_map=camera_ids
                )
            server.feeds = sources(getattr(options, "camera_set", "all"), fps)
            if getattr(server, "pickup_check", None):
                server.feeds["rgb"].printed_grid = server.pickup_check.s.raw.get("printed_grid", False)
            for name, feed in server.feeds.items():
                feed.device = camera_ids[name]
                print(name, feed.device, flush=True)
            if server.recording:
                server.recording.start(server.feeds, options.seconds)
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
            if getattr(options, "live_yolo", False):
                from scripts.live_yolo import LiveView

                server.live_yolo = LiveView(server.feeds["rgb"], recording=server.recording if getattr(options,"advisor",False) else None)
                print("Live YOLO socket", server.live_yolo.path, flush=True)
            if getattr(options, "advisor", False):
                from scripts.table_advisor import Advisor

                server.advisor = Advisor(
                    server.debug_path,
                    server.recording is not None,
                    empty_grid=getattr(options,"empty_grid",None),
                    registration=(options.grid_registration if options.review_session else options.pickup_check[1]) if getattr(options,"empty_grid",None) else None,
                    layout="slide"
                    if getattr(options, "slide_layout", False)
                    else "connected",
                )
            print(
                f"Camera debug http://127.0.0.1:{server.server_port}{server.room}",
                flush=True,
            )
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            if hasattr(server, "feedback"):
                server.feedback.close()
            if hasattr(server, "supervisor"):
                server.supervisor.close()
            if getattr(server, "live_yolo", None):
                server.live_yolo.close()
            if server.recording:
                server.recording.close()
            for feed in server.feeds.values():
                feed.stop()
            for feed in server.feeds.values():
                feed.thread.join(timeout=8)
