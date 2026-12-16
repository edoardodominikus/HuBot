"""Infer a silent discard claim from MuJoCo overhead RGB frames."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from xml.etree import ElementTree as ET

import cv2
import numpy as np
import yaml
from scipy.spatial.transform import Rotation, Slerp

from demos.game_state import DEFAULT_WEIGHTS, OPENING_HAND, confirm
from xlerobot_mahjong.claim_observation import ClaimObserver, TableZone
from xlerobot_mahjong.game_state import EventType, GameEvent, GameStateTracker, Phase
from xlerobot_mahjong.layouts import tile_set
from xlerobot_mahjong.perception import CameraCalibration
from xlerobot_mahjong.scene import ROOT, Scene
from xlerobot_mahjong.tile_faces import OverheadFaceReader
from xlerobot_mahjong.yolo import YoloPerception

SIZE = (960, 840)
FPS = 15
SCENARIOS = {
    "pong": (2, ("5p", "5p", "5p"), EventType.PONG_CONFIRMED, Phase.AWAITING_DISCARD),
    "chi": (1, ("4p", "5p", "6p"), EventType.CHI_CONFIRMED, Phase.AWAITING_DISCARD),
    "kong": (3, ("5p",) * 4, EventType.KONG_CONFIRMED, Phase.AWAITING_REPLACEMENT_DRAW),
}


def seat_pose(seat, x, y, z, *, tilt=0):
    rotation = Rotation.from_euler("z", seat * np.pi / 2)
    xyz = rotation.apply([x, y, z])
    rotation *= Rotation.from_euler("x", tilt)
    return np.r_[xyz, np.roll(rotation.as_quat(), 1)]


def make_scene(claimant, faces):
    config = yaml.safe_load((ROOT / "configs/simulation.yaml").read_text())
    height = config["tile_size"][2] / 2 + 0.0002
    contributed = list(faces)
    contributed.remove("5p")
    identities = [*OPENING_HAND, "5p"]
    available = tile_set(flowers=False)
    for face in [*identities, *contributed]:
        available.remove(face)
    upright = config["tile_size"][1] / 2 + 0.0002
    poses = [
        seat_pose(0, (i - 7.5) * 0.025, -0.327, upright, tilt=np.pi / 2)
        for i in range(16)
    ]
    poses.append(seat_pose(0, 0.22, -0.327, height))
    moving_tiles = [16]
    for seat in (1, 2, 3):
        fixed = contributed if seat == claimant else []
        if fixed:
            moving_tiles.extend(range(len(identities), len(identities) + len(fixed)))
        needed = 16 - len(fixed)
        identities.extend([*fixed, *available[:needed]])
        del available[:needed]
        poses.extend(
            seat_pose(seat, (i - 7.5) * 0.025, -0.327, height, tilt=np.pi)
            for i in range(16)
        )

    config.update(
        count=len(identities),
        table_size=[0.77, 0.77, 0.03],
        table_rgba=[0.14, 0.36, 0.27, 1],
        tile_back_layer={"thickness": 0.007, "rgba": [0.16, 0.38, 0.30, 1]},
        mahjong_faces=True,
        tile_identities=identities,
        tile_poses=[pose.tolist() for pose in poses],
        robot={"mounts": {"left": [-0.47, -0.37, 0]}},
        camera_overrides={
            "overhead": {"pos": [0, 0, 0.88], "xyaxes": [1, 0, 0, 0, 1, 0], "fovy": 54}
        },
    )

    def add_occluder(world):
        palm = ET.SubElement(
            world, "body", name="player_hand_occluder", mocap="true", pos="0 2 0.05"
        )
        ET.SubElement(
            palm,
            "geom",
            type="ellipsoid",
            size=".084 .035 .018",
            rgba=".72 .41 .26 1",
            contype="0",
            conaffinity="0",
        )

    scene = Scene(config, arms=1, add_objects=add_occluder)
    target_by_face = [
        seat_pose(claimant, (i - (len(faces) - 1) / 2) * 0.031, -0.245, height)
        for i in range(len(faces))
    ]
    # Preserve the physical discarded tile when it joins the claimant's group.
    claimed_index = faces.index("5p")
    target = [target_by_face.pop(claimed_index), *target_by_face]
    return scene, moving_tiles, target


def table_zones(calibration, height):
    for seat in range(4):
        for kind, radius, half_width in (
            ("discard", 0.12, 0.072),
            ("meld", 0.245, 0.083),
        ):
            points = [
                seat_pose(seat, x, y, height)[:3]
                for x in (-half_width, half_width)
                for y in (-radius - 0.036, -radius + 0.036)
            ]
            pixels = calibration.world_to_pixel(points)
            yield TableZone(seat, kind, (*pixels.min(axis=0), *pixels.max(axis=0)))


def animate_move(scene, tile_ids, targets, capture):
    starts = [scene.tile_pose(tile) for tile in tile_ids]
    rotations = [
        Slerp([0, 1], Rotation.from_quat(np.roll([start[3:], target[3:]], -1, axis=1)))
        for start, target in zip(starts, targets)
    ]
    for fraction in np.linspace(0, 1, 13)[1:]:
        for tile, start, target, rotate in zip(tile_ids, starts, targets, rotations):
            position = (1 - fraction) * start[:3] + fraction * target[:3]
            position[2] += 0.042 * np.sin(np.pi * fraction)
            scene.set_tile_pose(
                tile, np.r_[position, np.roll(rotate(fraction).as_quat(), 1)]
            )
        capture()


def write_preview(writer, rgb, detections, zones, caption, status):
    preview = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    for zone in zones:
        x1, y1, x2, y2 = map(round, zone.box)
        color = (246, 215, 157) if zone.kind == "discard" else (119, 217, 251)
        cv2.rectangle(preview, (x1, y1), (x2, y2), color, 1)
        label = (
            f"{zone.seat} {zone.kind}"
            if zone.kind == "discard"
            else f"{zone.seat} exposed"
        )
        label_width = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.43, 1)[0][0]
        cv2.rectangle(
            preview, (x1 - 2, y1 - 20), (x1 + label_width + 4, y1 - 2), (30, 50, 40), -1
        )
        cv2.putText(
            preview,
            label,
            (x1, y1 - 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.43,
            color,
            1,
            cv2.LINE_AA,
        )
    for face in detections:
        x1, y1, x2, y2 = map(round, face.box)
        if not any(zone.contains((x1 + x2) / 2, (y1 + y2) / 2) for zone in zones):
            continue
        cv2.rectangle(preview, (x1, y1), (x2, y2), (80, 240, 115), 2)
        cv2.putText(
            preview,
            face.tile_type,
            (x1, y2 + 14),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (90, 250, 130),
            1,
            cv2.LINE_AA,
        )
    preview = cv2.copyMakeBorder(
        preview, 0, 72, 0, 0, cv2.BORDER_CONSTANT, value=(24, 27, 26)
    )
    for y, label, color in (
        (25, caption, (244, 245, 241)),
        (52, status, (116, 224, 175)),
    ):
        cv2.putText(
            preview,
            label,
            (22, SIZE[1] + y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            color,
            1,
            cv2.LINE_AA,
        )
    writer.write(preview)


def run_claim(name, out, *, weights=None, device="cpu"):
    claimant, faces, expected_kind, expected_phase = SCENARIOS[name]
    scene, moving_tiles, targets = make_scene(claimant, faces)
    calibration = CameraCalibration.from_mujoco(
        scene.model, scene.data, "overhead", *SIZE
    )
    tile_height = scene.config["tile_size"][2]
    observer = ClaimObserver(table_zones(calibration, tile_height))
    if weights is None:
        focal = calibration.intrinsic[0, 0]
        distance = calibration.world_from_camera[2, 3] - tile_height
        detector = OverheadFaceReader(focal / distance, scene.config)
    else:
        detector = YoloPerception(
            weights, device=device, confidence=0.6, image_size=1280, agnostic_nms=True
        )

    tracker = GameStateTracker.replay(
        [
            GameEvent(
                "start",
                1,
                EventType.HAND_STARTED,
                0,
                robot_seat=0,
                robot_hand=OPENING_HAND,
            )
        ]
    )
    confirm(tracker, EventType.DRAW_CONFIRMED, 0, "5p")
    out.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(out / f"{name}.mp4"),
        cv2.VideoWriter_fourcc(*"mp4v"),
        FPS,
        (SIZE[0], SIZE[1] + 72),
    )
    claim = None
    frame = 0
    first_claim_frame = None
    caption = "Seat 0 discards 5p"
    observations = {}

    def capture():
        nonlocal frame, claim, first_claim_frame
        rgb = scene.rgb("overhead", *SIZE)
        detections = detector.observe(rgb)
        state = tracker.snapshot()
        candidate = observer.observe(state, detections)
        if candidate is not None:
            tracker.apply_event(candidate)
            claim = candidate
            first_claim_frame = frame
            state = tracker.snapshot()
        observations[caption] = [asdict(face) for face in detections]
        status = {
            Phase.AWAITING_RESPONSE: "Seat 0 waiting | checking the discard and exposed tiles",
            Phase.AWAITING_DISCARD: f"Seat {state.current_seat} must discard",
            Phase.AWAITING_REPLACEMENT_DRAW: f"Seat {state.current_seat} must draw a replacement",
        }[state.phase]
        if claim is not None:
            status = f"{claim.event_type.value.removesuffix('_CONFIRMED').title()} detected | {status} | robot waits"
        write_preview(writer, rgb, detections, observer.zones, caption, status)
        frame += 1

    try:
        if not writer.isOpened():
            raise RuntimeError(f"Could not write {out / f'{name}.mp4'}")
        animate_move(
            scene,
            moving_tiles[:1],
            [seat_pose(0, 0, -0.12, tile_height / 2 + 0.0002)],
            capture,
        )
        discard = confirm(tracker, EventType.DISCARD_CONFIRMED, 0, "5p")
        caption = "Seat 0's discard is on the table"
        for _ in range(11):
            capture()

        caption = "The player takes the discard and exposes the group"
        palm = scene.model.body("player_hand_occluder").mocapid[0]
        occlusion = seat_pose(claimant, 0, -0.245, 0.063)
        scene.data.mocap_pos[palm] = occlusion[:3]
        scene.data.mocap_quat[palm] = occlusion[3:]
        animate_move(scene, moving_tiles, targets, capture)
        caption = "The tiles are still covered | seat 0 waits"
        for _ in range(7):
            capture()
        waited_under_occlusion = tracker.snapshot().phase == Phase.AWAITING_RESPONSE

        scene.data.mocap_pos[palm] = (0, 2, 0.05)
        caption = "The player moves away without calling aloud"
        scene.set_tile_pose(moving_tiles[0], targets[0])
        for _ in range(27):
            capture()
    finally:
        writer.release()
        if scene.renderer is not None:
            scene.renderer.close()

    state = tracker.snapshot()
    replay_matches = (
        GameStateTracker.replay(tracker.event_history()).snapshot() == state
    )
    success = (
        waited_under_occlusion
        and claim is not None
        and claim.event_type == expected_kind
        and claim.source_event_id == discard.event_id
        and claim.meld_tiles == tuple(sorted(faces))
        and state.current_seat == claimant
        and state.phase == expected_phase
        and replay_matches
    )
    report = {
        "success": success,
        "detector": "overhead_templates" if weights is None else "yolo",
        "waited_under_occlusion": waited_under_occlusion,
        "replay_matches": replay_matches,
        "first_claim_frame": first_claim_frame,
        "next_seat": state.current_seat,
        "next_action": state.phase,
        "events": [asdict(event) for event in tracker.event_history()],
        "observations": observations,
    }
    (out / f"{name}.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--claim", choices=(*SCENARIOS, "all"), default="pong")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--yolo", action="store_true", help="Use YOLO for the overhead detections"
    )
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    out = args.output_dir or Path(
        "outputs/silent_claim_yolo" if args.yolo else "outputs/silent_claim"
    )
    scenarios = SCENARIOS if args.claim == "all" else (args.claim,)
    passed = True
    for name in scenarios:
        report = run_claim(
            name,
            out,
            weights=args.weights if args.yolo else None,
            device=args.device,
        )
        passed &= report["success"]
        print(
            f"{name}: seat {report['next_seat']} | {report['next_action']} | {out / (name + '.mp4')}"
        )
    if not passed:
        parser.exit(
            1, "A claim did not match the expected handoff. See the JSON report.\n"
        )


if __name__ == "__main__":
    main()
