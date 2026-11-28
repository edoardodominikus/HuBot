"""Discard an upright tile, then draw from the actual wall in the LACK fixture."""

import argparse
import json
from pathlib import Path

import cv2
import mujoco
import numpy as np
import yaml
from scipy.spatial.transform import Rotation

from demos.lack_d435i import configure_rig
from demos.lack_setup import camera_toward
from demos.lack_upright_grip import lift_with_contact, trial_scene, try_grasp
from xlerobot_mahjong.perception import CameraCalibration
from xlerobot_mahjong.scene import ROOT, face_print_half
from xlerobot_mahjong.tile_faces import read_hand_face

VIDEO_SIZE = (960, 640)
VIDEO_FPS = 24
UPRIGHT_AWAY = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]])


def configure_turn(scene_config, rig, settings, side, *, reveal=False):
    configure_rig(scene_config, rig)
    # Film across the table from the opposite side of the active arm.
    camera_y = -0.27 if side == "left" else 0.27
    scene_config["camera_overrides"]["turn_view"] = camera_toward(
        [-0.69, camera_y, 0.77], [-0.025, 0, 0.025], 36
    )
    scene_config["region_sites"] = {
        "discard_zone": {
            "pos": settings["discard_final_xy_m"] + [0.0004],
            "size": [0.020, 0.018, 0.0004],
            "rgba": [0.74, 0.25, 0.09, 0.35],
        }
    }
    if not reveal:
        scene_config["region_sites"]["draw_zone"] = {
            "pos": settings["draw_placement"]["center_m"][:2] + [0.0004],
            "size": [0.017, 0.014, 0.0004],
            "rgba": [0.13, 0.44, 0.65, 0.35],
        }


def top_down(sign, radial=None, tilt_deg=0):
    tilt = np.deg2rad(tilt_deg)
    xy = np.zeros(2) if radial is None else radial
    forward = np.r_[np.sin(tilt) * xy, -np.cos(tilt)]
    close = np.array([float(sign), 0, 0])
    close -= forward * (close @ forward)
    close /= np.linalg.norm(close)
    return np.column_stack((forward, np.cross(close, forward), close))


class OperationMonitor:
    def __init__(self, scene, arm, tile, capture):
        self.scene = scene
        self.arm = arm
        self.capture = capture
        self.tiles = [
            scene.model.body(f"tile_{i}").id for i in range(scene.config["count"])
        ]
        self.tiles.remove(scene.model.body(f"tile_{tile}").id)
        self.baseline = scene.data.xpos[self.tiles].copy()
        self.is_arm_body = np.array(
            [
                scene.model.body(i).name.startswith(arm.side + "_")
                for i in range(scene.model.nbody)
            ]
        )
        other = "right" if arm.side == "left" else "left"
        self.is_other_body = np.array(
            [
                scene.model.body(i).name.startswith(other + "_")
                for i in range(scene.model.nbody)
            ]
        )
        self.table = scene.model.geom("table").id
        self.max_drift = 0.0
        self.displaced_tile = None
        self.drift_stage = None
        self.arm_table_steps = self.arm_arm_steps = self.limit_steps = 0
        self.park_moves = 0
        self.stage = ""

    def step(self, pickup_stage=None):
        scene = self.scene
        data = scene.data
        stage = pickup_stage or self.stage
        drift = np.linalg.norm(data.xpos[self.tiles] - self.baseline, axis=1)
        worst = int(np.argmax(drift))
        if drift[worst] > self.max_drift:
            self.max_drift = float(drift[worst])
            self.displaced_tile = scene.model.body(self.tiles[worst]).name
            self.drift_stage = stage
        geoms = data.contact.geom
        bodies = scene.model.geom_bodyid[geoms]
        arm_table = ((geoms == self.table) & self.is_arm_body[bodies[:, ::-1]]).any(
            axis=1
        )
        arm_arm = (self.is_arm_body[bodies] & self.is_other_body[bodies[:, ::-1]]).any(
            axis=1
        )
        penetration = data.contact.dist < -0.0005
        self.arm_table_steps += bool(np.any(arm_table & penetration))
        self.arm_arm_steps += bool(np.any(arm_arm & penetration))
        q = data.qpos[self.arm.qadr]
        limits = self.arm.limits
        self.limit_steps += bool(
            np.any((q < limits[:, 0] - 0.01) | (q > limits[:, 1] + 0.01))
        )
        self.capture(stage)

    def move(self, stage, target, duration):
        self.stage = stage
        self.arm.on_step = self.step
        try:
            self.arm.move_joints(target, duration)
            self.park_moves += int(stage == "park")
        finally:
            self.arm.on_step = None

    def settle(self, seconds):
        self.stage = "settle"
        s = self.scene
        for _ in range(round(seconds / s.model.opt.timestep)):
            mujoco.mj_step(s.model, s.data)
            self.step()

    def metrics(self):
        return {
            "max_other_tile_displacement_mm": 1000 * self.max_drift,
            "most_displaced_bystander": self.displaced_tile,
            "bystander_displacement_stage": self.drift_stage,
            "arm_table_collision_steps": self.arm_table_steps,
            "arm_arm_collision_steps": self.arm_arm_steps,
            "joint_limit_violation_steps": self.limit_steps,
            "park_moves": self.park_moves,
        }


def place_held(
    scene, arm, tile, park, settings, monitor, *, tile_rotation=None, park_after=True
):
    center = np.array(settings["center_m"])
    tool, held_rotation = arm.get_end_effector_pose()
    offset = held_rotation.T @ (scene.tile_pose(tile)[:3] - tool)
    start = scene.data.ctrl[arm.aids].copy()
    start[-1] = settings.get("carry_close_rad", start[-1])
    rotation = top_down(1) if settings.get("vertical") else held_rotation
    if tile_rotation is not None:
        body_rotation = scene.data.body(f"tile_{tile}").xmat.reshape(3, 3)
        rotation = tile_rotation @ body_rotation.T @ held_rotation
    tolerance = settings.get("tolerance_m", 0.004)
    raised = np.r_[center[:2], settings["above_m"]]
    above = arm.inverse(
        raised - rotation @ offset, rotation, seed=start, tolerance=tolerance
    )
    lower = arm.inverse(
        center - rotation @ offset,
        rotation,
        seed=above,
        tolerance=tolerance,
    )
    monitor.move("carry", above, settings.get("carry_s", 1.4))
    monitor.move("lower", lower, settings.get("lower_s", 0.85))
    release = lower.copy()
    release[-1] = settings["opening_rad"]
    release_s = settings.get("release_s", 0.5 if release[-1] == 1.2 else 0.4)
    monitor.move("release", release, release_s)
    above[-1] = release[-1]
    monitor.move("retreat", above, settings.get("retreat_s", 0.85))
    if park_after:
        monitor.move("park", park, settings.get("park_s", 1.2))
    monitor.settle(settings.get("settle_s", 0.4))


def tip_discard(scene, arm, tile, park, settings, monitor, *, park_after=True):
    center = scene.tile_pose(tile)[:3]
    forward = -scene.data.body(f"tile_{tile}").xmat.reshape(3, 3)[:, 2].copy()
    forward[2] = 0
    forward /= np.linalg.norm(forward)
    start = center - settings["start_offset_m"] * forward
    start[2] = settings["height_m"]
    end = start + settings.get("sweep_m", 0.045) * forward
    raised_start, raised_end = np.r_[start[:2], 0.085], np.r_[end[:2], 0.085]
    rotation = top_down(settings["sign"])
    q = park
    path = []
    for point in (raised_start, start, end, raised_end):
        q = arm.inverse(
            point, rotation, seed=q, tolerance=settings.get("tolerance_m", 0.004)
        )
        q[-1] = -0.15
        path.append(q)
    for stage, q, seconds in zip(
        ("approach to tip", "lower to tip", "tip face up", "retreat"),
        path,
        (1.3, 0.7, 0.85, 0.7),
        strict=True,
    ):
        monitor.move(stage, q, seconds)
    if park_after:
        monitor.move("park", park, 1.1)
    monitor.settle(0.4)


def stand_wall_tile(scene, arm, tile, settings, monitor):
    """Turn the wall tile onto its short edge with the tabletop supporting it."""
    body = scene.data.body(f"tile_{tile}")
    tool, rotation = arm.get_end_effector_pose()
    offset = rotation.T @ (body.xpos - tool)
    center = np.array(settings["flip_center_m"])
    base = scene.data.body(arm.side + "_base").xpos
    yaw = np.arctan2(center[1] - base[1], center[0] - base[0])
    pitched = Rotation.from_euler(
        "y", settings["flip_pitch_deg"], degrees=True
    ).as_matrix()
    tile_rotation = Rotation.from_euler("z", yaw).as_matrix() @ pitched @ UPRIGHT_AWAY
    goal = tile_rotation @ body.xmat.reshape(3, 3).T @ rotation
    seed = scene.data.ctrl[arm.aids].copy()
    seed[-1] = settings.get("carry_close_rad", -0.09)
    raised = arm.inverse(
        tool + [-0.015, 0, 0.030], rotation, seed=seed, tolerance=0.019
    )
    above = arm.inverse(
        np.r_[center[:2], 0.085] - goal @ offset, goal, seed=raised, tolerance=0.014
    )
    lower = arm.inverse(center - goal @ offset, goal, seed=above, tolerance=0.009)
    monitor.move("raise drawn tile", raised, 1.0)
    monitor.move("turn onto short edge", above, 1.4)
    monitor.move("lower to tabletop", lower, 1.1)
    lower[-1] = above[-1] = 0.37
    monitor.move("release", lower, 0.55)
    monitor.settle(0.3)
    monitor.move("retreat", above, 1.1)
    monitor.settle(0.45)
    orientation = body.xmat.reshape(3, 3)
    if orientation[2, 1] < 0.98 or orientation[0, 2] < 0.90:
        raise RuntimeError(
            "The wall tile did not settle upright at the turning position"
        )


def grasp_standing(scene, arm, tile, settings, hold_steps, monitor, tolerance):
    body = scene.data.body(f"tile_{tile}")
    radial = body.xpos[:2] - scene.data.body(arm.side + "_base").xpos[:2]
    radial /= np.linalg.norm(radial)
    normal = body.xmat.reshape(3, 3)[:2, 2].copy()
    normal /= np.linalg.norm(normal)
    angle = np.deg2rad(settings["tilt_deg"])
    forward = np.r_[np.sin(angle) * radial, -np.cos(angle)]
    close = settings["sign"] * np.r_[normal, 0.0]
    close -= forward * (close @ forward)
    close /= np.linalg.norm(close)
    rotation = np.column_stack((forward, np.cross(close, forward), close))
    position = body.xpos + settings["offset_m"] * close
    position[2] = settings["height_m"]
    return lift_with_contact(
        scene,
        arm,
        tile,
        position,
        rotation,
        settings["opening_rad"],
        hold_steps,
        approach_height=0.071,
        on_step=monitor.step,
        ik_tolerance=tolerance,
    )


def reveal_in_hand(
    scene, arm, tile, park, settings, slot_pose, hold_steps, monitor, record
):
    stand_wall_tile(scene, arm, tile, settings, monitor)
    record["upright_staging_position_m"] = scene.tile_pose(tile)[:3].tolist()
    first = grasp_standing(
        scene, arm, tile, settings["first_regrasp"], hold_steps, monitor, 0.004
    )
    record["first_regrasp"] = first
    if not first["success"]:
        raise RuntimeError("Could not regrip the upright wall tile")
    turn = settings["turn"]
    sideways = (
        Rotation.from_euler("z", turn["yaw_deg"], degrees=True).as_matrix()
        @ UPRIGHT_AWAY
    )
    place_held(
        scene, arm, tile, park, turn, monitor, tile_rotation=sideways, park_after=False
    )
    if scene.data.body(f"tile_{tile}").xmat.reshape(3, 3)[2, 1] < 0.98:
        raise RuntimeError("The turning tile did not remain upright")
    second = grasp_standing(
        scene, arm, tile, settings["second_regrasp"], hold_steps, monitor, 0.005
    )
    record["second_regrasp"] = second
    if not second["success"]:
        raise RuntimeError("Could not regrip the tile facing across the table")
    face_camera = Rotation.from_quat(np.roll(slot_pose[3:], -1)).as_matrix()
    placement = {
        "center_m": [*slot_pose[:2], 0.018],
        "above_m": 0.084,
        "opening_rad": 0.42,
        "carry_close_rad": -0.09,
        "carry_s": 1.5,
        "lower_s": 0.95,
        "release_s": 0.45,
        "settle_s": 0.5,
        "tolerance_m": 0.007,
    }
    place_held(scene, arm, tile, park, placement, monitor, tile_rotation=face_camera)


def camera_readout(scene, rig, slot_pose, slot_number, out, writer):
    width, height = rig["rgb"]["resolution"]
    rgb = scene.rgb("rgbd", width, height)
    calibration = CameraCalibration.from_mujoco(
        scene.model, scene.data, "rgbd", width, height
    )
    result, patch = read_hand_face(
        rgb,
        calibration,
        slot_pose[:3],
        scene.config["tile_size"],
        scene.config.get("tile_photo_dir"),
        face_print_half(scene.config),
    )
    image = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    pixels = np.rint(result["pixel_corners"]).astype(np.int32)
    cv2.polylines(image, [pixels], True, (21, 172, 252), 2, cv2.LINE_AA)
    read = result["tile_type"] or "unreadable"
    label = f"D435i RGB   |   slot {slot_number}   |   {read}"
    cv2.rectangle(image, (0, 0), (width, 37), (22, 22, 22), -1)
    cv2.putText(
        image,
        label,
        (14, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.66,
        (246, 246, 246),
        2,
        cv2.LINE_AA,
    )
    crop = cv2.resize(patch, (180, 216), interpolation=cv2.INTER_NEAREST)
    for file, preview in (
        ("d435i_readout.png", image),
        ("tile_face.png", cv2.cvtColor(crop, cv2.COLOR_RGB2BGR)),
    ):
        if not cv2.imwrite(str(out / file), preview):
            raise RuntimeError(f"Could not save {file}")
    if writer is not None:
        video_width, video_height = VIDEO_SIZE
        fit_height = round(height * video_width / width)
        frame = np.zeros((video_height, video_width, 3), dtype=np.uint8)
        top = (video_height - fit_height) // 2
        frame[top : top + fit_height] = cv2.resize(image, (video_width, fit_height))
        for _ in range(3 * VIDEO_FPS):
            writer.write(frame)
    return result


def run_turn(side, rig, settings, out, video, progress, total, *, reveal=False):
    out.mkdir(parents=True, exist_ok=True)
    scene, arms, hand = trial_scene(
        rig["hand_row_inward_cm"],
        0,
        dual=True,
        configure=lambda cfg: configure_turn(cfg, rig, settings, side, reveal=reveal),
        near_wall_shift_cm=rig["near_wall_shift_cm"],
        right_wall_shift_cm=rig["right_wall_shift_cm"],
    )
    arm = arms[side]
    stage_name = "ready"
    writer = None
    next_frame = scene.data.time
    started = scene.data.time
    report = {
        "arm": side,
        "other_arm": "parked",
        "perception": "oracle",
        "physical_tile_count": scene.config["count"],
        "hand_slot": settings["discard_slot"],
        "operations": [],
        "success": False,
    }

    def frame(step):
        rgb = scene.rgb("turn_view", *VIDEO_SIZE)
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        cv2.rectangle(bgr, (0, 0), (VIDEO_SIZE[0], 45), (22, 22, 22), -1)
        label = f"{side.title()} arm   |   {stage_name}   |   {step}"
        cv2.putText(
            bgr,
            label,
            (22, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.73,
            (246, 246, 246),
            2,
            cv2.LINE_AA,
        )
        return bgr

    def capture(step):
        nonlocal next_frame
        if writer is not None and scene.data.time >= next_frame - 0.0005:
            writer.write(frame(step))
            next_frame += 1 / VIDEO_FPS

    def still(name, step, pause_frames=0):
        if not video:
            return
        rendered = frame(step)
        file = out / f"{name}.png"
        if not cv2.imwrite(str(file), rendered):
            raise RuntimeError(f"Could not write {file}")
        if writer is not None:
            for _ in range(pause_frames):
                writer.write(rendered)

    try:
        if video:
            writer = cv2.VideoWriter(
                str(out / "turn.mp4"),
                cv2.VideoWriter_fourcc(*"mp4v"),
                VIDEO_FPS,
                VIDEO_SIZE,
            )
            if not writer.isOpened():
                raise RuntimeError("Could not open the turn video")
        park = scene.data.ctrl[arm.aids].copy()
        thickness = scene.config["tile_size"][2]
        wall_top = [
            i
            for i, p in enumerate(scene.config["player_placements"])
            if p.get("wall_name") == "near" and p["pose"][2] > thickness
        ]
        draw = (max if side == "left" else min)(
            wall_top, key=lambda i: scene.tile_pose(i)[1]
        )
        discard = hand[settings["discard_slot"] - 1]
        slot_pose = scene.tile_pose(discard).copy()
        identities = scene.config["tile_identities"]
        hold_steps = round(0.2 / scene.model.opt.timestep)
        still("before", "both arms parked", VIDEO_FPS)
        for step, (phase, tile) in enumerate((("discard", discard), ("draw", draw))):
            print(f"progress {progress + step}/{total}", flush=True)
            stage_name = (
                f"Discard {identities[tile]} from hand"
                if phase == "discard"
                else "Draw top tile from wall"
            )
            record = {
                "operation": phase,
                "tile_id": tile,
                "tile_type": identities[tile],
                "initial_position_m": scene.tile_pose(tile)[:3].tolist(),
            }
            report["operations"].append(record)
            monitor = OperationMonitor(scene, arm, tile, capture)
            place = settings[f"{phase}_placement"]
            if phase == "discard":
                g = settings["discard_grasp"]
                grasp = try_grasp(
                    scene,
                    arm,
                    tile,
                    g["sign"],
                    g["height_m"],
                    g["opening_rad"],
                    hold_steps,
                    g["tilt_deg"],
                    on_step=monitor.step,
                )
                goal_xy = np.array(settings["discard_final_xy_m"])
            else:
                g = settings["draw_grasp"]
                center = scene.tile_pose(tile)[:3]
                radial = center[:2] - scene.data.body(side + "_base").xpos[:2]
                radial /= np.linalg.norm(radial)
                rotation = top_down(1, radial, g["tilt_deg"])
                site = center + 0.002 * rotation[:, 2]
                site[2] = g["height_m"]
                grasp = lift_with_contact(
                    scene,
                    arm,
                    tile,
                    site,
                    rotation,
                    0.65,
                    hold_steps,
                    approach_height=0.079,
                    on_step=monitor.step,
                )
                goal_xy = np.array(place["center_m"][:2])
                record["wall_stack"] = "near"
            record["grasp"] = grasp
            if not grasp["success"]:
                raise RuntimeError(f"{phase} could not lift the selected tile")
            if phase == "draw":
                still("wall_lift", "top tile lifted")
            reveal_draw = phase == "draw" and reveal
            try:
                if reveal_draw:
                    stage_name = "Turn drawn tile and return it to hand"
                    goal_xy = slot_pose[:2]
                    reveal_in_hand(
                        scene,
                        arm,
                        tile,
                        park,
                        settings["reveal"],
                        slot_pose,
                        hold_steps,
                        monitor,
                        record,
                    )
                else:
                    place_held(
                        scene, arm, tile, park, place, monitor, park_after=not reveal
                    )
                    if phase == "discard":
                        tip_discard(
                            scene,
                            arm,
                            tile,
                            park,
                            settings["tip_discard"],
                            monitor,
                            park_after=not reveal,
                        )
            finally:
                record["motion"] = monitor.metrics()
            pos = scene.tile_pose(tile)[:3]
            axes = scene.data.body(f"tile_{tile}").xmat.reshape(3, 3)
            face = axes[2, 2]
            error = float(np.linalg.norm(pos[:2] - goal_xy))
            expected_face = 1 if phase == "discard" else -1
            record.update(
                final_position_m=pos.tolist(),
                target_xy_m=goal_xy.tolist(),
                position_error_mm=1000 * error,
                face_up_alignment=float(face),
            )
            if reveal_draw:
                record["upright_alignment"] = float(axes[2, 1])
                record["player_facing_alignment"] = float(-axes[0, 2])
                placement_ok = bool(
                    error < 0.004
                    and axes[2, 1] > 0.98
                    and axes[0, 2] < -0.98
                    and abs(pos[2] - slot_pose[2]) < 0.002
                )
            else:
                placement_ok = bool(
                    error < 0.015
                    and expected_face * face > 0.98
                    and abs(pos[2] - thickness / 2) < 0.002
                )
            record["success"] = bool(
                placement_ok
                and monitor.max_drift < 0.002
                and not (
                    monitor.arm_table_steps
                    or monitor.arm_arm_steps
                    or monitor.limit_steps
                )
            )
            still(
                phase,
                "placement verified" if record["success"] else "verification failed",
                VIDEO_FPS,
            )
            print(json.dumps(record), flush=True)
            if not record["success"]:
                raise RuntimeError(
                    f"{phase} failed final position, orientation or collision checks"
                )
            if reveal_draw:
                report["rgb_readout"] = camera_readout(
                    scene, rig, slot_pose, settings["discard_slot"], out, writer
                )
                if report["rgb_readout"]["tile_type"] != identities[tile]:
                    raise RuntimeError("D435i RGB did not identify the drawn tile")
        report["success"] = True
    except (ValueError, RuntimeError) as exc:
        report["error"] = str(exc)
    finally:
        if writer is not None:
            writer.release()
        report["simulation_seconds"] = float(scene.data.time - started)
        (out / "result.json").write_text(json.dumps(report, indent=2) + "\n")
        scene.close()
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=("left", "right", "both"))
    parser.add_argument(
        "--reveal",
        action="store_true",
        help="Stand the draw in the hand and read it with RGB",
    )
    parser.add_argument("--video", action="store_true")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    rig = yaml.safe_load((ROOT / "configs/lack_d435i.yaml").read_text())
    settings = yaml.safe_load((ROOT / "configs/lack_wall_turn.yaml").read_text())
    available = tuple(
        side for side in settings if not args.reveal or "reveal" in settings[side]
    )
    sides = (
        available
        if args.arm is None
        else (("left", "right") if args.arm == "both" else (args.arm,))
    )
    if any(side not in available for side in sides):
        parser.error("The reveal is configured for the right arm")
    output_dir = args.output_dir or Path(
        "outputs/lack_wall_reveal" if args.reveal else "outputs/lack_wall_turn"
    )
    results = [
        run_turn(
            side,
            rig,
            settings[side],
            output_dir / side,
            args.video,
            2 * i + 1,
            2 * len(sides),
            reveal=args.reveal,
        )
        for i, side in enumerate(sides)
    ]
    for result in results:
        print(
            result["arm"],
            "passed" if result["success"] else result["error"],
            flush=True,
        )
    return 0 if all(r["success"] for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
