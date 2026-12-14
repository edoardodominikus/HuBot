"""Measure physical grasp coverage of an upright hand with one or two fixed arms."""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np

from demos.lack_clamps import configure_direct_clamps
from demos.lack_player import face_visibility, load_player_fixture
from demos.lack_setup import camera_toward, save_overview, save_rgb
from xlerobot_mahjong.perception import CameraCalibration
from xlerobot_mahjong.robot import ArmController
from xlerobot_mahjong.scene import Scene


def grip_fixture(
    row_cm, shift_cm, dual=False, *, near_wall_shift_cm=0, right_wall_shift_cm=0
):
    cfg = load_player_fixture()
    edge = -cfg["table_size"][0] / 2
    hand = [
        i for i, p in enumerate(cfg["player_placements"]) if p["zone"] == "robot_hand"
    ]
    for i in hand:
        cfg["tile_poses"][i][0] = edge + row_cm / 100
        cfg["tile_poses"][i][1] += shift_cm / 100
    for placement in cfg["player_placements"]:
        if placement.get("wall_name") == "near":
            placement["pose"][0] += near_wall_shift_cm / 100
        elif placement.get("wall_name") == "right":
            placement["pose"][1] -= right_wall_shift_cm / 100
    if dual:
        x, y, z = cfg["robot"]["mounts"]["left"]
        cfg["robot"]["mounts"]["right"] = [x, -y, z]
        mirrored_clamp = [
            {**part, "pos": [part["pos"][0], -part["pos"][1], part["pos"][2]]}
            for part in cfg["mount_preview"]
        ]
        cfg["mount_preview"].extend(mirrored_clamp)
        cfg["camera_overrides"]["rgbd"] = camera_toward(
            [-0.49, 0, 0.38], [-0.02, 0, 0.015], 42
        )
    return cfg, hand


def trial_scene(
    row_cm,
    shift_cm,
    dual=False,
    *,
    configure=None,
    add_objects=None,
    near_wall_shift_cm=0,
    right_wall_shift_cm=0,
):
    cfg, hand = grip_fixture(
        row_cm,
        shift_cm,
        dual,
        near_wall_shift_cm=near_wall_shift_cm,
        right_wall_shift_cm=right_wall_shift_cm,
    )
    if configure is not None:
        configure(cfg)
    scene = Scene(cfg, arms=2 if dual else 1, add_objects=add_objects)
    arms = {
        side: ArmController(scene, side)
        for side in (("left", "right") if dual else ("left",))
    }
    try:
        scene.step(0.35)
        park = np.array(cfg["camera_park_joints"])
        arms["left"].move_joints(park, 1.5)
        if dual:
            park[0] *= -1
            arms["right"].move_joints(park, 1.5)
        scene.step(0.25)
    except BaseException:
        scene.close()
        raise
    return scene, arms, hand


def try_grasp(
    scene,
    arm,
    tile,
    sign,
    site_z,
    open_angle,
    hold_steps,
    tilt_deg,
    *,
    approach_height=0.070,
    on_step=None,
):
    pose = scene.tile_pose(tile)
    # Closing across table X pinches the 14 mm thickness of an upright tile.
    close_axis = np.array([float(sign), 0.0, 0.0])
    base = scene.data.body(arm.side + "_base").xpos
    radial = pose[:2] - base[:2]
    radial /= np.linalg.norm(radial)
    tilt = np.deg2rad(tilt_deg)
    forward = np.r_[np.sin(tilt) * radial, -np.cos(tilt)]
    close_axis -= forward * (close_axis @ forward)
    close_axis /= np.linalg.norm(close_axis)
    rotation = np.column_stack((forward, np.cross(close_axis, forward), close_axis))
    half_thickness = scene.config["tile_size"][2] / 2
    target = np.array([pose[0] + sign * (0.020 - half_thickness), pose[1], site_z])
    return lift_with_contact(
        scene,
        arm,
        tile,
        target,
        rotation,
        open_angle,
        hold_steps,
        approach_height=approach_height,
        on_step=on_step,
    )


def lift_with_contact(
    scene,
    arm,
    tile,
    target,
    rotation,
    open_angle,
    hold_steps,
    *,
    approach_height=0.070,
    on_step=None,
    ik_tolerance=0.002,
):
    model, data = scene.model, scene.data
    pose = scene.tile_pose(tile)
    tile_geom = model.geom(f"tile_{tile}_collision").id
    fixed = model.body(arm.side + "_gripper").id
    moving = model.body(arm.side + "_moving_jaw_so101_v1").id
    table = model.geom("table").id
    arm_bodies = np.array(
        [model.body(i).name.startswith(arm.side + "_") for i in range(model.nbody)]
    )
    other_side = "right" if arm.side == "left" else "left"
    other_arm_bodies = np.array(
        [model.body(i).name.startswith(other_side + "_") for i in range(model.nbody)]
    )
    other_tiles = [
        model.body(f"tile_{i}").id for i in range(scene.config["count"]) if i != tile
    ]
    before = data.xpos[other_tiles].copy()
    max_displacement = 0.0
    most_displaced = None
    displacement_stage = None
    stage = "plan"
    forbidden_steps = 0
    arm_arm_steps = 0
    joint_limit_steps = 0
    bilateral = 0

    def monitor():
        nonlocal \
            max_displacement, \
            most_displaced, \
            displacement_stage, \
            forbidden_steps, \
            arm_arm_steps, \
            joint_limit_steps, \
            bilateral
        others = data.xpos[other_tiles]
        displacement = np.linalg.norm(others - before, axis=1)
        largest = int(np.argmax(displacement))
        if displacement[largest] > max_displacement:
            max_displacement = float(displacement[largest])
            most_displaced = model.body(other_tiles[largest]).name
            displacement_stage = stage
        geoms = data.contact.geom
        bodies = model.geom_bodyid[geoms]
        arm_table = ((geoms == table) & arm_bodies[bodies[:, ::-1]]).any(axis=1)
        penetration = data.contact.dist < -0.0005
        arm_arm = (arm_bodies[bodies] & other_arm_bodies[bodies[:, ::-1]]).any(axis=1)
        forbidden_steps += bool(np.any(arm_table & penetration))
        arm_arm_steps += bool(np.any(arm_arm & penetration))
        q = data.qpos[arm.qadr]
        joint_limit_steps += bool(
            np.any((q < arm.limits[:, 0] - 0.01) | (q > arm.limits[:, 1] + 0.01))
        )
        touch = bodies[:, ::-1][geoms == tile_geom]
        holding = bool(np.any(touch == fixed) and np.any(touch == moving))
        bilateral += holding
        if on_step is not None:
            on_step(stage)
        return holding

    lift = target.copy()
    lift[2] = approach_height
    park = data.ctrl[arm.aids].copy()
    try:
        grip = arm.inverse(target, rotation, seed=park, tolerance=ik_tolerance)
        above = arm.inverse(lift, rotation, seed=grip, tolerance=ik_tolerance)
    except ValueError as exc:
        return {"success": False, "status": "ik_failed", "detail": str(exc)}

    grip[-1] = above[-1] = open_angle
    closed = grip.copy()
    closed[-1] = max(-0.15, arm.limits[-1, 0])
    held_up = above.copy()
    held_up[-1] = max(-0.15, arm.limits[-1, 0])
    arm.on_step = monitor
    try:
        for stage, q, duration in (
            ("approach", above, 1.25),
            ("lower", grip, 0.85),
            ("close", closed, 0.5),
            ("lift", held_up, 0.85),
        ):
            arm.move_joints(q, duration)
    except ValueError as exc:
        return {"success": False, "status": stage + "_failed", "detail": str(exc)}
    finally:
        arm.on_step = None

    hold_bilateral = 0
    stage = "hold"
    min_lift = float("inf")
    for _ in range(hold_steps):
        mujoco.mj_step(model, data)
        hold_bilateral += monitor()
        min_lift = min(min_lift, scene.tile_pose(tile)[2] - pose[2])

    held = bool(min_lift >= 0.025 and hold_bilateral >= 0.5 * hold_steps)
    return {
        "success": held
        and max_displacement <= 0.002
        and not forbidden_steps
        and not arm_arm_steps
        and not joint_limit_steps,
        "status": "held" if held else "not_held",
        "min_hold_lift_mm": min_lift * 1000,
        "bilateral_steps": bilateral,
        "hold_bilateral_steps": hold_bilateral,
        "max_other_tile_displacement_mm": max_displacement * 1000,
        "most_displaced_bystander": most_displaced,
        "bystander_displacement_stage": displacement_stage,
        "arm_table_collision_steps": forbidden_steps,
        "arm_arm_collision_steps": arm_arm_steps,
        "joint_limit_violation_steps": joint_limit_steps,
    }


def run_trial(scene, arm, tile, output=None, tilts=(0.0,), *, approach_height=0.070):
    data, model = scene.data, scene.model
    state_spec = mujoco.mjtState.mjSTATE_INTEGRATION
    initial = np.empty(mujoco.mj_stateSize(model, state_spec))
    mujoco.mj_getState(model, data, initial, state_spec)
    hold_steps = round(0.20 / model.opt.timestep)
    attempts = []
    try:
        for tilt, z, open_angle, sign in [
            (tilt, z, angle, sign)
            for tilt in tilts
            for z, angle in ((0.022, 0.7), (0.018, 0.7), (0.025, 0.55))
            for sign in (1, -1)
        ]:
            mujoco.mj_setState(model, data, initial, state_spec)
            mujoco.mj_forward(model, data)
            result = try_grasp(
                scene,
                arm,
                tile,
                sign,
                z,
                open_angle,
                hold_steps,
                tilt,
                approach_height=approach_height,
            )
            attempts.append(
                {
                    "sign": sign,
                    "height_mm": z * 1000,
                    "opening_rad": open_angle,
                    "tilt_deg": tilt,
                    **result,
                }
            )
            if result["success"]:
                if output is not None:
                    save_rgb(output, scene.rgb("rgbd", 960, 720))
                return {"success": True, "attempts": attempts}
        return {"success": False, "attempts": attempts}
    finally:
        mujoco.mj_setState(model, data, initial, state_spec)
        mujoco.mj_forward(model, data)


def capture_dual(scene, out):
    """Show what the player camera sees with both arms parked."""
    scene.close()
    scene.model.vis.quality.offsamples = 0
    width, height = 960, 720
    color, depth = scene.rgbd("rgbd", width, height)
    cal = CameraCalibration.from_mujoco(scene.model, scene.data, "rgbd", width, height)
    scene.renderer.enable_segmentation_rendering()
    try:
        faces = face_visibility(scene, cal, scene.renderer.render(), depth)
    finally:
        scene.renderer.disable_segmentation_rendering()
    save_rgb(out / "parked_rgb.png", color)
    save_overview(scene, out / "setup.png")
    return faces


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--depth-cm", type=float, nargs="+", default=[8, 10, 12, 14, 16])
    p.add_argument("--shift-left-cm", type=float, default=0.0)
    p.add_argument("--right-wall-outward-cm", type=float, default=0.0)
    p.add_argument(
        "--near-wall-inward-cm",
        type=float,
        default=0.0,
        help="Shift only the near wall farther into the table",
    )
    p.add_argument("--tilts", type=float, nargs="+", default=[0.0])
    p.add_argument("--approach-height-cm", type=float, default=7.0)
    p.add_argument("--slots", type=int, nargs="+", default=list(range(1, 14)))
    p.add_argument(
        "--dual", action="store_true", help="Park a second arm on the same edge"
    )
    p.add_argument(
        "--direct-clamp",
        action="store_true",
        help="Seat the stock arm flange directly on the tabletop",
    )
    p.add_argument(
        "--render", action="store_true", help="Save an example successful lift per row"
    )
    p.add_argument("--output-dir", type=Path, default=Path("outputs/lack_upright_grip"))
    args = p.parse_args()
    if not 0 <= args.near_wall_inward_cm <= 6:
        p.error("Near wall shift must be between zero and 6 cm")
    if not 0 <= args.right_wall_outward_cm <= 2.5:
        p.error("Right wall shift must be between zero and 2.5 cm")
    if any(not 0 < depth <= 16 + args.near_wall_inward_cm for depth in args.depth_cm):
        p.error("Use a positive row depth at least 2.9 cm before the near wall center")
    if any(not 1 <= slot <= 13 for slot in args.slots):
        p.error("Hand slots are numbered 1 through 13 from left to right")
    if not -8 <= args.shift_left_cm <= 8:
        p.error("Row shift must be between 8 cm right and 8 cm left in this fixture")
    if any(not 0 <= tilt <= 35 for tilt in args.tilts):
        p.error("Gripper tilts must be between 0 and 35 degrees")
    if not 5 <= args.approach_height_cm <= 15:
        p.error("Approach height must be between 5 and 15 cm")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    total = (len(args.slots) + int(args.dual and args.render)) * len(args.depth_cm)
    done = 0
    rows = []
    for distance in args.depth_cm:
        scene, arms, hand = trial_scene(
            distance,
            args.shift_left_cm,
            args.dual,
            configure=configure_direct_clamps if args.direct_clamp else None,
            near_wall_shift_cm=args.near_wall_inward_cm,
            right_wall_shift_cm=args.right_wall_outward_cm,
        )
        successes = []
        images_saved = set()
        camera_faces = None
        try:
            if args.dual and args.render:
                done += 1
                print(f"progress {done}/{total}", flush=True)
                camera_dir = args.output_dir / f"camera_{distance:g}cm"
                camera_dir.mkdir(exist_ok=True)
                camera_faces = capture_dual(scene, camera_dir)
            for slot in args.slots:
                done += 1
                print(f"progress {done}/{total}", flush=True)
                tile = hand[slot - 1]
                preferred = (
                    "right" if args.dual and scene.tile_pose(tile)[1] < 0 else "left"
                )
                order = [preferred, *[side for side in arms if side != preferred]]
                attempts = []
                for side in order:
                    stem = f"lift_{distance:g}cm"
                    if args.dual:
                        stem += "_" + side
                    output = (
                        args.output_dir / (stem + ".png")
                        if args.render and stem not in images_saved
                        else None
                    )
                    result = run_trial(
                        scene,
                        arms[side],
                        tile,
                        output,
                        args.tilts,
                        approach_height=args.approach_height_cm / 100,
                    )
                    attempts.extend(
                        {"arm": side, **attempt} for attempt in result["attempts"]
                    )
                    if result["success"]:
                        images_saved.add(stem)
                        break
                successes.append(
                    {
                        "slot": slot,
                        "tile": scene.config["tile_identities"][tile],
                        "success": result["success"],
                        "arm": side if result["success"] else None,
                        "attempts": attempts,
                    }
                )
                print(
                    f"{distance:g} cm slot {slot}: " + json.dumps(successes[-1]),
                    flush=True,
                )
        finally:
            scene.close()
        rows.append(
            {"row_cm": distance, "results": successes, "camera_faces": camera_faces}
        )
        (args.output_dir / "report.json").write_text(
            json.dumps(
                {
                    "base_cm_left_of_midpoint": 17,
                    "base_cm_right_of_midpoint": 17 if args.dual else None,
                    "direct_clamp": args.direct_clamp,
                    "near_wall_inward_cm": args.near_wall_inward_cm,
                    "right_wall_outward_cm": args.right_wall_outward_cm,
                    "approach_height_cm": args.approach_height_cm,
                    "row_midpoint_left_cm": args.shift_left_cm,
                    "passes": {
                        str(row["row_cm"]): [
                            r["slot"] for r in row["results"] if r["success"]
                        ]
                        for row in rows
                    },
                    "rows": rows,
                },
                indent=2,
            )
            + "\n"
        )


if __name__ == "__main__":
    main()
