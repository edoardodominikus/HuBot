"""Compute multiplayer transfer frames in a private copy of the occupied MuJoCo scene."""

from copy import copy

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from demos.flip_tile_sim import OPEN, ft
from demos.lack_taiwanese_turn import TurnFailed
from demos.lack_upright_grip import lift_with_contact
from demos.lack_wall_turn import OperationMonitor, place_held
from demos.left_arm_round import plan_push_path
from scripts.real_arm_model import CPR
from xlerobot_mahjong.robot import ArmController


def axes(pose):
    return Rotation.from_quat(np.roll(pose[3:], -1)).as_matrix()


def transfer(
    camera,
    side,
    tile,
    source,
    target,
    *,
    park_after=True,
    tip=False,
    flip=False,
    placement=None,
):
    scene = copy(camera.scene)
    m = scene.model
    scene.data = d = mujoco.MjData(m)
    d.qpos[:] = camera.scene.data.qpos
    for other in camera.arms.values():
        d.ctrl[other.aids] = d.qpos[other.qadr]
    mujoco.mj_forward(m, d)
    arm = ArmController(scene, side)
    arm.limits[:] = camera.arms[side].limits
    arm.limits[-1, 0] += 0.001
    # Reserve tracking headroom at the wrist stops during the discard push.
    if tip:
        arm.limits[3:5] += [0.001, -0.001]
    base = d.body(side + "_base").xpos[:2]
    radial = source[:2] - base
    radial /= np.linalg.norm(radial)
    standing = abs(axes(source)[2, 1]) > 0.9
    right = side == "right"
    from_flip = standing and source[1] > 0.195
    frames = []
    last = -1.0
    jaws = [m.body(side + s).id for s in ("_gripper", "_moving_jaw_so101_v1")]
    geom = m.geom(f"tile_{tile}_collision").id

    transporting = False

    def touching():
        bodies = m.geom_bodyid[d.contact.geom[:, ::-1][d.contact.geom == geom]]
        return all(j in bodies for j in jaws)

    def capture(stage):
        nonlocal last
        if transporting and stage in ("carry", "lower") and not touching():
            raise ValueError(f"Lost grip during {stage}")
        if not frames and d.time < 0.05:
            return
        # Keep fast contact events visible during playback.
        interval = 0.008 if stage == "tip face up" else 0.050
        if d.time - last >= interval or not frames or frames[-1][0] != stage:
            frames.append((stage, d.qpos.copy()))
            last = d.time

    monitor = OperationMonitor(scene, arm, tile, capture)
    if standing:
        candidates = [(sign, t) for sign in (1, -1) for t in (10, 0, 20, 30)]
    elif right:
        candidates = [(1, 15)]
    else:
        candidates = [(sign, t) for sign in (1, -1) for t in (10, 15, 20, 0)]
    for sign, tilt in candidates:
        angle = np.radians(tilt)
        f = np.r_[np.sin(angle) * radial, -np.cos(angle)]
        close = np.array([float(sign), 0, 0]) if standing else sign * axes(source)[:, 0]
        if from_flip:
            close = -sign * axes(source)[:, 2]
        close -= f * (f @ close)
        close /= np.linalg.norm(close)
        rotation = np.column_stack((f, np.cross(close, f), close))
        site = source[:3] + 0.008 * close
        height_offset = (0.001 if source[2] > 0.014 else 0.003) if right else 0.004
        site[2] = source[2] + height_offset
        if from_flip:
            site = np.r_[source[:2] + close[:2] * 0.008, 0.024]
        elif standing:
            site = np.r_[source[:2] + [sign * 0.006, 0], 0.019]
        grasp = lift_with_contact(
            scene,
            arm,
            tile,
            site,
            rotation,
            0.55 if standing else 0.65,
            round(0.2 / m.opt.timestep),
            approach_height=0.055 if right else 0.070,
            on_step=monitor.step,
            ik_tolerance=0.005,
        )
        if grasp["status"] != "ik_failed":
            break
    if not grasp["success"]:
        raise ValueError(
            f"Pickup failed ({grasp['status']}, drift {monitor.max_drift * 1000:.1f} mm)"
        )
    rotation = axes(target)
    if right:

        def bearing(xy):
            return np.arctan2(*(xy - base)[::-1])

        rotation = Rotation.from_euler(
            "z", bearing(target[:2]) - bearing(source[:2])
        ).as_matrix() @ axes(source)
    transporting = True
    goal = target[:2].copy()
    if tip:
        goal[0] -= 0.024  # Measured fall distance with the ball pads.
        rotation = axes(source)
    if flip:
        # Compensate for the measured release slide on the simulated pads.
        goal += [-0.0018, 0.0056]
    settings = dict(
        center_m=[*goal, 0.018 if standing else 0.009],
        above_m=0.040 if right else 0.050,
        opening_rad=0.42 if standing else 0.48,
        tolerance_m=0.009,
    )
    (placement or place_held)(
        scene,
        arm,
        tile,
        camera.parks[side],
        settings,
        monitor,
        tile_rotation=rotation,
        park_after=park_after and not tip,
    )
    if tip:
        try:
            path, _ = plan_push_path(
                scene, arm, camera.parks[side], tile, d.ctrl[arm.aids].copy()
            )
        except TurnFailed as exc:
            raise ValueError("No reachable discard push") from exc
        for stage, q, seconds in zip(
            ("above discard", "behind tile", "tip face up", "retreat"),
            path,
            (1.0, 0.4, 0.55, 0.35),
            strict=True,
        ):
            q[-1] = arm.limits[-1, 0]
            monitor.move(stage, q, seconds)
        monitor.move("park", camera.parks[side], 1.2)
        monitor.settle(0.3)
        rotation = axes(target)
    end = scene.tile_pose(tile)
    if (
        monitor.arm_arm_steps
        or monitor.arm_table_steps
        or monitor.limit_steps
        or monitor.max_drift > 0.002
    ):
        raise ValueError(
            f"Unsafe placement, neighbor drift {1000 * monitor.max_drift:.1f} mm"
        )
    if (
        np.linalg.norm(end[:3] - target[:3]) > (0.006 if right else 0.004)
        or np.min(np.diag(rotation.T @ axes(end))) < 0.97
    ):
        raise ValueError(
            f"Placement missed by {1000 * np.linalg.norm(end[:3] - target[:3]):.1f} mm or turned"
        )
    if flip:
        axis = -axes(end)[:2, 1]
        try:
            plan = ft.plan_hang(camera.models[side], end[:2], axis, grip_in=0.006)
        except ft.gt.Halt as exc:
            raise ValueError(f"Flip plan failed: {exc}") from exc
        for key, seconds in (("above", 1.0), ("pinch", 1.2)):
            monitor.move("flip " + key, np.r_[plan[key], OPEN], seconds)
        opening = OPEN
        monitor.stage = "pinch"
        while not touching():
            opening -= 0.003
            if opening < arm.limits[-1, 0]:
                raise ValueError("Flip pinch missed")
            d.ctrl[arm.aids[-1]] = opening
            for _ in range(5):
                mujoco.mj_step(m, d)
                monitor.step()
        hold = arm.get_joint_positions()[-1] - 15 / CPR
        monitor.move("secure pinch", np.r_[plan["pinch"], hold], 0.3)
        for prev, q in zip(plan["arc"], plan["arc"][1:]):
            duration = max(0.25, np.max(abs(q - prev)) * CPR / ft.ARC_SPEED)
            monitor.move("black ball hang flip", np.r_[q, hold], duration)
        monitor.settle(0.3)
        monitor.move("release upright", np.r_[plan["arc"][-1], OPEN], 0.5)
        monitor.move("clear upright tile", np.r_[plan["up"], OPEN], 1.0)
        monitor.settle(0.3)
        facing = axes(scene.tile_pose(tile))
        if (
            facing[2, 1] < 0.97
            or facing[0, 2] > -0.97
            or monitor.arm_arm_steps
            or monitor.arm_table_steps
            or monitor.limit_steps
            or monitor.max_drift > 0.002
        ):
            raise ValueError(
                f"Flip failed contact checks, drift {monitor.max_drift * 1000:.1f} mm"
            )
    frames.append(("settle", d.qpos.copy()))
    return frames, grasp


def slide_refill(camera, tiles, goals):
    """Validate a short contiguous rack shift in private physics before playback."""
    scene = copy(camera.scene)
    m = scene.model
    scene.data = d = mujoco.MjData(m)
    d.qpos[:] = camera.scene.data.qpos
    for other in camera.arms.values():
        d.ctrl[other.aids] = d.qpos[other.qadr]
    mujoco.mj_forward(m, d)
    arm = ArmController(scene, "left")
    arm.limits[:] = camera.arms["left"].limits
    arm.limits[-1, 0] += 0.001
    park = camera.parks["left"]
    frames = []
    last = -1.0

    def capture(stage):
        nonlocal last
        if d.time - last >= 0.05:
            frames.append(d.qpos.copy())
            last = d.time

    monitor = OperationMonitor(scene, arm, tiles[-1], capture)
    for tile in tiles[:-1]:
        monitor.tiles.remove(m.body(f"tile_{tile}").id)
    monitor.baseline = d.xpos[monitor.tiles].copy()
    from demos.left_arm_round import jaw_frame

    rot = jaw_frame([1, 0], 0, 0)
    q = park
    # Stay above flat flowers while contacting the end of the standing row.
    for stage, y, z, seconds in [
        ("above", 0.208, 0.065, 1.4),
        ("lower", 0.208, 0.022, 0.8),
        ("slide", 0.175, 0.022, 1.5),
        ("retreat", 0.175, 0.065, 0.8),
    ]:
        q = arm.inverse([-0.104, y, z], rot, seed=q, tolerance=0.004)
        q[-1] = max(-0.15, arm.limits[-1, 0] + 0.002)
        monitor.move(stage, q, seconds)
    monitor.move("park", park, 1.4)
    monitor.settle(0.3)
    errors = []
    for tile, goal in zip(tiles, goals, strict=True):
        end = scene.tile_pose(tile)
        errors.append(float(np.linalg.norm(end[:3] - goal[:3]) * 1000))
        if np.min(np.diag(axes(goal).T @ axes(end))) < 0.97:
            raise ValueError(f"Slide turned tile {tile}")
    metrics = dict(monitor.metrics(), slot_errors_mm=errors)
    if (
        monitor.arm_arm_steps
        or monitor.arm_table_steps
        or monitor.limit_steps
        or monitor.max_drift > 0.002
        or max(errors) > 4
    ):
        raise ValueError(f"Slide rejected {metrics}")
    frames.append(d.qpos.copy())
    return frames, metrics
