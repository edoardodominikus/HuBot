"""Offline MuJoCo visibility search with the D435i fixed. No hardware interface."""

import json
from itertools import product

import cv2
import mujoco
import numpy as np
from engine.match import start_hand

from demos.player_cameras import PLAYER_BUFFER, PLAYER_CAMERA, ROOT, PlayerCameras, ft
from scripts.audit_player_geometry import coverage
from xlerobot_mahjong.perception import CameraCalibration
from xlerobot_mahjong.player_table import PlayerTable
from xlerobot_mahjong.table_slots import dealer_draws

OUT = ROOT / "outputs/player_park"


def calibration(c):
    cal = CameraCalibration.from_mujoco(
        c.scene.model, c.scene.data, PLAYER_CAMERA, *c.render_size
    )
    cal.intrinsic = c.rgb_intrinsic
    return cal


def geometry(c, shift=None):
    cal = calibration(c)
    if shift is not None:
        cal.world_from_camera[:3, 3] += shift
    return coverage(
        c,
        cal.world_from_camera[:3, 3],
        lambda p: cal.world_to_pixel([p])[0],
        c.rgb_size,
    )


def distal_geoms(m):
    return np.array(
        [
            i
            for i, b in enumerate(m.geom_bodyid)
            if m.geom_contype[i]
            and m.body(b).name.startswith(
                (
                    "left_wrist",
                    "left_lower_arm",
                    "left_gripper",
                    "left_moving",
                    "left_camera",
                )
            )
        ]
    )


def bounds(m, d, idx):
    rot = d.geom_xmat[idx].reshape(-1, 3, 3)
    centers = d.geom_xpos[idx] + (rot @ m.geom_aabb[idx, :3, None]).squeeze(-1)
    extents = (abs(rot) @ m.geom_aabb[idx, 3:, None]).squeeze(-1)
    return (centers - extents).min(axis=0), (centers + extents).max(axis=0)


def blocked_targets(c):
    m, d = c.scene.model, c.scene.data
    cal = calibration(c)
    origin = cal.world_from_camera[:3, 3]
    # Seed 24 after the dealer draw leaves one tile on the first stack.
    targets = {
        f"wall{i}": (*pose[:2], (0.0143 if i == 0 else 0.0283))
        for i, pose in enumerate(c.stacks)
    }
    targets.update(flip=(*ft.FLIP_SPOT, 0.014), buffer=(*PLAYER_BUFFER, 0.014))
    groups = np.array([1, 1, 1, 0, 0, 0], np.uint8)
    hit = np.zeros(1, np.int32)
    for name, p in targets.items():
        for delta in (0, 0.005, -0.005):
            point = np.array(p) + [0, delta, 0]
            pixel = cal.world_to_pixel([point])[0]
            ray = point - origin
            length = np.linalg.norm(ray)
            dist = mujoco.mj_ray(m, d, origin, ray / length, groups, 1, -1, hit)
            if (
                min(pixel) < 0
                or max(pixel / c.rgb_size) >= 1
                or 0 <= dist < length - 0.001
            ):
                yield name
                break


def search(c):
    m, d = c.scene.model, c.scene.data
    arm = c.arms["left"]
    start = c.parks["left"]
    idx = distal_geoms(m)
    moving = np.array([m.body(i).name.startswith("left_") for i in range(m.nbody)])

    def set_pose(q):
        d.qpos[arm.qadr] = q
        mujoco.mj_forward(m, d)
        return bounds(m, d, idx)

    def collision():
        return np.any(moving[m.geom_bodyid[d.contact.geom]])

    def path(q):
        low = 1.0
        for pose in np.linspace(start, q, 61):
            lo, hi = set_pose(pose)
            low = min(low, lo[2])
            if collision() or low < 0.06 or hi[1] > 0.275:
                return None
        return low

    valid = []
    n = 0
    # Shoulder pan, shoulder lift, elbow and wrist flexion in radians.
    for angles in product(
        np.arange(-0.65, -1.81, -0.1),
        np.arange(-0.75, 0.06, 0.1),
        np.arange(-1.5, 1.51, 0.2),
        np.arange(-0.6, 1.61, 0.2),
    ):
        n += 1
        q = np.r_[np.round(angles, 3), start[4:]]
        if np.min(np.minimum(q - arm.limits[:, 0], arm.limits[:, 1] - q)) < 0.04:
            continue
        lo, hi = set_pose(q)
        if (
            lo[2] < 0.080
            or hi[1] > 0.265
            or lo[1] < 0.005
            or lo[0] < -0.34
            or collision()
        ):
            continue
        # Prioritize short transitions and a compact arm, not long horizontal holds.
        reach = np.linalg.norm(d.site_xpos[arm.site, :2] - d.body("left_base").xpos[:2])
        cost = np.linalg.norm(q - start) + 3 * reach
        valid.append((cost, q, reach))
    print(n, len(valid), flush=True)
    finalists = []
    cal = calibration(c)
    origin = cal.world_from_camera[:3, 3]
    tested = 0
    # Test the extremities with lens uncertainty and with the raw marker pose.
    # This avoids picking a pose that just grazes the last tile.
    stress = origin + np.array(
        [[0, 0.010, 0], [-0.026, 0.0013, 0], [0, 0, -0.010], [0, 0, 0.010]]
    )
    groups = np.array([1, 1, 1, 0, 0, 0], np.uint8)

    def clear_edges():
        for eye in stress:
            for z in (0.001, 0.015, 0.029):
                ray = np.array([-0.111, 0.194, z]) - eye
                length = np.linalg.norm(ray)
                dist = mujoco.mj_ray(m, d, eye, ray / length, groups, 1, -1, hit)
                if 0 <= dist < length - 0.001:
                    return False
        return True

    for cost, q, reach in sorted(valid, key=lambda row: row[0]):
        set_pose(q)
        # Cheap rejection at the most occluded slot before the full ray test.
        hit = np.zeros(1, np.int32)
        ray = np.array([-0.111, 0.193, 0.002]) - origin
        length = np.linalg.norm(ray)
        t = mujoco.mj_ray(
            m,
            d,
            origin,
            ray / length,
            np.array([1, 1, 1, 0, 0, 0], np.uint8),
            1,
            -1,
            hit,
        )
        if 0 <= t < length - 0.001:
            continue
        if not clear_edges() or any(blocked_targets(c)) or geometry(c)[1]:
            continue
        tested += 1
        low = path(q)
        if low is None:
            continue
        finalists.append(
            dict(q=q.tolist(), cost=cost, reach_mm=reach * 1000, path_low_mm=low * 1000)
        )
        if len(finalists) >= 12:
            break
    return dict(grid=n, screened=len(valid), paths_tested=tested, finalists=finalists)


def opening(c):
    game = start_hand(PlayerTable().match, 24)
    dealer_draws(game)
    c.arrange(game)
    return game


def compare(q):
    rows = []
    results = {}
    for name, original, pose in [
        ("Measured camera, folded arm", True, None),
        ("Raised camera, folded arm", False, None),
        ("Measured camera, proposed park", True, q),
    ]:
        c = PlayerCameras(profile="measured" if original else "raised")
        try:
            if pose is not None:
                c.parks["left"] = np.array(pose)
            game = opening(c)
            counts, hits = geometry(c)
            views = c.scan_views(game)
            frame = views["hubot_pov"][0]
            rack = views["rack_reader"][0]
            cal = calibration(c)
            center = c.layout.racks[0][8][:3] - [c.layout.half_size[2], 0, 0]
            offset = np.array([0, 0, c.layout.half_size[1]])
            a, b = cal.world_to_pixel([center - offset, center + offset])
            results[name] = dict(
                face_samples=counts,
                worst_slot_samples_with_10mm_translation={
                    f"{sign:+d}{axis}": min(geometry(c, sign * unit * 0.01)[0])
                    for axis, unit in zip("xyz", np.eye(3))
                    for sign in (-1, 1)
                },
                blocked_by=hits,
                blocked_targets=list(blocked_targets(c)),
                visible=c.sensor_views["rack_reader"]["visibility"],
                center_height_px=float(np.linalg.norm(a - b)),
            )
            label = f"{name}    |    {counts.count(81)} / 17 fully sampled faces"
            header = np.full((58, frame.shape[1], 3), 28, np.uint8)
            cv2.putText(
                header,
                label,
                (20, 39),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
            rows.append(np.vstack([header, frame]))
            cv2.imwrite(
                str(OUT / (name.replace(" ", "_").replace(",", "") + ".png")), rack
            )
        finally:
            c.scene.close()
    cv2.imwrite(str(OUT / "comparison.jpg"), np.vstack(rows))
    return results


if __name__ == "__main__":
    c = PlayerCameras(profile="measured")
    try:
        opening(c)
        print(geometry(c), flush=True)
        result = search(c)
        OUT.mkdir(exist_ok=True, parents=True)
        (OUT / "search.json").write_text(json.dumps(result, indent=2))
        print(result["finalists"][:3])
    finally:
        c.scene.close()
    if result["finalists"]:
        profiles = compare(result["finalists"][0]["q"])
        (OUT / "comparison.json").write_text(json.dumps(profiles, indent=2))
