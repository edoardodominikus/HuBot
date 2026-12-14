"""Offline CPU geometry checks for the multiplayer opening. No rendering or devices."""

import json
from collections import Counter

import mujoco
import numpy as np
import yaml
from engine.match import start_hand

from demos.player_cameras import PLAYER_BUFFER, ROOT, PlayerCameras
from scripts.detect_tile import TableView
from xlerobot_mahjong.perception import CameraCalibration
from xlerobot_mahjong.player_table import PlayerTable
from xlerobot_mahjong.table_slots import dealer_draws


def coverage(camera, origin, project, size):
    """Sample the inner face of each slot. Count earlier hits beyond 1 mm tolerance."""
    m, d = camera.scene.model, camera.scene.data
    hit = np.empty(1, np.int32)
    groups = np.array([1, 1, 1, 0, 0, 0], np.uint8)
    blocked = Counter()
    slots = []
    for pose in camera.layout.racks[0]:
        clear = 0
        for y in np.linspace(-0.009, 0.009, 9):
            for z in np.linspace(-0.013, 0.013, 9):
                point = pose[:3] + [-camera.layout.half_size[2], y, z]
                pixel = project(point)
                if np.any(pixel < 0) or np.any(pixel >= size):
                    blocked["outside"] += 1
                    continue
                ray = point - origin
                length = np.linalg.norm(ray)
                distance = mujoco.mj_ray(m, d, origin, ray / length, groups, 1, -1, hit)
                if 0 <= distance < length - 0.001:
                    blocked[m.body(m.geom_bodyid[hit[0]]).name] += 1
                else:
                    clear += 1
        slots.append(clear)
    return slots, dict(blocked)


def audit(camera):
    game = start_hand(PlayerTable().match, 24)
    (move,) = dealer_draws(game)
    ids = camera.arrange(game)
    setup = json.loads((ROOT / "configs/stand_setup.json").read_text())
    path = ROOT / setup["table_calibration"]
    view = TableView(path)
    corrections = yaml.safe_load(
        (ROOT / "configs/real_arm_corrections.yaml").read_text()
    )
    xy = corrections["overhead_to_arm_offset_mm"][f"{path.parent.name}/{path.name}"]
    offset = np.array([*xy, 0.0]) / 1000
    x, y, z = view.calib["camera_position_in_marker_m"]
    origin = np.array([y, -x, z]) + offset
    print("Clear samples per slot out of 81, then blockers")
    print(
        "D435i",
        coverage(
            camera,
            origin,
            lambda p: view.project((p - offset) * 1000),
            view.calib["rgb_size_px"],
        ),
    )

    def report_frame(project):
        def inside(p):
            pixel = project(np.asarray(p))
            return np.all(pixel >= 0) and np.all(pixel < view.calib["rgb_size_px"])

        def corners(r):
            return sum(inside([x, y, 0]) for x in (-r, r) for y in (-r, r))

        print(
            "Table corners, central 432 mm square corners, stack centers in frame",
            corners(0.275),
            corners(0.216),
            sum(inside([*p[:2], 0.028]) for p in camera.stacks),
            "of",
            len(camera.stacks),
        )

    report_frame(lambda p: view.project((p - offset) * 1000))
    m, d = camera.scene.model, camera.scene.data
    for name in ("upright_player", "motion_overview"):
        cal = CameraCalibration.from_mujoco(m, d, name, 960, 720)
        size = [960, 720]
        if name == "upright_player":
            cal.intrinsic = camera.rgb_intrinsic
            size = camera.rgb_size
        print(
            name,
            coverage(
                camera,
                d.cam_xpos[m.camera(name).id],
                lambda p: cal.world_to_pixel([p])[0],
                size,
            ),
        )
    print("Virtual lens translation in mm, worst slot clear samples, total blocked")
    for dy in range(-150, 51, 25):
        for dz in (0, 50, 100):
            shift = np.array([0, dy, dz]) / 1000

            def project(point):
                return view.project((point - offset - shift) * 1000)

            counts, blocked = coverage(
                camera, origin + shift, project, view.calib["rgb_size_px"]
            )
            print(dy, dz, min(counts), sum(blocked.values()))
    for target_x, xs, ys, zs in (
        (0, range(50, 251, 50), (0, -50), (0, 100, 200)),
        (-60, range(100, 201, 25), (-50,), range(0, 301, 50)),
    ):
        print("Aim X mm", target_x, "fully clear rack only, shifts dx dy dz mm")
        for dx in xs:
            for dy in ys:
                for dz in zs:
                    lens = origin + np.array([dx, dy, dz]) / 1000
                    forward = np.array([target_x / 1000, 0, 0]) - lens
                    forward /= np.linalg.norm(forward)
                    right = np.cross(forward, [0, 0, 1])
                    right /= np.linalg.norm(right)
                    matrix = view.K @ np.array(
                        [right, np.cross(forward, right), forward]
                    )

                    def aimed(point):
                        uv = matrix @ (point - lens)
                        return uv[:2] / uv[2]

                    _, blocked = coverage(
                        camera, lens, aimed, view.calib["rgb_size_px"]
                    )
                    if not blocked:
                        print(dx, dy, dz, end=" ")
                        report_frame(aimed)
    tile = ids[move.target]
    source = camera.wall_pose(*move.source[1:])
    camera.scene.set_tile_pose(tile, source)
    buffer = camera.layout.flat_pose(0, PLAYER_BUFFER, face_down=True)
    worst = {}
    lifted = Counter()
    for frame, _ in enumerate(camera.carry("right", tile, source, buffer), 1):
        touching = set()
        for contact in d.contact:
            bodies = [m.body(m.geom_bodyid[g]).name for g in contact.geom]
            if not any(b.startswith("right_") for b in bodies):
                continue
            if f"tile_{tile}" in bodies:
                touching.update(b for b in bodies if b.startswith("right_"))
            key = tuple(sorted(bodies))
            if contact.dist < 0:
                worst[key] = max(worst.get(key, (0, 0)), (-1000 * contact.dist, frame))
        if camera.scene.tile_pose(tile)[2] > source[2] + 0.005:
            lifted[tuple(sorted(touching))] += 1
    print("Elevated frames by contact bodies", lifted)
    print("Target", tile, "frames", frame, "peak overlap mm and frame")
    for pair, (depth, index) in sorted(worst.items()):
        print(*pair, round(depth, 2), index)


if __name__ == "__main__":
    camera = PlayerCameras()
    try:
        audit(camera)
    finally:
        camera.scene.close()
