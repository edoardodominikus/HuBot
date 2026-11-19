"""Playing snapshot on the 55 cm LACK, viewed from the robot seat."""

import json
from collections import Counter
from pathlib import Path

import cv2
import mujoco
import numpy as np
import yaml
from scipy.spatial.transform import Rotation

from xlerobot_mahjong.layouts import tile_set
from xlerobot_mahjong.perception import CameraCalibration
from xlerobot_mahjong.robot import ArmController
from xlerobot_mahjong.scene import ROOT, Scene


def load_player_fixture():
    from demos.lack_setup import camera_toward, load_fixture

    config = load_fixture()
    settings = yaml.safe_load((ROOT / "configs/lack_player.yaml").read_text())
    offset = settings["clamp_offset_y"]
    config["robot"]["mounts"]["left"][1] += offset
    for part in config["mount_preview"]:
        part["pos"][1] += offset
    config["camera_park_joints"] = settings["camera_park_joints"]
    w, length, h = config["tile_size"]
    pitch = w + settings["tile_gap"]
    deck = tile_set(flowers=False)
    rng = np.random.default_rng(config["seed"])
    placements = []

    def place(tile, zone, xyz, rotation):
        pose = [*xyz, *np.roll(rotation.as_quat(), 1).tolist()]
        placements.append({"tile_type": tile, "zone": zone, "pose": pose})

    # Local +z faces the seat, local +y points up, local +x is camera right.
    upright = Rotation.from_matrix([[0, 0, -1], [-1, 0, 0], [0, 1, 0]])
    for i, tile in enumerate(settings["hand"]):
        deck.remove(tile)
        y = ((len(settings["hand"]) - 1) / 2 - i) * pitch
        place(tile, "robot_hand", [settings["hand_x"], y, length / 2 + 0.0002], upright)
    deck.remove(settings["discard_type"])
    place(
        settings["discard_type"],
        "discard",
        [*settings["discard_xy"], h / 2 + 0.0002],
        Rotation.from_euler("z", -np.pi / 2),
    )

    rng.shuffle(deck)
    for seat in range(1, 4):
        turn = Rotation.from_euler("z", seat * np.pi / 2)
        for i in range(13):
            xyz = turn.apply([-0.233, (i - 6) * pitch, length / 2 + 0.0002])
            place(deck.pop(), "other_hand", xyz.tolist(), turn * upright)

    down = Rotation.from_euler("x", np.pi)
    for wall in settings["walls"]:
        along_x = wall["axis"] == "x"
        rotation = down if along_x else Rotation.from_euler("z", np.pi / 2) * down
        for j in range(wall["stacks"]):
            along = wall["start"] + j * pitch
            xy = [along, wall["fixed"]] if along_x else [wall["fixed"], along]
            for level in range(2):
                place(deck.pop(), "wall", [*xy, (level + 0.5) * h + 0.0002], rotation)
                if "name" in wall:
                    placements[-1]["wall_name"] = wall["name"]
    place(
        deck.pop(),
        "wall",
        [*settings["wall_end_xy"], h / 2 + 0.0002],
        Rotation.from_euler("z", np.pi / 2) * down,
    )
    if deck:
        raise ValueError(f"The player fixture leaves {len(deck)} tiles unused")

    config.update(
        timestep=0.001,
        count=len(placements),
        tile_identities=[p["tile_type"] for p in placements],
        tile_poses=[p["pose"] for p in placements],
        player_placements=placements,
        rgbd=settings["rgbd"],
    )
    camera = settings["rgbd"]
    config["camera_overrides"]["rgbd"] = camera_toward(
        camera["position"], camera["target"], camera["vertical_fov"]
    )
    return config


def face_visibility(scene, calibration, segmentation, depth):
    half_w, half_l, half_h = np.array(scene.config["tile_size"]) / 2
    local_face = np.array(
        [
            [x * half_w * 0.98, y * half_l * 0.98, half_h + 0.0002]
            for x, y in [(-1, -1), (1, -1), (1, 1), (-1, 1)]
        ]
    )
    height, width = segmentation.shape[:2]
    faces = []
    for i, p in enumerate(scene.config["player_placements"]):
        if p["zone"] != "robot_hand":
            continue
        body = scene.data.body(f"tile_{i}")
        world_face = local_face @ body.xmat.reshape(3, 3).T + body.xpos
        corners = calibration.world_to_pixel(world_face)
        mask = np.zeros((height, width), dtype=np.uint8)
        cv2.fillConvexPoly(mask, np.rint(corners).astype(np.int32), 1)
        face_geom = scene.model.geom(f"tile_{i}_face").id
        visible = (segmentation[:, :, 0] == face_geom) & (
            segmentation[:, :, 1] == mujoco.mjtObj.mjOBJ_GEOM
        )
        fully_in_frame = bool(
            np.all(corners >= 0) and np.all(corners < [width, height])
        )
        faces.append(
            {
                "tile_type": p["tile_type"],
                "visible_fraction": min(
                    1.0, float(visible.sum()) / max(1, int(mask.sum()))
                ),
                "fully_in_frame": fully_in_frame,
                "projected_width_px": float(np.linalg.norm(corners[1] - corners[0])),
                "median_depth_m": float(np.median(depth[visible]))
                if visible.any()
                else None,
            }
        )
    return faces


def render_player(out):
    from demos.lack_setup import save_overview, save_rgb

    print("progress 1/3", flush=True)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    config = load_player_fixture()
    scene = Scene(config, arms=1)
    # Avoid mixed ID colors in segmentation.
    scene.model.vis.quality.offsamples = 0
    try:
        scene.step(0.5)
        print("progress 2/3", flush=True)
        camera = config["rgbd"]
        width, height = camera["width"], camera["height"]
        save_rgb(out / "player_at_home.png", scene.rgb("rgbd", width, height))
        arm = ArmController(scene)
        arm.move_joints(config["camera_park_joints"], 1.5)
        scene.step(0.25)
        color, depth = scene.rgbd("rgbd", width, height)
        save_rgb(out / "player_rgb.png", color)
        np.save(out / "player_depth_m.npy", depth)
        preview = np.uint8(np.clip((0.80 - depth) / 0.55, 0, 1) * 255)
        if not cv2.imwrite(
            str(out / "player_depth_preview.png"),
            cv2.applyColorMap(preview, cv2.COLORMAP_VIRIDIS),
        ):
            raise RuntimeError("Could not write player depth preview")

        print("progress 3/3", flush=True)
        calibration = CameraCalibration.from_mujoco(
            scene.model, scene.data, "rgbd", width, height
        )
        scene.renderer.enable_segmentation_rendering()
        try:
            faces = face_visibility(scene, calibration, scene.renderer.render(), depth)
        finally:
            scene.renderer.disable_segmentation_rendering()
        save_overview(scene, out / "setup.png")
        drift = np.linalg.norm(
            np.array([scene.tile_pose(i)[:3] for i in range(config["count"])])
            - np.array(config["tile_poses"])[:, :3],
            axis=1,
        )
        report = {
            "layout": "13 tile playing snapshot",
            "tile_counts": dict(
                Counter(p["zone"] for p in config["player_placements"])
            ),
            "lens_m_above_table": camera["position"][2],
            "lens_m_behind_robot_edge": -camera["position"][0]
            - config["table_size"][0] / 2,
            "lens_y_m": camera["position"][1],
            "arm_base_m": config["robot"]["mounts"]["left"],
            "look_down_deg": float(
                np.rad2deg(np.arcsin(-calibration.world_from_camera[2, 2]))
            ),
            "image_size_px": [width, height],
            "intrinsic": calibration.intrinsic.tolist(),
            "world_from_camera": calibration.world_from_camera.tolist(),
            "hand_faces": faces,
            "max_tile_drift_m": float(drift.max()),
            "outside_table": scene.outside_workspace(),
            "success": (
                all(
                    f["fully_in_frame"] and f["visible_fraction"] >= 0.85 for f in faces
                )
                and not scene.outside_workspace()
                and float(drift.max()) < 0.003
            ),
        }
        (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report, indent=2), flush=True)
        return 0 if report["success"] else 1
    finally:
        scene.close()
