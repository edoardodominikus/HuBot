"""Preview the measured LACK fixture and exercise one contact based relocation."""

import argparse
import json
from itertools import product
from pathlib import Path

import cv2
import numpy as np
import yaml

from xlerobot_mahjong.manipulation import MujocoRobotBackend, OraclePerception
from xlerobot_mahjong.perception import CameraCalibration
from xlerobot_mahjong.scene import ROOT, Scene


def camera_toward(position, target, fovy):
    backward = np.array(position, float) - target
    backward /= np.linalg.norm(backward)
    right = np.cross([0, 0, 1], backward)
    right /= np.linalg.norm(right)
    up = np.cross(backward, right)
    return {"pos": list(position), "xyaxes": np.r_[right, up].tolist(), "fovy": fovy}


def load_fixture():
    config = yaml.safe_load((ROOT / "configs/simulation.yaml").read_text())
    config.update(yaml.safe_load((ROOT / "configs/lack_single_arm.yaml").read_text()))
    config["camera_overrides"]["setup_view"] = camera_toward(
        [-0.92, -1.03, 0.60], [-0.02, 0, 0.035], 45
    )
    config["camera_overrides"]["tile_detail"] = camera_toward(
        [-0.14, -0.17, 0.083], [-0.125, 0, 0.006], 22
    )
    return config


def save_rgb(path, image):
    if not cv2.imwrite(str(path), cv2.cvtColor(image, cv2.COLOR_RGB2BGR)):
        raise RuntimeError(f"Could not write {path}")


def capture_rgbd(scene, out):
    cfg = scene.config
    width, height = (cfg["rgbd"][k] for k in ("width", "height"))
    color, depth = scene.rgbd("rgbd", width, height)
    calibration = CameraCalibration.from_mujoco(
        scene.model, scene.data, "rgbd", width, height
    )
    bounds = np.array(cfg["rgbd"]["workspace_xy"])
    xmin, ymin = bounds[0]
    xmax, ymax = bounds[1]
    corners = [
        [x, y, 0] for x, y in [(xmin, ymin), (xmax, ymin), (xmax, ymax), (xmin, ymax)]
    ]
    uv = calibration.world_to_pixel(corners)
    margin = float(
        min(
            uv[:, 0].min(),
            uv[:, 1].min(),
            width - 1 - uv[:, 0].max(),
            height - 1 - uv[:, 1].max(),
        )
    )
    camera_position = calibration.world_from_camera[:3, 3]
    optical_axis = calibration.world_from_camera[:3, 2]
    camera_depth = float(-camera_position @ optical_axis)
    depth_errors = []
    face_width_px = []
    for i in range(cfg["count"]):
        center = scene.tile_pose(i)[:3]
        top = center + [0, 0, cfg["tile_size"][2] / 2 + 0.0002]
        x, y = np.rint(calibration.world_to_pixel(top)[0]).astype(int)
        if not (0 <= x < width and 0 <= y < height):
            depth_errors.append(None)
            face_width_px.append(None)
            continue
        depth_errors.append(
            abs(float((top - camera_position) @ optical_axis) - float(depth[y, x]))
        )
        half_width = np.array([cfg["tile_size"][0] / 2, 0, 0])
        edge_a, edge_b = calibration.world_to_pixel(
            [top - half_width, top + half_width]
        )
        face_width_px.append(float(np.linalg.norm(edge_b - edge_a)))

    save_rgb(out / "camera_rgb.png", color)
    preview = color.copy()
    cv2.polylines(preview, [np.rint(uv).astype(np.int32)], True, (20, 128, 212), 2)
    x, y = np.rint(uv.min(axis=0)).astype(int)
    cv2.putText(
        preview,
        "Camera work area",
        (x, y - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (20, 100, 180),
        2,
        cv2.LINE_AA,
    )
    save_rgb(out / "camera_coverage.png", preview)
    np.save(out / "depth_m.npy", depth)
    depth_mm = np.rint(np.clip(depth * 1000, 0, 65535)).astype(np.uint16)
    if not cv2.imwrite(str(out / "depth_mm.png"), depth_mm):
        raise RuntimeError("Could not save metric depth PNG")
    depth_colors = np.uint8(np.clip((camera_depth - depth) / 0.055, 0, 1) * 255)
    cv2.imwrite(
        str(out / "depth_preview.png"),
        cv2.applyColorMap(depth_colors, cv2.COLORMAP_VIRIDIS),
    )
    fov = np.rad2deg(
        2 * np.arctan(np.array([width, height]) / (2 * calibration.intrinsic[0, 0]))
    )
    footprint = calibration.pixel_to_plane(
        list(product([0, width - 1], [0, height - 1]))
    )[:, :2]
    return {
        "intrinsic": calibration.intrinsic.tolist(),
        "world_from_camera": calibration.world_from_camera.tolist(),
        "horizontal_vertical_fov_deg": fov.tolist(),
        "image_size_px": [width, height],
        "camera_footprint_xy_m": np.ptp(footprint, axis=0).tolist(),
        "work_area_margin_px": margin,
        "tile_face_width_px": face_width_px,
        "visible_tile_center_depth_errors_m": depth_errors,
        "success": bool(
            margin > 0 and all(e is not None and e < 0.001 for e in depth_errors)
        ),
    }


def save_overview(scene, path):
    width, height = 960, 720
    image = scene.rgb("setup_view", width, height)
    calibration = CameraCalibration.from_mujoco(
        scene.model, scene.data, "setup_view", width, height
    )
    lens = scene.data.camera("rgbd").xpos.copy()
    camera = scene.model.camera("rgbd").id
    direction = -scene.data.cam_xmat[camera].reshape(3, 3)[:, 2]
    aimed_at = lens - direction * (lens[2] / direction[2])
    start, end = np.rint(calibration.world_to_pixel([lens, aimed_at])).astype(int)
    cv2.arrowedLine(image, start, end, (30, 178, 242), 2, cv2.LINE_AA, tipLength=0.04)
    cv2.circle(image, start, 7, (30, 178, 242), -1, cv2.LINE_AA)
    cv2.putText(
        image,
        "Proposed RGB-D lens",
        start + [14, 0],
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (64, 200, 255),
        2,
        cv2.LINE_AA,
    )
    save_rgb(path, image)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--layout", choices=("workbench", "player"), default="workbench"
    )
    parser.add_argument("--preview-only", action="store_true")
    args = parser.parse_args()
    if args.layout == "player":
        from demos.lack_player import render_player

        return render_player(args.output_dir or Path("outputs/lack_player_setup"))
    total = 2 if args.preview_only else 3
    print(f"progress 1/{total}", flush=True)
    cfg = load_fixture()
    out = args.output_dir or Path("outputs/lack_setup")
    out.mkdir(parents=True, exist_ok=True)
    scene = Scene(cfg, arms=1)
    try:
        backend = MujocoRobotBackend(scene)
        scene.step(0.5)
        print(f"progress 2/{total}", flush=True)
        width, height = (cfg["rgbd"][k] for k in ("width", "height"))
        save_rgb(out / "camera_at_home.png", scene.rgb("rgbd", width, height))
        backend.arm.move_joints(cfg["camera_park_joints"], 1.5)
        scene.step(0.25)
        report = {
            "table_size_m": cfg["table_size"],
            "table_height_m": cfg["table_height"],
            "tile_size_m": cfg["tile_size"],
            "arm_base_m": cfg["robot"]["mounts"]["left"],
            "clamp_nominal_inches": cfg["clamp_nominal_inches"],
            "photo_textured_faces": [
                tile_type
                for tile_type in cfg["tile_identities"]
                if (ROOT / cfg["tile_photo_dir"] / f"{tile_type}.png").is_file()
            ],
            "camera": capture_rgbd(scene, out),
        }
        save_overview(scene, out / "setup.png")
        save_rgb(out / "tile_detail.png", scene.rgb("tile_detail", 640, 480))

        if not args.preview_only:
            print("progress 3/3", flush=True)
            tile, *bystanders = OraclePerception(scene).observe()
            try:
                report["pick_place"] = backend.pick_place(
                    tile, cfg["relocation_target"]
                )
                backend.arm.move_joints(cfg["camera_park_joints"], 1.5)
                scene.step(0.25)
            except ValueError as exc:
                report["pick_place"] = {"placement_success": False, "error": str(exc)}
            report["pick_place"]["max_bystander_displacement_m"] = max(
                float(
                    np.linalg.norm(scene.tile_pose(other.identity)[:3] - other.position)
                )
                for other in bystanders
            )
            save_rgb(out / "after.png", scene.rgb("rgbd", width, height))

        pick = report.get("pick_place")
        report["success"] = report["camera"]["success"] and (
            pick is None
            or (
                pick["placement_success"]
                and pick["forbidden_collision_steps"] == 0
                and pick["joint_limit_violation_steps"] == 0
                and pick["max_bystander_displacement_m"] < 0.002
            )
        )
        (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report, indent=2), flush=True)
        return 0 if report["success"] else 1
    finally:
        scene.close()


if __name__ == "__main__":
    raise SystemExit(main())
