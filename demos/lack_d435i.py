"""Show the nominal RealSense and Benro rig at the dual arm LACK."""

import argparse
import json
from pathlib import Path

import cv2
import mujoco
import numpy as np
import yaml

from demos.lack_clamps import configure_direct_clamps, measure_base_alignment
from demos.lack_player import face_visibility
from demos.lack_setup import camera_toward, save_rgb
from demos.lack_upright_grip import trial_scene
from xlerobot_mahjong.depth_alignment import (
    align_to_rgb,
    deproject_valid,
    stereo_visible,
)
from xlerobot_mahjong.perception import CameraCalibration
from xlerobot_mahjong.scene import ROOT


def configure_rig(scene_cfg, rig):
    rgb_pos = np.array(rig["rgb_position_m"])
    camera = camera_toward(rgb_pos, rig["aim_m"], rig["rgb"]["vertical_fov_deg"])
    right, up = np.array(camera["xyaxes"]).reshape(2, 3)
    forward = -np.cross(right, up)
    left_ir = rgb_pos + rig["depth"]["rgb_offset_left_m"] * right
    right_ir = left_ir + rig["depth"]["stereo_baseline_m"] * right
    depth_camera = dict(xyaxes=camera["xyaxes"], fovy=rig["depth"]["vertical_fov_deg"])
    housing_center = rgb_pos + 0.0325 * right - 0.0149 * forward
    scene_cfg["camera_overrides"].update(
        rgbd=camera,
        d435i_ir_left=dict(depth_camera, pos=left_ir.tolist()),
        d435i_ir_right=dict(depth_camera, pos=right_ir.tolist()),
        rig_overview=camera_toward([-0.95, -0.95, 0.62], [-0.17, 0, -0.10], 50),
        rig_camera_detail=camera_toward(
            housing_center + [0.40, -0.15, -0.10],
            housing_center - [0, 0, 0.025],
            23,
        ),
        base_alignment={
            "pos": [-scene_cfg["table_size"][0] / 2 + 0.06, 0, 0.7],
            "xyaxes": [0, -1, 0, 1, 0, 0],
            "orthographic": "true",
            "fovy": 0.4,
        },
        clamp_detail=camera_toward([-0.55, -0.10, 0.045], [-0.27, 0.20, -0.055], 34),
        gripper_detail=camera_toward([-0.035, 0.47, 0.155], [-0.16, 0.358, 0.126], 45),
    )

    # Approximate housing and plate at the nominal bottom screw origin.
    mount = housing_center - 0.0125 * up
    rgba_dark = [0.12, 0.15, 0.18, 1]
    rgba_blue = [0.08, 0.32, 0.53, 1]
    rgba_aluminum = [0.66, 0.70, 0.73, 1]
    geoms = []

    def box(name, pos, size, rgba):
        geoms.append(
            dict(
                name=name,
                type="box",
                pos=pos.tolist(),
                size=size,
                xyaxes=camera["xyaxes"],
                rgba=rgba,
            )
        )

    def tube(name, top, bottom, radius, rgba):
        geoms.append(
            dict(
                name=name,
                type="cylinder",
                fromto=np.r_[top, bottom].tolist(),
                size=[radius],
                rgba=rgba,
            )
        )

    box("d435i_housing", mount + 0.0125 * up, [0.045, 0.0125, 0.0125], rgba_aluminum)
    box(
        "d435i_face",
        mount + 0.0125 * up + 0.0126 * forward,
        [0.041, 0.009, 0.001],
        rgba_dark,
    )
    for i, lens in enumerate((rgb_pos, left_ir, right_ir)):
        tube(
            f"d435i_lens_{i}",
            lens - 0.0023 * forward,
            lens - 0.0008 * forward,
            0.003,
            rgba_blue,
        )
    box("benro_qr_plate", mount - 0.004 * up, [0.020, 0.004, 0.0335], rgba_dark)
    head_base = mount - [0, 0, 0.065]
    tube("benro_s2csh_head", mount - 0.009 * up, head_base, 0.024, rgba_dark)
    spider = head_base - [0, 0, 0.12]
    tube("benro_column", head_base, spider, 0.011, rgba_dark)
    tube(
        "benro_leg_crown",
        spider + [0, 0, 0.012],
        spider - [0, 0, 0.012],
        0.024,
        rgba_blue,
    )
    for i, angle in enumerate(np.deg2rad([180, 60, -60])):
        direction = np.array([np.cos(angle), np.sin(angle), 0])
        start = spider + 0.016 * direction
        foot = spider + rig["tripod"]["foot_radius_m"] * direction
        foot[2] = -scene_cfg["table_height"] + 0.010
        ends = np.linspace(start, foot, 5)
        for j, diameter in enumerate(rig["tripod"]["leg_outer_diameters_m"]):
            tube(f"benro_leg_{i}_{j}", ends[j], ends[j + 1], diameter / 2, rgba_dark)
        tube(f"benro_foot_{i}", foot, foot - [0, 0, 0.010], 0.008, rgba_dark)
    scene_cfg["sensor_rig_preview"] = geoms
    configure_direct_clamps(scene_cfg)


def save_depth_preview(path, z):
    valid = np.isfinite(z)
    image = np.zeros(z.shape, dtype=np.uint8)
    image[valid] = np.rint(np.clip((1.0 - z[valid]) / 0.8, 0, 1) * 255).astype(np.uint8)
    colored = cv2.applyColorMap(image, cv2.COLORMAP_VIRIDIS)
    colored[~valid] = 0
    if not cv2.imwrite(str(path), colored):
        raise RuntimeError(f"Could not save {path}")


def create_scene(*, empty=False, rig=None, add_objects=None):
    """Return the parked LACK scene, arm controllers, and indices of the hand tiles.

    The optional add_objects callback receives the MJCF worldbody before compilation.
    """
    if rig is None:
        rig = yaml.safe_load((ROOT / "configs/lack_d435i.yaml").read_text())

    def configure(cfg):
        configure_rig(cfg, rig)
        if empty:
            cfg.update(
                count=0,
                mahjong_faces=False,
                tile_identities=[],
                tile_poses=[],
                player_placements=[],
            )

    scene, arms, hand = trial_scene(
        rig["hand_row_inward_cm"],
        0,
        dual=True,
        configure=configure,
        add_objects=add_objects,
        near_wall_shift_cm=rig["near_wall_shift_cm"],
        right_wall_shift_cm=rig["right_wall_shift_cm"],
    )
    return scene, arms, [] if empty else hand


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--empty", action="store_true", help="Start with an empty table")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    default_output = Path("outputs/lack_empty" if args.empty else "outputs/lack_d435i")
    out = args.output_dir or default_output
    out.mkdir(parents=True, exist_ok=True)
    rig = yaml.safe_load((ROOT / "configs/lack_d435i.yaml").read_text())

    print("progress 1/3", flush=True)
    scene, arms, hand = create_scene(empty=args.empty, rig=rig)
    scene.model.vis.quality.offsamples = 0
    try:
        print("progress 2/3", flush=True)
        dw, dh = rig["depth"]["resolution"]
        rw, rh = rig["rgb"]["resolution"]
        left = scene.depth("d435i_ir_left", dw, dh)
        right = scene.depth("d435i_ir_right", dw, dh)
        left_cal = CameraCalibration.from_mujoco(
            scene.model, scene.data, "d435i_ir_left", dw, dh
        )
        right_cal = CameraCalibration.from_mujoco(
            scene.model, scene.data, "d435i_ir_right", dw, dh
        )
        rgb_cal = CameraCalibration.from_mujoco(scene.model, scene.data, "rgbd", rw, rh)
        y, x, world = deproject_valid(
            left, left_cal, rig["depth"]["min_z_m"], rig["depth"]["max_z_m"]
        )
        common = stereo_visible(world, right, right_cal)
        native = np.full(left.shape, np.nan, dtype=np.float32)
        native[y[common], x[common]] = left[y[common], x[common]]
        aligned = align_to_rgb(world[common], rgb_cal, (rh, rw))
        rgb = scene.rgb("rgbd", rw, rh)
        print("progress 3/3", flush=True)
        faces = []
        if hand:
            scene.renderer.enable_segmentation_rendering()
            try:
                ids = scene.renderer.render()
            finally:
                scene.renderer.disable_segmentation_rendering()

            faces = face_visibility(scene, rgb_cal, ids, aligned)
            for face, tile in zip(faces, hand, strict=True):
                geom = scene.model.geom(f"tile_{tile}_face").id
                pixels = (ids[:, :, 0] == geom) & (ids[:, :, 1] == mujoco.mjtObj.mjOBJ_GEOM)
                valid = aligned[pixels & np.isfinite(aligned)]
                face["valid_depth_fraction"] = float(len(valid) / max(1, pixels.sum()))
                face["median_depth_m"] = float(np.median(valid)) if len(valid) else None
        save_rgb(out / "rgb.png", rgb)
        # Fill light for the exterior views so the tripod and lenses read clearly.
        scene.model.vis.headlight.ambient[:] = 0.35
        save_rgb(out / "rig_overview.png", scene.rgb("rig_overview", 1200, 800))
        save_rgb(out / "camera_detail.png", scene.rgb("rig_camera_detail", 960, 640))
        save_rgb(out / "clamp_detail.png", scene.rgb("clamp_detail", 960, 640))
        save_rgb(out / "base_alignment.png", scene.rgb("base_alignment", 1200, 800))
        save_depth_preview(out / "depth_native.png", native)
        save_depth_preview(out / "depth_aligned.png", aligned)
        np.savez_compressed(out / "depth_m.npz", native=native, aligned_to_rgb=aligned)

        # Show both inner gripping faces after capturing the parked sensor views.
        arm = arms["left"]
        target = scene.data.ctrl[arm.aids].copy()
        target[-1] = 0.38
        arm.move_joints(target, 0.55)
        save_rgb(out / "gripper_detail.png", scene.rgb("gripper_detail", 720, 840))

        report = {
            "rig": rig,
            "arm_bases": {
                side: {
                    "world_xyz_m": (
                        base := scene.data.body(side + "_base").xpos
                    ).tolist(),
                    "planar_distance_from_table_center_m": float(
                        np.linalg.norm(base[:2])
                    ),
                    "inside_player_edge_m": float(
                        base[0] + scene.config["table_size"][0] / 2
                    ),
                    "height_above_floor_m": float(
                        base[2] + scene.config["table_height"]
                    ),
                    "shoulder_pan_axis_xy_m": scene.data.xanchor[
                        scene.model.joint(side + "_shoulder_pan").id, :2
                    ].tolist(),
                    **measure_base_alignment(scene.model, scene.data, side),
                }
                for side in ("left", "right")
            },
            "clamp_preview": "G screw clamp around the stock arm flange. The flange rear is flush with the player edge. Clamp dimensions are approximate.",
            "camera_calibration": {
                name: {
                    "intrinsic": cal.intrinsic.tolist(),
                    "world_from_camera": cal.world_from_camera.tolist(),
                }
                for name, cal in (
                    ("rgb", rgb_cal),
                    ("ir_left", left_cal),
                    ("ir_right", right_cal),
                )
            },
            "hand_faces": faces,
            "success": all(
                f["fully_in_frame"]
                and f["visible_fraction"] >= 0.85
                and f["valid_depth_fraction"] >= 0.65
                for f in faces
            ),
        }
        (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report, indent=2), flush=True)
        return 0 if report["success"] else 1
    finally:
        scene.close()


if __name__ == "__main__":
    raise SystemExit(main())
