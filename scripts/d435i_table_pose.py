"""Measure a D435i RGB pose relative to one flat 4x4 ArUco marker."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from d435i_preview import FPS, RGB_SIZE, capture, find_d435i_stream, read_frame


def color_intrinsics():
    import pyrealsense2 as rs

    devices = [
        device
        for device in rs.context().query_devices()
        if "D435I" in device.get_info(rs.camera_info.name).upper()
    ]
    if len(devices) != 1:
        raise RuntimeError(f"Expected one D435i, found {len(devices)}")
    sensor = devices[0].first_color_sensor()
    for stream in sensor.get_stream_profiles():
        profile = stream.as_video_stream_profile()
        if (profile.width(), profile.height()) != RGB_SIZE:
            continue
        if profile.format() != rs.format.yuyv or profile.fps() != FPS:
            continue
        intrinsics = profile.get_intrinsics()
        matrix = np.array(
            [
                [intrinsics.fx, 0, intrinsics.ppx],
                [0, intrinsics.fy, intrinsics.ppy],
                [0, 0, 1],
            ]
        )
        distortion = np.array(intrinsics.coeffs)
        if np.any(distortion) and intrinsics.model != rs.distortion.brown_conrady:
            raise RuntimeError(f"Unsupported RGB distortion model: {intrinsics.model}")
        return matrix, distortion
    raise RuntimeError("The D435i did not report intrinsics for the preview RGB mode")


def measure(marker_mm, matrix, distortion):
    half = marker_mm / 2000
    # OpenCV IPPE square order: top left, top right, bottom right, bottom left.
    square = np.array(
        [[-half, half, 0], [half, half, 0], [half, -half, 0], [-half, -half, 0]]
    )
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    parameters = cv2.aruco.DetectorParameters()
    parameters.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    detector = cv2.aruco.ArucoDetector(dictionary, parameters)
    samples = []
    with capture(find_d435i_stream("RGB"), RGB_SIZE, "yuyv422", "bgr24") as stream:
        for frame_index in range(31):
            frame = read_frame(stream, (*RGB_SIZE[::-1], 3), "uint8", "RGB")
            if frame_index < 16:
                continue
            corners, ids, _ = detector.detectMarkers(frame)
            if ids is None or np.count_nonzero(ids == 0) != 1:
                continue
            image_points = corners[np.flatnonzero(ids.ravel() == 0)[0]].reshape(4, 2)
            ok, rvec, tvec = cv2.solvePnP(
                square, image_points, matrix, distortion, flags=cv2.SOLVEPNP_IPPE_SQUARE
            )
            if not ok or tvec[2, 0] <= 0:
                continue
            rotation = cv2.Rodrigues(rvec)[0]
            camera = -(rotation.T @ tvec).ravel()
            if camera[2] <= 0:
                continue
            projected = cv2.projectPoints(square, rvec, tvec, matrix, distortion)[0]
            residual = projected.reshape(4, 2) - image_points
            error = float(np.sqrt(np.mean(np.sum(residual**2, axis=1))))
            samples.append((error, rotation, tvec.ravel(), camera, image_points, frame))
    return samples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--marker-mm", type=float, required=True, help="Black square width"
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if not np.isfinite(args.marker_mm) or args.marker_mm <= 0:
        parser.error("--marker-mm must be a finite, positive width")
    try:
        matrix, distortion = color_intrinsics()
        samples = measure(args.marker_mm, matrix, distortion)
        if len(samples) < 8:
            raise RuntimeError(
                f"Marker ID 0 was usable in only {len(samples)} of 15 frames"
            )
        error, rotation, translation, camera, corners, frame = min(
            samples, key=lambda sample: sample[0]
        )
        camera_positions = np.array([sample[3] for sample in samples])
        report = {
            "marker_id": 0,
            "marker_dictionary": "DICT_4X4_50",
            "marker_black_width_mm": args.marker_mm,
            "frame": "Marker center, +X toward its canonical right, +Y toward its top, +Z up",
            "rgb_size_px": RGB_SIZE,
            "camera_matrix": matrix.tolist(),
            "distortion_coefficients": distortion.tolist(),
            "marker_to_camera_rotation": rotation.tolist(),
            "marker_to_camera_translation_m": translation.tolist(),
            "camera_position_in_marker_m": camera.tolist(),
            "marker_corners_px": corners.tolist(),
            "reprojection_rms_px": error,
            "sample_count": len(samples),
            "camera_coordinate_spread_mm": (
                np.ptp(camera_positions, axis=0) * 1000
            ).tolist(),
        }
        args.output_dir.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(args.output_dir / "rgb.png"), frame):
            raise RuntimeError("Could not save the calibrated RGB frame")
        output = args.output_dir / "marker_pose.json"
        output.write_text(json.dumps(report, indent=2) + "\n")
        print(f"Saved {output}. Marker fit {error:.2f} px across the four corners.")
    except (ImportError, OSError, RuntimeError, cv2.error) as exc:
        parser.exit(1, f"D435i pose error: {exc}\n")


if __name__ == "__main__":
    main()
