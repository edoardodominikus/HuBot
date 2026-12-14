"""Measure a D435i RGB pose relative to one flat 4x4 ArUco marker."""

import argparse
import json
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

if __package__:
    from .d435i_preview import FPS, RGB_SIZE, capture, find_d435i_stream, read_frame
else:
    from d435i_preview import FPS, RGB_SIZE, capture, find_d435i_stream, read_frame

ROOT = Path(__file__).resolve().parents[1]
# Project table +X points away from HuBot and +Y points to its left.
TABLE_TO_MARKER = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
FRAMES = 30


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


def saved_intrinsics():
    setup = json.loads((ROOT / "configs/stand_setup.json").read_text())
    path = ROOT / setup["table_calibration"]
    saved = json.loads(path.read_text())
    if tuple(saved["rgb_size_px"]) != RGB_SIZE:
        raise RuntimeError("Saved RGB resolution differs from the D435i capture mode.")
    return (
        np.array(saved["camera_matrix"], float),
        np.array(saved["distortion_coefficients"], float),
        str(path),
    )


def fit(points, marker_mm, matrix, distortion):
    half = marker_mm / 2000
    square = np.array(
        [[-half, half, 0], [half, half, 0], [half, -half, 0], [-half, -half, 0]]
    )
    ok, rvec, tvec = cv2.solvePnP(
        square, points, matrix, distortion, flags=cv2.SOLVEPNP_IPPE_SQUARE
    )
    if not ok:
        return None
    rotation = cv2.Rodrigues(rvec)[0]
    camera = -(rotation.T @ tvec).ravel()
    projected = cv2.projectPoints(square, rvec, tvec, matrix, distortion)[0].reshape(
        4, 2
    )
    rms = float(np.sqrt(np.mean(np.sum((projected - points) ** 2, axis=1))))
    if not (
        camera[2] > 0 and tvec[2, 0] > 0 and np.isfinite(camera).all() and rms <= 1.0
    ):
        return None
    return rms, rotation, tvec.ravel(), camera


def live_frames():
    with capture(find_d435i_stream("RGB"), RGB_SIZE, "yuyv422", "bgr24") as stream:
        for i in range(16 + FRAMES):
            image = read_frame(stream, (*RGB_SIZE[::-1], 3), "uint8", "RGB")
            if i >= 16:
                yield image


def estimate(frames, marker_mm, matrix, distortion, *, offline=False, printed=False):
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    detector = cv2.aruco.ArucoDetector(dictionary, params)
    samples = []
    for frame in frames:
        if frame is None or frame.shape[:2] != RGB_SIZE[::-1]:
            raise RuntimeError("Expected a readable 1280 by 720 RGB image.")
        # Suppress lighter printed grid lines only during marker discovery.
        # Fit the actual corners on the original intensity image.
        if printed:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            search = cv2.threshold(gray, 70, 255, cv2.THRESH_BINARY)[1]
        else:
            search = frame
        corners, ids, _ = detector.detectMarkers(search)
        if ids is None or np.count_nonzero(ids == 0) != 1:
            continue
        square = corners[np.flatnonzero(ids.ravel() == 0)[0]]
        if printed:
            cv2.cornerSubPix(gray, square, (4, 4), (-1, -1),
                             (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
        points = square.reshape(4, 2).astype(float)
        pose = fit(points, marker_mm, matrix, distortion)
        if pose is not None:
            samples.append((points, pose[3], frame))
    if len(samples) < (1 if offline else 20):
        raise RuntimeError(
            f"Only {len(samples)} usable frames. Check marker ID 0, lighting and all four corners."
        )
    points, cameras, images = zip(*samples)
    corners = np.median(points, axis=0)
    pose = fit(corners, marker_mm, matrix, distortion)
    if pose is None:
        raise RuntimeError(
            "Median marker fit failed. Check marker flatness and camera focus."
        )
    error, rotation, translation, camera = pose
    spread = np.ptp(cameras, axis=0) * 1000
    jitter = float(np.max(np.linalg.norm(points - corners, axis=2)))
    if spread.max() > 5 or jitter > 2:
        raise RuntimeError(
            f"Unstable pose (spread {spread.max():.1f} mm, corner shift {jitter:.1f} px). Lock the mount and repeat."
        )
    frame = images[np.argmin(np.linalg.norm(points - corners, axis=(1, 2)))]
    table_rotation = rotation @ TABLE_TO_MARKER
    forward = table_rotation[2]
    report = dict(
        printed_grid=printed,
        marker_id=0,
        marker_dictionary="DICT_4X4_50",
        marker_black_width_mm=marker_mm,
        frame="Marker center, +X toward its canonical right, +Y toward its top, +Z up",
        rgb_size_px=RGB_SIZE,
        camera_matrix=matrix.tolist(),
        distortion_coefficients=distortion.tolist(),
        marker_to_camera_rotation=rotation.tolist(),
        marker_to_camera_translation_m=translation.tolist(),
        camera_position_in_marker_m=camera.tolist(),
        camera_position_in_table_m=(TABLE_TO_MARKER.T @ camera).tolist(),
        camera_to_table_rotation=table_rotation.T.tolist(),
        downward_angle_deg=float(np.degrees(np.arcsin(np.clip(-forward[2], -1, 1)))),
        yaw_deg=float(np.degrees(np.arctan2(forward[1], forward[0]))),
        marker_corners_px=corners.tolist(),
        reprojection_rms_px=error,
        sample_count=len(samples),
        camera_coordinate_spread_mm=spread.tolist(),
        max_corner_shift_px=jitter,
        offline_preview=offline,
        arm_offset_verified=False,
    )
    return report, frame


def overlay(frame, report):
    image = frame.copy()

    def project(points):
        pixels, _ = cv2.projectPoints(
            np.array(points, float) / 1000,
            cv2.Rodrigues(np.array(report["camera_to_table_rotation"]).T)[0],
            np.array(report["marker_to_camera_translation_m"]),
            np.array(report["camera_matrix"]),
            np.array(report["distortion_coefficients"]),
        )
        return np.rint(pixels.reshape(-1, 2)).astype(np.int32)

    cv2.polylines(
        image,
        [project([[-275, -275, 0], [-275, 275, 0], [275, 275, 0], [275, -275, 0]])],
        True,
        (0, 220, 255),
        3,
    )
    cv2.polylines(
        image,
        [np.rint(report["marker_corners_px"]).astype(np.int32)],
        True,
        (60, 250, 60),
        2,
    )
    origin, *tips = project([[0, 0, 0], [120, 0, 0], [0, 120, 0], [0, 0, 100]])
    for tip, label, color in zip(
        tips,
        ("X away", "Y left", "Z up"),
        ((80, 80, 255), (60, 255, 80), (255, 180, 40)),
    ):
        cv2.arrowedLine(image, origin, tip, color, 3)
        cv2.putText(
            image, label, tip, cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2, cv2.LINE_AA
        )
    return image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--marker-mm",
        type=float,
        default=96.0,
        help="Black square width without white margin, default 96 mm",
    )
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--printed-grid", action="store_true",
                        help="Separate dark marker ink from the lighter printed grid")
    parser.add_argument(
        "--image", type=Path, help="Offline preview from one saved RGB frame"
    )
    parser.add_argument(
        "--saved-intrinsics",
        action="store_true",
        help="Reuse the same D435i's 1280 by 720 lens parameters",
    )
    args = parser.parse_args()
    if not np.isfinite(args.marker_mm) or args.marker_mm <= 0:
        parser.error("Marker width must be positive and finite")
    offline = args.image is not None
    name = ("preview_" if offline else "table_") + datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )
    folder = args.output_dir or ROOT / "outputs/lack_d435i" / name
    try:
        if offline or args.saved_intrinsics:
            matrix, distortion, source = saved_intrinsics()
            print(f"Using saved RGB intrinsics from {source}")
        else:
            matrix, distortion = color_intrinsics()
            source = "D435i factory RGB profile"
        frames = [cv2.imread(str(args.image))] if offline else live_frames()
        report, frame = estimate(
            frames, args.marker_mm, matrix, distortion, offline=offline,
            printed=args.printed_grid
        )
        report["intrinsics_source"] = source
        folder.mkdir(parents=True, exist_ok=True)
        output = folder / ("preview_pose.json" if offline else "marker_pose.json")
        if any(
            (folder / file).exists()
            for file in (
                "rgb.png",
                "overlay.png",
                "marker_pose.json",
                "preview_pose.json",
            )
        ):
            raise RuntimeError(
                "Calibration files already exist. Use a new output directory."
            )
        for filename, image in (
            ("rgb.png", frame),
            ("overlay.png", overlay(frame, report)),
        ):
            if not cv2.imwrite(str(folder / filename), image):
                raise RuntimeError(f"Could not write {filename}")
        with output.open("x") as stream:
            json.dump(report, stream, indent=2, allow_nan=False)
            stream.write("\n")
        print("Offline preview only" if offline else "New calibration candidate")
        print(
            "Table XYZ (mm)",
            np.round(np.array(report["camera_position_in_table_m"]) * 1000, 1),
        )
        print(
            f"Down {report['downward_angle_deg']:.2f} degrees, yaw {report['yaw_deg']:.2f} degrees"
        )
        print(
            f"{report['sample_count']} frames, marker RMS {report['reprojection_rms_px']:.3f} px"
        )
        print(
            f"Saved {output}\nCheck the yellow table outline and axes in {folder / 'overlay.png'}"
        )
        print(
            "Active configuration unchanged. Verify table alignment and arm offset before use."
        )
    except ModuleNotFoundError as exc:
        if exc.name == "pyrealsense2":
            parser.exit(
                1,
                "Missing pyrealsense2. For the same camera, use --saved-intrinsics.\n",
            )
        raise
    except (OSError, RuntimeError, ValueError, KeyError, cv2.error) as exc:
        parser.exit(1, f"D435i pose error: {exc}\n")


if __name__ == "__main__":
    main()
