"""Preview the D435i streams and guide manual alignment to a single ArUco marker."""

import argparse
import math
import os
import select
import shutil
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import cv2
import numpy as np

RGB_SIZE = (1280, 720)
DEPTH_SIZE = (848, 480)
PANE_SIZE = (600, 340)
FPS = 30


def find_d435i_stream(kind):
    """Choose the data node, which has index zero on each D435i interface."""
    nodes = []
    for entry in sorted(Path("/sys/class/video4linux").glob("video*")):
        try:
            interface = (entry / "device/interface").read_text().strip()
            index = (entry / "index").read_text().strip()
        except FileNotFoundError:
            continue
        if "435i" in interface and interface.endswith(kind) and index == "0":
            nodes.append(f"/dev/{entry.name}")
    if len(nodes) != 1:
        flag = f"--{kind.lower()}-device"
        raise RuntimeError(f"Found {len(nodes)} D435i {kind} nodes. Specify {flag}.")
    return nodes[0]


@contextmanager
def capture(device, size, input_format, output_format, *, fps=FPS):
    width, height = size
    command = [
        "ffmpeg",
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "v4l2",
        "-framerate",
        str(fps),
        "-video_size",
        f"{width}x{height}",
        "-input_format",
        input_format,
        "-i",
        device,
        "-an",
        "-c:v",
        "rawvideo",
        "-threads",
        "1",
        "-pix_fmt",
        output_format,
        "-f",
        "rawvideo",
        "pipe:1",
    ]
    with subprocess.Popen(
        command, stdout=subprocess.PIPE, stderr=subprocess.PIPE
    ) as stream:
        try:
            yield stream
        finally:
            stream.stdout.close()
            if stream.poll() is None:
                stream.terminate()
                try:
                    stream.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    stream.kill()
                    stream.wait()


def read_frame(stream, shape, dtype, name):
    dtype = np.dtype(dtype)
    frame = bytearray(math.prod(shape) * dtype.itemsize)
    remaining = memoryview(frame)
    fd = stream.stdout.fileno()
    deadline = time.monotonic() + 5
    while remaining:
        timeout = max(0, deadline - time.monotonic())
        if not select.select([fd], [], [], timeout)[0]:
            detail = ""
            if select.select([stream.stderr], [], [], 0)[0]:
                detail = os.read(stream.stderr.fileno(),4096).decode(errors="replace").strip()
            raise RuntimeError(
                f"Timed out waiting for the {name} stream "
                f"({len(frame)-len(remaining)}/{len(frame)} bytes). {detail}".strip()
            )
        count = os.readv(fd, [remaining])
        if not count:
            if select.select([stream.stderr], [], [], 0.5)[0]:
                detail = (
                    os.read(stream.stderr.fileno(), 4096)
                    .decode(errors="replace")
                    .strip()
                )
            else:
                detail = ""
            raise RuntimeError(f"{name} stream ended. {detail}")
        remaining = remaining[count:]
    return np.frombuffer(frame, dtype=dtype).reshape(shape)


def alignment_guidance(marker_center, image_size, tolerance_px=10):
    width, height = image_size
    dx = marker_center[0] - (width - 1) / 2
    dy = marker_center[1] - (height - 1) / 2
    # Nominal D435i RGB fields of view. These are aiming estimates.
    fx = width / (2 * math.tan(math.radians(69 / 2)))
    fy = height / (2 * math.tan(math.radians(42 / 2)))
    pan = math.degrees(math.atan(dx / fx))
    tilt = math.degrees(math.atan(dy / fy))
    prompts = []
    if abs(dy) > tolerance_px:
        prompts.append(f"Tilt {'DOWN' if dy > 0 else 'UP'} about {abs(tilt):.1f} deg")
    if abs(dx) > tolerance_px:
        prompts.append(f"Pan {'RIGHT' if dx > 0 else 'LEFT'} about {abs(pan):.1f} deg")
    return "   |   ".join(prompts) or "Centered. Lock the tripod head.", (dx, dy)


def depth_preview(depth):
    valid = depth != 0
    if not np.any(valid):
        return np.zeros((*depth.shape, 3), np.uint8), 0.0
    near, far = np.percentile(depth[valid], [5, 95])
    level = np.clip((far - depth) / max(far - near, 1), 0, 1)
    colored = cv2.applyColorMap(np.uint8(level * 255), cv2.COLORMAP_VIRIDIS)
    colored[~valid] = 0
    return colored, 100 * float(valid.mean())


def compose(rgb, depth, detector, marker_id):
    corners, ids, _ = detector.detectMarkers(rgb)
    height, width = rgb.shape[:2]
    target = np.array([(width - 1) / 2, (height - 1) / 2])
    size = np.array(PANE_SIZE)
    shrink = size / [width, height]
    color = cv2.resize(rgb, PANE_SIZE, interpolation=cv2.INTER_AREA)
    aim = tuple(np.rint(target * shrink).astype(int))
    cv2.drawMarker(color, aim, (16, 16, 16), cv2.MARKER_CROSS, 25, 5, cv2.LINE_AA)
    cv2.drawMarker(color, aim, (242, 231, 83), cv2.MARKER_CROSS, 25, 2, cv2.LINE_AA)
    guidance = f"Show ArUco ID {marker_id} flat on the table."
    detail = "The cyan cross marks the RGB image center."
    if ids is not None and marker_id in ids.ravel():
        quad = corners[list(ids.ravel()).index(marker_id)].reshape(4, 2)
        unit = np.float32([[0, 0], [1, 0], [1, 1], [0, 1]])
        transform = cv2.getPerspectiveTransform(unit, quad.astype(np.float32))
        center = cv2.perspectiveTransform(np.float32([[[0.5, 0.5]]]), transform)[0, 0]
        observed = tuple(np.rint(center * shrink).astype(int))
        outline = np.rint(quad * shrink).astype(np.int32)
        cv2.polylines(color, [outline], True, (48, 212, 255), 2, cv2.LINE_AA)
        cv2.line(color, aim, observed, (48, 212, 255), 1, cv2.LINE_AA)
        cv2.circle(color, observed, 4, (48, 212, 255), -1, cv2.LINE_AA)
        guidance, (dx, dy) = alignment_guidance(center, (width, height))
        detail = f"ID {marker_id}   |   RGB offset {dx:+.0f} px horizontal, {dy:+.0f} px vertical"

    depths, coverage = depth_preview(depth)
    depths = cv2.resize(depths, PANE_SIZE, interpolation=cv2.INTER_NEAREST)
    pane_w, pane_h = PANE_SIZE
    panel = np.full((pane_h + 112, pane_w * 2, 3), 25, dtype=np.uint8)
    panel[38 : 38 + pane_h, :pane_w] = color
    panel[38 : 38 + pane_h, pane_w:] = depths
    font = cv2.FONT_HERSHEY_SIMPLEX
    white = (246, 246, 246)
    cv2.putText(panel, "D435i RGB", (16, 26), font, 0.68, white, 2, cv2.LINE_AA)
    cv2.putText(
        panel,
        f"Native depth   |   {coverage:.0f}% valid   |   Yellow is nearer",
        (pane_w + 16, 26),
        font,
        0.52,
        white,
        1,
        cv2.LINE_AA,
    )
    cv2.putText(panel, guidance, (16, pane_h + 69), font, 0.72, white, 2, cv2.LINE_AA)
    cv2.putText(panel, detail, (16, pane_h + 95), font, 0.56, white, 1, cv2.LINE_AA)
    cv2.putText(
        panel,
        "Q or Esc to quit",
        (pane_w * 2 - 154, pane_h + 95),
        font,
        0.54,
        white,
        1,
        cv2.LINE_AA,
    )
    return panel, guidance, detail, coverage


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--marker-id", type=int, default=0)
    parser.add_argument(
        "--dictionary",
        choices=("DICT_4X4_50", "DICT_4X4_100", "DICT_4X4_250", "DICT_4X4_1000"),
        default="DICT_4X4_50",
    )
    parser.add_argument("--rgb-device")
    parser.add_argument("--depth-device")
    parser.add_argument(
        "--snapshot", type=Path, help="Save an annotated frame without opening a window"
    )
    args = parser.parse_args()
    if not shutil.which("ffmpeg"):
        parser.error("FFmpeg is required for Linux video capture")
    if args.snapshot is None and (
        not cv2.currentUIFramework()
        or not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
    ):
        parser.error(
            "Live preview needs desktop OpenCV. Use the project venv or pass --snapshot."
        )
    fonts = Path("/usr/share/fonts/truetype/dejavu")
    qt_fonts = os.environ.get("QT_QPA_FONTDIR")
    if (
        args.snapshot is None
        and fonts.is_dir()
        and (not qt_fonts or not Path(qt_fonts).is_dir())
    ):
        os.environ["QT_QPA_FONTDIR"] = str(fonts)

    dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, args.dictionary))
    if not 0 <= args.marker_id < len(dictionary.bytesList):
        parser.error("--marker-id is outside the selected dictionary")
    parameters = cv2.aruco.DetectorParameters()
    parameters.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    detector = cv2.aruco.ArucoDetector(dictionary, parameters)
    title = "D435i marker alignment"
    rgb_shape = (*RGB_SIZE[::-1], 3)
    depth_shape = DEPTH_SIZE[::-1]

    try:
        rgb_device = args.rgb_device or find_d435i_stream("RGB")
        depth_device = args.depth_device or find_d435i_stream("Depth")
        print(f"RGB {rgb_device}   Depth {depth_device}", flush=True)
        with (
            capture(rgb_device, RGB_SIZE, "yuyv422", "bgr24") as color_stream,
            capture(depth_device, DEPTH_SIZE, "gray16le", "gray16le") as depth_stream,
        ):
            frames = 0
            while True:
                rgb = read_frame(color_stream, rgb_shape, "uint8", "RGB")
                depth = read_frame(depth_stream, depth_shape, "<u2", "Depth")
                frames += 1
                if args.snapshot and frames < 16:
                    continue
                panel, advice, detail, coverage = compose(
                    rgb, depth, detector, args.marker_id
                )
                if args.snapshot:
                    args.snapshot.parent.mkdir(parents=True, exist_ok=True)
                    if not cv2.imwrite(str(args.snapshot), panel):
                        raise RuntimeError(f"Could not write {args.snapshot}")
                    print(
                        f"{advice}\n{detail}\nNative depth {coverage:.1f}% valid\nSaved {args.snapshot}"
                    )
                    break
                cv2.imshow(title, panel)
                key = cv2.waitKey(1) & 0xFF
                if frames == 1:
                    print(f"Live RGB and depth preview. {advice}", flush=True)
                if (
                    key in (ord("q"), 27)
                    or cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1
                ):
                    break
    except KeyboardInterrupt:
        return 0
    except (OSError, RuntimeError, cv2.error) as exc:
        print(f"D435i preview error: {exc}", file=sys.stderr)
        return 1
    finally:
        if args.snapshot is None:
            cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
