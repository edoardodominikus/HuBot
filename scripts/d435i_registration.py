"""Export factory RGB and depth geometry only. Never start a stream."""

import argparse
import json
from pathlib import Path


def read_profile():
    import pyrealsense2 as rs

    ctx = rs.context()
    devices = [
        d
        for d in ctx.query_devices()
        if "D435I" in d.get_info(rs.camera_info.name).upper()
    ]
    if len(devices) != 1:
        raise RuntimeError(f"Expected one D435i, found {len(devices)}")
    device = devices[0]
    depth = device.first_depth_sensor()

    def profile(sensor, fmt, size):
        for stream in sensor.get_stream_profiles():
            if stream.format() != fmt:
                continue
            p = stream.as_video_stream_profile()
            if (p.width(), p.height()) == size:
                return p
        raise RuntimeError(f"No profile for {size} {fmt}")

    def lens(p):
        i = p.get_intrinsics()
        if any(i.coeffs):
            raise ValueError(f"Expected rectified stream, found {i.model} {i.coeffs}")
        return [[i.fx, 0, i.ppx], [0, i.fy, i.ppy], [0, 0, 1]]

    a = profile(depth, rs.format.z16, (848, 480))
    b = profile(device.first_color_sensor(), rs.format.yuyv, (1280, 720))
    ext = a.get_extrinsics_to(b)
    return dict(
        serial=device.get_info(rs.camera_info.serial_number),
        depth_K=lens(a),
        rgb_K=lens(b),
        mm_per_unit=1000 * depth.get_depth_scale(),
        rotation_column_major=ext.rotation,
        translation_m=ext.translation,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    data = read_profile()
    with args.output.open("x") as f:
        json.dump(data, f, indent=2)
    print(args.output, "depth mm per unit", data["mm_per_unit"])
