"""Ideal depth reprojection between pinhole cameras, in optical metres."""

import numpy as np


def deproject_valid(depth, calibration, min_z, max_z):
    y, x = np.where(np.isfinite(depth) & (depth >= min_z) & (depth <= max_z))
    z = depth[y, x]
    rays = (
        np.column_stack((x, y, np.ones(len(x))))
        @ np.linalg.inv(calibration.intrinsic).T
    )
    transform = calibration.world_from_camera
    world = (rays * z[:, None]) @ transform[:3, :3].T + transform[:3, 3]
    return y, x, world


def project(world, calibration):
    transform = calibration.world_from_camera
    points = (world - transform[:3, 3]) @ transform[:3, :3]
    z = points[:, 2]
    pixels = (points @ calibration.intrinsic.T)[:, :2]
    with np.errstate(divide="ignore", invalid="ignore"):
        pixels = pixels / z[:, None]
    return pixels, z


def stereo_visible(world, right_depth, right_cal, tolerance_m=0.008):
    pixels, expected = project(world, right_cal)
    h, w = right_depth.shape
    in_frame = (
        (expected > 0)
        & (pixels[:, 0] >= 0)
        & (pixels[:, 0] <= w - 1)
        & (pixels[:, 1] >= 0)
        & (pixels[:, 1] <= h - 1)
    )
    x, y = np.rint(pixels[in_frame]).astype(int).T
    in_frame[in_frame] = np.abs(right_depth[y, x] - expected[in_frame]) <= tolerance_m
    return in_frame


def align_to_rgb(world, rgb_cal, shape):
    """Splat the nearest optical depth to nearby RGB pixels, preserving holes."""
    pixels, z = project(world, rgb_cal)
    valid = np.isfinite(pixels).all(axis=1) & (z > 0)
    pixels, z = pixels[valid], z[valid]
    height, width = shape
    aligned = np.full(shape, np.inf, dtype=np.float32)
    # Spread across at most a 2 by 2 footprint to reduce sampling gaps.
    for x in (np.floor(pixels[:, 0]), np.ceil(pixels[:, 0])):
        for y in (np.floor(pixels[:, 1]), np.ceil(pixels[:, 1])):
            mask = (0 <= x) & (x < width) & (0 <= y) & (y < height)
            np.minimum.at(aligned, (y[mask].astype(int), x[mask].astype(int)), z[mask])
    aligned[np.isinf(aligned)] = np.nan
    return aligned
