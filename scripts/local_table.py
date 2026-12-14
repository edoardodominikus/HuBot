"""Local differential height for RGBD previews, never a base calibration.

All references come from the selected pair. Ink and tile backs are excluded
using RGB. Native depth is registered by PickupCheck, never resized to RGB.
"""

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class LocalTable:
    xy: np.ndarray
    slope: np.ndarray
    intercept: float
    scatter: float
    samples: np.ndarray
    margin: float

    def level(self, points):
        return self.intercept + (points[..., :2] - self.xy) @ self.slope

    def describe(self):
        return dict(
            reference_count=len(self.samples),
            reference_xyz_mm=self.samples.round(2).tolist(),
            reference_scatter_mm=round(self.scatter, 2),
            reference_slope=self.slope.round(5).tolist(),
            reference_margin_mm=round(self.margin, 2),
            reference_surrounds_target=self.margin >= 5,
        )


def fit_table(samples, center):
    """Fit to independent patch medians, checking angular support and tilt."""
    p = np.asarray(samples, dtype=float)
    if len(p) < 8:
        raise ValueError("Need eight clean tabletop patches around the tile")
    design = np.column_stack([p[:, :2] - center, np.ones(len(p))])
    keep = np.abs(p[:, 2] - np.median(p[:, 2])) <= 4
    for _ in range(4):
        if np.count_nonzero(keep) < 8 or keep.mean() < 0.6:
            raise ValueError("Nearby reference patches disagree")
        coeff = np.linalg.lstsq(design[keep], p[keep, 2], rcond=None)[0]
        residual = p[:, 2] - design @ coeff
        updated = np.abs(residual) <= 3
        if np.array_equal(updated, keep):
            break
        keep = updated
    else:
        raise ValueError("Unstable tabletop fit")
    hull = cv2.convexHull(design[keep, :2].astype(np.float32))
    margin = cv2.pointPolygonTest(hull, (0, 0), True)
    if margin < 5:
        # Never extrapolate a fitted slope over a depth shadow. Report a
        # diagnostic median only and withhold geometry from the planner.
        coeff = np.array([0.0, 0.0, np.median(p[keep, 2])])
        residual = p[:, 2] - coeff[2]
    scatter = float(np.sqrt(np.mean(residual[keep] ** 2)))
    if np.linalg.norm(coeff[:2]) > 0.06 or scatter > 2 or abs(coeff[2]) > 10:
        raise ValueError("Excessive local tilt, depth bias or tabletop noise")
    return LocalTable(center, coeff[:2], float(coeff[2]), scatter, p[keep], margin)


def estimate_table(check, image, depth, pixel, expected):
    center = check.s.plane([pixel], expected)[0, :2]
    angles = np.arange(16) * (np.pi / 8)
    directions = np.column_stack([np.cos(angles), np.sin(angles)])
    xy = center + np.vstack([radius * directions for radius in (36, 54, 76, 95)])
    xy = xy[np.max(np.abs(xy), axis=1) <= 263]
    pixels = check.s.project(np.column_stack([xy, np.zeros(len(xy))]))
    samples = []
    for u, v in np.rint(pixels).astype(int):
        if not (7 <= u < 1273 and 7 <= v < 713):
            continue
        patch = image[v - 5 : v + 6, u - 5 : u + 6].astype(np.int16)
        b, g, r = cv2.split(patch)
        neutral = (patch.min(2) > 110) & (np.ptp(patch, axis=2) < 55)
        if np.mean(neutral & (g - np.maximum(b, r) <= 7)) < 0.75:
            continue
        cloud = check.points(depth, (u, v), radius=7)
        if len(cloud) < 15:
            continue
        lo, z, hi = np.percentile(cloud[:, 2], [10, 50, 90])
        if hi - lo > 4 or not -11 <= z <= 9:
            continue
        point = np.median(cloud, axis=0)
        if np.linalg.norm(point[:2] - center) >= 28:
            samples.append(point)
    return fit_table(samples, center)


class LocalCloud:
    """Apply the same local height convention to jaw probes as to the target.

    This ray projection assumes a local depth range bias. It is suitable for
    visual screening only. Unverified camera extrinsics remain a motion block.
    """

    def __init__(self, check, table):
        self.s = check.s
        self.check = check
        self.table = table

    def points(self, depth, uv, radius=8):
        cloud = self.check.points(depth, uv, radius)
        rays = cloud - self.s.eye
        if np.any(np.abs(rays[:, 2]) < 1):
            raise ValueError("Invalid depth ray near jaw")
        return cloud - rays * (self.table.level(cloud) / rays[:, 2])[:, None]
