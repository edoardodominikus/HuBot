"""Overhead height map from two sources: the D435i (true height level, blurry edges) and MoGe-2 (sharp shapes, its
own scale). CPU part only: MoGe-2 itself runs in the queued GPU job (scripts/live_yolo.py) and sends its depth map.

Measured 2026-12-16 offline (calib_logs/moge_test): on 32 frames of 4 layouts not used for tuning, paper next to
the wall read 16 mm with the D435i, 2.6 mm with MoGe-2 and 1.8 mm fused; tile tops of a 28 mm wall read 25.8 /
27.6 / 27.0 mm (lowest 21.2 / 25.8 / 25.4).

How: MoGe-2's depth is scaled to the table by an affine fit on paper (pixels the D435i sees flat and bright, not
green), then a smooth quadratic tilt correction over the table. The fused height is MoGe-2 plus a smoothed
(D435i - MoGe-2) difference, taken only where both maps are locally flat, so the D435i's blurred edges do not leak
into it. Read only: no motors, cameras or files.
"""

import cv2
import numpy as np

H, W = 720, 1280
FLAT_STEP_MM = 6.0      # a 9 x 9 pixel neighbourhood spanning more than this is not flat
EDGE_STEP_MM = 8.0      # a 7 x 7 neighbourhood spanning more than this is an edge, not a top (slot readout)
FUSE_SIGMA_PX = 32      # smoothing of the D435i - MoGe-2 difference (best of 8/16/32/64 on held out layouts)
PAPER_BELOW_MM = 5.0
PAPER_MARGIN_PX = 14


def _rays(K):
    v, u = np.mgrid[:H, :W]
    return np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones((H, W))], -1)


class Fusion:
    """Per camera pose helper. reg: stack_height.Registration (re-aligned overhead pose)."""

    def __init__(self, check, reg):
        self.check, self.reg = check, reg
        self.rays = _rays(reg.K)
        o = reg.eye
        d = self.rays @ reg.R                     # ray directions in table frame
        s = -o[2] / d[..., 2]
        self.table_xy = o[:2] + d[..., :2] * s[..., None]     # where each pixel's ray meets the table
        self.paper_z = (np.concatenate([self.table_xy, np.zeros((H, W, 1))], -1) @ reg.R.T + reg.tvec)[..., 2]
        self.on_table = (np.abs(self.table_xy) < 255).all(-1)

    def heights(self, cam_z):
        """Table height (mm) of each pixel from its camera z (mm)."""
        p = self.rays * cam_z[..., None]
        return ((p - self.reg.tvec) @ self.reg.R)[..., 2]

    def d435(self, depth):
        """D435i height map in RGB pixels (NaN where it has no reading). Nearest surface wins per pixel."""
        c = self.check
        v, u = np.nonzero(depth)
        z = depth[v, u] * c.scale
        cam = np.column_stack(((u - c.K[0, 2]) / c.K[0, 0] * z, (v - c.K[1, 2]) / c.K[1, 1] * z, z)) @ c.R.T + c.t
        cam = cam[cam[:, 2] > 0]
        px = cam @ self.reg.K.T
        uu, vv = np.rint(px[:, :2] / px[:, 2:]).astype(int).T
        ok = (uu >= 0) & (uu < W) & (vv >= 0) & (vv < H)
        h = ((cam[ok] - self.reg.tvec) @ self.reg.R)[:, 2]
        order = np.argsort(-cam[ok, 2])
        m = np.full((H, W), np.nan, np.float32)
        m[vv[ok][order], uu[ok][order]] = h[order]
        # fill only the gaps between splatted points (the depth image is 848 x 480, the RGB 1280 x 720)
        known = np.isfinite(m)
        filled = cv2.dilate(np.nan_to_num(m, nan=-1e3), np.ones((3, 3), np.uint8))
        grow = ~known & (filled > -1e3)
        m[grow] = filled[grow]
        return m

    def paper(self, image, d435_h):
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        grey = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        bad = ((cv2.inRange(hsv, (25, 40, 25), (95, 255, 255)) > 0) | (cv2.medianBlur(grey, 15) < 110)
               | ~(np.nan_to_num(d435_h, nan=99.0) < PAPER_BELOW_MM)).astype(np.uint8)
        return self.on_table & (cv2.distanceTransform(1 - bad, cv2.DIST_L2, 5) > PAPER_MARGIN_PX)

    def moge(self, moge_z, paper):
        """MoGe-2 height map, scaled on the paper. moge_z: MoGe-2 depth at any size (resized to 1280 x 720)."""
        z = cv2.resize(np.asarray(moge_z, np.float32), (W, H), interpolation=cv2.INTER_LINEAR)
        k = paper & np.isfinite(z)
        if k.sum() < 2000:
            raise ValueError("too little visible paper to scale MoGe-2")
        a, b = np.polyfit(z[k], self.paper_z[k], 1)
        h = self.heights(a * z + b)
        xy = self.table_xy / 250.0
        basis = np.stack([np.ones((H, W)), xy[..., 0], xy[..., 1], xy[..., 0] ** 2, xy[..., 0] * xy[..., 1],
                          xy[..., 1] ** 2], -1)
        w = np.linalg.lstsq(basis[k], h[k], rcond=None)[0]
        return (h - basis @ w).astype(np.float32)

    def fuse(self, d435_h, moge_h, sigma=FUSE_SIGMA_PX):
        def flat(a):
            a = np.nan_to_num(a, nan=-99.0).astype(np.float32)
            k = np.ones((9, 9), np.uint8)
            return (cv2.dilate(a, k) - cv2.erode(a, k)) < FLAT_STEP_MM

        def smooth(a, s, w):
            w = w * np.isfinite(a)
            n = cv2.GaussianBlur(np.nan_to_num(a) * w, (0, 0), s)
            d = cv2.GaussianBlur(w, (0, 0), s)
            return np.where(d > 1e-3, n / np.maximum(d, 1e-9), np.nan)

        # Only the table itself teaches the correction: the cloth and the arms beside it are flat in both maps but
        # the two disagree there by tens of mm, which leaked onto the left wall (empty slots read 6 to 13 mm).
        sane = (np.abs(np.nan_to_num(d435_h, nan=1e3)) < 40) & (np.abs(moge_h) < 40)
        w = (flat(d435_h) & flat(moge_h) & self.on_table & sane).astype(np.float32)
        diff = d435_h - moge_h
        f = smooth(diff, sigma, w)
        f = np.where(np.isfinite(f), f, smooth(diff, sigma * 3, w))
        return (moge_h + np.nan_to_num(f)).astype(np.float32)

    def tops(self, height, slots, half=(6.0, 9.0), min_points=25):
        """Same answer format as stack_height.depth_tops, from a height map: each pixel is placed at its own 3D
        table position (on its ray, at its height), so a neighbour's face can not leak into a slot."""
        o = self.reg.eye
        d = self.rays @ self.reg.R
        h = np.nan_to_num(height, nan=-1e3).astype(np.float32)
        # 2026-12-16: drop pixels on a height step ("flying pixels" between the table and the cloth landed 42 mm
        # high inside empty left wall slots). Tile tops are flat in their middle, so nothing real is lost.
        k = np.ones((7, 7), np.uint8)
        step = (cv2.dilate(h, k) - cv2.erode(h, k)) > EDGE_STEP_MM
        h = np.where(step, -1e3, h)
        s = (h - o[2]) / d[..., 2]
        xy = o[:2] + d[..., :2] * s[..., None]
        keep = (np.abs(np.abs(xy[..., 1]) - 185) < 25) & (np.abs(h) < 60)
        xy, h = xy[keep], h[keep]
        out = {}
        for k, c in slots.items():
            q = h[(np.abs(xy[:, 0] - c[0]) < half[0]) & (np.abs(xy[:, 1] - c[1]) < half[1])]
            if len(q) < min_points:
                out[k] = (None, len(q), None, None)
            else:
                lo, mid, hi = np.percentile(q, [20, 50, 80])
                out[k] = (float(mid), len(q), float(lo), float(hi))
        return out
