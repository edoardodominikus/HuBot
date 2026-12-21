"""Place each SAM 3 outline on the table by fitting a real tile (22 x 30 mm top, green upper half) to it.

An outline's plain centre is wrong by 5 to 10 mm when SAM includes the tile's visible sides, and a 14 mm height
mistake moves a tile by almost one slot in the overhead picture. So the outline is matched with the projected shape
of a tile whose top is at one or two tiles' height; the height comes from the fused depth map inside the fitted top.
CPU only, reads nothing from hardware.
"""

import cv2
import numpy as np
from scipy.optimize import minimize

LENGTH_X, LENGTH_Y = 22.0, 30.0   # wall tiles: short side along the wall (table x), long side across it (table y)
GREEN_MM = 7.0                    # the green upper half of a tile's side
MIN_SOLID = 0.85                  # outline area / its convex hull: below is an L shaped strip, not a tile top
MIN_IOU = 0.72                    # below: not one whole tile top (a side face, or two tiles in one outline)
MAX_YAW = np.deg2rad(25)
ONE_MM, TWO_MM = (8.0, 18.5), 21.0    # fused height on the fitted top that names one or two tiles


def shapes(x, y, yaw, z, eye):
    """Candidate visible outlines (3D points) of a tile: top only, top + side, top + front, top + both."""
    c, s = np.cos(yaw), np.sin(yaw)
    corners = np.array([[a * LENGTH_X / 2, b * LENGTH_Y / 2] for a, b in ((1, 1), (1, -1), (-1, -1), (-1, 1))])
    p = corners @ np.array([[c, s], [-s, c]]) + [x, y]
    top = np.c_[p, np.full(4, z)]
    low = np.c_[p, np.full(4, z - GREEN_MM)]
    side = [0, 3] if eye[1] > y else [1, 2]      # the long-wall side that faces the camera
    front = [2, 3] if eye[0] < x else [0, 1]
    return top, np.r_[top, low[side]], np.r_[top, low[front]], np.r_[top, low[sorted({*side, *front})]]


def _iou(a, area_a, b):
    inter, _ = cv2.intersectConvexConvex(a, b)
    return inter / max(area_a + cv2.contourArea(b) - inter, 1e-6)


def fit(poly, reg, z):
    """Best tile for one outline at top height z: dict(xy, yaw, iou, top=4 x 3 points)."""
    poly = np.asarray(poly, np.float32)
    hull = cv2.convexHull(poly).reshape(-1, 2)
    area = cv2.contourArea(hull)
    m = hull.mean(0)
    ray = np.array([(m[0] - reg.K[0, 2]) / reg.K[0, 0], (m[1] - reg.K[1, 2]) / reg.K[1, 1], 1.0]) @ reg.R
    start = (reg.eye + ray * ((z - reg.eye[2]) / ray[2]))[:2]
    P = reg.K @ np.c_[reg.R, reg.tvec]

    def outline(q, k):
        pts = shapes(q[0], q[1], q[2] / 20.0, z, reg.eye)[k]
        uvw = np.c_[pts, np.ones(len(pts))] @ P.T
        return cv2.convexHull((uvw[:, :2] / uvw[:, 2:]).astype(np.float32)).reshape(-1, 2)

    best = None
    for k in range(4):
        def cost(q, k=k):
            return -_iou(hull, area, outline(q, k)) + 10 * max(0.0, abs(q[2] / 20.0) - MAX_YAW)
        x0 = [start[0], start[1], 0.0]
        simplex = np.array([x0, [x0[0] + 6, x0[1], 0], [x0[0], x0[1] + 6, 0], [x0[0], x0[1], 3]])
        r = minimize(cost, x0, method="Nelder-Mead", options=dict(initial_simplex=simplex, xatol=.1, fatol=1e-3, maxiter=90))
        if best is None or -r.fun > best["iou"] + 0.005:     # prefer the simpler shape when nearly equal
            best = dict(xy=np.array(r.x[:2]), yaw=float(r.x[2] / 20.0), iou=float(-r.fun), shape=k)
    best["top"] = shapes(*best["xy"], best["yaw"], z, reg.eye)[0]
    return best


def top_height(f, reg, height):
    """Median fused height (mm) on the middle of the fitted top face, or None."""
    mid = f["top"].mean(0)
    uv = reg.project(mid + (f["top"] - mid) * 0.6)
    mask = np.zeros(height.shape, np.uint8)
    cv2.fillConvexPoly(mask, uv.round().astype(np.int32), 1)
    h = height[mask > 0]
    h = h[np.isfinite(h)]
    return float(np.median(h)) if len(h) >= 10 else None


def place(poly, reg, height):
    """dict(layers 1, 2 or None, xy, yaw, iou, top_mm, why) for one outline. layers None: not placed, see why."""
    out = dict(layers=None, xy=None, iou=0.0, yaw_deg=None, top_mm=None, why="", could_be=[])
    p = np.asarray(poly, np.float32)
    if cv2.contourArea(p) < MIN_SOLID * cv2.contourArea(cv2.convexHull(p)):
        out["why"] = "not the shape of one tile top"
        return out
    one, two = fit(poly, reg, 14.0), fit(poly, reg, 28.0)
    out["iou"] = round(max(one["iou"], two["iou"]), 2)
    if out["iou"] < MIN_IOU:
        out["why"] = "not the shape of one tile top"
        return out
    # The two fits cover almost the same pixels, so both sample the same patch of the height map.
    hs = [h for h in (top_height(one, reg, height), top_height(two, reg, height)) if h is not None]
    if not hs:
        out["why"] = "no height there"
        return out
    h = float(np.mean(hs))
    out["top_mm"] = round(h, 1)
    layers = 1 if ONE_MM[0] <= h <= ONE_MM[1] else 2 if h >= TWO_MM and h < 38 else None
    if layers is None:
        out["why"] = f"height {h:.0f} mm is not one or two tiles"
        out["could_be"] = [one["xy"].tolist(), two["xy"].tolist()]   # a real tile, layer not known
        return out
    f = (one, two)[layers - 1]
    out.update(layers=layers, xy=[round(float(a), 1) for a in f["xy"]], yaw_deg=round(float(np.degrees(f["yaw"])), 1))
    return out
