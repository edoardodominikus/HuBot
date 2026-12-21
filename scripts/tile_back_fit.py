"""Where a loose face down tile lies, from the whole shape of its green back, for any calibrated camera.

2026-12-17 (run 20261217-164839): a lamp reflection on one corner of the back put the wrist fit at 0.58 of the 0.60 it
needs, and the overhead edge search found no clear edges. The flip then used the operator's click as the tile's centre
and a cruder wrist reading 7 mm off, and gave up on a tile it could flip where it lay. On the saved pictures of that
tile this fit answers every time, and the two cameras agree within 1.5 mm and 2 degrees.

Only for a tile that lies free: backs that touch merge into one shape, which is refused. Nothing here moves an arm."""

import cv2
import numpy as np
from scipy.optimize import minimize

LENGTH_MM, WIDTH_MM, THICK_MM = 30.0, 22.0, 14.0
BACK_LOW_MM = 9.0         # the green layer goes down to about here at the sides
PX_PER_MM = 2
HALF_MM = 45              # half side of the searched square
REACH_MM = 16.0           # the green shape must come this close to the given point
MIN_IOU = 0.85            # seen and predicted shape (real pictures 0.89 to 0.95)
VIEW_RADIUS = 2.0         # as hu_push: tangent of the widest angle the lens formula is used at
MAX_GLARE = 0.15          # share of the shape that may be missing to a reflection or a finger
GREEN_HSV = ((30, 40, 30), (90, 255, 255))
# 2026-12-18 (run 20261218-152327): on the black ArUco marker, where the shared spot B lies, the overhead camera sees the
# marker's black as hue 81 to 100, saturation 46 to 62, brightness 32 to 48, so GREEN_HSV joined it to the tile's back
# and the fit gave up on a tile lying right at B. The tile's back and sides are brighter (60 to 124). A brightness floor
# of 45 to 60 found the tile at B and the two flip tiles off the marker on every saved picture (52 is the middle).
# 16:04: the camera's white balance drifted and the white paper read hue 87 to 89, saturation 27 to 36 (later 6), so the
# whole window turned green and the Full turn from the spot was refused. The tile stays at hue 47 to 58: capping the hue at
# 75 found it in 38 of 46 saved pictures against 32 (the rest have an arm over the tile). Hue 65 to 75 all work.
OVERHEAD_GREEN_HSV = ((30, 40, 52), (75, 255, 255))


def fit_back(image, project, near_mm, *, half_mm=HALF_MM, green_hsv=GREEN_HSV):
    """dict(x_mm, y_mm, yaw_deg, iou, glare) or None. project: table points (n x 3, mm) -> image pixels (n x 2), or None
    when a point is not in front of the camera. yaw: long side from table x, -90 to 90."""
    near = np.asarray(near_mm, float)[:2]
    n = int(2 * half_mm * PX_PER_MM)
    v, u = np.mgrid[0:n, 0:n]
    plane = np.stack([near[0] + half_mm - v.ravel() / PX_PER_MM, near[1] + half_mm - u.ravel() / PX_PER_MM,
                      np.full(n * n, THICK_MM)], axis=1)
    uv = project(plane)
    if uv is None:
        return None
    uv = np.asarray(uv, np.float32).reshape(n, n, 2)
    hsv = cv2.cvtColor(cv2.remap(image, uv, None, cv2.INTER_LINEAR), cv2.COLOR_BGR2HSV)
    green = cv2.inRange(hsv, *green_hsv)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(green)
    best_gap, shape = REACH_MM * PX_PER_MM, None
    for i in range(1, count):
        if stats[i, cv2.CC_STAT_AREA] < 0.5 * LENGTH_MM * WIDTH_MM * PX_PER_MM ** 2:
            continue
        at = np.argwhere(labels == i)
        gap = np.hypot(*(at - n / 2).T).min()
        if gap < best_gap:
            best_gap, shape = gap, at
    if shape is None or shape.min() == 0 or shape.max() == n - 1:      # cut off at the edge: its size is unknown
        return None
    seen = np.zeros((n, n), np.uint8)
    cv2.fillPoly(seen, [cv2.convexHull(shape[:, ::-1].astype(np.int32))], 1)
    glare = 1 - len(shape) / seen.sum()
    if glare > MAX_GLARE:
        return None
    view = cv2.getPerspectiveTransform(uv[[0, 0, -1, -1], [0, -1, -1, 0]],
                                       np.float32([[0, 0], [n - 1, 0], [n - 1, n - 1], [0, n - 1]]))
    corners = np.array([[a * LENGTH_MM / 2, b * WIDTH_MM / 2, z] for a in (-1, 1) for b in (-1, 1)
                        for z in (THICK_MM, BACK_LOW_MM)])

    def miss(p):
        a = np.radians(p[2])
        box = corners.copy()
        box[:, :2] = corners[:, :2] @ np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]]) + p[:2]
        px = project(box)
        if px is None:
            return 1.0
        px = cv2.perspectiveTransform(np.asarray(px, np.float32).reshape(-1, 1, 2), view).reshape(-1, 2)
        box_px = np.zeros_like(seen)
        cv2.fillPoly(box_px, [cv2.convexHull(np.round(px * 16).astype(np.int32))], 1, shift=4)
        return 1 - (box_px & seen).sum() / max(1, (box_px | seen).sum())

    mid = np.argwhere(seen).mean(0) / PX_PER_MM
    x, y = near[0] + half_mm - mid[0], near[1] + half_mm - mid[1]
    best = min((minimize(miss, [x, y, yaw], method="Nelder-Mead",
                         options=dict(initial_simplex=[[x, y, yaw], [x + 6, y, yaw], [x, y + 6, yaw], [x, y, yaw + 15]],
                                      xatol=0.05, fatol=1e-4)) for yaw in range(0, 180, 30)), key=lambda r: r.fun)
    if 1 - best.fun < MIN_IOU:
        return None
    return dict(x_mm=round(float(best.x[0]), 1), y_mm=round(float(best.x[1]), 1),
                yaw_deg=round(float((best.x[2] + 90) % 180 - 90), 1), iou=round(1 - float(best.fun), 3),
                glare=round(float(glare), 3))


def fit_back_wrist(model, image, q, near_mm):
    """The same from a wrist picture taken at joint angles q, as a list like real_arm_model.fit_tile_wrist."""
    rot, pos = model.camera(q)

    def project(pts):
        cam = (np.asarray(pts, float) / 1000 - pos) @ rot
        if cam[:, 2].min() <= 0.01:
            return None
        flat = cam[:, :2] / cam[:, 2:]          # far outside the view the lens formula runs away (hu_push.image_points)
        flat *= np.minimum(1.0, VIEW_RADIUS / np.maximum(np.linalg.norm(flat, axis=1), 1e-9))[:, None]
        return cv2.projectPoints(np.c_[flat, np.ones(len(flat))], np.zeros(3), np.zeros(3), model.K, model.dist)[0].reshape(-1, 2)

    t = fit_back(image, project, near_mm)
    return [] if t is None else [dict(t, size_mm=[LENGTH_MM, WIDTH_MM], fill=round(1 - t["glare"], 2), edge=t["iou"],
                                      visible=1.0, z_top_mm=THICK_MM, method="back_fit")]


FACE_GREEN_MM = 5.0       # a face up tile's green layer, from the table up
FACE_UP = 4               # the picture is enlarged this much, the strip is only about 8 pixels high


def fit_face_up(image, project, near_mm, *, reach_mm=18.0, min_iou=0.6):
    """dict(x_mm, y_mm, yaw_deg, iou) of a face up tile from the green strip at its foot, or None.

    The overhead camera stands on HuBot's side, so it sees that strip of a discard. Only for a tile that lies free: when
    neighbours touch or hide the strip the answer is None (real pictures of 2026-12-17: 0.76 free, 0.55 half hidden)."""
    near = np.asarray(near_mm, float)[:2]
    c = np.array([[a * LENGTH_MM / 2, b * WIDTH_MM / 2, z] for a in (-1, 1) for b in (-1, 1)
                  for z in (0.0, FACE_GREEN_MM, THICK_MM)])
    ring = np.asarray(project(np.array([[*(near + [a, b]), 0.0] for a in (-40, 40) for b in (-35, 35)])), float)
    lo = np.maximum(np.floor(ring.min(0)).astype(int), 0)
    hi = np.minimum(np.ceil(ring.max(0)).astype(int), [image.shape[1], image.shape[0]])
    if (hi - lo).min() < 10:
        return None
    crop = cv2.resize(image[lo[1]:hi[1], lo[0]:hi[0]], None, fx=FACE_UP, fy=FACE_UP, interpolation=cv2.INTER_CUBIC)
    green = cv2.inRange(cv2.cvtColor(crop, cv2.COLOR_BGR2HSV), (30, 40, 30), (90, 255, 255))

    def strip(p):
        a = np.radians(p[2])
        box = c.copy()
        box[:, :2] = c[:, :2] @ np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]]) + p[:2]
        px = np.round((np.asarray(project(box), float) - lo) * FACE_UP).astype(np.int32)
        m = np.zeros(green.shape, np.uint8)
        cv2.fillPoly(m, [cv2.convexHull(px[c[:, 2] <= FACE_GREEN_MM])], 1)
        cv2.fillPoly(m, [cv2.convexHull(px[c[:, 2] >= FACE_GREEN_MM])], 0)
        return m

    nominal = strip([*near, 0.0])
    if not nominal.any():
        return None
    mid, area, best = np.argwhere(nominal).mean(0)[::-1], nominal.sum(), None
    at = lambda xy: np.asarray(project(np.array([[*xy, 0.0]])), float)[0]
    per_mm = np.array([at(near + e) - at(near) for e in np.eye(2)]).T
    n, labels, stats, centres = cv2.connectedComponentsWithStats(green)
    for i in range(1, n):
        if not 0.4 * area < stats[i, cv2.CC_STAT_AREA] < 1.8 * area:
            continue
        start = near + np.linalg.solve(per_mm, (centres[i] - mid) / FACE_UP)
        if np.hypot(*(start - near)) > reach_mm:
            continue
        seen = (labels == i).astype(np.uint8)

        def miss(p):
            m = strip(p)
            return 1 - (seen & m).sum() / max(1, (seen | m).sum())

        x, y = start
        for yaw in (-12.0, 0.0, 12.0):
            r = minimize(miss, [x, y, yaw], method="Nelder-Mead",
                         options=dict(initial_simplex=[[x, y, yaw], [x + 4, y, yaw], [x, y + 4, yaw], [x, y, yaw + 8]],
                                      xatol=0.05, fatol=1e-4))
            if best is None or r.fun < best.fun:
                best = r
    if best is None or 1 - best.fun < min_iou:
        return None
    return dict(x_mm=round(float(best.x[0]), 1), y_mm=round(float(best.x[1]), 1), yaw_deg=round(float(best.x[2]), 1),
                iou=round(1 - float(best.fun), 3))
