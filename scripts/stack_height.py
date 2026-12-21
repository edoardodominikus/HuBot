"""How many tiles stand on each side wall slot (0, 1 or 2), from the overhead RGB image, checked by depth.

Why (2026-12-16): the camera looks from the HuBot side at about 45 degrees. A 14 mm higher top face is seen
about 20 mm further along the side walls, almost one 22 mm slot. The old check read depth at the pixel where
the top of the chosen layer WOULD be, so "W04, top of stack" looked past the empty air above W04 and measured
the stack on W05. The operator was offered a top tile that did not exist.

This module looks at a whole wall at once:
1. register() lines the saved camera survey up with the printed cells that are visible now (small pose
   correction, then a smooth local shift because the taped A4 pages are not perfectly placed).
2. Every slot hypothesis (empty, one tile, two tiles, each with small placement offsets) is drawn as the green
   and white faces the camera would see. The wall is solved from the near end to the far end, because near
   tiles hide far ones, keeping the best explanations of the image.
3. Depth, when there is a frame, is only used as 3D points: points whose OWN table position lies inside a
   slot. A neighbour can not leak into it.
The answer is "unsure" (None) when the slot is hidden or the second best explanation is nearly as good.

Read only: no motor, camera or file access.
"""

import contextlib
import ctypes
import glob
import os
import threading
import time

import cv2
import numpy as np

from scripts.connected_wall import marks, stacks
from scripts.discard_layout import positions

TILE, GREEN_FROM = 14.0, 8.0        # tile height, the green back starts here (tile lies face down)
LONG, SHORT = 28.6, 21.2            # 30 x 22 mm, its rounded edges look smaller
SIDE_SLOTS = [f"W{i:02}" for i in range(1, 13)] + [f"W{i:02}" for i in range(29, 41)]
DEPTH_LOW_MM = 2.5                  # this D435i reads tile tops about this much too low
# Offsets tried (mm): dx along the wall (22 mm pitch), dy across it.
ONE_DX, ONE_DY = (-12, -9, -6, -4, -2, 0, 2, 4, 6, 9, 12), (-5, -2.5, 0, 2.5, 5)
BOT_DX, BOT_DY = (-12, -8, -4, 0, 4, 8, 12), (-3, 0, 3)
REL_DX, REL_DY = (-4, 0, 4), (-3, 0, 3)     # top tile against the tile it rests on
BEAM_WIDTH = 1200.0
MIN_MARGIN = 60.0                   # log likelihood lead (sampled pixels) below which a slot is unsure
MIN_SEEN = 0.55                     # share of the slot's deciding pixels that must be visible
REGISTER_EVERY_S = 60.0
MARKER_MOVED_PX = 1.5
MARKER_MM = np.array([[48, 48, 0], [48, -48, 0], [-48, -48, 0], [-48, 48, 0]], float)
TILE_COST, OTHER_COST = 30.0, 90.0   # an extra tile must explain at least this much of the picture. Discards
                                    # beside the wall cost more, else an imagined white one hides real evidence
OVERLAP_MM, OVERLAP_COST = 2.0, 300.0   # tiles are solid: neighbours on one level may not overlap more than this
# Labels of the drawn faces
TOP, NEAR, SIDE, WHITE = 1, 2, 3, 4   # NEAR: green band on the HuBot side, in shade. SIDE: green band across


def _xy(from_left, from_hubot):
    return np.array([from_hubot - 275.0, 275.0 - from_left])


def _cells():
    return [(k, _xy(l, h), w, d) for k, l, h, w, d in [*marks(), *positions()]]


class Registration:
    """Saved survey plus a small pose correction and a smooth local shift of the print (table mm)."""

    def __init__(self, K, rvec, tvec, patches=None, shifts=None, weights=None, rms_px=None, corners=None):
        self.K, self.rvec, self.tvec = np.asarray(K, float), np.asarray(rvec, float), np.asarray(tvec, float)
        self.R = cv2.Rodrigues(self.rvec)[0]
        self.eye = -self.R.T @ self.tvec
        self.patches, self.shifts, self.weights = patches, shifts, weights
        self.rms_px, self.corners = rms_px, corners
        self.time = time.monotonic()

    @property
    def fitted(self):
        return self.patches is not None

    def project(self, xyz):
        return cv2.projectPoints(np.asarray(xyz, float).reshape(-1, 3), self.rvec, self.tvec, self.K, None)[0].reshape(-1, 2)

    def printed(self, xy):
        """Where the design point xy really is printed on the table (mm)."""
        xy = np.asarray(xy, float)
        if not self.fitted:
            return xy
        w = np.exp(-((self.patches - xy) ** 2).sum(1) / (2 * 35.0 ** 2))[:, None] * self.weights
        return xy + (w * self.shifts).sum(0) / (w.sum(0) + 0.05)

    def table(self, uv):
        rays = np.c_[(np.asarray(uv, float) - self.K[:2, 2]) / [self.K[0, 0], self.K[1, 1]], np.ones(len(uv))] @ self.R
        return (self.eye + rays * (-self.eye[2] / rays[:, 2:]))[:, :2]


_detector = None


def _marker(image):
    global _detector
    if _detector is None:
        p = cv2.aruco.DetectorParameters()
        p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        _detector = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50), p)
    found, ids, _ = _detector.detectMarkers(image)
    if ids is None or 0 not in ids.ravel():
        return None
    return found[list(ids.ravel()).index(0)].reshape(4, 2).astype(float)


def _ink(image):
    """How much darker than the paper around it each pixel is, and where plain paper can be seen."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    paper = cv2.medianBlur(gray, 15)
    ok = (paper > 110) & (cv2.dilate((greenness(image) > 0.3).astype(np.uint8), np.ones((11, 11), np.uint8)) == 0)
    return np.where(ok, np.clip(paper.astype(np.float32) - gray, 0, 60), 0).astype(np.float32), ok


def register(check, image, edges=None):
    """Registration from the printed cells in view. Falls back to the saved survey when too few are visible."""
    s = check.s
    rv0, t0 = cv2.Rodrigues(np.asarray(s.R, float))[0].ravel(), np.asarray(s.t, float).copy()
    if edges is None:
        edges = _cell_edges()
    ink, ok = _ink(image)
    x = np.zeros(6)
    half, reach = 26, 7
    grid = np.array([(a, b) for a in range(-250, 251, 30) for b in range(-260, 261, 30)], float)
    P = None
    for _ in range(3):
        reg = Registration(s.K, rv0 + x[:3], t0 + x[3:])
        lines = np.zeros(image.shape[:2], np.uint8)
        for a, b in np.rint(reg.project(edges.reshape(-1, 3)).reshape(-1, 2, 2) * 16).astype(int):
            cv2.line(lines, tuple(a.tolist()), tuple(b.tolist()), 255, 1, cv2.LINE_AA, 4)
        lines = cv2.GaussianBlur(lines, (3, 3), 0).astype(np.float32)
        pts, tgt, wgt = [], [], []
        centres = reg.project(np.c_[grid, np.zeros(len(grid))])
        for g, uv in zip(grid, centres):
            u, v = np.rint(uv).astype(int)
            m = half + reach
            if not (m < u < image.shape[1] - m and m < v < image.shape[0] - m):
                continue
            seen = ok[v - half:v + half + 1, u - half:u + half + 1]
            if seen.mean() < 0.55:
                continue
            t = lines[v - half:v + half + 1, u - half:u + half + 1] * seen
            if (t > 60).sum() < 60:
                continue
            r = cv2.matchTemplate(ink[v - m:v + m + 1, u - m:u + m + 1], t, cv2.TM_CCORR_NORMED)
            _, best, _, (i, j) = cv2.minMaxLoc(r)
            if best < 0.6 or not (2 <= i <= 2 * reach - 2 and 2 <= j <= 2 * reach - 2):
                continue
            sub = [0.5 * (a - c) / (a - 2 * r[j, i] + c) if a + c < 2 * r[j, i] - 1e-6 else 0.0
                   for a, c in ((r[j, i - 1], r[j, i + 1]), (r[j - 1, i], r[j + 1, i]))]
            sharp = [r[j, i] - 0.5 * (r[j, i - 2] + r[j, i + 2]), r[j, i] - 0.5 * (r[j - 2, i] + r[j + 2, i])]
            pts.append([*g, 0.0])
            tgt.append(uv + [i - reach + sub[0], j - reach + sub[1]])
            wgt.append(np.clip(sharp, 0, 0.3) / 0.3)
        if len(pts) < 25 or np.ptp([p[1] for p in pts]) < 200:
            return Registration(s.K, rv0, t0, corners=_marker(image))
        P, tgt, wgt = np.array(pts), np.array(tgt), np.array(wgt)
        x = _fit_pose(s.K, rv0, t0, x, P, tgt, wgt)
        if np.linalg.norm(x[3:]) > 25 or np.linalg.norm(x[:3]) > 0.08:
            return Registration(s.K, rv0, t0, corners=_marker(image))   # not a small correction: do not trust it
    reg = Registration(s.K, rv0 + x[:3], t0 + x[3:])
    err = tgt - reg.project(P)
    keep = (np.abs(err) < 4).all(1)
    shifts = reg.table(tgt) - P[:, :2]
    return Registration(s.K, rv0 + x[:3], t0 + x[3:], P[keep, :2], shifts[keep],
                        wgt[keep][:, ::-1] ** 2,        # image rows measure table x, image columns table y
                        float(np.sqrt(np.mean(err[keep] ** 2))), _marker(image))


def _fit_pose(K, rv0, t0, x, P, tgt, wgt):
    """Robust Gauss Newton on the six pose numbers."""
    for _ in range(8):
        uv, J = cv2.projectPoints(P, rv0 + x[:3], t0 + x[3:], K, None)
        e = (tgt - uv.reshape(-1, 2)).ravel()
        w = wgt.ravel() ** 2 / (1 + (e / 0.7) ** 2)
        J = J[:, :6]
        step = np.linalg.solve((J * w[:, None]).T @ J + np.diag([1.0, 1, 1, 1e-4, 1e-4, 1e-4]), (J * w[:, None]).T @ e)
        x = x + step
        if np.abs(step).max() < 1e-5:
            break
    return x


def _cell_edges():
    out = []
    for _k, c, w, d in _cells():
        x, y = c
        q = [(x - d / 2, y - w / 2, 0), (x + d / 2, y - w / 2, 0), (x + d / 2, y + w / 2, 0), (x - d / 2, y + w / 2, 0)]
        out += [(q[i], q[(i + 1) % 4]) for i in range(4)]
    h = 48.0
    return np.array(out, float)


def greenness(image):
    """0 (no green) to 1 (tile back green) per pixel. The shaded side of a tile back counts as green."""
    b, g, r = (c.astype(np.float32) for c in cv2.split(image))
    return np.clip(((g - (r + b) / 2) / (cv2.max(cv2.max(b, g), r) + 10) - 0.10) / 0.11, 0, 1)


def _faces(reg, cx, cy, z0, long_y=True, face_up=False):
    """[(label, image quad)] of one tile's faces that the camera sees, far to near drawing order."""
    hx, hy = (SHORT / 2, LONG / 2) if long_y else (LONG / 2, SHORT / 2)
    sy = np.sign(reg.eye[1] - cy) * hy
    sx = -hx                                        # the camera is always on the HuBot side
    zs = (0.0, TILE - GREEN_FROM, TILE) if face_up else (0.0, GREEN_FROM, TILE)
    labels = (SIDE, WHITE, WHITE) if face_up else (WHITE, SIDE, TOP)
    P, out = [], []
    for lo, hi, lab in ((zs[0], zs[1], labels[0]), (zs[1], zs[2], labels[1])):
        if abs(reg.eye[1] - cy) > hy:
            P += [(cx - hx, cy + sy, z0 + lo), (cx + hx, cy + sy, z0 + lo), (cx + hx, cy + sy, z0 + hi), (cx - hx, cy + sy, z0 + hi)]
            out.append(lab)
        P += [(cx + sx, cy - hy, z0 + lo), (cx + sx, cy + hy, z0 + lo), (cx + sx, cy + hy, z0 + hi), (cx + sx, cy - hy, z0 + hi)]
        out.append(NEAR if lab == SIDE else lab)
    P += [(cx - hx, cy - hy, z0 + TILE), (cx + hx, cy - hy, z0 + TILE), (cx + hx, cy + hy, z0 + TILE), (cx - hx, cy + hy, z0 + TILE)]
    out.append(labels[2])
    return out, P


class _Place:
    """One place that can hold tiles, with every hypothesis drawn once (warm up) for a fixed registration."""

    def __init__(self, reg, key, xy, wall, step=3):
        self.key, self.wall, self.xy = key, wall, xy
        hyps = [(0, ())]
        if wall:
            hyps += [(1, ((dx, dy),)) for dx in ONE_DX for dy in ONE_DY]
            hyps += [(2, ((bx, by), (bx + rx, by + ry))) for bx in BOT_DX for by in BOT_DY for rx in REL_DX for ry in REL_DY]
        else:
            hyps += [(s, ((dx, dy),)) for s in (1, -1) for dx in (-6, -2, 2, 6) for dy in (-4, 0, 4)]   # -1: face up
        self.n = np.array([h[0] for h in hyps])
        self.offsets = [h[1] for h in hyps]
        # offsets are placement errors of hand laid tiles: about 3 mm along, 2 mm across
        self.prior = np.array([-sum((TILE_COST if wall else OTHER_COST) + 4.0 * (o[0] / 4) ** 2 + 12.0 * (o[1] / 3) ** 2 for o in h[1]) for h in hyps],
                              np.float32)
        for i, h in enumerate(hyps):    # a top tile rests on its bottom tile: large relative shifts are unlikely
            if len(h[1]) == 2:
                (bx, by), (tx, ty) = h[1]
                self.prior[i] -= 5.0 * (((tx - bx) / 4) ** 2 + ((ty - by) / 3) ** 2)
        # along-wall offset of the bottom and the top tile, nan when there is none
        self.dx = np.array([[o[0] for o in h[1]] + [np.nan] * (2 - len(h[1])) for h in hyps], np.float32)
        part = [0 if not h[1] else int(np.sign(h[1][-1][0]) * (abs(h[1][-1][0]) > 3)) for h in hyps]
        self.classes = [((n, q), np.flatnonzero((self.n == n) & (np.array(part) == q)))
                        for n, q in sorted(set(zip(self.n.tolist(), part)))]
        quads, owner, labs = [], [], []
        for h, (n, offs) in enumerate(hyps):
            for lv, (dx, dy) in enumerate(offs):
                lab, P = _faces(reg, xy[0] + dx, xy[1] + dy, lv * TILE, face_up=n < 0)
                quads += P
                labs += lab
                owner += [h] * len(lab)
        q = reg.project(quads).reshape(-1, 4, 2)
        lo = np.floor(q.min((0, 1))).astype(int) - 2
        hi = np.ceil(q.max((0, 1))).astype(int) + 3
        self.x0, self.y0 = (int(v) for v in lo)
        self.w, self.h = (int(v) for v in hi - lo)
        img = np.zeros((len(hyps), self.h, self.w), np.uint8)
        qi = np.rint((q - lo) * 16).astype(np.int32)
        for h, lab, poly in zip(owner, labs, qi):
            cv2.fillConvexPoly(img[h], poly, int(lab), cv2.LINE_8, 4)
        # every third pixel: neighbouring pixels say the same thing
        v, u = np.mgrid[0:self.h, 0:self.w]
        pick = ((u + self.x0 + 2 * (v + self.y0)) % step == 0) & (img > 0).any(0)
        self.v, self.u = v[pick] + self.y0, u[pick] + self.x0
        self.labels = img[:, pick]
        self.mask = (self.labels > 0)


class StackHeight:
    """Estimator kept by the dashboard. estimate() is thread safe and returns {slot: row} for the side walls."""

    def __init__(self, check):
        self.check = check
        self.reg = None
        self.places = None
        self.edges = _cell_edges()
        self.lock = threading.Lock()
        self.last = None         # (image id, depth id, result)

    # Registration -------------------------------------------------------------
    def _refresh(self, image):
        now = time.monotonic()
        if self.reg is not None and self.reg.fitted:
            corners = _marker(image)
            moved = (corners is not None and self.reg.corners is not None
                     and np.abs(corners - self.reg.corners).mean() > MARKER_MOVED_PX)
            if not moved and now - self.reg.time < REGISTER_EVERY_S:
                return
            new = register(self.check, image, self.edges)
            if not new.fitted:
                if moved:
                    self.reg, self.places = new, None
                else:
                    self.reg.time = now      # an arm hides the print: keep the last good fit
                return
            old = [self.reg.project([[*self.reg.printed(p.xy0), 14.0]]) for p in self.places]
            fresh = [new.project([[*new.printed(p.xy0), 14.0]]) for p in self.places]
            if np.abs(np.array(old) - fresh).max() < 0.7:
                self.reg.time = now          # same fit: keep the drawn hypotheses
                return
            self.reg = new
        else:
            self.reg = register(self.check, image, self.edges)
        self.places = None

    def _build(self):
        reg, self.places = self.reg, []
        cells = {k: c for k, c, _w, _d in _cells()}
        for k in SIDE_SLOTS + [k for k in cells if k[:2] in ("DR", "DL") and int(k[2:]) >= 9]:
            p = _Place(reg, k, reg.printed(cells[k]), k.startswith("W"))
            p.xy0, p.side = cells[k], "right" if cells[k][1] < 0 else "left"
            self.places.append(p)

    # Estimate -------------------------------------------------------------------
    def estimate(self, image, depth=None):
        """{slot: dict(height, confidence, offset_mm, top_layer, reason, depth_mm, seen)} for W01..W12, W29..W40.

        height is 0, 1, 2 or None (unsure). offset_mm is the fitted centre of the top-most tile minus the
        printed slot centre (table x, y in mm)."""
        with self.lock:
            key = (id(image), id(depth))
            if self.last is not None and self.last[0] == key and self.last[1] is image and self.last[2] is depth:
                return self.last[3]
            self._refresh(image)
            if self.places is None:
                self._build()
            out = {}
            look = _likelihood(image)
            with _one_blas_thread():
                for side in ("right", "left"):
                    out.update(_solve([p for p in self.places if p.side == side], look, self.reg))
            tops = {} if depth is None else depth_tops(self.check, self.reg, depth,
                                                       {p.key: p.xy for p in self.places if p.wall})
            for k, row in out.items():
                _combine(k, row, tops.get(k), depth is not None, self.reg.fitted)
            self.last = (key, image, depth, out)
            return out


def _likelihood(image):
    """Per pixel log likelihood of each face label relative to bare table: array [label][v, u]."""
    g = greenness(cv2.GaussianBlur(image, (3, 3), 0))
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    val, sat = hsv[..., 2].astype(np.float32), hsv[..., 1]
    paper = (val > 95) & (sat < 75)
    known = np.where(g > 0.3, True, paper)           # sleeves, grippers in shadow, skin: no information
    green = g * 1.0
    # shaded green (side faces) against lit green (top faces), relative to the typical tile top nearby
    bright = float(np.median(val[g > 0.8])) if (g > 0.8).sum() > 200 else 130.0
    lit = np.clip((val / bright - 0.74) / 0.12, -1, 1) * (g > 0.5)
    top = green * 4.0 - (1 - green) * 5.0 + 2.5 * lit
    near = green * 4.0 - (1 - green) * 4.0 - 2.5 * lit
    side = green * 3.5 - (1 - green) * 2.5
    # the white half of a tile is in shade: clearly darker than the paper around it
    sheet = cv2.resize(cv2.dilate(cv2.resize(val, None, fx=0.125, fy=0.125, interpolation=cv2.INTER_AREA),
                                  np.ones((7, 7), np.uint8)), val.shape[::-1], interpolation=cv2.INTER_LINEAR)
    shade = val / np.maximum(sheet, 1)
    white = green * -3.0 + (1 - green) * 0.5 * np.clip((0.84 - shade) / 0.10, -1, 0.6)
    z = np.zeros_like(green)
    out = np.stack([z, top, near, side, white]).astype(np.float32)
    out[:, ~known] = 0
    return out, known


_BLAS = []
_BLAS_LOCK = threading.Lock()       # the thread count is process wide: one solve at a time changes it


def _blas():
    """(get, set) thread count functions of numpy's own OpenBLAS, or None."""
    if not _BLAS:
        found = None
        try:
            libs = glob.glob(os.path.join(os.path.dirname(np.__file__) + ".libs", "libscipy_openblas*.so*"))
            lib = ctypes.CDLL(libs[0]) if libs else None
            for get, put in (("scipy_openblas_get_num_threads64_", "scipy_openblas_set_num_threads64_"),
                             ("openblas_get_num_threads64_", "openblas_set_num_threads64_"),
                             ("openblas_get_num_threads", "openblas_set_num_threads")):
                if lib is not None and hasattr(lib, get) and hasattr(lib, put):
                    found = getattr(lib, get), getattr(lib, put)
                    break
        except OSError:
            pass
        _BLAS.append(found)
    return _BLAS[0]


@contextlib.contextmanager
def _one_blas_thread():
    """The beam search does many small matrix products. With all 28 OpenBLAS threads on a busy machine
    they took 0.5 to 1 s, with one thread 0.14 s (2026-12-16). The old count is put back afterwards."""
    f = _blas()
    if not f:
        yield
        return
    with _BLAS_LOCK:
        old = f[0]()
        f[1](1)
        try:
            yield
        finally:
            f[1](old)


def _solve(places, look, reg, force=None):
    """Best explanation of one side, near to far, with the lead over the best other height per slot."""
    scores, known = look
    H, W = known.shape
    x0 = max(0, min(p.x0 for p in places)); y0 = max(0, min(p.y0 for p in places))
    x1 = min(W, max(p.x0 + p.w for p in places)); y1 = min(H, max(p.y0 + p.h for p in places))
    eye = reg.eye[:2]
    order = sorted(places, key=lambda p: np.hypot(*(p.xy - eye)))
    walls = [p.key for p in order if p.wall]
    free = np.ones((1, (y1 - y0) * (x1 - x0)), np.float32)      # beams x pixels, 1 = not yet covered
    total = np.zeros(1, np.float32)
    hist = [{}]
    margins = {}
    before = None                   # the wall slot handled just before this one
    # What places still to come could explain at best. Without it a tile drawn too far along the wall looks
    # better for a while (it already covers its neighbour) and the right answer is dropped.
    hope = [np.zeros(free.shape[1], np.float32)]
    most = np.clip(scores.max(0), 0, None)
    for p in order[:0:-1]:
        h = hope[-1].copy()
        ok = (p.v >= y0) & (p.v < y1) & (p.u >= x0) & (p.u < x1)
        h[(p.v[ok] - y0) * (x1 - x0) + p.u[ok] - x0] = most[p.v[ok], p.u[ok]]
        hope.append(h)
    for p, future in zip(order, hope[::-1]):
        inside = (p.v >= y0) & (p.v < y1) & (p.u >= x0) & (p.u < x1)
        flat = (p.v[inside] - y0) * (x1 - x0) + (p.u[inside] - x0)
        lab = p.labels[:, inside]
        px = scores[:, p.v[inside], p.u[inside]]
        A = px[lab, np.arange(len(flat))]
        S = total[:, None] + free[:, flat] @ A.T + p.prior[None]
        if p.wall and before is not None:
            # order is near to far: p is one pitch further along x than the slot before it
            near_dx = before.dx[[h[before.key][1] for h in hist]]                      # beams x 2 levels
            over = np.nan_to_num(near_dx[:, None, :] - p.dx[None] - (p.xy[0] - before.xy[0] - SHORT), nan=-99.0)
            S = S - OVERLAP_COST * np.clip(over - OVERLAP_MM, 0, None).sum(2)
        covered = (p.labels[:, inside] > 0).astype(np.float32)
        rank = S + (free @ future)[:, None] - (free[:, flat] * future[flat]) @ covered.T
        # keep the best beams for every height combination of the last three wall slots
        recent = [k for k in walls if k in hist[0]][-2:]
        groups = {}
        for b in range(len(total)):
            tail = tuple(hist[b][k][0] for k in recent)
            for (n, part), idx in p.classes:
                if force and p.wall and n != force[p.key]:
                    continue
                c = int(idx[rank[b, idx].argmax()])
                groups.setdefault(tail + ((n, part) if p.wall else ()), []).append((float(rank[b, c]), b, c))
        # One beam for every height of the last three slots and shift of the last one: a wrong lead early on
        # (a tile half a slot off explains its neighbour too) must not drop the truth.
        pick = sorted((t for v in groups.values() for t in sorted(v, reverse=True)[:2]), reverse=True)
        pick = [t for t in pick if t[0] > pick[0][0] - BEAM_WIDTH]
        mask = p.mask[:, inside]
        nf = free[[b for _, b, _ in pick]]
        for i, (_, b, c) in enumerate(pick):
            nf[i, flat[mask[c]]] = 0
        hist = [{**hist[b], p.key: (int(p.n[c]), c)} for _, b, c in pick]
        free, total = nf, np.array([S[b, c] for _, b, c in pick], np.float32)
        lead = np.array([t[0] for t in pick])
        if p.wall:
            before = p
        done = [k for k in walls if k in hist[0]]
        for k in (done[-3:-2] if p.wall else []):
            margins[k] = _margin(k, hist, lead)
    for k in walls[-3:]:
        margins.setdefault(k, _margin(k, hist, total))
    if force is not None:
        return float(total[0]), hist[0]
    best = hist[0]
    out = {}
    by = {p.key: p for p in places}
    for k in walls:
        n, c = best[k]
        p = by[k]
        ok = known[np.clip(p.v, 0, H - 1), np.clip(p.u, 0, W - 1)] & (p.v < H) & (p.u < W) & (p.v >= 0) & (p.u >= 0)
        # the pixels where the heights differ: tops of one and two tiles at zero offset
        core = p.labels[(p.n > 0) & (np.abs(p.prior) < 1e-6)] == TOP
        core = core.any(0) if len(core) else p.mask.any(0)
        # ... that are not hidden by tiles in front of this slot in the best explanation
        off = p.offsets[c][-1] if n else (0.0, 0.0)
        out[k] = dict(height=n, margin=margins[k][0], second=margins[k][1], seen=float(ok[core].mean()),
                      offset_mm=[float(off[0]), float(off[1])])
    return out


def _margin(k, hist, total):
    n = hist[0][k][0]
    other = [(float(t), h[k][0]) for t, h in zip(total, hist) if h[k][0] != n]
    if not other:
        return 600.0, None
    t, m = max(other)
    return float(total[0]) - t, m


DEPTH_EMPTY_BELOW, DEPTH_ONE, DEPTH_TWO_ABOVE = 5.0, (9.0, 19.0), 21.0   # mm; this D435i: 0 +-3, 11 to 14, 22 to 33
DEPTH_MIN_POINTS = 25
# 2026-12-16 validation: the picture alone was wrong on 1 of 9 decided slots of a held out image (empty W06 behind
# a stack read as two tiles), depth plus picture made 0 errors on 689 decided slots. So without depth: unsure.
RGB_ALONE_DECIDES = False
SLOT_HALF_MM = (6.0, 9.0)           # depth window around the printed slot centre (along, across the wall)


def depth_tops(check, reg, depth, slots):
    """{slot: (median height mm or None, points, low, high)} from depth points whose OWN 3D table position lies
    inside the slot (within SLOT_HALF_MM of the re-aligned printed centre). Points on a neighbour's top or side
    face have the neighbour's position, so they can not leak in, unlike a fixed pixel window."""
    v, u = np.nonzero(depth)
    z = depth[v, u] * check.scale
    cam = np.column_stack(((u - check.K[0, 2]) / check.K[0, 0] * z, (v - check.K[1, 2]) / check.K[1, 1] * z, z))
    p = ((cam @ check.R.T + check.t) - reg.tvec) @ reg.R
    p = p[(np.abs(np.abs(p[:, 1]) - 185) < 25) & (np.abs(p[:, 2]) < 60)]
    out = {}
    for k, c in slots.items():
        q = p[(np.abs(p[:, 0] - c[0]) < SLOT_HALF_MM[0]) & (np.abs(p[:, 1] - c[1]) < SLOT_HALF_MM[1]), 2]
        if len(q) < DEPTH_MIN_POINTS:
            out[k] = (None, len(q), None, None)
        else:
            lo, mid, hi = np.percentile(q, [20, 50, 80])
            out[k] = (float(mid), len(q), float(lo), float(hi))
    return out


def depth_count(top):
    """(0, 1, 2 or None, why) from one depth_tops entry."""
    mm, n, lo, hi = top
    if mm is None:
        return None, f"depth sees only {n} points there (hidden behind a taller neighbour?)"
    if lo < DEPTH_EMPTY_BELOW < hi - 4 or (lo < DEPTH_TWO_ABOVE - 2 < hi - 4 and hi > DEPTH_TWO_ABOVE):
        return None, f"depth is mixed there ({lo:.0f} to {hi:.0f} mm)"
    if mm < DEPTH_EMPTY_BELOW:
        return 0, f"depth {mm:.0f} mm"
    if DEPTH_ONE[0] <= mm <= DEPTH_ONE[1]:
        return 1, f"depth {mm:.0f} mm"
    if mm >= DEPTH_TWO_ABOVE:
        return 2, f"depth {mm:.0f} mm"
    return None, f"depth {mm:.0f} mm is between the layers"


def _name(n):
    return {0: "is empty", 1: "has one tile", 2: "has two tiles"}[n]


def _combine(k, row, top, have_depth, fitted):
    """Final answer for one slot. Depth sampled inside the slot decides (measured: 0 +-3, one tile 11 to 14,
    two tiles 22 to 33 mm). The RGB fit decides alone only without depth, when it is clear and the print is
    lined up. Disagreement lowers the confidence and is reported, the depth answer stands."""
    n, margin, seen = row["height"], row.pop("margin"), row["seen"]
    second = row.pop("second")
    row["rgb_height"] = n
    rgb_ok, rgb_why = True, ""
    if not fitted:
        rgb_ok, rgb_why = False, "the printed cells are not visible enough to line up the camera"
    elif seen < MIN_SEEN:
        rgb_ok, rgb_why = False, "an arm or something dark hides it"
    elif margin < MIN_MARGIN:
        rgb_ok, rgb_why = False, f"the picture fits {n} and {second} tiles almost equally well"
    rgb_conf = float(np.clip(margin / (3 * MIN_MARGIN), 0, 1)) * float(np.clip(seen / 0.9, 0, 1))
    row["depth_mm"] = None if top is None or top[0] is None else round(top[0], 1)
    d, d_why = (None, "no depth frame") if top is None else depth_count(top)
    offset = row.pop("offset_mm")
    if d is not None:
        agree = rgb_ok and n == d
        conf = 0.95 if agree else (0.6 if not rgb_ok else 0.5)
        note = "" if agree else (f", picture unclear ({rgb_why})" if not rgb_ok else f", picture suggests {n}")
        row.update(height=d, confidence=conf, reason=f"{k} {_name(d)} ({d_why}{note})",
                   offset_mm=offset if agree and d else None)
    elif rgb_ok and not have_depth and RGB_ALONE_DECIDES:
        row.update(height=n, confidence=round(min(rgb_conf, 0.7), 2), reason=f"{k} {_name(n)} (picture only, no depth)",
                   offset_mm=offset if n else None)
    else:
        why = d_why if have_depth else rgb_why
        if have_depth and not rgb_ok:
            why += f"; picture: {rgb_why}"
        elif have_depth:
            why += f"; picture suggests {n}"
        row.update(height=None, confidence=round(min(rgb_conf, 0.3), 2), reason=f"{k} unsure: {why}",
                   offset_mm=None)
    row["top_layer"] = {None: None, 0: None, 1: "lower", 2: "upper"}[row["height"]]


# Shared estimators and the layer question ------------------------------------------------------------------
_shared, _shared_lock = {}, threading.Lock()


def for_check(check):
    """One estimator per PickupCheck (the registration and drawn hypotheses are reused between calls)."""
    with _shared_lock:
        est = _shared.get(id(check))
        if est is None or est.check is not check:
            est = _shared[id(check)] = StackHeight(check)
        return est


def layer_refusal(slot, layer, row):
    """Plain refusal when the chosen layer can not be on this slot, else "". row from estimate()."""
    n = None if row is None else row.get("height")
    if n is None:
        return ""
    if n == 0:
        return f"{slot} is empty. Choose another slot"
    if n == 1 and layer == "upper":
        return f"{slot} has one tile. Choose Single or bottom"
    if n == 2 and layer == "lower":
        return f"{slot} has two tiles. Take the top tile first: choose Top of stack"
    return ""
