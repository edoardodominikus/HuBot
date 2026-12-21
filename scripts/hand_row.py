"""Where the standing hand tiles really are, from one wrist picture (2026-12-16).

The first real hu dry run found the tiles pushed together (about 22.3 mm apart, the printed slots are 23 mm), so the
row had drifted 9 mm at H16 and the last slot was empty. From behind and above, the top side of every standing tile
shows a green and a white band. Rectified on the plane of the tile tops, the tiles are separated by dark lines, and
the row ends where the green band ends. No learned model, no motors."""

import cv2
import numpy as np

TOP_MM = 30.0             # height of the tile tops
WIDTH_MM = 22.0
WIDTH_RANGE_MM = (20.3, 24.2)   # a measured tile must be this wide (touching tiles measure 22.2 to 22.5)
PX = 5                    # rectified pixels per mm
REACH_MM = 60.0           # along the row each side of the target: further away the view is too oblique
X_SEARCH_MM = 5.0         # the row may stand this far from its printed line, across the row
BAND_MM = 4.0             # height of the green and of the white band compared at the seam
GREEN_STEP = 8.0          # the green band is at least this much greener than the white one
NOTCH_MIN = 8.0           # a line between two tiles is this much darker than the tiles beside it (grey levels)


def rectified(model, frame, q, centre_xy_mm):
    """(view, valid, ys): the plane of the tile tops around centre (model frame mm). Rows run along x (top row is
    the far side from HuBot), columns along the row from +y to -y."""
    cx, cy = (float(v) for v in centre_xy_mm)
    ys = np.arange(cy + REACH_MM, cy - REACH_MM, -1 / PX)
    xs = np.arange(cx + 16, cx - 16, -1 / PX)
    Y, X = np.meshgrid(ys, xs)
    px = model.project(q, np.stack([X, Y, np.full_like(X, TOP_MM)], -1).reshape(-1, 3) / 1000)
    px = np.nan_to_num(px, nan=-1e4, posinf=-1e4, neginf=-1e4).clip(-1e4, 1e4).reshape(*X.shape, 2).astype(np.float32)
    view = cv2.remap(frame, px[..., 0], px[..., 1], cv2.INTER_LINEAR)
    seen = np.full(frame.shape[:2], 255, np.uint8)
    cv2.fillPoly(seen, [np.asarray(model.finger_mask, np.int32)], 0)
    valid = cv2.remap(seen, px[..., 0], px[..., 1], cv2.INTER_NEAREST) > 0
    return view, valid, xs, ys


def _band(img, seam, lo_mm, hi_mm):
    """Mean of img over lo..hi mm below the seam row of every column."""
    k = np.arange(int(round(lo_mm * PX)), int(round(hi_mm * PX)))
    r = np.clip(seam[None, :] + k[:, None], 0, img.shape[0] - 1).astype(int)
    return np.take_along_axis(img, r, 0).mean(0)


def measure(model, frame, q, centre_xy_mm):
    """dict(tiles=[dict(lo, hi, x)] high y first, cuts=[(y, kind)], cover) in the model frame: lo and hi are the
    tile's two sides along the row, x its green and white seam. kind: 'line' between two tiles, 'top' where the row
    ends with the tile on the lower y side, 'bottom' with the tile on the higher y side. cover(lo, hi): how much of
    that stretch of the row is (seen, seen and standing tile). ValueError when nothing is seen."""
    view, valid, xs, ys = rectified(model, frame, q, centre_xy_mm)
    f = cv2.GaussianBlur(view, (3, 3), 0).astype(np.float32)
    grey, greenness = f.mean(2), f[..., 1] - (f[..., 0] + f[..., 2]) / 2
    n, b = len(ys), int(BAND_MM * PX)
    # step[r, c]: how much greener the band above row r is than the band below it
    c0 = np.vstack([np.zeros((1, n)), np.cumsum(greenness, 0)])
    v0 = np.vstack([np.zeros((1, n)), np.cumsum(valid.astype(float), 0)])
    rows = np.arange(b, len(xs) - b)
    step = ((c0[rows] - c0[rows - b]) - (c0[rows + b] - c0[rows])) / b
    step[(v0[rows + b] - v0[rows - b]) < 2 * b - 0.5] = np.nan
    seen = np.isfinite(step).all(0)
    if seen.sum() < WIDTH_MM * PX / 2:
        raise ValueError("the hand row is hidden in the wrist view")
    near = np.abs(xs[rows] - centre_xy_mm[0]) <= X_SEARCH_MM
    score = np.where(near, np.clip(step[:, seen], 0, 40).mean(1), -1)
    r0 = int(score.argmax())
    k = int(2.5 * PX)
    win = np.nan_to_num(step[max(0, r0 - k):r0 + k + 1], nan=-1.0)
    seam = rows[max(0, r0 - k)] + win.argmax(0)
    tile = seen & (win.max(0) >= GREEN_STEP)
    closed = cv2.morphologyEx(tile.astype(np.uint8)[None], cv2.MORPH_CLOSE, np.ones((1, int(2.5 * PX)), np.uint8))[0] > 0
    tile = closed & seen
    if tile.sum() < WIDTH_MM * PX / 2:
        raise ValueError("no standing tiles seen in the wrist view")
    seam = cv2.medianBlur(seam.astype(np.float32)[None], 5)[0]
    dark = np.zeros(n, np.float32)
    for lo, hi in ((-BAND_MM, -1.0), (1.0, BAND_MM)):
        p = _band(grey, seam, lo, hi).astype(np.float32)[None]
        side = np.ones((1, int(5 * PX)), np.uint8)
        dark += (cv2.morphologyEx(p, cv2.MORPH_CLOSE, side) - p)[0] / 2      # narrow dips only
    edge = np.flatnonzero(np.diff(tile.astype(int)))
    cuts = []                                          # (strength, column, kind)
    for c in edge:
        gap = slice(max(0, c - 2 * PX), c + 2 * PX)
        if seen[gap].all() and 2 * PX < c < n - 2 * PX:
            cuts.append((1e3, c + 0.5, "bottom" if tile[c] else "top"))     # a real end, not the jaws in front
    for c in range(2, n - 2):
        if tile[c] and dark[c] >= NOTCH_MIN and dark[c] == dark[max(0, c - 2 * PX):c + 2 * PX + 1].max():
            cuts.append((float(dark[c]), float(c), "line"))
    keep = []
    for cut in sorted(cuts, reverse=True):
        if all(abs(cut[1] - o[1]) > 15 * PX or ("line" not in (cut[2], o[2])) for o in keep):
            keep.append(cut)
    keep.sort(key=lambda t: t[1])
    y_at = lambda c: float(np.interp(c, np.arange(n), ys))
    tiles = []
    for a, d in zip(keep, keep[1:]):
        i, j = int(a[1]) + 1, int(d[1])
        if j <= i or tile[i:j].mean() < 0.9 or not WIDTH_RANGE_MM[0] <= y_at(a[1]) - y_at(d[1]) <= WIDTH_RANGE_MM[1]:
            continue
        tiles.append(dict(lo=round(y_at(d[1]), 2), hi=round(y_at(a[1]), 2),
                          x=round(float(np.interp(np.median(seam[i:j]), np.arange(len(xs)), xs)), 2)))

    def cover(lo, hi):
        part = (ys >= lo) & (ys <= hi)
        n_all = max(1, int(round((hi - lo) * PX)))
        return float((part & seen).sum() / n_all), float((part & tile).sum() / n_all)

    return dict(tiles=tiles, cuts=[(round(y_at(c[1]), 2), c[2]) for c in keep], cover=cover)


SLOT_PITCH_MM = 23.0      # printed
TOUCH_MM = 22.3           # centre to centre when the tiles are pushed together (measured 2026-12-16)
DRIFT_PER_SLOT = (SLOT_PITCH_MM - TOUCH_MM) / 2     # expected change of offset per slot: between spread and touching
EDGE_OFF_MM = 5.0         # one visible edge names a tile only this close to where it is expected
GUESS_SLOTS = 3           # an unseen tile takes the offset of a measured one at most this many slots away
AMBIGUOUS_MM = 2.0


class HandRow:
    """Where every hand tile stands along the row, from the wrist pictures of one run. Offsets are table mm from the
    printed slot (slot_y: slot number -> printed y), kept between pictures."""

    def __init__(self, slot_y):
        self.slot_y = dict(slot_y)
        self.off = {}

    def expect(self, n):
        """Offset slot n probably has, from the nearest measured tile."""
        if not self.off:
            return 0.0
        m = min(self.off, key=lambda s: (abs(s - n), s))
        return self.off[m] - DRIFT_PER_SLOT * (n - m)

    def tile_shift(self, seen, *shifts_y):
        """(shift y, tiles matched, worst residual mm): the shift (table minus model, mm) that puts this picture's
        tiles on the tiles earlier pictures measured, starting from the first of shifts_y that matches best, or None.
        2026-12-16: above H01 the printed layout lined up 11 mm wrong (margin 0.35), but the tile edges in the same
        picture still showed the error of the neighbouring slots."""
        if not seen or not seen["tiles"] or not self.off:
            return None
        known = np.array([self.slot_y[n] + o for n, o in sorted(self.off.items())])
        best = None
        for s in shifts_y:
            if s is None:
                continue
            d = []
            for t in seen["tiles"]:
                y = (t["lo"] + t["hi"]) / 2 + s
                j = int(np.argmin(np.abs(known - y)))
                if abs(known[j] - y) < SLOT_PITCH_MM / 2 - 1:
                    d.append(known[j] - y)
            if d:
                r = float(np.median(d))
                fit = (abs(r) + float(np.abs(np.subtract(d, r)).max()), s + r, len(d), float(np.abs(np.subtract(d, r)).max()))
                if best is None or fit[0] < best[0]:
                    best = fit
        return None if best is None else best[1:]

    def y(self, n):
        return self.slot_y[n] + self.off.get(n, self.expect(n))

    def _names(self, ys):
        """Slot numbers of tiles at table y (ascending), counted along the row, so a row that drifted by almost half
        a slot is still named in order."""
        steps = [int(round((y - ys[0]) / ((SLOT_PITCH_MM + TOUCH_MM) / 2))) for y in ys]
        fits = []
        for first in self.slot_y:
            names = [first + s for s in steps]
            if len(set(names)) == len(names) and all(n in self.slot_y for n in names):
                fits.append((abs(np.mean([y - self.slot_y[n] - self.expect(n) for y, n in zip(ys, names)])), names))
        fits.sort()
        if not fits or fits[0][0] > SLOT_PITCH_MM / 2 + 1 or \
                len(fits) > 1 and fits[1][0] - fits[0][0] < AMBIGUOUS_MM:
            raise ValueError("the tiles stand about half a slot from their printed places, so they cannot be named")
        return fits[0][1]

    def read(self, n, seen, shift_y, standing):
        """Use one measure() picture taken above slot n. Returns dict(how, y, off): how is 'tile' (both sides seen),
        'edge' (one side), 'empty' (the place is in view and no tile stands there), 'guess' (from the neighbours)
        or 'printed'. y: tile centre, table mm. standing: slot numbers that may have a tile standing."""
        tiles = sorted(((t["lo"] + t["hi"]) / 2 + shift_y, t) for t in seen["tiles"]) if seen else []
        now = {}
        if tiles:
            for (y, _), m in zip(tiles, self._names([y for y, _ in tiles])):
                if m in standing:
                    now[m] = y - self.slot_y[m]
        self.off.update(now)
        near = self.off and min(abs(m - n) for m in self.off) <= GUESS_SLOTS
        out = lambda how, off: dict(how=how, off=round(float(off), 2), y=float(self.slot_y[n] + off),
                                    tiles={m: round(float(o), 2) for m, o in sorted(now.items())})
        if n in now:
            return out("tile", now[n])
        want = self.slot_y[n] + self.expect(n)
        if seen:
            best = None
            for y, kind in seen["cuts"]:
                for side in (-1, 1):                # the tile lies on the lower / higher y side of this edge
                    if kind == ("bottom" if side < 0 else "top"):
                        continue
                    if kind != "line":
                        a, b = sorted((y + side * 1.0, y + side * 9.0))
                        vis, tile = seen["cover"](a, b)
                        if vis < 0.5 or tile < 0.9 * vis:
                            continue
                    c = y + shift_y + side * TOUCH_MM / 2
                    if abs(c - want) <= EDGE_OFF_MM and (best is None or abs(c - want) < abs(best - want)):
                        best = c
            if best is not None:
                self.off[n] = best - self.slot_y[n]
                return out("edge", self.off[n])
            vis, tile = seen["cover"](want - shift_y - 7.0, want - shift_y + 7.0)
            if near and vis >= 0.85 and tile <= 0.1:
                return out("empty", self.expect(n))
        return out("guess", self.off.get(n, self.expect(n))) if near else out("printed", 0.0)

    def apart(self, n, m):
        """Distance (mm, > 0) along the row between the centres of tiles n and m, never less than touching."""
        d = abs(self.y(m) - self.y(n))
        return max(d, abs(m - n) * (TOUCH_MM - 0.2))
