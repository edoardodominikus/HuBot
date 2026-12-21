"""Which wall slot is the wrist camera looking at? Line up the printed table layout in the wrist view.

2026-12-15: the right arm model is about 13 to 16 mm off over its wall (W01 to W06), more than half the
22 mm wall pitch, so comparing the wrist detection with the slot in absolute model coordinates either
refuses the right tile or could accept a neighbour. The printed sheet is in the same wrist image:
every cell outline (210 cells, scripts/connected_wall.marks and discard_layout.positions) and the
marker border. A small shift and turn of the model's table plane that puts those printed lines on the
ink says where the camera really is, locally, to a few mm.

Only the slot decision uses this. Motion keeps using the model frame tile minus the model frame jaw
position, where the model error cancels.
"""

import cv2
import numpy as np

from scripts.connected_wall import marks
from scripts.discard_layout import positions

HALF_MM = 60             # top-down window around the target, 1 mm per pixel
MAX_SHIFT_MM = 30        # model error searched (seen: about 16 mm)
YAWS_DEG = np.arange(-6.0, 6.01, 1.0)
DT_CAP_MM = 6.0          # a printed line further than this from ink counts as missing
MIN_POINTS = 150         # template points on visible, unmasked paper
MARGIN_MIN_MM = 0.2      # target hypothesis must beat every other slot assignment by this much (seen 0.43 to 0.58)
MARKER_HALF_MM = 48.0
MARKER_COVER_MM = 56.0   # the marker sticker (black square plus margin) hides the cell lines under it (DH03 to DH06)
HIDDEN_COST_MM = DT_CAP_MM / 2   # a printed line we cannot see (tile, jaw, held tile) costs this, whatever the shift
HALF_PITCH_MM = 11.0     # wall tiles are 22 mm apart


def _template_points(step=1.0):
    """Printed cell outlines and the marker border, table mm."""
    segs = []
    for _k, from_left, from_hubot, width, depth in [*marks(), *positions()]:
        x, y = from_hubot - 275.0, 275.0 - from_left
        c = [(x - depth / 2, y - width / 2), (x + depth / 2, y - width / 2),
             (x + depth / 2, y + width / 2), (x - depth / 2, y + width / 2)]
        segs += [(c[i], c[(i + 1) % 4]) for i in range(4)]
    h = MARKER_HALF_MM
    m = [(-h, -h), (h, -h), (h, h), (-h, h)]
    segs += [(m[i], m[(i + 1) % 4]) for i in range(4)]
    pts = []
    for i, (a, b) in enumerate(segs):
        a, b = np.asarray(a), np.asarray(b)
        n = max(2, int(np.linalg.norm(b - a) / step))
        p = a + (b - a) * np.linspace(0, 1, n)[:, None]
        if i < len(segs) - 4:   # cell lines: not where the marker sticker covers the print
            p = p[(np.abs(p[:, 0]) > MARKER_COVER_MM) | (np.abs(p[:, 1]) > MARKER_COVER_MM)]
        pts.append(p)
    return np.vstack(pts)


TEMPLATE_MM = _template_points()


def _rot(deg):
    a = np.deg2rad(deg)
    return np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])


def ink_and_mask(view, valid):
    """Printed lines (darker than the paper around them) and the pixels that can not show them."""
    gray = cv2.cvtColor(view, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(view, cv2.COLOR_BGR2HSV)
    green = cv2.inRange(hsv, (30, 40, 30), (90, 255, 255)) > 0   # tile backs
    bad = cv2.dilate((green | ~valid).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    bg = cv2.medianBlur(gray, 15).astype(np.int16)
    ink = ((bg - gray.astype(np.int16)) > 18) & ~bad
    return ink, bad


def register(model, frame, q, centre_mm, half_mm=HALF_MM, max_shift_mm=MAX_SHIFT_MM, yaws=YAWS_DEG):
    """All (score, yaw_deg, tx, ty, points) hypotheses, best first. A hypothesis maps model frame table
    points to the printed layout: table = R(yaw) (model - centre) + centre + t. Score is the mean distance
    (mm, capped) from the shifted printed lines to the nearest ink, lower is better. Printed lines inside the
    window but on hidden pixels count HIDDEN_COST_MM (2026-12-15: averaging only the visible ones rewarded
    shifts that pushed hard lines under the jaws or the tiles). `points` is the number of visible ones."""
    cx, cy = float(centre_mm[0]), float(centre_mm[1])
    view, valid, _ = model.topdown(frame, q, (cx / 1000, cy / 1000), 0.0, half_mm=half_mm)
    ink, bad = ink_and_mask(view, valid)
    dt = np.minimum(cv2.distanceTransform((~ink).astype(np.uint8) * 255, cv2.DIST_L2, 3), DT_CAP_MM)
    n, s = 2 * half_mm, int(max_shift_mm)
    good = (~bad).astype(np.float32)
    img = cv2.copyMakeBorder((dt * good).astype(np.float32), 2 * s, 2 * s, 2 * s, 2 * s, cv2.BORDER_CONSTANT, value=0)
    msk = cv2.copyMakeBorder(good, 2 * s, 2 * s, 2 * s, 2 * s, cv2.BORDER_CONSTANT, value=0)
    win = cv2.copyMakeBorder(np.ones_like(good), 2 * s, 2 * s, 2 * s, 2 * s, cv2.BORDER_CONSTANT, value=0)
    out = []
    for yaw in yaws:
        # printed points in the model frame at zero shift: R^T (table - centre) + centre
        p = (TEMPLATE_MM - [cx, cy]) @ _rot(yaw) + [cx, cy]
        u = np.rint(half_mm - (p[:, 1] - cy)).astype(int) + s     # template canvas covers the view +- s
        v = np.rint(half_mm - (p[:, 0] - cx)).astype(int) + s
        k = (u >= 0) & (u < n + 2 * s) & (v >= 0) & (v < n + 2 * s)
        tpl = np.zeros((n + 2 * s, n + 2 * s), np.float32)
        tpl[v[k], u[k]] = 1.0
        num = cv2.matchTemplate(img, tpl, cv2.TM_CCORR)
        cnt = cv2.matchTemplate(msk, tpl, cv2.TM_CCORR)
        tot = cv2.matchTemplate(win, tpl, cv2.TM_CCORR)
        for j, i in zip(*np.nonzero(cnt >= MIN_POINTS)):
            du, dv = i - s, j - s                       # view pixel shift of the printed lines
            shift_model = np.array([-dv, -du], float)   # model frame mm (x = -v, y = -u)
            t = -_rot(yaw) @ shift_model                # model = R^T (table - c - t) + c  =>  t = -R shift
            score = (num[j, i] + HIDDEN_COST_MM * (tot[j, i] - cnt[j, i])) / tot[j, i]
            out.append((float(score), float(yaw), float(t[0]), float(t[1]), int(round(cnt[j, i]))))
    out.sort(key=lambda h: h[0])
    return dict(centre=[cx, cy], hypotheses=out)


def to_table(h, centre, xy_model):
    return _rot(h[1]) @ (np.asarray(xy_model, float) - centre) + centre + [h[2], h[3]]


def slot_gate(reg, tiles, target_xy, target_yaw, match, margin_min=MARGIN_MIN_MM):
    """(model frame tile on the target slot, info), or ValueError with a plain reason.

    For every hypothesis, which detection (if any) sits on the target slot? The best hypothesis must put
    exactly one there, and every hypothesis that assigns the slot differently (empty, another detection
    or two) must score worse by margin_min."""
    hyps = reg["hypotheses"]
    if not hyps:
        raise ValueError("the wrist camera could not see enough of the printed layout to check the slot")
    if not tiles:
        raise ValueError("no tile detected in the wrist camera")
    centre = np.asarray(reg["centre"], float)
    a = np.deg2rad(0.0 if target_yaw is None else target_yaw)
    along, across = np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)])
    H = np.array([h[1:4] for h in hyps])                                   # yaw, tx, ty
    xy = np.array([[t["x_mm"], t["y_mm"]] for t in tiles], float)
    c, s = np.cos(np.deg2rad(H[:, 0])), np.sin(np.deg2rad(H[:, 0]))
    d = xy[None] - centre
    tx = c[:, None] * d[..., 0] - s[:, None] * d[..., 1] + centre[0] + H[:, 1:2]
    ty = s[:, None] * d[..., 0] + c[:, None] * d[..., 1] + centre[1] + H[:, 2:3]
    off = np.stack([tx - target_xy[0], ty - target_xy[1]], -1)
    on = (np.abs(off @ across) <= match["across_mm"]) & (np.abs(off @ along) <= match["along_mm"])
    if target_yaw is not None:
        tile_yaw = np.array([t["yaw_deg"] for t in tiles], float)
        on &= np.abs((tile_yaw[None] + H[:, :1] - target_yaw + 90) % 180 - 90) <= 15
    count = on.sum(1)
    assign = np.where(count == 1, on.argmax(1), np.where(count == 0, -1, -2))
    score = np.array([h[0] for h in hyps])
    b = 0  # hypotheses are sorted best first
    info = dict(score_mm=round(score[b], 3), yaw_deg=hyps[b][1], shift_mm=[hyps[b][2], hyps[b][3]],
                points=hyps[b][4])
    if assign[b] < 0:
        where = "nothing" if assign[b] == -1 else "two detections"
        raise ValueError(f"after lining up the printed layout the wrist camera sees {where} on the slot "
                         f"(shift {hyps[b][2]:+.0f}, {hyps[b][3]:+.0f} mm)")
    # Rivals put the chosen tile clearly elsewhere (past half the 22 mm pitch across, or off the tile
    # along) or another detection on the slot. Hypotheses in between are the same answer, slightly off.
    k = assign[b]
    elsewhere = (np.abs(off[:, k] @ across) > HALF_PITCH_MM) | (np.abs(off[:, k] @ along) > match["along_mm"] + 5)
    other = elsewhere | (on.sum(1) - on[:, k] > 0)
    margin = float(score[other].min() - score[b]) if other.any() else float("inf")
    info.update(margin_mm=round(margin, 3), table_mm=[round(float(tx[b, assign[b]]), 1), round(float(ty[b, assign[b]]), 1)])
    if margin < margin_min:
        raise ValueError(f"the printed layout lines up almost as well with another slot (margin {margin:.2f} mm, "
                         f"need {margin_min:.2f}); not sure which tile is the target")
    return tiles[int(assign[b])], info


ROW_DRIFT_MAX_MM = 10.0     # stacks may sit this far along their row from the printed cells (half pitch is 11)
ROW_DRIFT_SPREAD_MM = 4.5  # ... all by about the same amount
ROW_DRIFT_MIN_STACKS = 3   # ... seen on at least this many stacks of the row
ROW_DRIFT_BACK_MM = 5.0    # rows are laid from their first slot: a drift back toward it beyond this is refused
                           # (it would be a drift of more than half a pitch forward, read one slot off)


def row_drift_gate(reg, tiles, target_xy, target_yaw, match, margin_min=MARGIN_MIN_MM):
    """2026-12-15 (real left runs 20261215-204319 W40 and -211000 W38): when the stacks of a wall row sit a few
    mm from their printed cells, all in the same direction (12 stacks of slightly wide tiles add up), the normal
    gate finds nothing within 8 mm of the slot. Accept the stack on the target slot only if, under the best
    layout hypothesis: at least ROW_DRIFT_MIN_STACKS stacks of the target's row are seen, their offsets along
    the row agree within ROW_DRIFT_SPREAD_MM, the common drift is at most ROW_DRIFT_MAX_MM, exactly one stack is
    nearest the target slot, and every hypothesis that moves the layout by half a pitch or more scores worse by
    margin_min. Returns (model frame tile, info) or ValueError."""
    from scripts.layout_target import WALL
    hyps = reg["hypotheses"]
    if not hyps or not tiles:
        raise ValueError("row drift check: no layout hypothesis or no tile")
    centre = np.asarray(reg["centre"], float)
    target_xy = np.asarray(target_xy, float)
    tgt = min(WALL, key=lambda k: np.linalg.norm(np.asarray(WALL[k][0], float) - target_xy))
    yaw0 = WALL[tgt][1] if target_yaw is None else float(target_yaw)
    a = np.deg2rad(yaw0)
    along, across = np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)])   # across = row direction
    run = {k: float((np.asarray(xy, float) - target_xy) @ across) for k, (xy, yaw) in WALL.items()
           if abs((yaw - yaw0 + 90) % 180 - 90) < 1 and abs((np.asarray(xy, float) - target_xy) @ along) < 5}
    h = hyps[0]
    rows = []
    for i, t in enumerate(tiles):
        if t.get("yaw_deg") is not None and abs((t["yaw_deg"] + h[1] - yaw0 + 90) % 180 - 90) > 15:
            continue
        d = to_table(h, centre, [t["x_mm"], t["y_mm"]]) - target_xy
        if abs(d @ along) > match["along_mm"]:
            continue
        s = float(d @ across)
        k = min(run, key=lambda k: abs(s - run[k]))
        rows.append((i, k, s - run[k]))
    if len(rows) < ROW_DRIFT_MIN_STACKS:
        raise ValueError(f"row drift check: only {len(rows)} stacks of the row seen (need {ROW_DRIFT_MIN_STACKS})")
    drift = float(np.median([r[2] for r in rows]))
    spread = max(abs(r[2] - drift) for r in rows)
    info = dict(score_mm=round(h[0], 3), yaw_deg=h[1], shift_mm=[h[2], h[3]], points=h[4], row_drift_mm=round(drift, 1),
                row_spread_mm=round(spread, 1), row_stacks={r[1]: round(r[2], 1) for r in rows})
    if abs(drift) > ROW_DRIFT_MAX_MM:
        raise ValueError(f"row drift check: the stacks sit {drift:+.0f} mm along the row from the print, more than "
                         f"{ROW_DRIFT_MAX_MM:.0f}")
    ks = sorted(run, key=lambda k: int(k[1:]))
    forward = np.sign(np.polyfit([int(k[1:]) for k in ks], [run[k] for k in ks], 1)[0]) if len(ks) > 1 else 0.0
    info["row_drift_forward_mm"] = round(float(drift * forward), 1)
    if drift * forward < -ROW_DRIFT_BACK_MM:
        raise ValueError(f"row drift check: the stacks sit {abs(drift):.0f} mm back toward the start of the row; "
                         "a row laid from its start drifts the other way, so this may be one slot off")
    if spread > ROW_DRIFT_SPREAD_MM:
        raise ValueError(f"row drift check: the stacks are not shifted evenly (spread {spread:.1f} mm, "
                         f"limit {ROW_DRIFT_SPREAD_MM:.1f})")
    on = [r for r in rows if r[1] == tgt]
    if len(on) != 1:
        raise ValueError(f"row drift check: {'no stack' if not on else 'two stacks'} on {tgt} after allowing the "
                         f"{drift:+.0f} mm row drift")
    t0 = np.array([h[2], h[3]])
    rivals = [g[0] for g in hyps if np.linalg.norm(np.array([g[2], g[3]]) - t0) >= HALF_PITCH_MM]
    margin = float(min(rivals) - h[0]) if rivals else float("inf")
    info.update(margin_mm=round(margin, 3), table_mm=[round(float(v), 1) for v in to_table(h, centre, [tiles[on[0][0]]["x_mm"], tiles[on[0][0]]["y_mm"]])])
    if margin < margin_min:
        raise ValueError(f"row drift check: the printed layout also fits half a slot or more away (margin "
                         f"{margin:.2f} mm, need {margin_min:.2f})")
    return tiles[on[0][0]], info


SAME_ANSWER_MM = 6.0     # hypotheses closer than this to the best one describe the same correction
PLACE_HALF_MM = 80        # wider than the slot check: the destination cell is under the held tile
PRIOR_WINDOW_MM = 12.0   # destination search around the error measured at the pick (printed rows repeat every 22 to 25 mm)


def place_check(model, frame, q, dest_xy, hide_px=None, margin_min=MARGIN_MIN_MM, max_mm=MAX_SHIFT_MM - 5,
                prior_mm=None, window_mm=PRIOR_WINDOW_MM, agree_mm=None):
    """Where to put a held tile so it lands on dest_xy (table mm), in the arm model frame.

    2026-12-15 (simulation): the right arm model is about 11 mm off, so a carry planned in model
    coordinates put the jaws on the standing hand tiles next to B. Above the destination the printed
    layout is in the wrist view: line it up and correct. hide_px: image polygon of the held tile (not
    printed ink). agree_mm (calibrated arms only): a near tie is accepted when the best line-up is within this
    distance of the error measured at the pick (prior_mm). hide_px may also be a list of polygons (hu reveal: every standing hand tile).
    Returns (model frame xy, info) or ValueError with a plain reason."""
    polys = [] if hide_px is None else (list(hide_px) if isinstance(hide_px, list) else [hide_px])
    model.extra_mask_px = [np.asarray(p, np.int32) for p in polys]
    try:
        reg = register(model, frame, q, dest_xy, half_mm=PLACE_HALF_MM)
    finally:
        model.extra_mask_px = []
    p0 = np.zeros(2) if prior_mm is None else np.asarray(prior_mm, float)
    hyps = [h for h in reg["hypotheses"] if np.hypot(h[2] - p0[0], h[3] - p0[1]) <= window_mm]
    if not hyps:
        raise ValueError("the wrist camera could not see enough of the printed layout around the destination")
    best = hyps[0]
    rivals = [h for h in hyps[1:] if np.hypot(h[2] - best[2], h[3] - best[3]) > SAME_ANSWER_MM]
    margin = (rivals[0][0] - best[0]) if rivals else float("inf")
    info = dict(score_mm=round(best[0], 3), yaw_deg=best[1], shift_mm=[best[2], best[3]], points=best[4],
                margin_mm=round(float(margin), 3), prior_mm=p0.tolist(),
                rival=None if not rivals else [round(v, 2) for v in rivals[0][:4]])
    agrees = agree_mm is not None and np.hypot(best[2] - p0[0], best[3] - p0[1]) <= agree_mm
    info["accepted_by"] = "margin" if margin >= margin_min else "agrees with the pick" if agrees else None
    if margin < margin_min and not agrees:
        raise ValueError(f"the printed layout around the destination lines up almost as well {SAME_ANSWER_MM:.0f}+ mm "
                         f"elsewhere (margin {margin:.2f} mm, need {margin_min:.2f}; best shift "
                         f"{best[2]:+.0f}, {best[3]:+.0f}, rival {rivals[0][2]:+.0f}, {rivals[0][3]:+.0f})")
    if np.hypot(best[2], best[3]) > max_mm:
        raise ValueError(f"the destination looks {np.hypot(best[2], best[3]):.0f} mm from where the arm model puts it "
                         f"(more than {max_mm:.0f} mm is not trusted)")
    c = np.asarray(reg["centre"], float)
    model_xy = _rot(best[1]).T @ (np.asarray(dest_xy, float) - c - [best[2], best[3]]) + c
    info["model_dest_mm"] = [round(float(model_xy[0]), 1), round(float(model_xy[1]), 1)]
    return model_xy, info


GREEN_LONG_MM = 28.2      # green back of a 30 mm tile between its rounded ends (measured on one tile slots)
LAYER_GAP = 0.2           # no answer this close (fraction of the one/two difference) to the middle
LAYER_AGREE_MM = 8.0      # the print must line up this close to the known model error


def stack_layers(model, frame, q, slot_xy, prior_mm=(0.0, 0.0)):
    """How many tiles high the stack on a wall slot looks in the wrist view: (1 or 2, info), (None, info) if unsure.

    2026-12-16: the overhead depth called the single tile on W04 a stack (22.7 mm, reading its neighbour) and the
    operator asked for its upper tile five times. A top face 14 mm higher is nearer to the camera, so measured on
    the 14 mm plane its 30 mm side looks (h - 14) / (h - 28) longer: about 2 mm at hover. On 12 real right arm
    frames one tile read 27.7 to 28.8 mm and two read 29.5 to 31.7 mm. Calibrated arms only. Only rows where both
    ends of the tile are seen are used, so a stack under the jaws gives no answer."""
    xy = np.asarray(slot_xy, float)
    hyps = [h for h in register(model, frame, q, xy)["hypotheses"]
            if np.hypot(h[2] - prior_mm[0], h[3] - prior_mm[1]) <= LAYER_AGREE_MM]
    if not hyps:
        return None, dict(reason="print not recognised")
    h = hyps[0]
    at = _rot(h[1]).T @ (-np.array([h[2], h[3]])) + xy          # slot centre in the model frame
    half, s = 40, 6
    view, valid, _ = model.topdown(frame, q, at / 1000, 0.014, half_mm=half)
    view = cv2.resize(view, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
    valid = cv2.resize(valid.astype(np.uint8), None, fx=s, fy=s, interpolation=cv2.INTER_NEAREST) > 0
    green = cv2.inRange(cv2.cvtColor(view, cv2.COLOR_BGR2HSV), (30, 50, 25), (90, 255, 255)) > 0
    lengths, lo = [], (half - 25) * s
    for r in range((half - 9) * s, (half + 9) * s):             # rows = along the wall, columns = the 30 mm side
        idx = np.flatnonzero(green[r, lo:(half + 25) * s] & valid[r, lo:(half + 25) * s])
        if len(idx) < 18 * s:
            continue
        a, b = idx[0] + lo, idx[-1] + lo
        if valid[r, max(0, a - 2 * s):a].all() and valid[r, b:b + 2 * s].all():
            lengths.append((b - a + 1) / s)
    cam = float(model.camera(q)[1][2] * 1000)
    info = dict(camera_mm=round(cam), rows_mm=round(len(lengths) / s, 1))
    if len(lengths) < 5 * s:
        return None, dict(info, reason="stack partly hidden")
    length, two = float(np.median(lengths)), GREEN_LONG_MM * (cam - 14) / (cam - 28)
    part = (length - GREEN_LONG_MM) / (two - GREEN_LONG_MM)     # 0 = one tile, 1 = two
    info.update(length_mm=round(length, 1), one_mm=GREEN_LONG_MM, two_mm=round(two, 1))
    if not -0.8 <= part <= 1.8 or abs(part - 0.5) < LAYER_GAP / 2:
        return None, dict(info, reason="between one and two tiles")
    return (2 if part > 0.5 else 1), info
