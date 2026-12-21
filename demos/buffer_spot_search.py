"""Where should the transfer (buffer) spot be? 2026-12-15, user: "help me choose a correct buffer spot".

The printed B is about 14 mm from the standing hand: the left arm's open jaws pressed on H06 there (sim).
Every 10 mm grid point is screened with the real planners (belief models, no rendering):
  1. clear of every printed cell (all treated as occupied: wall, racks, discards, melds, flowers) and the marker
  2. right arm: straight-down place reachable (carry and release height), and for each tile angle the right
     wrist can leave (end grip: tile long side = jaw closing line) the open jaws (56 mm) clear of every cell
  3. left arm: stand_tile.plan_fetch (the real relocate planner) to the flip spot T plans for that angle, and its
     open jaws (55 mm, along its closing line) are clear of every cell
Output: outputs/connected_sim/buffer_search/{candidates.json, map.png}.
"""

import json
import sys
from pathlib import Path

import cv2
import numpy as np

from scripts import connected_sim as cs

OUT = cs.OUT / "buffer_search"
TILE_R = 19.0           # half diagonal of a 30 x 22 tile, mm
FINGER_MM = 6.0         # finger thickness beyond the jaw tip line, mm
FINGER_HALF_WIDTH = 8.0  # finger half width across the closing line, mm
OPEN = {   # jaw tip gap (mm) when open at the tile: current code, or opened only 12 mm wider than what they hold
    "current": dict(right_release=56.0, left_width=55.0, left_length=55.0),
    "reduced": dict(right_release=42.0, left_width=42.0, left_length=50.0),
}
MARKER = 56.0
MARKER_CELL = dict(xy=np.zeros(2), width=96.0, depth=96.0)   # the ArUco square (fingers may pass over it)


def rect_dist(p, c):
    """Distance (mm) from point p to the printed cell c (0 inside)."""
    d = np.abs(np.asarray(p) - c["xy"]) - [c["depth"] / 2, c["width"] / 2]
    return float(np.hypot(*np.maximum(d, 0)))


def box_hits(centre, u, cells, half_along, half_across, margin=2.0):
    """Does an oriented box (jaw) come within margin of any cell? Sampled on its outline and inside."""
    w = np.array([-u[1], u[0]])
    pts = [centre + a * u + b * w for a in np.linspace(-half_along, half_along, 4)
           for b in np.linspace(-half_across, half_across, 5)]
    return any(rect_dist(p, c) < margin for p in pts for c in cells)


def jaws_clear(c, close_deg, cells, gap):
    return not jaw_hits(c, close_deg, cells, gap)


def jaw_hits(c, close_deg, cells, gap):
    """Names of the cells (dict name -> cell, or list) the two open fingers come within 2 mm of."""
    u = np.array([np.cos(np.radians(close_deg)), np.sin(np.radians(close_deg))])
    mid = gap / 2 + FINGER_MM / 2
    items = cells.items() if isinstance(cells, dict) else enumerate(cells)
    return {k for k, cc in items for s in (-1, 1) if box_hits(c + s * mid * u, u, [cc], FINGER_MM / 2, FINGER_HALF_WIDTH)}


def tile_hits(c, long_deg, cells, margin=3.0):
    """Cells the tile itself (30 x 22, long side at long_deg) comes within margin of."""
    u = np.array([np.cos(np.radians(long_deg)), np.sin(np.radians(long_deg))])
    return {k for k, cc in cells.items() if box_hits(c, u, [cc], 15.0, 11.0, margin)}


def reserve_search(left, q_ht, right, op, gt):
    """Discard cells may be kept empty by a house rule; wall, racks, melds, flowers and the marker may not be
    touched. For every spot and tile angle both arms can do, list the discard cells that must stay empty
    (under the tile or either arm's open fingers). Fewest reserved cells first."""
    hard = {k: c for k, c in cs.CELLS.items() if k not in ("B", "T") and k[0] != "D"}
    soft = {k: c for k, c in cs.CELLS.items() if k[0] == "D"}
    rows = []
    for x in np.arange(-160, 121, 10.0):
        for y in np.arange(-220, 231, 10.0):
            c = np.array([x, y])
            if abs(x) < 48 + 11 and abs(y) < 48 + 11:     # the tile must not cover the 96 mm marker
                continue
            if min(rect_dist(c, cc) for cc in hard.values()) < 11 + 3:
                continue
            angs = right_angles(right, c)
            if not angs:
                continue
            for a in sorted(set(np.round(np.array(angs) / 10) * 10)):
                if tile_hits(c, a, {**hard, "marker": MARKER_CELL}, margin=1.0) or tile_hits(c, a, hard) or jaw_hits(c, a, hard, op["right_release"]):
                    continue
                try:
                    p = left.plan_fetch(c / 1000, float(a), left.flip_spot, q_ht)
                except gt.Halt:
                    continue
                close = a + (90.0 if p["mode"] == "width" else 0.0)
                if jaw_hits(c, close, hard, op["left_" + p["mode"]]):
                    continue
                res = tile_hits(c, a, soft) | jaw_hits(c, a, soft, op["right_release"]) | \
                    jaw_hits(c, close, soft, op["left_" + p["mode"]])
                rows.append(dict(xy=[float(x), float(y)], tile_deg=float(a), left_mode=p["mode"],
                                 reserve=sorted(res), n=len(res),
                                 dist_T=round(float(np.linalg.norm(c - cs.CELLS["T"]["xy"])), 1)))
                print(f"{rows[-1]['xy']} tile {a:.0f} left {p['mode']}: keep empty {sorted(res)}", flush=True)
    rows.sort(key=lambda r: (r["n"], r["dist_T"]))
    return rows


def right_angles(model, c):
    """Tile long-side angles (deg, mod 180) the right arm can set down at c with fingers <= 30 deg."""
    lim = model.limits()
    q0 = model.q({"shoulder_pan": 1491, "shoulder_lift": 1781, "elbow_flex": 2410, "wrist_flex": 2760, "wrist_roll": 2119})
    out = []
    for r in np.linspace(lim[4, 0], lim[4, 1], 13):
        ok = True
        for z in (0.081, 0.010):
            q, err, tilt = model.ik(np.r_[c / 1000, z], r, q0)
            if err > 0.004 or tilt > 30:
                ok = False
                break
            q0 = q
        if ok:
            k = model.closing_dir(q)
            out.append(round(float(np.degrees(np.arctan2(k[1], k[0]))) % 180, 1))
    return out


def main():
    global OUT
    OUT = OUT / "_".join(sys.argv[1:3] or ["demo"])
    OUT.mkdir(parents=True, exist_ok=True)
    from demos.connected_slice import post_deal
    sim = cs.ConnectedSim(post_deal(0), out=OUT / "sim")
    cs.set_active(sim)                      # hardware guard before any real motion code
    from demos.connected_flip import flip_args, layout_flip_class
    cls = layout_flip_class()
    import grasp_tile as gt
    from detect_tile import TableView
    left = cls(flip_args(), sim.belief["left"], TableView(cs.SURVEY_POSE), (None, None))
    q_ht = sim.belief["left"].q(left.poses["hover_test"]["raw"])
    left.q = sim.belief["left"].q(sim.raw["left"])      # planning starts from rest, as on the real arm
    right = sim.belief["right"]
    occupancy = sys.argv[1] if len(sys.argv) > 1 else "demo"
    op = OPEN[sys.argv[2] if len(sys.argv) > 2 else "current"]
    if occupancy == "reserve":
        rows = reserve_search(left, q_ht, right, op, gt)
        (OUT / "candidates.json").write_text(json.dumps(rows, indent=1) + "\n")
        print(json.dumps(rows[:10]))
        return
    if occupancy == "strict":      # every printed cell full (no spot exists: checked 2026-12-15)
        cells = [c for k, c in cs.CELLS.items() if k not in ("B", "T")]
    else:                          # demo: wall, racks, melds, flowers, and the first discard row (01-08) of each player
        cells = [c for k, c in cs.CELLS.items() if k not in ("B", "T") and not (k[0] == "D" and int(k[2:]) > 8)]
    rows = []
    xs, ys = np.arange(-160, 121, 10.0), np.arange(-220, 231, 10.0)
    n = len(xs) * len(ys)
    k = 0
    for x in xs:
        for y in ys:
            k += 1
            c = np.array([x, y])
            if abs(x) < MARKER + TILE_R and abs(y) < MARKER + TILE_R:
                continue
            clear = min(rect_dist(c, cc) for cc in cells)
            if clear < TILE_R + 3 or abs(x) > 250 or abs(y) > 250:
                continue
            angs = right_angles(right, c)
            if not angs:
                continue
            good = []
            for a in sorted(set(np.round(np.array(angs) / 10) * 10)):
                if not jaws_clear(c, a, cells, op["right_release"]):   # right arm releasing: jaws open along the long side
                    continue
                try:
                    p = left.plan_fetch(c / 1000, float(a), left.flip_spot, q_ht)
                except gt.Halt:
                    continue
                close = a + (90.0 if p["mode"] == "width" else 0.0)
                if jaws_clear(c, close, cells, op["left_" + p["mode"]]):
                    good.append(dict(tile_deg=float(a), left_mode=p["mode"]))
            row = dict(xy=[float(x), float(y)], clear_mm=round(clear, 1), right_angles=angs, ok_angles=good,
                       dist_T=round(float(np.linalg.norm(c - cs.CELLS["T"]["xy"])), 1))
            rows.append(row)
            if good:
                print(f"[{k}/{n}] {row['xy']} clear {clear:.0f} mm, {len(good)} angles: {good}", flush=True)
    ok = [r for r in rows if r["ok_angles"]]
    ok.sort(key=lambda r: (-len(r["ok_angles"]), -r["clear_mm"]))
    (OUT / "candidates.json").write_text(json.dumps(dict(checked=len(rows), ok=ok), indent=1) + "\n")
    # map on the print
    img = cv2.imread(str(cs.SHEET_PRINT))
    s = img.shape[0] / 550.0
    to_px = lambda xy: (int((275 - xy[1]) * s), int((275 - xy[0]) * s))
    for r in rows:
        col = (0, 170, 0) if r["ok_angles"] else (0, 0, 220)
        cv2.circle(img, to_px(r["xy"]), int(2 + len(r["ok_angles"])) * 2, col, -1)
    for b in ok[:3]:
        cv2.circle(img, to_px(b["xy"]), 40, (255, 0, 0), 4)
    cv2.imwrite(str(OUT / "map.png"), cv2.resize(img, (1100, 1100)))
    print(json.dumps(ok[:8], indent=1))


if __name__ == "__main__":
    main()
