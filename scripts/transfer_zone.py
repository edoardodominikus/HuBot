"""Screen transfer and flip spots between the two arms with the real planners. Planning only: no motor I/O.

The right arm carries a wall tile here by its 30 mm length (end grip), so the angle it can leave the tile at is the
angle its wrist can close the jaws at. The left arm's hang flip (scripts/web_flip) wants the long side along +x,
within flip_tile.YAW_TOL_DEG. A spot is good when the right arm can set the tile down that way and the left arm can
flip it where it lies, with the walls, the standing hand and the other arm as obstacles.

    PYTHONPATH=src:. .venv/bin/python -m scripts.transfer_zone
"""

import json
from pathlib import Path

import numpy as np

from scripts import grasp_tile as gt
from scripts import hand_pick, hu_push, layout_target, web_flip

OUT = Path(__file__).resolve().parents[1] / "outputs/integration/transfer_zone"
MARKER_HALF_MM = 48.0       # the black ArUco square
TILE_HALF = np.array([15.0, 11.0])      # long side along x


def heights(skip=()):
    """Static obstacles: every wall slot two tiles high and the standing hand."""
    h = web_flip.Heights()
    for slot, (xy, yaw) in layout_target.WALL.items():
        if slot not in skip:
            half = np.array([15.0, 11.0]) if abs((yaw + 90) % 180 - 90) < 45 else np.array([11.0, 15.0])
            h.box(xy, half + 3, 28.0)
    for xy in hand_pick.hand_positions().values():
        h.box(xy, np.array([7.0, 11.0]) + 2, hand_pick.TALL_MM)
    h.seen[:] = True      # a static map, there is no depth frame: everything not boxed is free table
    return h.done()


def right_yaw_error(model, xy_mm):
    """Degrees between the tile's long side and +x that the right wrist can manage at this spot (None: no reach)."""
    mid = model.q(hu_push.rest_raw(model.arm))
    q, err, tilt = model.ik(np.r_[xy_mm, 16.0] / 1000, mid[4], mid)
    if err > 0.004 or tilt > hand_pick.MAX_LEAN_DEG:
        return None
    lo, hi = model.limits()[4]
    best = 90.0
    for roll in np.linspace(lo, hi, 121):
        u = model.closing_dir(np.r_[q[:4], roll])
        best = min(best, abs((np.degrees(np.arctan2(u[1], u[0])) + 90) % 180 - 90))
    return float(best)


def screen(x_range=range(-72, -29, 3), y_range=range(24, 97, 4)):
    models, others = hand_pick.arm_models()
    ft = web_flip.flip_module()
    around = web_flip.Around(heights(), web_flip.Gripper(models["left"], web_flip.args_for().open_raw), others["left"])
    mid = models["left"].q(hu_push.rest_raw("left"))
    hand = list(hand_pick.hand_positions().values())
    wall_xy, wall_yaw = layout_target.WALL["W02"]
    layout = dict(kind="wall", slot="W02", layer="upper", grip_mm=30.0, match=dict(across_mm=8.0, along_mm=15.0))
    rows = []
    for x in x_range:
        for y in y_range:
            if abs(x) < MARKER_HALF_MM + TILE_HALF[0] and abs(y) < MARKER_HALF_MM + TILE_HALF[1]:
                continue
            yaw = right_yaw_error(models["right"], (x, y))
            if yaw is None or yaw > ft.YAW_TOL_DEG:
                continue
            if not around.heights.free(np.array([x, y], float), TILE_HALF + 6):
                continue
            stand, picks = None, {}
            try:
                gt.carry_plan_check(models["right"], np.r_[wall_xy, 28.0], wall_yaw, layout, (x, y), open_raw=2250)
                right = True
                u = np.array([np.cos(np.radians(yaw)), np.sin(np.radians(yaw))])
                p = web_flip.plan(models["left"], np.array([x, y]) / 1000, u, around, mid)
                left, why = True, ""
                stand = models["left"].tip(p["arc"][-1])[:2] * 1000
                for arm in models:      # who can take the standing tile away again
                    plan = hand_pick.plan_pinch(models[arm], stand, hand, others[arm])
                    picks[arm] = "ok" if plan.ok else plan.reason
            except (gt.Halt, ValueError) as exc:
                right, left, why = "right" in locals() and right, False, str(exc)
            gap = min(float(np.linalg.norm(np.array([x, y]) - c)) for c in
                      [*hand_pick.hand_positions().values(), *(v[0] for v in layout_target.WALL.values())])
            rows.append(dict(x=x, y=y, right_yaw_err_deg=round(yaw, 1), left_flip=left, why=why,
                             nearest_tile_mm=round(gap, 1), stand_mm=None if stand is None else [round(float(v), 1) for v in stand],
                             pick=picks))
    return rows


if __name__ == "__main__":
    rows = screen()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "screen.json").write_text(json.dumps(rows, indent=1))
    good = sorted((r for r in rows if r["left_flip"] and "ok" in r["pick"].values()),
                  key=lambda r: (-min(r["nearest_tile_mm"], 60), r["right_yaw_err_deg"]))
    print(f"{len(rows)} spots screened, {sum(r['left_flip'] for r in rows)} flip in place, {len(good)} also let an arm "
          "take the standing tile away")
    print("both arms can take it:", sum(1 for r in good if list(r["pick"].values()).count("ok") == 2),
          " left can:", sum(r["pick"].get("left") == "ok" for r in good))
    for r in good[:12]:
        print(r)
    from collections import Counter
    print(Counter(r["why"][:70] for r in rows if not r["left_flip"]).most_common(6))


DISCARD_CELLS = {"DH01": (-29.0, 87.5), "DH02": (-29.0, 62.5), "DH07": (-29.0, -62.5), "DH08": (-29.0, -87.5)}
CELL_HALF = np.array([15.0, 11.0])       # a discard lies with its long side along x


def marker_refused(xy):
    """web_flip.choose's own rule: no flip in place this close to the marker (the wrist fit is bad there)."""
    return float(np.abs(xy).max()) < web_flip.MARKER_KEEP_MM + 15


def covers(tile_xy, cell_xy):
    return bool(np.all(np.abs(np.asarray(tile_xy) - cell_xy) < TILE_HALF + CELL_HALF))


def screen_drawn_branch(buffers=((-64, 54), (-72, 54), (-72, 72), (-64, 72), (-48, 84))):
    """The drawn tile: right sets it on B, left fetches it to F and flips it, and ONE tip over push (the validated hu
    push) lays it face up on a visible discard cell. For each cell, F is searched about where that needs it."""
    models, others = hand_pick.arm_models()
    model = models["left"]
    around = web_flip.Around(heights(), web_flip.Gripper(model, web_flip.args_for().open_raw), others["left"])
    q_ht = model.q(hu_push.rest_raw("left"))
    job = web_flip.flip_class(web_flip._NoGate).__new__(web_flip.flip_class(web_flip._NoGate))
    web_flip.planner(job, model, around)
    wall_xy, wall_yaw = layout_target.WALL["W02"]
    layout = dict(kind="wall", slot="W02", layer="upper", grip_mm=30.0, match=dict(across_mm=8.0, along_mm=15.0))
    good_b = []
    for b in buffers:
        try:
            gt.carry_plan_check(models["right"], np.r_[wall_xy, 28.0], wall_yaw, layout, b, open_raw=2250)
            good_b.append(b)
        except (gt.Halt, ValueError):
            pass
    out = {}
    for cell, c in DISCARD_CELLS.items():
        rows = []
        for dx in (0, -3, 3, -6, 6):
            for dy in (0, -3, 3):
                spot = np.array(c) - [hu_push.LAND_MM, 0] - [-9.0, 16.0] + [dx, dy]
                if marker_refused(spot) or not around.heights.free(spot, TILE_HALF + 6):
                    continue
                try:
                    p = web_flip.plan(model, spot / 1000, [1.0, 0.0], around, q_ht)
                    stand = model.tip(p["arc"][-1])[:2] * 1000
                    lands = stand + [hu_push.LAND_MM, 0]
                    if np.linalg.norm(lands - c) > 8:
                        continue
                    hu_push.plan_slot(model, stand, q_ht, avoid=others["left"])
                except (gt.Halt, ValueError, hu_push.PlanError) as exc:
                    rows.append(str(exc)[:80])
                    continue
                fetch_from = []
                for b in good_b:
                    try:
                        job.plan_fetch(np.array(b) / 1000, 0.0, spot / 1000, q_ht)
                        fetch_from.append(b)
                    except gt.Halt:
                        pass
                if fetch_from:
                    rows = dict(F=spot.round(1).tolist(), stand=stand.round(1).tolist(), lands=lands.round(1).tolist(),
                                miss_mm=round(float(np.linalg.norm(lands - c)), 1), buffers=fetch_from,
                                blocks=[k for k, v in DISCARD_CELLS.items() if k != cell and covers(spot, v)])
                    break
            if isinstance(rows, dict):
                break
        out[cell] = rows if isinstance(rows, dict) else sorted(set(rows))[:3]
    return good_b, out
