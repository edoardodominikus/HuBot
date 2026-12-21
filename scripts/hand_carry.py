"""The left arm carries a standing tile: the drawn tile into the hand, or a hand tile out of it (2026-12-17).

Planning only, no motor I/O. scripts/hand_pick plans one pinch, this file joins two of them into a carry that keeps the
jaws facing the same way and the held tile over the row. The real run (scripts/hand_insert) and the contact simulation
(demos/hand_insert_sim) use the same plan.

Heights are the jaw tip's. A tile pinched at PINCH_Z_MM has its bottom on the table, so at CARRY_MM its bottom is
CARRY_MM - PINCH_Z_MM up, over the 30 mm standing tiles."""

from dataclasses import dataclass, field

import numpy as np

from scripts import hand_pick as hp

CARRY_MM = 68.0               # 17 mm between a carried tile's bottom and the row
STEP_MM = 12.0                # points of the carry. Between two the joints go straight
DOWN_MM = (48.0, 41.0, 34.0, 27.0, hp.PINCH_Z_MM)
SET_MM = (58.0, 52.0, 46.0, 40.0, 34.0, 28.0, hp.PINCH_Z_MM + 1.0)
BACK_OFF_MM = 2.0             # the fixed ball leaves the tile by this much before the jaws rise
IK_OK_MM = 3.0


@dataclass
class Carry:
    ok: bool
    reason: str = ""
    facing: int = 0
    take: hp.PinchPlan = None
    put: hp.PinchPlan = None
    path: list = field(default_factory=list)      # joint angles over the row, source end first
    bow_mm: float = 0.0                            # how far the joints bow under the straight line


def tip_for(model, q, raw, centre_mm, held):
    """Fixed jaw tip xy that puts the tile's middle at centre_mm: between the open jaws, or against the fixed ball."""
    f, m = model.jaw_tips(q, raw)
    u = (m - f)[:2] / np.linalg.norm((m - f)[:2])
    half = hp.BALL_MM[model.arm] + hp.THICK_MM / 2
    return np.asarray(centre_mm, float) - u * (half if held else np.linalg.norm((m - f)[:2]) * 500), u


def carry_path(model, take, put, source_mm, target_mm):
    """Joint angles at CARRY_MM from over the source to over the target, the jaws closing along x all the way."""
    qa, qb = model.q(take.raw_carry), model.q(put.raw_carry)
    a, ua = tip_for(model, qa, take.open_raw, source_mm, True)
    b, _ = tip_for(model, qb, put.open_raw, target_mm, True)
    n = max(1, int(np.ceil(np.linalg.norm(b - a) / STEP_MM)))
    out, q = [], qa
    for k in range(n + 1):
        goal = np.r_[a + (b - a) * k / n, CARRY_MM] / 1000
        roll = qa[4] + (qb[4] - qa[4]) * k / n
        for _ in range(2):
            q, err, _ = model.ik(goal, roll, q)
            roll, off = model.roll_for_yaw(q, 90.0)         # the turn nearest the one it has
        if err * 1000 > IK_OK_MM or off > hp.MAX_TWIST_DEG:
            return None
        q, err, _ = model.ik(goal, roll, q)
        if err * 1000 > IK_OK_MM:
            return None
        out.append(q)
    return out


def plan(model, source_mm, target_mm, neighbours_mm, other=None, **kw):
    """The best Carry of the standing tile at source_mm to target_mm. neighbours_mm: every other standing tile."""
    best, why = None, "no plan"
    for facing in (1, -1):
        take = hp.plan_pinch(model, source_mm, neighbours_mm, other, facing=facing, **kw)
        put = hp.plan_pinch(model, target_mm, neighbours_mm, other, facing=facing, held=True, **kw) if take.ok else None
        if not take.ok or not put.ok:
            why = f"tile: {take.reason}" if not take.ok else f"target: {put.reason}"
            continue
        path = carry_path(model, take, put, source_mm, target_mm)
        if path is None:
            why = "the arm cannot keep the jaws straight on the way"
            continue
        if max(abs(np.diff([q[4] for q in path])), default=0) > np.radians(25):
            why = "the wrist would turn over on the way"
            continue
        low = min(float(model.tip(qa + (qb - qa) * t)[2]) * 1000 for qa, qb in zip(path, path[1:]) for t in (0.25, 0.5, 0.75)) \
            if len(path) > 1 else CARRY_MM
        c = Carry(True, "", facing, take, put, path, round(CARRY_MM - low, 1))
        score = min(take.neighbour_gap_mm, put.neighbour_gap_mm, 5.0) * 10 - max(take.lean_deg, put.lean_deg)
        if best is None or score > best[0]:
            best = score, c
    return best[1] if best else Carry(False, why)


# Opening the hole ---------------------------------------------------------------------------------------------------
# 2026-12-17, demos/hand_insert_sim: in the 24 mm hole of the printed cells a tile that comes down 0.5 mm off can land on
# its neighbour. From 28 mm on 1.5 mm is fine. So the closed jaws first push the two sides of the row apart.
HOLE_MM = 31.0                # commanded: the arm gives about 1.3 mm, so 29.5 mm or more is left
HOLE_MIN_MM = 28.5            # measured, before a tile comes down into it
WIDEN_Z_MM = 12.0             # jaw tip height while pushing sideways, under half the tile's height
WIDEN_KEEP_MM = 1.5           # room beside the closed jaws when they go into the hole


@dataclass
class Widen:
    ok: bool
    reason: str = ""
    above: np.ndarray = None      # joint angles over the hole
    down: list = None             # into the hole
    low: list = None              # tip y (mm) of every stop of the sideways push: one side, the other side, the middle
    push: list = None             # joint angles of those stops
    width_mm: float = None        # the closed jaws along the row, below the tile tops


def widen(model, left_y, right_y, x_mm, closed_raw, want_mm=HOLE_MM, seed=None):
    """Push the tile sides at left_y (higher y) and right_y apart until want_mm lies between them, half on each side."""
    from scripts import hu_push
    mid = np.array([x_mm, (left_y + right_y) / 2])
    take = hp.plan_pinch(model, mid, (), facing=-1)
    if not take.ok:
        return Widen(False, take.reason)
    q = model.q(take.raw_above)

    def at(y, z, q):
        for _ in range(2):
            q, err, _ = model.ik(np.array([x_mm, y, z]) / 1000, q[4], q)
            roll, off = model.roll_for_yaw(q, 90.0)
            q = np.r_[q[:4], roll]
        q, err, lean = model.ik(np.array([x_mm, y, z]) / 1000, q[4], q)
        return (q, lean) if err * 1000 <= IK_OK_MM and off <= hp.MAX_TWIST_DEG and lean <= hp.MAX_LEAN_DEG else (None, lean)

    def sides(q):
        """Furthest the closed jaws reach to either side of the tip, below the tile tops."""
        band = hp.TALL_MM + 1 - model.tip(q)[2] * 1000
        ys = np.concatenate([np.asarray(p)[:, 1] for _, p in hu_push.jaw_section(model, q, band_mm=band, grip_raw=closed_raw)])
        return float(ys.min()), float(ys.max())

    q_low, lean = at(mid[1], WIDEN_Z_MM, q)
    if q_low is None:
        return Widen(False, f"the closed jaws cannot reach into the hole (lean {lean:.0f} deg)")
    lo, hi = sides(q_low)
    width, hole = hi - lo, left_y - right_y
    if hole - width < 2 * WIDEN_KEEP_MM:
        return Widen(False, f"the hole is {hole:.1f} mm wide and the closed jaws {width:.1f} mm", width_mm=round(width, 1))
    y0 = mid[1] - (lo + hi) / 2                          # the jaws' own middle over the hole's middle
    above, _ = at(y0, 55.0, q)
    down, q = [], above
    for z in (45.0, 36.0, 28.0, 20.0, WIDEN_Z_MM):
        q, _ = at(y0, z, q) if q is not None else (None, 0)
        down.append(q)
    stops = [mid[1] + want_mm / 2 - hi, mid[1] - want_mm / 2 - lo, y0]
    push = []
    for a, b in zip([y0] + stops, stops):
        for t in np.linspace(0, 1, max(2, int(abs(b - a) / 1.5) + 1))[1:]:
            q, _ = at(a + (b - a) * t, WIDEN_Z_MM, q) if q is not None else (None, 0)
            push.append(q)
    if above is None or any(v is None for v in down + push):
        return Widen(False, "the closed jaws cannot follow the push")
    return Widen(True, "", above, down, [round(float(v), 1) for v in stops], push, round(width, 1))
