"""Plan a front and back pinch on a standing tile, between standing neighbours. Planning only: no motor I/O.

A hand tile is 22 mm wide, 30 mm tall and 14 mm thick, and the real row is packed at 22.3 mm, so there is no room
for a finger at either side. The jaws therefore close across the 14 mm thickness (table x), one finger on the face
and one on the back, with the tips PINCH_Z_MM above the table. The same plan serves three primitives: take a hand
tile out, put a tile into a vacant slot (the same poses in reverse) and take the drawn tile from where the left
arm's flip stood it up (also standing, face toward HuBot).

    .venv/bin/python -m scripts.hand_pick            # report for all 17 hand slots, both arms
"""

import json
from dataclasses import asdict, dataclass

import cv2
import numpy as np

from scripts import hu_push
from scripts.real_arm_model import CPR, RealArmModel

THICK_MM, WIDE_MM, TALL_MM = 14.0, 22.0, 30.0
PITCH_MM = 22.3             # measured on the real hand row (scripts/hand_row.py, run 20261216-200948)
PINCH_Z_MM = 22.5           # jaw tip height. The left balls then sit 6 mm under the top edge, as in the real flips (GRIP_IN)
ROOM_MM = 4.0               # room in front of and behind the tile while going down
# 4 mm balls on the left jaw faces (flip_tile.BALL_PROTRUDE, 2026-11-30). The model tips do not have them.
BALL_MM = {"left": 4.0, "right": 0.0}
ABOVE_Z_MM = 55.0           # approach and retreat height, 25 mm over the tile tops
CARRY_Z_MM = 62.0           # grip height while carrying: the held tile's bottom is 11 mm over standing tiles
MAX_LEAN_DEG = 35.0         # the operator approved finger lean for picks (grasp_tile.LEAN_MAX_DEG)
IK_TOL_MM = 3.0
KEEP_MM = 1.0               # least gap from any gripper part to a neighbour in the model
MAX_TWIST_DEG = 10.0        # the jaws may close this far off the tile's thickness direction


@dataclass
class PinchPlan:
    arm: str
    ok: bool
    reason: str = ""
    lean_deg: float = None
    neighbour_gap_mm: float = None      # least gap to a neighbour tile on the way down (model, no arm error)
    other_arm_gap_mm: float = None
    open_raw: int = None
    raw_above: dict = None
    raw_grip: dict = None
    raw_carry: dict = None


def open_raw_for(model, q, gap_mm):
    """Gripper raw whose tip gap is gap_mm."""
    lo, hi = model.gripper_zero, model.gripper_zero + model.gripper_sign * 900
    for _ in range(30):
        mid = (lo + hi) / 2
        f, m = model.jaw_tips(q, mid)
        lo, hi = (mid, hi) if np.linalg.norm(m - f) * 1000 < gap_mm else (lo, mid)
    return int(round((lo + hi) / 2))


def open_gap_mm(arm):
    """Gap between the model tips when open: the tile, room on both sides and whatever sticks out of the jaws."""
    return THICK_MM + 2 * (ROOM_MM + BALL_MM[arm])


def solve_pinch(model, centre_mm, z_mm, roll, seed, gap_mm=None):
    """Joint angles that put the middle of the open jaws over centre_mm at height z_mm (None if unreachable)."""
    gap_mm = open_gap_mm(model.arm) if gap_mm is None else gap_mm
    centre = np.r_[np.asarray(centre_mm, float), z_mm] / 1000
    goal, q = centre.copy(), seed
    for _ in range(4):      # the fixed tip is half a gap from the middle, along the closing direction
        q, err, tilt = model.ik(goal, roll, q)
        if err * 1000 > IK_TOL_MM:
            return None
        raw = open_raw_for(model, q, gap_mm)
        f, m = model.jaw_tips(q, raw)
        u = (m - f)[:2] / np.linalg.norm((m - f)[:2])
        goal[:2] = centre[:2] - u * gap_mm / 2000
    f, m = model.jaw_tips(q, raw)
    off = np.linalg.norm((f + m)[:2] / 2 - centre[:2]) * 1000
    if off > IK_TOL_MM:
        return None
    return q, tilt, raw, float(np.degrees(np.arccos(min(1.0, abs(u[0])))))


def _rect(centre, half_x, half_y):
    x, y = centre
    return np.float32([[x - half_x, y - half_y], [x + half_x, y - half_y], [x + half_x, y + half_y],
                       [x - half_x, y + half_y]])


def _poly_gap(a, b):
    """Gap between two convex polygons in mm, negative when they overlap."""
    area, _ = cv2.intersectConvexConvex(a, b)
    if area > 1e-3:
        return -float(np.sqrt(area))
    return float(min(-cv2.pointPolygonTest(q.reshape(-1, 1, 2), (float(x), float(y)), True)
                     for p, q in ((a, b), (b, a)) for x, y in p))


def neighbour_gap_mm(model, q, grip_raw, neighbours_mm):
    """Least top view gap between the parts of the gripper below the neighbours' tops and the neighbour tiles."""
    tip = model.tip(q) * 1000
    band = TALL_MM + 1.0 - tip[2]
    if band <= 0 or not neighbours_mm:
        return 99.0
    worst = 99.0
    for _, pts in hu_push.jaw_section(model, q, band_mm=band, grip_raw=grip_raw):
        hull = cv2.convexHull(np.float32(pts + tip[:2])).reshape(-1, 2)
        for n in neighbours_mm:
            worst = min(worst, _poly_gap(hull, _rect(n, THICK_MM / 2, WIDE_MM / 2)))
    return float(worst)


def plan_pinch(model, centre_mm, neighbours_mm=(), other=None, max_lean=MAX_LEAN_DEG, keep_mm=KEEP_MM, facing=None,
               held=False):
    """The best front and back pinch on the standing tile whose centre is at centre_mm (table mm).

    facing: +1 or -1 allows only the wrist turn whose moving jaw is on the +x or the -x side. A carried tile needs the
    same one at both ends, else it swings half a turn over the row (seen in demos/hand_insert_sim, 2026-12-17).
    held: solve the poses for a tile that lies against the fixed jaw, as it does once the jaws have closed.

    Both wrist turns that close the jaws along x are tried. `other` is a hu_push.OtherArm with the other arm's pose.
    The poses are solved, they are not a checked trajectory: grasp_tile.Grasp checks each move before it sends it."""
    mid = model.q(hu_push.rest_raw(model.arm))
    # The closing direction depends on the base angle as well as the wrist, so aim the arm at the tile first.
    lim = model.limits()[4]
    aimed, _, _ = model.ik(np.r_[np.asarray(centre_mm, float), PINCH_Z_MM] / 1000, mid[4], mid)
    rolls = []
    for start in (lim[0], lim[1], mid[4]):
        r, off = model.roll_for_yaw(np.r_[aimed[:4], start], 90.0)
        if off < MAX_TWIST_DEG + 5 and not any(abs(r - s) < 0.05 for s in rolls):
            rolls.append(r)
    best, why = None, "no wrist turn closes the jaws across the tile"
    for roll in rolls:
        seed = mid
        solved = {}
        for name, z in (("grip", PINCH_Z_MM), ("above", ABOVE_Z_MM), ("carry", CARRY_Z_MM)):
            s = solve_pinch(model, centre_mm, z, roll, seed, THICK_MM + 2 * BALL_MM[model.arm] if held else None)
            if s is None:
                why = f"{name} pose out of reach"
                break
            seed = s[0]
            solved[name] = s
        else:
            q_grip, lean, raw, twist = solved["grip"]
            if held:
                raw = open_raw_for(model, q_grip, open_gap_mm(model.arm) - ROOM_MM)     # letting go needs less room
            fixed, moving = model.jaw_tips(q_grip, raw)
            if facing is not None and (moving - fixed)[0] * facing < 0:
                continue
            worst_lean = max(s[1] for s in solved.values())
            if worst_lean > max_lean:
                why = f"fingers would lean {worst_lean:.0f} deg (limit {max_lean:.0f})"
                continue
            if twist > MAX_TWIST_DEG:
                why = f"jaws close {twist:.0f} deg off the tile's thickness"
                continue
            try:
                raws = {k: model.raw(s[0]) for k, s in solved.items()}
            except ValueError as exc:
                why = str(exc)
                continue
            steps = [(1 - t) * solved["above"][0] + t * q_grip for t in np.linspace(0, 1, 6)]
            gap = min(neighbour_gap_mm(model, q, raw, neighbours_mm) for q in steps)
            if gap < keep_mm:
                why = f"gripper comes {gap:.1f} mm from a neighbour (need {keep_mm:.1f})"
                continue
            other_gap = None
            if other is not None:
                other_gap = min(other.clearance_mm(q)[0] for q in steps)
                if other_gap < hu_push.OTHER_ARM_CLEAR_MM:
                    why = f"{other_gap:.0f} mm from the {other.other_arm} arm (need {hu_push.OTHER_ARM_CLEAR_MM:.0f})"
                    continue
            plan = PinchPlan(model.arm, True, lean_deg=round(float(worst_lean), 1),
                             neighbour_gap_mm=round(gap, 1),
                             other_arm_gap_mm=None if other_gap is None else round(float(other_gap), 1),
                             open_raw=raw, raw_above=raws["above"], raw_grip=raws["grip"], raw_carry=raws["carry"])
            score = min(gap, 3.0) * 10 - worst_lean
            if best is None or score > best[0]:
                best = (score, plan)
    return best[1] if best else PinchPlan(model.arm, False, why)


# A tile lying face up (after a push): the jaws close across its 22 mm width. Grip height as flip_tile.FETCH_TIP_Z,
# which has moved flat tiles on the real left arm.
FLAT_Z_MM = 6.0
FLAT_ABOVE_Z_MM, FLAT_CARRY_Z_MM = 55.0, 62.0
FLAT_TWIST_DEG = 8.0


def flat_gap_mm(arm, held=False):
    """Model tip gap with the jaws open (room on both sides) or closed on the tile."""
    return WIDE_MM + 2 * (BALL_MM[arm] + (0.0 if held else ROOM_MM))


def plan_flat(model, centre_mm, yaw_deg=0.0, neighbours_mm=(), other=None, held=False, max_lean=MAX_LEAN_DEG,
              keep_mm=KEEP_MM):
    """A width grip on the flat tile at centre_mm whose 30 mm side points along yaw_deg.

    Only one jaw moves, so a closing tile slides onto the other one. held=True solves the poses for where the tile
    then sits (use it for the set down), with the jaws still opening to the full gap. neighbours_mm: standing hand
    tiles. A poses-only check, as plan_pinch."""
    centre_mm = np.asarray(centre_mm, float)
    gap = flat_gap_mm(model.arm, held)
    mid = model.q(hu_push.rest_raw(model.arm))
    lim = model.limits()[4]
    aimed, _, _ = model.ik(np.r_[centre_mm, FLAT_Z_MM] / 1000, mid[4], mid)
    rolls = []
    for start in (lim[0], lim[1], mid[4]):
        r, off = model.roll_for_yaw(np.r_[aimed[:4], start], yaw_deg)
        if off < FLAT_TWIST_DEG + 5 and not any(abs(r - v) < 0.05 for v in rolls):
            rolls.append(r)
    best, why = None, "the wrist cannot turn the jaws across the tile"
    for roll in rolls:
        seed, solved = mid, {}
        for name, z in (("grip", FLAT_Z_MM), ("above", FLAT_ABOVE_Z_MM), ("carry", FLAT_CARRY_Z_MM)):
            s = solve_pinch(model, centre_mm, z, roll, seed, gap)
            if s is None:
                why = f"{name} pose out of reach"
                break
            seed, solved[name] = s[0], s
        else:
            q_grip, lean = solved["grip"][0], max(s[1] for s in solved.values())
            if lean > max_lean:
                why = f"fingers would lean {lean:.0f} deg (limit {max_lean:.0f})"
                continue
            f, m = model.jaw_tips(q_grip, solved["grip"][2])
            twist = abs((np.degrees(np.arctan2(*(m - f)[1::-1])) - yaw_deg) % 180 - 90)
            if twist > FLAT_TWIST_DEG:
                why = f"jaws close {twist:.0f} deg off the tile's width"
                continue
            try:
                raws = {k: model.raw(s[0]) for k, s in solved.items()}
            except ValueError as exc:
                why = str(exc)
                continue
            open_raw = open_raw_for(model, q_grip, flat_gap_mm(model.arm))
            steps = [(1 - t) * solved["above"][0] + t * q_grip for t in np.linspace(0, 1, 8)]
            near = min(neighbour_gap_mm(model, q, open_raw, neighbours_mm) for q in steps)
            if near < keep_mm:
                why = f"gripper comes {near:.1f} mm from a standing tile (need {keep_mm:.1f})"
                continue
            other_gap = None
            if other is not None:
                other_gap = min(other.clearance_mm(q)[0] for q in steps)
                if other_gap < hu_push.OTHER_ARM_CLEAR_MM:
                    why = f"{other_gap:.0f} mm from the {other.other_arm} arm (need {hu_push.OTHER_ARM_CLEAR_MM:.0f})"
                    continue
            plan = PinchPlan(model.arm, True, lean_deg=round(float(lean), 1), neighbour_gap_mm=round(float(near), 1),
                             other_arm_gap_mm=None if other_gap is None else round(float(other_gap), 1),
                             open_raw=open_raw, raw_above=raws["above"], raw_grip=raws["grip"], raw_carry=raws["carry"])
            score = min(near, 3.0) * 10 - lean
            if best is None or score > best[0]:
                best = (score, plan)
    return best[1] if best else PinchPlan(model.arm, False, why)


def hand_positions(pitch_mm=PITCH_MM):
    """Nominal hand slot centres, packed at the measured pitch about the middle slot H09."""
    mid = hu_push.slot_xy("H09")
    step = hu_push.slot_xy("H10") - mid
    step = step / np.linalg.norm(step) * pitch_mm
    return {slot: mid + (int(slot[1:]) - 9) * step for slot in hu_push.ALL_HAND_SLOTS}


def arm_models(default_pose=True):
    """({arm: model}, {arm: OtherArm holding the OTHER arm where it waits}). The waiting pose is the operator's saved
    default position when there is one, else the folded rest."""
    models = {arm: RealArmModel(arm=arm) for arm in ("left", "right")}
    saved = {}
    path = hu_push.Path(__file__).resolve().parents[1] / "outputs/integration/web_motion/default_pose.json"
    if default_pose and path.exists():
        saved = {arm: v["raw"] for arm, v in json.loads(path.read_text()).items()}
    others = {arm: hu_push.OtherArm(models[arm], models[o], saved.get(o))
              for arm, o in (("left", "right"), ("right", "left"))}
    return models, others


def hand_report(max_lean=MAX_LEAN_DEG, pitch_mm=PITCH_MM, parked=True):
    """{slot: {arm: PinchPlan as dict}} with the other 16 slots standing. parked: the other arm turned away."""
    models = {arm: RealArmModel(arm=arm) for arm in ("left", "right")}
    others = {arm: hu_push.OtherArm(models[arm], models[o], hu_push.park_raw(models[o]) if parked else None)
              for arm, o in (("left", "right"), ("right", "left"))}
    spots = hand_positions(pitch_mm)
    out = {}
    for slot, xy in spots.items():
        near = [v for k, v in spots.items() if k != slot and np.linalg.norm(v - xy) < 80]
        out[slot] = {arm: asdict(plan_pinch(models[arm], xy, near, others[arm], max_lean)) for arm in models}
    return out


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--max-lean", type=float, default=MAX_LEAN_DEG)
    ap.add_argument("--not-parked", action="store_true")
    ap.add_argument("--out")
    a = ap.parse_args()
    rep = hand_report(a.max_lean, parked=not a.not_parked)
    for slot, arms in rep.items():
        cells = [f"{arm}: " + (f"OK lean {p['lean_deg']:.0f} gap {p['neighbour_gap_mm']:.1f}" if p["ok"] else p["reason"])
                 for arm, p in arms.items()]
        print(f"{slot}  " + " | ".join(cells), flush=True)
    print({arm: [s for s, v in rep.items() if v[arm]["ok"]] for arm in ("left", "right")})
    if a.out:
        hu_push.Path(a.out).write_text(json.dumps(rep, indent=1))
