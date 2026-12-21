"""What the camera website shows about a run before and while it happens (2026-12-16). Display only: pictures of the
planned jaw path and of the hu pushes, step lists with typical times, and whether planning is ready. No motors.

Step times are from the real right arm (runs 20261216-161655 and -141706), so every countdown is an estimate."""

import base64
import re
import time

import cv2
import numpy as np

from scripts import grasp_tile as gt

# (label, typical seconds on the right arm, what the run says when the step starts)
GRASP_STEPS = [
    ("Unfold over the table", 14, r"^(Closing the gripper first|Moving to hover_test|Hovering )"),
    ("Move above the tile, line up with the wrist camera", 13, r"^Moving above the tile"),
    ("Lower and line up again", 12, r"^Gripping across"),
    ("Open the jaws beside the tile", 5, r"^(Opening the gripper and moving|Moving the fixed jaw)"),
    ("Lower slowly and close the jaws", 18, r"^Gripper open at"),
]
CARRY_STEPS = [("Lift the tile", 9, r"^Gripping the tile"), ("Carry it to the destination", 34, r"^Carrying the tile"),
               ("Put it down", 50, r"^Wrist camera: destination lined up")]
BACK_STEPS = [("Lift 2 cm and put it back", 42, r"^Gripping the tile")]
FLIP_CARRY = ("Carry the tile to a free place, lay it down straight", 110, r"^Relocate: ")
FLIP_STEPS = [("Line up above the tile with the wrist camera", 40, r"^Lining up above the tile for the flip"),
              ("Lower the jaws beside its end and pinch it lightly", 35, r"^Aligned \("),
              ("Lift it so it swings upright, set it on its end", 35, r"^Lifting the end of the tile")]
HOME = ("Return to the start position", 28, r"^(Returning to rest|Torque released)")
ARM_SPEED = {"right": 1.0, "left": 1.3}


def steps_for(mode, arm, drop=False):
    rows = GRASP_STEPS[:3] if mode == "dry" else GRASP_STEPS + (CARRY_STEPS if drop else BACK_STEPS)
    if mode == "default":
        rows = [("Move the arm", 20, r"^Moving to the ")]
    elif mode == "flip":       # drop: the tile is carried to a free place first
        rows = [*([FLIP_CARRY] if drop else []), *FLIP_STEPS, ("Return to the start position", 20, HOME[2])]
    elif mode in ("dry", "grasp"):
        rows = [*rows, HOME]
    else:
        return []
    speed = 1.0 if mode == "flip" else ARM_SPEED[arm]     # flip times are from the left arm itself (run 20261130-211834)
    return [dict(label=a, seconds=round(s * speed), match=m) for a, s, m in rows]


class Progress:
    """Follows a run's status lines through steps_for()."""

    def __init__(self, steps):
        self.steps, self.i, self.t = steps, -1, time.monotonic()

    def note(self, status):
        for i in range(len(self.steps) - 1, self.i, -1):
            if re.search(self.steps[i]["match"], status):
                self.i, self.t = i, time.monotonic()
                return

    def view(self, finished=False):
        if not self.steps:
            return None
        i, spent = self.i, time.monotonic() - self.t
        left = sum(s["seconds"] for s in self.steps[max(i, 0):]) if i < 0 else \
            max(0.0, self.steps[i]["seconds"] - spent) + sum(s["seconds"] for s in self.steps[i + 1:])
        return dict(steps=[dict(label=s["label"], seconds=s["seconds"]) for s in self.steps], step=i,
                    step_s=round(spent, 1), left_s=0 if finished else round(left))


# Planned pick -----------------------------------------------------------------------------------------------
def _ik(model, p_mm, roll, seed, what, lean=gt.LEAN_MAX_DEG):
    q, err, tilt = model.ik(np.asarray(p_mm, float) / 1000, roll, seed)
    if err > 0.004 or tilt > lean:
        raise ValueError(f"cannot plan '{what}' ({'out of reach' if err > 0.004 else f'fingers lean {tilt:.0f} deg'})")
    return q


def pick_path(model, row, start_raw, hover_raw, place_mm=None, dry=False):
    """[(name, q)] the jaws go through, as grasp_tile plans it before the wrist camera refines the target."""
    x, y, z = row["geometry"]["center_mm"]
    q_ht = model.q(hover_raw)
    q0 = q_ht if start_raw is None else model.q(start_raw)
    out = [("start", q0), ("unfold", q_ht)]
    for lean, above in gt.HOVER_TRIES:
        try:
            q = _ik(model, [x, y, z + above * 1000], q0[4], q_ht, "above the tile", lean)
            break
        except ValueError:
            if (lean, above) == gt.HOVER_TRIES[-1]:
                raise
    out.append(("above the tile", q))
    out.append(("line up", _ik(model, [x, y, z + gt.DRY_ABOVE * 1000], q[4], q, "line up")))
    if not dry:
        grip = z - (gt.TILE_TOP - gt.GRASP_TIP_Z) * 1000
        q = _ik(model, [x, y, grip], q[4], out[-1][1], "grip")
        out.append(("grip", q))
        if place_mm is None:
            out.append(("lift 2 cm, put back", _ik(model, [x, y, grip + gt.LIFT * 1000], q[4], q, "lift")))
        else:
            for lean, lift in gt.carry_lifts(z / 1000):      # the run lowers its lift the same way
                up = grip + lift * 1000
                try:
                    a = _ik(model, [x, y, up], q[4], q, "lift", lean)
                    b = _ik(model, [*place_mm, up], q[4], a, "carry")
                    break
                except ValueError as exc:
                    why = exc
            else:
                raise why
            out += [("lift", a), ("above the destination", b)]
            q = b
            out.append(("put down", _ik(model, [*place_mm, grip - z + gt.TILE_TOP * 1000 + 3], q[4], q, "put down")))
    return out


def trace(model, path, n=14):
    """Jaw tip positions (mm) along straight joint moves between the path's poses: [(segment, xyz)]."""
    out = []
    for i, ((_, a), (_, b)) in enumerate(zip(path, path[1:])):
        out += [(i, model.tip(a + (b - a) * t) * 1000) for t in np.linspace(0, 1, n, endpoint=i == len(path) - 2)]
    return out


def _label(img, s, uv, col=(255, 255, 255), size=0.55):
    u, v = int(uv[0]), int(uv[1])
    (w, h), _ = cv2.getTextSize(s, 0, size, 1)
    u, v = min(max(u, 4), img.shape[1] - w - 6), min(max(v, h + 6), img.shape[0] - 6)
    cv2.rectangle(img, (u - 4, v - h - 5), (u + w + 4, v + 5), (20, 28, 24), -1)
    cv2.putText(img, s, (u, v), 0, size, col, 1, cv2.LINE_AA)


def jpeg(img, quality=82):
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise ValueError("Could not draw the picture")
    return base64.b64encode(buf).decode("ascii")


GO, TILE, DROP = (120, 220, 255), (90, 230, 110), (255, 190, 90)      # BGR: path amber, tile green, destination blue


def _tile_outline(survey, xy, yaw_deg, z, long_mm=30.0, short_mm=22.0):
    a = np.deg2rad(yaw_deg or 0.0)
    u, w = np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)])
    pts = [[*(np.asarray(xy, float) + i * long_mm / 2 * u + j * short_mm / 2 * w), z]
           for i, j in ((1, 1), (1, -1), (-1, -1), (-1, 1))]
    return survey.project(pts).round().astype(np.int32)


def draw_pick(image, survey, model, row, path, place_mm=None, *, trace_mm=None):
    """(overhead picture with the jaw path, side view of the jaw height along the way)."""
    img = (image * 0.72).astype(np.uint8)
    pts = trace(model, path) if trace_mm is None else trace_mm
    x, y, z = row["geometry"]["center_mm"]
    uv = survey.project([p for _, p in pts]).round().astype(int)
    ground = survey.project([[p[0], p[1], 0] for _, p in pts]).round().astype(int)
    cv2.polylines(img, [ground.astype(np.int32)], False, (60, 60, 60), 2, cv2.LINE_AA)
    for a, b in zip(uv, uv[1:]):
        cv2.line(img, tuple(int(v) for v in a), tuple(int(v) for v in b), (0, 0, 0), 6, cv2.LINE_AA)
        cv2.line(img, tuple(int(v) for v in a), tuple(int(v) for v in b), GO, 3, cv2.LINE_AA)
    cv2.polylines(img, [_tile_outline(survey, (x, y), row["geometry"]["yaw_deg"], z)], True, TILE, 3, cv2.LINE_AA)
    name = row["layout"]["slot"] or "tile"
    _label(img, f"Pick {name}", survey.project([[x, y, z]])[0] + [26, 30], TILE)
    if place_mm is not None:
        cv2.polylines(img, [_tile_outline(survey, place_mm, row["geometry"]["yaw_deg"], 14)], True, DROP, 3, cv2.LINE_AA)
        _label(img, "Put down here", survey.project([[*place_mm, 14]])[0] + [-60, 46], DROP)
    last = None
    for n, (_, q) in enumerate(path[1:], 1):
        p = survey.project([model.tip(q) * 1000])[0]
        if last is not None and np.hypot(*(p - last)) < 26:      # same spot lower down: one dot is enough
            continue
        last = p
        c = tuple(int(v) for v in p.round())
        cv2.circle(img, c, 13, (20, 28, 24), -1, cv2.LINE_AA)
        cv2.circle(img, c, 13, GO, 2, cv2.LINE_AA)
        cv2.putText(img, str(n), (c[0] - 5 * len(str(n)), c[1] + 5), 0, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    seen = [uv, ground] + ([] if place_mm is None else [survey.project([[*place_mm, 14]]).round().astype(int)])
    return _zoom(img, np.vstack(seen)), draw_side(model, path, pts, z)


def draw_flip(image, survey, choice):
    """The tile to flip, the free place it goes to first (if any) and which way its face will look."""
    img = (image * 0.72).astype(np.uint8)
    xy, spot = choice["xy"] * 1000, choice["spot"]
    at = xy if spot is None else spot * 1000
    P = lambda p, z=14.0: survey.project([[p[0], p[1], z]])[0]
    cv2.polylines(img, [_tile_outline(survey, xy, choice["yaw"], 14)], True, TILE, 3, cv2.LINE_AA)
    seen = [P(xy), P(at + [-45, 0])]
    if spot is not None:
        cv2.polylines(img, [_tile_outline(survey, at, 0, 14)], True, DROP, 3, cv2.LINE_AA)
        a, b = P(xy), P(at)
        cv2.arrowedLine(img, tuple(int(v) for v in a), tuple(int(v) for v in b), DROP, 3, cv2.LINE_AA, tipLength=0.2)
        _label(img, "1  carry here first", b + [22, -22], DROP)
        seen.append(b)
    a, b = P(at + [-16, 0]), P(at + [-45, 0])
    cv2.arrowedLine(img, tuple(int(v) for v in a), tuple(int(v) for v in b), GO, 3, cv2.LINE_AA, tipLength=0.35)
    _label(img, ("2  " if spot is not None else "") + "face will look this way", b + [14, 22], GO)
    return _zoom(img, np.array(seen).round().astype(int), least=480)


def _zoom(img, uv, margin=110, least=560):
    """16:9 cut around the drawn points, at the picture's own size again."""
    H, W = img.shape[:2]
    uv = uv[(uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)]
    if not len(uv):
        return img
    lo, hi = uv.min(0) - margin, uv.max(0) + margin
    w = int(min(W, max(least, hi[0] - lo[0], (hi[1] - lo[1]) * W / H)))
    h = round(w * H / W)
    x = int(np.clip((lo[0] + hi[0] - w) / 2, 0, W - w))
    y = int(np.clip((lo[1] + hi[1] - h) / 2, 0, H - h))
    return cv2.resize(img[y:y + h, x:x + w], (W, H), interpolation=cv2.INTER_CUBIC)


def draw_side(model, path, pts, top_mm, w=900, h=330):
    """Jaw tip height over the steps. Every step gets the same width, so the slow low part stays readable."""
    img = np.full((h, w, 3), (28, 40, 34), np.uint8)
    left, right, low, high = 56, w - 20, h - 64, 22
    hi = max(160.0, max(p[2] for _, p in pts) * 1.05)
    Y = lambda mm: int(round(low - (low - high) * max(mm, 0) / hi))
    n = len(path) - 1
    X = lambda s: int(round(left + (right - left) * s / n))
    for mm in (0, 50, 100, 150, 200, 250, 300):
        if mm <= hi:
            cv2.line(img, (left, Y(mm)), (right, Y(mm)), (62, 78, 70), 1)
            cv2.putText(img, f"{mm}", (12, Y(mm) + 5), 0, 0.5, (190, 205, 197), 1, cv2.LINE_AA)
    cv2.putText(img, "mm", (12, 16), 0, 0.5, (190, 205, 197), 1, cv2.LINE_AA)
    cv2.line(img, (left, Y(top_mm)), (right, Y(top_mm)), TILE, 1, cv2.LINE_AA)
    cv2.putText(img, f"tile top {top_mm:.0f} mm", (left + 6, Y(top_mm) - 7), 0, 0.5, TILE, 1, cv2.LINE_AA)
    per = len(pts) // n
    line = np.array([[X(min(i / per, n)), Y(p[2])] for i, (_, p) in enumerate(pts)], np.int32)
    cv2.polylines(img, [line], False, GO, 3, cv2.LINE_AA)
    for i, (name, q) in enumerate(path):
        x, y = X(i), Y(model.tip(q)[2] * 1000)
        if i:
            cv2.circle(img, (x, y), 10, (28, 40, 34), -1, cv2.LINE_AA)
            cv2.circle(img, (x, y), 10, GO, 2, cv2.LINE_AA)
            cv2.putText(img, str(i), (x - 4, y + 4), 0, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
        tw = cv2.getTextSize(name, 0, 0.55, 1)[0][0]
        cv2.putText(img, name, (min(max(x - tw // 2, 4), w - tw - 4), low + (24 if i % 2 else 48)), 0, 0.55,
                    (225, 235, 229), 1, cv2.LINE_AA)
    return img


# Hu reveal --------------------------------------------------------------------------------------------------
HU = dict(left=(255, 190, 90), right=(120, 220, 255), helper=(110, 110, 255), done=(110, 190, 120))


def hu_order(plan, arm):
    rows = (plan.get("order") or {}).get(arm) or []
    slots = [r[0] if isinstance(r, (list, tuple)) else r for r in rows]
    return slots or list(plan.get(arm) or [])


def draw_hu(image, survey, plan, done=(), now=None):
    """Overhead picture: which arm pushes each standing tile, in which order, and which way it falls."""
    from scripts import hu_push
    img = (image * 0.66).astype(np.uint8)
    number = {k: (arm, n) for arm in ("left", "right") for n, k in enumerate(hu_order(plan, arm), 1)}
    d = np.asarray(hu_push.PUSH_DIR, float)
    side = np.array([-d[1], d[0]])
    seen = []
    for k in plan.get("slots") or hu_push.ALL_HAND_SLOTS:
        xy = np.asarray(hu_push.slot_xy(k), float)
        who = "done" if k in done else number[k][0] if k in number else "helper"
        col = HU[who]
        thick = 4 if k == now else 2
        if who == "done":
            at = xy + d * hu_push.LAND_MM
            q = [[*(at + i * 15 * d + j * 11 * side), 14] for i, j in ((1, 1), (1, -1), (-1, -1), (-1, 1))]
        else:
            q = [[*(xy + i * 7 * d + j * 11 * side), 30] for i, j in ((1, 1), (1, -1), (-1, -1), (-1, 1))]
            a, b = survey.project([[*(xy - d * 34), 20], [*(xy + d * 30), 20]]).round().astype(int)
            if who != "helper":
                cv2.arrowedLine(img, tuple(int(v) for v in a), tuple(int(v) for v in b), col, thick, cv2.LINE_AA, tipLength=0.35)
        poly = survey.project(q).round().astype(np.int32)
        cv2.polylines(img, [poly], True, (255, 255, 255) if k == now else col, thick, cv2.LINE_AA)
        c = survey.project([[*(xy - d * 48), 0]])[0]
        seen += [c, *poly]
        s = "ok" if who == "done" else str(number[k][1]) if k in number else "hand"
        tw = cv2.getTextSize(s, 0, 0.5, 1)[0][0]
        cv2.putText(img, s, (int(c[0] - tw / 2), int(c[1] + 5)), 0, 0.5, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(img, s, (int(c[0] - tw / 2), int(c[1] + 5)), 0, 0.5, col, 1, cv2.LINE_AA)
    return _zoom(img, np.array(seen).round().astype(int), margin=50)


def hu_guide(plan, parked, unlocked, done, folded=(), saved=()):
    """[dict(title, text, state done/now/later, button, body)]: the whole hu in order, one step marked 'now'."""
    if plan.get("state") != "ready":
        return [dict(title="Plan the hu", text="Works out which arm pushes which tile. Nothing moves, about 100 s the first time.",
                     state="now", button="Plan the hu", body=dict(action="hu_plan"))]
    first = plan.get("first", "left")
    second = "right" if first == "left" else "left"
    rows = [dict(title="Plan the hu", text=f"Planned at {plan.get('time')}.", ok=True)]
    for n, (arm, other) in enumerate(((first, second), (second, first))):
        slots = hu_order(plan, arm)
        if not slots:
            continue
        pushed = set(slots) <= set(done)
        rows.append(dict(title=f"Move the {other} arm out of the way", ok=bool(parked.get(other)) or pushed,
                         button=f"Move {other} arm away", text="The whole arm moves: it folds up and turns away from "
                         "the hand, to the pose the plan was made for.", body=dict(action="hu_fold", arm=other, ack=True)))
        rows.append(dict(title=f"Dry run with the {arm} arm", ok=bool(unlocked.get(arm)) or pushed,
                         button=f"Dry run {arm} arm", text="It lines up above each tile and never lowers. Then answer the "
                         "question that appears.", body=dict(action="hu_start", arm=arm, mode="hu-dry", ack=True, direct=True)))
        rows.append(dict(title=f"The {arm} arm pushes {len(slots)} tiles", ok=pushed, button=f"Push with {arm} arm",
                         text="Order: " + " ".join(slots) + ". Continue is asked before every tile.",
                         body=dict(action="hu_start", arm=arm, mode="hu", ack=True, direct=True)))
    all_down = all(set(hu_order(plan, a)) <= set(done) for a in (first, second))
    for arm in (second, first):
        home = arm in saved
        rows.append(dict(title=f"Bring the {arm} arm back", ok=all_down and arm not in folded,
                         button=f"{arm.capitalize()} arm to default" if home else f"Turn {arm} arm back",
                         text="The hand is face up. " + ("The arm goes to its default position." if home else
                                                         "No default position is saved, so only the base turns back."),
                         body=dict(action="go_default", arm=arm, ack=True) if home else
                         dict(action="hu_park", arm=arm, to="rest", ack=True, direct=True)))
    out, found = [], False
    for r in rows:
        ok = r.pop("ok")
        state = "done" if ok else "later" if found else "now"
        found = found or not ok
        out.append(dict(r, state=state))
    return out


# Readiness --------------------------------------------------------------------------------------------------
LOAD_S, FIRST_MAP_S, REACH_S, HU_PLAN_S = 16.0, 4.0, 35.0, 100


def _age(feed):
    frames = feed.recent() if hasattr(feed, "recent") else [feed.get()]
    t = max((t for f, t in frames if f is not None), default=None)
    return None if t is None else time.monotonic() - t


def readiness(server, arm, reach, survey_ok, reach_since=None):
    """dict(ready, eta_s or None, checks=[dict(name, state ok/wait/bad, text, eta_s)]) for picking with one arm."""
    rows = []

    def add(name, state, text, eta=None):
        rows.append(dict(name=name, state=state, text=text, eta_s=None if eta is None else max(1, round(eta))))

    bad = []
    for key, words in (("rgb", "overhead color"), ("depth", "overhead depth"), (arm, f"{arm} wrist")):
        age = None if key not in server.feeds else _age(server.feeds[key])
        if age is None or age > 1.5:
            bad.append(words)
    add("Cameras", "wait" if bad else "ok", "No picture from: " + ", ".join(bad) if bad else "All live")

    live, ov = getattr(server, "live_yolo", None), getattr(server, "overhead", None)
    if live is None or ov is None:
        add("Depth and tile check", "bad", "Off. Start the dashboard with --live-yolo")
    else:
        hub, now = live.server, time.monotonic()
        started = getattr(hub, "first_row", None)
        worker = ov.worker_status or hub.perception_status or {}
        failed = [f"{k}: {v}" for k, v in worker.items() if str(v).startswith("failed")]
        latest = ov.latest
        age = None if latest is None else now - latest["time"]
        if hub.latest is None:
            add("Depth and tile check", "wait", "Waiting for a free GPU (the job is queued or starting)")
        elif failed and "moge" in " ".join(failed):
            add("Depth and tile check", "bad", "; ".join(failed)[:160])
        elif now - hub.latest["stamp"] / 1e9 > 5:
            add("Depth and tile check", "bad", "The GPU job stopped. Restart the dashboard")
        elif worker.get("moge") == "loading" or worker.get("sam") == "loading" or not worker:
            add("Depth and tile check", "wait", "Loading MoGe-2 and SAM 3",
                LOAD_S + FIRST_MAP_S - (now - (started or now)))
        elif latest is None:
            add("Depth and tile check", "wait", ov.error or "Making the first height map", FIRST_MAP_S)
        elif ov.fresh() is None:
            add("Depth and tile check", "wait", ov.error or f"Last reading is {age:.0f} s old, waiting for a new one", 3)
        else:
            add("Depth and tile check", "ok", f"Updated {age:.0f} s ago")
    state = (reach or {}).get("state")
    if state == "ready":
        add("Arm reach", "ok", f"{arm} arm ready")
    elif state == "error":
        add("Arm reach", "bad", reach.get("error", "failed"))
    else:
        spent = 0 if reach_since is None else time.monotonic() - reach_since
        add("Arm reach", "wait", f"Working out what the {arm} arm can reach", REACH_S - spent)
    if not survey_ok:
        rows.append(dict(name="First dry run", state="todo", eta_s=None,
                         text=f"Do one dry run with the {arm} arm before picking"))
    waiting = [r for r in rows if r["state"] in ("wait", "bad")]
    etas = [r["eta_s"] for r in waiting]
    return dict(ready=not waiting, checks=rows, eta_s=None if not waiting or None in etas else max(etas))
