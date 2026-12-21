"""Turn preflight: run every planning check of a Full turn on the latest real overhead frame, with NO arm motion.

2026-12-18 (operator: "write a test script ... then we know which one work and doesnt"): the day's stops before any
contact were all planning or camera refusals (false depth behind the hand, the green fit on the marker, the carry check
from B). They depend on the table as the camera sees it now, so this reruns the same code on the newest frame that the
running dashboard saved (live session folder), for every step and every case, and prints which would refuse and why.

What it covers (the same functions the turn calls):
  1. right arm draw W01..W06 (upper and lower) to B: web_turn.check_place (gripper at the set down vs depth + hand)
  2. left arm draw W32..W40 (upper and lower) to F: web_turn.check_place
  3. the drawn tile at B seen by the overhead camera: web_turn.find_back (only when a tile lies there now)
  4. left arm flip from B to F at the angles the right arm leaves (-40..0 deg) and of a tile at F: web_flip.choose
     with the same obstacle map as web_motion._flip_choice
What it does not cover: anything that needs the wrist camera or contact (wall line-up, grip, slip in the jaws, the
read, the push onto DH01, the hand insert). Those still need supervised runs.

Reads only files. Run it between runs, never while an arm moves (it refuses when a run folder changed in the last
20 s). Usage:
    .venv/bin/python -m scripts.turn_preflight [--frame DIR] [--out outputs/integration/preflight.md]
"""

import argparse
import glob
import json
import os
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from scripts import default_pose, hu_push, layout_target, web_flip, web_turn
from scripts import grasp_tile as gt
from scripts.pickup_check import PickupCheck
from scripts.real_arm_model import RealArmModel
from scripts.web_motion import OPEN_RAW

# a frame outside a live session folder: the camera pose adopted now (configs/stand_setup.json)
POSE = json.loads(Path("configs/stand_setup.json").read_text())["table_calibration"]
FACTORY = "outputs/integration/d435i_factory_20261214.json"
RIGHT_SLOTS = [f"W{i:02}" for i in range(1, 7)]
LEFT_SLOTS = [f"W{i:02}" for i in range(32, 41)]
B_YAWS = (-40.0, -32.0, -25.0, -15.0, 0.0)
QUIET_S = 20.0


class Feed:
    """A dashboard feed that always hands out this one saved picture as if it were fresh."""

    def __init__(self, img):
        self.img = img

    def get(self):
        return self.img, time.monotonic()


def latest_frame(root=os.environ.get("MAHJONG_LIVE_DIR", "outputs/live")):
    for session in sorted(glob.glob(f"{root}/*/"), reverse=True):
        frames = sorted(glob.glob(f"{session}frames/*/"))
        for f in reversed(frames):
            if os.path.exists(f + "rgb.png") and os.path.exists(f + "depth.png"):
                return Path(f)
    raise SystemExit("No saved live frame with rgb.png and depth.png")


def arm_moving():
    runs = gt.runs_dir()
    newest = max((p for p in runs.iterdir() if p.is_dir()), key=lambda p: p.stat().st_mtime, default=None)
    if newest is None:
        return None
    ev = newest / "events.json"
    t = max(newest.stat().st_mtime, ev.stat().st_mtime if ev.exists() else 0)
    return newest.name if time.time() - t < QUIET_S else None


def wall_row(slot, layer):
    xy, yaw = layout_target.WALL[slot]
    z = 28.0 if layer == "upper" else 14.0
    return dict(geometry=dict(center_mm=[float(xy[0]), float(xy[1]), z], yaw_deg=float(yaw)),
                layout=dict(kind="wall", slot=slot, layer=layer, grip_mm=30.0, match=dict(across_mm=8.0, along_mm=15.0)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frame", type=Path, help="a live frame folder with rgb.png and depth.png (default: newest)")
    ap.add_argument("--out", type=Path, default=Path("outputs/integration/preflight.md"))
    ap.add_argument("--force", action="store_true", help="run even if a run folder changed in the last 20 s")
    ap.add_argument("--draw-and-flip-only", action="store_true", help="skip the push, the hand carries and the river move")
    ap.add_argument("--empty-radius", type=float, default=25.0, help="mm around each --assume-empty spot (default 25)")
    ap.add_argument("--assume-empty", default="", help="F,B: treat these spots as empty table (rehearse the next turn "
                    "while a tile from the last one still lies there; depth points within 25 mm become table level)")
    a = ap.parse_args()
    busy = arm_moving()
    if busy and not a.force:
        raise SystemExit(f"A run is writing ({busy}). Run the preflight when no arm moves.")
    frame = a.frame or latest_frame()
    rgb, depth = cv2.imread(str(frame / "rgb.png")), cv2.imread(str(frame / "depth.png"), cv2.IMREAD_UNCHANGED)
    # the camera pose the frame was recorded with (2026-12-18 18:20 the camera moved 8 mm, a new pose was adopted)
    pose = frame.parent.parent / "pose.json"
    check = PickupCheck(pose if pose.exists() else POSE, FACTORY)
    print("Camera pose:", check.s.path, flush=True)
    empty = [dict(F=web_turn.FLIP_MM, B=web_turn.SHARED_MM)[k.strip()] for k in a.assume_empty.split(",") if k.strip()]
    if empty:
        points = check.points

        def flattened(*args, **kw):
            pts = points(*args, **kw).copy()
            for c in empty:
                pts[np.hypot(pts[:, 0] - c[0], pts[:, 1] - c[1]) < a.empty_radius, 2] = 0.0
            return pts
        check.points = flattened
    m = SimpleNamespace(server=SimpleNamespace(feeds={"rgb": Feed(rgb), "depth": Feed(depth)}, pickup_check=check))
    models = {arm: RealArmModel(arm=arm) for arm in ("left", "right")}
    rows, t0 = [], time.monotonic()

    def record(step, case, fn):
        t = time.monotonic()
        try:
            out = fn()
            rows.append((step, case, "PASS", "" if out is None else str(out)[:120], time.monotonic() - t))
        except (ValueError, gt.Halt) as exc:
            rows.append((step, case, "REFUSE", str(exc)[:220], time.monotonic() - t))
        except Exception as exc:          # a fault in the check itself, not a refusal
            rows.append((step, case, "ERROR", f"{type(exc).__name__}: {exc}"[:220], time.monotonic() - t))
        print(" | ".join(str(x) for x in rows[-1][:4]), flush=True)

    for slot in RIGHT_SLOTS:
        for layer in ("upper", "lower"):
            record("right draw to B", f"{slot} {layer}",
                   lambda: web_turn.check_place(m, web_turn.SHARED_MM, wall_row(slot, layer), models["right"]))
    for slot in LEFT_SLOTS:
        for layer in ("upper", "lower"):
            record("left draw to F", f"{slot} {layer}",
                   lambda: web_turn.check_place(m, web_turn.FLIP_MM, wall_row(slot, layer), models["left"]))
    record("overhead sees the tile at B", "now", lambda: web_turn.find_back(m, np.array(web_turn.SHARED_MM)) or
           (_ for _ in ()).throw(ValueError("no face down tile by itself at B in this frame")))

    L = models["left"]
    around = web_flip.Around(
        web_flip.look(check, rgb, depth, keep=web_flip.hand_shadow(check)),
        web_flip.Gripper(L, web_flip.flip_module().st.OPEN_RAW),
        hu_push.OtherArm(L, models["right"], default_pose.get("right")))
    hover = json.loads((gt.WS / gt.POSES_BY_ARM["left"]).read_text())["hover_test"]["raw"]
    only = np.array(web_turn.FLIP_MM)
    for yaw in B_YAWS:
        record("left flip from B to F", f"tile at B, {yaw:+.0f} deg",
               lambda: web_flip.choose(L, around, np.r_[web_turn.SHARED_MM, 14.0], yaw, hover, only)["why"] or "flip in place")
    for yaw in (-10.0, 0.0, 10.0):
        record("left flip at F", f"tile at F, {yaw:+.0f} deg",
               lambda: web_flip.choose(L, around, np.r_[web_turn.FLIP_MM, 14.0], yaw, hover, only)["why"] or "flip in place")

    if not a.draw_and_flip_only:
        rest_of_turn(record, m, check, rgb, depth, models, hover)

    lines = [f"# Turn preflight, {time.strftime('%Y-%m-%d %H:%M:%S')}", "",
             f"Frame: `{frame}`. Assumed empty: {a.assume_empty or 'nothing'}{f' (within {a.empty_radius:.0f} mm)' if a.assume_empty else ''}. No arm moved. Planning checks only (see the script's docstring for what is not covered).",
             "", "| Step | Case | Result | Reason | s |", "|---|---|---|---|---|"]
    lines += [f"| {s} | {c} | {r} | {w.replace('|', '/')} | {d:.1f} |" for s, c, r, w, d in rows]
    n = {k: sum(r[2] == k for r in rows) for k in ("PASS", "REFUSE", "ERROR")}
    lines += ["", f"PASS {n['PASS']}, REFUSE {n['REFUSE']}, ERROR {n['ERROR']}, {time.monotonic() - t0:.0f} s"]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text("\n".join(lines) + "\n")
    print(lines[-1], f"-> {a.out}")


def rest_of_turn(record, m, check, rgb, depth, models, hover):
    """After the flip: the push onto DH01, the hand carries (the new tile into a free cell, a hand tile out onto the
    flip spot) and moving the discard on from DH01 to the river. Each is the job the dashboard builds (push_job,
    carry_job, move_job) on this picture, asked for the plan it makes before torque goes on. No motor server."""
    import tempfile
    from scripts import hand_insert, hand_pick, physical_session
    from scripts.transfer_zone import DISCARD_CELLS
    os.environ["MAHJONG_RUNS_DIR"] = tempfile.mkdtemp(prefix="preflight_runs_")    # the jobs make run folders
    images = {"rgb": rgb, "depth": depth}
    physical_session.synchronized = lambda feeds, names, *_: {k: (images[k], time.monotonic()) for k in names}
    L = models["left"]
    m2 = SimpleNamespace(server=m.server, _model=lambda arm: models[arm], survey_id=lambda: None)
    s = SimpleNamespace(feeds={"rgb": Feed(rgb), "left": Feed(None)})
    other = hu_push.OtherArm(L, models["right"], default_pose.get("right"))
    q_ht = L.q(hover)
    start = default_pose.get("left") or hu_push.rest_raw("left")
    q0 = L.q(start)
    stand = np.array(web_turn.FLIP_MM) + web_turn.STAND_OFF_MM

    def to_hover():
        try:
            other.check_path(q0, q_ht, "start to hover_test")
        except ValueError as exc:
            raise gt.Halt(str(exc)) from exc

    def push():
        job = web_turn.push_job(m2, s, stand, True)
        job.own_process, job.avoid = False, other
        plan = job.plan_free(job.stand, q_ht)
        job.check_path(q0, q_ht)
        job.check_path(q_ht, plan["q"][0], low_ok_mm=hu_push.ABOVE_Z_MM - 5)
        to_hover()
        try:
            other.check_path(q_ht, plan["q"][0], "hover_test to above the tile")
        except ValueError as exc:
            raise gt.Halt(str(exc)) from exc
        return f"push from ({stand[0]:.0f}, {stand[1]:.0f}), {len(plan['q'])} poses"
    record("push onto DH01", "flipped tile on F", push)

    cells = [f"H{n:02}" for n in range(1, 18)]

    def carry(kind, cell):
        xy = hu_push.slot_xy(cell)
        src, dst = (stand, xy) if kind == "insert" else (xy, stand)
        others = {k: hu_push.slot_xy(k) for k in cells if k != cell}
        job = web_turn.carry_job(m2, s, L, other, kind, src, dst, others, [], False)
        job.closed, job.offset = job.jaw_floor(), np.zeros(2)
        job.carry_plan(job.source_mm, job.target_mm, rough=True)
        job.check_path(q0, q_ht)
        to_hover()
        return f"{kind} {cell}"
    for cell in hand_insert.CELLS:
        record("new tile into the hand", f"F to {cell}", lambda: carry("insert", cell))
    for cell in hand_insert.CELLS:
        record("hand tile out to F", f"{cell} to F", lambda: carry("remove", cell))

    def move(cell):
        job = web_turn.move_job(m2, s, L, other, DISCARD_CELLS[web_turn.PUSH_CELL], 0.0, cell, False, [])
        job.plans()
        return f"DH01 to {cell}"
    for cell in web_turn.RIVER:
        record("discard on to the river", f"DH01 to {cell}", lambda: move(cell))


if __name__ == "__main__":
    main()
