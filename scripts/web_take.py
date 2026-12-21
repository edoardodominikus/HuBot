"""The website's "Take a tile" tab (2026-12-17): push one hand tile over, then pick it up flat. Left arm only.

    1. take_push    one slot HuPush run (dry run, then push): the tile ends face up behind the row
    2. take_mark    the operator clicks the two ends of the face on the overhead picture
    3. take_pick    hand_move.FlatTake (dry run, then pick): width grip, carried to a discard cell

Each real step is locked until its own dry run on this camera survey was confirmed. The state is in take.json next to
web_motion's state.json. Every function takes the running web_motion.WebMotion as `m`. NOT COMMISSIONED: no real arm
has run the pick.
"""

import json
import os
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from scripts import default_hold, hand_move, hand_pick, hu_push
from scripts import grasp_tile as gt
from scripts.transfer_zone import DISCARD_CELLS

ARM, OTHER = "left", "right"
SLOTS = tuple(f"H{i:02}" for i in range(5, 18))   # single push AND flat pick plan here with the whole row standing
FILE = "take.json"
MARK_AGE_S = 600.0
FACE_MM, LEN_TOL_MM = 30.0, 6.0
LAND_X_MM = (22.0, 45.0)        # face centre behind the slot centre; real pushes on 2026-12-16 landed 27 to 37 mm
LAND_Y_MM = 16.0
YAW_MAX_DEG = 30.0


def load(m):
    from scripts import web_motion as wm
    try:
        rec = json.loads((Path(wm.STATE).parent / FILE).read_text())
    except (OSError, ValueError):
        rec = {}
    if rec.get("survey") != m.survey_id():
        rec = dict(survey=m.survey_id(), gone=rec.get("gone", []))
    return rec


def save(m, rec):
    from scripts import web_motion as wm
    file = Path(wm.STATE).parent / FILE
    file.parent.mkdir(parents=True, exist_ok=True)
    tmp = file.with_suffix(".tmp")
    tmp.write_text(json.dumps(rec, indent=1) + "\n")
    os.replace(tmp, file)


def sync(m, rec):
    """Record, once, what a finished run of this tab did. Needs m.lock."""
    j = m.job
    info = getattr(j, "take", None)
    if info is None or not j.finished or j.torque_on or getattr(j, "take_synced", False):
        return rec
    j.take_synced = True
    if info["dry"]:
        if j.completed:
            rec["pending"] = dict(step=info["step"], run=str(j.out), slot=info["slot"])
    elif info["step"] == "push" and info["slot"] in getattr(j, "pushed", ()):
        rec["pushed"] = info["slot"]
    elif info["step"] == "pick" and j.completed:
        rec["gone"] = sorted(set(rec.get("gone", [])) | {info["slot"]})
        rec.pop("pushed", None)
        rec["done"] = dict(slot=info["slot"], cell=info["cell"])
    save(m, rec)
    return rec


def view(m):
    """For status(). Needs m.lock."""
    rec = sync(m, load(m))
    mark = rec.get("mark")
    if mark and time.time() - mark["unix"] > MARK_AGE_S:
        mark = None
    return dict(slots=list(SLOTS), cells=list(DISCARD_CELLS), push_ok=rec.get("push_ok") is True,
                pick_ok=rec.get("pick_ok") is True, pending=rec.get("pending"), mark=mark,
                pushed=rec.get("pushed"), gone=rec.get("gone", []), done=rec.get("done"))


def command(m, body):
    action = body["action"]
    if action == "take_picture":
        return picture(m, body)
    if action == "take_mark":
        return mark(m, body)
    if action == "take_review":
        return review(m, body)
    if action == "take_reset":
        with m.lock:
            rec = load(m)
            for key in ("gone", "mark", "pushed", "done"):
                rec.pop(key, None)
            save(m, rec)
        return m.status(heartbeat=False)
    if action in ("take_push", "take_pick"):
        return start(m, body)
    raise ValueError("Unknown action")


def review(m, body):
    if set(body) != {"action", "run", "ok"} or type(body["ok"]) is not bool:
        raise ValueError("Expected run and ok")
    with m.lock:
        rec = sync(m, load(m))
        pending = rec.get("pending")
        if not pending or pending["run"] != body["run"]:
            raise ValueError("No completed dry run to answer")
        rec[pending["step"] + "_ok"] = body["ok"]
        rec.pop("pending")
        save(m, rec)
        m.message = (f"{pending['step'].title()} dry run confirmed. The real {pending['step']} is unlocked."
                     if body["ok"] else f"Not confirmed. The real {pending['step']} stays locked.")
    return m.status(heartbeat=False)


def slot_of(body):
    if body.get("slot") not in SLOTS:
        raise ValueError(f"Slot must be one of {SLOTS[0]} to {SLOTS[-1]}")
    return body["slot"]


def overhead(m):
    feed = m.server.feeds.get("rgb")
    frame = None if feed is None else feed.get()[0]
    if frame is None:
        raise ValueError("No overhead picture")
    return frame


def picture(m, body):
    """The part of the overhead picture where a pushed tile from this slot lies, enlarged for clicking."""
    import cv2

    from scripts import motion_guide
    if set(body) != {"action", "slot"}:
        raise ValueError("Expected slot")
    x, y = hu_push.slot_xy(slot_of(body))
    frame = overhead(m)
    px = m.server.pickup_check.s.project([[x + dx, y + dy, hand_pick.THICK_MM]
                                          for dx in (0, 60) for dy in (-35, 35)])
    h, w = frame.shape[:2]
    x0, y0 = np.clip(np.floor(px.min(0)) - 15, 0, [w - 2, h - 2]).astype(int)
    x1, y1 = np.clip(np.ceil(px.max(0)) + 15, 1, [w, h]).astype(int)
    scale = 640.0 / max(int(x1 - x0), 1)
    crop = cv2.resize(frame[y0:y1, x0:x1], None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    return dict(picture=motion_guide.jpeg(crop, 92), x0=int(x0), y0=int(y0), scale=scale,
                width=crop.shape[1], height=crop.shape[0])


def face_pose(survey, slot, points):
    """(centre mm, yaw deg) of the face whose two ends were clicked (full picture pixels). ValueError if the clicks
    do not describe a tile face that a push of this slot could have left there."""
    ends = survey.plane(points, hand_pick.THICK_MM)[:, :2]
    d = ends[1] - ends[0]
    length = float(np.linalg.norm(d))
    if abs(length - FACE_MM) > LEN_TOL_MM:
        raise ValueError(f"The two points are {length:.0f} mm apart. The face is {FACE_MM:.0f} mm long: click the "
                         "middle of its near end, then the middle of its far end")
    yaw = float((np.degrees(np.arctan2(d[1], d[0])) + 90) % 180 - 90)
    if abs(yaw) > YAW_MAX_DEG:
        raise ValueError(f"The tile would be turned {yaw:.0f} deg (limit {YAW_MAX_DEG:.0f}). Click its two SHORT ends")
    centre = ends.mean(0)
    off = centre - hu_push.slot_xy(slot)
    if not (LAND_X_MM[0] <= off[0] <= LAND_X_MM[1] and abs(off[1]) <= LAND_Y_MM):
        raise ValueError(f"That spot is {off[0]:.0f} mm behind and {off[1]:+.0f} mm beside {slot}. A pushed tile "
                         f"from {slot} lies {LAND_X_MM[0]:.0f} to {LAND_X_MM[1]:.0f} mm behind it")
    return centre, yaw


def mark(m, body):
    if set(body) != {"action", "slot", "points"}:
        raise ValueError("Expected slot and points")
    slot = slot_of(body)
    pts = np.asarray(body["points"], float)
    if pts.shape != (2, 2) or not np.isfinite(pts).all():
        raise ValueError("Expected two points")
    centre, yaw = face_pose(m.server.pickup_check.s, slot, pts)
    with m.lock:
        rec = load(m)
        rec["mark"] = dict(slot=slot, centre=centre.round(1).tolist(), yaw=round(yaw, 1), unix=time.time())
        save(m, rec)
    return m.status(heartbeat=False)


def start(m, body):
    step = body["action"][len("take_"):]
    need = {"action", "slot", "mode", "ack"} | ({"cell"} if step == "pick" else set())
    if set(body) != need or body["ack"] is not True or body["mode"] not in ("dry", "real"):
        raise ValueError("Expected slot, mode" + (", cell" if step == "pick" else "") + " and acknowledged")
    slot, dry = slot_of(body), body["mode"] == "dry"
    cell = body.get("cell")
    if step == "pick" and cell not in DISCARD_CELLS:
        raise ValueError("Cell must be one of " + ", ".join(DISCARD_CELLS))
    with m.lock:
        rec = load(m)
    if not dry and rec.get(step + "_ok") is not True:
        raise ValueError(f"The real {step} is locked until a {step} dry run on this survey is confirmed")
    if slot in rec.get("gone", []):
        raise ValueError(f"{slot} was already taken. Press Hand is full again when a tile is back there")
    mk = rec.get("mark")
    if step == "pick" and not (mk and mk["slot"] == slot and time.time() - mk["unix"] <= MARK_AGE_S):
        raise ValueError(f"Mark the face up tile of {slot} on the overhead picture first")
    s = m._free_arm(ARM)
    held = m.holds[OTHER].active
    with m.lock:
        m.reading = True            # no other run starts while the right arm's pose is read
    try:
        from scripts.check_rest_pose import read_arm
        try:
            other_raw = m.holds[OTHER].positions() if held else m._read_exclusively(OTHER, read_arm)
        except (RuntimeError, OSError) as exc:
            raise ValueError(f"Cannot read the {OTHER} arm to keep clear of it: {exc}") from exc
        model = m._model(ARM)
        other = hu_push.OtherArm(model, m._model(OTHER), other_raw)
        job = build(m, s, model, other, step, slot, cell, dry, rec)
        if step == "push" and held:
            job.other_place = "held still where it is now (its position was just read)"
        job.take = dict(step=step, slot=slot, cell=cell, dry=dry)
        job.web_mode = f"take-{step}{'-dry' if dry else ''}"
        job.log({"web_start": dict(job.take, mark=mk if step == "pick" else None, other_raw=other_raw)})
        with m.lock:
            if m.job is not None and (not m.job.finished or m.job.torque_on):
                raise ValueError("A run is still active")
            m._retire_hu()
            rec = load(m)
            rec.pop("pending", None)
            if step == "pick" and not dry:
                rec.pop("mark", None)       # the tile will not be there any more, or not where it was
            save(m, rec)
            m.job = job
            m.message = ""
            m.heartbeat_stopped = False
            m.hu_parked.pop(ARM, None)
    finally:
        m.reading = False
    m._launch_job(job)
    return m.status(heartbeat=False)


def build(m, s, model, other, step, slot, cell, dry, rec):
    """The run for one step. Nothing moves until it is started and its first prompt answered."""
    from scripts import web_motion as wm
    gone = set(rec.get("gone", []))
    feeds = (s.feeds["rgb"], s.feeds[ARM])
    if step == "push":
        hand = [k for k in hu_push.ALL_HAND_SLOTS if k not in gone]
        args = hu_push.args_for(ARM, [slot], hand=hand, dry_run=dry)
        args.direct = False
        class WebTakePush(default_hold.Holds, wm.WebHuPush):    # takes over a left arm held at its default position
            pass

        job = WebTakePush(args, model, None, feeds)
        job.avoid = other
        job.other_place = "still where it is now, torque off (its position was just read)"
        job.own_process = True
        job.survey_id = m.survey_id()
        job.hu_retired = True       # not part of the hu reveal's record of laid tiles
        job.status = "Checking the push with the arm model. Torque goes on after this"
        return job

    class WebTake(default_hold.Holds, wm._BrowserGate, hand_move.FlatTake):
        pass

    args = SimpleNamespace(dry_run=dry, grasp=not dry, arm=ARM, auto=False, direct=False,
                           tile_width=gt.TILE_SHORT_MM, open_raw=None)
    row = hand_pick.hand_positions()
    neighbours = [v for k, v in row.items() if k != slot and k not in gone]
    mk = rec["mark"]
    job = WebTake(args, model, None, feeds, source_mm=mk["centre"], yaw_deg=mk["yaw"],
                  target_mm=DISCARD_CELLS[cell], neighbours_mm=neighbours, other=other)
    job.prompt_id = None
    job.mode = "take"           # its sequence plans both ends, and refuses with the reason, before torque goes on
    return job
