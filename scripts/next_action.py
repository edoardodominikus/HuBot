"""The "Next action" button (2026-12-17): works out what HuBot has to do now, and starts it after the operator's press.

    a hand is being recorded    the game flow knows the next action (2026-12-17 evening). HuBot's draw and discard are
                                played by the arms and recorded by the flow (scripts/robot_turn.py). So is moving its old
                                discard off DH01, once nobody can claim it. Claims, flowers, a Hu and everybody else's
                                turn are shown as words: a person does those
    no hand is recorded         practice. HuBot always draws next. The wall tile comes from the camera: the first stack
                                from W01 that still has tiles, or the tile that already lies face down on a turn spot

Every motion is scripts/web_turn's full turn with all its own checks and locks. This file only chooses its input, and it
never skips a stack the camera is not sure about. Nothing here opens a port, a camera or a motor.

`m` is the running web_motion.WebMotion. Too slow for status(): only called by a request of its own."""

import json
import os
import time
from collections import Counter
from pathlib import Path
from statistics import median

import numpy as np

from scripts import layout_target, overhead_perception, robot_turn, web_turn
from scripts.discard_layout import SEATS
from scripts.table_advisor import draw_hint
from scripts.transfer_zone import CELL_HALF, DISCARD_CELLS

PICTURES, AGREE, LOOK_S = 5, 3, 3.0       # detector pictures per look, how many must show a tile
LAYER_OF = {1: "lower", 2: "upper"}
SAY = {"upper": "top", "lower": "bottom"}
KEYS = ("slot", "layer", "from_spot")
# One line per press (2026-12-17): a press that "did nothing" at 22:09 and 22:33 left no trace on the dashboard
LOG = Path(__file__).resolve().parents[1] / "outputs/integration/web_motion/next_action.jsonl"
NOTES = ("balls not ticked", "cancelled", "auto hu")   # what ends a press on the page itself, and the hu it starts by itself
# Where a person puts old discards once RIVER is full: away from the flip spot, the shared spot and the table marker
BY_HAND_CELLS = ("DH08", "DH16", "DH15")
FIRST_GO_S = 5.0
MODEL_OFF_MM = 10.0       # an arm whose wrist camera keeps correcting more than this is not sent (right arm, 12-17 evening)
RECENT_RUNS, RECENT_SHIFTS = 15, 6
SHIFT_KEYS = ("slot_check", "hu_register", "place_check", "register")
SAME_MODEL = ("arm", "base_mm", "joint_map", "lens", "survey")      # not "motion": speeds do not move the arm
HAND_OVER = ("put the {side} tile of {slot} face down on the flip spot: half over the edge of DH01 that faces HuBot, "
             "the long side pointing away from HuBot. Then press Next action, the left arm flips it from there")


class Blocked(ValueError):
    """A person has to do something first. The text says what."""
    title = "A person first"


class Waiting(Blocked):
    """Nothing is wrong, it just is not the arms' moment."""
    title = "HuBot waits"


# What is on the table -----------------------------------------------------------------------------------------------
def first_tile(heights, reasons=None):
    """(slot, layer) of the next tile from the W01 end. heights: {slot: 0, 1, 2 or None when the camera is not sure}."""
    for slot in (f"W{i:02}" for i in range(1, 41)):
        n = heights.get(slot)
        if n is None:
            why = (reasons or {}).get(slot)
            raise Blocked(f"The camera is not sure how many tiles stand on {slot}, and the next tile comes from there. "
                          "Straighten that stack" + (f" ({why})" if why else ""))
        if n:
            return slot, LAYER_OF[n]
    raise Blocked("The wall is empty")


def wall_now(m):
    """({slot: height or None}, {slot: reason}) from one fresh overhead picture."""
    from scripts.physical_session import synchronized
    pair = synchronized(m.server.feeds, ("rgb", "depth"), {})
    (image, t_rgb), (depth, t_depth) = pair.get("rgb", (None, 0)), pair.get("depth", (None, 0))
    now = time.monotonic()
    if image is None or depth is None or not (0 <= now - t_rgb < 0.5 and 0 <= now - t_depth < 0.5):
        raise Blocked("No fresh overhead picture")
    rows = overhead_perception.estimate(m.server.pickup_check, image, depth)
    return {k: None if r.get("conflict") else r.get("height") for k, r in rows.items()}, \
           {k: r.get("reason", "") for k, r in rows.items()}


def pictures(m):
    """Boxes of several different detector pictures taken from now on."""
    out, last, t0 = [], None, time.monotonic_ns()
    end, error = time.monotonic() + LOOK_S, "no new pictures"
    while len(out) < PICTURES and time.monotonic() < end:
        row = m.server.live_yolo.read()
        if "error" in row:
            error = row["error"]
        elif row["stamp"] != last and row["stamp"] >= t0:
            last = row["stamp"]
            out.append(row["boxes"])
            continue
        time.sleep(0.03)
    if len(out) < PICTURES:
        raise Blocked(f"The tile detector is not running: {error}")
    return out


def lies_there(m, seen, place, spot, within):
    """The face most pictures show near spot, or None."""
    hits = [web_turn.nearest(m.server.pickup_check.s, boxes, place, np.asarray(spot, float), within) for boxes in seen]
    faces = [h[0] for h in hits if h]
    return max(faces, key=faces.count) if len(faces) >= AGREE else None


# What the arms can do -----------------------------------------------------------------------------------------------------
_reach, _shifts = {}, {}


def reachable(m, slot, layer, arm):
    """None when the website's own pre-torque checks let `arm` take this wall tile to its turn spot, else the reason.
    Arm models only: what stands on the table is checked again by web_turn before the turn starts."""
    from scripts import grasp_tile as gt
    from scripts import web_motion as wm
    model = m._model(arm)
    key = (slot, layer, arm, gt.calibration_identity(model, m.survey_id())["key"])
    if key not in _reach:
        xy, _ = layout_target.WALL[slot]
        z = layout_target.LAYERS[layer]
        row = dict(geometry=dict(center_mm=[xy[0], xy[1], z], yaw_deg=None),
                   layout=dict(kind="wall", slot=slot, layer=layer, grip_mm=30.0))
        spot = web_turn.SHARED_MM if arm == "right" else web_turn.FLIP_MM
        try:
            m._reach_check(row, model)
            gt.carry_plan_check(model, np.array([xy[0], xy[1], z], float), None, row["layout"], spot, wm.OPEN_RAW[arm])
            _reach[key] = None
        except (ValueError, gt.Halt) as exc:
            _reach[key] = str(exc)
    return _reach[key]


def run_shifts(path):
    """(calibration identity, [shift mm, ...], a finished calibration sweep) of one run folder, cached by its file's
    time."""
    f = path / "events.json"
    try:
        stamp = f.stat().st_mtime
    except OSError:
        return None, [], False
    if _shifts.get(path, (None,))[0] != stamp:
        ident, shifts, sweep = None, [], False
        try:
            for e in json.loads(f.read_text()):
                if ident is None and isinstance(e.get("calibration"), dict):
                    ident = e["calibration"]
                sweep = sweep or str(e.get("status", "")).startswith("Calibration sweep complete")
                for k in SHIFT_KEYS:
                    v = e.get(k)
                    if isinstance(v, dict) and isinstance(v.get("shift_mm"), list) and len(v["shift_mm"]) >= 2:
                        shifts.append(float(np.hypot(*v["shift_mm"][-2:])))
        except (OSError, ValueError):
            pass
        _shifts[path] = stamp, ident, shifts, sweep
    return _shifts[path][1:]


def model_off(m, arm):
    """Median size (mm) of the wrist camera's last corrections for this arm under its current calibration, or None
    when there are too few. A large value means the arm model and the real arm disagree: carries and clearance checks
    then plan with a wrong arm. Runs before the arm's latest finished calibration sweep do not count: the sweep
    measured the arm as it stands now (12-17 20:02, right arm 2.3 mm on the marker after 13 to 21 mm before)."""
    from scripts import grasp_tile as gt
    now = gt.calibration_identity(m._model(arm), m.survey_id())
    try:
        runs = sorted((p for p in gt.runs_dir().iterdir() if p.is_dir()), key=lambda p: p.name, reverse=True)
    except OSError:
        return None
    seen = []
    for p in runs[:RECENT_RUNS]:
        ident, shifts, sweep = run_shifts(p)
        if sweep and ident and ident.get("arm") == arm:
            break
        if ident and all(ident.get(k) == now.get(k) for k in SAME_MODEL):
            seen.extend(reversed(shifts))
        if len(seen) >= RECENT_SHIFTS:
            break
    return round(median(seen[:RECENT_SHIFTS]), 1) if len(seen) >= 3 else None


# What to do ----------------------------------------------------------------------------------------------------------
def game_of(m):
    """(flow, records, state) of the hand being recorded. flow None: recorded by hand, the arms can not join. None: no
    hand is recorded."""
    advisor = getattr(m.server, "advisor", None)
    if advisor is None:
        return None
    flow, records = getattr(advisor, "flow", None), []
    if flow is not None:
        records, state = flow.game()
    else:
        try:
            state = json.loads((advisor.path / "turn.json").read_text()).get("state")
        except FileNotFoundError:
            state = None
    return None if not state or state["phase"] == "ended" else (flow, records, state)


REVEALS = {}      # (hand folder, Hu event id): the hu with both arms Next action started for that win


def ended(m):
    """dict(text, won, key, sequence) of a recorded hand that has ended, else None. won: HuBot won it. game_of leaves an
    ended hand out (a practice turn may follow it), so after HuBot's Hu on 6s (2026-12-19 18:00) Next action fell back to
    practice and asked for DH01 to be cleared for a new draw. A person ends the hand with Next hand in Follow the game."""
    advisor = getattr(m.server, "advisor", None)
    flow = getattr(advisor, "flow", None)
    if flow is None:
        return None
    records, state = flow.game()
    if not state or state["phase"] != "ended":
        return None
    hu = [r["event"] for r in records if (r.get("event") or {}).get("event_type") == "HU_CONFIRMED"]
    won = bool(hu) and hu[-1].get("seat") == 0
    who = "HuBot won" if won else SEATS[hu[-1]["seat"]] + " won" if hu and hu[-1].get("seat") in range(4) else "nobody won"
    return dict(text=f"The hand is over: {who}. Press Next hand in Follow the game", won=won, sequence=state["sequence"],
                key=(str(getattr(advisor, "path", "")), hu[-1].get("event_id") if hu else None))


def hu_reveal(m, e):
    """HuBot won: one Next action press starts "Hu with both arms" (operator 2026-12-19: "if the robot spots hu then we
    can start dual arm hu. then the game is finished", "one press hu is fine"). The page folds held arms and counts down
    as the Hu reveal tab's button does, web_motion._hu_both_start does every check of that button."""
    job = REVEALS.get(e["key"])
    if job is not None and job.finished and job.completed:
        raise Blocked("The hand is over: HuBot's hand is shown. Press Next hand in Follow the game")
    try:                                  # after a dashboard restart REVEALS is empty: the rack itself says it
        rack = web_turn.steady_hand(m).get("rack")
    except Exception:                     # noqa: BLE001  no reading: the reveal's own checks look again
        rack = None
    if rack and not any(rack):
        raise Blocked("The hand is over: the camera sees no tile standing in HuBot's hand any more. Press Next hand in "
                      "Follow the game")
    stands = lies_there(m, pictures(m), web_turn.standing_xy, np.array(web_turn.FLIP_MM) + web_turn.STAND_OFF_MM,
                        web_turn.STAND_NEAR_MM)
    if stands:
        raise Blocked(f"HuBot won. First stand the winning {stands} from the flip spot in the free place of HuBot's hand, "
                      "so that the hu reveal shows it too")
    again = " again, the last one did not finish" if job is not None else ""
    return dict(mode="game", kind="hu", sequence=e["sequence"], slot="", layer="", from_spot=False, arm="both", key=e["key"],
                text=f"HuBot won: both arms push its hand face up{again}")


def over(records, state):
    """Nobody draws any more: turn_flow.derive says "The wall is finished". From the record itself, since the page's view
    follows it one scan later."""
    return state["phase"] == "ended" or state["phase"] == "awaiting_draw" and bool(records) and records[-1].get("drawable", 1) <= 0


def settled(flow, records, state):
    """(event id, face, all used cells, cell, table mm) of HuBot's discard that must move on once nobody can claim it
    any more, "offer" while they can, else None. That is the one on DH01 (the next flip needs it), and since 2026-12-19
    a hand tile the hand push laid in the way of the shared spot B or the flip (web_turn.blocks_next_turn). Operator
    15:56: "when we push and discard one of our tile the place with the buffer will get stuck"."""
    prior = flow.prior(records, state)
    found = None
    for k, b in prior.items():
        if b["seat"] != 0 or k in web_turn.RIVER or k == web_turn.PUSH_CELL and web_turn.KEEP_ON_PUSH_CELL:
            continue            # 2026-12-19 23:30: a discard on DH01 stays, a person moves it when the turn needs it
        xy = b.get("flat_xy_mm") or web_turn.cell_xy(k).tolist()
        if k == web_turn.PUSH_CELL or web_turn.blocks_next_turn(xy) is not None:
            found = (k, b, xy) if found is None or k == web_turn.PUSH_CELL else found
    if found is None:
        return None
    k, b, xy = found
    offer = state["phase"] == "awaiting_response" and state["last_discard"]["event_id"] == b["id"]
    return "offer" if offer else (b["id"], b["tile"], list(prior), k, [float(v) for v in xy[:2]])


def recorded(m):
    """What HuBot has to do in the hand being recorded, or None without one. dict(mode "game", kind, sequence, text, ...)
    of something the arms can do, Blocked with the words of the game when a person comes first."""
    game = game_of(m)
    if game is None:
        return None
    flow, records, state = game
    if flow is None:
        raise Blocked("A hand is being recorded without --auto-turns. The arms can not play into it")
    v = flow.view()
    out = dict(mode="game", sequence=state["sequence"])
    if v.get("problem"):
        raise Blocked("The game is paused: " + v["problem"])
    if over(records, state) or v.get("over"):   # 2026-12-18: no arm tidies DH01 once nobody can draw any more
        raise Blocked("The hand is over: " + v["text"] + ". Press Next hand in Follow the game")
    if v.get("need") == "check":                # the table and the record disagree: no arm adds to that
        raise Blocked("First, in Follow the game: " + v["text"])
    if v.get("off"):                            # the game asks where that old discard went
        raise Blocked("First, in Follow the game: " + v["text"])
    claiming = v.get("robot") == "claim" and state["phase"] == "awaiting_response"
    lying = [x["face"] for x in list(getattr(flow, "shown", None) or ())]
    if lying and not claiming:            # HuBot's claim tiles the arm laid still lie in front of its hand
        raise Blocked(f"Please do this by hand first: put the {' '.join(lying)} lying face up in front of HuBot's hand on "
                      "its meld cells, with the claimed tile. The arms wait until the camera sees that place empty")
    old = settled(flow, records, state)
    if old and old != "offer":
        event_id, face, used, src, xy = old
        # a discard from DH01 goes to any river cell; one the hand push laid only to a cell out of B's and F's way
        cell = next((k for k in web_turn.RIVER if k not in used and k != src and (
            src == web_turn.PUSH_CELL or web_turn.blocks_next_turn(web_turn.cell_xy(k)) is None)), None)
        if cell is None:
            free = [k for k in BY_HAND_CELLS if k not in used]
            why = "The next tile is flipped there" if src == web_turn.PUSH_CELL else \
                "It lies in the way of the shared spot B, where the next tile is set down"
            raise Blocked(f"The arm has no free cell for it. Please take {face} off {src} by hand: put it "
                          + (f"on {free[0]}, or " if free else "") + f"off the table. {why}. "
                          "If the game asks where it went, answer in Follow the game")
        return dict(out, kind="move", slot=src, layer=cell, from_spot=False, arm="left", event=event_id, face=face,
                    used=used, at_mm=xy, text=f"Move HuBot's old {face} from {src} to {cell} with the left arm")
    if v.get("need") == "person":
        raise Blocked("First, in Follow the game: " + v["text"])
    if state["phase"] == "awaiting_response" and v.get("robot") != "claim" or state["current_seat"] != 0 and v.get("robot") != "claim":
        raise Waiting(v["text"])
    if claiming:
        return claim_show(state, v, out)
    if claim_discard(records, state, v):
        face = state["decision"]["tile"]
        return dict(out, kind="discard", face=face, cell=v.get("cell"), want=len(state["robot_hand"]),
                    hand=Counter(state["robot_hand"]), task=v.get("task"))
    if state["phase"] not in robot_turn.DRAWS:       # HuBot's own claim, or a discard after a claim or a stopped turn
        task = v.get("task")
        raise Blocked("Please do this by hand: " + (", then ".join(task["steps"]) if task else v["text"]))
    if v.get("robot") != "draw":                     # the plan still changes: a flower, an unclear rack, a tile on its way
        raise Waiting(v["text"])
    hint = draw_hint(records, state["phase"])
    if not hint:
        raise Blocked("The wall is finished")
    slot, layer = hint.split()
    return dict(out, kind="draw", hint=(slot, layer), want=len(state["robot_hand"]), hand=Counter(state["robot_hand"]),
                used=list(flow.prior(records, state)))


CLAIMS = ("PONG_CONFIRMED", "CHI_CONFIRMED")


def claim_discard(records, state, v):
    """HuBot discards right after its own Pong or Chi: no tile was drawn, the discard comes from the hand (2026-12-19).
    A Kong is followed by a replacement draw, which is an ordinary turn."""
    last = records[-1]["event"] if records else {}
    return state["phase"] == "awaiting_discard" and state["current_seat"] == 0 and v.get("robot") == "discard" \
        and last.get("event_type") in CLAIMS and last.get("seat") == 0 and not records[-1].get("held") \
        and (state.get("decision") or {}).get("action") == "DISCARD"


def claim_show(state, v, out):
    """HuBot's own Chi, Pong or Kong was answered: its left arm pushes the claim tiles over face up (web_turn.ClaimShow),
    a person takes them and the claimed tile to the meld cells. claim_slots picks the slots."""
    from scripts.turn_flow import NAMES

    face, offered, task = v.get("face"), v.get("offered"), v.get("task") or {}
    meld = list((state.get("decision") or {}).get("selected_meld") or ())
    own = list((Counter(meld) - Counter([face])).elements())
    if not face or not offered or not own:
        raise Blocked("Please do this by hand: " + (", then ".join(task["steps"]) if task.get("steps") else v["text"]))
    action = ((v.get("result") or {}).get("action")) or ""
    return dict(out, kind="claim", face=face, offered=offered, meld=meld, own=own, name=NAMES.get(action, "claim"),
                cells=list(task.get("destination") or ()), want=len(state["robot_hand"]), hand=Counter(state["robot_hand"]),
                task=task)


def claim_words(c, lying=(), rest=()):
    """What the person does after (or instead of) the arm's pushes."""
    cells = c["cells"]
    where = f"on {cells[0]} to {cells[-1]}" if cells else "on HuBot's meld cells"
    parts = [f"take {c['face']} from {c['offered']}"]
    if lying:
        parts.append(f"the {' '.join(lying)} lying face up in front of HuBot's hand")
    if rest:
        rest = sorted(rest)
        parts.append(f"{' '.join(f for _, f in rest)} from the rack at {' '.join(k for k, _ in rest)}")
    then = "take a replacement from the end of the wall" if len(c["meld"]) == 4 else "HuBot discards"
    return f"{', '.join(parts[:-1]) + ' and ' + parts[-1] if len(parts) > 1 else parts[0]}, put all {len(c['meld'])} " \
           f"face up {where}. Then {then}"


# 2026-12-19: off. The right arm cannot hu push one hand tile while its neighbours stand (web_turn.RIGHT_PUSH_SLOTS),
# so HuBot's claim tiles go to the left arm alone. True brings the two arm claim back (tested with fake runs only).
CLAIM_BOTH_ARMS = False


def claim_arms(m):
    """{slot: arm} for HuBot's claim tiles. Operator 2026-12-19: "it should be both arm doing task in parallel depending
    on which tiles is closer to who but keep in mind not to let them crash". Each slot goes to the arm whose share of the
    hu plan holds it (the arm that reaches it best), the right arm only where its pushed tile lands clear of wall stack
    W01 (web_turn.RIGHT_PUSH_SLOTS). Both arms only with the two arm coordinator, a ready hu plan without a door and a
    right arm model that is not off; else the left arm alone (web_turn.HAND_PUSH_SLOTS)."""
    left = {k: "left" for k in web_turn.HAND_PUSH_SLOTS}
    if not CLAIM_BOTH_ARMS or not web_turn.RIGHT_PUSH_SLOTS:
        return left
    h = getattr(m, "hu", None) or {}
    both = h.get("both") or {}
    if not getattr(m, "two_arm", False) or getattr(m, "co", None) is None or h.get("state") != "ready" \
            or both.get("door") or not both.get("orders"):
        return left
    off = model_off(m, "right")
    if off is not None and off > MODEL_OFF_MM:
        return left
    out = {k: "left" for k in both["orders"].get("left", ()) if k in web_turn.HAND_PUSH_SLOTS}
    out.update({k: "right" for k in both["orders"].get("right", ()) if k in web_turn.RIGHT_PUSH_SLOTS})
    return out


def claim_slots(m, c):
    """([(slot, face)] the arms push over, [(slot, face)] a person takes, the hand the camera reads, {slot: arm}).
    Blocked with the person's words when no arm has anything to push."""
    reach = claim_arms(m)
    hand = web_turn.hand_now(m, c["want"], fewer=len(c["own"]))
    now = Counter(hand.values())
    gone, extra = c["hand"] - now, now - c["hand"]
    if extra or any(n > c["own"].count(f) for f, n in gone.items()):
        raise Blocked("HuBot's hand differs from the recorded game: the camera misses " + " ".join(gone.elements())
                      + " and reads " + " ".join(extra.elements()) + " instead. Straighten the tiles")
    def pick(faces):
        out, used = [], set()
        for f in faces:
            k = min((k for k, x in hand.items() if x == f and k not in used),
                    key=lambda k: (k not in reach, -int(k[1:])))
            used.add(k)
            out.append((k, f))
        return out
    if gone:                              # already pushed over (or taken by a person)
        rest = pick((Counter(c["own"]) - gone).elements())
        raise Blocked("Please do this by hand: " + claim_words(c, list(gone.elements()), rest))
    picks = pick(c["own"])
    pushes = sorted((p for p in picks if p[0] in reach), key=lambda p: -int(p[0][1:]))
    rest = [p for p in picks if p[0] not in reach]
    if not web_turn.HAND_PUSH or not pushes:
        lo, hi = min(reach, key=lambda k: int(k[1:])), max(reach, key=lambda k: int(k[1:]))
        who = "arms' pushes reach" if "right" in reach.values() else "left arm's push reaches"
        why = "The arm's hand push is switched off" if not web_turn.HAND_PUSH else \
            f"They stand in {' '.join(sorted(k for k, _ in picks))}, and the {who} {lo} to {hi} only"
        raise Blocked(f"Please do this by hand: {claim_words(c, rest=picks)}. {why}")
    return pushes, rest, hand, {k: reach[k] for k, _ in pushes}


def by_hand(c, why):
    task = c.get("task")
    steps = ", then ".join(task["steps"]) if task and task.get("steps") else f"Put {c['face']} face up on {c['cell']}"
    return Blocked(f"Please do this by hand: {steps}. {why}")


def discard_slot(m, c):
    """The hand slot the left arm pushes c's tile over from, as in the hu (web_turn.ClaimDiscard). Blocked with the
    person's steps when no copy of it stands where the push reaches."""
    hand = web_turn.hand_now(m, c["want"])
    if Counter(hand.values()) != c["hand"]:
        away, extra = list((c["hand"] - Counter(hand.values())).elements()), list((Counter(hand.values()) - c["hand"]).elements())
        raise Blocked("HuBot's hand differs from the recorded game: the camera misses " + " ".join(away)
                      + " and reads " + " ".join(extra) + " instead. Straighten the tiles")
    if not web_turn.HAND_PUSH:
        raise by_hand(c, "The arm's hand push is switched off")
    slots = [k for k, f in hand.items() if f == c["face"]]
    reach = [k for k in slots if k in web_turn.HAND_PUSH_SLOTS]
    if not reach:
        lo, hi = web_turn.HAND_PUSH_SLOTS[0], web_turn.HAND_PUSH_SLOTS[-1]
        raise by_hand(c, f"{c['face']} stands in {' and '.join(slots)}, and the left arm's push reaches {lo} to {hi} only")
    # a copy whose pushed tile lands out of the next draw's way first, then the one nearest the right end
    land = lambda k: np.asarray(web_turn.hu_push.slot_xy(k), float) + [web_turn.LAND_MM, 0.0]
    slot = min(reach, key=lambda k: (web_turn.blocks_next_turn(land(k)) is not None, -int(k[1:])))
    return slot, hand


def next_tile(heights, reasons, hint):
    """The game's own next tile, when the camera sees the wall the same way."""
    slot, layer = hint
    n = heights.get(slot)
    if n is None:
        raise Blocked(f"The camera is not sure how many tiles stand on {slot}, and HuBot's tile comes from there. "
                      "Straighten that stack" + (f" ({reasons.get(slot)})" if reasons.get(slot) else ""))
    if LAYER_OF.get(n) != layer:
        raise Blocked(f"The game says HuBot's next tile is the {SAY[layer]} one of {slot}, but the camera sees {n} "
                      f"tile{'' if n == 1 else 's'} there. Check the wall")
    return slot, layer


def choose(m, hint=None, used=()):
    """dict(slot, layer, from_spot, text) of HuBot's next turn. Blocked when a person has to act first. hint: the tile
    the recorded game expects, None for a practice turn, which takes the first one it sees. used: the cells the
    recorded game already has a discard on."""
    heights, reasons = wall_now(m)
    seen = pictures(m)
    stands = lies_there(m, seen, web_turn.standing_xy, np.array(web_turn.FLIP_MM) + web_turn.STAND_OFF_MM,
                        web_turn.STAND_NEAR_MM)
    if stands:
        raise Blocked(f"A flipped {stands} still stands behind HuBot's hand. Finish that turn by hand first: discard it, or "
                      "swap it with a hand tile")
    cell = web_turn.PUSH_CELL
    there = lies_there(m, seen, web_turn.lying_xy, DISCARD_CELLS[cell], float(2 * CELL_HALF[1]))
    if there and web_turn.KEEP_ON_PUSH_CELL:
        taken = set(used) | set(web_turn.load(m).get("river", []))
        free = [k for k in web_turn.KEEP_CELLS if k not in taken and not lies_there(
            m, seen, web_turn.lying_xy, web_turn.cell_xy(k), float(2 * CELL_HALF[1]))]
        raise Blocked(f"Please take the {there} off {cell} by hand and put it face up "
                      + (f"on {free[0]}" if free else "off the table") + f". HuBot's next tile is flipped right there"
                      + (". If the game asks where it went, answer in Follow the game" if used else ""))
    if there:
        full = all(k in web_turn.load(m).get("river", []) for k in web_turn.RIVER)
        raise Blocked(f"Take the {there} off {cell} first. The next tile is flipped right there"
                      + (f". The arm could not move it on: it already used {' and '.join(web_turn.RIVER)}. When you clear those "
                         "cells too, press \"New hand: the river is empty\" in the Full turn tab" if full else ""))
    for spot, slot, arm in ((web_turn.FLIP_MM, "W40", "left"), (web_turn.SHARED_MM, "W01", "right")):
        if web_turn.find_back(m, spot) is not None:       # an earlier turn stopped after the draw
            return dict(slot=slot, layer="upper", from_spot=True, arm=arm,
                        text="Flip the tile that already lies behind HuBot's hand, with the left arm")
    slot, layer = next_tile(heights, reasons, hint) if hint else first_tile(heights, reasons)
    arm = "right" if int(slot[1:]) <= 20 else "left"
    why = reachable(m, slot, layer, arm)
    if why is None and arm == "right":
        off = model_off(m, arm)
        if off is not None and off > MODEL_OFF_MM:
            why = (f"the right arm is not sent: its wrist camera had to correct it by {off:.0f} mm in its last runs, so its "
                   "arm model is off and its carry and clearance checks can not be trusted. Recalibrate the right arm")
    if why:
        raise Blocked(f"HuBot needs the {SAY[layer]} tile of {slot}, but {why[0].lower() + why[1:]}. Please "
                      + HAND_OVER.format(side=SAY[layer], slot=slot))
    return dict(slot=slot, layer=layer, from_spot=False, arm=arm,
                text=f"Take the {SAY[layer]} tile of {slot} with the {arm} arm")


def busy(m):
    if m.turn is not None and m.turn.active:
        raise Blocked("HuBot is still playing its turn")
    with m.lock:
        if m.job is not None and (not m.job.finished or m.job.torque_on):
            raise Blocked("An arm is still moving")


def choice(m):
    """The next action: recorded hand first, else practice."""
    game = recorded(m)
    if game is None:
        done = ended(m)
        if done and done["won"]:
            return hu_reveal(m, done)
        if done:
            raise Blocked(done["text"])
        return dict(choose(m), mode="practice")
    if game["kind"] == "claim":
        pushes, rest, hand, arms = claim_slots(m, game)
        two = len(set(arms.values())) > 1
        names = " and ".join(f"{f} from {k}" + (f" ({arms[k]})" if two else "") for k, f in pushes)
        who = "both arms push" if two else f"the {next(iter(arms.values()))} arm pushes"
        game.update(slot=pushes[0][0], layer="", from_spot=False, arm="both" if two else next(iter(arms.values())),
                    pushes=pushes, rest=rest, hand_map=hand, arms=arms,
                    then=claim_words(game, [f for _, f in pushes], rest),
                    text=f"HuBot's {game['name']} of {game['face']}: {who} {names} over, face up. Then a person puts "
                         f"them with {game['face']} on the meld cells")
    if game["kind"] == "discard":
        slot, hand = discard_slot(m, game)
        game.update(slot=slot, layer=game["cell"] or "", from_spot=False, arm="left", hand_map=hand,
                    text=f"Discard {game['face']}: the left arm pushes it over from {slot}, face up, as in the hu")
    if game["kind"] == "draw":
        game.update(choose(m, game["hint"], game.get("used", ())))
        hand = Counter(web_turn.hand_now(m, game["want"]).values())
        if hand != game["hand"]:
            away, extra = list((game["hand"] - hand).elements()), list((hand - game["hand"]).elements())
            raise Blocked("HuBot's hand differs from the recorded game: the camera misses " + " ".join(away)
                          + " and reads " + " ".join(extra) + " instead. Straighten the tiles")
    return game


def shown(c):
    """What the page gets and sends back."""
    return {k: c[k] for k in ("mode", "kind", "sequence", "slot", "layer", "from_spot", "arm", "text") if k in c}


def hu_ready(m):
    """What the Hu reveal tab's button would refuse before its press. Its start checks everything again."""
    if not getattr(m, "two_arm", False) or getattr(m, "co", None) is None:
        raise ValueError("Hu with both arms needs the dashboard started with --two-arm-coordinator")
    h = getattr(m, "hu", None) or {}
    if h.get("state") != "ready":
        raise ValueError("The hu plan is not ready yet: " + (h.get("error") or "it is being worked out. Look again in a minute"))


def plan(m):
    """For the page: what is next, and whether an arm may start it now. Nothing moves."""
    out = dict(mode="practice", ready=False, text="", why="")
    try:
        out["mode"] = "game" if game_of(m) else "practice"
        busy(m)
        c = choice(m)
        out.update(shown(c))
        if c.get("kind") in ("move", "discard", "claim"):
            m._free_arm("left")
            if c.get("kind") == "claim" and "right" in c["arms"].values():
                m._free_arm("right")
        elif c.get("kind") == "hu":
            hu_ready(m)
        else:
            web_turn.plan_turn(m, *(c[k] for k in KEYS), c.get("want", 16))
    except Blocked as exc:
        return dict(out, text=exc.title, why=str(exc))
    except ValueError as exc:             # HuBot's action is known, but the arm may not do it now
        return dict(out, why=str(exc))
    except Exception as exc:              # noqa: BLE001  a look must say why, never break the page's request
        return dict(out, why=f"Could not look at the table: {type(exc).__name__}: {exc}")
    return dict(out, ready=True)


def fresh_river(m):
    """Before HuBot's first discard of a recorded hand its river is empty. A record left from an earlier hand is dropped
    here: 2026-12-19 21:06 DH07 and DH14 from the 17:25 hand stopped the first push of the new hand (DH14 lies 11 mm
    from where H08's push lays its tile, and the overhead camera can not see DH09 to DH16 to correct it)."""
    g = game_of(m)
    if g is None or g[0] is None:
        return
    state = g[2]
    if state["discards"][state["robot_seat"]] or state["melds"][state["robot_seat"]]:
        return
    rec = web_turn.load(m)
    if rec.get("river"):
        rec["river"] = []
        web_turn.save(m, rec)


def start(m, body):
    """Start the action the operator just saw and let count down. Refused when the table or the game says something else
    by now."""
    busy(m)
    c = choice(m)
    if any(c.get(k) != body.get(k) for k in (*KEYS, "kind", "sequence")):
        raise ValueError(f"The table changed. The next action is now: {c['text']}. Press again")
    if body["ack"] is not True or type(body["ask"]) is not bool:
        raise ValueError("Expected ask and acknowledged")
    if c.get("kind") == "hu":             # the page folded held arms and counted down, as for the Hu reveal tab's button
        hu_ready(m)
        out = m._hu_both_start(dict(action="hu_both_start", mode="hu-both", ack=True, direct=True))
        REVEALS[c["key"]] = m.job
        return out
    if c["mode"] == "game":
        fresh_river(m)
    game = robot_turn.Game(m.server.advisor.flow, c["kind"] if c["kind"] in ("move", "discard", "claim") else "turn",
                           c["sequence"], c.get("event")) if c["mode"] == "game" else None
    if c.get("kind") == "claim":
        out = web_turn.start_claim_show(m, c["face"], c["pushes"], c["hand_map"], then=c["then"], ask=body["ask"], game=game,
                                        dst=(c["cells"] or [None])[0], arms=c["arms"])
    elif c.get("kind") == "discard":
        out = web_turn.start_claim_discard(m, c["face"], c["slot"], c["hand_map"], cell=c["cell"], ask=body["ask"], game=game)
    elif c.get("kind") == "move":
        out = web_turn.start_move_on(m, c["face"], c["used"], ask=body["ask"], game=game, src=c["slot"], at_mm=c.get("at_mm"))
    else:
        out = web_turn.command(m, dict({k: body[k] for k in KEYS}, action="turn_start", ask=body["ask"], balls=body["balls"],
                                       ack=body["ack"]), game=game)
    if body["ask"]:                       # the press and its countdown named this first motion, so they are its go
        t, end = m.turn, time.monotonic() + FIRST_GO_S
        while t.active and time.monotonic() < end:
            need = t.need
            if need is not None:
                if need["kind"] == "go" and not t.cycle.log:
                    try:
                        t.answer(dict(id=need["id"], say="go"))
                    except ValueError:
                        pass              # answered on the page a moment before
                break
            time.sleep(0.02)
    return out


def log(row):
    """Keep one press. Never in the way of the press itself."""
    try:
        LOG.parent.mkdir(parents=True, exist_ok=True)
        with LOG.open("a") as f:
            f.write(json.dumps(dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), **row), default=str) + "\n")
    except OSError:
        pass


def command(m, body):
    action = body["action"]
    if action == "next_note":
        if set(body) != {"action", "what", "text"} or body["what"] not in NOTES or not isinstance(body["text"], str):
            raise ValueError("Expected what and text")
        log(dict(action=action, what=body["what"], text=body["text"][:200]))
        return {}
    try:
        if action == "next_plan":
            if set(body) != {"action"}:
                raise ValueError("Expected only an action")
            out = dict(next=plan(m))
            log(dict(action=action, **{k: out["next"].get(k) for k in ("mode", "kind", "sequence", "slot", "layer", "ready",
                                                                      "text", "why")}))
            return out
        if set(body) - {"kind", "sequence"} != {"action", *KEYS, "ask", "balls", "ack"}:
            raise ValueError("Expected the action that was shown, ask, balls and ack")
        out = start(m, body)
    except Exception as exc:
        log(dict(action=action, refused=f"{type(exc).__name__}: {exc}"))
        raise
    log(dict(action=action, started=True, **{k: body.get(k) for k in ("kind", "sequence", *KEYS, "ask")}))
    return out
