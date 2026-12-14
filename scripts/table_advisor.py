"""Local, observation-only Mahjong advice. Never opens a robot connection."""

import threading
import time
from collections import Counter
from math import dist

import cv2
import numpy as np

from scripts.commission_table import Survey, digest
from scripts.connected_wall import stacks
from scripts.discard_layout import positions
from scripts.flower_row import flowers, table_rows
from scripts.physical_session import read_json
from scripts.public_discard import check_row, slot_items
from scripts.turn_evidence import publish
from xlerobot_mahjong.commissioning import replay
from xlerobot_mahjong.engine_player import ENGINE_FACES

SEATS = ("HuBot", "Right", "Far", "Left")
CLAIMS = {
    "PON": "PONG_CONFIRMED",
    "KONG": "KONG_CONFIRMED",
    **{f"CHI_{s}": "CHI_CONFIRMED" for s in ("LOW", "MID", "HIGH")},
}


def marks_for(layout):
    return [
        (k, y - 275, 275 - x) for k, x, y, _, _ in (*positions(), *table_rows(layout))
    ]


MARKS = marks_for("connected")


def wall_samples(pose):
    """Sample central patches at each possible face height. No face identities."""
    xyz = [
        (y - 275 + dx, 275 - x + dy, z)
        for _, x, y, *_ in stacks()
        for z in (14, 28)
        for dx in (-5, 0, 5)
        for dy in (-5, 0, 5)
    ]
    return np.rint(pose.project(xyz)).astype(int).reshape(40, 2, 9, 2)


def wall_evidence(image, samples):
    """Green support only. Missing evidence does not establish empty space."""
    if image is None or image.shape != (720, 1280, 3):
        raise ValueError("Cannot inspect wall without original RGB")
    x, y = samples[..., 0], samples[..., 1]
    visible = (x >= 0) & (x < 1280) & (y >= 0) & (y < 720)
    b, g, r = image[y.clip(0, 719), x.clip(0, 1279)].astype(int).transpose(3, 0, 1, 2)
    green = visible & (g > 40) & (g - np.maximum(b, r) > 7)
    return green.sum(axis=2) >= 8


def draw_hint(records, phase):
    """Count reviewed draw events using the fixed W01 break and W40 reserve."""
    if not records or phase not in ("awaiting_draw", "awaiting_replacement_draw"):
        return None
    if records[-1]["drawable"] <= 0:
        return None
    head = 0
    tail = 64 - records[0]["drawable"]
    for before, after in zip(records, records[1:]):
        event = after["event"]["event_type"]
        if event == "DRAW_CONFIRMED":
            head += 1
        elif event == "REPLACEMENT_DRAW_CONFIRMED":
            tail += 1
        elif event == "FLOWER_CONFIRMED":
            if before["event"]["event_type"] in ("FLOWER_CONFIRMED", "KONG_CONFIRMED"):
                tail += 1
            else:
                head += 1
    if head + tail >= 80 or head < 0 or tail < 0:
        return None
    stack, used = (
        (1 + head // 2, head) if phase == "awaiting_draw" else (40 - tail // 2, tail)
    )
    return f"W{stack:02} " + ("lower" if used % 2 else "upper")


def public_ownership(items, confirmed):
    return [
        dict(
            slot=slot,
            tile=box["tile"],
            seat=confirmed.get(slot, {}).get("seat")
            if slot[1] == "X"
            else "HRFL".index(slot[1]),
            confirmed=slot in confirmed and confirmed[slot]["tile"] == box["tile"],
        )
        for slot, box in sorted(items.items())
    ]


def stable(scans, layout="connected"):
    """Require three independent observations with consistent occupied slots."""
    if len(scans) != 3:
        raise ValueError("Waiting for three detector results")
    marks = marks_for(layout)
    uncertain = sorted(
        {
            row["slot"]
            for scan in scans
            for row in scan.get("paper_checks", [])
            if row["kind"] == "uncertain"
        }
    )
    if uncertain:
        raise ValueError("Paper or tile uncertain at " + ", ".join(uncertain))
    first = None
    for scan in scans:
        rack = scan["rack"]
        if any(t in ENGINE_FACES[34:] for t in rack):
            raise ValueError(
                "Expose the flower face up in the next FL space. Complete opening replacements before starting."
            )
        if flowers(scan, layout) != flowers(scans[0], layout):
            raise ValueError("Flower row changed. Wait for three clear views")
        if len(rack) != 17 or any(
            t is not None and t not in ENGINE_FACES[:34] for t in rack
        ):
            raise ValueError("Unknown rack identity")
        items = slot_items(scan["boxes"], None)
        for b in scan["boxes"]:
            if b["slots"] and (
                len(b["slots"]) != 1 or rack[b["slots"][0] - 1] != b["tile"]
            ):
                raise ValueError("Ambiguous rack box")
            xy = b.get("flat_xy_mm")
            if xy and 8 < min(dist(xy, (x, y)) for _, x, y in marks) <= 12:
                raise ValueError("Tile near a table mark needs alignment")
        if first is None:
            first = items
        if (
            rack != scans[0]["rack"]
            or first.keys() != items.keys()
            or any(
                b["tile"] != items[k]["tile"]
                or dist(b["flat_xy_mm"], items[k]["flat_xy_mm"]) > 6
                for k, b in first.items()
            )
        ):
            raise ValueError("Rack or discards changed. Wait for three clear views")
    return [t for t in rack if t], items


def active(records, state):
    refs = {e["event_id"] for pile in state["discards"] for e in pile}
    result = {}
    for rec in records:
        e = rec.get("event", {})
        if e.get("event_id") in refs:
            target = rec.get("target", {})
            if not target.get("slot") or target["slot"] in result:
                raise ValueError(
                    "Missing or duplicate discard location. Reconcile history"
                )
            result[target["slot"]] = dict(
                target, seat=e["seat"], tile=e["tile_type"], id=e["event_id"]
            )
    if len(result) != len(refs):
        raise ValueError("Missing public history")
    return result


def evaluate(
    records, state, scans, dealer=3, drawable=64, claim=None, layout="connected"
):
    rack, items = stable(scans, layout)
    row = flowers(scans[-1], layout)
    prior = list((state or {}).get("robot_flowers", ()))
    if len(row) >= 7:
        raise ValueError("Review special flower win or robbery before continuing")
    key = scans[-1]["bundle"]
    if records and int(key) <= int(records[-1]["observation"]):
        raise ValueError("Choose a later observation for the next phase")
    n = (state["sequence"] if state else 0) + 1
    seat = state["current_seat"] if state else dealer
    phase = state["phase"] if state else "setup"
    new_flower = state and row != prior
    if new_flower and (
        seat != 0
        or phase not in ("awaiting_draw", "awaiting_replacement_draw")
        or row[:-1] != prior
        or len(row) != len(prior) + 1
    ):
        raise ValueError("Check previous flowers and current draw")
    old = active(records, state) if state else {}
    hand = Counter(state["robot_hand"]) if state else Counter()
    now = Counter(rack)
    for k in old.keys() & items.keys():
        if (
            old[k]["tile"] != items[k]["tile"]
            or dist(old[k]["flat_xy_mm"], items[k]["flat_xy_mm"]) > 6
        ):
            raise ValueError("A prior discard changed. Check the table")
    if state:
        drawable = records[-1]["drawable"]
    options = {}

    def add(label, event_type, actor=seat, **fields):
        if event_type == "HAND_STARTED" and claim and drawable > 64 - len(row):
            raise ValueError(
                "Subtract every opening replacement from the initial 64 draws"
            )
        if event_type == "KONG_CONFIRMED" and drawable < 2:
            raise ValueError("Need room for the Kong reserve and replacement")
        options[label] = dict(
            layout=layout,
            observation=key,
            confirmed_by="local operator",
            rack=rack,
            drawable=drawable - int(event_type == "KONG_CONFIRMED"),
            evidence_frames=[s["bundle"] for s in scans],
            event=dict(
                event_type=event_type,
                seat=actor,
                event_id=f"table-{n}",
                sequence=n,
                **fields,
            ),
        )
        if "paper_reference" in scans[-1]:
            options[label].update(
                paper_reference=scans[-1]["paper_reference"],
                paper_registration=scans[-1]["paper_registration"],
                paper_checks=[scan["paper_checks"] for scan in scans],
            )

    latest = target = None
    decision = (state or {}).get("decision")
    if phase == "setup":
        if items or len(rack) != 16:
            raise ValueError(
                "Start with 16 visible regular hand tiles and empty discard rows"
            )
        add(
            "Start hand",
            "HAND_STARTED",
            robot_seat=0,
            robot_hand=rack,
            opening_flowers=row,
        )
    elif phase in ("awaiting_draw", "awaiting_replacement_draw"):
        if items.keys() != old.keys() or drawable <= 0:
            raise ValueError("Check prior discards and remaining draws")
        if new_flower:
            if now != hand:
                raise ValueError(
                    "Expose only the new flower before drawing a replacement"
                )
            drawable -= 1
            add("Confirm flower", "FLOWER_CONFIRMED", tile_type=row[-1])
        elif seat == 0 and now == hand and phase == "awaiting_replacement_draw":
            pass
        else:
            extra = list((now - hand).elements())
            if (seat and now != hand) or (
                seat == 0 and (len(extra) != 1 or hand - now)
            ):
                raise ValueError("Confirm the expected rack before the draw")
            drawable -= 1
            add(
                "Confirm draw",
                "DRAW_CONFIRMED"
                if phase == "awaiting_draw"
                else "REPLACEMENT_DRAW_CONFIRMED",
                tile_type=None if seat else extra[0],
            )
    elif phase == "awaiting_discard":
        if (
            not seat
            and items.keys() == old.keys()
            and hand == now
            and decision
            and decision["action"] == "DISCARD"
        ):
            tile = decision["tile"]
            slot = max(i for i, t in enumerate(scans[-1]["rack"], 1) if t == tile)
            box = next(b for b in scans[-1]["boxes"] if b["slots"] == [slot])
            target = dict(
                box,
                slot=f"H{slot:02}",
                arm="Left",
                role="rack discard",
                id=f"rack-{n}-{slot}",
            )
        elif (
            not seat
            and decision
            and decision["action"] == "HU"
            and now == hand
            and items.keys() == old.keys()
        ):
            add(
                "Confirm self draw Hu",
                "HU_CONFIRMED",
                source_event_id=state["last_draw"]["event_id"],
            )
        elif seat and items.keys() == old.keys() and now == hand:
            pass
        else:
            slot = check_row(old, items, seat)
            latest = dict(items[slot], seat=seat, id=f"table-{n}")
            add("Confirm discard", "DISCARD_CONFIRMED", tile_type=latest["tile"])
            rec = options["Confirm discard"]
            rec["target"] = latest
            preview = replay([*records, rec])
            decision = preview["decision"]
            if decision:
                decision["source"] = "pending visual confirmation"
    elif phase == "awaiting_response":
        source = state["last_discard"]["event_id"]
        offered = next(b for b in old.values() if b["id"] == source)
        slot = offered["slot"]
        action = (decision or {}).get("action")
        if items.keys() == old.keys() and now == hand:
            latest = dict(items[slot], seat=seat, id=source)
            add("All players passed", "NO_CLAIM_CONFIRMED", source_event_id=source)
            if action in CLAIMS:
                x, y = latest["flat_xy_mm"]
                target = dict(
                    latest, arm="Left" if y >= 0 else "Right", role="claim proposal"
                )
            if action == "HU":
                add("Confirm HuBot win", "HU_CONFIRMED", 0, source_event_id=source)
        elif items.keys() == old.keys() - {slot} and now == hand:
            if not claim:
                return dict(
                    phase=phase,
                    seat=seat,
                    decision=None,
                    latest=None,
                    target=None,
                    history=list(old.values()),
                    options={},
                    observed=rack,
                    review_claim=True,
                )
            if claim.get("action") != "Confirm opponent meld":
                raise ValueError("Unverified claim")
            actor = claim["claimant"]
            tiles = claim["tiles"].split()
            if (
                type(actor) is not int
                or actor not in (1, 2, 3)
                or actor == seat
                or drawable <= 3
            ):
                raise ValueError("Check eligible claimant and remaining wall")
            from xlerobot_mahjong.game_state import classify_claim

            kind = classify_claim(offered["tile"], tuple(tiles))
            if kind is None or (
                kind.value == "KONG_CONFIRMED" and actor == (seat + 1) % 4
            ):
                raise ValueError("Invalid exposed tiles for this discard")
            add(
                "Confirm opponent meld",
                kind.value,
                actor,
                source_event_id=source,
                meld_tiles=tiles,
            )
        elif items.keys() == old.keys() - {slot} and action in CLAIMS:
            add(
                "Verify HuBot meld",
                CLAIMS[action],
                0,
                source_event_id=source,
                meld_tiles=decision["selected_meld"],
            )
        else:
            raise ValueError(
                "Claim unresolved. Check the exact offered tile, rack and prior discards"
            )
    else:
        raise ValueError("Hand complete")
    for rec in options.values():
        replay([*records, rec])
    tail = None
    if (
        phase == "awaiting_replacement_draw"
        and not new_flower
        and now == hand
        and not seat
    ):
        tail = draw_hint(records, phase)
    return dict(
        replacement_hint=tail,
        phase=phase,
        seat=seat,
        decision=decision,
        latest=latest,
        target=target,
        history=list(old.values()),
        options=options,
        observed=rack,
        flowers=row,
        pending_flower=bool(new_flower),
    )


class Advisor:
    def __init__(
        self, path, live, layout="connected", empty_grid=None, registration=None
    ):
        self.layout = layout
        marks = marks_for(layout)
        self.path = path
        self.live = live
        self.lock = threading.Lock()
        self.session = read_json(path / "session.json")
        self.pose = Survey(path / "pose.json")
        if (
            self.session["source"] != "live"
            or self.session["calibration"] != self.pose.version
        ):
            raise ValueError("Require a physical session and matching pose")
        self.marks = [
            dict(slot=k, uv=uv)
            for (k, _, _), uv in zip(
                marks, self.pose.project([[x, y, 14] for _, x, y in marks]).tolist()
            )
        ]
        self.hashes = {}
        self.samples = wall_samples(self.pose)
        self.wall_cache = {}
        self.paper = None
        if empty_grid is not None:
            if not registration:
                raise ValueError("Grid review requires calibrated depth registration")
            from scripts.printed_grid import PrintedGrid

            self.paper = PrintedGrid(path, empty_grid, registration, marks)

    def scans(self, key):
        folder = self.path / "detections"
        ids = sorted(
            (
                p.stem
                for p in folder.glob("*.json")
                if p.stem.isdecimal() and int(p.stem) <= int(key)
            ),
            key=int,
        )[-3:]
        if not ids or ids[-1] != key:
            raise ValueError("Waiting for queued YOLO results")
        rows = []
        for k in ids:
            scan = read_json(folder / (k + ".json"))
            frame = self.path / "frames" / k
            meta = read_json(frame / "bundle.json")
            if (
                not meta
                or any(
                    scan.get(f) != meta.get(f)
                    for f in (
                        "source",
                        "bundle",
                        "session",
                        "calibration",
                        "rgb_sha256",
                        "saved_ns",
                        "arrival_monotonic_ns",
                    )
                )
                or meta["source"] != "live"
                or meta["session"] != self.session["id"]
                or meta["calibration"] != self.pose.version
                or meta["bundle"] != k
                or meta["arrival_monotonic_ns"]["rgb"] != int(k)
            ):
                raise ValueError("Mismatched observation or camera pose")
            file = frame / "rgb.png"
            stat = file.stat()
            sig = (stat.st_mtime_ns, stat.st_size, meta["rgb_sha256"])
            if self.hashes.get(k) != sig:
                if digest(file) != meta["rgb_sha256"]:
                    raise ValueError("RGB evidence changed")
                self.hashes[k] = sig
            if rows and (
                int(k) - int(rows[-1]["bundle"]) > 1_000_000_000
                or scan["weights"] != rows[-1]["weights"]
            ):
                raise ValueError("Need consecutive observations from one detector")
            rows.append(self.paper.review(scan, meta) if self.paper else scan)
        if self.live and (
            not 0 <= time.monotonic_ns() - int(key) <= 2_000_000_000
            or (self.path / "finished.json").exists()
        ):
            raise ValueError("Live evidence expired. Use session review")
        return rows

    def describe(self, key):
        """Render public observations even if the next turn cannot be confirmed."""
        context = dict(
            marks=self.marks,
            bundle=key,
            layout=self.layout,
            wall=["unknown"] * 40,
            ownership=[],
            draw_hint=None,
        )
        try:
            context.update(self.inspect(key, context=context))
        except (ValueError, KeyError, OSError, TypeError) as exc:
            context["blocked"] = str(exc)
        return context

    def inspect(self, key, selection=None, *, context=None):
        with self.lock:
            turn = read_json(self.path / "turn.json", {})
            records = turn.get("records", [])
            if any(r.get("layout", "connected") != self.layout for r in records):
                raise ValueError("Reopen with the layout used for this hand")
            state = turn.get("state")
            if turn and (
                turn["session"] != self.session["id"]
                or turn["calibration"] != self.pose.version
                or turn["coordinator"]["owner"]
                or any("event" not in r for r in records)
            ):
                raise ValueError("Use a separate session without robot tasks")
            if not key:
                raise ValueError("Waiting for queued YOLO results")
            scans = self.scans(key)
            if self.paper and context is not None:
                context["paper_rejected"] = sum(
                    x["kind"] == "paper" for x in scans[-1]["paper_checks"]
                )
                context["paper_uncertain"] = sum(
                    x["kind"] == "uncertain" for s in scans for x in s["paper_checks"]
                )
                context["paper_reference"] = self.paper.reference_sha
            if self.live:
                latest = read_json(self.path / "latest_detection.json", {}).get(
                    "bundle"
                )
                if latest != key:
                    if not selection or not latest or int(latest) < int(key):
                        raise ValueError("Waiting for the latest scan")
                    # Reject a late click if the visible board changed during review.
                    newer = self.scans(latest)
                    stable([scans[-1], newer[-2], newer[-1]], self.layout)
                    stable(newer, self.layout)
            if context is not None and len(scans) == 3:
                projections = {}
                for scan in scans:
                    stamp = scan["bundle"]
                    cache_key = stamp, scan["rgb_sha256"]
                    evidence = self.wall_cache.get(cache_key)
                    if evidence is None:
                        rgb = self.path / "frames" / stamp / "rgb.png"
                        evidence = wall_evidence(cv2.imread(str(rgb)), self.samples)
                    projections[cache_key] = evidence
                self.wall_cache = projections
                positive = np.logical_and.reduce(list(projections.values())).any(axis=1)
                context["wall"] = [
                    "green" if green else "unknown" for green in positive
                ]
                visible, items = stable(scans, self.layout)
                prior = active(records, state) if state else {}
                context.update(
                    ownership=public_ownership(items, prior),
                    observed=visible,
                    history=list(prior.values()),
                )
                if (
                    state
                    and Counter(visible) == Counter(state["robot_hand"])
                    and items.keys() == prior.keys()
                    and flowers(scans[-1], self.layout)
                    == list(state.get("robot_flowers", ()))
                ):
                    context["draw_hint"] = draw_hint(records, state["phase"])
            if selection:
                if (
                    selection.get("sequence") != len(records)
                    or selection.get("reviewed") is not True
                ):
                    raise ValueError("Review the current observation and phase")
                if (
                    type(selection.get("dealer")) is not int
                    or selection["dealer"] not in range(4)
                    or type(selection.get("drawable")) is not int
                    or not 1 <= selection["drawable"] <= 64
                ):
                    raise ValueError("Check dealer and public draw count")
                view = evaluate(
                    records,
                    state,
                    scans,
                    selection["dealer"],
                    selection["drawable"],
                    selection,
                    self.layout,
                )
                rec = view["options"].get(selection["action"])
                if not rec:
                    raise ValueError("Unavailable confirmation")
                if self.live and time.monotonic_ns() - int(key) > 2_000_000_000:
                    raise ValueError("Live evidence expired")
                publish(self.path, [*records, rec], paper=self.paper)
                return {"saved": rec["event"]["event_id"]}
            view = evaluate(records, state, scans, layout=self.layout)
            view["actions"] = list(view.pop("options"))
            if view.get("review_claim"):
                view["actions"] = ["Confirm opponent meld"]
            return dict(
                **view,
                sequence=len(records),
                bundle=key,
                mode="live" if self.live else "review",
                marks=self.marks,
                layout=self.layout,
            )
