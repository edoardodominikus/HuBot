"""Local, observation-only Mahjong advice. Never opens a robot connection."""

import threading
import time
from collections import Counter
from math import dist

import cv2
import numpy as np

from scripts.commission_table import Survey, digest
from scripts.connected_wall import stacks
from scripts.discard_layout import DISCARD_SEATS, SEATS, positions
from scripts.flower_row import flowers, table_rows
from scripts.physical_session import read_json
from scripts.public_discard import check_row, slot_items
from scripts.turn_evidence import publish
from xlerobot_mahjong.claim_review import bind, window
from xlerobot_mahjong.commissioning import replay
from xlerobot_mahjong.engine_player import ENGINE_FACES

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


def wall_position(records):
    """(tiles taken from the W01 end, tiles taken from the W40 end) after the confirmed events."""
    head = 0
    tail = 64 - records[0]["drawable"]
    for before, after in zip(records, records[1:]):
        tail += after.get("wall_late", 0)   # an earlier player's replacement, noticed only now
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
        elif event == "REPLACEMENT_TAKEN_CONFIRMED":
            tail += 1
    return head, tail


def wall_tile(used, end):
    """(slot, layer) of the tile that leaves next when `used` tiles are gone from the head or tail."""
    stack = 1 + used // 2 if end == "head" else 40 - used // 2
    return f"W{stack:02}", "lower" if used % 2 else "upper"


def draw_hint(records, phase):
    """Count reviewed draw events using the fixed W01 break and W40 reserve."""
    if not records or phase not in ("awaiting_draw", "awaiting_replacement_draw"):
        return None
    if records[-1]["drawable"] <= 0:
        return None
    head, tail = wall_position(records)
    if head + tail >= 80 or head < 0 or tail < 0:
        return None
    return " ".join(
        wall_tile(head, "head") if phase == "awaiting_draw" else wall_tile(tail, "tail")
    )


def public_ownership(items, confirmed):
    return [
        dict(
            slot=slot,
            tile=box["tile"],
            seat=confirmed.get(slot, {}).get("seat")
            if DISCARD_SEATS[slot] is None
            else DISCARD_SEATS[slot],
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
        items = slot_items(scan["boxes"])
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


def active(records, state, moves=None):
    """{cell: tile} of the confirmed discards. moves: HuBot's settled discards that were put on another cell since
    (turn_flow), {event id: dict(slot, flat_xy_mm)}. slot None: taken off the table, still public but without a cell."""
    refs = {e["event_id"]: e["tile_type"] for pile in state["discards"] for e in pile}
    result = {}
    for rec in records:
        e = rec.get("event", {})
        if e.get("event_id") in refs:
            target = rec.get("target", {})
            to = (moves or {}).get(e["event_id"])
            if to and to["slot"] is None:
                del refs[e["event_id"]]
                continue
            if to:
                target = dict(target, slot=to["slot"], flat_xy_mm=to["flat_xy_mm"])
            if not target.get("slot") or target["slot"] in result:
                raise ValueError(
                    "Missing or duplicate discard location. Reconcile history"
                )
            result[target["slot"]] = dict(
                target, seat=e["seat"], tile=refs[e["event_id"]], id=e["event_id"]
            )
    if len(result) != len(refs):
        raise ValueError("Missing public history")
    return result


def evaluate(
    records, state, scans, dealer=3, drawable=64, claim=None, layout="connected", moves=None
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
    old = active(records, state, moves) if state else {}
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
            owner = DISCARD_SEATS[slot]
            actor = seat if owner is None else owner
            latest = dict(
                items[slot],
                seat=actor,
                id=f"table-{n}",
                attribution="manual overflow" if owner is None else "assigned row",
            )
            add("Confirm discard", "DISCARD_CONFIRMED", actor, tile_type=latest["tile"])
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
            if claim and claim.get("action") == "Confirm opponent Hu":
                actor = claim.get("claimant")
                if type(actor) is not int or actor not in (1, 2, 3) or actor == seat:
                    raise ValueError("Invalid opponent Hu declaration")
                add(
                    "Confirm opponent Hu", "HU_CONFIRMED", actor, source_event_id=source
                )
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
        self,
        path,
        live,
        layout="connected",
        empty_grid=None,
        registration=None,
        *,
        auto_discards=False,
        auto_turns=False,
    ):
        self.layout = layout
        marks = marks_for(layout)
        self.path = path
        self.live = live
        if (auto_discards or auto_turns) and (not live or empty_grid is None):
            raise ValueError(
                "Automatic discard review requires live capture and a paper reference"
            )
        self.auto_discards = auto_discards
        self.auto_status = (
            "Waiting for a human discard" if auto_discards else "Manual confirmation"
        )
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
        self.reviewed = {}
        self.samples = wall_samples(self.pose)
        self.wall_cache = {}
        self.paper = None
        if empty_grid is not None:
            if not registration:
                raise ValueError("Grid review requires calibrated depth registration")
            from scripts.printed_grid import PrintedGrid

            self.paper = PrintedGrid(path, empty_grid, registration, marks)
        self.flow = None
        if auto_turns:
            from scripts.turn_flow import TurnFlow

            self.flow = TurnFlow(self, {k: (x, y) for k, x, y in marks if k in DISCARD_SEATS})
            self.auto_status = "Following the game"

    def scan(self, k):
        """One verified detector result, with the printed paper removed. Kept until one of its files changes."""
        result = self.path / "detections" / (k + ".json")
        frame = self.path / "frames" / k
        files = [result, frame / "bundle.json", frame / "rgb.png"]
        if self.paper:
            files.append(frame / "depth.png")
        sig = [(s.st_mtime_ns, s.st_size) for s in (f.stat() if f.exists() else None for f in files) if s]
        known = self.reviewed.get(k)
        if known and known[0] == sig and len(sig) == len(files):
            return known[1]
        scan = read_json(result)
        meta = read_json(frame / "bundle.json")
        if (
            not meta
            or not scan
            or any(
                scan.get(f) != meta.get(f)
                for f in (
                    "source",
                    "bundle",
                    "session",
                    "calibration",
                    "rgb_sha256",
                    "saved_ns",
                    "twin_version",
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
        if digest(frame / "rgb.png") != meta["rgb_sha256"]:
            raise ValueError("RGB evidence changed")
        if self.paper:
            scan = dict(self.paper.review(scan, meta), raw_boxes=scan["boxes"])
        self.reviewed[k] = sig, scan
        while len(self.reviewed) > 24:
            self.reviewed.pop(next(iter(self.reviewed)))
        return scan

    def scans(self, key, *, history=False):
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
            scan = self.scan(k)
            if rows and (
                int(k) - int(rows[-1]["bundle"]) > 1_000_000_000
                or scan["weights"] != rows[-1]["weights"]
            ):
                raise ValueError("Need consecutive observations from one detector")
            rows.append(scan)
        if (
            self.live
            and not history
            and (
                not 0 <= time.monotonic_ns() - int(key) <= 2_000_000_000
                or (self.path / "finished.json").exists()
            )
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
            discard_mode=self.auto_status,
            draw_hint=None,
        )
        try:
            context.update(self.inspect(key, context=context))
        except (ValueError, KeyError, OSError, TypeError) as exc:
            context["blocked"] = str(exc)
        if self.flow:
            context["flow"] = self.flow.view()
            # The lists on the page come from the confirmed game when the strict three scan check has no answer
            for k, v in self.flow.table().items():
                if not context.get(k):
                    context[k] = v
        return context

    def observe_discard(self, scene):
        """Called only by the local live consumer. HTTP requests cannot opt in."""
        if not self.auto_discards or not self.live or scene.get("mode") != "live":
            return
        event = scene.get("proposal") or {}
        if event.get("event") != "discard candidate":
            return
        if not event.get("compatible") or DISCARD_SEATS.get(event["slot"]) not in (
            1,
            2,
            3,
        ):
            self.auto_status = (
                "Review required for " + event["slot"] + ". Check the player and turn."
            )
            return
        try:
            saved = self.inspect(str(scene["stamp_ns"]), automatic=scene)
        except (ValueError, KeyError, TypeError, OSError, cv2.error) as exc:
            self.auto_status = f"Review {event['slot']} manually. {exc}"
            return
        self.auto_status = f"Recorded {SEATS[event['seat']]} {event['face']} at {event['slot']} · {saved['saved']}"
        return saved

    def checked_discard(self, scene, state, records, scans):
        """Reconcile the depth transition against independent printed grid and game checks."""
        from scripts.session_scan import CHECKPOINT
        from scripts.stack_height import MARKER_MOVED_PX

        event = scene["proposal"]
        slot = event["slot"]
        owner = DISCARD_SEATS.get(slot)
        if (
            not self.auto_discards
            or not self.live
            or not self.paper
            or scene["mode"] != "live"
            or scene["session"] != self.session["id"]
            or not scene["version"]
            or scene["version"] != self.session.get("twin_version")
            or scene["weights"] != CHECKPOINT
            or scene.get("review")
            or not state
            or state["phase"] != "awaiting_discard"
            or state["sequence"] != event["sequence"]
            or owner not in (1, 2, 3)
            or state["current_seat"] != owner
            or event["seat"] != owner
            or event["event"] != "discard candidate"
            or not event["compatible"]
        ):
            raise ValueError("Discard row, game or capture changed")
        if any(
            scene["marker"].get(k) is None
            or not 0 <= scene["marker"][k] <= MARKER_MOVED_PX
            for k in ("rms_px", "survey_rms_px")
        ):
            raise ValueError("Check overhead registration")
        before = self.scans(str(event["baseline"][-1]), history=True)
        if (
            len(before) != 3
            or len(scans) != 3
            or event["baseline"] != [int(s["bundle"]) for s in before]
            or event["support"] != [int(s["bundle"]) for s in scans]
            or event["baseline"][0] < int(records[-1]["observation"])
            or not 0 < event["support"][0] - event["baseline"][-1] <= 1_000_000_000
            or event["stamp_ns"] != event["support"][-1]
            or event["stamp_ns"] != scene["stamp_ns"]
            or any(
                s["weights"] != CHECKPOINT or s.get("twin_version") != scene["version"]
                for s in before + scans
            )
        ):
            raise ValueError(
                "Need matching clear observations before and after the discard"
            )
        # Both triples must independently agree with the same confirmed hand.
        baseline = evaluate(records, state, before, layout=self.layout)
        if baseline["latest"] is not None or baseline["options"]:
            raise ValueError("Baseline already contains a change")
        view = evaluate(records, state, scans, layout=self.layout)
        rec = view["options"].get("Confirm discard")
        if (
            not rec
            or rec["target"]["slot"] != slot
            or rec["event"]["tile_type"] != event["face"]
            or rec["event"]["seat"] != owner
            or any(
                [c["kind"] for c in scan["paper_checks"] if c["slot"] == slot]
                != ["raised"]
                for scan in scans
            )
        ):
            raise ValueError("Visible result and assigned row disagree")
        rec.update(
            confirmed_by="automatic assigned row",
            row_evidence=dict(
                event,
                version=scene["version"],
                weights=scene["weights"],
                marker_rms_px=scene["marker"]["survey_rms_px"],
            ),
        )
        return rec

    def inspect(self, key, selection=None, *, context=None, automatic=None):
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
            pending = window(state, records[-1]["drawable"]) if state else None
            if context is not None:
                context["claim_window"] = pending
            scans = self.scans(key)
            if self.paper and context is not None:
                context["paper_rejected"] = sum(
                    x["kind"] == "paper" for x in scans[-1]["paper_checks"]
                )
                context["paper_uncertain"] = sum(
                    x["kind"] == "uncertain" for s in scans for x in s["paper_checks"]
                )
                context["paper_reference"] = self.paper.reference_sha
            if self.live and automatic is None:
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
            if automatic is not None:
                rec = self.checked_discard(automatic, state, records, scans)
                newer = read_json(self.path / "latest_detection.json", {}).get("bundle")
                if newer != key:
                    if not newer or int(newer) < int(key):
                        raise ValueError("Observation changed")
                    recent = self.scans(newer)
                    stable([scans[-1], *recent[-2:]], self.layout)
                    stable(recent, self.layout)
                    if any(
                        s["weights"] != automatic["weights"]
                        or s.get("twin_version") != automatic["version"]
                        for s in recent
                    ):
                        raise ValueError("Detection settings changed during review")
                if (
                    not 0 <= time.monotonic_ns() - int(key) <= 2_000_000_000
                    or (self.path / "finished.json").exists()
                ):
                    raise ValueError("Live evidence expired")
                publish(self.path, [*records, rec], paper=self.paper)
                return {"saved": rec["event"]["event_id"]}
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
                prior = active(records, state, self.flow.moves if self.flow else None) if state else {}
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
                    self.flow.moves if self.flow else None,
                )
                rec = view["options"].get(selection["action"])
                if not rec:
                    raise ValueError("Unavailable confirmation")
                if pending:
                    bind(state, records[-1]["drawable"], selection, rec)
                if self.live and time.monotonic_ns() - int(key) > 2_000_000_000:
                    raise ValueError("Live evidence expired")
                publish(self.path, [*records, rec], paper=self.paper)
                return {"saved": rec["event"]["event_id"]}
            view = evaluate(records, state, scans, layout=self.layout, moves=self.flow.moves if self.flow else None)
            view["actions"] = list(view.pop("options"))
            view["claim_window"] = pending
            if pending and "All players passed" in view["actions"]:
                view["actions"].append("Confirm opponent Hu")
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
