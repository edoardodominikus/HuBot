"""Propose the current player's discard from three reviewed views, without advancing play."""

import argparse
from collections import Counter
from pathlib import Path

from scripts.commission_table import digest
from scripts.discard_layout import DISCARD_SEATS, positions
from scripts.physical_session import atomic, read_json
from xlerobot_mahjong.commissioning import DiscardEvidence
from xlerobot_mahjong.engine_player import ENGINE_FACES


def slot_items(boxes, seat=None):
    """Only accept unambiguous flat centers within 8 mm of a proposed mark."""
    marks = [(key, y - 275, 275 - x) for key, x, y, _, _ in positions()]
    occupied = {}
    for box in boxes:
        if not box.get("flat_xy_mm"):
            continue
        x, y = box["flat_xy_mm"]
        near = [key for key, u, v in marks if (x - u) ** 2 + (y - v) ** 2 <= 8**2]
        if not near:
            continue
        if (
            len(near) != 1
            or near[0] in occupied
            or box["confidence"] < 0.4
            or box["tile"] not in ENGINE_FACES[:34]
        ):
            raise ValueError("Uncertain or duplicate discard at mark")
        occupied[near[0]] = dict(box, seat=DISCARD_SEATS[near[0]], slot=near[0])
    return occupied


def check_row(prior, current, seat):
    if any(
        k not in current or current[k]["tile"] != b["tile"] for k, b in prior.items()
    ):
        raise ValueError("Old discard missing or changed")
    extra = current.keys() - prior.keys()
    if len(extra) != 1:
        raise ValueError("Need exactly one new occupied mark")
    key = next(iter(extra))
    if key not in DISCARD_SEATS or DISCARD_SEATS[key] not in (seat, None):
        raise ValueError("Unexpected player's discard row")
    return key


def propose(path, baseline, frames, zone):
    meta = read_json(path / "session.json")
    turn = read_json(path / "turn.json")
    if (
        not turn
        or meta["source"] != "live"
        or turn["session"] != meta["id"]
        or turn["calibration"] != meta["calibration"]
    ):
        raise ValueError("Need matching confirmed physical history")
    state = turn["state"]
    if (
        not state
        or state["phase"] != "awaiting_discard"
        or not state["current_seat"]
        or turn["coordinator"]["owner"]
    ):
        raise ValueError("Need an opponent discard phase with no active task")
    seat = state["current_seat"]
    x0, y0, x1, y1 = zone if zone is not None else (-275, -275, 275, 275)
    slot = None
    if not (-275 <= x0 < x1 <= 275 and -275 <= y0 < y1 <= 275):
        raise ValueError("Invalid surveyed public area")
    if len(frames) != 3 or int(baseline) < int(turn["records"][-1]["observation"]):
        raise ValueError("Need a baseline in the confirmed discard phase")
    tracker = DiscardEvidence()
    last = -1
    for key in [baseline, *frames]:
        if not key.isdecimal() or int(key) <= last:
            raise ValueError("Expected ordered observations")
        folder = path / "frames" / key
        b = read_json(folder / "bundle.json")
        d = read_json(path / "detections" / (key + ".json"))
        if (
            not b
            or not d
            or any(
                r["session"] != meta["id"]
                or r["calibration"] != meta["calibration"]
                or r["bundle"] != key
                or r["rgb_sha256"] != digest(folder / "rgb.png")
                for r in (b, d)
            )
        ):
            raise ValueError("Missing or mismatched evidence")
        items = []
        for box in d["boxes"] if zone is not None else []:
            if box.get("flat_xy_mm"):
                x, y = box["flat_xy_mm"]
                if x0 <= x <= x1 and y0 <= y <= y1:
                    if box["confidence"] < 0.4 or box["tile"] not in ENGINE_FACES[:34]:
                        raise ValueError("Ambiguous public detection")
                    items.append(dict(box, seat=seat))
        if zone is None:
            occupied = slot_items(d["boxes"], seat)
            items = list(occupied.values())
            if key == baseline:
                previous = occupied
                if Counter(b["tile"] for b in items) != Counter(
                    e["tile_type"] for pile in state["discards"] for e in pile
                ):
                    raise ValueError("Baseline differs from confirmed public discards")
            else:
                new = check_row(previous, occupied, seat)
                if slot and slot != new:
                    raise ValueError("New discard changed slots")
                slot = new
                if DISCARD_SEATS[slot] is None:
                    raise ValueError(
                        "Shared overflow requires manual player confirmation"
                    )
        if key == baseline:
            prior = items
        else:
            if int(key) - last > 1_000_000_000 or len(items) != len(prior) + 1:
                raise ValueError(
                    "Need continuous observations and one additional discard"
                )
            for old in prior:
                if (
                    sum(
                        b["tile"] == old["tile"]
                        and sum(
                            (x - y) ** 2
                            for x, y in zip(b["flat_xy_mm"], old["flat_xy_mm"])
                        )
                        <= 36
                        for b in items
                    )
                    != 1
                ):
                    raise ValueError("Previous discard moved or disappeared")
            result = tracker.observe(
                int(key), seat, items, [p["flat_xy_mm"] for p in prior], True
            )
        last = int(key)
    if not result:
        raise ValueError("No stable discard")
    result["observation"] = frames[-1]
    result["xy_mm"] = list(result["xy_mm"])
    return dict(
        **result,
        baseline=baseline,
        frames=frames,
        zone=zone,
        slot=slot,
        session=meta["id"],
        calibration=meta["calibration"],
        sequence=state["sequence"],
        requires_confirmation=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("session", type=Path)
    p.add_argument("baseline")
    p.add_argument("frames", nargs=3)
    area = p.add_mutually_exclusive_group(required=True)
    area.add_argument("--zone", type=float, nargs=4)
    area.add_argument(
        "--rows",
        action="store_true",
        help="Use the numbered discard layout with confirmed public history",
    )
    p.add_argument(
        "--reviewed-clear",
        action="store_true",
        required=True,
        help="Operator inspected all views for occlusion and confirmed the public zone",
    )
    a = p.parse_args()
    candidate = propose(a.session, a.baseline, a.frames, a.zone)
    atomic(a.session / "discard_candidate.json", candidate)
    print(candidate)
