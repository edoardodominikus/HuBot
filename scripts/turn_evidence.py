"""Publish reviewed observation events and recorded task evidence, never move an arm."""

import argparse
import json
from pathlib import Path

from scripts.commission_table import digest
from scripts.physical_session import atomic, log, read_json
from xlerobot_mahjong.commissioning import Coordinator, replay


def publish(path, records, *, paper=None):
    session = read_json(path / "session.json")
    if session["source"] != "live":
        raise ValueError("Need a physical capture session")
    previous = read_json(path / "turn.json", {}).get("records", [])
    if not records or records[: len(previous)] != previous:
        raise ValueError("Confirmation history must be append only")
    if previous == records:
        return
    game = []
    coord = Coordinator()
    timeline = []
    last = -1
    state = None
    for rec in records:
        key = rec["observation"]
        if not key.isdecimal() or int(key) <= last:
            raise ValueError("Use fresh observation IDs in order")
        last = int(key)
        meta = read_json(path / "frames" / key / "bundle.json")
        if (
            not meta
            or meta["bundle"] != key
            or meta["session"] != session["id"]
            or meta["calibration"] != session["calibration"]
            or meta["source"] != "live"
            or meta["rgb_sha256"] != digest(path / "frames" / key / "rgb.png")
        ):
            raise ValueError("Observation belongs to another setup")
        event = rec.get("event")
        stamp = meta["arrival_monotonic_ns"]["rgb"]
        if event:
            if not rec.get("confirmed_by") or coord.owner:
                raise ValueError("Need manual review and released workspace")
            if event.get("robot_hand") or (
                event.get("seat") == 0
                and event["event_type"]
                in ("DRAW_CONFIRMED", "REPLACEMENT_DRAW_CONFIRMED", "FLOWER_CONFIRMED")
            ):
                scan = read_json(path / "detections" / (key + ".json"))
                if (
                    not scan
                    or scan["rgb_sha256"] != meta["rgb_sha256"]
                    or scan["session"] != session["id"]
                    or scan["calibration"] != meta["calibration"]
                ):
                    raise ValueError("Need detection from this frame")
                if [t for t in scan["rack"] if t] != rec.get("rack"):
                    raise ValueError("Rack mismatch")
                if event["event_type"] in ("FLOWER_CONFIRMED", "HAND_STARTED"):
                    from scripts.flower_row import flowers

                    if rec.get("paper_reference"):
                        if not paper:
                            raise ValueError(
                                "Use original grid reference and registration for replay"
                            )
                        scan = paper.review(scan, meta)
                        if (
                            scan["paper_reference"] != rec["paper_reference"]
                            or scan["paper_registration"] != rec["paper_registration"]
                            or scan["paper_checks"] != rec["paper_checks"][-1]
                            or any(
                                c["kind"] == "uncertain" for c in scan["paper_checks"]
                            )
                        ):
                            raise ValueError("Printed grid proof changed or uncertain")

                    expected = (
                        list(state.get("robot_flowers", ())) + [event["tile_type"]]
                        if state
                        else list(event.get("opening_flowers", ()))
                    )
                    if flowers(scan, rec.get("layout", "connected")) != expected:
                        raise ValueError(
                            "Flower row disagrees with the recorded observation"
                        )
            game.append(rec)
            state = replay(game)
            label = event["event_type"]
        elif rec.get("type") == "begin":
            coord.begin(
                stamp,
                rec["arm"],
                rec["checks"],
                rec["command_id"],
                (state or {}).get("decision"),
            )
            label = "recorded start"
        elif rec.get("type") == "finish":
            label = (
                "recorded success"
                if coord.finish(stamp, rec["command_id"], rec["checks"])
                else "recorded failure"
            )
        else:
            raise ValueError("Unknown evidence type")
        timeline.append(
            dict(
                event=label,
                observation=key,
                stamp=stamp,
                command=rec.get("command_id"),
                evidence={
                    k: rec[k]
                    for k in (
                        "arm",
                        "skill",
                        "target",
                        "planned_joints",
                        "checks",
                        "outcome",
                        "reason",
                        "confirmed_by",
                        "evidence_frames",
                    )
                    if k in rec
                },
                state=state,
                coordinator=coord.view(),
            )
        )
    value = dict(
        session=session["id"],
        calibration=session["calibration"],
        records=records,
        state=state,
        coordinator=coord.view(),
        timeline=timeline,
    )
    atomic(path / "turn.json", value)
    for row in timeline[len(previous) :]:
        log(
            path / "events.jsonl",
            **row,
            session=session["id"],
            calibration=session["calibration"],
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("session", type=Path)
    p.add_argument("history", type=Path)
    args = p.parse_args()
    publish(args.session, json.loads(args.history.read_text()))
