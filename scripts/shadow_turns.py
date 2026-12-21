"""Read a recorded session the way the turn flow reads a live one. Writes nothing into the session, moves nothing.

Step 1 (--extract) stores what each recorded frame shows: verified detections, paper check, cell surfaces, wall heights.
Step 2 votes over those rows exactly like the live flow and asks derive() what it would record in every game phase.
The recording holds no real game, so every event it would record on an unchanged table is a false one.

    PYTHONPATH=src:. python scripts/shadow_turns.py SESSION --extract OUT.jsonl --part 0/6
    PYTHONPATH=src:. python scripts/shadow_turns.py SESSION --rows OUT*.jsonl
"""

import argparse
import json
import time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

from scripts.commission_table import ROOT
from scripts.discard_layout import DISCARD_SEATS
from scripts.flower_row import flowers
from scripts.table_advisor import Advisor, marks_for
from scripts.turn_flow import STEADY, Reader, derive, wall_reading
from xlerobot_mahjong.commissioning import replay

GRID = ROOT / "outputs/integration/aruco_e04l6qyg/0.png"
FACTORY = ROOT / "outputs/integration/d435i_factory_20261214.json"
CELLS = {k: (x, y) for k, x, y in marks_for("slide") if k in DISCARD_SEATS}


def extract(session, out, part, of):
    from scripts.table_twin import TableTwin

    twin = TableTwin(SimpleNamespace(debug_path=session, recording=None), FACTORY)
    a = Advisor(session, False, layout="slide", empty_grid=GRID, registration=FACTORY)
    reader = Reader(CELLS)
    keys = sorted((p.stem for p in (session / "detections").glob("*.json")), key=int)
    size = -(-len(keys) // of)
    keys = keys[part * size:(part + 1) * size]
    with out.open("w") as f:
        for i, k in enumerate(keys):
            if i % 50 == 0:
                print(f"progress {i + 1}/{len(keys)}", flush=True)
            t0 = time.monotonic()
            try:
                scan = a.scan(k)
                scene = twin.snapshot("frame", k)
                t1 = time.monotonic()
                try:
                    row = flowers(scan, "slide")
                except ValueError:
                    row = None
                one = reader.one(scan, scene["surfaces"], scene["walls"], row)
                one.pop("boxes")
                one["unclear"] = len(one["unclear"])
                one.update(marker=scene["marker"], ms=round((t1 - t0) * 1000, 1))
            except (ValueError, KeyError, OSError) as exc:
                one = dict(stamp=int(k), error=str(exc))
            f.write(json.dumps(one) + "\n")


def event(n, kind, seat, key, drawable, **kw):
    target = kw.pop("target", None)
    rec = dict(layout="slide", observation=key, confirmed_by="shadow", drawable=drawable,
               event=dict(event_type=kind, seat=seat, event_id=f"table-{n}", sequence=n, **kw))
    return dict(rec, target=target) if target else rec


def hypotheses(hand, tile, slot, key):
    """The same table in four phases. The tile lying at `slot` is already part of the game."""
    seat = DISCARD_SEATS[slot]
    out = {}
    recs = [event(1, "HAND_STARTED", seat, key, 64, robot_seat=0, robot_hand=hand, opening_flowers=[])]
    recs.append(event(2, "DRAW_CONFIRMED", seat, key, 63))
    recs.append(event(3, "DISCARD_CONFIRMED", seat, key, 63, tile_type=tile, target=dict(slot=slot, tile=tile)))
    out["a discard is on offer"] = recs
    recs = recs + [event(4, "NO_CLAIM_CONFIRMED", seat, key, 63, source_event_id="table-3")]
    nxt = (seat + 1) % 4
    if nxt:
        out["next human draws"] = recs
        out["next human discards"] = recs + [event(5, "DRAW_CONFIRMED", nxt, key, 62)]
    return out


def shadow(rows):
    reader = Reader(CELLS)
    counts, marks, seen, cell_votes, tables = Counter(), Counter(), Counter(), Counter(), []
    for r in rows:
        if "error" in r:
            counts["frame refused: " + r["error"][:40]] += 1
            continue
        m = [r["marker"].get(k) for k in ("rms_px", "survey_rms_px")]
        if any(v is None for v in m) or max(m) > 3:
            counts["marker not usable"] += 1
            continue
        r = dict(r, unclear=[1] * r["unclear"], flowers=r["flowers"], boxes=[])
        reader.add(r, "old")
        t = reader.read()
        counts["frames"] += 1
        if t is None:
            counts["window not full"] += 1
            continue
        counts["table read"] += 1
        counts["rack read"] += t["rack"] is not None
        counts["walls complete (24 side stacks)"] += sum(int(k[1:]) <= 12 or int(k[1:]) >= 29 for k in t["walls"]) >= 24
        for k, b in t["tiles"].items():
            cell_votes[k, b["tile"]] += 1
        for k in t["changing"]:
            marks[k] += 1
        seen[len(t["tiles"])] += 1
        tables.append((r["stamp"], t))
    return counts, cell_votes, marks, seen, tables


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("session", type=Path)
    p.add_argument("--extract", type=Path)
    p.add_argument("--part", default="0/1")
    p.add_argument("--rows", type=Path, nargs="+")
    p.add_argument("--hand", nargs=16, help="HuBot's 16 tiles in the recording, default: the most common reading")
    args = p.parse_args()
    if args.extract:
        part, of = map(int, args.part.split("/"))
        return extract(args.session, args.extract, part, of)
    rows = sorted((json.loads(x) for f in args.rows for x in f.read_text().splitlines()), key=lambda r: r["stamp"])
    counts, cells, changing, seen, tables = shadow(rows)
    print(json.dumps({str(k): v for k, v in counts.items()}, indent=1))
    print("voted tiles per cell", cells.most_common(20))
    print("cells raised without a readable face", changing.most_common(12))
    print("tiles on the table at once", sorted(seen.items()))
    ms = sorted(r["ms"] for r in rows if "ms" in r)
    print("read and measure one frame, ms: median", ms[len(ms) // 2], "p95", ms[int(len(ms) * 0.95)])
    # false events on an unchanged table
    rack = Counter(tuple(t["rack"]) for _, t in tables if t["rack"]).most_common(1)[0][0]
    hand = sorted(args.hand or [x for x in rack if x])
    (slot, tile), _ = cells.most_common(1)[0]
    print("hand", len(hand), hand, "tile on the table", tile, slot)
    hand = (hand + [x for x in ("1z", "2z", "3z", "4z", "5z", "6z", "7z", "1m", "9m", "1s", "9s") if x not in hand])[:16]
    games = hypotheses(hand, tile, slot, "1")
    for name, recs in games.items():
        state = replay(recs)
        told = dict(responses={k: "PASS" for k in "123"})
        result, last, n, base, example = Counter(), None, 0, {}, {}
        for stamp, t in tables:
            t = dict(t, rack=hand + [None])          # the rack is not under test here
            for k, h in t["walls"].items():
                base.setdefault(k, h)
            plan = derive(recs, state, t, wall_reading(recs, base, t["walls"]), told if "offer" in name else {})
            sign = repr([(a, b, c.get("tile_type")) for a, b, c in plan["steps"]]) if plan["need"] == "record" else None
            n = n + 1 if sign and sign == last else int(bool(sign))
            last = sign
            what = plan["need"] if plan["need"] != "record" else "would record" if n >= STEADY else "not steady yet"
            result[what] += 1
            texts = example.setdefault(what, Counter())
            texts[plan["text"]] += 1
        print(f"\n{name}: {dict(result)}")
        for what, texts in example.items():
            print("   ", what, texts.most_common(5))


if __name__ == "__main__":
    main()
