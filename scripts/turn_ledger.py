"""Physical turn ledger: success, time, retries, interventions and pictures per turn step, from the logs only.

Reads grasp_runs/turns.jsonl (written by web_turn.Turn.log for every real turn) and each step's run folder.
Read only. Safe to run while the dashboard is off. Usage:
    python scripts/turn_ledger.py [--since 2026-12-18] [--out outputs/integration/physical_ledger.md]
"""

import argparse
import json
import statistics
from collections import OrderedDict, defaultdict
from pathlib import Path

from scripts import grasp_tile as gt


def turns(path, since=""):
    out = OrderedDict()
    for line in path.read_text().splitlines():
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if r.get("time", "") < since:
            continue
        t = out.setdefault(r["turn"], dict(id=r["turn"], start=None, steps=[], outcome=None, note="", by_hand=[],
                                           moves=[], time=r.get("time")))
        if "start" in r:
            t["start"] = r["start"]
        elif "step" in r and r["step"]:
            t["steps"].append(r["step"])
        elif "outcome" in r:
            t["outcome"], t["note"], t["end"] = r["outcome"], r.get("note", ""), r.get("time")
        elif "done_by_operator" in r:
            t["by_hand"].append(r["done_by_operator"])
        elif "move_failed" in r:
            t["moves"].append(r["move_failed"])
    return list(out.values())


def stop_reason(run):
    """The run's own STOPPED status (the turn log only says where the arm was left)."""
    try:
        ev = json.loads((Path(run) / "events.json").read_text())
    except (OSError, ValueError, TypeError):
        return ""
    ev = ev if isinstance(ev, list) else ev.get("events", [])
    return next((str(e["status"]) for e in reversed(ev) if str(e.get("status", "")).startswith("STOPPED")), "")


def pictures(run):
    if not run:
        return ""
    p = Path(run)
    return " ".join(f"`{p.name}/{n}`" for n in ("start_overhead.png", "end_overhead.png") if (p / n).exists())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--since", default="")
    ap.add_argument("--out", default="outputs/integration/physical_ledger.md")
    a = ap.parse_args()
    log = gt.runs_dir() / "turns.jsonl"
    ts = turns(log, a.since)
    per = defaultdict(lambda: dict(n=0, ok=0, s=[]))
    lines = [f"# Physical turn ledger (from `{log}`, since {a.since or 'the start'})", "",
             "| Turn | Started | Arm, slot | Outcome | Steps (ok/s) | Done by hand | Stop reason |", "|---|---|---|---|---|---|---|"]
    for t in ts:
        st = t["start"] or {}
        steps = []
        for s in t["steps"]:
            name = s["step"]["name"]
            per[name]["n"] += 1
            per[name]["ok"] += bool(s.get("ok"))
            if s.get("seconds") is not None:
                per[name]["s"].append(float(s["seconds"]))
            steps.append(f"{name} {'ok' if s.get('ok') else 'FAIL'} {s.get('seconds', 0):.0f}s")
        bad = next((s for s in t["steps"] if not s.get("ok")), None)
        why = (stop_reason((bad.get("evidence") or {}).get("run")) or bad.get("reason") or "") if bad else \
            (t["note"] if t["outcome"] != "done" else "")
        lines.append(f"| {t['id']} | {t['time']} | {st.get('arm')} {st.get('slot')}/{st.get('layer')} | {t['outcome']} | "
                     f"{'<br>'.join(steps)} | {', '.join(t['by_hand']) or 'none'} | {why[:160]} |")
    lines += ["", "## Per step", "", "| Step | Tries | Passed | Median s | Max s |", "|---|---|---|---|---|"]
    for name, v in per.items():
        med = f"{statistics.median(v['s']):.1f}" if v["s"] else ""
        lines.append(f"| {name} | {v['n']} | {v['ok']} | {med} | {max(v['s']) if v['s'] else ''} |")
    lines += ["", "## Pictures per step run", ""]
    for t in ts:
        for s in t["steps"]:
            run = (s.get("evidence") or {}).get("run")
            if run:
                lines.append(f"{t['id']} {s['step']['name']}: `{run}` {pictures(run)}")
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
