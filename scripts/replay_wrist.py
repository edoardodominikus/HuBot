"""Replay the wrist camera decisions of a real grasp run offline (no arm, no cameras).

  .venv/bin/python -m scripts.replay_wrist outputs/grasp_runs/<run> [--prior DX DY]

Runs from 2026-12-15 evening on log every decision frame as {"frame": {seq, file, purpose, q_raw, ...}}: each image
is replayed with exactly the joint state it was measured with. Older runs only have align_z{z}_{i}_wrist.png, named
by the planned height and overwritten when align() ran twice at one height (before and after the wrist turn);
those are paired with the positions read logged before each align event and marked APPROXIMATE, and overwritten
frames are reported and skipped.

Per frame: the print registration (best shift and the best rival half a pitch or more away), the wrist fit
candidates, the target in the table frame, and what the current wall_match decides.
"""

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT)]

from real_arm_model import RealArmModel, fit_tile_wrist  # noqa: E402

from scripts import grasp_tile as gt  # noqa: E402
from scripts import layout_register as lr  # noqa: E402


def paired_frames(run, ev):
    """[(file, q_raw, purpose, exact)]"""
    recs = [e["frame"] for e in ev if "frame" in e]
    if recs:
        return [(run / r["file"], r["q_raw"], r["purpose"], True) for r in recs]
    # Older runs: each align_z{z}_{i} file holds the LAST frame written under that name. Walk the align events
    # backwards and give each the newest not yet used file with its index that was written before the
    # previous match (write order); events left without a file were overwritten.
    events, pos = [], None
    for e in ev:
        if "call" in e and e["call"]["cmd"] == "positions":
            pos = e["reply"]["pos"]
        if "align" in e:
            events.append((e, pos))
    files = sorted(((p.stat().st_mtime, int(p.stem.split("_")[2]), p) for p in run.glob("align_z*_*_wrist.png")),
                   key=lambda f: f[0])
    used, limit, matched = set(), float("inf"), {}
    for k in range(len(events) - 1, -1, -1):
        e, _ = events[k]
        cand = [f for f in files if f[1] == e["align"] and f[0] < limit and f[2] not in used]
        if cand:
            f = max(cand, key=lambda f: f[0])
            used.add(f[2]); limit = f[0]; matched[k] = f[2]
    out = []
    for k, (e, q) in enumerate(events):
        z = int(round(e["tip_mm"][2]))
        if k in matched:
            out.append((matched[k], q, f"align {e['align']} (tip z {z} mm)", False))
        else:
            out.append((Path(f"align {e['align']}"), q, f"align {e['align']} (tip z {z} mm) OVERWRITTEN", False))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    ap.add_argument("--prior", type=float, nargs=2, default=None, help="remembered model error to replay with, mm")
    a = ap.parse_args()
    ev = json.loads((a.run / "events.json").read_text())
    start = next(e["web_start"] for e in ev if "web_start" in e)
    tgt = next(e["layout_target"] for e in ev if "layout_target" in e)
    cal = next((e["calibration"] for e in ev if "calibration" in e), None)
    m = RealArmModel(arm=start["arm"])
    m.base = np.asarray(start["base_m"], float)
    now = gt.calibration_identity(m, cal.get("survey") if cal else None)
    print(f"run {a.run.name}: {start['arm']} {tgt['slot']} {tgt['layer']} target {tgt['center_mm']}")
    if cal is None:
        print("  calibration identity not logged (older run): replayed with today's arm model files")
    elif cal["key"] != now["key"]:
        print(f"  WARNING: calibration changed since the run ({cal['key']} then, {now['key']} now)")
    g = gt.Grasp.__new__(gt.Grasp)
    g.selected = dict(geometry=dict(center_mm=list(tgt["center_mm"]), yaw_deg=tgt["yaw_deg"]), layout=dict(start["layout"]))
    g.layout, g.arm, g.model, g.slot_lock = g.selected["layout"], start["arm"], m, None
    g.top_m, g.out, g.events = tgt["center_mm"][2] / 1000, None, []
    g.log, g.say, g.a = g.events.append, (lambda s: None), SimpleNamespace(auto=False)
    g.slot_prior = lambda: a.prior
    g.gate = lambda *x, **k: "h"           # never switch slots in a replay
    for path, q_raw, purpose, exact in paired_frames(a.run, ev):
        tag = "" if exact else "  [APPROXIMATE pairing]"
        if "OVERWRITTEN" in purpose:
            print(f"- {path.name}: {purpose}: the file holds a later frame; skipped{tag}")
            continue
        g.q = m.q(q_raw)
        frame = cv2.imread(str(path))
        tip = m.tip(g.q) * 1000
        reg = lr.register(m, frame, g.q, np.asarray(tgt["center_mm"][:2], float))
        h = reg["hypotheses"][0] if reg["hypotheses"] else None
        rival = min((x[0] for x in reg["hypotheses"] if h and np.hypot(x[2] - h[2], x[3] - h[3]) >= lr.HALF_PITCH_MM),
                    default=None)
        tiles = fit_tile_wrist(m, frame, g.q, z=g.top_m, tile_size_mm=(30.0, 22.0), yaw_deg=tgt["yaw_deg"])[0]
        try:
            t = g.layout_match(tiles, frame)[0]
            off = np.array([t["x_mm"] - tip[0], t["y_mm"] - tip[1]])
            dec = f"target ({t['x_mm']:.1f}, {t['y_mm']:.1f}) model, {np.linalg.norm(off):.1f} mm from the jaw centre"
        except gt.Halt as exc:
            dec = f"STOP: {exc}"
        print(f"- {path.name} ({purpose}){tag}\n    tip ({tip[0]:.1f}, {tip[1]:.1f}, {tip[2]:.1f}) | print shift "
              + ("none" if h is None else f"({h[2]:+.1f}, {h[3]:+.1f}) yaw {h[1]:+.0f}, rival +{(rival or np.inf) - h[0]:.2f}")
              + f" | fits {[(t['x_mm'], t['y_mm'], t['yaw_deg'], t['visible']) for t in tiles]}\n    -> {dec}")
    for x in g.events:
        if any(k in x for k in ("wall_target", "wall_servo", "slot_check")):
            print("   ", json.dumps(x, default=float)[:240])


if __name__ == "__main__":
    main()
