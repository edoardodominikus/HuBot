"""Read the motor server's trajectory logs of an air sweep: did the arm follow well enough to push for real?"""
import json
from pathlib import Path

import numpy as np

from scripts import grasp_tile as gt
from scripts.hu_sweep import GAP_MM, PAST_MM, RAISE, TOPPLE_MM

ARM = gt.ARM


LAG_S = np.array([0.30, 0.42, 0.54, 0.26, 0.18])     # how long each joint trails its goal (ARM order, left arm, air
                          # sweeps of 2026-12-17 at 100 counts/s and 100 counts/s^2, fits the path within 2 mm)


def trail(goal, dt, lag_s=LAG_S):
    """Where the joints would be if they only trailed their goals (first order) and did not sag."""
    out, x, k = np.empty_like(goal), goal[0].copy(), dt / (lag_s + dt)
    for i in range(len(goal)):
        x = x + k * (goal[i] - x)
        out[i] = x
    return out


def measure_sag(folder):
    """{slot: mean counts each joint sat off its trailing goal} from one complete air sweep."""
    folder, found = Path(folder), {}
    parts = json.loads((folder / "plan.json").read_text())["parts"]
    for n, part in enumerate(parts, 1):
        log, = folder.glob(f"stream-air_sweep_{n}-*.json")
        rows = json.loads(log.read_text())["rows"]
        goal, pos = (np.array([r[i] for r in rows], float) for i in (1, 2))
        dt = float(np.median(np.diff([r[0] for r in rows])))
        names = (["lead"] * max(0, len(rows) - len(part[2])) + list(part[2]))[:len(rows)]
        off = pos - trail(goal, dt)
        for k in dict.fromkeys(x.split()[-1] for x in names if " " in x):
            found.setdefault(k, []).append(off[[x.endswith(" " + k) for x in names]])
    return {k: np.vstack(v).mean(0).round(1).tolist() for k, v in found.items()}


def save_sag(folder, arm="left"):
    """Write SAG_FILE from this run (the sag is measured from the goals sent, so a trimmed run gives the whole sag again)."""
    from scripts import hu_sweep
    from scripts.default_pose import calibration_key
    sag = measure_sag(folder)
    if set(sag) != set(hu_sweep.ORDER):
        raise ValueError(f"not a complete sweep, missing {sorted(set(hu_sweep.ORDER) - set(sag))}")
    if max(abs(v) for row in sag.values() for v in row) > hu_sweep.SAG_MAX_RAW:
        raise ValueError(f"more than {hu_sweep.SAG_MAX_RAW} counts off: look at the arm first")
    run = next(e["air_sweep"] for e in json.loads((Path(folder) / "events.json").read_text()) if "air_sweep" in e)
    rec = dict(arm=arm, run=str(folder), speed=run["v"], acceleration=run["a"], joints=list(ARM),
               calibration=calibration_key(arm), sag_raw=sag)
    hu_sweep.SAG_FILE.write_text(json.dumps(rec, indent=1) + "\n")
    return sag


def follow(model, results, streaming, sag=None):
    """results: [(traj summary, part name per sent point)]. The log rows are [t, goal, measured, reference, ...].
    RAISE is taken off again, so heights and strokes are those the real push at 25 mm would have had."""
    ratio, worst, low, high, strokes, side = 0.0, "", 1e9, -1e9, {}, 0.0
    over = streaming.get("track_limit_overrides_raw") or {}
    for summary, names in results:
        log = summary.get("log")
        if not log or not Path(log).is_file():
            continue
        rows = json.loads(Path(log).read_text())["rows"]
        goal, pos = (np.array([r[i] for r in rows], float) for i in (1, 2))
        t = np.array([r[0] for r in rows], float)
        vel = np.abs(np.gradient(goal, t, axis=0)) if len(t) > 2 else np.zeros_like(goal)
        lim = np.array([over.get(j, streaming["track_base_raw"]) for j in ARM]) + streaming["track_per_speed_s"] * vel
        lag = np.abs(pos - goal) / lim
        if lag.max() > ratio:
            ratio, worst = float(lag.max()), ARM[int(np.unravel_index(lag.argmax(), lag.shape)[1])]
        tip = lambda p: model.tip(model.q(dict(zip(ARM, p - RAISE)))) * 1000
        none = np.zeros(len(ARM))
        names_now = (["lead"] * max(0, len(rows) - len(names)) + list(names))[:len(rows)]
        wanted = goal + np.array([(sag or {}).get(n.split()[-1], none) for n in names_now])   # the goals without the trim
        G, P = np.array([tip(p) for p in wanted]), np.array([tip(p) for p in pos])
        low, high = min(low, float(P[:, 2].min())), max(high, float(P[:, 2].max()))
        off = len(rows) - len(names)           # the lead-in samples come first
        part = np.array(["lead"] * max(0, off) + list(names)[:len(rows)])
        for k in dict.fromkeys(n.split()[1] for n in names if n.startswith(("front", "push", "back"))):
            sel = np.where(np.char.endswith(part.astype(str), " " + k))[0]
            if len(sel) < 5:
                continue
            sel = np.arange(sel[0], min(len(rows), sel[-1] + 10))     # the arm arrives a little after its goal
            full = G[sel, 0].max() - G[sel, 0].min()
            if full < (GAP_MM + PAST_MM) * 0.8:
                continue
            strokes[k] = round(float(PAST_MM - (G[sel, 0].max() - P[sel, 0].max())), 1)
            side = max(side, float(abs(P[sel, 1] - G[sel, 1]).max()))
    short = {k: x for k, x in strokes.items() if x < TOPPLE_MM + 2}
    text = (f"Air sweep done. Largest lag {ratio * 100:.0f} % of the stop limit ({worst or 'none'}), in a real push the "
            f"tips would have run {low:.0f} to {high:.0f} mm high (goal 25). " if strokes else "Air sweep done, but the server left no log to judge it. ")
    if strokes:
        text += (f"Pushes too short at {', '.join(short)}." if short else
                 f"Every push reached at least {min(strokes.values()):.0f} mm past the tile face (needs {TOPPLE_MM:.0f}).")
    return dict(text=text, lag_ratio=round(ratio, 2), joint=worst, push_height_mm=[round(low, 1), round(high, 1)] if strokes else None,
                past_face_mm=strokes, short=short, sideways_mm=round(side, 1), ok=bool(strokes) and not short and ratio < 0.8 and low > 12 and high < 30)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Measure the sag of a complete air sweep (reads its logs only)")
    ap.add_argument("run")
    ap.add_argument("--save", action="store_true", help="use it for the next sweeps")
    a = ap.parse_args()
    for slot, row in (save_sag if a.save else measure_sag)(a.run).items():
        print(slot, dict(zip(ARM, row)))
