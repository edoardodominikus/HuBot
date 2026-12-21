"""Speed benchmark from the run logs that already exist (2026-12-16, phase 1: offline, read only).

Every website and grasp run writes grasp_runs/<run>/events.json with each motor command and its reply. From those this
reads, per move: the joint distance, the time it took (log times, so it also counts any planning between two moves:
an upper bound), the measured joint speed, the jaw tip (TCP) speed from the arm model, the tracking error left at the
end (position minus goal) and the motor temperatures. Runs are grouped by the motion.json they ran with (the sha256
the run logged in its calibration identity), which is how they are linked to a profile version.

Not in these logs: overshoot and settling time (only the end of each move is recorded). A supervised benchmark run
with state recording is a motion run and needs the operator's go for that run; nothing here starts one."""

import glob
import hashlib
import json
import os
import threading
import time
from pathlib import Path

import numpy as np

from scripts.motion_profiles import ARMS, DEG_PER_COUNT, FILES, STORE_DIR, WS

ARM_JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
MIN_MOVE = 20             # counts: shorter moves say little about speed


def known_files():
    """{sha16: name} of every motion.json and backup on disk (to name the version a run used)."""
    out = {}
    for arm in ARMS:
        for f in sorted(glob.glob(str(WS / FILES[arm]) + "*")):
            try:
                out[hashlib.sha256(Path(f).read_bytes()).hexdigest()[:16]] = f"{arm}: {Path(f).name}"
            except OSError:
                pass
    return out


def _arm_of(run, events):
    for x in events:
        c = x.get("calibration")
        if isinstance(c, dict) and c.get("arm") in ARMS:
            return c["arm"]
        w = x.get("web_start")
        if isinstance(w, dict) and w.get("arm") in ARMS:
            return w["arm"]
    return "right" if "right" in run else "left" if "left" in run else None


def run_stats(path, models=None):
    """dict for one run directory, or None when it has no move with a reply."""
    try:
        events = json.loads((Path(path) / "events.json").read_text())
    except (OSError, ValueError):
        return None
    run = Path(path).name
    arm = _arm_of(run, events)
    cal = next((x["calibration"] for x in events if isinstance(x.get("calibration"), dict)), {})
    model = None
    if models is not None and arm in ARMS:
        model = models.get(arm)
    pos, last_t, moves, temps, faults, contacts = None, None, [], [], [], 0
    for x in events:
        t = x.get("t")
        c, r = x.get("call"), x.get("reply")
        if c and r:
            if c.get("cmd") == "temps" and isinstance(r.get("temps"), dict):
                temps += [v for v in r["temps"].values() if isinstance(v, (int, float))]
            if r.get("ok") is False and not r.get("contact"):
                faults.append(str(r.get("reason") or r.get("error") or "refused")[:120])
            if r.get("contact"):
                contacts += 1
            if c.get("cmd") == "move" and isinstance(r.get("pos"), dict) and pos is not None and t and last_t:
                goal, end = c.get("goal") or {}, r["pos"]
                if all(j in goal and j in end and j in pos for j in ARM_JOINTS):
                    dist = max(abs(goal[j] - pos[j]) for j in ARM_JOINTS)
                    dt = t - last_t
                    if dist >= MIN_MOVE and dt > 0.05:
                        m = dict(dist=dist, s=round(dt, 2), speed=round(dist / dt, 1), commanded=c.get("speed"),
                                 contact=bool(c.get("contact")),
                                 err=max(abs(end[j] - goal[j]) for j in ARM_JOINTS))
                        if model is not None:
                            a, b = model.tip(model.q(pos)) * 1000, model.tip(model.q(end)) * 1000
                            m["tcp_mm_s"] = round(float(np.linalg.norm(b - a)) / dt, 1)
                        moves.append(m)
            if isinstance(r.get("pos"), dict):
                pos = r["pos"]
        if t:
            last_t = t
    if not moves:
        return None
    st = [x["status"] for x in events if isinstance(x.get("status"), str)]
    stopped = next((s for s in st if s.startswith("STOPPED")), None)
    pushed = sum(1 for x in events if "hu_pushed" in x)
    t0 = next((x["t"] for x in events if x.get("t")), None)
    t1 = next((x["t"] for x in reversed(events) if x.get("t")), None)
    sp = [m["speed"] for m in moves if not m["contact"] and m["commanded"] is None]
    return dict(run=run, arm=arm, motion=cal.get("motion"), moves=len(moves), stopped=stopped, pushed=pushed,
                duration_s=None if t0 is None else round(t1 - t0, 1),
                travel_speed_median=None if not sp else round(float(np.median(sp)), 1),
                travel_speed_max=None if not sp else round(float(np.max(sp)), 1),
                slow_speed_median=_med([m["speed"] for m in moves if m["contact"]]),
                tcp_mm_s_median=_med([m.get("tcp_mm_s") for m in moves if m.get("tcp_mm_s") is not None and not m["contact"]]),
                err_median=_med([m["err"] for m in moves]), err_max=max(m["err"] for m in moves),
                temp_max=max(temps) if temps else None, faults=faults[:5], contacts=contacts)


def _med(v):
    v = [x for x in v if x is not None]
    return None if not v else round(float(np.median(v)), 1)


class Bench:
    """Run statistics, cached per run (STORE_DIR/bench_cache.json, keyed by events.json size and time)."""

    def __init__(self, runs=None, folder=STORE_DIR):
        if runs is None:
            from scripts import (
                grasp_tile as gt,  # late import: it is heavy and needs the arm model
            )
            runs = gt.runs_dir()
        self.runs, self.file = Path(runs), Path(folder) / "bench_cache.json"
        self.lock = threading.Lock()
        self.state = dict(state="idle")
        try:
            self.cache = json.loads(self.file.read_text())
        except (OSError, ValueError):
            self.cache = {}

    def refresh(self):
        """Read new runs in the background (arm models only, no motors)."""
        with self.lock:
            if self.state.get("state") == "reading":
                return
            self.state = dict(state="reading", since=time.time())
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        try:
            from scripts.real_arm_model import RealArmModel
            models = {a: RealArmModel(arm=a) for a in ARMS}
            out = dict(self.cache)
            for d in sorted(glob.glob(str(self.runs / "2*"))):
                f = Path(d) / "events.json"
                try:
                    st = f.stat()
                except OSError:
                    continue
                key = f"{st.st_size}:{int(st.st_mtime)}"
                name = Path(d).name
                if out.get(name, {}).get("key") == key:
                    continue
                out[name] = dict(key=key, stats=run_stats(d, models))
            self.file.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.file.with_suffix(".tmp")
            tmp.write_text(json.dumps(out) + "\n")
            os.replace(tmp, self.file)
            with self.lock:
                self.cache = out
                self.state = dict(state="ready", time=time.strftime("%H:%M:%S"))
        except Exception as exc:   # shown on the page
            with self.lock:
                self.state = dict(state="error", error=f"{type(exc).__name__}: {exc}")

    def view(self, limit=40):
        names = known_files()
        with self.lock:
            stats = [v["stats"] for v in self.cache.values() if v.get("stats")]
            state = dict(self.state)
        stats.sort(key=lambda s: s["run"], reverse=True)
        groups = {}
        for s in stats:
            g = groups.setdefault((s["arm"], s["motion"]), [])
            g.append(s)
        out = []
        for (arm, sha), rs in groups.items():
            out.append(dict(arm=arm, motion=sha, file=names.get(sha) if sha else "not logged (runs before 12-15)",
                            runs=len(rs), stopped=sum(1 for r in rs if r["stopped"]),
                            completed=sum(1 for r in rs if not r["stopped"]),
                            travel_speed_median=_med([r["travel_speed_median"] for r in rs]),
                            slow_speed_median=_med([r["slow_speed_median"] for r in rs]),
                            tcp_mm_s_median=_med([r["tcp_mm_s_median"] for r in rs]),
                            err_median=_med([r["err_median"] for r in rs]),
                            err_max=max(r["err_max"] for r in rs),
                            temp_max=max((r["temp_max"] for r in rs if r["temp_max"] is not None), default=None)))
        out.sort(key=lambda g: (g["arm"] or "", -g["runs"]))
        return dict(state=state, groups=out, runs=stats[:limit], deg_per_count=DEG_PER_COUNT,
                    limits="Durations come from log times and include any planning between moves (upper bounds). "
                           "Overshoot and settling time are not in these logs. Success here means the run ended "
                           "without a stop; pushes per hu run are counted separately.")


_BENCH = None
_BENCH_LOCK = threading.Lock()


def bench():
    global _BENCH
    with _BENCH_LOCK:
        if _BENCH is None:
            _BENCH = Bench()
        return _BENCH
