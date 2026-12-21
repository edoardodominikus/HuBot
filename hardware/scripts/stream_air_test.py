"""Steps 3 and 5 of docs/STREAMING_MODE_DESIGN.md: in-air streaming test at the approved speed.

    ./scripts/run.sh python scripts/stream_air_test.py --allow-motion            # step 3
    ./scripts/run.sh python scripts/stream_air_test.py --allow-motion --lift     # step 5 (speed steps)
    ./scripts/run.sh python scripts/stream_air_test.py --allow-motion --lift --fast   # teleop speed (streaming.fast)

--fast: live streams at the streaming.fast limits (teleoperation); the traj steps are skipped, because
trajectories never run fast.

Speed and acceleration come from configs/motion.json `streaming` (the server enforces them).

Supervised. Starts arm_server.py, then:
  1. torque on at rest, ordinary moves up to hover_test (high above the table)
  2. baseline: ordinary `move` shoulder_pan -300 and back
  3. `traj`: the same pan -300 and back as timed trapezoids at 50 Hz
  4. `stream`: the same, sent as live targets at 30 Hz
  5. watchdog: a stream whose client goes silent after 1 s (expect a smooth stop, reason watchdog)
  with --lift, before 5: shoulder_lift, elbow_flex and wrist_flex each -300 together (the jaw tip rises
     straight up about 80 -> 290 mm; the MahjongBot model keeps every link >= 77 mm above the table on
     the straight path) and back, by `traj` and by `stream`; after each `traj` the arm is sampled for
     1 s to measure overshoot and settling
  6. ordinary moves back to rest, torque off
Any failure: try to return to rest with ordinary moves; if that fails the server holds.
"""
import argparse
import json
import math
import queue
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from common import add_arm_argument, config_path, select_arm  # noqa: E402

ARM = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
PAN_DELTA = -300
LIFT_DELTA = {"shoulder_lift": -300, "elbow_flex": -300, "wrist_flex": -300}
LEG = 600   # ordinary-move leg size, capped by the arm's multi_joint.max_move_raw


class Server:
    def __init__(self, errlog):
        self.p = subprocess.Popen([str(ROOT / "scripts/run.sh"), "python", "scripts/arm_server.py", "--allow-motion"],  # arm via SO101_ARM
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=open(errlog, "w"),
                                  text=True, bufsize=1, cwd=ROOT)
        self.q = queue.Queue()
        threading.Thread(target=self._read, daemon=True).start()
        self.n = 0
        self.hello = self.get(timeout=30)
        if not self.hello.get("ready"):
            raise RuntimeError(f"server not ready: {self.hello}")

    def _read(self):
        for line in self.p.stdout:
            try:
                self.q.put(json.loads(line))
            except json.JSONDecodeError:
                self.q.put({"bad": line})
        self.q.put(None)

    def get(self, timeout=60):
        r = self.q.get(timeout=timeout)
        if r is None:
            raise RuntimeError("server exited")
        return r

    def send(self, **msg):
        self.p.stdin.write(json.dumps(msg) + "\n")
        self.p.stdin.flush()

    def call(self, cmd, timeout=120, **kw):
        self.n += 1
        self.send(id=self.n, cmd=cmd, **kw)
        while True:
            r = self.get(timeout)
            if r.get("id") == self.n:
                return r


def trapezoid(a, b, v, acc, dt):
    """Synchronised trapezoid a -> b (unrounded floats) within v and acc, starting and ending at rest."""
    d = max(abs(b[j] - a[j]) for j in ARM)
    v = min(v, math.sqrt(d * acc))
    n = max(1, math.ceil((d / v + v / acc) / dt))
    T = n * dt
    v = (T - math.sqrt(max(0.0, T * T - 4 * d / acc))) * acc / 2
    ta = v / acc
    out = []
    for k in range(n + 1):
        t = k * dt
        if t < ta:
            s = 0.5 * acc * t * t
        elif t < T - ta:
            s = 0.5 * acc * ta * ta + v * (t - ta)
        else:
            s = d - 0.5 * acc * (T - t) ** 2
        f = min(1.0, max(0.0, s / d))
        out.append({j: a[j] + (b[j] - a[j]) * f for j in ARM})
    return out


def legs(a, b, leg=LEG):
    n = max(1, math.ceil(max(abs(b[j] - a[j]) for j in ARM) / leg))
    return [{j: round(a[j] + (b[j] - a[j]) * k / n) for j in ARM} for k in range(1, n + 1)]


def lag_ratio(log, base, per_speed, overrides):
    """Largest |position - commanded goal| / tracking limit over a stream log (the server's own stop rule;
    in stream mode the client's target can run ahead of the goal the limiter actually commands)."""
    names, dt = log["joints"], log["dt"]
    rows = [r for r in log["rows"] if r[3] is not None]
    worst = {"ratio": 0.0}
    for k, r in enumerate(rows):
        a_, b_ = rows[max(0, k - 2)][1], rows[min(len(rows) - 1, k + 2)][1]   # speed over 5 ticks (goals are rounded)
        span = (min(len(rows) - 1, k + 2) - max(0, k - 2)) * dt or dt
        for i, n in enumerate(names):
            lim = overrides.get(n, base) + per_speed * abs(b_[i] - a_[i]) / span
            ratio = abs(r[2][i] - r[1][i]) / lim
            if ratio > worst["ratio"]:
                worst = {"ratio": round(ratio, 2), "joint": n, "t": round(r[0], 2), "lag": round(abs(r[2][i] - r[1][i]), 1)}
    return worst


def sample_stop(srv, target, seconds=1.0):
    """Positions for `seconds` after a trajectory ends: overshoot past the target and the final error."""
    out, t_end = [], time.monotonic() + seconds
    while time.monotonic() < t_end:
        out.append(srv.call("positions")["pos"])
        time.sleep(0.05)
    err = {j: [p[j] - target[j] for p in out] for j in ARM}
    return {"samples": len(out), "max_abs_err": {j: round(max(abs(e) for e in err[j])) for j in ARM},
            "final_err": {j: round(err[j][-1]) for j in ARM},
            "spread": {j: max(p[j] for p in out) - min(p[j] for p in out) for j in ARM}}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_arm_argument(ap)
    ap.add_argument("--allow-motion", action="store_true")
    ap.add_argument("--lift", action="store_true", help="add the three-joint vertical lift (step 5)")
    ap.add_argument("--fast", action="store_true", help="streams at the streaming.fast limits; no traj steps")
    ap.add_argument("--pose", default="hover_test",
                    help="in-air test pose from the arm's poses.json (right arm: hover_way1, checked with its model)")
    a = ap.parse_args()
    select_arm(a.arm)
    if not a.allow_motion:
        ap.error("Motion requires --allow-motion and explicit operator approval.")
    prof = json.loads(config_path("motion.json").read_text())
    s = prof["streaming"]
    v, acc = s["max_speed_raw_per_s"], s["max_accel_raw_per_s2"]
    if a.fast:
        f = s.get("fast") or {}
        if f.get("approved") is not True:
            ap.error("streaming.fast is not approved in this arm's motion.json")
        v, acc = f["max_speed_raw_per_s"], f["max_accel_raw_per_s2"]
    hover = {j: int(json.loads(config_path("poses.json").read_text())[a.pose]["raw"][j]) for j in ARM}
    leg = min(LEG, int(prof["multi_joint"]["max_move_raw"]))
    base = Path("/mnt/hdd/mahjongbot/stream_tests") if Path("/mnt/hdd/mahjongbot").is_dir() else ROOT / "diagnostics"
    out = base / (datetime.now().strftime("%Y%m%d-%H%M%S-air") + ("" if a.arm in (None, "left") else f"-{a.arm}")
                  + ("-fast" if a.fast else ""))
    out.mkdir(parents=True)
    print(f"Logs: {out}", flush=True)
    results = {"v": v, "acc": acc, "fast": a.fast, "lift": a.lift, "arm": a.arm or "left", "pose": a.pose, "steps": []}
    track = (s["track_base_raw"], s["track_per_speed_s"], s.get("track_limit_overrides_raw") or {})

    def note(name, r, **extra):
        rec = dict({"step": name, "ok": r.get("ok"), "reason": r.get("reason") or (r.get("summary") or {}).get("reason"),
                    "pos": r.get("pos"), "summary": r.get("summary"), "error": r.get("error")}, **extra)
        log = (r.get("summary") or {}).get("log")
        if log and Path(log).is_file():
            rec["lag_ratio"] = lag_ratio(json.loads(Path(log).read_text()), *track)
        results["steps"].append(rec)
        print(f"[{name}] ok={rec['ok']} reason={rec['reason']} " +
              (f"duration={r['summary']['duration_s']}s max_lag={r['summary']['max_lag']}" if r.get("summary") else "")
              + (f" lag/limit={rec['lag_ratio']['ratio']} ({rec['lag_ratio']['joint']})" if rec.get("lag_ratio") else "")
              + (f" error={rec['error']}" if rec["error"] else ""), flush=True)
        if not r.get("ok"):
            raise RuntimeError(f"{name} failed: {r.get('reason') or r.get('error')}")
        return r

    srv = Server(out / "server_stderr.log")
    rest = None
    try:
        r = note("enable", srv.call("enable"))
        rest = {j: r["pos"][j] for j in ARM}
        for k, g in enumerate(legs(rest, hover, leg)):
            r = note(f"move to {a.pose} {k + 1}", srv.call("move", goal=g))
        side = dict(hover, shoulder_pan=hover["shoulder_pan"] + PAN_DELTA)

        t0 = time.monotonic()
        note("baseline move out", srv.call("move", goal=side, settle=False))
        r = note("baseline move back", srv.call("move", goal=hover, settle=False))
        results["baseline_s"] = round(time.monotonic() - t0, 2)

        r = note(f"baseline settle at {a.pose}", srv.call("move", goal=hover))
        for name, a_, b_ in () if a.fast else (("traj out", hover, side), ("traj back", side, hover)):
            path = trapezoid(a_, b_, v, acc, 0.02)
            r = note(name, srv.call("traj", dt=0.02, points=[{"q": q} for q in path], label=name.replace(" ", "_"), settle=True,
                                    log_dir=str(out)))

        def stream(name, a_, b_, silent_after=None):
            # hold the final target 1 s: in stream mode the server's goal may trail a moving target
            path = trapezoid(a_, b_, v, acc, 1 / 30) + [dict(b_)] * 30
            srv.n += 1
            sid = srv.n
            srv.send(id=sid, cmd="stream_start", dt=1 / 30, label=name.replace(" ", "_"), log_dir=str(out),
                     **({"fast": True} if a.fast else {}))
            first = srv.get(10)
            if not first.get("ok"):
                return first
            if first.get("v_max") != v or first.get("a_max") != acc:
                srv.send(cmd="stream_end")
                return {"ok": False, "error": f"server streams at {first.get('v_max')}/{first.get('a_max')}, expected {v}/{acc}"}
            states, next_t = 0, time.monotonic()
            for k, q in enumerate(path):
                if silent_after is not None and k * (1 / 30) >= silent_after:
                    break  # the client goes silent: the server's watchdog must stop the arm
                srv.send(q=q)
                next_t += 1 / 30
                while True:
                    try:
                        m = srv.q.get(timeout=max(0.0, next_t - time.monotonic()))
                    except queue.Empty:
                        break
                    if m is None:
                        raise RuntimeError("server exited")
                    if "state" in m:
                        states += 1
                    elif m.get("id") == sid:
                        return m
            if silent_after is None:
                srv.send(cmd="stream_end")
            while True:
                m = srv.get(30)
                if "state" in m:
                    states += 1
                elif m.get("id") == sid:
                    m["states"] = states
                    return m

        r = note("stream out", stream("stream out", hover, side))
        r = note("stream back", stream("stream back", side, hover))
        if a.lift:
            up = {j: hover[j] + LIFT_DELTA.get(j, 0) for j in ARM}
            r = note("settle before lift", srv.call("move", goal=hover))
            for name, b_ in () if a.fast else (("lift traj up", up), ("lift traj down", hover)):
                # start from the measured position: a trajectory may end a few tens of counts short under load
                pos = srv.call("positions")["pos"]
                path = trapezoid({j: pos[j] for j in ARM}, b_, v, acc, 0.02)
                r = srv.call("traj", dt=0.02, points=[{"q": q} for q in path], label=name.replace(" ", "_"),
                             log_dir=str(out))
                note(name, r, stop=sample_stop(srv, b_))
            if not a.fast:
                r = note("settle after lift traj", srv.call("move", goal=hover))
            r = note("lift stream up", stream("lift stream up", hover, up))
            r = note("lift stream down", stream("lift stream down", up, hover))
            r = note("settle after lift stream", srv.call("move", goal=hover))
            results["temps_after_lift"] = srv.call("temps").get("temps")
        r = stream("watchdog", hover, side, silent_after=1.0)
        note("watchdog", r)
        if (r.get("summary") or {}).get("reason") != "watchdog":
            raise RuntimeError(f"watchdog test ended with {r.get('summary')}")
        r = note(f"move back to {a.pose}", srv.call("move", goal=hover))
        results["status"] = "PASS"
    except Exception as exc:
        results["status"] = f"STOPPED: {exc}"
        print(f"STOP: {exc}", flush=True)
    finally:
        try:
            if rest is not None:
                pos = srv.call("positions")["pos"]
                here = {j: pos[j] for j in ARM}
                for k, g in enumerate(legs(here, rest, leg)):
                    rr = srv.call("move", goal=g, settle=False)
                    if not rr.get("ok"):
                        raise RuntimeError(f"return to rest failed: {rr}")
                print("At rest. Releasing torque.", flush=True)
                srv.call("release")
        except Exception as exc:
            results["return"] = f"failed: {exc}"
            print(f"RETURN FAILED: {exc}. SUPPORT THE ARM: the server holds 15 s after this program ends, then releases.",
                  flush=True)
        finally:
            srv.p.stdin.close()
            srv.p.wait(timeout=60)
            (out / "result.json").write_text(json.dumps(results, indent=1) + "\n")
            print(f"Result: {results['status']}  ({out / 'result.json'})", flush=True)


if __name__ == "__main__":
    main()
