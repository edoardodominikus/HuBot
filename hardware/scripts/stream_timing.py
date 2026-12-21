"""Step 2 of docs/STREAMING_MODE_DESIGN.md: bus timing with torque OFF. Nothing moves.

    ./scripts/run.sh python scripts/stream_timing.py --seconds 30 --hz 50

Checks every motor reports torque off, then runs the streaming control loop's bus traffic
without any write: one sync read of Present_Position (with each motor's status byte) per
tick, plus one temperature read every 10th tick, scheduled on the monotonic clock exactly
like stream_motion.Core. Writes no register at all (an STS Goal_Position write can itself
enable torque). Torque is checked again at the end. Results go to diagnostics/.
"""
import argparse
import json
import time
from datetime import datetime, timezone

from common import (
    ROOT,
    add_arm_argument,
    arm_side,
    fault_names,
    open_bus,
    read_status,
    select_arm,
)

NAMES = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]


def pct(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(p * len(xs)))] if xs else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_arm_argument(ap)
    ap.add_argument("--seconds", type=float, default=30.0)
    ap.add_argument("--hz", type=int, choices=(30, 50), default=50)
    a = ap.parse_args()
    select_arm(a.arm)
    if not 0 < a.seconds <= 120:
        ap.error("--seconds must be in (0, 120]")
    bus = open_bus()
    result = {"hz": a.hz, "seconds": a.seconds, "writes": 0}
    try:
        torque = {n: read_status(bus, n, "Torque_Enable") for n in NAMES}
        if any(torque.values()):
            raise SystemExit(f"Torque is on for {[n for n, v in torque.items() if v]}. This test needs torque off. Nothing done.")
        print("All six motors report torque off. Reading only; nothing will move.", flush=True)
        ids = [bus.motors[n].id for n in NAMES]
        dt = 1.0 / a.hz
        n_ticks = int(a.seconds * a.hz)
        read_ms, work_ms, late_ms = [], [], []
        errors, alarms, temps = [], [], {}
        misses = worst_row = row = 0
        first = last = None
        t0 = next_t = time.monotonic()
        for k in range(n_ticks):
            now = time.monotonic()
            if now < next_t:
                time.sleep(next_t - now)
            else:
                late = now - next_t
                late_ms.append(1000 * late)
                if late > dt:
                    misses += 1
                    row += 1
                    worst_row = max(worst_row, row)
                    next_t = now
                else:
                    row = 0
            next_t += dt
            ts = time.monotonic()
            try:
                rows = bus._connected_bus.sync_read_register_with_error(ids, "present_position", retries=0)
                read_ms.append(1000 * (time.monotonic() - ts))
                pos = {}
                for n, (v, st) in zip(NAMES, rows, strict=True):
                    pos[n] = int(v)
                    if st:
                        alarms.append({"t": round(ts - t0, 3), "motor": n, "status": st, "bits": fault_names(st)})
                first = first or pos
                last = pos
                if (k + 1) % 10 == 0:
                    n = NAMES[((k + 1) // 10) % len(NAMES)]
                    temps[n] = read_status(bus, n, "Present_Temperature")
            except Exception as exc:
                errors.append({"t": round(ts - t0, 3), "error": f"{type(exc).__name__}: {exc}"})
            work_ms.append(1000 * (time.monotonic() - ts))
        total = time.monotonic() - t0
        torque_after = {n: read_status(bus, n, "Torque_Enable") for n in NAMES}
        result.update({
            "ticks": n_ticks, "elapsed_s": round(total, 3), "achieved_hz": round(n_ticks / total, 2),
            "read_ms": {"mean": round(sum(read_ms) / len(read_ms), 3) if read_ms else None,
                        "p50": pct(read_ms, 0.5), "p99": pct(read_ms, 0.99), "max": max(read_ms, default=None)},
            "tick_work_ms": {"mean": round(sum(work_ms) / len(work_ms), 3), "p99": pct(work_ms, 0.99),
                             "max": max(work_ms)},
            "late_ms_max": max(late_ms, default=0.0), "late_ticks": len(late_ms), "misses": misses,
            "worst_misses_in_row": worst_row, "read_errors": errors[:50], "n_read_errors": len(errors),
            "alarms": alarms[:50], "n_alarms": len(alarms), "temps_c": temps,
            "position_drift": {n: last[n] - first[n] for n in NAMES} if first and last else None,
            "torque_before": torque, "torque_after": torque_after,
        })
        p99 = result["tick_work_ms"]["p99"]
        result["pass"] = bool(p99 is not None and p99 < 12 and not errors and not alarms and not any(torque_after.values()))
        print(json.dumps({k: v for k, v in result.items() if k not in ("read_errors", "alarms")}, indent=1), flush=True)
        print("PASS" if result["pass"] else "FAIL (see criteria: p99 tick < 12 ms, no read errors, no alarms)", flush=True)
    finally:
        bus.disconnect(disable_torque=False)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        side = "" if arm_side() == "left" else f"{arm_side()}-"
        path = ROOT / "diagnostics" / f"stream-timing-{side}{stamp}.json"
        path.write_text(json.dumps(result, indent=1) + "\n")
        print(f"Log: {path}", flush=True)


if __name__ == "__main__":
    main()
