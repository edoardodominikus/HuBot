"""Read both arms where they stand now (torque off, nothing moves) and check them as the rest position.

Per arm: every joint against the approved range (motion.json) and the calibrated travel, and the straight path from
here to the first waypoint (hover_test) against the table. It writes only a report under outputs/integration.
It uses the workspace's scripts/joint_stream.py, which refuses to read unless torque is off on all six motors.

    .venv/bin/python scripts/check_rest_pose.py            # both arms
    .venv/bin/python scripts/check_rest_pose.py --arm left
"""

import argparse
import json
import os
import signal
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [p for p in (str(ROOT), str(ROOT / "src")) if p not in sys.path]

WS = Path(os.environ.get("SO101_HARDWARE", ROOT / "hardware"))
MOTION = {"left": "configs/motion.json", "right": "configs/right/motion.json"}
READ_TIMEOUT_S = 15.0  # a stuck bus must not keep the caller waiting
MARGIN_RAW = 15      # a limp arm sags a few counts between runs


def read_arm(arm, samples=10):
    """Median raw position per joint from joint_stream.py (read only, torque must be off)."""
    p = subprocess.Popen(["./scripts/run.sh", "python", "scripts/joint_stream.py", "--arm", arm], cwd=WS, text=True,
                         stdin=subprocess.PIPE, stdout=subprocess.PIPE, start_new_session=True)
    rows, error, late = [], None, threading.Event()

    def give_up():
        late.set()
        try:
            os.killpg(p.pid, signal.SIGTERM)      # our own reader and its children; it never moves anything
        except (ProcessLookupError, AttributeError):
            pass
    timer = threading.Timer(READ_TIMEOUT_S, give_up)
    timer.start()
    try:
        for line in p.stdout:
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "error" in r:
                error = r["error"]
                break
            if "raw" in r:
                rows.append(r["raw"])
            if len(rows) >= samples:
                break
    finally:
        timer.cancel()
        try:
            p.stdin.close()      # the reader's stop signal
        except OSError:
            pass
        try:
            p.wait(timeout=5)
        except subprocess.TimeoutExpired:
            p.terminate()
            p.wait()
    if late.is_set():
        raise RuntimeError(f"no answer in {READ_TIMEOUT_S:.0f} s (is the arm powered and plugged in?)")
    if error or not rows:
        raise RuntimeError(error or "no reading (is the arm powered and plugged in?)")
    spread = max(max(r[j] for r in rows) - min(r[j] for r in rows) for j in rows[0])
    if spread > 12:
        raise RuntimeError(f"the arm was moving while it was read ({spread} counts). Let it rest and run this again")
    return {j: int(statistics.median(r[j] for r in rows)) for j in rows[0]}


def judge(raw, approved, travel):
    """{joint: dict(raw, approved, travel, state, proposed)}. proposed: the smallest range that includes raw."""
    out = {}
    for j, v in raw.items():
        (lo, hi), (a, b) = approved[j], travel[j]
        row = dict(raw=v, approved=[lo, hi], travel=[a, b], state="ok", proposed=None)
        if not a <= v <= b:
            row["state"] = "beyond the calibrated travel"
        elif not lo <= v <= hi:
            row["state"] = "outside the approved range"
            row["proposed"] = [max(a, min(lo, v - MARGIN_RAW)), min(b, max(hi, v + MARGIN_RAW))]
        out[j] = row
    return out


def path_check(arm, raw):
    from scripts import grasp_tile as gt
    from scripts.real_arm_model import RealArmModel
    model = RealArmModel(arm=arm)
    hover = json.loads((WS / gt.POSES_BY_ARM[arm]).read_text())["hover_test"]["raw"]
    tip, link = model.path_minima(model.q(raw), model.q(hover))
    ok = tip * 1000 >= gt.MIN_TIP_PATH_MM - 1 and link * 1000 >= gt.MIN_LINK_PATH_MM
    return dict(ok=bool(ok), tip_mm=round(tip * 1000), link_mm=round(link * 1000),
                need_tip_mm=gt.MIN_TIP_PATH_MM, need_link_mm=gt.MIN_LINK_PATH_MM)


def check(arm, raw):
    cfg = json.loads((WS / MOTION[arm]).read_text())
    cal = json.loads((WS / cfg["calibration_file"]).read_text())
    joints = judge(raw, cfg["validated_ranges_raw"], {j: (c["range_min"], c["range_max"]) for j, c in cal.items()})
    return dict(joints=joints, path=path_check(arm, raw))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", choices=("left", "right"))
    a = ap.parse_args()
    busy = subprocess.run(["pgrep", "-af", r"arm_server\.py|joint_stream\.py|play_table\.py|run_calibration\.py"],
                          capture_output=True, text=True).stdout.strip()
    if busy:
        sys.exit("Close this first, it may be using the motors:\n" + busy)
    report = dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), arms={})
    for arm in (a.arm,) if a.arm else ("left", "right"):
        print(f"\n{arm.upper()} arm (read only)")
        try:
            r = report["arms"][arm] = check(arm, read_arm(arm))
        except Exception as exc:  # noqa: BLE001  one arm failing must not hide the other
            report["arms"][arm] = dict(error=str(exc))
            print("  NOT READ:", exc)
            continue
        for j, v in r["joints"].items():
            print(f"  {j:14s} {v['raw']:5d}   approved {v['approved']}   calibrated {v['travel']}   {v['state']}"
                  + (f", needs {v['proposed']}" if v["proposed"] else ""))
        p = r["path"]
        print(f"  path to the first waypoint: {'ok' if p['ok'] else 'TOO LOW'} (jaw tip {p['tip_mm']} mm, "
              f"links {p['link_mm']} mm above the table)")
    out = ROOT / "outputs/integration" / f"rest_pose_{time.strftime('%Y%m%d-%H%M%S')}.json"
    out.write_text(json.dumps(report, indent=1))
    print("\nSaved", out)


if __name__ == "__main__":
    main()
