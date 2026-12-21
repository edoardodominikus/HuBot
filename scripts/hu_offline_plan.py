"""The hu reveal plan (hu_push.plan_report, about 100 s) in a process of its own, with a disk cache (2026-12-16).

In the dashboard's own process it slowed the camera and depth updates. Arm models only: no motors, no cameras."""

import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCES = ("hu_push.py", "real_arm_model.py", "grasp_tile.py", "layout_target.py", "hu_offline_plan.py",
           "dual_hu_plan.py")
KEEP = ("left", "right", "helper", "marginal", "reasons", "message", "first", "order")
TIMEOUT_S = 600


def key(parts):
    """Changes with the arm models (parts) and with any code the plan runs."""
    code = [hashlib.sha256((ROOT / "scripts" / f).read_bytes()).hexdigest() for f in SOURCES]
    return hashlib.sha256(json.dumps([parts, code], sort_keys=True).encode()).hexdigest()


def cached(file, k):
    try:
        d = json.loads(Path(file).read_text())
        return d["plan"] if d["key"] == k else None
    except (OSError, ValueError, KeyError, TypeError):
        return None


def run(slots, bases, started=lambda p: None, both=False):
    """Plan in a child process. bases: {arm: [x, y, z] metres}, as WebMotion._model set them. both: also the push
    orders for both arms at once (dual_hu_plan.parallel_plan, about 100 s more), as plan["both"]."""
    p = subprocess.Popen([sys.executable, "-m", "scripts.hu_offline_plan"], cwd=ROOT, text=True,
                         stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                         env=dict(os.environ, PYTHONPATH=f"{ROOT / 'src'}:{ROOT}", OMP_NUM_THREADS="1",
                                  OPENBLAS_NUM_THREADS="1"))
    started(p)
    try:
        out, err = p.communicate(json.dumps(dict(slots=slots, bases=bases, both=bool(both))),
                                 timeout=TIMEOUT_S * (2 if both else 1))
    except subprocess.TimeoutExpired:
        p.kill()
        p.communicate()
        raise RuntimeError(f"the plan took over {TIMEOUT_S} s") from None
    if p.returncode:
        raise RuntimeError((err.strip().splitlines() or [f"exit {p.returncode}"])[-1][:300])
    return json.loads(out.splitlines()[-1])


def store(file, k, plan, seconds):
    try:
        tmp = Path(file).with_suffix(".tmp")
        tmp.write_text(json.dumps(dict(key=k, plan=plan, seconds=round(seconds),
                                       time=time.strftime("%Y-%m-%d %H:%M:%S"))))
        tmp.replace(file)
    except OSError:
        pass       # only costs the next start the calculation


def main():
    import numpy as np

    from scripts import grasp_tile as gt
    from scripts import hu_push
    os.nice(5)
    q = json.loads(sys.stdin.read())
    models = {}
    for arm, base in q["bases"].items():
        models[arm] = gt.RealArmModel(arm=arm)
        models[arm].base = np.asarray(base, float)
    plan = hu_push.plan_report(models, q["slots"], parked=True)
    reach = {a: {k: {kk: r[kk] for kk in ("ok", "robust", "tilt_deg", "why")} for k, r in plan["reach"][a].items()}
             for a in models}
    plain = lambda v: v.item() if hasattr(v, "item") else str(v)
    out = dict({k: plan[k] for k in KEEP}, reach=reach)
    if q.get("both"):
        from scripts import dual_hu_plan
        try:
            orders, door, door_block, note = dual_hu_plan.both_plan(plan, models, q["slots"])
            out["both"] = dict(orders=orders, door=door, door_block=door_block, gap_slots=dual_hu_plan.GAP_SLOTS,
                               note=note)
        except ValueError as exc:     # shown to the operator; the one arm plan stays usable
            out["both"] = dict(error=str(exc))
    print(json.dumps(out, default=plain))


if __name__ == "__main__":
    main()
