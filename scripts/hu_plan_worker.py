"""hu_push.plan_slot in a process of its own, for a running hu job (2026-12-16).

Inside the dashboard the camera and YOLO threads slowed one push plan from 1 to 3 s to 20 to 40 s (Python runs one
thread at a time). The first real left dry run sat for two minutes before torque, and the same plans also run above
every tile with the arm holding. Arm models only: no motors, no cameras."""

import json
import os
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
START_S, PLAN_S = 60.0, 60.0
MATCH_MM = 0.01


class WorkerError(RuntimeError):
    """The planning process did not start, does not use the same arm models, died or took too long."""


def fingerprint(model, avoid, q):
    """Numbers that differ when the two processes do not use the same arm models."""
    q = np.asarray(q, float)
    out = [*(model.tip(q) * 1000), *(model.finger_dir(q) * 100)]
    if avoid is not None:
        out.append(min(avoid.clearance_mm(q)[0], 1000.0))
    return [float(v) for v in out]


class SlotPlans:
    """Finished tile plans on disk (2026-12-17: the same 17 plans took 13 to 16 s before every run). The key changes with
    the arm models, the reviewed ranges, where the other arm is and any code a plan runs, so an old one never fits."""

    def __init__(self, model, other, here, folder=ROOT / "outputs/hu_slot_plans"):
        self.file, self.plans = Path(folder) / f"{model.arm}.json", {}
        try:
            from scripts import hu_offline_plan
            self.base = hu_offline_plan.key([model.arm, np.asarray(model.base, float).tolist(), other, here,
                                             {j: [float(v) for v in r] for j, r in model.ranges.items()}])
            d = json.loads(self.file.read_text())
            if d["base"] == self.base:
                self.plans = d["plans"]
        except (OSError, ValueError, KeyError, TypeError):
            pass

    def get(self, msg):
        return self.plans.get(json.dumps(msg, sort_keys=True))

    def put(self, msg, plan):
        self.plans[json.dumps(msg, sort_keys=True)] = plan
        try:
            self.file.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.file.with_suffix(".tmp")
            tmp.write_text(json.dumps(dict(base=self.base, plans=self.plans)))
            tmp.replace(self.file)
        except OSError:
            pass                     # only costs the next run the calculation


class PlanWorker:
    """plan(...) answers like hu_push.plan_slot (same result, ValueError with the same reason)."""
    remember = False                 # True: plans are kept on disk (hu_push sets it for the plans before torque)

    def __init__(self, model, avoid, seed, stopped=lambda: False):
        self.stopped, self.replies = stopped, queue.Queue()
        self.p = subprocess.Popen([sys.executable, "-m", "scripts.hu_plan_worker"], cwd=ROOT, text=True, bufsize=1,
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  env=dict(os.environ, PYTHONPATH=f"{ROOT / 'src'}:{ROOT}", OMP_NUM_THREADS="1",
                                           OPENBLAS_NUM_THREADS="1"))
        threading.Thread(target=self._read, daemon=True).start()
        try:
            other = None if avoid is None else dict(arm=avoid.other_model.arm, base=avoid.other_model.base.tolist(),
                                                    raw={k: int(v) for k, v in avoid.other_raw.items()})
            there = self._ask(dict(arm=model.arm, base=np.asarray(model.base, float).tolist(), other=other,
                                   q=np.asarray(seed, float).tolist()), START_S)["fingerprint"]
            here = fingerprint(model, avoid, seed)
            if len(here) != len(there) or np.abs(np.subtract(here, there)).max() > MATCH_MM:
                raise WorkerError("the planning process does not use the same arm model (restart the dashboard)")
            self.slot_plans = SlotPlans(model, other, here)
        except BaseException:
            self.close()
            raise

    def _read(self):
        for line in self.p.stdout:
            self.replies.put(line)
        self.replies.put(None)

    def _ask(self, msg, limit_s):
        try:
            self.p.stdin.write(json.dumps(msg) + "\n")
            self.p.stdin.flush()
        except (OSError, ValueError) as exc:
            raise WorkerError(f"the planning process has ended ({type(exc).__name__})") from None
        end = time.monotonic() + limit_s
        while True:
            if self.stopped():
                self.close()
                raise WorkerError("stop pressed")
            try:
                line = self.replies.get(timeout=0.1)
            except queue.Empty:
                if time.monotonic() > end:
                    self.close()
                    raise WorkerError(f"the planning process did not answer in {limit_s:.0f} s") from None
                continue
            if line is None:
                raise WorkerError("the planning process has ended (see the terminal for its message)")
            r = json.loads(line)
            if "failed" in r:
                raise WorkerError(f"the planning process failed: {r['failed']}")
            return r

    def plan(self, xy_mm, seed, jaw, room, lying):
        msg = dict(xy=np.asarray(xy_mm, float).tolist(), seed=np.asarray(seed, float).tolist(), jaw=jaw,
                   room=[float(v) for v in room], lying=[float(v) for v in lying])
        p = self.slot_plans.get(msg) if self.remember else None
        if p is None:
            r = self._ask(msg, PLAN_S)
            if "refused" in r:
                raise ValueError(r["refused"])
            p = r["plan"]
            if self.remember:
                self.slot_plans.put(msg, p)
        return dict(p, q=[np.array(q, float) for q in p["q"]], room=tuple(p["room"]), lying=tuple(p["lying"]))

    def compute(self, job, r):
        """A hu_fast trajectory job (hu_fast.JOBS). ValueError: the push can not be planned."""
        d = self._ask(dict(job=job, r=r), PLAN_S)
        if "refused" in d:
            raise ValueError(d["refused"])
        return d["done"]

    def close(self):
        if self.p.poll() is None:
            self.p.kill()          # our own calculation, no motors
        self.p.wait()


def main():
    replies, sys.stdout = sys.stdout, sys.stderr       # nothing else may write between the answers
    from scripts import hu_push
    from scripts.real_arm_model import RealArmModel
    plain = lambda v: v.tolist() if hasattr(v, "tolist") else str(v)

    def answer(d):
        replies.write(json.dumps(d, default=plain) + "\n")
        replies.flush()

    def arm_model(arm, base):
        m = RealArmModel(arm=arm)
        m.base = np.asarray(base, float)
        return m

    model = avoid = None
    for line in sys.stdin:
        r = json.loads(line)
        try:
            if model is None:
                o = r["other"]
                model = arm_model(r["arm"], r["base"])
                avoid = None if o is None else hu_push.OtherArm(model, arm_model(o["arm"], o["base"]), o["raw"])
                answer(dict(fingerprint=fingerprint(model, avoid, r["q"])))
                continue
            if "job" in r:
                from scripts import hu_fast
                answer(dict(done=hu_fast.JOBS[r["job"]](model, avoid, r["r"])))
                continue
            answer(dict(plan=hu_push.plan_slot(model, np.array(r["xy"]), np.array(r["seed"]), r["jaw"], avoid=avoid,
                                               room=tuple(r["room"]), lying=tuple(r["lying"]))))
        except ValueError as exc:
            answer(dict(refused=str(exc)) if model is not None and ("xy" in r or "job" in r) else dict(failed=str(exc)))
        except Exception as exc:
            answer(dict(failed=f"{type(exc).__name__}: {exc}"))


if __name__ == "__main__":
    main()
