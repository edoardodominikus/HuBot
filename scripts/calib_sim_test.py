"""Calibration pipeline test in the simulator: inject a known model error into the TRUTH arm, run the planned
sweep, fit, and compare with the truth (which only the simulator knows: TRUE camera and jaw tip errors at the
validation poses, before and after).

  MUJOCO_GL=egl PYTHONPATH=src:. python -m scripts.calib_sim_test --arm right [--plan PLAN.json]
"""

import argparse
import json
from pathlib import Path

import numpy as np

import scripts.calib_fit as cf
from scripts import (
    connected_sim as cs,  # noqa: F401  (keeps the no-hardware guard loaded)
)
from scripts.calib_plan_check import OUT, run_in_sim, sweep_model

ERROR = dict(base_mm=[6.0, -5.0, -4.0], zero_counts=[12, -20, 15, -10, 0], mount_deg=[1.0, -1.5, 0.5], mount_mm=[2.0, -3.0, 4.0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True)
    ap.add_argument("--plan", type=Path, default=None)
    ap.add_argument("--run", type=Path, default=None, help="reuse a sweep run made with the same injected error")
    a = ap.parse_args()
    plan_path = a.plan or sorted((OUT / a.arm).glob("plan_*.json"), key=lambda p: p.stat().st_mtime)[-1]
    plan = json.loads(plan_path.read_text())
    if a.run:
        res = dict(run=str(a.run))
    else:
        print("progress 1/2", flush=True)
        res, job = run_in_sim(a.arm, plan, "fit_test", ERROR, OUT / a.arm / "simtest")
        print("sweep:", {k: res[k] for k in ("stopped", "frames", "robot_s")}, "run", res["run"], flush=True)

    from demos.connected_slice import post_deal  # noqa: F401
    m0 = sweep_model(a.arm)
    t = sweep_model(a.arm)                               # the injected truth, rebuilt
    t.base = m0.base + np.asarray(ERROR["base_mm"]) / 1000
    t.zero = m0.zero + np.asarray(ERROR["zero_counts"], float)
    from scipy.spatial.transform import Rotation
    t.mount_R = Rotation.from_euler("xyz", ERROR["mount_deg"], degrees=True).as_matrix() @ m0.mount_R
    t.mount_t = m0.mount_t + np.asarray(ERROR["mount_mm"]) / 1000
    import scripts.calib_balanced as cb
    print("progress 2/2", flush=True)
    frames = cf.load_frames([Path(res["run"])])
    rep, best = cb.fit_arm(a.arm, [Path(res["run"])], progress=False, m0=m0, now=m0)

    def true_errors(m, low):
        fs = [f for f in frames if f["role"] == "validation" and bool(f["low"]) == low]
        return {k: cf.stats([np.linalg.norm(g(m, f) - g(t, f)) * 1000 for f in fs]) for k, g in
                (("camera_mm", lambda m, f: m.camera(m.q(f["raw"]))[1]), ("jaw_tip_mm", lambda m, f: m.tip(m.q(f["raw"]))))}
    rep["TRUE"] = {n: dict(high=true_errors(m, False), low=true_errors(m, True)) for n, m in (("before", m0), ("after", best))}
    print(json.dumps(dict(best=rep["best"], recommend=rep["recommend_install"], why=rep["not_recommended_because"], data=rep["data"],
                          before=rep["models"]["now"], after={k: v for k, v in rep["models"][rep["best"]].items() if k != "params"},
                          TRUE=rep["TRUE"]), indent=1, default=float))
    print("injected:", ERROR)
    (OUT / a.arm / "simtest").mkdir(parents=True, exist_ok=True)
    (OUT / a.arm / "simtest" / "report.json").write_text(json.dumps(dict(injected=ERROR, plan=str(plan_path), **rep), indent=1, default=float))


if __name__ == "__main__":
    main()
