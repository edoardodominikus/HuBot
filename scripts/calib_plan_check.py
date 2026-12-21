"""Make a calibration sweep plan for one arm and check it in the simulator before any real motion.

  MUJOCO_GL=egl PYTHONPATH=src:. python -m scripts.calib_plan_check --arm right

1. plan_poses() on the arm model the real sweep uses (installed joint map with its own fitted base).
2. The whole sweep runs in scripts/connected_sim.py with the post-deal table (walls, racks, the other arm at
   rest) under several deliberate model errors (base shifts, joint zero errors) so the swept paths keep their
   clearance even with today's 8 to 16 mm model error. Any contact or refusal fails the plan.
3. In the error-free run every pose's wrist frame is checked for enough visible printed layout.
Writes outputs/calibration/<arm>/plan_<sha>.json (with the review) and a preview video. The physical sweep
refuses a plan without a passed review or one changed after review.
"""

import argparse
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from scripts import connected_sim as cs

if str(cs.ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(cs.ROOT / "scripts"))   # real_arm_model, as grasp_tile imports it

OUT = cs.ROOT / "outputs/calibration"
VARIANTS = {   # deliberate TRUTH errors the plan must survive (BELIEF = installed model)
    "nominal": {},
    "base+x": dict(base_mm=[12, 0, -6]),
    "base-x": dict(base_mm=[-12, 0, -6]),
    "base+y": dict(base_mm=[0, 15, -6]),      # left: map and survey disagree by 15 mm in y
    "base-y": dict(base_mm=[0, -15, -6]),
    "zeros_a": dict(zero_counts=[15, 25, -25, 20, 0], base_mm=[0, 0, -6]),
    "zeros_b": dict(zero_counts=[-15, -25, 25, -20, 0], base_mm=[0, 0, -6]),
    # 2026-12-17 evening: the right arm's wrist corrections fit a 4.3 deg turn about its base (about 49 pan counts)
    # plus (4, 3) mm. Its sign in pan counts is not known, so both
    "pan+50": dict(zero_counts=[50, 0, 0, 0, 0], base_mm=[4, 3, -6]),
    "pan-50": dict(zero_counts=[-50, 0, 0, 0, 0], base_mm=[4, 3, -6]),
}


def sweep_model(arm):
    """The model the real sweep uses: installed joint map with its own fitted base (a consistent set)."""
    from real_arm_model import RealArmModel
    return RealArmModel(arm=arm)


def run_in_sim(arm, plan, variant, err, out, video=False, start_at=0):
    from demos.connected_slice import post_deal
    sim = cs.ConnectedSim(post_deal(0), truth_error={arm: err} if err else None, out=out / variant, video_dt=0.5)
    cs.set_active(sim)                                  # hardware guard before the motion classes are used
    model = sweep_model(arm)
    sim.belief[arm] = model                             # the sweep plans with the installed model
    truth = sim.truth[arm]
    truth.base = model.base + np.asarray(err.get("base_mm", [0, 0, 0]), float) / 1000
    truth.zero = model.zero + np.asarray(err.get("zero_counts", [0] * 5), float)
    truth.mount_R, truth.mount_t = model.mount_R.copy(), model.mount_t.copy()
    if err.get("mount_deg"):
        from scipy.spatial.transform import Rotation
        truth.mount_R = Rotation.from_euler("xyz", err["mount_deg"], degrees=True).as_matrix() @ truth.mount_R
    if err.get("mount_mm"):
        truth.mount_t = truth.mount_t + np.asarray(err["mount_mm"], float) / 1000
    sim.apply()
    import scripts.calib_sweep as csw
    args = SimpleNamespace(dry_run=True, auto=True, arm=arm, selected=None, place_mm=None, tile_width=22.0,
                           start_at=start_at)
    job = csw.CalibSweep(args, model, (cs.SimFeed(sim, "overhead"), cs.SimFeed(sim, arm)), plan)
    job.keys.put("c")
    for k in ("h", "h", "r"):
        job.keys.put(k)
    t0 = time.time()
    job.run()
    statuses = [e["status"] for e in job.events if "status" in e]
    stopped = next((s for s in statuses if s.startswith("STOPPED")), None)
    frames = [e["frame"] for e in job.events if "frame" in e]
    res = dict(variant=variant, error=err, stopped=stopped, disturbed=sim.disturbed, frames=len(frames),
               robot_s=round(sim.clock, 1), wall_s=round(time.time() - t0, 1), run=str(job.out))
    if video:
        res["video"] = str(sim.write_video(out / f"preview_{arm}.mp4"))
    return res, job


def visibility(job, arm):
    """Printed layout points seen per calibration frame (layout_register), with the error-free model."""
    import cv2

    from scripts import layout_register as lr
    model = job.model
    rows = []
    for e in job.events:
        if "frame" not in e or not e["frame"]["purpose"].startswith("cal"):
            continue
        f = e["frame"]
        q = model.q(f["q_raw"])
        from scripts.calib_sweep import look_at
        P, h, tilt = look_at(model, q)
        frame = cv2.imread(str(Path(job.out) / f["file"]))
        reg = lr.register(model, frame, q, np.asarray(P, float))
        best = reg["hypotheses"][0] if reg["hypotheses"] else None
        rows.append(dict(seq=f["seq"], purpose=f["purpose"], points=None if best is None else best[4],
                         shift=None if best is None else [round(best[2], 1), round(best[3], 1)]))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=("left", "right"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--mode", choices=("sheet", "marker", "lowmix"), default="lowmix",
                    help="marker (default since 2026-12-15): every pose sees the ArUco marker; sheet: the first design")
    ap.add_argument("--variants", nargs="*", default=list(VARIANTS))
    ap.add_argument("--start-at", type=int, default=0, help="with --one: test a resumed sweep")
    ap.add_argument("--one", nargs=3, metavar=("PLAN_DRAFT", "VARIANT", "RESULT"), default=None,
                    help="internal: run one variant in this process and write its result")
    a = ap.parse_args()
    if a.start_at and not a.one:
        ap.error("--start-at is only for --one")
    if a.one:          # each variant in its own process: a simulator's renderers are only freed at exit
        draft, v, result = a.one
        plan = json.loads(Path(draft).read_text())
        if a.start_at:
            print("progress 1/1", flush=True)
        res, job = run_in_sim(a.arm, plan, v, VARIANTS[v], OUT / a.arm / ("sim_resume" if a.start_at else "sim"),
                              video=(v == "nominal" and not a.start_at), start_at=a.start_at)
        if a.start_at:
            print({k: res[k] for k in ("stopped", "disturbed", "frames", "robot_s")}, flush=True)
        if v == "nominal":
            res["visibility"] = visibility(job, a.arm)
        Path(result).write_text(json.dumps(res, default=float))
        return
    out = OUT / a.arm
    out.mkdir(parents=True, exist_ok=True)
    import scripts.calib_sweep as csw
    from scripts import grasp_tile as gt
    from scripts.layout_target import WALL
    model = sweep_model(a.arm)
    survey = json.loads(cs.SURVEY_JSON.read_text())
    bases = [np.asarray(v["nominal_table_from_base"], float)[:2, 3] for v in survey["arms"].values()]
    own = np.asarray(survey["arms"][a.arm]["nominal_table_from_base"], float)[:2, 3]
    walls = [np.asarray(xy, float) for k, (xy, _) in WALL.items()
             if np.linalg.norm(np.asarray(xy) - own) < np.linalg.norm(np.asarray(xy) - [b for b in bases if not np.allclose(b, own)][0])]
    hard = [c for k, c in cs.CELLS.items() if k[0] in "WHLRF" and k[1:].isdigit()]   # walls and racks
    if a.mode == "lowmix":
        rack = [c for k, c in cs.CELLS.items() if k[0] == "H" and k[1:].isdigit()]
        hover = json.loads((gt.WS / gt.POSES_BY_ARM[a.arm]).read_text())["hover_test"]["raw"]
        poses = csw.plan_lowmix_poses(model, a.arm, hard_cells=hard, bases_mm=bases, seed=a.seed, rack_cells=rack, hover_raw=hover)
    elif a.mode == "marker":
        poses = csw.plan_marker_poses(model, a.arm, seed=a.seed, bases_mm=bases)
    else:
        poses = csw.plan_poses(model, a.arm, seed=a.seed, wall_xy_mm=walls, bases_mm=bases)
    ident = gt.calibration_identity(model, survey.get("calibration"))
    plan = csw.plan_record(a.arm, poses, ident, notes=dict(mode=a.mode, variants=a.variants, min_body_mm=csw.MIN_BODY_MM,
                                                            min_link_mm=csw.MIN_LINK_MM, min_path_tip_mm=csw.MIN_PATH_TIP_MM))
    print(f"{a.arm}: {len(poses)} poses ({sum(p['role'] == 'train' for p in poses)} train, "
          f"{sum(p['role'] == 'validation' for p in poses)} validation, {sum(p['role'] == 'repeat' for p in poses)} repeats)",
          flush=True)
    results, vis = [], None
    import subprocess
    draft = out / "plan_draft.json"
    draft.write_text(json.dumps(plan, default=float))
    for k, v in enumerate(a.variants, 1):
        print(f"progress {k}/{len(a.variants)}", flush=True)
        result = out / f"variant_{v}.json"
        result.unlink(missing_ok=True)
        rc = subprocess.run([sys.executable, "-u", "-m", "scripts.calib_plan_check", "--arm", a.arm,
                             "--one", str(draft), v, str(result)], cwd=cs.ROOT).returncode
        res = json.loads(result.read_text()) if result.exists() else dict(variant=v, stopped=f"child exited {rc}",
                                                                          disturbed=[], frames=0, robot_s=None)
        vis = res.pop("visibility", vis)
        print(f"  {v:8s} stopped={res['stopped']} disturbed={len(res['disturbed'])} frames={res['frames']} "
              f"robot {res['robot_s']} s", flush=True)
        results.append(res)
    weak = [r for r in vis or [] if (r["points"] or 0) < 150]
    ok = all(r["stopped"] is None and not r["disturbed"] and r["frames"] >= len(poses) for r in results) and len(weak) <= 2
    plan["review"] = dict(ok=bool(ok), time=time.strftime("%Y-%m-%d %H:%M:%S"), variants=results, visibility=vis,
                          weak_frames=len(weak))
    path = out / f"plan_{plan['sha256'][:12]}.json"
    path.write_text(json.dumps(plan, indent=1, default=float) + "\n")
    print(json.dumps(dict(plan=str(path), ok=ok, weak_frames=len(weak),
                          robot_s=next((r["robot_s"] for r in results if r["variant"] == "nominal"), None),
                          video=next((r.get("video") for r in results if r.get("video")), None)), indent=1))


if __name__ == "__main__":
    main()
