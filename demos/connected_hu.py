"""Hu reveal on the simulated connected wall table (2026-12-15): both arms push the hand face up, one at a time.

The real code runs unchanged against the simulator: scripts/hu_push.py plans and splits the hand between the
arms from the belief arm models (plan_report), then HuPush runs for the LEFT arm and, after it is back at rest,
for the RIGHT arm (each through connected_sim.SimArmClient, the wrist registration on the simulated wrist
camera). With --yolo the overhead render after the reveal goes through the HuBot YOLO detector
(projects/vision/weights) and verify_faces says which slots show a face up tile. Simulator truth is used only
for the score.

  MUJOCO_GL=egl PYTHONPATH=src:. .venv/bin/python -m demos.connected_hu [--error-mm -11 0 0]
  tspgpu -L connected-hu bash jobs/connected_hu.sh --yolo           # with the YOLO check (inference: queued)

Score: every hand tile face up and lying where the push should leave it, no other tile moved, no stop.
"""

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

from demos.connected_slice import post_deal
from scripts import connected_sim as cs

WEIGHTS = cs.ROOT / "projects/vision/weights/hubot_with_real3_1280.pt"
LAND_TOL_MM = 12.0


PROGRESS = dict(done=0, total=1)


def progress():
    """Overall job progress for the queue dashboard (one unit per slot, one for the YOLO check)."""
    PROGRESS["done"] += 1
    print(f"progress {PROGRESS['done']}/{PROGRESS['total']}", flush=True)


def run_arm(sim, arm, slots, hand, *, dry=False, jaw="free", down=(), parked=False, order=None):
    cs.set_active(sim)
    from scripts import hu_push

    job = hu_push.HuPush(hu_push.args_for(arm, slots, hand=hand, down=down, dry_run=dry, auto=True, jaw=jaw,
                                           order=order),
                         sim.belief[arm], None, (cs.SimFeed(sim, "overhead"), cs.SimFeed(sim, arm)))
    job.on_slot = lambda k: progress()
    other = "right" if arm == "left" else "left"
    job.avoid = hu_push.OtherArm(sim.belief[arm], sim.belief[other], dict(sim.raw[other]))
    job.own_process = True       # as the website runs it
    if parked:
        job.other_place = "parked (base turned away)"

    def answer(prompt, keys):
        return next((k for k in ("c", "h", "r") if k in keys), None)

    t0, r0 = time.time(), sim.clock
    cs.operate(job, answer)
    statuses = [e["status"] for e in job.events if "status" in e]
    return job, dict(arm=arm, slots=slots, pushed=job.pushed, skipped=job.skipped, empty=job.empty,
                     completed=job.completed, run=str(job.out),
                     stopped=next((s for s in statuses if s.startswith("STOPPED")), None),
                     registration=job.registration, robot_s=round(sim.clock - r0, 1), wall_s=round(time.time() - t0, 1))


def park_arm(sim, arm, to):
    """Turn the arm's folded base away (to='park') or back ('rest') with hu_push.ParkArm, the real code."""
    cs.set_active(sim)
    from types import SimpleNamespace

    from scripts import hu_push

    job = hu_push.ParkArm(SimpleNamespace(dry_run=False, grasp=False, arm=arm, auto=True, to=to,
                                          tile_width=14.0, open_raw=None), sim.belief[arm], None,
                          (cs.SimFeed(sim, "overhead"), cs.SimFeed(sim, arm)))
    other = "right" if arm == "left" else "left"
    job.avoid = hu_push.OtherArm(sim.belief[arm], sim.belief[other], dict(sim.raw[other]))
    cs.operate(job, lambda prompt, keys: next((k for k in ("c", "h", "r") if k in keys), None))
    progress()
    statuses = [e["status"] for e in job.events if "status" in e]
    return dict(arm=arm, park=to, completed=job.completed, final_raw=job.final_raw, run=str(job.out),
                stopped=next((s for s in statuses if s.startswith("STOPPED")), None))


def yolo_check(sim, slots, out):
    from scripts.hu_push import verify_faces
    from xlerobot_mahjong.yolo import YoloPerception

    img = sim.render("overhead")
    cv2.imwrite(str(out / "after_overhead.png"), img)
    import torch
    yolo = YoloPerception(WEIGHTS, device="0" if torch.cuda.is_available() else "cpu", confidence=0.25,
                          image_size=1280, agnostic_nms=True)
    dets = [(d.tile_type, d.confidence, d.box) for d in yolo.observe(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))]
    res = verify_faces(dets, lambda p: sim.overhead_survey.project([p]), slots)
    for k, r in res.items():
        r["truth"] = sim.tile_specs[sim.tile_index(k)]["identity"]
        r["face_correct"] = r["face"] == r["truth"]
    vis = img.copy()
    for name, conf, b in dets:
        cv2.rectangle(vis, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (0, 200, 0), 1)
        cv2.putText(vis, name, (int(b[0]), int(b[1]) - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
    for k, r in res.items():
        u, v = map(int, r["pixel"])
        cv2.circle(vis, (u, v), 5, (0, 255, 0) if r["revealed"] else (0, 0, 255), 2)
    cv2.imwrite(str(out / "after_yolo.png"), vis)
    return dict(weights=WEIGHTS.name, detections=len(dets), slots=res,
                revealed=sum(r["revealed"] for r in res.values()),
                faces_correct=sum(bool(r["face_correct"]) for r in res.values()))


def _half_width_mm(facing_deg):
    """Half of a standing tile's footprint along the row (22 mm face, 14 mm deep), turned by facing."""
    r = np.deg2rad(facing_deg - round(facing_deg / 90) * 90)
    return 11 * abs(np.cos(r)) + 7 * abs(np.sin(r))


def separate_hand(tiles, hand, gap_mm=0.3):
    """Random jitter can put two neighbouring hand tiles inside each other, which no real table can do.
    Push such pairs apart along the row until they are at most touching (gap_mm)."""
    row = sorted((t for t in tiles if t["name"] in hand), key=lambda t: float(t["xy"][1]))
    for _ in range(50):
        worst = 0.0
        for a, b in zip(row, row[1:]):
            gap = float(b["xy"][1] - a["xy"][1]) - _half_width_mm(a["facing"]) - _half_width_mm(b["facing"])
            if gap < gap_mm:
                d = (gap_mm - gap) / 2
                a["xy"] = np.asarray(a["xy"], float) - [0.0, d]
                b["xy"] = np.asarray(b["xy"], float) + [0.0, d]
                worst = max(worst, gap_mm - gap)
        if worst < 0.01:
            return


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--error-mm", type=float, nargs=3, default=None, help="right arm TRUE base minus believed, mm")
    ap.add_argument("--left-error-mm", type=float, nargs=3, default=None)
    ap.add_argument("--jaw", default="free", choices=("free", "x", "y"))
    ap.add_argument("--dry", action="store_true", help="dry run: visit and register above each slot, no push")
    ap.add_argument("--only", choices=("left", "right"), default=None, help="run one arm's share only")
    ap.add_argument("--slots", nargs="*", default=None, help="hand slots (default H03 to H17)")
    ap.add_argument("--yolo", action="store_true", help="check the faces with the overhead YOLO afterwards")
    ap.add_argument("--video-dt", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--jitter-mm", type=float, default=0.0,
                    help="hand tiles placed by hand: random offset up to this along the row (and half across it)")
    ap.add_argument("--jitter-deg", type=float, default=0.0, help="... and random turn up to this")
    ap.add_argument("--push-past", type=float, default=None, help="override hu_push.PUSH_PAST_MM (what-if)")
    ap.add_argument("--park", action="store_true",
                    help="user's sequence (12-16): park the right arm, left pushes, park the left arm, right pushes, "
                         "both back to rest")
    ap.add_argument("--sag", action="store_true", help="the arms stop short of their goals like the real ones (SAG_RAW)")
    ap.add_argument("--packed", type=float, default=None,
                    help="hand tiles pushed together this far apart (mm, real 22.3) from H01 on, instead of the printed 23")
    ap.add_argument("--missing", nargs="*", default=[], help="hand slots with no tile (real 12-16: H17)")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--out", type=Path, default=cs.OUT / "hu")
    a = ap.parse_args()
    from scripts import hu_push

    hand = list(a.slots or hu_push.HAND_SLOTS)
    err = {}
    if a.error_mm:
        err["right"] = dict(base_mm=a.error_mm)
    if a.left_error_mm:
        err["left"] = dict(base_mm=a.left_error_mm)
    tag = a.tag or ("dry" if a.dry else "push") + f"_{a.jaw}" + ("_err" if err else "") + (f"_{a.only}" if a.only else "") + \
        (f"_{cs.layout_variant.name()}" if cs.layout_variant.name() else "")
    if a.push_past is not None:
        hu_push.PUSH_PAST_MM = a.push_past
    present = [k for k in hand if k not in a.missing]      # the robot still believes the whole hand stands
    tiles = post_deal(a.seed, hand=tuple(present))
    if a.packed:
        y1 = float(hu_push.slot_xy("H01")[1])
        for t in tiles:
            if t["name"] in present:
                t["xy"] = np.asarray(t["xy"], float)
                t["xy"][1] = y1 + (hu_push.slot_no(t["name"]) - 1) * a.packed
        tag += f"_packed{a.packed:g}"
    if a.missing:
        tag += "_miss" + "".join(a.missing)
    if a.sag:
        tag += "_sag"
    if a.jitter_mm or a.jitter_deg:
        rng = np.random.default_rng(a.seed)
        for t in tiles:
            if t["name"] in hand:
                t["xy"] = np.asarray(t["xy"], float) + [rng.uniform(-0.5, 0.5) * a.jitter_mm,
                                                        rng.uniform(-1, 1) * a.jitter_mm]
                t["facing"] = t["facing"] + rng.uniform(-1, 1) * a.jitter_deg
        separate_hand(tiles, hand)
        tag += f"_jit{a.jitter_mm:g}_{a.jitter_deg:g}_s{a.seed}"
    if a.push_past is not None:
        tag += f"_past{a.push_past:g}"
    if a.park and not a.tag:
        tag += "_park"
    sim = cs.ConnectedSim(tiles, truth_error=err or None, out=a.out / tag,
                          video_dt=a.video_dt, tip_physics=True)
    sim.sag = cs.SAG_RAW if a.sag else None
    cs.set_active(sim)
    before = {n: sim.tile_state(i) for i, n in enumerate(sim.tile_names)}
    t0 = time.time()
    plan = hu_push.plan_report(sim.belief, hand, a.jaw, parked=a.park)
    sim.note(f"plan: left {plan['left']}, right {plan['right']}, helper {plan['helper']}")
    if plan["message"]:
        sim.note("OPERATOR: " + plan["message"])
        for k in plan["helper"]:          # the scripted operator does it, before either arm starts
            if k not in present:
                continue
            i = sim.tile_index(k)
            xy = np.asarray(before[k]["xyz_mm"][:2], float) + hu_push.PUSH_DIR * hu_push.LAND_MM
            sim.set_tile(i, *sim.spec_pose(dict(pose="up", yaw=0.0, xy=xy)))
        sim.apply()
    report = dict(hand=hand, truth_error=err or None, jaw=a.jaw, dry=a.dry,
                  plan={k: plan[k] for k in ("left", "right", "helper", "marginal", "reasons", "message")},
                  reach=plan["reach"], plan_s=round(time.time() - t0, 1), runs=[], parks=[], parked=a.park)
    PROGRESS["total"] = sum(len(plan[x]) for x in ("left", "right") if not a.only or x == a.only) + \
        (1 if a.yolo and not a.dry else 0) + (4 if a.park else 0)
    park_stop = None
    first = plan.get("first", "left")
    report["first"] = first
    for arm in (first, "left" if first == "right" else "right"):
        if a.only and arm != a.only or not plan[arm]:
            continue
        other = "right" if arm == "left" else "left"
        if a.park:
            p = park_arm(sim, other, "park")
            report["parks"].append(p)
            if p["stopped"] or not p["completed"]:
                park_stop = p["stopped"] or f"{other} arm park did not complete"
                sim.note(f"{other} arm PARK STOPPED: {park_stop}")
                break
        sim.note(f"{arm.upper()} arm: hu reveal {plan[arm]}")
        down = plan["helper"] + [k for r in report["runs"]     # a dry run of the second arm assumes the first's share down
                                 for k in (r["slots"] if a.dry else r["pushed"] + r["empty"])]
        job, res = run_arm(sim, arm, plan[arm], hand, dry=a.dry, jaw=a.jaw, down=down, parked=a.park,
                           order=[k for k, _ in plan.get("order", {}).get(arm, [])] or None)
        res["order"] = job.order
        report["runs"].append(res)
        if res["stopped"]:
            sim.note(f"{arm} arm STOPPED: {res['stopped']}")
            break
    if a.park and park_stop is None and not any(r["stopped"] for r in report["runs"]):
        for arm in ("left", "right"):          # both back to their rest pan (each starts from its park pose)
            p = park_arm(sim, arm, "rest")
            report["parks"].append(p)
            if p["stopped"] or not p["completed"]:
                park_stop = p["stopped"] or f"{arm} arm unpark did not complete"
                break
    # Score with simulator truth.
    expected = [k for arm in ("left", "right") if not a.only or arm == a.only for k in plan[arm]]
    tiles = {}
    for k in present:
        st = sim.tile_state(sim.tile_index(k))
        land = np.asarray(before[k]["xyz_mm"][:2], float) + hu_push.PUSH_DIR * hu_push.LAND_MM
        miss = float(np.linalg.norm(np.array(st["xyz_mm"][:2]) - land))
        ev = next((e for e in sim.tip_events if e["tile"] == k), None)
        tiles[k] = dict(state=st["state"], xyz_mm=st["xyz_mm"], land_miss_mm=round(miss, 1),
                        tipped_by=None if ev is None else ev["arm"], on_tile=bool(ev and ev["landed_on_tile"]),
                        ok=st["state"] == "up" and miss <= LAND_TOL_MM and not (ev and ev["landed_on_tile"]))
    moved = [n for n, s in before.items() if n not in hand and
             np.linalg.norm(np.array(sim.tile_state(sim.tile_index(n))["xyz_mm"]) - s["xyz_mm"]) > 1]
    stops = [r["stopped"] for r in report["runs"] if r["stopped"]] + ([park_stop] if park_stop else [])
    skipped = {k: why for r in report["runs"] for k, why in r["skipped"].items()}
    told = plan["helper"] + [k for k in skipped if k not in plan["helper"]]   # operator turns these by hand
    expected = [k for k in expected if k not in skipped and k in present]
    missed_empty = [k for k in a.missing if k not in skipped]     # a missing tile must be announced too
    if a.dry:
        ok = not stops and not moved and not sim.tip_events and all(r["completed"] for r in report["runs"]) and \
            not missed_empty
    else:
        ok = not stops and not moved and all(tiles[k]["ok"] for k in expected) and \
            all(r["completed"] for r in report["runs"]) and \
            len(report["runs"]) == sum(1 for x in ("left", "right") if plan[x] and (not a.only or x == a.only)) and \
            not missed_empty
    report.update(missing=a.missing, missing_not_announced=missed_empty, sag=sim.sag, packed=a.packed, tiles=tiles, faces_up=sum(t["state"] == "up" for t in tiles.values()), skipped=skipped,
                  operator_told=told,
                  expected=expected, others_moved=moved, tip_events=sim.tip_events, disturbed=sim.disturbed,
                  robot_s=round(sim.clock, 1), wall_s=round(time.time() - t0, 1), success=bool(ok), notes=sim.notes,
                  simplifications="kinematic tiles; push = turn about the far bottom edge, falls flat past 25 deg "
                                  "(no bounce or slide); jaw balls not in the collision shapes")
    if a.yolo and not a.dry:
        progress()
        report["yolo"] = yolo_check(sim, expected, sim.out)
    (sim.out / "report.json").write_text(json.dumps(report, indent=1, default=float) + "\n")
    video = sim.write_video(sim.out / f"hu_{tag}.mp4")
    print(json.dumps(dict(success=report["success"], faces_up=report["faces_up"], expected=len(expected),
                          operator_told=told,
                          plan={k: plan[k] for k in ("left", "right", "helper")},
                          runs=[(r["arm"], r["completed"], r["stopped"], r["robot_s"]) for r in report["runs"]],
                          not_ok=[k for k in expected if not tiles[k]["ok"]], others_moved=moved,
                          yolo=None if "yolo" not in report else {k: report["yolo"][k] for k in
                                                                   ("detections", "revealed", "faces_correct")},
                          robot_s=report["robot_s"], wall_s=report["wall_s"], video=str(video)), indent=1, default=float))


if __name__ == "__main__":
    main()
