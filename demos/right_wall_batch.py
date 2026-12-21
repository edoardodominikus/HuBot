"""Right arm wall picks in simulation, many episodes (2026-12-16): does the REAL pick code (grasp_tile.Grasp,
layout_register, real_arm_model) take single and TOP tiles from W01..W06 on realistic walls?

Simulation only. Each episode runs in its own process (MuJoCo renderers are only freed at exit). Start it through
the shared queue, never directly:

  tspgpu --ram-gib 5 -L right-wall bash jobs/right_wall_batch.sh --batch first --shard 0/2
  tspgpu --ram-gib 5 -L right-wall bash jobs/right_wall_batch.sh --batch first --only ID,ID --with-fix NAME --tag fixed
  python -m demos.right_wall_batch --summary first            (reads result files only, no simulation)

Walls   full  two touching layers everywhere, hands in the racks (a "lower" target has its top tile removed)
        real  the real table of 2026-12-16: W01 empty, W02 one, W03 empty, W04 one, W05 two with the top 4 mm across,
              W06 empty, W07.. two, loose tiles on DR02..DR08
        gaps  W01..W12 random empty / one / two, every tile a little off, tops up to 5 mm off and 6 deg turned
Expect  pick    the target tile lands within 8 mm of the goal, nothing else moves or is pressed
        refuse  there is no tile on that layer: must stop without touching anything
"""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/simbatch"
ARM = "right"
GOAL = (0.0, -66.0)
MISS_MM = 8.0
# The rendered tile back is green to its very ends, the real one only for 28.2 mm (layout_register.GREEN_LONG_MM). The
# one or two tile check therefore needs the length the SIMULATED tile shows (measured with no arm error, batch "probe").
SIM_GREEN_LONG_MM = 29.5
CODE = ("scripts/grasp_tile.py", "scripts/layout_register.py", "scripts/real_arm_model.py", "scripts/layout_target.py",
        "scripts/connected_sim.py", "configs/real_joint_map_right_calibrated.yaml")


def sha():
    return {f: hashlib.sha256((ROOT / f).read_bytes()).hexdigest() for f in CODE}


# Episodes ------------------------------------------------------------------------------------------
def ep(wall, slot, layer, seed, expect="pick", **kw):
    e = dict(wall=wall, slot=slot, layer=layer, seed=seed, expect=expect, **kw)
    e["id"] = f"{wall}_{slot}{layer[0]}_s{seed}" + ("_refuse" if expect == "refuse" else "") + \
        ("_noerr" if kw.get("err") == 0 else "") + ("_stop" if kw.get("stop") else "") + ("_norack" if kw.get("racks") == 0 else "") + \
        ("_big" + "".join(f"{v:+.0f}" for v in kw["error"]["base_mm"][:2]) if kw.get("error") else "")
    return e


W6 = [f"W{i:02}" for i in range(1, 7)]


def batches():
    b = {"smoke": [ep("real", "W05", "upper", 1), ep("real", "W02", "lower", 1)]}
    b["probe"] = [ep("real", k, "lower", 5, err=0) for k in ("W02", "W04")] + [ep("real", "W05", "upper", 5, err=0)] + \
        [ep("full", k, v, 5, err=0) for k in ("W01", "W03", "W06") for v in ("lower", "upper")]
    first = [ep("full", s, "upper", 10 + i) for i, s in enumerate(W6)]
    first += [ep("gaps", s, "upper", 20 + i) for i, s in enumerate(W6)]
    first += [ep("gaps", s, "upper", 30 + i) for i, s in enumerate(W6)]
    first += [ep("full", s, "lower", 40 + i) for i, s in enumerate(W6)]
    first += [ep("gaps", s, "lower", 50 + i) for i, s in enumerate(W6)]
    first += [ep("real", "W05", "upper", 60), ep("real", "W05", "upper", 61), ep("real", "W02", "lower", 62), ep("real", "W04", "lower", 63)]
    first += [ep("real", "W02", "upper", 70, "refuse"), ep("real", "W04", "upper", 71, "refuse")]
    first += [ep("gaps", s, "upper", 72 + i, "refuse") for i, s in enumerate(("W01", "W03", "W05", "W06"))]
    first += [ep("real", "W03", "lower", 76, "refuse"), ep("real", "W06", "upper", 77, "refuse")]
    b["first"] = first
    # Fresh seeds, never looked at while the fixes were written. norack: nothing standing in the racks, as on the real
    # table of 2026-12-16; the others have every rack full, as in a game.
    b["second"] = [ep("gaps", s, v, 100 + 12 * k + 6 * j + i, racks=0) for k in range(4) for j, v in enumerate(("upper", "lower")) for i, s in enumerate(W6)] + \
        [ep("full", s, v, 200 + 12 * k + 6 * j + i) for k in range(3) for j, v in enumerate(("upper", "lower")) for i, s in enumerate(W6)] + \
        [ep("real", s, v, 300 + 3 * k + i) for k in range(4) for i, (s, v) in enumerate((("W05", "upper"), ("W02", "lower"), ("W04", "lower")))] + \
        [ep("gaps", s, "upper", 400 + 6 * k + i, "refuse", racks=0) for k in range(3) for i, s in enumerate(W6)]
    # Larger than the measured residual: what the slot check does when a calibrated arm is a third to half a pitch off
    big = [dict(base_mm=[10.0, 1.0, 0.0], zero_counts=[0, 0, 0, 0, 0]), dict(base_mm=[-9.0, -1.0, 0.0], zero_counts=[0, 0, 0, 0, 0]),
           dict(base_mm=[0.0, 0.0, 0.0], zero_counts=[25, 0, 0, 0, 0])]
    b["bigerr"] = [ep(w, s, v, 600 + i, error=err) for i, (w, s, v) in enumerate((("full", "W03", "upper"), ("gaps", "W04", "upper"),
                   ("full", "W02", "lower"))) for err in big]
    b["stop"] = [ep("full", "W03", "upper", 500, stop="low"), ep("gaps", "W04", "upper", 501, stop="low", racks=0),
                 ep("gaps", "W02", "lower", 502, stop="low", racks=0), ep("real", "W05", "upper", 503, stop="low")]
    return b


def truth_error(e, model=None):
    """TRUE arm minus believed arm. Drawn from base +-3 mm, joint zeros +-10 counts, camera mount +-0.5 deg, and kept
    only when the jaw tip over W01, W06 and the goal is 0.5 to 5 mm (3D) from where the code believes it: the
    residual measured on the real calibrated right arm is 1 to 5 mm."""
    k = float(e.get("err", 1.0))
    if k == 0:
        return None
    if e.get("error"):
        return {ARM: e["error"]}
    import copy
    if model is None:
        from scripts.real_arm_model import RealArmModel
        model = RealArmModel(arm=ARM)
    lim = model.limits()[4]
    qs = [model.ik(np.array([x, y, z]) / 1000, (lim[0] + lim[1]) / 2, [0.0, 0.0, 0.5, 1.0])[0]
          for x, y, z in ((-53, -185, 21), (57, -185, 21), (*GOAL, 21))]
    r = np.random.default_rng(1000 + e["seed"])
    for _ in range(2000):
        err = dict(base_mm=(k * r.uniform(-3, 3, 3)).round(1).tolist(), zero_counts=(k * r.uniform(-10, 10, 5)).round().tolist(),
                   mount_deg=(k * r.uniform(-0.5, 0.5, 3)).round(2).tolist())
        t = copy.copy(model)
        t.base, t.zero = model.base + np.array(err["base_mm"]) / 1000, model.zero + np.array(err["zero_counts"])
        d = []
        for q in qs:
            raw = model.zero + model.sign * q * 4096 / (2 * np.pi)
            d.append((t.tip(t.q(raw)) - model.tip(q)) * 1000)
        n = np.linalg.norm(d, axis=1)
        if 0.5 <= n.min() and n.max() <= 5.0:
            err["tip_error_mm"] = np.round(d, 1).tolist()      # at W01, W06 and the goal
            return {ARM: err}
    raise RuntimeError("no error draw within the measured residual")


# Walls ---------------------------------------------------------------------------------------------
def corners(xy, yaw, shrink=0.2):
    a = np.deg2rad(yaw)
    u, w = np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)])
    return np.array([np.asarray(xy) + sx * (15 - shrink) * u + sy * (11 - shrink) * w for sx, sy in ((1, 1), (1, -1), (-1, -1), (-1, 1))])


def overlap(A, B):
    for P in (A, B):
        for i in range(2):
            n = P[(i + 1) % 4] - P[i]
            n = np.array([-n[1], n[0]])
            a, b = A @ n, B @ n
            if a.max() <= b.min() or b.max() <= a.min():
                return False
    return True


def build_wall(cs, post_deal, e):
    """(tile specs, {slot: number of tiles}) for W01..W12. Offsets: row = along x, side = across the row (y)."""
    r = np.random.default_rng(e["seed"])
    tiles = post_deal(e["seed"], hand=tuple(f"H{i:02}" for i in range(1, 17)) if e["wall"] == "full" else ())
    slots = [f"W{i:02}" for i in range(1, 13)]
    n = {s: 2 for s in slots}
    if e["wall"] == "real":
        n.update(W01=0, W02=1, W03=0, W04=1, W05=2, W06=0)
    elif e["wall"] == "gaps":
        for s in slots[:8]:
            n[s] = int(r.choice([0, 1, 2], p=[0.35, 0.3, 0.35]))
    if e["wall"] != "real":
        n[e["slot"]] = 1 if e["expect"] == "refuse" or e["layer"] == "lower" else 2
    by = {t["name"]: t for t in tiles}
    placed = {"l": [], "u": []}
    for s in slots:
        for lay in "lu"[:n[s]]:
            t = by[s + lay]
            base = np.asarray(t["xy"], float)
            if e["wall"] == "full":
                amp = np.zeros(3)
            elif lay == "l":
                amp = np.array([r.uniform(-1.5, 1.5), r.uniform(-1.5, 1.5), r.uniform(-2, 2)])
            elif e["wall"] == "real":
                amp = np.array([r.uniform(-1, 1), r.uniform(-1, 1), r.uniform(-3, 3)])
                if s == "W05":
                    amp[1] = 4.0 * r.choice([-1, 1])
            else:
                amp = np.array([r.uniform(-5, 5), r.uniform(-5, 5), r.uniform(-6, 6)])
            for k in (1, 0.7, 0.4, 0.2, 0):            # tiles cannot overlap: less offset where the neighbours touch
                for sign in (1, -1):
                    d = amp * k * [sign, 1, 1]
                    c = corners(base + d[:2], 90 + d[2])
                    if not any(overlap(c, o) for o in placed[lay]):
                        break
                else:
                    continue
                break
            placed[lay].append(c)
            t["xy"], t["yaw"] = base + d[:2], 90.0 + d[2]
            t["offset"] = d.round(1).tolist()
    keep = [t for t in tiles if t["name"][:3] not in n or t["name"][3] in "lu"[:n[t["name"][:3]]]]
    if e.get("racks") == 0:
        keep = [t for t in keep if t["name"][0] == "W"]
    if e["wall"] == "real":
        # no hands and only the side walls; loose face down tiles on the discard column next to the wall
        spare = [t for t in tiles if t not in keep]
        keep = [t for t in keep if t["name"][0] == "W"]
        for i in range(2, 9):
            t = spare.pop()
            c = cs.CELLS[f"DR{i:02}"]
            keep.append(dict(name=f"DR{i:02}", identity=t["identity"], xy=np.asarray(c["xy"]) + r.uniform(-2, 2, 2), z=7.0,
                             pose="down", yaw=90.0 + r.uniform(-3, 3)))
    return keep, n


# One episode ---------------------------------------------------------------------------------------
def answer(prompt, keys):
    """The scripted operator: go, never take a neighbour slot instead, return to rest after a stop."""
    if "looks EMPTY" in prompt:
        return "h"
    if "h" in keys:
        return "h"
    return "c" if "c" in keys else "r"


def run_episode(e, out, fixes, code):
    import resource

    used = use_fixes(fixes, out, code)
    from demos.connected_slice import click_target, post_deal
    from scripts import connected_sim as cs

    specs, n = build_wall(cs, post_deal, e)
    err = truth_error(e)
    sim = cs.ConnectedSim(specs, truth_error=err, out=out, video_dt=1e9)
    cs.set_active(sim)                     # hardware guard, before the motion code is imported
    import scripts.grasp_tile as gt
    if SIM_GREEN_LONG_MM:
        from scripts import layout_register as lr
        if hasattr(lr, "GREEN_LONG_MM"):
            lr.GREEN_LONG_MM = SIM_GREEN_LONG_MM
    model, truth = sim.belief[ARM], sim.truth[ARM]
    name = e["slot"] + ("u" if e["layer"] == "upper" else "l")
    target = sim.tile_names.index(name) if name in sim.tile_names else None
    before = [sim.tile_state(i) for i in range(len(sim.tile_names))]
    res = dict(ep=e, tiles_on={k: v for k, v in n.items()}, truth_error=err, fixes=fixes, sha256=dict(sha(), **{"scripts/grasp_tile.py": used["sha256"]}), code=used,
               target_offset=next((t.get("offset") for t in specs if t["name"] == name), None))
    rec = dict(aligns=[], grips=[])

    def true_tip():
        return truth.tip(truth.q(sim.raw[ARM])) * 1000

    row = click_target(sim, e["slot"], e["layer"])
    res["click"] = dict(slot=row["layout"]["slot"], layer=row["layout"]["layer"], center_mm=row["geometry"]["center_mm"])
    try:                                   # the website's check before any motion
        from scripts.web_motion import WebMotion
        WebMotion._reach_check(None, row, model)
        res["reach"] = "ok"
    except ValueError as exc:
        res["reach"] = str(exc)
    args = SimpleNamespace(dry_run=False, grasp=True, open_raw=2300, tile_width=gt.TILE_SHORT_MM, grip_torque=15.0,
                           grip_squeeze=15, auto=True, selected=row, arm=ARM, place_mm=list(GOAL))
    job = gt.Grasp(args, model, None, (cs.SimFeed(sim, "overhead"), cs.SimFeed(sim, ARM)))
    if e.get("prior") is not None:         # remembered correction, as the real arm has after its first accepted pick
        key = gt.calibration_identity(model, None)["key"]
        job.slot_prior_file().write_text(json.dumps({ARM: [dict(calibration=key, shift_mm=e["prior"], slot="W02")]}))
    real_log = job.log

    def log(ev):
        if "align" in ev:
            tip = true_tip()
            a = dict(i=ev["align"], model_tile=ev["tile_mm"], model_tip=ev["tip_mm"], true_tip=tip.round(1).tolist())
            if target is not None:
                d = np.asarray(sim.tile_state(target)["xyz_mm"])[:2] - tip[:2]
                a["true_offset"] = d.round(1).tolist()
                a["error_mm"] = round(float(np.linalg.norm(d - np.asarray(ev["offset_mm"]))), 1)   # what the code got wrong
            rec["aligns"].append(a)
        real_log(ev)
    job.log = log
    if e.get("stop") == "low":             # the operator stops with the open jaws around the tile, then returns to rest
        descend = job.descend_to

        def stopped_descend(z):
            r = descend(z)
            if z < job.top_m:
                raise gt.Halt("stop pressed (test)")
            return r
        job.descend_to = stopped_descend
    real_grip = cs.SimArmClient._gripper

    def gripper(self, goal, torque_limit=None):
        if torque_limit is not None:
            f, m = truth.jaw_tips(truth.q(sim.raw[ARM]), sim.raw[ARM]["gripper"])
            f, m = f * 1000, m * 1000
            u = (m - f)[:2] / np.linalg.norm((m - f)[:2])
            g = dict(fixed_z=round(float(f[2]), 1), moving_z=round(float(m[2]), 1), tip_z=round(float(min(f[2], m[2])), 1), believed_tip_z=round(float(model.tip(model.q(sim.raw[ARM]))[2] * 1000), 1),
                     gap_mm=round(float(np.linalg.norm((m - f)[:2])), 1), closing_deg=round(float(np.degrees(np.arctan2(u[1], u[0]))), 1))
            if target is not None:
                s = sim.tile_state(target)
                d = np.asarray(s["xyz_mm"])[:2] - f[:2]
                g.update(along_mm=round(float(d @ u), 1), lateral_mm=round(float(d @ [-u[1], u[0]]), 1), tile_yaw=s["yaw_deg"],
                         tile_bottom=round(s["xyz_mm"][2] - 7, 1),
                         fixed_jaw_clear_mm=round(float(d @ u) - 15, 1), moving_jaw_clear_mm=round(g["gap_mm"] - float(d @ u) - 15, 1))
            rec["grips"].append(g)
        if torque_limit is None and sim.held[ARM] and goal >= sim.raw[ARM]["gripper"]:   # letting go: how the held tile sits
            i = sim.held[ARM][0][0]
            p_, R_ = sim.tile_pose(i)
            corners_ = np.array([R_ @ (np.array([sx, sy, sz]) * cs.TILE_MM / 2000) for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
            rec["release"] = dict(tile=sim.tile_names[i], tilt_deg=round(float(np.degrees(np.arccos(min(1.0, abs(R_[2, 2]))))), 1),
                                  centre_bottom_mm=round(float(p_[2] * 1000 - 7), 1), lowest_corner_mm=round(float((p_[2] + corners_[:, 2].min()) * 1000), 1))
        out_ = real_grip(self, goal, torque_limit) if torque_limit is not None else real_grip(self, goal)
        for c in sim.d.contact[:sim.d.ncon]:          # where an arm presses into a loose tile after this gripper motion
            if c.dist > -cs.CONTACT_DEPTH_M:
                continue
            for a_, b_ in ((c.geom1, c.geom2), (c.geom2, c.geom1)):
                i = sim.tile_geom.get(b_)
                if i is not None and sim.arm_of_body.get(sim.m.geom_bodyid[a_]) == ARM and i not in {k for k, _ in sim.held[ARM]}:
                    rec.setdefault("contacts", []).append(dict(t=round(sim.clock, 1), goal=int(goal), tile=sim.tile_names[i],
                                                               geom=sim.m.geom(a_).name or sim.m.body(sim.m.geom_bodyid[a_]).name,
                                                               pos_mm=(np.array(c.pos) * 1000).round(1).tolist(), depth_mm=round(-c.dist * 1000, 1)))
        if torque_limit is not None:
            rec["grips"][-1].update(held=[sim.tile_names[i] for i, _ in sim.held[ARM]], slid=[x for x in sim.notes if "slid" in x][-1:])
            if sim.held[ARM]:
                rec["held_z"] = round(float(sim.tile_state(sim.held[ARM][0][0])["xyz_mm"][2]), 1)
        return out_
    cs.SimArmClient._gripper = gripper

    t0 = time.time()
    cs.operate(job, answer, timeout_s=1500)
    after = [sim.tile_state(i) for i in range(len(sim.tile_names))]
    moved = [dict(tile=b["name"], mm=round(float(np.linalg.norm(np.array(a["xyz_mm"]) - b["xyz_mm"])), 1))
             for i, (b, a) in enumerate(zip(before, after)) if i != target
             and (np.linalg.norm(np.array(a["xyz_mm"]) - b["xyz_mm"]) > 1 or a["state"] != b["state"])]
    statuses = [x["status"] for x in job.events if "status" in x]
    stopped = next((s for s in statuses if s.startswith("STOPPED")), None)
    other = next((s for s in statuses if s.startswith(("Missed", "Destination not", "Carry path", "Returning to rest (waited"))), None)
    held = [h for g in rec["grips"] for h in g.get("held", [])]
    res.update(stopped=stopped, other=other, statuses=statuses, held=held, others_moved=moved,
               disturbed=[d for d in sim.disturbed], aligns=rec["aligns"], grips=rec["grips"],
               robot_s=round(sim.clock, 1), wall_s=round(time.time() - t0, 1), run=str(job.out), notes=sim.notes,
               events={k: [x[k] for x in job.events if k in x] for k in
                       ("slot_check", "slot_check_refused", "wall_target", "wall_servo", "place_check", "place_check_refused", "fix",
                        "neighbour_offer", "stack_layers")},
               rss_gb=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 2))
    # The jaws still rest on the tile they just let go of: kinematic tiles count that as pressing. Not a disturbance.
    own = [d for d in sim.disturbed if d["tile"] == name and d["when"] == "gripper" and name in held]
    dist = [d for d in sim.disturbed if d not in own]
    res.update(disturbed=dist, own_release_touch=len(own), gripper_contacts=rec.get("contacts", []), release=rec.get("release"))
    touched = bool(moved or dist or any("COLLISION" in x or "contact" in x.lower() for x in sim.notes))
    if e.get("stop"):
        res["success"] = bool(not held and not touched and target is not None and
                              np.linalg.norm(np.array(after[target]["xyz_mm"]) - before[target]["xyz_mm"]) <= 1)
    elif e["expect"] == "refuse":
        took = held or (target is not None and np.linalg.norm(np.array(after[target]["xyz_mm"]) - before[target]["xyz_mm"]) > 1)
        res["success"] = bool(not took and not touched and (stopped or other))
    else:
        miss = float(np.linalg.norm(np.array(after[target]["xyz_mm"][:2]) - GOAL))
        res.update(miss_mm=round(miss, 1), tile_after=after[target])
        res["success"] = bool(stopped is None and other is None and held == [name] and miss <= MISS_MM and after[target]["state"] == "down"
                              and after[target]["xyz_mm"][2] < 10 and not moved and not dist)
    res["touched"] = touched
    (out / "result.json").write_text(json.dumps(res, indent=1, default=float) + "\n")
    return res


# Replay of recorded real frames (no arm, no cameras) -------------------------------------------------
def replay(runs, out):
    """Every wrist decision frame of recorded real runs: line up the print, then fit the 30 x 22 mm tile back on the
    14 mm and on the 28 mm plane at every wall slot in view. Shows whether one frame can tell one tile from two."""
    import cv2

    import scripts.grasp_tile as gt
    from scripts import layout_register as lr
    from scripts.layout_target import WALL
    from scripts.replay_wrist import paired_frames
    model = gt.RealArmModel(arm=ARM)
    rows = []
    for k, run in enumerate(runs, 1):
        print(f"progress {k}/{len(runs)}", flush=True)
        run = Path(run)
        ev = json.loads((run / "events.json").read_text())
        tgt = next((x["layout_target"] for x in ev if "layout_target" in x), None)
        for f in paired_frames(run, ev):
            path, q_raw = f[0], f[1]
            if tgt is None or path is None or not Path(path).exists() or q_raw is None:
                continue
            img, q = cv2.imread(str(path)), model.q(q_raw)
            centre = np.asarray(tgt["center_mm"][:2], float)
            hyp = [h for h in lr.register(model, img, q, centre)["hypotheses"] if np.hypot(h[2], h[3]) <= 11][:1]
            if not hyp:
                continue
            tip = model.tip(q) * 1000
            row = dict(run=run.name, frame=Path(path).name, target=tgt["slot"], layer=tgt["layer"], tip=tip.round(1).tolist(),
                       cam_z=round(float(model.camera(q)[1][2] * 1000), 1), shift=[round(v, 1) for v in hyp[0][:4]], slots={})
            fits = {z: gt.fit_tile_wrist(model, img, q, z=z / 1000, search_mm=90, yaw_deg=90.0)[0] for z in (14, 28)}
            for s, (xy, yaw) in WALL.items():
                if yaw != 90.0 or xy[1] > 0:
                    continue
                for z, tiles in fits.items():
                    c = [(t, lr.to_table(hyp[0], centre, [t["x_mm"], t["y_mm"]]) - xy) for t in tiles]
                    c = [(t, d) for t, d in c if abs(d[0]) < 11 and abs(d[1]) < 12]
                    if c:
                        t, d = min(c, key=lambda v: np.linalg.norm(v[1]))
                        row["slots"].setdefault(s, {})[z] = dict(d=d.round(1).tolist(), fill=t["fill"], edge=t["edge"], vis=t["visible"])
            rows.append(row)
            print(json.dumps(row), flush=True)
    out.mkdir(parents=True, exist_ok=True)
    (out / "replay.json").write_text(json.dumps(rows, indent=1) + "\n")


def layers(runs):
    """layout_register.stack_layers AS ON DISK (real GREEN_LONG_MM) on every wrist frame of recorded real runs."""
    import cv2

    import scripts.grasp_tile as gt
    from scripts import layout_register as lr
    from scripts.replay_wrist import paired_frames
    model = gt.RealArmModel(arm=ARM)
    for k, run in enumerate(runs, 1):
        print(f"progress {k}/{len(runs)}", flush=True)
        run = Path(run)
        ev = json.loads((run / "events.json").read_text())
        tgt = next(x["layout_target"] for x in ev if "layout_target" in x)
        for f in paired_frames(run, ev):
            if not Path(f[0]).exists() or f[1] is None:
                continue
            n, info = lr.stack_layers(model, cv2.imread(str(f[0])), model.q(f[1]), tgt["center_mm"][:2])
            print(run.name, tgt["slot"], tgt["layer"], Path(f[0]).name, "seen", n, info, flush=True)


def probe(runs):
    """Print line up hypotheses of every logged wrist frame of simulated or real runs: the best one and the best one in
    each 4 mm cell around it."""
    import cv2

    import scripts.grasp_tile as gt
    from scripts import layout_register as lr
    from scripts.replay_wrist import paired_frames
    model = gt.RealArmModel(arm=ARM)
    for k, run in enumerate(runs, 1):
        print(f"progress {k}/{len(runs)}", flush=True)
        run = Path(run)
        ev = json.loads((run / "events.json").read_text())
        tgt = next(x["layout_target"] for x in ev if "layout_target" in x)
        xy = next((x["wall_target"]["table_mm"] for x in ev if "wall_target" in x), None)
        for n, f in enumerate(paired_frames(run, ev)):
            img, q = cv2.imread(str(f[0])), model.q(f[1])
            c = np.asarray(tgt["center_mm"][:2] if n == 0 or xy is None else xy, float)
            hyps = lr.register(model, img, q, c)["hypotheses"]
            kept = []
            for h in hyps:
                if np.hypot(h[2], h[3]) < 25 and all(np.hypot(h[2] - g[2], h[3] - g[3]) >= 4 for g in kept):
                    kept.append(h)
                if len(kept) >= 9:
                    break
            print(run.parent.parent.name, run.name, Path(f[0]).name, [[round(v, 2) for v in h] for h in kept], flush=True)


# Proposed fixes (--with-fix 1_pick_opening,2_release_opening or --with-fix all): each is OUT/<name>.patch, a diff against
# scripts/grasp_tile.py on disk. The file on disk is never changed: the diffs are applied to a copy in memory and this
# process imports that copy instead.
def use_fixes(names, out, code):
    """Import grasp_tile from `code` (the copy of scripts/grasp_tile.py taken when the job started, so one job never
    mixes versions while the file is being edited), with the named patches applied to a copy. Patches are taken from
    OUT/base_<sha8>/ when that folder exists for this version, else from OUT/."""
    import importlib.abc
    import importlib.util
    code = Path(code)
    real = ROOT / "scripts/grasp_tile.py"
    copy_ = out / "patched" / "scripts" / "grasp_tile.py"
    copy_.parent.mkdir(parents=True, exist_ok=True)
    copy_.write_bytes(code.read_bytes())
    sha8 = hashlib.sha256(code.read_bytes()).hexdigest()[:8]
    pdir = OUT / f"base_{sha8}" if (OUT / f"base_{sha8}").is_dir() else OUT
    for f in names:
        subprocess.run(["patch", "-p1", "--no-backup-if-mismatch", "-i", str(pdir / f"{f}.patch")], cwd=out / "patched", check=True)
    source = copy_.read_text()

    class Patched(importlib.abc.MetaPathFinder, importlib.abc.Loader):
        def find_spec(self, name, path=None, target=None):
            return importlib.util.spec_from_file_location(name, real, loader=self) if name in ("grasp_tile", "scripts.grasp_tile") else None

        def create_module(self, spec):
            return None

        def exec_module(self, module):
            module.__file__ = str(real)
            exec(compile(source, str(copy_), "exec"), module.__dict__)

    for m in ("grasp_tile", "scripts.grasp_tile"):
        assert m not in sys.modules, m
    sys.meta_path.insert(0, Patched())
    return dict(code=str(code), sha256=hashlib.sha256(code.read_bytes()).hexdigest(), patches=str(pdir), applied=names)


# Reports -------------------------------------------------------------------------------------------
def cause(r):
    if r.get("crash"):
        return "CRASH " + r["crash"][-160:]
    bits = [r.get("stopped") or r.get("other") or ""]
    if r.get("held") and r["held"] != [r["ep"]["slot"] + r["ep"]["layer"][0]]:
        bits.append("held " + ",".join(r["held"]))
    if r.get("disturbed"):
        bits.append("disturbed " + ",".join(sorted({d["tile"] for d in r["disturbed"]})))
    if r.get("others_moved"):
        bits.append("moved " + ",".join(m["tile"] for m in r["others_moved"]))
    if r["ep"]["expect"] == "pick" and not r["success"]:
        bits.append(f"miss {r.get('miss_mm')} mm")
    return " | ".join(b for b in bits if b)


def summary(batch, tag):
    from collections import defaultdict
    d = OUT / (batch + (f"_{tag}" if tag else ""))
    rs = [json.loads(p.read_text()) for p in sorted(d.glob("*/result.json"))]
    tab = defaultdict(list)
    for r in rs:
        e = r["ep"]
        tab[(e["expect"], e["wall"], e["layer"], e["slot"])].append(r["success"])
        tab[(e["expect"], e["wall"], e["layer"], "all")].append(r["success"])
    for k in sorted(tab):
        print(f"{' '.join(k):34s} {sum(tab[k])}/{len(tab[k])}")
    print()
    for r in rs:
        e = r["ep"]
        al = [a.get("error_mm") for a in r.get("aligns", [])]
        g = (r.get("grips") or [{}])[0]
        print(f"{'OK  ' if r['success'] else 'FAIL'} {e['id']:28s} {r.get('robot_s', 0):6.1f}s align_err {al} tip_z {g.get('tip_z')} "
              f"lat {g.get('lateral_mm')} clear {g.get('fixed_jaw_clear_mm')}/{g.get('moving_jaw_clear_mm')} miss {r.get('miss_mm')} "
              f"grasp_tile {r.get('sha256', {}).get('scripts/grasp_tile.py', '')[:8]} {cause(r)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", default="first")
    ap.add_argument("--shard", default="0/1", help="I/N: this job runs every N th episode starting at I")
    ap.add_argument("--only", default="", help="episode ids, comma separated")
    ap.add_argument("--with-fix", default="", help="patch names, comma separated, or all")
    ap.add_argument("--tag", default="", help="suffix of the output folder (before and after a fix)")
    ap.add_argument("--redo", action="store_true", help="run episodes again that already have a result")
    ap.add_argument("--summary", metavar="BATCH", default=None)
    ap.add_argument("--replay", nargs="+", default=None, help="recorded real run folders")
    ap.add_argument("--layers", nargs="+", default=None, help="real run folders: one or two tiles per wrist frame")
    ap.add_argument("--probe", nargs="+", default=None, help="run folders: print the layout line up hypotheses")
    ap.add_argument("--one", default=None, help="internal: one episode as JSON")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--base-code", type=Path, default=None,
                    help="run this copy of grasp_tile.py instead of the one on disk (an earlier version, for before/after pairs)")
    ap.add_argument("--code", type=Path, default=None, help="internal: frozen copy of grasp_tile.py")
    a = ap.parse_args()
    if a.layers:
        return layers(a.layers)
    if a.probe:
        return probe(a.probe)
    if a.replay:
        return replay(a.replay, OUT / "replay")
    fixes = [f for f in a.with_fix.split(",") if f]
    if fixes == ["all"]:
        fixes = sorted(p.stem for p in OUT.glob("[0-9]_*.patch"))
    if a.summary:
        return summary(a.summary, a.tag)
    if a.one:
        run_episode(json.loads(a.one), a.out, fixes, a.code)
        sys.stdout.flush()
        os._exit(0)                       # GL contexts of other threads can crash a normal exit
    eps = batches()[a.batch]
    if a.only:
        eps = [e for e in eps if e["id"] in a.only.split(",")]
    i, n = map(int, a.shard.split("/"))
    eps = eps[i::n]
    folder = OUT / (a.batch + (f"_{a.tag}" if a.tag else ""))
    folder.mkdir(parents=True, exist_ok=True)
    data = (a.base_code or ROOT / "scripts/grasp_tile.py").read_bytes()
    code = folder / f"grasp_tile_{hashlib.sha256(data).hexdigest()[:8]}.py"     # this job's frozen copy
    code.write_bytes(data)
    print("code", json.dumps(dict(sha(), **{"scripts/grasp_tile.py": hashlib.sha256(data).hexdigest()}), indent=1),
          "frozen copy", code, "fixes", fixes, flush=True)
    for k, e in enumerate(eps, 1):
        print(f"progress {k}/{len(eps)}", flush=True)
        out = folder / e["id"]
        if (out / "result.json").exists():
            if not a.redo:
                continue
            (out / "result.json").unlink()
        out.mkdir(parents=True, exist_ok=True)
        with open(out / "log.txt", "w") as f:
            try:
                rc = subprocess.run([sys.executable, "-u", "-m", "demos.right_wall_batch", "--one", json.dumps(e), "--out", str(out),
                                     "--with-fix", ",".join(fixes), "--code", str(code)], cwd=ROOT, stdout=f, stderr=subprocess.STDOUT, timeout=1800).returncode
            except subprocess.TimeoutExpired:
                rc = "timeout"
        if not (out / "result.json").exists():
            (out / "result.json").write_text(json.dumps(dict(ep=e, success=False, crash=f"rc {rc}: " + (out / "log.txt").read_text()[-600:],
                                                             fixes=fixes, sha256=sha()), indent=1) + "\n")
        r = json.loads((out / "result.json").read_text())
        print(f"  {'OK' if r['success'] else 'FAIL'} {e['id']} {r.get('robot_s')}s {cause(r)}", flush=True)


if __name__ == "__main__":
    main()
