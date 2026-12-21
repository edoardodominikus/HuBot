"""Hu reveal with both arms at the same time (2026-12-17), simulation only (nothing real is opened).

  sequential  today's website sequence (12-16): park the right arm, the left arm pushes its share, park the left
              arm, the right arm pushes its share, both back to rest. One arm moves at a time.
  parallel    both arms push their shares at the same time. Each arm plans its pushes without assuming the other
              arm is parked; scripts/arm_coordinator.py keeps them apart (timed path reservations between the two
              arms' collision shapes: an arm waits while the other one is in its way). An arm that has finished
              its share parks (turns its folded base away), then both go back to rest.

The real code runs unchanged (hu_push.HuPush, hu_push.ParkArm) with the arms following like the real ones at the
saved speeds (demos/speed_model.py, s200) and the tip model for the pushed tiles.

    MUJOCO_GL=egl python -m demos.dual_hu MODE [--seed N] [--video]
"""
import argparse
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from demos import speed_model as sm
from demos.connected_slice import post_deal
from demos.dual_turn import LEVEL, CoordArm, LockedFeed, ParallelSim, probe_init
from scripts import arm_coordinator as ac
from scripts import connected_sim as cs
from scripts.dual_hu_plan import (  # noqa: F401  (GAP_SLOTS kept importable here)
    GAP_SLOTS,
    GatedPush,
    LeftGate,
    parallel_plan,
    right_may_start,
)
from scripts.dual_hu_plan import next_left as next_left_of


def answer(job):
    """The scripted operator of demos/connected_hu: c, else h, else r."""
    p, keys = job.prompt, tuple(job.prompt_keys or ())
    token = (p, keys, job.gate_started)
    if p and keys and token != getattr(job, "_answered", None):
        k = next((k for k in ("c", "h", "r") if k in keys), None)
        if k:
            job._answered = token
            job.log({"sim_operator": k, "prompt": p[:160]})
            job.keys.put(k)


class BlindFeed:
    """Camera stand in for runs without cameras (no graphics card needed)."""

    def get(self):
        return np.zeros((8, 8, 3), np.uint8), time.monotonic()

    def wait_newer(self, after, timeout=5.0):
        return self.get()[0]


def told_locate(sim, noise_mm, rng):
    """hu_push.HuPush.locate without a camera: where the tile truly stands, in the arm's own (wrong) model frame,
    plus a camera error of up to noise_mm."""
    def locate(job, k, physical):
        from scripts import hu_push
        i = sim.tile_index(k)
        st = sim.tile_state(i)
        if st["state"] != "stand":
            raise hu_push.EmptySlot(f"no tile stands at {k}")
        raw = sim.raw[job.arm]
        err = (np.asarray(sim.truth[job.arm].tip(sim.truth[job.arm].q(raw))) - np.asarray(sim.belief[job.arm].tip(job.q)))[:2] * 1000
        xy = np.asarray(st["xyz_mm"][:2], float) + rng.uniform(-noise_mm, noise_mm, 2)
        off = float(xy[1] - hu_push.slot_xy(k)[1])
        job.shift = err.tolist()
        job.row.off[hu_push.slot_no(k)] = off
        return xy - err, dict(how="told", off=off)
    return locate


def hu_job(sim, arm, slots, hand, down, avoid, order=None, gate=None, fast=False, blind=None):
    """gate(slot): called before each push; returns when the push may start (raises to stop). fast: scripts/hu_fast.
    blind: no cameras, the tile places are told with this error (mm)."""
    from scripts import hu_fast, hu_push

    class HuPush(GatedPush, *((hu_fast.FastPush,) if fast else ()), hu_push.HuPush):
        gate_fn = staticmethod(gate) if gate is not None else None
        if blind is not None:
            locate = told_locate(sim, blind, np.random.default_rng(len(slots)))

    job = HuPush(hu_push.args_for(arm, slots, hand=hand, down=down, auto=True, order=order),
                         sim.belief[arm], None, (LockedFeed(sim, "overhead"), LockedFeed(sim, arm)) if blind is None
                         else (BlindFeed(), BlindFeed()))
    job.avoid = avoid
    job.own_process = False
    job.other_place = "parked (base turned away)" if avoid is not None else "working at the same time (coordinated)"
    job.out = job.out.with_name(job.out.name + f"-{arm}")
    job.out.mkdir(parents=True, exist_ok=True)
    return job


def park_job(sim, arm, to):
    from scripts import hu_push
    job = hu_push.ParkArm(SimpleNamespace(dry_run=False, grasp=False, arm=arm, auto=True, to=to,
                                          tile_width=14.0, open_raw=None), sim.belief[arm], None,
                          (LockedFeed(sim, "overhead"), LockedFeed(sim, arm)))
    other = "right" if arm == "left" else "left"
    job.avoid = hu_push.OtherArm(sim.belief[arm], sim.belief[other], dict(sim.raw[other]))
    job.out = job.out.with_name(job.out.name + f"-{arm}-{to}")
    job.out.mkdir(parents=True, exist_ok=True)
    return job


def stopped(job):
    return next((e["status"] for e in job.events if "status" in e and e["status"].startswith("STOPPED")), None)


def drive(sim, co, jobs, timeout_s=3000):
    """Run {arm: job} at the same time until all finish. A stop on one arm stops both."""
    for arm, job in jobs.items():
        co.activate(arm, at=max(co.clock.values()))
        job.start()
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        time.sleep(0.02)
        for arm, job in jobs.items():
            answer(job)
            s = stopped(job)
            if s and co.stopped is None:
                co.stop_all(arm, s)
            if job.finished and co.state[arm] != "idle":
                co.hold_pose(arm, sim.belief[arm].q(sim.raw[arm]))
                co.idle(arm)
        if all(j.finished for j in jobs.values()):
            return
    for j in jobs.values():
        j.request_stop() if hasattr(j, "request_stop") else None
    raise TimeoutError("jobs did not finish")


def run(mode, seed, video, out):
    from scripts import hu_push
    hand = list(hu_push.HAND_SLOTS)
    tiles = post_deal(seed, hand=tuple(hand))
    probe = cs.ConnectedSim.__new__(cs.ConnectedSim)
    models = {a: cs.ConnectedSim.belief_model(probe_init(probe), a) for a in ("left", "right")}
    co = ac.Coordinator(models)
    sim = ParallelSim(tiles, co, out=out, video_dt=1.0 if video else 1e9, tip_physics=True)
    sm.install(sim, LEVEL)
    cs.SimArmClient = CoordArm
    cs.set_active(sim)
    for a in ("left", "right"):
        co.hold_pose(a, sim.belief[a].q(sim.raw[a]))
    before = {n: sim.tile_state(i) for i, n in enumerate(sim.tile_names)}
    t_wall = time.time()
    plan = hu_push.plan_report(sim.belief, hand, "free", parked=True)
    for k in plan["helper"]:                  # the operator turns these first (as connected_hu)
        i = sim.tile_index(k)
        xy = np.asarray(before[k]["xyz_mm"][:2], float) + hu_push.PUSH_DIR * hu_push.LAND_MM
        sim.set_tile(i, *sim.spec_pose(dict(pose="up", yaw=0.0, xy=xy)))
    sim.apply()
    first = plan.get("first", "left")
    second = "right" if first == "left" else "left"
    steps, jobs_done = [], []

    def order_of(arm):       # the planned push order, as demos/connected_hu passes it (the default order misses H01)
        return [k for k, _ in plan.get("order", {}).get(arm, [])] or None

    def one(jobs, what):
        drive(sim, co, jobs)
        for arm, j in jobs.items():
            rec = dict(what=what, arm=arm, end_s=round(co.clock[arm], 1), stopped=stopped(j),
                       pushed=list(getattr(j, "pushed", []) or []), skipped=dict(getattr(j, "skipped", {}) or {}),
                       completed=getattr(j, "completed", None), run=str(j.out))
            steps.append(rec)
            jobs_done.append(j)
        return all(not stopped(j) for j in jobs.values())

    ok = True
    if mode == "sequential":
        for what, jobs in (
                ("park", lambda: {second: park_job(sim, second, "park")}),
                ("hu", lambda: {first: hu_job(sim, first, plan[first], hand, plan["helper"],
                                              hu_push.OtherArm(sim.belief[first], sim.belief[second], dict(sim.raw[second])),
                                              order_of(first))}),
                ("park", lambda: {first: park_job(sim, first, "park")}),
                ("hu", lambda: {second: hu_job(sim, second, plan[second], hand, plan["helper"] + plan[first],
                                               hu_push.OtherArm(sim.belief[second], sim.belief[first], dict(sim.raw[first])),
                                               order_of(second))}),
                ("unpark", lambda: {"left": park_job(sim, "left", "rest")}),
                ("unpark", lambda: {"right": park_job(sim, "right", "rest")})):
            ok = one(jobs(), what) and ok
            if not ok:
                break
    else:
        # both push at once (pipeline): the left opens the door next to the right's share, the right starts
        # as soon as the door slot is down, and each arm parks when its share is done
        orders, door, door_block = parallel_plan(plan, models, hand)
        par = dict(orders=orders, door=door)
        ok = one({"right": park_job(sim, "right", "park")}, "park")   # out of the left's way at H03 to H06
        # each arm plans its pushes and detours against the other arm parked, as parallel_plan does (job 542: with
        # no avoid the left planned no detour and its move above H02 passed 15 mm from the parked right). The
        # coordinator guards the other arm where it really is.
        def parked_avoid(arm):
            other = "right" if arm == "left" else "left"
            return hu_push.OtherArm(sim.belief[arm], sim.belief[other], hu_push.park_raw(sim.belief[other]))
        jobs = {}

        import scripts.grasp_tile as gt
        left_gate = LeftGate(orders, co, gt.Halt, door_block=door_block)

        jobs["left"] = hu_job(sim, "left", orders["left"], hand, plan["helper"], parked_avoid("left"), orders["left"],
                              gate=left_gate)
        jobs["left"].other_place = "parked, then working at the same time (coordinated)"
        co.activate("left")
        if ok:
            jobs["left"].start()
        parked, recorded = {}, set()
        t0 = time.time()
        timed_out = ok
        while ok and time.time() - t0 < 1500:
            time.sleep(0.02)
            # the right starts once the door is down and the left has already pushed the first tile of its next
            # block (job 539: started at the door, the left's long move from H13 to H03 crossed the right's share
            # and the two arms blocked each other)
            next_left = next_left_of(orders, door_block)
            if "right" not in jobs and co.stopped is None and \
                    right_may_start(orders, door, door_block, jobs["left"].pushed, jobs["left"].finished):
                par["right_go_s"] = round(co.clock["left"], 2)
                co.log("right_go", why=(f"{door} is down" if door else "no door needed") +
                       (f", the left pushed {next_left}" if next_left else ""))
                jobs["right"] = hu_job(sim, "right", orders["right"], hand, plan["helper"] + door_block,
                                       parked_avoid("right"), orders["right"])
                jobs["right"].other_place = "working at the same time (coordinated)"
                left_gate.right = jobs["right"]
                co.activate("right", at=co.clock["left"])
                sim.both_moving = True
                jobs["right"].start()
            for arm in list(jobs):
                j = parked.get(arm) or jobs[arm]
                answer(j)
                s_ = stopped(j)
                if s_ and co.stopped is None:
                    co.stop_all(arm, s_)
                if j is jobs[arm] and j.finished and ("hu", arm) not in recorded:
                    recorded.add(("hu", arm))
                    sim.both_moving = False         # one share is done: from here one arm parks while the other works
                    steps.append(dict(what="hu", arm=arm, end_s=round(co.clock[arm], 1), stopped=stopped(j),
                                      pushed=list(j.pushed), skipped=dict(j.skipped), completed=j.completed, run=str(j.out)))
                    jobs_done.append(j)
                    co.hold_pose(arm, sim.belief[arm].q(sim.raw[arm]))
                    if co.stopped is None and not stopped(j):
                        p_ = park_job(sim, arm, "park")
                        parked[arm] = p_
                        co.activate(arm, at=co.clock[arm])
                        p_.start()
                    else:
                        co.idle(arm, done=True)
                elif j is not jobs[arm] and j.finished and ("park", arm) not in recorded:
                    recorded.add(("park", arm))
                    steps.append(dict(what="park", arm=arm, end_s=round(co.clock[arm], 1), stopped=stopped(j),
                                      completed=j.completed, run=str(j.out)))
                    jobs_done.append(j)
                    co.hold_pose(arm, sim.belief[arm].q(sim.raw[arm]))
                    co.idle(arm, done=True)
            left_over = jobs["left"].finished and (co.stopped is not None or "left" not in parked or parked["left"].finished)
            right_over = ("right" in jobs and jobs["right"].finished and
                          (co.stopped is not None or "right" not in parked or parked["right"].finished)) or \
                         ("right" not in jobs and (co.stopped is not None or jobs["left"].finished))
            if left_over and right_over:
                timed_out = False
                break
        if timed_out:          # a hang is a failure, never a quiet end (job 544)
            co.log("timeout", why="the arms did not finish within 1500 s of wall time")
            if co.stopped is None:
                # "timeout" is neither arm, so both arms see the stop (check_stop skips the arm that called it)
                co.stop_all("timeout", "STOPPED: timeout, the arms did not finish (likely waiting on each other)")
            for j in list(jobs.values()) + list(parked.values()):
                j.join(timeout=30)
            par["timeout"] = True
        steps.append(dict(what="parallel_plan", **par))
        ok = not timed_out and co.stopped is None and not any(x.get("stopped") for x in steps)
        if ok:
            for a in ("left", "right"):
                co.state[a] = "idle"
            for arm in ("left", "right"):
                ok = one({arm: park_job(sim, arm, "rest")}, "unpark") and ok
    for a in ("left", "right"):
        co.idle(a, done=True)

    after = {n: sim.tile_state(i) for i, n in enumerate(sim.tile_names)}
    up = [k for k in hand if after[k]["state"] == "up"]
    moved_others = [n for n in sim.tile_names if n not in hand and
                    float(np.linalg.norm(np.array(after[n]["xyz_mm"]) - np.array(before[n]["xyz_mm"]))) > 3]
    res = dict(mode=mode, seed=seed, level=LEVEL, plan={k: plan[k] for k in ("left", "right", "helper")}, first=first,
               turn_s=round(max(co.clock.values()), 1), clocks={a: round(c, 1) for a, c in co.clock.items()},
               up=len(up), not_up=[k for k in hand if k not in up], others_moved=moved_others[:8],
               stops=[s for s in (x.get("stopped") for x in steps) if s], steps=steps,
               true_gap_mm=[round(sim.true_gap[0], 1) if np.isfinite(sim.true_gap[0]) else None, sim.true_gap[1]],
               planned_gap_mm=[round(co.min_gap[0], 1) if np.isfinite(co.min_gap[0]) else None, co.min_gap[1]],
               gap_both_moving_mm=[round(sim.gap_both[0], 1), sim.gap_both[1]] if sim.gap_both[1] is not None else None,
               waits=[e for e in co.events if e["kind"] in ("wait", "resumed", "stop_all", "refused", "gate_wait",
                                                              "gate_go", "right_go", "timeout")][:60],
               disturbed=[d["tile"] for d in sim.disturbed][:10], wall_s=round(time.time() - t_wall, 1))
    res["ok"] = bool(ok and len(up) == len(hand) and not moved_others and not res["stops"] and
                     (res["true_gap_mm"][0] is None or res["true_gap_mm"][0] >= 15))
    out.mkdir(parents=True, exist_ok=True)
    (out / "result.json").write_text(json.dumps(res, indent=1, default=float) + "\n")
    if video:
        try:
            sim.write_video(out / f"dual_hu_{mode}_s{seed}.mp4")
        except Exception as exc:
            res["video_error"] = str(exc)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["sequential", "parallel"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--video", action="store_true")
    ap.add_argument("--out", type=Path, default=cs.OUT / "dual_hu")
    ap.add_argument("--right-wrist-flex-max", type=int, default=None,
                    help="simulation only: the right arm's wrist_flex top (proposed 3092, 2026-12-17)")
    a = ap.parse_args()
    if a.right_wrist_flex_max is not None:
        cs.RANGE_OVERRIDE["right"] = {"wrist_flex": (1731, a.right_wrist_flex_max)}
    tag = "" if a.right_wrist_flex_max is None else f"_wf{a.right_wrist_flex_max}"
    r = run(a.mode, a.seed, a.video, a.out / f"{a.mode}_s{a.seed}{tag}")
    print("RESULT " + json.dumps({k: v for k, v in r.items() if k not in ("steps", "waits")}, default=float), flush=True)


if __name__ == "__main__":
    main()
