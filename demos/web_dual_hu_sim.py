"""The website's combined "Hu with both arms" run (scripts/web_dual_hu.WebDualHu) in the simulator (2026-12-17).

The orchestration code the website runs (park the right, left door block, the right's share with the left gated,
park each arm after its share, both back to rest) drives the simulated arms. Only the factory differs: the arm runs
are hu_push.HuPush and hu_push.ParkArm on the simulated motor server (as demos/dual_hu), not the browser classes.

    MUJOCO_GL=egl python -m demos.web_dual_hu_sim run [--seed N] [--video] [--dry] [--right-parked] [--stop-at S]
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from demos import dual_hu as dh
from demos import speed_model as sm
from demos.connected_slice import post_deal
from demos.dual_turn import LEVEL, CoordArm, ParallelSim, probe_init
from scripts import arm_coordinator as ac
from scripts import connected_sim as cs
from scripts import dual_hu_plan as dhp


class SimFactory:
    def __init__(self, sim, co, hand, fast=False, blind=None):
        self.sim, self.co, self.hand, self.fast, self.blind = sim, co, hand, fast, blind

    def parked_avoid(self, arm):
        from scripts import hu_push
        other = "right" if arm == "left" else "left"
        return hu_push.OtherArm(self.sim.belief[arm], self.sim.belief[other], hu_push.park_raw(self.sim.belief[other]))

    def hu(self, arm, slots, down, gate, dry):
        job = dh.hu_job(self.sim, arm, slots, self.hand, down, self.parked_avoid(arm), list(slots), gate=gate,
                        fast=self.fast, blind=self.blind)
        job.a.dry_run = dry
        job.mode = "hu-dry" if dry else "hu"
        return job

    def park(self, arm, to, other_raw=None):
        return dh.park_job(self.sim, arm, to)

    def launch(self, sub, parent):
        self.co.activate(sub.arm)
        sub.start()


def run(seed, video, out, dry=False, right_parked=False, stop_at=None, untimed=False, fast=False,
        blind=None, sag=False, row=(0.0, 0.0), x_err=0.0, real_lag=None, only=None):
    from scripts import hu_push
    from scripts import web_dual_hu
    hand = list(hu_push.HAND_SLOTS)
    tiles = post_deal(seed, hand=tuple(hand))
    for t in tiles:                    # the real row of 12-17: shifted along the table, squeezed toward its middle
        if t["name"] in hand:
            n = hu_push.slot_no(t["name"])
            t["xy"] = [t["xy"][0] + x_err, t["xy"][1] + row[0] - row[1] * (n - 9)]
    probe = cs.ConnectedSim.__new__(cs.ConnectedSim)
    models = {a: cs.ConnectedSim.belief_model(probe_init(probe), a) for a in ("left", "right")}
    co = ac.Coordinator(models, timed=not untimed)   # untimed: the website's whole path check (real arms)
    sim = ParallelSim(tiles, co, out=out, video_dt=1.0 if video else 1e9, tip_physics=True)
    sm.install(sim, LEVEL)
    cs.SimArmClient = CoordArm
    cs.set_active(sim)
    if sag:                            # counts the real arms hung under their goals (configs/hu_sweep_sag.json, upper values)
        sim.traj_sag = {a: [-1, 10, 20, 5, 0] for a in ("left", "right")}
    if real_lag is not None:           # the real arms' own lag, friction and sag, times this factor
        from scripts import hu_fast
        sim.real_lag = {a: {k: v * real_lag for k, v in hu_fast.lag_of(a).items()} for a in ("left", "right")}
    sm.STATS.clear()
    for a in ("left", "right"):
        co.hold_pose(a, sim.belief[a].q(sim.raw[a]))
    before = {n: sim.tile_state(i) for i, n in enumerate(sim.tile_names)}
    t_wall = time.time()
    plan = hu_push.plan_report(sim.belief, hand, "free", parked=True)
    orders, door, block, note = dhp.both_plan(plan, models, hand)
    if only:                           # a claim (web_turn.ClaimShow): only these slots, each in its own arm's share
        orders = {a: [k for k in orders[a] if k in only] for a in orders}
    both = dict(orders=orders, door=door, door_block=block)
    if right_parked:                               # the operator parked it before (the combined run skips that)
        dh.drive(sim, co, {"right": dh.park_job(sim, "right", "park")})
    if stop_at is not None:
        sim.inject = ("right", float(stop_at))    # a fault on the right arm at this robot time
    job = web_dual_hu.WebDualHu(SimFactory(sim, co, hand, fast, blind), dict(plan, slots=hand), both, dry, right_parked,
                                kind="claim" if only else "hu")
    job.start()
    t0 = time.time()
    while not job.finished and time.time() - t0 < 1500:
        time.sleep(0.05)
        for sub in job.subs:
            dh.answer(sub)                        # the scripted operator (c, else h, else r) for halts
    timed_out = not job.finished
    if timed_out:
        job.request_stop()
        co.stop_all("timeout", "STOPPED: timeout")
    after = {n: sim.tile_state(i) for i, n in enumerate(sim.tile_names)}
    up = [k for k in hand if after[k]["state"] == "up"]
    moved = [n for n in sim.tile_names if n not in hand and
             float(np.linalg.norm(np.array(after[n]["xyz_mm"]) - np.array(before[n]["xyz_mm"]))) > 3]
    res = dict(seed=seed, untimed=untimed, dry=dry, right_parked=right_parked, stop_at=stop_at, orders=orders, door=door,
               completed=job.completed, finished=job.finished, timed_out=timed_out, status=job.status,
               turn_s=round(max(co.clock.values()), 1), up=len(up), not_up=[k for k in hand if k not in up],
               pushed=job.pushed, others_moved=moved[:8], disturbed=[d["tile"] for d in sim.disturbed][:10],
               subs=[dict(arm=s.arm, mode=getattr(s, "mode", None), completed=s.completed, status=s.status,
                          run=str(s.out)) for s in job.subs],
               planned_gap_mm=[round(co.min_gap[0], 1) if np.isfinite(co.min_gap[0]) else None, co.min_gap[1]],
               true_gap_mm=[round(sim.true_gap[0], 1) if np.isfinite(sim.true_gap[0]) else None, sim.true_gap[1]],
               waits=[e for e in co.events if e["kind"] in ("wait", "resumed", "stop_all", "refused", "gate_wait",
                                                              "gate_go", "right_go")][:60],
               events=job.events[-30:], wall_s=round(time.time() - t_wall, 1))
    evs = [e for s in job.hu.values() for e in s.events]
    res.update(fast=fast, blind=blind, sag=sag, row=row, fast_off=[e for e in evs if "fast_off" in e or "glide_off" in e],
               tiles=[dict(e["fast"], slot=e["hu_pushed"]) for e in evs if "fast" in e],
               leads=[e["fast"]["lead"] for e in evs if "fast" in e],
               track=max((x["ratio"] for x in sm.STATS if x["kind"] == "traj"), default=None),
               contact_drift=max((x.get("contact_drift", 0) for x in sm.STATS), default=None),
               traj_s=[(x["label"], x["seconds"], x["ratio"]) for x in sm.STATS if x["kind"] == "traj"])
    if dry:
        res["ok"] = bool(job.completed and not up and not moved and not res["disturbed"])
    elif stop_at is not None:
        res["ok"] = bool(not job.completed and job.finished and co.stopped is not None)
    else:
        want = [k for k in hand if not only or k in only]
        stay = [k for k in hand if k not in want and float(np.linalg.norm(
            np.array(after[k]["xyz_mm"]) - np.array(before[k]["xyz_mm"]))) > 3]     # the claim's other hand tiles
        res.update(only=only, wrong_up=[k for k in up if k not in want], hand_moved=stay)
        res["ok"] = bool(job.completed and sorted(up) == sorted(want) and not moved and not stay and
                         (res["true_gap_mm"][0] is None or res["true_gap_mm"][0] >= 15) and
                         not (fast and res["fast_off"]))          # no silent fall back on the slow steps
    out.mkdir(parents=True, exist_ok=True)
    (out / "result.json").write_text(json.dumps(res, indent=1, default=str) + "\n")
    if video:
        try:
            sim.write_video(out / f"web_dual_hu_s{seed}.mp4")
        except Exception as exc:
            res["video_error"] = str(exc)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["run"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--video", action="store_true")
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--right-parked", action="store_true")
    ap.add_argument("--stop-at", type=float, default=None)
    ap.add_argument("--untimed", action="store_true", help="the website's real arm check: whole paths, no time window")
    ap.add_argument("--out", type=Path, default=cs.OUT / "web_dual_hu")
    ap.add_argument("--right-wrist-flex-max", type=int, default=None,
                    help="simulation only: the right arm's wrist_flex top (proposed 3092, 2026-12-17)")
    ap.add_argument("--right-rest-sunk", action="store_true", help="the right arm starts in its real torque off fold")
    ap.add_argument("--fast", action="store_true", help="scripts/hu_fast: two trajectories per tile")
    ap.add_argument("--blind", type=float, default=None, help="no cameras: tile places told with this error (mm)")
    ap.add_argument("--sag", action="store_true", help="the arms hang under their goals like the real ones")
    ap.add_argument("--real-lag", type=float, default=None, help="arms that trail like the real ones in run 171706, times this")
    ap.add_argument("--row", type=float, nargs=2, default=(0.0, 0.0), metavar=("SHIFT", "SQUEEZE"),
                    help="hand row: mm along the table, mm less per slot (the real one: 0.7)")
    ap.add_argument("--x-err", type=float, default=0.0, help="hand row: mm toward the players")
    ap.add_argument("--start-default", action="store_true",
                    help="both arms start held at their saved default poses (2026-12-19: no torque off, no folds)")
    ap.add_argument("--only", nargs="+", default=None, help="a claim: push only these hand slots")
    a = ap.parse_args()
    if a.start_default:            # the held start: each run's rest is the pose it starts in (HuPush reads it)
        from scripts import default_pose
        for arm in ("left", "right"):
            cs.REST_RAW[arm] = dict(default_pose.get(arm))
    if a.right_wrist_flex_max is not None:
        cs.RANGE_OVERRIDE["right"] = {"wrist_flex": (1731, a.right_wrist_flex_max)}
    if a.right_rest_sunk:          # where the real right arm lies with torque off (default_hold.FOLDED)
        from scripts import default_hold
        cs.REST_RAW["right"] = dict(default_hold.FOLDED["right"], gripper=1923)
    tag = ("_dry" if a.dry else "") + ("_rp" if a.right_parked else "") + \
          (f"_stop{a.stop_at:g}" if a.stop_at is not None else "") + ("_untimed" if a.untimed else "") + \
          ("" if a.right_wrist_flex_max is None else f"_wf{a.right_wrist_flex_max}") + ("_sunk" if a.right_rest_sunk else "") + \
          ("_fast" if a.fast else "") + ("" if a.blind is None else f"_blind{a.blind:g}") + ("_sag" if a.sag else "") + ("" if a.real_lag is None else f"_lag{a.real_lag:g}") + \
          ("" if tuple(a.row) == (0.0, 0.0) else f"_row{a.row[0]:g}_{a.row[1]:g}") + (f"_x{a.x_err:g}" if a.x_err else "") + \
          ("_default" if a.start_default else "") + ("_only" + "-".join(a.only) if a.only else "")
    r = run(a.seed, a.video, a.out / f"s{a.seed}{tag}", a.dry, a.right_parked, a.stop_at, a.untimed, a.fast, a.blind, a.sag, tuple(a.row), a.x_err, a.real_lag, a.only)
    print("RESULT " + json.dumps({k: v for k, v in r.items() if k not in ("waits", "events", "subs", "leads", "traj_s", "tiles")}, default=str),
          flush=True)


if __name__ == "__main__":
    main()
