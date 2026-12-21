"""Speed maxing (2026-12-17): one movement at one speed level on the simulated connected wall table, with the arm
following like the real one (demos/speed_model.py). Simulation only, nothing real is opened.

    MUJOCO_GL=egl python -m demos.speed_max CASE LEVEL [--seed N] [--row-dx MM] [--row-dy MM]

CASE: draw_right (W02 upper to B), draw_left (W39 upper to T), flip_left (face down in B, fetched to T, flipped),
discard_right (W02 upper to DH07), discard_left (W39 upper to DH01), claim_right (face up in DR02 to meld M44),
claim_left (face up in DL01 to meld M14), hu_left (the 17 tile push sweep, no cameras).
The discard and claim cases use the pick and place code (grasp_tile), the motion a discard or a meld would need;
the real discard and meld code does not exist yet. LEVEL: a key of speed_model.LEVELS.
Prints one JSON line (and writes it to outputs/connected_sim/speed_max/<case>_<level>.../result.json)."""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from demos import speed_model as sm
from scripts import connected_sim as cs

PICKS = {   # case: (arm, source (wall slot + layer, or a cell holding a face up tile), destination cell)
    "draw_right": ("right", ("W02", "upper"), "B"),
    "draw_left": ("left", ("W39", "upper"), "T"),
    "discard_right": ("right", ("W02", "upper"), "DH07"),
    "discard_left": ("left", ("W39", "upper"), "DH01"),
    "claim_right": ("right", "DR02", "M44"),
    "claim_left": ("left", "DL01", "M14"),
}


def tiles_for(case, seed, row_dx=0.0, row_dy=0.0):
    from demos.connected_slice import post_deal
    tiles = post_deal(seed, hand=tuple(f"H{i:02}" for i in range(1, 18)) if case == "hu_left" else
                      tuple(f"H{i:02}" for i in range(1, 17)))
    if case == "flip_left":
        w = next(t for t in tiles if t["name"] == "W01u")
        w.update(xy=cs.CELLS["B"]["xy"], z=7.0, yaw=132.0)
    if case in PICKS and isinstance(PICKS[case][1], str):
        tiles.append(dict(name="CLAIM", identity=tiles[0]["identity"], xy=cs.CELLS[PICKS[case][1]]["xy"], z=7.0,
                          pose="up", yaw=0.0))
    if case == "hu_left":
        for t in tiles:
            if t["name"].startswith("H"):
                t["xy"] = np.asarray(t["xy"], float) + [row_dx, row_dy]
    return tiles


def run_case(case, level, seed, row_dx, row_dy, out):
    sm.STATS.clear()
    tiles = tiles_for(case, seed, row_dx, row_dy)
    video = 1e9 if case == "hu_left" else 2.0
    sim = cs.ConnectedSim(tiles, out=out, video_dt=video, tip_physics=case == "hu_left")
    lv = sm.install(sim, level)
    cs.set_active(sim)
    t0 = time.time()
    res, tile, ok = {}, None, False
    if case in PICKS:
        from demos.connected_flip import click_free
        from demos.connected_slice import click_target, run_pick
        arm, src, dest = PICKS[case]
        if isinstance(src, tuple):
            row, name = click_target(sim, *src), src[0] + src[1][0]
        else:
            row, name = click_free(sim, src), "CLAIM"
        job, res = run_pick(sim, arm, row, cs.CELLS[dest]["xy"])
        tile = sim.tile_state(sim.tile_index(name))
        ok = res["stopped"] is None and tile["state"] in ("down", "up") and \
            np.linalg.norm(np.array(tile["xyz_mm"][:2]) - cs.CELLS[dest]["xy"]) <= 8
    elif case == "flip_left":
        from demos.connected_flip import run_flip
        job, res = run_flip(sim, "B")
        i = sim.tile_index("W01u")
        tile = sim.tile_state(i)
        face = sim.tile_pose(i)[1][:, 2]
        ok = res["stopped"] is None and tile["state"] == "stand" and face[0] < -0.9 and \
            np.linalg.norm(np.array(tile["xyz_mm"][:2]) - cs.CELLS["T"]["xy"]) < 25
    elif case == "hu_left":
        res, tile, ok = hu_sweep(sim, lv)
    stats = list(sm.STATS)
    worst = max(stats, key=lambda s: s["ratio"]) if stats else None
    out_d = dict(case=case, level=level, limits=lv, seed=seed, row_dx=row_dx, row_dy=row_dy, ok=bool(ok),
                 robot_s=round(sim.clock, 1), stopped=res.get("stopped"),
                 worst=worst, would_stop=[s["label"] for s in stats if s.get("stopped")][:8], motion_s=round(sum(s["seconds"] for s in stats), 1),
                 traj_s=round(sum(s["seconds"] for s in stats if s["kind"] == "traj"), 1),
                 moves=sum(s["kind"] == "move" for s in stats), trajs=sum(s["kind"] == "traj" for s in stats),
                 disturbed=[d["tile"] for d in sim.disturbed][:6], tile=tile, wall_s=round(time.time() - t0, 1))
    out.mkdir(parents=True, exist_ok=True)
    (out / "result.json").write_text(json.dumps(dict(out_d, stats=stats, notes=sim.notes[-40:]), indent=1, default=float) + "\n")
    if video < 1e8:
        try:
            sim.write_video(out / f"{case}_{level}.mp4")
        except Exception:      # a video is only a convenience
            pass
    return out_d


def hu_sweep(sim, lv):
    """The website's push sweep plan (hu_sweep), sent as the website would send it, in parts."""
    from scripts import default_pose as dp
    from scripts import grasp_tile as gt
    from scripts import hu_push as hp
    from scripts import hu_sweep as hs
    hand = [f"H{i:02}" for i in range(1, 18)]
    m = sim.belief["left"]
    xy = lambda k: np.asarray(hp.slot_xy(k), float)     # noqa: E731
    ht = m.q(json.loads((gt.WS / gt.POSES_BY_ARM["left"]).read_text())["hover_test"]["raw"])
    plans = hs.plan_chain(m, hs.ORDER, xy, ht, hp.ALL_HAND_SLOTS)
    z = hs.zigzag(m, plans, xy)     # untrimmed: the simulated arm does not sag, the trim cancels the real sag
    v, a = lv["stream"]
    pts, part, T = hs.timed(m, z, v, a)
    sim.raw["right"].update(dp.get("right") or {})
    sim.raw["left"].update({j: int(round(x)) for j, x in zip(gt.ARM, pts[0])})
    sim.raw["left"]["gripper"] = 2047
    sim.apply()
    c = cs.SimArmClient(lambda e: None, "left")
    c.call("enable")
    n = int(hs.PART_S / hs.STREAM_DT)
    r = {"ok": True}
    for k in range(0, len(pts), n):          # parts of at most PART_S, each settled (as the air sweep)
        piece = pts[k:k + n + 1]
        r = c.call("traj", dt=hs.STREAM_DT, points=[dict(q=dict(zip(gt.ARM, map(float, p)))) for p in piece],
                   label=f"sweep_{k // n + 1}", settle=True)
        if not r.get("ok"):
            break
    st = {k: sim.tile_state(sim.tile_index(k))["state"] for k in hand}
    up = sum(s == "up" for s in st.values())
    res = dict(stopped=None if r.get("ok") else (r.get("reason") or r.get("error")), sweep_s=round(T, 1))
    return res, dict(up=up, not_up={k: s for k, s in st.items() if s != "up"}), r.get("ok") and up == 17


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("case", choices=[*PICKS, "flip_left", "hu_left"])
    ap.add_argument("level", choices=list(sm.LEVELS))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--row-dx", type=float, default=0.0)
    ap.add_argument("--row-dy", type=float, default=0.0)
    ap.add_argument("--out", type=Path, default=cs.OUT / "speed_max")
    a = ap.parse_args()
    tag = f"{a.case}_{a.level}_s{a.seed}" + (f"_dx{a.row_dx:+.0f}_dy{a.row_dy:+.0f}" if a.row_dx or a.row_dy else "")
    r = run_case(a.case, a.level, a.seed, a.row_dx, a.row_dy, a.out / tag)
    print("RESULT " + json.dumps(r, default=float), flush=True)


if __name__ == "__main__":
    main()
