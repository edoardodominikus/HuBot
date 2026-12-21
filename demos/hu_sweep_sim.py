"""One left arm sweep in the simulator (no cameras, no GPU). python demos/hu_sweep_sim.py NAME base_dx base_dy pitch known_pitch sag jitter seed trim"""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT); os.chdir(ROOT)
from pathlib import Path

import numpy as np

from demos.connected_hu import post_deal, separate_hand
from scripts import connected_sim as cs
from scripts import grasp_tile as gt
from scripts import hu_push as hp
from scripts import hu_sweep as hs

name, dx, dy, pitch, kpitch, sag, jit, seed, trim = sys.argv[1], *map(float, sys.argv[2:9]), float(sys.argv[9])
hand = list(hp.ALL_HAND_SLOTS); tiles = post_deal(int(seed), hand=tuple(hand)); y1 = float(hp.slot_xy("H01")[1]); rng = np.random.default_rng(int(seed))
for t in tiles:
    if t["name"] in hand:
        t["xy"] = np.asarray(t["xy"], float); t["xy"][1] = y1 + (hp.slot_no(t["name"]) - 1) * pitch
        if jit: t["xy"] = t["xy"] + [rng.uniform(-.5, .5) * jit, rng.uniform(-1, 1) * jit]
if jit: separate_hand(tiles, hand)
sim = cs.ConnectedSim(tiles, truth_error=dict(left=dict(base_mm=[dx, dy, 0])) if dx or dy else None, out=Path("outputs/connected_sim/hu_sweep") / name, video_dt=1e9, tip_physics=True)
sim._next_frame = 1e9; cs.set_active(sim)
L, R = sim.belief["left"], sim.belief["right"]
for j, v in hp.park_raw(R).items(): sim.raw["right"][j] = v
sim.apply(); before = {n: sim.tile_state(i) for i, n in enumerate(sim.tile_names)}
xy = lambda k: np.array([hp.slot_xy(k)[0], y1 + (hp.slot_no(k) - 1) * kpitch])
ht = L.q(json.loads((gt.WS / gt.POSES_BY_ARM["left"]).read_text())["hover_test"]["raw"]); rest = L.q({j: sim.raw["left"][j] for j in gt.ARM})
pl = hs.plan_chain(L, [f"H{i:02}" for i in range(17, 0, -1)], xy, ht, hand); G, P, O, A = map(float, os.environ.get("GPO", "7 20 .25 2.5").split()); z = hs.zigzag(L, pl, xy, G, P, A)
seq = [("rest", rest), ("out", ht), ("above", pl[0][1]["q"][0])] + z + [("up", pl[-1][1]["q"][0]), ("home", ht), ("rest", rest)]
pts, part, T = hs.timed(L, seq, 200, 600, overlap=O)
off = np.zeros((len(pts), 5))
if sag:
    s5 = np.array([cs.SAG_RAW.get(j, 0) if j != "shoulder_pan" else 0 for j in gt.ARM], float)
    h = np.array([L.tip(L.q({j: p[i] for i, j in enumerate(gt.ARM)}))[2] * 1000 for p in pts])
    off = np.clip((80 - h) / 40, 0, 1)[:, None] * s5 * (sag - trim)
c = cs.SimArmClient(lambda e: None, "left"); c.call("enable")
r = c.call("traj", dt=.02, points=[dict(q=dict(zip(gt.ARM, map(float, p)))) for p in pts + off], label="sweep")
st = {k: sim.tile_state(sim.tile_index(k))["state"] for k in hand}
miss = {k: round(float(np.linalg.norm(np.array(sim.tile_state(sim.tile_index(k))["xyz_mm"][:2]) - np.array(before[k]["xyz_mm"][:2]) - hp.PUSH_DIR * hp.LAND_MM)), 1) for k in hand}
others = [n for n, s in before.items() if n not in hand and np.linalg.norm(np.array(sim.tile_state(sim.tile_index(n))["xyz_mm"]) - s["xyz_mm"]) > 1]
print(name, "ok", r.get("ok"), r.get("reason") or r.get("error") or "", "T", round(T, 1), "up", sum(v == "up" for v in st.values()), "/17 not up", {k: v for k, v in st.items() if v != "up"}, "on tile", [e["tile"] for e in sim.tip_events if e["landed_on_tile"]], "disturbed", len(sim.disturbed), [d["tile"] for d in sim.disturbed][:4], "others", others, flush=True)
