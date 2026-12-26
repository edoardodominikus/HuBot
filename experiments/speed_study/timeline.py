"""Split a run's wall time: operator, arm profile, settle, gripper, temps, camera, compute. Read only."""
import json, sys
from moves import moves
run, log = sys.argv[1], sys.argv[2]
ev = json.load(open(run + "/events.json")); M = {r["id"]: r for r in moves(log)}
b = {k: 0.0 for k in ("operator", "profile", "settle", "gripper", "temps", "camera", "compute", "server start", "other call")}
phases = []; cur = None; p = ev[0]["t"]; t0 = p
def phase(n): phases.append([n, {k: 0.0 for k in b}, 0.0])
phase("start prompt"); det = []
gname = None
for i, e in enumerate(ev):
    dt = e["t"] - p; p = e["t"]; s = str(e.get("status", ""))
    c = e.get("call", {}); k = "compute"
    if "browser_key" in e: k = "operator"
    elif c.get("cmd") == "enable": k = "server start"
    elif c.get("cmd") == "gripper": k = "gripper"
    elif c.get("cmd") == "temps": k = "temps"
    elif c.get("cmd") == "positions": k = "camera"
    elif "frame" in e: k = "camera"
    if c.get("cmd") == "move":
        r = M[c["id"]]; goal = c["goal"]
        add = [("profile", min(dt, r["prof"])), ("settle", max(0, dt - r["prof"]))]
    else: add = [(k, dt)]
    if c.get("cmd") in ("temps",) and dt > .05:   # a snapshot (PNG writes) sits in front of the gate's temperature read
        add = [("temps", .01), ("compute", dt - .01)]
    for kk, v in add: b[kk] += v; phases[-1][1][kk] += v
    det.append((e["t"] - t0, c.get("id"), add))
    n = {3: "approach: rest to hover above the tile", 13: "lower 94 to 59 mm (slow, no contact check)", 19: "open gripper, move beside the tile", 23: "lower 59 to 7 mm (slow)", 32: "close gripper", 34: "lift 7 to 67 mm (slow)",
         38: "carry to the destination and correct", 45: "lower the held tile 67 to 9 mm (slow)", 53: "release", 54: "rise 7 to 94 mm (slow)", 56: "close gripper, return to rest"}
    nxt = next((x["call"]["id"] for x in ev[i + 1:] if "call" in x), None)
    if nxt in n and phases[-1][0] != n[nxt] and "grasp" in run and not any(x[0] == n[nxt] for x in phases): phase(n[nxt])
tot = sum(b.values()); print({k: round(v, 1) for k, v in b.items()}, "total", round(tot, 1))
keys = list(b)
print("| phase | total | " + " | ".join(keys) + " |")
for n, d, _ in phases: print(f"| {n} | {sum(d.values()):.1f} | " + " | ".join(f"{d[k]:.1f}" if d[k] > .04 else "0" for k in keys) + " |")
sl = [r for r in M.values() if r["speed"] == 20]; print("slow profile", sum(r["prof"] for r in sl), "slow contact", sum(r["prof"] for r in sl if r["isc"]), "slow total", sum(r["dur"] for r in sl), "settled moves", sum(r["settle"] for r in M.values()), "settled rest", sum(r["rest"] for r in M.values() if r["settle"]), "unsettled rest", sum(r["rest"] for r in M.values() if not r["settle"]), "corrected", sum(r["ncorr"] > 0 for r in M.values()), sum(r["rest"] for r in M.values() if r["ncorr"] > 0))
