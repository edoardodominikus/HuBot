"""Jaw tip height along the real 227 s run: commanded pose against measured pose (sag), and sideways bow. Read only."""
import sys, json, numpy as np
sys.dont_write_bytecode = True
P = "/media/edoardo/Crucial X6/NTU/Term 2/Robotics/MahjongBot"
sys.path[:0] = [P, P + "/scripts"]
from scripts.real_arm_model import RealArmModel, ARM
W = "/mnt/linux-data/edoardo/Projects/S0101-ARM/so101_workspace/diagnostics/"
f = sys.argv[1] if len(sys.argv) > 1 else W + "grasp-right-20261216T061709Z.json"
m = RealArmModel(arm="right"); m.base = np.array([-252.22, -185.16, 9.45]) / 1000
d = json.load(open(f)); S = d["samples"]; C = d["commands"]
for i, c in enumerate(C):
    g = c["msg"]
    if g["cmd"] != "move": continue
    t1 = C[i + 1]["t"]; s = [x for x in S if c["t"] < x["t"] <= t1 + .005 and x["goal"]]
    tg = np.array([m.tip(m.q(x["goal"])) for x in s]) * 1000; tp = np.array([m.tip(m.q(x["pos"])) for x in s]) * 1000
    qg = m.q(g["goal"]); tgt = m.tip(qg) * 1000
    v = np.linalg.norm(np.diff(tp[::3], axis=0), axis=1) / .31
    line = tp[0] + np.linspace(0, 1, 50)[:, None] * (tgt - tp[0])
    dz = tp[:, 2] - tg[:, 2]
    print(f"{g['id']:3d} v{str(g.get('speed')):>4} z goal {tg[0,2]:5.0f}->{tgt[2]:5.0f}  measured start {tp[0,2]:5.0f} min {tp[:,2].min():5.0f} end {tp[-1,2]:5.0f}  below goal max {dz.min():5.1f}  xy off target at end {np.round(tp[-1,:2]-tgt[:2],1).tolist()} tip speed max {v.max() if len(v) else 0:4.0f} mm/s")
