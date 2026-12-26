import sys, json, numpy as np, cv2
sys.path[:0]=["/mnt/hdd/mahjongbot/calib_logs","scripts","."]
import diag_aruco as D, scripts.calib_fit as cf
from scripts import layout_register as lr
from scripts.calib_sweep import look_at
from real_arm_model import RealArmModel
R=D.R; m0=D.m0
nom=RealArmModel(arm="right"); nom.base=np.array([-0.252635,-0.185,0.0024])
ms={"website":nom,"M0":m0}
for n in ("M2","M3"):
    x=D.go(D.SETS[n],D.F); ms[n]=cf.apply(m0,D.SETS[n],x)
    e=D.err(x,D.SETS[n],D.F); w=np.argsort(e)[::-1][:5]
    print(n,"worst marker frames:",[(D.F[i]["run"][-15:-4],D.F[i]["index"],round(e[i],1),"low" if m0.tip(m0.q(D.F[i]["raw"]))[2]<0.077 else "high",round(D.F[i]["side"])) for i in w])
fr=cf.label_low(cf.load_frames([R/"20261216-121904-dry",R/"20261216-122658-dry"]),m0)
mk={f["key"] for f in D.F}
low=[f for f in fr if f["low"]]; imgs={f["key"]:cv2.imread(f["file"]) for f in low}
print("low poses",len(low),"of which marker visible (so used in the fit)",sum(f["key"] in mk for f in low))
grips=[R/"20261215-200830-grasp"]
walls=[R/r for r in ("20261215-200830-grasp","20261215-212437-grasp","20261215-222126-grasp","20261215-013924-dry")]
for n,m in ms.items():
    s=[]
    for f in low:
        if f["key"] in mk: continue
        q=m.q(f["raw"]); P=np.asarray(look_at(m,q)[0],float)
        H=[g for g in lr.register(m,imgs[f["key"]],q,P)["hypotheses"] if np.hypot(g[2],g[3])<=11 and g[4]>=lr.MIN_POINTS]
        if H: s.append((H[0][2],H[0][3],H[0][0]))
    s=np.array(s); g=cf.grip_check(m,grips)
    print(f"{n:8s} low, never fitted (n={len(s)}): print shift median {np.median(np.hypot(s[:,0],s[:,1])):.1f} max {np.hypot(s[:,0],s[:,1]).max():.1f} mean ({s[:,0].mean():+.1f},{s[:,1].mean():+.1f}) score {s[:,2].mean():.2f} | wall {cf.wall_check(m,walls)} | grip {g}")
# jaw evidence
ev=json.load(open(grips[0]/"events.json")); pos=None
for e in ev:
    r=e.get("reply") or {}
    if isinstance(r.get("pos"),dict) and len(r["pos"])>=5: pos=r["pos"]
    if "call" in e and e["call"]["cmd"]=="gripper" and r.get("stalled"): gr=r["pos"]; break
print("slot check table mm",next(e["slot_check"]["table_mm"] for e in ev if "slot_check" in e))
for n,m in ms.items():
    a,b=m.jaw_tips(m.q(pos),gr); uv=m.project(m.q(pos),[a,b]); u=(b-a)[:2]/np.linalg.norm((b-a)[:2])
    print(f"{n:8s} fixed tip {np.round(a*1000,1)} closing dir {np.round(u,2)} tips in image fixed {uv[0].round()} moving {uv[1].round()}")
c=cv2.imread(str(grips[0]/"closed_wrist.png")); m=ms["M3"]
for n,col in (("website",(0,0,255)),("M3",(255,0,255))):
    a,b=ms[n].jaw_tips(ms[n].q(pos),gr)
    for p in ms[n].project(ms[n].q(pos),[a,b]): cv2.drawMarker(c,tuple(int(v) for v in p),col,cv2.MARKER_CROSS,24,2)
cv2.imwrite("/mnt/hdd/mahjongbot/calib_logs/grip_view.png",c)
json.dump({n:dict(base=m.base.tolist(),zero=m.zero.tolist(),R=m.mount_R.tolist(),t=m.mount_t.tolist()) for n,m in ms.items()},open("/mnt/hdd/mahjongbot/calib_logs/marker_models.json","w"))
