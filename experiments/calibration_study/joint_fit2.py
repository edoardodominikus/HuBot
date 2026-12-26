import sys, json, numpy as np, cv2
sys.path[:0]=["/mnt/hdd/mahjongbot/calib_logs","scripts","."]
import diag_aruco as D, scripts.calib_fit as cf
from scripts import layout_register as lr
from scripts.calib_sweep import look_at
from scipy.optimize import least_squares
R=D.R; m0=D.m0
from scripts import connected_wall as cw
from scripts.discard_layout import positions
src=open("/mnt/hdd/mahjongbot/calib_logs/resheet.py").read(); ns={"np":np}
exec(src[src.index("def outline"):src.index("def match")],ns)
t=ns["outline"]([*cw.marks(cw.proposed_rows),*positions()]); t=t[(np.abs(t[:,0])>56)|(np.abs(t[:,1])>56)]; h_=48.
lr.TEMPLATE_MM=np.vstack([t]+[np.linspace(p,q,97) for p,q in (((-h_,-h_),(h_,-h_)),((h_,-h_),(h_,h_)),((h_,h_),(-h_,h_)),((-h_,h_),(-h_,-h_)))])
np.save("/mnt/hdd/mahjongbot/calib_logs/template_slide.npy",lr.TEMPLATE_MM)
# 2. joint fit: marker corners + one 4-point vote per low frame
fr=cf.label_low(cf.load_frames([R/"20261216-121904-dry",R/"20261216-122658-dry"]),m0)
low=[f for f in fr if f["low"]]; I={f["key"]:cv2.imread(f["file"]) for f in low}
tr=[f for f in low if f["role"]!="validation"]; va=[f for f in low if f["role"]=="validation"]
walls=[R/r for r in ("20261215-200830-grasp","20261215-212437-grasp","20261215-222126-grasp","20261215-013924-dry")]
def reg(m,f,win=11.):
    qq=m.q(f["raw"]); P=np.asarray(look_at(m,qq)[0],float)
    H=lr.register(m,I[f["key"]],qq,P)["hypotheses"]; H=[g for g in H if g[4]>=lr.MIN_POINTS]
    W=[g for g in H if np.hypot(g[2],g[3])<=win]
    if not W: return None
    h=W[0]; out=[g[0] for g in W if np.hypot(g[2]-h[2],g[3]-h[3])>=6]
    return P,qq,h,(min(out)-h[0] if out else 9.)
def votes(m,S,every=False):
    o=[]
    for f in S:
        r=reg(m,f)
        if r is None or (not every and r[3]<0.2): continue
        P,qq,h,mg=r; g=np.array([[P[0]+x,P[1]+y] for x,y in ((25,25),(25,-25),(-25,-25),(-25,25))])
        uv=m.project(qq,np.c_[g/1000,np.zeros(4)]); X=np.c_[np.array([lr.to_table(h,P,z) for z in g])/1000,np.zeros(4)]
        o.append(dict(raw=f["raw"],uv=uv,X=X,side=np.mean([np.linalg.norm(uv[i]-uv[(i+1)%4]) for i in range(4)])*96/50,key=f["key"],index=f["index"],shift=(round(h[2],1),round(h[3],1)),mg=round(mg,2)))
    return o
def model(names,x): return cf.apply(m0,names,x)
for n in ("M2","M3"):
    names=D.SETS[n]; x=D.go(names,D.F)
    for it in range(4):
        V=votes(model(names,x),tr)
        fun=lambda z:np.concatenate([D.res(z,names,D.F),0.7*np.concatenate([((D.pred(z,names,f)-f["uv"])*96/f["side"]).ravel() for f in V])])
        x=least_squares(fun,x,loss="soft_l1",f_scale=3.0,max_nfev=40).x
    m=model(names,x); e=D.err(x,names,D.F)
    L={k:[reg(m,f) for f in S] for k,S in (("train",tr),("HELD-OUT",va))}
    print(f"{n} joint: marker median {np.median(e):.1f} p95 {np.percentile(e,95):.1f} | "+" | ".join(f"low {k} median {np.median([np.hypot(*r[2][2:4]) for r in v if r]):.1f} max {max(np.hypot(*r[2][2:4]) for r in v if r):.1f} (n={sum(r is not None for r in v)})" for k,v in L.items())+f" | wall {cf.wall_check(m,walls)} | grip {cf.grip_check(m,walls[:1])}",flush=True)
    wv=[]
    for r_ in walls:
        ev=json.load(open(r_/"events.json")); tg=next(e2["layout_target"] for e2 in ev if "layout_target" in e2)
        from scripts.replay_wrist import paired_frames
        for p_,q_,pu,ex in paired_frames(r_,ev):
            if p_.exists() and "OVERWRITTEN" not in pu:
                H=[g for g in lr.register(m,cv2.imread(str(p_)),m.q(q_),np.array(tg["center_mm"][:2],float))["hypotheses"] if np.hypot(g[2],g[3])<=11]
                if H: wv.append(H[0][2:4])
    wv=np.array(wv); print(f"   wall in window: n={len(wv)} median {np.median(np.hypot(*wv.T)):.1f} max {np.hypot(*wv.T).max():.1f} mean ({wv[:,0].mean():+.1f},{wv[:,1].mean():+.1f})")
    print("   params",dict(zip(names,x.round(1))))
    print("   low votes",[(v["index"],v["shift"],v["mg"]) for v in votes(m,low,True)])
    json.dump(dict(names=names,x=x.tolist()),open(f"/mnt/hdd/mahjongbot/calib_logs/joint2_{n}.json","w"))
