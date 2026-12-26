"""Offline: which error source explains the real right arm's ArUco residuals? Cross-validated, corners only."""
import sys, json, numpy as np, cv2
sys.path[:0]=["scripts","."]
from pathlib import Path
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as Ro
import scripts.calib_fit as cf
from real_arm_model import RealArmModel, ARM
R=Path("/mnt/hdd/mahjongbot/grasp_runs")
runs=[R/r for r in ("20261215-232207-dry","20261215-234808-dry","20261216-121904-dry","20261216-122658-dry")]
m0=RealArmModel(arm="right"); F=[]
for f in cf.load_frames(runs):
    a=cf.aruco_corners(cv2.imread(f["file"]))
    if a is not None: f["uv"],f["X"]=a; F.append(f)
print("frames with marker",len(F))
pn=[]
for f in F:
    ok,rv,tv=cv2.solvePnP(f["X"],f["uv"],m0.K,m0.dist,flags=cv2.SOLVEPNP_IPPE)
    p=cv2.projectPoints(f["X"],rv,tv,m0.K,m0.dist)[0].reshape(4,2); pn.append(np.sqrt(((p-f["uv"])**2).sum(1).mean()))
    f["side"]=np.mean([np.linalg.norm(f["uv"][i]-f["uv"][(i+1)%4]) for i in range(4)])
print("free-pose PnP rms px: median %.2f p95 %.2f max %.2f"%(np.median(pn),np.percentile(pn,95),max(pn)))
raw=np.array([[f["raw"][j] for j in ARM] for f in F],float)
B=["bx","by","bz"]; Z=["z_"+j for j in ARM[:4]]; MT=["mrx","mry","mrz","mtx","mty","mtz"]
SETS={"M0":[], "M1":B+Z[:1], "M2":B+Z, "M3":B+Z+MT,
 "M3+lens":B+Z+MT+["f","cx","cy"], "M3+sag":B+Z+MT+["s_lift","s_elbow","s_wrist"],
 "M3+scale":B+Z+MT+["k1","k2","k3"], "M3+tilt":B+Z+MT+["tx","ty"],
 "M3+tilt+sag":B+Z+MT+["tx","ty","s_lift","s_elbow","s_wrist"],
 "ALL":B+Z+MT+["f","cx","cy","tx","ty","s_lift","s_elbow","s_wrist"]}
def pred(x,names,f):
    d=dict(zip(names,x)); m=RealArmModel.__new__(RealArmModel); m.__dict__.update(m0.__dict__)
    m.base=m0.base+np.array([d.get(k,0) for k in B])/1000
    m.zero=m0.zero+np.array([d.get("z_"+j,0) for j in ARM],float)
    m.mount_R=m0.mount_R@Ro.from_rotvec(np.deg2rad([d.get(k,0) for k in MT[:3]])).as_matrix()
    m.mount_t=m0.mount_t+np.array([d.get(k,0) for k in MT[3:]])/1000
    K=m0.K.copy(); K[0,0]*=1+d.get("f",0)/100; K[1,1]*=1+d.get("f",0)/100; K[0,2]+=d.get("cx",0); K[1,2]+=d.get("cy",0); m.K=K
    q=m.q(f["raw"]).copy()
    for i,k in ((1,"k1"),(2,"k2"),(3,"k3")): q[i]*=1+d.get(k,0)/100
    if any(k in d for k in ("s_lift","s_elbow","s_wrist")):   # droop proportional to horizontal reach of the load
        q0=m.q(f["raw"]); m._fk(q0); g=m.d.xpos[m.gripper].copy()
        for i,k,b in ((1,"s_lift","upper_arm"),(2,"s_elbow","lower_arm"),(3,"s_wrist","wrist")):
            o=m.d.xpos[m.m.body(b).id]; q[i]+=np.deg2rad(d.get(k,0))*np.hypot(*(g-o)[:2])/0.1
    X=f["X"]
    if "tx" in d:   # arm base not level: turn the table about the base
        T=Ro.from_rotvec(np.deg2rad([d["tx"],d["ty"],0])).as_matrix(); X=(X-m.base)@T.T+m.base
    return m.project(q,X)
def res(x,names,S):
    r=[((pred(x,names,f)-f["uv"])*96/f["side"]).ravel() for f in S]
    pr=[x[i]/s for i,n in enumerate(names) for k,s in (("mr",4),("mt",12),("cx",20),("cy",20),("f",3),("s_",1.5),("k",5),("t",2)) if (n==k or (n.startswith(k) and len(k)==2 and k not in("cx","cy")) or (k in("k","t") and n in("k1","k2","k3","tx","ty") and n[0]==k))]
    return np.concatenate(r+[np.array(pr)*1.0])
def err(x,names,S): return np.array([np.linalg.norm((pred(x,names,f)-f["uv"])*96/f["side"],axis=1).mean() for f in S])
def go(names,S):
    if not names: return np.zeros(0)
    return least_squares(res,np.zeros(len(names)),args=(names,S),loss="soft_l1",f_scale=3.0,max_nfev=40).x
rng=np.random.default_rng(0)
g=np.arange(len(F)); grp={}
for i,r in enumerate(raw): grp.setdefault(tuple(np.round(r/25).astype(int)),[]).append(i)   # keep repeats together
fold=np.zeros(len(F),int)
for k,(key,ix) in enumerate(sorted(grp.items(),key=lambda _:rng.random())): fold[ix]=k%5
out={}
if __name__=="__main__":
    for n,names in SETS.items():
        cv=np.zeros(len(F))
        for k in range(5):
            x=go(names,[f for i,f in enumerate(F) if fold[i]!=k]); te=[i for i in range(len(F)) if fold[i]==k]
            cv[te]=err(x,names,[F[i] for i in te])
        x=go(names,F); out[n]=dict(cv_median=float(np.median(cv)),cv_p95=float(np.percentile(cv,95)),fit=float(np.median(err(x,names,F))),x=dict(zip(names,np.round(x,2).tolist())))
        print(f"{n:12s} held-out mm median {np.median(cv):.2f} p95 {np.percentile(cv,95):.2f} max {cv.max():.2f} | fitted {np.median(err(x,names,F)):.2f} | {out[n]['x']}",flush=True)
    # same pose, approached twice: does the residual vector repeat?
    e0=[((pred(np.zeros(0),[],f)-f["uv"])*96/f["side"]).mean(0) for f in F]
    for i,f in enumerate(F):
        if f["role"]=="repeat":
            j=[k for k,h in enumerate(F) if h["run"]==f["run"] and h["index"]==f["repeat_of"]]
            if j: print("repeat",f["run"][-15:],f["index"],"residual change after encoder correction %.2f mm"%np.linalg.norm(e0[i]-e0[j[0]]),"encoder diff",np.abs(raw[i]-raw[j[0]]).astype(int).tolist())
    json.dump(out,open("/mnt/hdd/mahjongbot/calib_logs/diag_aruco.json","w"),indent=1)
