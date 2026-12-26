import sys, json, numpy as np, cv2
sys.path[:0]=["/mnt/hdd/mahjongbot/calib_logs","scripts","."]
from scripts import layout_register as lr, connected_wall as cw
from scripts.pickup_check import PickupCheck
S=3; c=PickupCheck("outputs/lack_d435i/table_20261214_170338_034161/marker_pose.json","outputs/integration/d435i_factory_20261214.json")
im=cv2.imread("/mnt/hdd/mahjongbot/grasp_runs/20261216-122658-dry/end_overhead.png")
w=np.array([[275,275,0],[275,-275,0],[-275,-275,0],[-275,275,0]],float)
v=cv2.warpPerspective(im,cv2.getPerspectiveTransform(np.float32(c.s.project(w)),np.float32([[0,0],[1650,0],[1650,1650],[0,1650]])),(1650,1650))
g=cv2.cvtColor(v,cv2.COLOR_BGR2GRAY); hsv=cv2.cvtColor(v,cv2.COLOR_BGR2HSV)
bad=cv2.dilate((cv2.inRange(hsv,(30,40,30),(90,255,255))>0).astype(np.uint8),np.ones((9,9),np.uint8))>0
bg=cv2.medianBlur(g,51).astype(int); dt=np.minimum(cv2.distanceTransform((~(((bg-g.astype(int))>14)&~bad)).astype(np.uint8)*255,cv2.DIST_L2,5)/S,5.0)
def outline(rows):
    P=[]
    for _k,fl,fh,wd,dp in rows:
        x,y=fh-275.,275.-fl
        for a,b in (((x-dp/2,y-wd/2),(x+dp/2,y-wd/2)),((x+dp/2,y-wd/2),(x+dp/2,y+wd/2)),((x+dp/2,y+wd/2),(x-dp/2,y+wd/2)),((x-dp/2,y+wd/2),(x-dp/2,y-wd/2))):
            P.append(np.array(a)+(np.array(b)-np.array(a))*np.linspace(0,1,25)[:,None])
    return np.vstack(P)
def match(t):
    b=(9,0,0)
    for dx in np.arange(-6,6.1,.5):
        for dy in np.arange(-6,6.1,.5):
            b=min(b,(dt[np.clip(np.rint((275-t[:,0]-dx)*S).astype(int),0,1649),np.clip(np.rint((275-t[:,1]-dy)*S).astype(int),0,1649)].mean(),dx,dy))
    return b
pub={"code now (exposed)":list(cw.exposed()),"slide (proposed_rows)":list(cw.proposed_rows())}
for n,r in pub.items(): print(n,"meld+flower: mean distance to ink %.2f mm at offset (%.1f, %.1f)"%match(outline(r)))
# measured sheet offset (design -> marker frame): smooth plane fit to the confident overhead patches, x>=-80
m=json.load(open("/mnt/hdd/mahjongbot/calib_logs/sheet_map.json"))
A,B=[],[]
for k,(dx,dy,s) in m.items():
    x,y=map(float,k.split(","))
    if x>=-80 and np.hypot(dx,dy)<4.5: A.append([1,x,y]); B.append([dx,dy])
A,B=np.array(A),np.array(B); C=np.linalg.lstsq(A,B,rcond=None)[0]
for _ in range(3):
    r=np.linalg.norm(A@C-B,axis=1); k=r<1.5; C=np.linalg.lstsq(A[k],B[k],rcond=None)[0]
print("sheet offset plane dx =",C[:,0].round(4),"dy =",C[:,1].round(4),"residual mm median %.2f"%np.median(np.linalg.norm(A[k]@C-B[k],axis=1)),"n",int(k.sum()),"| at right wall (0,-185):",(np.array([1,0,-185])@C).round(1),"left wall:",(np.array([1,0,185])@C).round(1))
import diag_aruco as D, scripts.calib_fit as cf
from scripts.discard_layout import positions
from scripts.calib_sweep import look_at
from real_arm_model import RealArmModel
old=lr.TEMPLATE_MM.copy()
rows=[*cw.marks(cw.proposed_rows),*positions()]; t=outline(rows); t=t[(np.abs(t[:,0])>56)|(np.abs(t[:,1])>56)]
h=48.; mk=np.vstack([np.linspace(a,b,97) for a,b in (((-h,-h),(h,-h)),((h,-h),(h,h)),((h,h),(-h,h)),((-h,h),(-h,-h)))])
new=np.vstack([t,mk]); phys=np.vstack([t+np.c_[np.ones(len(t)),t]@C,mk])
R=D.R; m0=D.m0; nom=RealArmModel(arm="right"); nom.base=np.array([-0.252635,-0.185,0.0024])
ms={"website":nom,"M0":m0}
for n in ("M2","M3"): ms[n]=cf.apply(m0,D.SETS[n],D.go(D.SETS[n],D.F))
low=[f for f in cf.label_low(cf.load_frames([R/"20261216-121904-dry",R/"20261216-122658-dry"]),m0) if f["low"]]; I={f["key"]:cv2.imread(f["file"]) for f in low}
from scripts.replay_wrist import paired_frames
W=[]
for r in ("20261215-200830-grasp","20261215-212437-grasp","20261215-222126-grasp","20261215-013924-dry"):
    ev=json.load(open(R/r/"events.json")); tg=next(e["layout_target"] for e in ev if "layout_target" in e)
    for p,q,pu,ex in paired_frames(R/r,ev):
        if p.exists() and "OVERWRITTEN" not in pu: W.append((cv2.imread(str(p)),q,np.array(tg["center_mm"][:2],float)))
for tn,T in (("code template",old),("real sheet",phys)):
    lr.TEMPLATE_MM=T
    for n,mm in ms.items():
        L=[]
        for f in low:
            q=mm.q(f["raw"]); P=np.asarray(look_at(mm,q)[0],float); H=lr.register(mm,I[f["key"]],q,P)["hypotheses"]
            H=[x for x in H if x[4]>=150 and np.hypot(x[2],x[3])<=11]; L.append((f["index"],H[0][2],H[0][3],H[0][0]) if H else None)
        Z=np.array([x for x in L if x]); V=[]
        for img,q,tg in W:
            H=[x for x in lr.register(mm,img,mm.q(q),tg)["hypotheses"] if x[4]>=150 and np.hypot(x[2],x[3])<=11]
            if H: V.append(H[0][2:4])
        V=np.array(V); d=np.hypot(Z[:,1],Z[:,2]); e=np.hypot(*V.T)
        print(f"{tn:13s} {n:8s} low n={len(Z)} median {np.median(d):.1f} p95 {np.percentile(d,95):.1f} max {d.max():.1f} score {Z[:,3].mean():.2f} | wall n={len(V)} median {np.median(e):.1f} max {e.max():.1f} mean ({V[:,0].mean():+.1f},{V[:,1].mean():+.1f})",flush=True)
        if n=="M3": print("     M3 low:",[(int(a),round(b,1),round(cc,1)) for a,b,cc,_ in Z])
np.save("/mnt/hdd/mahjongbot/calib_logs/template_phys.npy",phys); np.save("/mnt/hdd/mahjongbot/calib_logs/sheet_plane.npy",C)
