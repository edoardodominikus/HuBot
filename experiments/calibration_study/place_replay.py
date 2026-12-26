import sys, json, numpy as np, cv2
sys.path[:0]=["scripts","."]
from pathlib import Path
import scripts.calib_balanced as cb
from scripts import grasp_tile as gt
g=Path("/mnt/hdd/mahjongbot/grasp_runs/20261216-140751-grasp"); ev=json.load(open(g/"events.json")); pos=None; ls=None; hold=None
for e in ev:
    if "slot_check" in e: ls=e["slot_check"]["shift_mm"]
    if "place_check_refused" in e: break
    r=e.get("reply") or {}
    if isinstance(r.get("pos"),dict) and len(r["pos"])>=5: pos=r["pos"]
I=cv2.imread(str(g/"place_check_wrist.png")); dest=np.array([-3.5,-66.5]); new=cb.current_model("right"); old=cb.original_model("right"); old.base=np.array([-0.252635,-0.185,0.0024])
C=np.float32([[474,168],[740,312],[362,425]]).reshape(-1,1,2); cv2.cornerSubPix(cv2.cvtColor(I,cv2.COLOR_BGR2GRAY),C,(9,9),(-1,-1),(3,50,.01)); C=C.reshape(-1,2)
X=np.array([[48,48],[48,-48],[-48,48]],float)
for n,m in (("old model",old),("new model",new)):
    q=m.q(pos); Rm,p=m.camera(q); P=[]
    for c in C:
        d=Rm@np.r_[cv2.undistortPoints(c.reshape(1,1,2),m.K,m.dist).ravel(),1]; P.append((p+d*(-p[2]/d[2]))[:2]*1000)
    print(n,"true error at the marker corners (table minus model, mm):",np.round(X-np.array(P),1).tolist(),"mean",np.round((X-np.array(P)).mean(0),1).tolist(),"tip",(m.tip(q)*1000).round(1).tolist())
q=new.q(pos); a=new.tip(q); _,R=new.gripper_pose(q); u=new.closing_dir(q); local=R.T@np.r_[u[:2]/np.linalg.norm(u[:2])*.015,0]
c=a+R@local; cs=[c+R@np.r_[sx*.017,sy*.017,dz] for sx in (-1,1) for sy in (-1,1) for dz in (-.01,.01)]; hide=cv2.convexHull(np.round(new.project(q,cs)).astype(np.int32)).reshape(-1,2)
xy,i=gt.destination_check(new,I,q,dest,hide,ls); print("NEW CHECK accepts:",i["accepted_by"],"shift",np.round(i["shift_mm"],1),"pick shift",np.round(ls,1),"margin",i["margin_mm"],"-> goal",np.round(xy,1))
for bad in ([8,-6],[-9,9]):
    try: gt.destination_check(new,I,q,dest,hide,bad); print("prior",bad,"accepted")
    except ValueError as e: print("pick error",bad,"(disagrees): refused,",str(e)[:60])
f=new.calibration_file; new.calibration_file=None
try: gt.destination_check(new,I,q,dest,hide,ls); print("uncalibrated accepted")
except ValueError as e: print("uncalibrated arm: still refused")
