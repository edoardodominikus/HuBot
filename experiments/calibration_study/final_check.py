import sys, json, yaml, numpy as np, cv2
sys.path[:0]=["/mnt/hdd/mahjongbot/calib_logs","scripts","."]
import diag_aruco as D, scripts.calib_fit as cf
from scripts import layout_register as lr
from scripts.calib_sweep import look_at
from real_arm_model import RealArmModel, ARM
from scipy.spatial.transform import Rotation
lr.TEMPLATE_MM=np.load("/mnt/hdd/mahjongbot/calib_logs/template_slide.npy")
m0=D.m0; nom=RealArmModel(arm="right"); nom.base=np.array([-0.252635,-0.185,0.0024])
ms={"website":nom,"M0":m0}
for n in ("M2","M3"): j=json.load(open(f"/mnt/hdd/mahjongbot/calib_logs/joint2_{n}.json")); ms[n]=cf.apply(m0,j["names"],np.array(j["x"]))
g=D.R/"20261215-200830-grasp"; ev=json.load(open(g/"events.json")); pos=None; snaps={}
for e in ev:
    r=e.get("reply") or {}
    if isinstance(r.get("pos"),dict) and len(r["pos"])>=5: pos=r["pos"]
    if "call" in e and e["call"]["cmd"]=="gripper" and r.get("stalled") and "closed" not in snaps: snaps["closed"]=dict(pos)
img=cv2.imread(str(g/"closed_wrist.png"))
for n,m in ms.items():
    q=m.q(snaps["closed"]); a,b=m.jaw_tips(q,2046); P=np.asarray(look_at(m,q)[0],float)
    H=[h for h in lr.register(m,img,q,P,half_mm=60)["hypotheses"] if np.hypot(h[2],h[3])<=11]; h=H[0] if H else None
    near,_=m.project(q,[a,a]); uv=m.project(q,[a])[0]
    # tile top centre seen in the photo (corners of the green top face), put on the 14 mm plane
    c=np.array([[640,475],[777,470],[780,570],[645,572]],float).mean(0)
    Rm,pc=m.camera(q); ray=Rm@np.r_[cv2.undistortPoints(c.reshape(1,1,2),m.K,m.dist).ravel(),1]; X=pc+ray*((0.014-pc[2])/ray[2])
    u=(b-a)[:2]/np.linalg.norm((b-a)[:2]); jaw=a[:2]+u*0.015
    d=(X[:2]-jaw)*1000; print(f"{n:8s} at the real grip: print error {None if h is None else (round(h[2],1),round(h[3],1),'pts',h[4])} | tile centre minus jaw centre: along jaws {d@u:+.1f} mm, across {d@np.array([-u[1],u[0]]):+.1f} mm | jaw tip z {a[2]*1000:.1f} | fixed tip px {uv.round().tolist()} (photo: inner edge x~655, finger 494-564 in y)")
m=ms["M3"]
cand=dict(arm="right",model="M3 balanced (marker corners + one vote per low frame, slide sheet)",base_position_m=np.round(m.base,5).tolist(),joint_zeros_raw=dict(zip(ARM,np.round(m.zero,2).tolist())),mount_rotvec=np.round(Rotation.from_matrix(m.mount_R).as_rotvec(),5).tolist(),mount_t_m=np.round(m.mount_t,5).tolist(),validation_mm=dict(marker_cv_median=1.8,low_heldout_median=2.8,low_heldout_max=5.1,wall_median=2.2,wall_max=4.2),note="CANDIDATE, not installed")
import os; os.makedirs("outputs/calibration/right/fit_20261216_balanced",exist_ok=True)
yaml.safe_dump(cand,open("outputs/calibration/right/fit_20261216_balanced/candidate.yaml","w"),sort_keys=False); print("installed model in use:",RealArmModel(arm="right").calibration_file)
# same held-out low poses, correct sheet, all models
I=[f for f in cf.label_low(cf.load_frames([D.R/"20261216-121904-dry",D.R/"20261216-122658-dry"]),m0) if f["low"] and f["role"]=="validation"]
for n,m in ms.items():
    s=[]
    for f in I:
        q=m.q(f["raw"]); H=lr.register(m,cv2.imread(f["file"]),q,np.asarray(look_at(m,q)[0],float))["hypotheses"]; H=[h for h in H if np.hypot(h[2],h[3])<=11 and h[4]>=150]; s.append(np.hypot(*H[0][2:4]) if H else 11)
    print(n,"held-out low (right sheet):",np.round(s,1).tolist(),"median",round(float(np.median(s)),1))
