import sys, json, yaml, numpy as np, cv2
sys.path[:0]=["scripts","."]
from pathlib import Path
import scripts.calib_balanced as cb, scripts.calib_fit as cf
from real_arm_model import ARM, fit_tile_wrist
from scipy.spatial.transform import Rotation
from scripts import grasp_tile as gt, layout_register as lr
from scripts.layout_target import WALL
from scripts.calib_sweep import look_at
R=Path("/mnt/hdd/mahjongbot/grasp_runs"); now=cb.current_model("left"); new=cb.original_model("left")
c=yaml.safe_load(open("outputs/calibration/left/fit_20261216-132738-dry/candidate.yaml"))
new.base=np.array(c["base_position_m"]); new.zero=np.array([c["joint_zeros_raw"][j] for j in ARM]); new.mount_R=Rotation.from_rotvec(c["mount_rotvec"]).as_matrix(); new.mount_t=np.array(c["mount_t_m"])
fr=cf.label_low(cf.load_frames([R/"20261216-132738-dry"]),cb.original_model("left")); im={f["key"]:cv2.imread(f["file"]) for f in fr}
mk=cb.marker_frames(fr,im); e=sorted(((round(cb.marker_mm(new,f),1),f["index"],f["role"],round(96/f["mm"]),np.round(look_at(new,new.q(f["raw"]))[0]).tolist(),round(look_at(new,new.q(f["raw"]))[2])) for f in mk),reverse=True)
print("worst marker frames (mm, pose, role, px, look-at, tilt):",e[:6]); 
hi=[f["index"] for f in fr if not f["low"] and f["key"] not in {m["key"] for m in mk}]; print("high poses without marker:",hi)
rep=[(f["index"],f["repeat_of"]) for f in fr if f["role"]=="repeat"]; M={f["index"]:f for f in mk}
for i,j in rep:
    if i in M and j in M: print("repeat",i,j,"change after encoder correction %.2f mm"%np.linalg.norm((cb.res_mm(new,M[i])-cb.res_mm(new,M[j])).mean(0)))
low=[f for f in fr if f["low"]]
for n,m in (("now",now),("new",new)): print(n,"all low shifts:",[(f["index"],None if r is None else (round(r[2][2],1),round(r[2][3],1))) for f in low for r in [cb.print_shift(m,f["raw"],im[f["key"]])]])
V=[]
for r,img,ask in (("20261215-211000-dry","slot_check_wrist.png","W38"),("20261215-204319-dry","align_z108_0_wrist.png","W40")):
    ev=json.load(open(R/r/"events.json")); pos=None
    for x in ev:
        if "slot_check_refused" in x or "align" in x: break
        y=x.get("reply") or {}
        if isinstance(y.get("pos"),dict) and len(y["pos"])>=5: pos=y["pos"]
    I=cv2.imread(str(R/r/img))
    for n,m in (("now",now),("new",new)):
        q=m.q(pos); xy=np.array(WALL[ask][0],float); H=lr.register(m,I,q,xy)["hypotheses"]; h=H[0]
        for z in (.014,.028):
            T=fit_tile_wrist(m,I,q,z=z,tile_size_mm=(30.,22.),yaw_deg=90.)[0]; s=[]
            for t in T:
                p=lr.to_table(h,xy,[t["x_mm"],t["y_mm"]]); k=min(WALL,key=lambda k:np.hypot(*(np.array(WALL[k][0])-p))); s.append(f"{k} {p[0]-WALL[k][0][0]:+.1f},{p[1]-WALL[k][0][1]:+.1f}")
            try: t,i=gt.wall_slot_check(m,I,q,T,xy,90.,dict(across_mm=8.,along_mm=15.),prior_mm=[0.,0.]); v=f"ACCEPT margin {i['margin_mm']} drift {i.get('row_drift_mm')}"
            except ValueError as ex: v="refuse "+str(ex)[:70]
            print(r[4:15],ask,n,"z",int(z*1000),"shift (%.1f,%.1f,%+.0f) score %.2f pts %d"%(h[2],h[3],h[1],h[0],h[4]),s,v)
    q=new.q(pos); v=I.copy()
    for k in [f"W{i}" for i in range(33,41)]:
        x,y=WALL[k][0]
        for z,col in ((0,(0,0,255)),(.028,(255,0,255))):
            cv2.polylines(v,[new.project(q,np.array([[x-11,y-15,z*1000],[x+11,y-15,z*1000],[x+11,y+15,z*1000],[x-11,y+15,z*1000]])/1000).round().astype(np.int32)],True,col,2)
    V.append(v)
cv2.imwrite("/mnt/hdd/mahjongbot/calib_logs/left_wall.png",cv2.resize(np.hstack(V),None,fx=.6,fy=.6))
