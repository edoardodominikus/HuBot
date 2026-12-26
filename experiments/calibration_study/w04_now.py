import sys, json, numpy as np, cv2
sys.path[:0]=["scripts","."]
from pathlib import Path
import scripts.calib_balanced as cb
from scripts import layout_register as lr
from scripts.layout_target import WALL
from scripts.pickup_check import PickupCheck
R=Path("/mnt/hdd/mahjongbot/grasp_runs"); m=cb.current_model("right"); V=[]
for r,f in (("20261216-141520-grasp","f001_align108_wrist.png"),("20261216-141706-grasp","f002_align59_wrist.png")):
    d=R/r; ev=json.load(open(d/"events.json")); rec=next(e["frame"] for e in ev if "frame" in e and e["frame"]["file"]==f) if any("frame" in e and e["frame"]["file"]==f for e in ev) else next(e["frame"] for e in ev if "frame" in e)
    I=cv2.imread(str(d/rec["file"])); q=m.q(rec["q_raw"]); 
    for k in ("W03","W04","W05","W06","W07"):
        x,y=WALL[k][0]
        for z,c in ((.014,(255,255,0)),(.028,(255,0,255))): 
            P=np.array([[x-11,y-15,z*1000],[x+11,y-15,z*1000],[x+11,y+15,z*1000],[x-11,y+15,z*1000]])/1000; P[:,:2]-=np.array([-1.5,2.5])/1000
            uv=m.project(q,P).round().astype(np.int32); cv2.polylines(I,[uv],True,c,2)
        cv2.putText(I,k,tuple(int(v) for v in uv[1]+[8,0]),0,.6,(0,0,255),2)
    c=m.project(q,np.array([[.02,-.185,.014]]))[0]; x0=int(np.clip(c[0]-230,0,820)); y0=int(np.clip(c[1]-230,0,260)); V.append(cv2.resize(I[y0:y0+460,x0:x0+460],(760,760)))
cv2.imwrite("/mnt/hdd/mahjongbot/calib_logs/w04_now.png",np.hstack(V))
O=cv2.imread(str(R/"20261216-141520-grasp/start_overhead.png")); c=PickupCheck("outputs/lack_d435i/table_20261214_170338_034161/marker_pose.json","outputs/integration/d435i_factory_20261214.json")
for k in [f"W{i:02}" for i in range(1,13)]:
    x,y=WALL[k][0]
    for z,col in ((14,(255,255,0)),(28,(255,0,255))): cv2.polylines(O,[c.s.project([[x-11,y-15,z],[x+11,y-15,z],[x+11,y+15,z],[x-11,y+15,z]]).round().astype(np.int32)],True,col,1)
p=c.s.project([[60,-185,14]])[0]; x0,y0=int(p[0]-170),int(p[1]-170); cv2.imwrite("/mnt/hdd/mahjongbot/calib_logs/w04_over.png",cv2.resize(O[max(0,y0):y0+340,x0:x0+340],(1020,1020),interpolation=cv2.INTER_CUBIC))
