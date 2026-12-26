import sys, json, numpy as np, cv2
sys.path[:0]=["/mnt/hdd/mahjongbot/calib_logs","scripts","."]
from pathlib import Path
import scripts.calib_balanced as cb
from real_arm_model import fit_tile_wrist
from scripts import layout_register as lr
from scripts.replay_wrist import paired_frames
R=Path("/mnt/hdd/mahjongbot/grasp_runs"); m=cb.current_model("right"); out=[]
W=np.array([-185.]); slots={f"W{i:02}":-53+22*(i-1) for i in range(1,9)}
for r in ("20261215-201231-grasp","20261215-211704-grasp","20261215-212437-grasp","20261215-203846-grasp","20261215-200830-grasp"):
    ev=json.load(open(R/r/"events.json")); tg=next(e["layout_target"] for e in ev if "layout_target" in e)
    fr=[(p,q) for p,q,pu,ex in paired_frames(R/r,ev) if p.exists() and "OVERWRITTEN" not in pu]
    if not fr:
        pos=None
        for e in ev:
            if "slot_check_refused" in e: break
            x=e.get("reply") or {}
            if isinstance(x.get("pos"),dict) and len(x["pos"])>=5: pos=x["pos"]
        fr=[(R/r/"slot_check_wrist.png",pos)]
    p,q_=fr[0]; img=cv2.imread(str(p)); q=m.q(q_); c=np.array(tg["center_mm"][:2],float)
    H=[h for h in lr.register(m,img,q,c)["hypotheses"] if np.hypot(h[2],h[3])<=11]; h=H[0]
    print(r[4:15],"target",tg["slot"],tg["layer"],"print shift",(round(h[2],1),round(h[3],1)))
    for z in (.014,.028):
        T=fit_tile_wrist(m,img,q,z=z,tile_size_mm=(30.,22.),yaw_deg=90.)[0]
        s=[]
        for t in T:
            x,y=lr.to_table(h,c,[t["x_mm"],t["y_mm"]]); k=min(slots,key=lambda k:abs(slots[k]-x)); s.append(f"{k} {x-slots[k]:+.1f},{y+185:+.1f} edge {t['edge']} vis {t['visible']}")
        print("   height",int(z*1000),"mm:",s)
    v=img.copy()
    for k,x in slots.items():
        for z,col in ((.014,(255,255,0)),(.028,(255,0,255))):
            P=lr._rot(h[1]).T@(np.array([[x-11,-200],[x-11,-170],[x+11,-170],[x+11,-200]])-c-[h[2],h[3]]).T
            uv=m.project(q,np.c_[(P.T+c)/1000,np.full(4,z)]); cv2.polylines(v,[uv.round().astype(np.int32)],True,col,2)
    out.append(cv2.resize(v[60:660,420:960],None,fx=.75,fy=.75))
cv2.imwrite("/mnt/hdd/mahjongbot/calib_logs/w04_height.png",np.hstack([out[0],out[2],out[4]]))
