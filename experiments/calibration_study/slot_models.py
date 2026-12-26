import sys, json, numpy as np, cv2
sys.path[:0]=["scripts","."]
from pathlib import Path
import scripts.calib_balanced as cb
from real_arm_model import fit_tile_wrist
from scripts import grasp_tile as gt, layout_register as lr
from scripts.replay_wrist import paired_frames
R=Path("/mnt/hdd/mahjongbot/grasp_runs")
new=cb.current_model("right"); old=cb.original_model("right"); old.base=np.array([-0.252635,-0.185,0.0024])
for r in ("20261215-000211-dry","20261215-004324-dry","20261215-012455-dry","20261215-013924-dry","20261215-200830-grasp","20261215-222126-grasp","20261215-201231-grasp","20261215-211704-grasp","20261215-212437-grasp"):
    ev=json.load(open(R/r/"events.json")); tg=next(e["layout_target"] for e in ev if "layout_target" in e); st=next(e["web_start"] for e in ev if "web_start" in e)
    fr=[(p,q) for p,q,pu,ex in paired_frames(R/r,ev) if p.exists() and "OVERWRITTEN" not in pu]
    if not fr:
        pos=None
        for e in ev:
            if "slot_check_refused" in e or any("STOPPED" in str(e.get("status","")) for _ in (0,)): break
            x=e.get("reply") or {}
            if isinstance(x.get("pos"),dict) and len(x["pos"])>=5: pos=x["pos"]
        p=R/r/"slot_check_wrist.png"; p=p if p.exists() else R/r/"hover_wrist.png"; fr=[(p,pos)]
    p,q_=fr[0]; img=cv2.imread(str(p)); c=np.array(tg["center_mm"][:2],float); z=tg["center_mm"][2]/1000
    for n,m in (("old",old),("new",new)):
        q=m.q(q_); T=fit_tile_wrist(m,img,q,z=z,tile_size_mm=(30.,22.),yaw_deg=tg["yaw_deg"])[0]; reg=lr.register(m,img,q,c); h=reg["hypotheses"][0]
        d=[np.round(lr.to_table(h,np.array(reg["centre"]),[t["x_mm"],t["y_mm"]])-c,1).tolist() for t in T]
        try: t,i=gt.wall_slot_check(m,img,q,T,c,tg["yaw_deg"],st["layout"]["match"]); v=f"ACCEPT margin {i['margin_mm']}"
        except ValueError as e: v="refuse: "+str(e)[:75]
        print(r[4:15],p.name[:22],tg["slot"],tg["layer"],n,"tip",(m.tip(q)*1000).round(0).tolist(),"shift (%.1f,%.1f,%+.0f)"%(h[2],h[3],h[1]),"tiles minus slot",d,"->",v)
