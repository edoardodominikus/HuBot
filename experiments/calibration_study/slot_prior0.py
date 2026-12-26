import sys, json, numpy as np, cv2
sys.path[:0]=["scripts","."]
from pathlib import Path
import scripts.calib_balanced as cb
from real_arm_model import fit_tile_wrist
from scripts import grasp_tile as gt
from scripts.layout_target import WALL
from scripts.replay_wrist import paired_frames
R=Path("/mnt/hdd/mahjongbot/grasp_runs"); m=cb.current_model("right"); M=dict(across_mm=8.,along_mm=15.)
for r,ask in (("20261215-201231-grasp",("W04","W05","W03")),("20261215-211704-grasp",("W04","W05","W03")),("20261215-203846-grasp",("W06","W07")),("20261215-200830-grasp",("W02","W01","W03"))):
    ev=json.load(open(R/r/"events.json")); fr=[(p,q) for p,q,pu,ex in paired_frames(R/r,ev) if p.exists() and "OVERWRITTEN" not in pu]
    if not fr:
        pos=None
        for e in ev:
            if "slot_check_refused" in e: break
            x=e.get("reply") or {}
            if isinstance(x.get("pos"),dict) and len(x["pos"])>=5: pos=x["pos"]
        fr=[(R/r/"slot_check_wrist.png",pos)]
    img=cv2.imread(str(fr[0][0])); q=m.q(fr[0][1])
    for k in ask:
        for z in (.014,.028):
            xy,yaw=WALL[k]; T=fit_tile_wrist(m,img,q,z=z,tile_size_mm=(30.,22.),yaw_deg=yaw)[0]
            try: t,i=gt.wall_slot_check(m,img,q,T,np.array(xy,float),yaw,M,prior_mm=[0.,0.]); v=f"ACCEPT at {np.round(np.array(i['table_mm'])-xy,1).tolist()} margin {i['margin_mm']}"
            except ValueError as e: v="refuse: "+str(e)[:60]
            print(r[4:15],"ask",k,"lower" if z<.02 else "upper",v)
