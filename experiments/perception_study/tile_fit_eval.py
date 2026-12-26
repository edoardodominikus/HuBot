import sys; sys.path[:0]=["/mnt/hdd/mahjongbot/calib_logs/overhead"]
from common import *
import time
from scripts import stack_height as sh, tile_fit as tf
from scripts.depth_fusion import Fusion
from scripts.live_perception import unpack_depth
J=json.load(open("/mnt/hdd/mahjongbot/calib_logs/moge_test/real_runs.json")); e=sh.StackHeight(c); ms=[]
for f,r in J.items():
    d=f.split("/")[-2]
    if "start" not in f: continue
    I=cv2.imread(f); E=json.load(open(os.path.dirname(f)+"/events.json")); e.estimate(I,None); slots={p.key:p.xy for p in e.places if p.wall}; F=Fusion(c,e.reg); M=F.moge(unpack_depth(r["moge"]),F.paper(I,np.zeros((720,1280))))
    t=time.perf_counter(); pl=[tf.place(q["poly"],e.reg,M) for q in r["tiles"]]; ms.append((time.perf_counter()-t)*1e3)
    by={}
    for p in pl:
        if p["layers"]:
            k,x=min(slots.items(),key=lambda kv:np.hypot(*(np.array(kv[1])-p["xy"]))); o=np.array(p["xy"])-x
            if abs(o[0])<11 and abs(o[1])<12 and (k not in by or p["iou"]>by[k][3]): by[k]=(p["layers"],*o.round(1).tolist(),p["iou"],p["top_mm"],p["yaw_deg"])
    lt=next((x["layout_target"] for x in E if "layout_target" in x),{}); al=[x for x in E if "align" in x and "tile_mm" in x]; s=lt.get("slot")
    line=f"{d[4:]:<18} R:"+"".join(str(by[f"W{i:02}"][0]) if f"W{i:02}" in by else "." for i in range(1,13))+" L:"+"".join(str(by[f"W{i:02}"][0]) if f"W{i:02}" in by else "." for i in range(40,28,-1))
    if s: line+=f" | {s} {lt['layer']} fit {by.get(s)}"+(f" wrist {[(np.array(a['tile_mm'])-slots[s]).round(1).tolist() for a in al]}" if al else "")
    print(line)
    if d in("20261216-162501-grasp","20261216-141706-grasp","20261216-162802-grasp"): print("    ",by,"\n     rejected",[(p["why"],p["iou"]) for p in pl if not p["layers"]])
print("ms per frame",np.median(ms),"max",max(ms))
