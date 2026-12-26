import sys; sys.path[:0]=["/mnt/hdd/mahjongbot/calib_logs/overhead"]
from common import *
from scripts import stack_height as sh, overhead_perception as op
from scripts.depth_fusion import Fusion
from scripts.live_perception import unpack_depth
J=json.load(open("/mnt/hdd/mahjongbot/calib_logs/moge_test/real_runs.json")); e=sh.StackHeight(c); rows=[]
for f,r in J.items():
    d=f.split("/")[-2]; I=cv2.imread(f); E=json.load(open(os.path.dirname(f)+"/events.json")) if os.path.exists(os.path.dirname(f)+"/events.json") else []
    est=e.estimate(I,None); slots={p.key:p.xy for p in e.places if p.wall}; F=Fusion(c,e.reg); z=unpack_depth(r["moge"])
    try: M=F.moge(z,F.paper(I,np.zeros((720,1280))))
    except ValueError as x: print(d,x); continue
    T=F.tops(M,slots); cnt={k:sh.depth_count(t)[0] for k,t in T.items()}
    ov=op.Overhead(c,None); tl={t["slot"]:t for t in ov._tiles(r.get("tiles") or [],M,F,slots) if t["slot"]}
    lt=next((x["layout_target"] for x in E if "layout_target" in x),{}); al=[x for x in E if "align" in x and "tile_mm" in x]
    s=lt.get("slot"); out=f"{d[4:]:<20}{f.split('_')[-2].split('/')[-1]:<6} R:"+"".join("?" if cnt[f"W{i:02}"] is None else str(cnt[f"W{i:02}"]) for i in range(1,13))+" sam:"+"".join("x" if f"W{i:02}" in tl else "." for i in range(1,13))+" L:"+"".join("?" if cnt[f"W{i:02}"] is None else str(cnt[f"W{i:02}"]) for i in range(40,28,-1))+" sam:"+"".join("x" if f"W{i:02}" in tl else "." for i in range(40,28,-1))
    if s and "start" in f:
        out+=f" | {s} {lt['layer']} d435 {lt.get('depth_mm')} moge {T[s][0] and round(T[s][0],1)} sam off {tl[s]['offset_mm'] if s in tl else None}"
        if al: w=np.array(al[0]["tile_mm"])-slots[s]; out+=f" wrist off {w.round(1).tolist()}"; rows.append((s in tl and tl[s]["offset_mm"],w))
    print(out)
