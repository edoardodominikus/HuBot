import sys; sys.path[:0]=["/mnt/hdd/mahjongbot/calib_logs/overhead"]
from common import *
from collections import Counter
from scripts import overhead_perception as op, stack_height as sh
J=json.load(open("/mnt/hdd/mahjongbot/calib_logs/moge_test/labelled.json")); ov=op.Overhead(c,None); A={k:Counter() for k in("D435i","fused","SAM right","final")}; bad=Counter(); ms=[]
for i,r in J.items():
    d="outputs/integration/combined_1713/frames/"+r["frame"]; I=cv2.imread(d+"/rgb.png"); D=cv2.imread(d+"/depth.png",-1); rows=sh.for_check(c).estimate(I,D)
    try: q=ov.compute((1,I,D),r)
    except ValueError as x: print(i,"skip",x); continue
    ms.append(q["fusion_ms"]); out=op.second_opinion(rows,q["counts"],1,q["sam"])
    for k,v in out.items():
        n=int(k[1:]); t=(2 if int(i)<1600 else 0) if n<=12 else 0
        for nm,y in (("D435i",v["d435_height"]),("fused",v["fused_height"]),("final","conflict" if v["conflict"] else v["height"])): A[nm][(t,y)]+=1
        if n<=12: A["SAM right"][(t,v["sam_height"])]+=1
        if v["conflict"]: bad[v["reason"]]+=1
for k,v in A.items(): print(k,dict(v))
print(bad.most_common(30)); print("compute ms median",np.median(ms),"max",max(ms))
