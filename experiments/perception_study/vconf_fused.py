"""Per slot check on the overhead subagent's labelled combined_1713 frames: D435i rule vs fused rule vs
'both must agree' (disagreement -> unsure). Truth as in calib_logs/overhead/v_conf.py. Frame 1500 was tuning."""
import sys; sys.path[:0]=["/mnt/hdd/mahjongbot/calib_logs/overhead"]
from common import *
from scripts import stack_height as sh
from scripts.depth_fusion import Fusion
from collections import Counter
Z=np.load(sys.argv[1]); F=open(O+"f1713.txt").read().split(); e=sh.StackHeight(c)
truth=lambda i,k: (2 if i<1600 else 0) if int(k[1:])<=12 else 0
res={"D435i":[],"fused":[],"both agree":[]}
for i in range(0,len(F),100):
    if i==1500 or F[i] not in Z.files: continue
    d="outputs/integration/combined_1713/frames/"+F[i]; I=cv2.imread(d+"/rgb.png"); D=cv2.imread(d+"/depth.png",-1)
    e.estimate(I,D); slots={p.key:p.xy for p in e.places if p.wall}
    f=Fusion(c,e.reg); Dh=f.d435(D)
    try: Fh=f.fuse(Dh,f.moge(Z[F[i]].astype(np.float32),f.paper(I,Dh)))
    except ValueError as x: print(i,"skip",x); continue
    a=sh.depth_tops(c,e.reg,D,slots); b=f.tops(Fh,slots)
    for k in slots:
        t=truth(i,k); x=sh.depth_count(a[k])[0]; y=sh.depth_count(b[k])[0]
        res["D435i"].append((t,x)); res["fused"].append((t,y)); res["both agree"].append((t,x if x==y else None))
    print(i,"done",flush=True)
for n,p in res.items():
    C=Counter(p); dec=[q for q in p if q[1] is not None]; wrong=[q for q in dec if q[0]!=q[1]]
    print(f"{n:11s} n={len(p)} decided {len(dec)} wrong {len(wrong)} unsure {len(p)-len(dec)} | "+" ".join(f"t{t}->{a}:{C[(t,a)]}" for t in (0,2) for a in (0,1,2,None) if C[(t,a)]))
