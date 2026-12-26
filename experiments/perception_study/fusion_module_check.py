import sys,time; sys.path[:0]=["/mnt/hdd/mahjongbot/calib_logs/overhead"]
from common import *
from scripts import stack_height as sh
from scripts.depth_fusion import Fusion
Z=np.load(sys.argv[1]); e=sh.StackHeight(c)
for key in Z.files[-2:]:
    d="outputs/integration/combined_1713/frames/"+key; I=cv2.imread(d+"/rgb.png"); D=cv2.imread(d+"/depth.png",-1)
    r=e.estimate(I,D); slots={p.key:p.xy for p in e.places if p.wall}
    t=time.perf_counter(); f=Fusion(c,e.reg); t1=time.perf_counter()
    Dh=f.d435(D); P=f.paper(I,Dh); Mh=f.moge(Z[key].astype(np.float32),P); Fh=f.fuse(Dh,Mh); T=f.tops(Fh,slots); t2=time.perf_counter()
    T0=sh.depth_tops(c,e.reg,D,slots)
    print(key,"setup %.0f ms, per frame %.0f ms, paper px %d"%((t1-t)*1e3,(t2-t1)*1e3,P.sum()))
    for k in [f"W{i:02}" for i in range(1,13)]+["W29","W35","W40"]:
        a,b=T0[k],T[k]; print(f"  {k} D435i {a[0] if a[0] is None else round(a[0],1)!s:>6} n{a[1]:<4} fused {b[0] if b[0] is None else round(b[0],1)!s:>6} n{b[1]:<5} -> {sh.depth_count(a)[0]} / {sh.depth_count(b)[0]}")
