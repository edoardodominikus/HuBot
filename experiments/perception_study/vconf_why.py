import sys; sys.path[:0]=["/mnt/hdd/mahjongbot/calib_logs/overhead"]
from common import *
from scripts import stack_height as sh
from scripts.depth_fusion import Fusion
from collections import Counter
Z=np.load(sys.argv[1]); F=open(O+"f1713.txt").read().split(); e=sh.StackHeight(c); C=Counter(); ex={}
for i in range(0,len(F),300):
    d="outputs/integration/combined_1713/frames/"+F[i]; I=cv2.imread(d+"/rgb.png"); D=cv2.imread(d+"/depth.png",-1)
    e.estimate(I,D); slots={p.key:p.xy for p in e.places if p.wall}; f=Fusion(c,e.reg); Dh=f.d435(D); Fh=f.fuse(Dh,f.moge(Z[F[i]].astype(np.float32),f.paper(I,Dh)))
    b=f.tops(Fh,slots)
    for k in slots:
        n,why=sh.depth_count(b[k])
        if n is None: key=(("R" if int(k[1:])<=12 else "L"),why.split("(")[0].split(" mm")[0][:28]); C[key]+=1; ex.setdefault(key,(i,k,[None if x is None else round(x,1) for x in b[k]]))
for k,v in C.most_common(): print(v,k,"e.g. frame %d %s (median, points, p20, p80) %s"%ex[k])
