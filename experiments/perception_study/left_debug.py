import sys; sys.path[:0]=["/mnt/hdd/mahjongbot/calib_logs/overhead"]
from common import *
from scripts import stack_height as sh
from scripts.depth_fusion import Fusion
Z=np.load(sys.argv[1]); e=sh.StackHeight(c); key=Z.files[-1]
d="outputs/integration/combined_1713/frames/"+key; I=cv2.imread(d+"/rgb.png"); D=cv2.imread(d+"/depth.png",-1)
e.estimate(I,D); f=Fusion(c,e.reg); Dh=f.d435(D); P=f.paper(I,Dh); Mh=f.moge(Z[key].astype(np.float32),P); Fh=f.fuse(Dh,Mh)
for k in ("W29","W35","W40","W06"):
    p=[x for x in e.places if x.key==k][0]; uv=e.reg.project([[*p.xy,0.]])[0].astype(int); u,v=uv
    sl=np.s_[v-6:v+7,u-6:u+7]
    print(k,"uv",uv.tolist(),"D435i %.1f MoGe %.1f fused %.1f paper px nearby %d"%(np.nanmedian(Dh[sl]),np.nanmedian(Mh[sl]),np.nanmedian(Fh[sl]),P[v-40:v+41,u-40:u+41].sum()))
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
fig,ax=plt.subplots(1,4,figsize=(20,4)); 
for a,(n,m) in zip(ax,(("photo",None),("D435i",Dh),("MoGe",Mh),("fused",Fh))):
    a.set_title(n); a.axis("off")
    a.imshow(cv2.cvtColor(I,cv2.COLOR_BGR2RGB)[100:500,250:1100] if m is None else np.clip(m,-5,30)[100:500,250:1100],cmap=None if m is None else "viridis")
    if m is None: a.contour(P[100:500,250:1100],[0.5],colors="r",linewidths=.6)
plt.tight_layout(); plt.savefig("/mnt/hdd/mahjongbot/calib_logs/moge_test/left_debug.png",dpi=80)
