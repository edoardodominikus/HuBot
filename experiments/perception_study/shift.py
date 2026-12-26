import sys; sys.path[:0]=["/mnt/hdd/mahjongbot/calib_logs/overhead"]
from common import *
from a5 import field,solve
Rm,tt=c.s.R,c.s.t; Ki=np.linalg.inv(K)
def mm(uv): r=np.c_[uv,np.ones(len(uv))]@Ki.T@Rm; o=-tt@Rm; return (r*(-o[2]/r[:,2:])+o)[:,:2]
for f in (R+"20261216-141520-grasp/start_overhead.png",R+"20261216-141706-grasp/end_overhead.png","outputs/integration/combined_1713/frames/803904032916703/rgb.png"):
    im=cv2.imread(f); x,P,tgt,w=solve(im); d=mm(tgt)-P[:,:2]
    print(f[-50:],"patches",len(P),"all: median shift mm",np.median(d,0).round(1),"| by side", {n:(int(k.sum()),np.median(d[k],0).round(1).tolist() if k.any() else None, np.median(np.linalg.norm(d[k],axis=1)).round(1)) for n,k in dict(right=P[:,1]<-100,middle=abs(P[:,1])<=100,left=P[:,1]>100).items()})
    e=mm(proj(P,x)); print("   left after re-aligning to the print", np.median(np.linalg.norm(mm(tgt)-e,axis=1)).round(1),"mm")
