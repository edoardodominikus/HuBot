import sys; sys.path[:0]=["/mnt/hdd/mahjongbot/calib_logs/overhead","/mnt/hdd/mahjongbot/calib_logs/moge_test"]
from common import *
from scripts import stack_height as sh
S="/mnt/hdd/mahjongbot/calib_logs/moge_test/seg/"; F=json.load(open(S+"frames.json")); pics=[]
def table(reg,uv,z):
    uv=np.atleast_2d(uv); r=np.c_[(uv-[reg.K[0,2],reg.K[1,2]])/[reg.K[0,0],reg.K[1,1]],np.ones(len(uv))]@reg.R
    return (reg.eye+r*((z-reg.eye[2])/r[:,2:]))[:,:2]
A=[]
for i,r in enumerate(F):
    I=cv2.imread(r["frame"]); reg=sh.register(c,I); z=np.load(S+f"crop_sam3_green-rectangular-tile_{i}.npz"); s=tuple(z["shape"]); m=np.unpackbits(z["m"],axis=-1)[...,:s[-1]].astype(bool); sc=z["scores"]
    seeds=np.array(r["seeds"],float); s3=table(reg,seeds,28); y0=np.median(s3[:,1]); T=[]
    for a,q in zip(m,sc):
        if q<.5: continue
        v,u=np.nonzero(a)
        if len(u)<60: continue
        cs,_=cv2.findContours(a.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE); q3=table(reg,max(cs,key=len).reshape(-1,2).astype(float),28)
        xy=table(reg,[u.mean(),v.mean()],28)[0]; w=np.ptp(np.percentile(q3[:,0],[2,98])); h=np.ptp(np.percentile(q3[:,1],[2,98]))
        if abs(xy[1]-y0)<8 and h>18: T.append((xy[0],xy[1],w,h,q,a))
    T.sort(key=lambda t:t[0]); x=np.array([t[0] for t in T]); k=np.cumsum(np.r_[0,np.round(np.diff(x)/22.4)]); b,a0=np.polyfit(k,x,1); e=x-(a0+b*k); A+=e.tolist()
    print(i,"tops",len(T),"pitch fit %.2f"%b,"residual sd %.2f max %.2f"%(e.std(),abs(e).max()),"size %.1f x %.1f"%(np.median([t[2] for t in T]),np.median([t[3] for t in T])),"y sd %.2f"%np.std([t[1] for t in T]))
    if i in (0,5,8):
        lo=np.maximum(seeds.min(0)-35,0).astype(int); hi=(seeds.max(0)+40).astype(int); Z=4; J=cv2.resize(I[lo[1]:hi[1],lo[0]:hi[0]],None,fx=Z,fy=Z,interpolation=cv2.INTER_CUBIC); K2=J.copy()
        for t in T:
            mm=cv2.resize(t[5][lo[1]:hi[1],lo[0]:hi[0]].astype(np.uint8),(J.shape[1],J.shape[0]),interpolation=cv2.INTER_LINEAR); cs,_=cv2.findContours(mm,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE); cv2.drawContours(K2,cs,-1,(255,90,255),2)
        for p in seeds: cv2.circle(K2,tuple(((p-lo)*Z).astype(int)),6,(0,255,255),-1)
        pics.append(np.hstack([J,K2]))
print("all residuals sd %.2f p95 %.2f"%(np.std(A),np.percentile(np.abs(A),95)))
H=min(p.shape[0] for p in pics); cv2.imwrite("/mnt/hdd/mahjongbot/calib_logs/moge_test/seg/sam_zoom.png",np.hstack([p[:H] for p in pics]))
