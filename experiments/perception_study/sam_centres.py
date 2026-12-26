"""How well do SAM 3 outline centres give each wall tile's position? Saved masks, wall straight and touching."""
import sys; sys.path[:0]=["/mnt/hdd/mahjongbot/calib_logs/overhead"]
from common import *
from scripts import stack_height as sh
S="/mnt/hdd/mahjongbot/calib_logs/moge_test/seg/"; F=json.load(open(S+"frames.json")); print({k:(np.shape(v) if isinstance(v,list) else v) for k,v in F[0].items()})
def table(reg,uv,z):
    uv=np.atleast_2d(uv); r=np.c_[(uv-[reg.K[0,2],reg.K[1,2]])/[reg.K[0,0],reg.K[1,1]],np.ones(len(uv))]@reg.R
    return (reg.eye+r*((z-reg.eye[2])/r[:,2:]))[:,:2]
E=[];P=[];W=[]
for i,r in enumerate(F):
    I=cv2.imread(r["frame"]); reg=sh.register(c,I); z=np.load(S+f"crop_sam3_green-rectangular-tile_{i}.npz"); sh_=tuple(z["shape"]); m=np.unpackbits(z["m"],axis=-1)[...,:sh_[-1]].astype(bool); sc=z["scores"]
    seeds=np.array(r["seeds"],float); s3=table(reg,seeds,28); cen=[]
    for k,s in enumerate(seeds):
        best=None
        for a,q in zip(m,sc):
            if q<.5: continue
            v,u=np.nonzero(a)
            if len(u)<40: continue
            ce=np.array([u.mean(),v.mean()]); xy=table(reg,ce,28)[0]; d=np.hypot(*(xy-s3[k]))
            if d<11 and (best is None or q>best[0]): best=(q,xy)
        cen.append(None if best is None else best[1])
    ok=[k for k in range(len(seeds)) if cen[k] is not None]; C=np.array([cen[k] for k in ok]); d=C-s3[ok]
    sp=np.diff(C[:,0])/np.diff(ok); E+=d.tolist(); P+=sp.tolist()
    print(i,r["frame"].split("/")[-4:-1],"found",len(ok),"of",len(seeds),"seed pitch %.1f"%np.median(np.abs(np.diff(s3[:,0]))),"dx med %.1f (%.1f..%.1f) dy med %.1f"%(np.median(d[:,0]),d[:,0].min(),d[:,0].max(),np.median(d[:,1])),"pitch %.1f sd %.1f"%(np.median(np.abs(sp)),np.std(np.abs(sp))))
E=np.array(E); print("all: along wall bias %.1f sd %.1f p95|err| %.1f; across bias %.1f sd %.1f"%(E[:,0].mean(),E[:,0].std(),np.percentile(abs(E[:,0]),95),E[:,1].mean(),E[:,1].std()))
