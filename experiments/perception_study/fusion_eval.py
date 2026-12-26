import sys,json; sys.path[:0]=["/mnt/hdd/mahjongbot/calib_logs/moge_test"]
from fusion import *
import os
LIVE=os.environ.get('LIVE_MASK')=='1'
npz=sys.argv[1]; save=sys.argv[2] if len(sys.argv)>2 else None
Z=np.load(npz); rows=[]; first=None
for key in Z.files:
    f=key.replace("|","/"); f=f if f.endswith("rgb.png") else "outputs/integration/combined_1713/frames/%s/rgb.png"%key
    img=cv2.imread(f); x,*_=solve(img); R,t=pose(x)
    box,iou=fit_box(img,R,t,WALLS["right"]); tz,hit=truth(R,t,box)
    paper,tab=paper_mask(img,R,t,hit)
    if LIVE:   # 2026-12-16 review: a mask the live system can build (no truth box): D435i height < 5 mm, bright, not green
        Dl=d435_map(f.replace("rgb.png","depth.png"),R,t); hsv=cv2.cvtColor(img,cv2.COLOR_BGR2HSV); g=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
        bad=((cv2.inRange(hsv,(25,40,25),(95,255,255))>0)|(cv2.medianBlur(g,15)<110)|~(np.nan_to_num(Dl,nan=99)<5)).astype(np.uint8)
        paper=tab&(cv2.distanceTransform(1-bad,cv2.DIST_L2,5)>14)
    band=tab&(cv2.distanceTransform((~hit).astype(np.uint8),cv2.DIST_L2,5)<25)
    x0,x1,y0,y1=box; P=np.array([[xc,(y0+y1)/2,28.] for xc in np.arange(x0+11,x1,22)]); uv=cv2.projectPoints(P,cv2.Rodrigues(R)[0],t,K,None)[0].reshape(-1,2)
    slots=[tuple(np.rint(p).astype(int)) for p in uv if 5<p[0]<W_-5 and 5<p[1]<H_-5]
    D=d435_map(f.replace("rgb.png","depth.png"),R,t); M=moge_map(Z[key].astype(float),R,t,paper)
    cand={"D435i":D,"MoGe-2":M}
    for s in (8,16): cand[f"fused s{s}"]=fuse(D,M,s)
    for s in (8,16,32,64): cand[f"flat s{s}"]=fuse_flat(D,M,s)
    for n,Hm in cand.items(): r=score(n,Hm,tz,hit,band,slots); r["frame"]=f; r["iou"]=iou; rows.append(r)
    if first is None: first=(f,img,D,M,cand,tz,band)
import collections; g=collections.defaultdict(list)
for r in rows: g[r["name"]].append(r)
print("frames",len(Z.files),"wall fit IoU",np.round([r["iou"] for r in rows if r["name"]=="D435i"],2).tolist())
print(f"{'method':14s} {'MAE mm':>7s} {'layer ok':>9s} {'bleed med':>9s} {'bleed p90':>9s} {'top mean':>9s} {'top min':>8s}")
for n,l in g.items(): print(f"{n:14s} "+" ".join(f"{np.mean([r[k] for r in l]):9.2f}" for k in ("mae","layer_ok","edge_bleed","edge_p90","tops","tops_min")))
if save: np.savez_compressed(save,**{k:v for k,v in first[4].items()},tz=first[5],band=first[6]); open(save+".frame","w").write(first[0])
