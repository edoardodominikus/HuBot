"""SAM 3 on an enlarged crop around the wall seeds (the full frame was shrunk to 644 px: tiles only ~15 px)."""
import os,sys,json,time,numpy as np,cv2,torch
from ultralytics.models.sam import SAM3Predictor,SAM3SemanticPredictor
OUTD=sys.argv[1]; F=json.load(open(OUTD+"/frames.json")); W="/mnt/linux-data/edoardo/models/sam/sam3.pt"; SZ=1008
tot=len(F)*2; n=0
def save(tag,i,m,sc,ms): np.savez_compressed(f"{OUTD}/{tag}_{i}.npz",m=np.packbits(np.asarray(m,bool),axis=-1),shape=np.array(np.shape(m)),scores=np.asarray(sc,float),ms=ms)
def crop_of(s,img):
    x0,y0=np.maximum(s.min(0)-60,0).astype(int); x1,y1=np.minimum(s.max(0)+60,[img.shape[1],img.shape[0]]).astype(int); return x0,y0,x1,y1
def back(mk,box,shape):
    x0,y0,x1,y1=box; out=np.zeros((len(mk),*shape[:2]),bool)
    for j,m in enumerate(mk): out[j,y0:y1,x0:x1]=cv2.resize(m.astype(np.uint8),(x1-x0,y1-y0),interpolation=cv2.INTER_NEAREST)>0
    return out
Pp=SAM3Predictor(overrides=dict(conf=0.25,task="segment",mode="predict",model=W,half=True,save=False,verbose=False,imgsz=SZ))
for i,r in enumerate(F):
    n+=1; print(f"progress {n}/{tot}",flush=True); img=cv2.imread(r["frame"]); s=np.array(r["seeds"]); b=crop_of(s,img); c=img[b[1]:b[3],b[0]:b[2]]
    q=s-[b[0],b[1]]; pts=[[q[k].tolist(),(q[k-1] if k>0 else q[k+1]).tolist(),(q[k+1] if k<len(q)-1 else q[k-1]).tolist()] for k in range(len(q))]
    t=time.time(); Pp.set_image(c); res=Pp(points=pts,labels=[[1,0,0]]*len(q))[0]; ms=(time.time()-t)*1000
    mk=res.masks.data.cpu().numpy()>0.5 if res.masks is not None else np.zeros((0,*c.shape[:2]),bool)
    save("crop_sam3pt_posneg",i,back(mk,b,img.shape),np.ones(len(mk)),ms); print("pt",i,len(mk),"%.0f ms"%ms,flush=True)
Ps=SAM3SemanticPredictor(overrides=dict(conf=0.2,task="segment",mode="predict",model=W,half=True,save=False,verbose=False,imgsz=SZ))
for i,r in enumerate(F):
    n+=1; print(f"progress {n}/{tot}",flush=True); img=cv2.imread(r["frame"]); s=np.array(r["seeds"]); b=crop_of(s,img); c=img[b[1]:b[3],b[0]:b[2]]
    t=time.time(); Ps.set_image(c); res=Ps(text=["green rectangular tile"])[0]; ms=(time.time()-t)*1000
    mk=res.masks.data.cpu().numpy()>0.5 if res.masks is not None else np.zeros((0,*c.shape[:2]),bool)
    sc=res.boxes.conf.cpu().numpy() if res.boxes is not None and len(res.boxes) else np.ones(len(mk))
    save("crop_sam3_green-rectangular-tile",i,back(mk,b,img.shape),sc,ms); print("text",i,len(mk),"%.0f ms"%ms,flush=True)
