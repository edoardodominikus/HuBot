"""SAM 2.1 (point seeds) and SAM 3 (text prompt, when its weights exist) on saved overhead frames. Inference only."""
import os,sys,json,time,numpy as np,cv2,torch
from ultralytics import SAM
OUTD=sys.argv[1]; F=json.load(open(OUTD+"/frames.json")); W="/mnt/linux-data/edoardo/models/sam/"
off=int(os.environ.get("PROG_OFF",0)); tot=int(os.environ.get("PROG_TOT",0)); n=[off]
def prog():
    n[0]+=1; print(f"progress {n[0]}/{tot or n[0]}",flush=True)
def save(tag,i,masks,scores,ms):
    m=np.asarray(masks,bool); np.savez_compressed(f"{OUTD}/{tag}_{i}.npz",m=np.packbits(m,axis=-1),shape=np.array(m.shape),scores=np.asarray(scores,float),ms=ms)
runs=[]
for w in ("sam2.1_b","sam2.1_l"):
    if os.path.exists(W+w+".pt"): runs+=[(w,"pos"),(w,"posneg")]
if os.path.exists(W+"sam3.pt"): runs+=[("sam3",t) for t in ("mahjong tile","green rectangular tile")]+[("sam3pt","posneg")]
print("runs",runs,"frames",len(F),flush=True)
for w,mode in runs:
    if w=="sam3":
        from ultralytics.models.sam import SAM3SemanticPredictor
        P=SAM3SemanticPredictor(overrides=dict(conf=0.2,task="segment",mode="predict",model=W+"sam3.pt",half=True,save=False,verbose=False))
    elif w=="sam3pt":
        from ultralytics.models.sam import SAM3Predictor
        Pp=SAM3Predictor(overrides=dict(conf=0.25,task="segment",mode="predict",model=W+"sam3.pt",half=True,save=False,verbose=False))
        def M(img,**k):
            k.pop('verbose',None); Pp.set_image(img); return Pp(**k)
    else: M=SAM(W+w+".pt")
    for i,r in enumerate(F):
        prog(); img=cv2.imread(r["frame"]); s=np.array(r["seeds"]); torch.cuda.synchronize(); t=time.time()
        if w=="sam3":
            P.set_image(img); res=P(text=[mode])[0]
        elif mode=="pos": res=M(img,points=s.tolist(),labels=[1]*len(s),verbose=False)[0]
        else:
            pts,lab=[],[]
            for k in range(len(s)):
                a=s[k-1] if k>0 else s[k+1]; b=s[k+1] if k<len(s)-1 else s[k-1]; pts.append([s[k].tolist(),a.tolist(),b.tolist()]); lab.append([1,0,0])
            res=M(img,points=pts,labels=lab,verbose=False)[0]
        torch.cuda.synchronize(); ms=(time.time()-t)*1000
        mk=res.masks.data.cpu().numpy() if res.masks is not None else np.zeros((0,*img.shape[:2]),bool)
        sc=res.boxes.conf.cpu().numpy() if res.boxes is not None and len(res.boxes) else np.ones(len(mk))
        if mk.shape[1:]!=img.shape[:2]: mk=np.stack([cv2.resize(x.astype(np.uint8),img.shape[1::-1],interpolation=cv2.INTER_NEAREST) for x in mk]) if len(mk) else np.zeros((0,*img.shape[:2]))
        save(f"{w}_{mode.replace(' ','-')}",i,mk>0.5,sc,ms); print(w,mode,i,"masks",len(mk),"ms %.0f"%ms,flush=True)
    torch.cuda.empty_cache()
