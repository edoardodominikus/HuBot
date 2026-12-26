"""Score SAM tile masks: one mask per wall tile, tile sized on the 28 mm top plane, not covering a neighbour's seed."""
import sys,glob,json,collections,numpy as np,cv2
D=sys.argv[1]; F=json.load(open(D+"/frames.json"))
K=np.array(json.load(open("outputs/integration/d435i_factory_20261214.json"))["rgb_K"]); Ki=np.linalg.inv(K)
def load(p):
    z=np.load(p); m=np.unpackbits(z["m"],axis=-1)[...,:z["shape"][-1]].astype(bool) if z["shape"][0] else np.zeros((0,720,1280),bool); return m,z["scores"],float(z["ms"])
def to_plane(uv,r,zt=28.):
    R=cv2.Rodrigues(np.array(r["rvec"]))[0]; t=np.array(r["tvec"]); o=-t@R; d=np.c_[uv,np.ones(len(uv))]@Ki.T@R; s=(zt-o[2])/d[:,2]; return (o+d*s[:,None])[:,:2]
res=collections.defaultdict(list); Ov={}
for p in sorted(glob.glob(D+"/*_*.npz")):
    tag,i=p.split("/")[-1][:-4].rsplit("_",1); i=int(i); r=F[i]; m,sc,ms=load(p); s=np.array(r["seeds"]); good=0; dims=[]
    used=set()
    for k,(u,v) in enumerate(s.astype(int)):
        c=[j for j in range(len(m)) if m[j,v,u]]
        if not c: continue
        j=max(c,key=lambda j:sc[j]) if tag.startswith("sam3_") else (k if len(m)==len(s) else c[0])
        if not m[j,v,u]: continue
        others=sum(m[j,int(b),int(a)] for q,(a,b) in enumerate(s) if q!=k)
        vv,uu=np.nonzero(m[j]); xy=to_plane(np.c_[uu,vv][::3],r); (cx,cy),(w,h),ang=cv2.minAreaRect(xy.astype(np.float32))
        along,across=(w,h) if abs(((ang+45)%180)-45)<45 else (h,w)
        a,b=sorted((w,h)); dims.append((a,b)); ok=others==0 and 17<a<27 and 24<b<36 and j not in used; used.add(j); good+=ok
    res[tag].append(dict(set=r["set"],good=good,n=len(s),masks=len(m),ms=ms,dims=dims))
    if r["set"] in("dev","C1706") and i in (0,5): Ov[(tag,i)]=m
print(f"{'model / prompt':28s} {'tiles separated':>16s}  per layout                                   {'ms':>5s}")
for tag,l in res.items():
    by=collections.defaultdict(lambda:[0,0])
    for x in l: by[x["set"]][0]+=x["good"]; by[x["set"]][1]+=x["n"]
    g=sum(x["good"] for x in l); n=sum(x["n"] for x in l); md=np.median([d for x in l for d in x["dims"]],0) if any(x["dims"] for x in l) else [0,0]
    print(f"{tag:28s} {g:4d}/{n:<4d} ({100*g/n:3.0f}%)  "+"  ".join(f"{k}:{a}/{b}" for k,(a,b) in by.items())+f"  {np.mean([x['ms'] for x in l]):5.0f}  median size {md[0]:.1f}x{md[1]:.1f} mm")
pal=[(230,120,40),(40,120,230),(60,180,75),(200,60,160),(240,200,40),(70,200,220)]
for (tag,i),m in Ov.items():
    img=cv2.imread(F[i]["frame"]); o=img.copy()
    for j,x in enumerate(m):
        col=np.array(pal[j%6]); o[x]=(o[x]*.45+col*.55).astype(np.uint8); cs,_=cv2.findContours(x.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE); cv2.drawContours(o,cs,-1,(255,255,255),1)
    cv2.imwrite(f"{D}/overlay_{tag}_{i}.png",np.hstack([img[110:420,640:1060],o[110:420,640:1060]]))
