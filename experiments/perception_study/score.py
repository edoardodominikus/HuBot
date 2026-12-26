import sys,os,glob,json,cv2,numpy as np
sys.path[:0]=["/mnt/hdd/mahjongbot/calib_logs/overhead"]
from common import *
S=sys.argv[1]; D="outputs/integration/combined_1713/frames/"
names=[f.split("/")[-2] for f in sorted(glob.glob(D+"*/rgb.png"))[-200:][::20]]
Ki=np.linalg.inv(K); Rm,tt=c.s.R,c.s.t
wall=[(844,180),(858,215),(873,250),(881,278),(889,305),(905,332),(921,366)]; loose=[(482,221),(521,202)]
true=np.r_[[28.]*len(wall),[14.]*len(loose)]; P=np.array(wall+loose)
# paper points: table grid, bright unobstructed, 25 px away from any tile/dark object
im0=cv2.imread(D+names[-1]+"/rgb.png"); hsv=cv2.cvtColor(im0,cv2.COLOR_BGR2HSV); g=cv2.cvtColor(im0,cv2.COLOR_BGR2GRAY)
bad=((cv2.inRange(hsv,(30,60,30),(90,255,255))>0)|(cv2.medianBlur(g,15)<110)).astype(np.uint8); bad[390:470,370:1050]=1
for (u,v) in loose: cv2.circle(bad,(u,v),40,1,-1)
dist=cv2.distanceTransform(1-bad,cv2.DIST_L2,5)
G=np.array([(x,y,0.) for x in range(-250,251,10) for y in range(-230,231,10)]); uv=proj(G); r=np.rint(uv).astype(int)
ok=(r[:,0]>10)&(r[:,0]<1270)&(r[:,1]>10)&(r[:,1]<710); ok[ok]=dist[r[ok,1],r[ok,0]]>12; G,r=G[ok],r[ok]
def rays(p): return np.c_[p,np.ones(len(p))]@Ki.T
def height(p,d): return ((rays(p)*np.asarray(d)[:,None]-tt)@Rm)[:,2]
dpaper=(G@Rm.T+tt)[:,2]
def med(a,p,h=3): return np.array([np.median(a[v-h:v+h+1,u-h:u+h+1]) for u,v in p])
def d435(f,p,rad=5):
    z=cv2.imread(D+f+"/depth.png",-1); o=[]
    for q in p:
        try: s=c.points(z,list(map(int,q)),rad); o.append(np.median(s[:,2]) if len(s)>=10 else np.nan)
        except ValueError: o.append(np.nan)
    return np.array(o)
def basis(X): x,y=X[:,0]/250,X[:,1]/250; return np.c_[np.ones(len(x)),x,y,x*x,x*y,y*y]
Pxy=np.array([c.s.plane([list(map(int,q))],h)[0][:2] for q,h in zip(P,true)])
def rep(n,H,pap):
    H,pap=np.array(H),np.array(pap); e=np.nanmean(H,0)-true
    print(f"{n:34s} wall28 {np.nanmean(H[:,:7]):5.1f} [{np.nanmin(H[:,:7]):5.1f},{np.nanmax(H[:,:7]):5.1f}]  single14 {np.nanmean(H[:,7:]):5.1f} [{np.nanmin(H[:,7:]):5.1f},{np.nanmax(H[:,7:]):5.1f}]  RMSE {np.sqrt(np.nanmean((H-true)**2)):4.1f}  frame std {np.nanmean(np.nanstd(H,0)):.2f} | paper p95|err| {np.nanpercentile(abs(pap),95):4.1f}  sparse {np.isnan(H).mean():.2f}")
rawH,rawP,corH,corP=[],[],[],[]; DP={}
for f in names:
    h=d435(f,P); p=d435(f,r); DP[f]=(h,p); k=np.isfinite(p)&(abs(p)<15); w=np.linalg.lstsq(basis(G[k]),p[k],rcond=None)[0]
    rawH.append(h); rawP.append(p); corH.append(h-basis(Pxy)@w); corP.append(p-basis(G)@w)
print("frames",len(names),"paper points",len(G)); rep("D435i raw",rawH,rawP); rep("D435i + paper correction",corH,corP)
for m in ("vits","vitl"):
    if not os.path.exists(f"{S}/{m}.npz"): continue
    Z=np.load(f"{S}/{m}.npz"); A={k:([],[]) for k in("scale only","affine to paper","affine+quadratic to paper","affine to D435i (fusion)","local paper 80 mm")}
    for f in names:
        z=Z[f]; a=med(z,r); b=med(z,P); k=np.isfinite(a)
        s=np.median(dpaper[k]/a[k]); A["scale only"][0].append(height(P,s*b)); A["scale only"][1].append(height(r,s*a))
        q=np.polyfit(a[k],dpaper[k],1); hp=height(r,np.polyval(q,a)); hb=height(P,np.polyval(q,b))
        A["affine to paper"][0].append(hb); A["affine to paper"][1].append(hp)
        w=np.linalg.lstsq(basis(G[k]),hp[k],rcond=None)[0]; A["affine+quadratic to paper"][0].append(hb-basis(Pxy)@w); A["affine+quadratic to paper"][1].append(hp-basis(G)@w)
        # fusion: d435i heights converted to depth on the same rays
        hh=DP[f][1]; kk=k&np.isfinite(hh)&(abs(hh)<15); rr=rays(r); nz=Rm[:,2]; dd=(hh+tt@nz)/(rr@nz)
        q2=np.polyfit(a[kk],dd[kk],1); A["affine to D435i (fusion)"][0].append(height(P,np.polyval(q2,b))); A["affine to D435i (fusion)"][1].append(height(r,np.polyval(q2,a)))
        o=[]
        for j in range(len(P)):
            n=k&(np.linalg.norm(G[:,:2]-Pxy[j],axis=1)<80); q3=np.median(dpaper[n]-np.polyval(q,a[n])) if n.sum()>5 else np.nan; o.append(height(P[j:j+1],np.polyval(q,b[j:j+1])+q3)[0])
        A["local paper 80 mm"][0].append(o); A["local paper 80 mm"][1].append(hp)
    for n,(h,p) in A.items(): rep(f"MoGe-2 {m} {n}",h,p)
v=im0.copy()
for q in P: cv2.circle(v,tuple(map(int,q)),3,(0,0,255),-1)
for q in r: cv2.circle(v,tuple(map(int,q)),1,(255,0,0),-1)
cv2.imwrite(S+"/probes.png",v[130:500,300:1060])
