from common import *
from scripts import stack_height as sh
exec(open(O+"d7.py").read().split("for nm")[0].split("\n",2)[2])
def paint(P,h,look,known):
    by={p.key:p for p in P}; eye=E_.reg.eye[:2]; L=np.zeros(known.shape,np.uint8); sc=np.zeros(known.shape,np.float32)
    for p in sorted(P,key=lambda p:-np.hypot(*(p.xy-eye))):
        if p.key not in h: continue
        n,c=h[p.key]; l=p.labels[c]; m=l>0; L[p.v[m],p.u[m]]=l[m]
    vv,uu=np.nonzero(L); sc[vv,uu]=look[L[vv,uu],vv,uu]; return L,sc
f,t=TR[sys.argv[1]]; I=cv2.imread(f); E_=sh.StackHeight(c); r=E_.estimate(I); look=sh._likelihood(I); P=[p for p in E_.places if p.side=="right"]
V=[]; x,y,w,h_=(870,160,150,250)
COL=np.array([[0,0,0],[80,220,80],[0,90,0],[0,140,60],[220,220,220]],np.uint8)
for q in ({k:r[k]["guess"] for k in t},t):
    s,h=sh._solve(P,look,E_.reg,force=q); L,sc=paint(P,h,look[0],look[1])
    print(round(s),{k:v for k,v in h.items() if k[0]=="D" and v[0]})
    L2=cv2.dilate(L,np.ones((3,3),np.uint8)); a=COL[L2][y:y+h_,x:x+w]; b=np.zeros_like(a); d=sc[y:y+h_,x:x+w]; b[...,2]=np.clip(-d*50,0,255); b[...,1]=np.clip(d*50,0,255); b=cv2.dilate(b,np.ones((3,3),np.uint8)); V+=[a,b]
V=[I[y:y+h_,x:x+w]]+V; cv2.imwrite(O+"d8.png",cv2.resize(np.hstack(V),None,fx=2.6,fy=2.6,interpolation=0))
