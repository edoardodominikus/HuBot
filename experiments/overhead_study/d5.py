from common import *
from scripts import stack_height as sh
I=cv2.imread(R+"20261216-141520-grasp/start_overhead.png"); e=sh.StackHeight(c); e.estimate(I)
look,known=sh._likelihood(I); P={p.key:p for p in e.places}
for k in ("W01","W02","W03"):
    p=P[k]; A=look[:,p.v,p.u][p.labels,np.arange(len(p.v))].sum(1)
    print(k,"printed",p.xy.round(1),[(int(p.n[i]),p.offsets[i],round(float(A[i])),round(float(p.prior[i]))) for i in np.argsort(-A-p.prior)[:8]])
V=[]
for nm in range(1,4): V.append(np.clip((look[nm][330:420,900:1030]+3)/7*255,0,255).astype(np.uint8))
p=P["W02"]
for i in (np.flatnonzero((p.n==1)&(abs(p.dx[:,0]+3)<.1))[2],):
    m=np.zeros((720,1280),np.uint8); m[p.v,p.u]=p.labels[i]*80; V.append(cv2.dilate(m,np.ones((2,2)))[330:420,900:1030])
V.append(cv2.cvtColor(I,cv2.COLOR_BGR2GRAY)[330:420,900:1030]); cv2.imwrite(O+"d5.png",cv2.resize(np.hstack(V),None,fx=3,fy=3,interpolation=0))
