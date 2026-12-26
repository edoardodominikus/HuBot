from common import *
from scripts import stack_height as sh
I=cv2.imread(R+"20261216-141520-grasp/start_overhead.png"); e=sh.StackHeight(c); e.estimate(I)
look,known=sh._likelihood(I); P=[p for p in e.places if p.side=="right"]
for p in sorted(P,key=lambda p:np.hypot(*(p.xy-e.reg.eye[:2])))[:12]: print(p.key,p.xy.round(),round(float(np.hypot(*(p.xy-e.reg.eye[:2])))),end=" | ")
P={p.key:p for p in P}
def sc(assign):
    cov=np.zeros(known.shape,bool); t=0
    for k,n,off in assign:
        p=P[k]; i=next(i for i in range(len(p.n)) if p.n[i]==n and p.offsets[i]==off); L=p.labels[i]; ok=~cov[p.v,p.u]
        s=(look[:,p.v,p.u][L,np.arange(len(L))]*ok); t+=s.sum()+p.prior[i]; print("\n  ",k,n,off,"by label",[(l,int(((L==l)&ok).sum()),round(float(s[L==l].sum()))) for l in (1,2,3)],"prior",p.prior[i],end="")
        cov[p.v[L>0],p.u[L>0]]=True
    print("\n total",t)
sc([("W02",1,((-2,0),))]); sc([("W01",1,((9,2.5),)),("W02",1,((0,0),))]); sc([("W02",1,((-2,0),)),("W04",1,((-4,0),)),("W05",2,((-4,0),(-2,0)))])
sc([("W01",1,((9,2.5),)),("W02",1,((2,0),)),("W03",1,((9,2.5),)),("W04",1,((9,0),)),("W05",2,((0,0),(2,0)))])
