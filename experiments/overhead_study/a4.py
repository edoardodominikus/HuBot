from common import *
from scripts.connected_wall import marks
from scripts.discard_layout import positions
# cell edges
E=[];N=[]
for k,l,h,w,d in [*marks(),*positions()]:
    x,y=h-275.,275.-l; C=[(x-d/2,y-w/2),(x+d/2,y-w/2),(x+d/2,y+w/2),(x-d/2,y+w/2)]
    for i in range(4): E.append((C[i],C[(i+1)%4])); N.append(k+"ABCD"[i])
E=np.array(E); print(len(E))
def measure(g,bgr,x,rng=5,n=13):
    """subpixel offset along image normal of each cell edge"""
    t=np.linspace(.15,.85,n); P=E[:,:1]+(E[:,1:]-E[:,:1])*t[None,:,None]
    P3=np.concatenate([P,np.zeros(P.shape[:2]+(1,))],2); uv=proj(P3.reshape(-1,3),x).reshape(len(E),n,2)
    d=uv[:,-1]-uv[:,0]; d/=np.linalg.norm(d,axis=1,keepdims=True); nrm=np.stack([-d[:,1],d[:,0]],1)
    s=np.arange(-rng,rng+.01,.25); Q=uv[:,:,None]+nrm[:,None,None]*s[None,None,:,None]
    pr=cv2.remap(g.astype(np.float32),Q.reshape(len(E),-1,2).astype(np.float32),None,1)
    pr=pr.reshape(len(E),n,len(s)); m=np.median(pr,1)
    hi=np.percentile(m,80,axis=1); j=m.argmin(1); dep=hi-m.min(1); 
    w=np.clip(hi[:,None]-dep[:,None]*.5-m,0,None)*(abs(s[None]-s[j][:,None])<1.5); off=(w*s).sum(1)/np.maximum(w.sum(1),1e-6)
    ok=(dep>12)&(m.min(1)>60)&(hi>120)&(abs(off)<rng-1)&(np.percentile(m,20,axis=1)>hi-dep*.6)
    return uv[:,n//2],nrm,off,ok,dep
if __name__=="__main__":
    f=R+"20261216-141520-grasp/start_overhead.png"; im=cv2.imread(f); g=cv2.GaussianBlur(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY),(3,3),0)
    mid=np.c_[E.mean(1),np.zeros(len(E))]
    def fit(params0,pf,it=8):
        x=params0
        for _ in range(it):
            uv,nr,off,ok,dep=measure(g,im,x[:6],6)
            tgt=uv+nr*off[:,None]
            def r(x): return ((pf(x)-tgt)*nr).sum(1)[ok]
            x=least_squares(r,x,loss="soft_l1",f_scale=.5,x_scale="jac").x
        return x,r(x),ok,nr,uv,off
    x,res,ok,nr,uv,off=fit(np.zeros(6),lambda x:proj(mid,x))
    print("rigid n",ok.sum(),"rms",np.sqrt(np.mean(res**2)),"med",np.median(abs(res)),x.round(4))
    q=mid[ok]; rr=-res
    print("residual along image v for 'horizontal' edges by cell (x rows,y cols)")
    hor=abs(nr[ok][:,1])>.9; ver=~hor
    for nm,s in (("hor",hor),("ver",ver)):
        print(nm)
        for cx in range(240,-260,-40):
            print(cx,"".join("%8s"%("-" if not (m:=(s&(abs(q[:,0]-cx)<20)&(abs(q[:,1]-cy)<20))).any() else "%.1f"%np.median(rr[m]*np.sign(nr[ok][m][:,1 if nm=="hor" else 0]))) for cy in range(240,-260,-40)))
    for k in ("W01","DR09","DR10","DR11","R12","R13","R10","W1"): 
        for i,n in enumerate(N):
            if n[:-1]==k and ok[i]: print(n,nr[i].round(2),round(float(off[i]),2))
