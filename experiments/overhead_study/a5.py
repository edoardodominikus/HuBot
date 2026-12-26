"""Local image shift of printed pattern vs design, patchwise NCC against rendered line template; then model comparison."""
from common import *
from a4 import E
def line_img(x,S=4):
    """darkness template, antialiased lines ~0.6 mm wide"""
    P=np.concatenate([E.reshape(-1,2),np.zeros((len(E)*2,1))],1); q=proj(P,x).reshape(-1,2,2)
    L=np.zeros((720,1280),np.uint8)
    for a,b in q: cv2.line(L,tuple(int(v) for v in np.rint(a*16)),tuple(int(v) for v in np.rint(b*16)),255,1,cv2.LINE_AA,4)
    return cv2.GaussianBlur(L,(3,3),0).astype(np.float32)
def prep(im):
    g=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY); hsv=cv2.cvtColor(im,cv2.COLOR_BGR2HSV)
    green=cv2.inRange(hsv,(30,40,30),(90,255,255)); bg=cv2.medianBlur(g,15).astype(np.float32)
    d=(bg-g).clip(0,60); paper=(bg>115)
    ok=paper&(cv2.dilate(green,np.ones((11,11)))==0); return (d*ok).astype(np.float32),ok
def field(im,x,step=30,half=26,rng=6):
    D,ok=prep(im); L=line_img(x); out=[]
    for cx in range(-250,251,step):
        for cy in range(-260,261,step):
            uv=proj([[cx,cy,0]],x)[0]; u,v=np.rint(uv).astype(int); h=half
            if not(h+rng<u<1280-h-rng and h+rng<v<720-h-rng): continue
            if ok[v-h:v+h+1,u-h:u+h+1].mean()<.55: continue
            t=L[v-h:v+h+1,u-h:u+h+1]*ok[v-h:v+h+1,u-h:u+h+1]
            if (t>60).sum()<60: continue
            r=cv2.matchTemplate(D[v-h-rng:v+h+rng+1,u-h-rng:u+h+rng+1],t,cv2.TM_CCORR_NORMED)
            _,m,_,(i,j)=cv2.minMaxLoc(r)
            if m<.6 or i in(0,2*rng) or j in (0,2*rng): continue
            a,b,c_=r[j,i-1],r[j,i],r[j,i+1]; du=(a-c_)/(2*(a-2*b+c_)); a,c_=r[j-1,i],r[j+1,i]; dv=(a-c_)/(2*(a-2*b+c_))
            # curvature both dirs (well conditioned)
            cu=r[j,i]-.5*(r[j,max(i-2,0)]+r[j,min(i+2,2*rng)]); cv_=r[j,i]-.5*(r[max(j-2,0),i]+r[min(j+2,2*rng),i])
            out.append((cx,cy,i-rng+du,j-rng+dv,m,cu,cv_))
    return np.array(out)
def solve(im,x=None,aff=False,it=3,**k):
    x=np.zeros(6) if x is None else x
    for _ in range(it):
        F=field(im,x,**k); P=np.c_[F[:,:2],0*F[:,0]]; tgt=proj(P,x)+F[:,2:4]; w=np.clip(F[:,5:7],0,.3)/.3
        x=least_squares(lambda y:((proj(P,y)-tgt)*w).ravel(),x,loss="soft_l1",f_scale=.5,x_scale=[.002]*3+[1]*3).x
    return x,P,tgt,w
if __name__=="__main__":
    for f in (R+"20261216-141520-grasp/start_overhead.png",R+"20261216-141706-grasp/end_overhead.png",R+"20261214-230617-dry/start_overhead.png"):
        im=cv2.imread(f); x,P,tgt,w=solve(im); e=tgt-proj(P,x); print(f[-45:],"patches",len(P),"rigid med |e|",np.median(abs(e),0).round(2),"rms",np.sqrt((e**2).mean(0)).round(2),x.round(4))
        # free K (f, cx, cy)
        def pf(y): K2=K.copy(); K2[0,0]*=1+y[6]; K2[1,1]*=1+y[6]+y[7]; D=np.array([y[8],0,0,0,0]); return cv2.projectPoints(P,rv0+y[:3],t0+y[3:6],K2,D)[0].reshape(-1,2)
        y=least_squares(lambda y:((pf(y)-tgt)*w).ravel(),np.r_[x,0,0,0],loss="soft_l1",f_scale=.5,x_scale=[.002]*3+[1]*3+[.01,.01,.02]).x; e2=tgt-pf(y); print("  +K,k1",np.sqrt((e2**2).mean(0)).round(2),y[6:].round(4))
        H,_=cv2.findHomography(P[:,:2],tgt,cv2.RANSAC,1.5); e3=tgt-cv2.perspectiveTransform(P[None,:,:2],H)[0]; print("  homography",np.median(abs(e3),0).round(2),np.sqrt((e3**2).mean(0)).round(2))
        # residuals in mm on table via plane
        T_=lambda uv:(lambda r:(r*( -(-R_.T@tt)[2]/r[:,2:])+(-R_.T@tt))[:, :2])(np.c_[(uv-K[:2,2])/[K[0,0],K[1,1]],np.ones(len(uv))]@R_)
        R_=cv2.Rodrigues(rv0+x[:3])[0]; tt=t0+x[3:6]; mm=T_(tgt)-P[:,:2]
        if "141520" in f:
            for cx in range(230,-251,-30): print("%5d"%cx,"".join("%12s"%next(("%.1f,%.1f"%tuple(m) for p,m in zip(P,mm) if p[0]==cx and p[1]==cy),"-") for cy in range(250,-261,-30)))
