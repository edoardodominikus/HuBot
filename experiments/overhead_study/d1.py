"""Apparent tile size from overhead RGB only: fit box dims on isolated tiles / stacks with free position."""
from common import *
from scripts import stack_height as sh
from scipy.optimize import minimize
S=4
def fit(I,r,slot,levels,n,bounds_y,init=(22,30,14,.57)):
    c0=r.printed(WALL[slot][0]); uv=r.project([[*c0,0],[c0[0]+22*n,c0[1],28*levels/2]]); lo=uv.min(0)-45; hi=uv.max(0)+45
    x0,y0=np.maximum(lo.astype(int),0); x1,y1=hi.astype(int); J=cv2.resize(I[y0:y1,x0:x1],None,fx=S,fy=S,interpolation=cv2.INTER_CUBIC)
    g=sh.greenness(cv2.GaussianBlur(J,(7,7),0)); b=J.astype(float).max(2)
    def render(p):
        dx,dy,w,L,H,gf=p; img=np.zeros(g.shape,np.uint8)
        for lv in range(levels):
            z0=lv*H; hx0=c0[0]-11+dx; hx1=hx0+w*n; ya=c0[1]+dy+L/2; yb=c0[1]+dy-L/2
            for za,zb,l in ((z0,z0+gf*H,3),(z0+gf*H,z0+H,2)):
                for P in ([(hx0,ya,za),(hx1,ya,za),(hx1,ya,zb),(hx0,ya,zb)],[(hx0,ya,za),(hx0,yb,za),(hx0,yb,zb),(hx0,ya,zb)]):
                    cv2.fillConvexPoly(img,np.rint(((r.project(P)-[x0,y0]+.5)*S-.5)*16).astype(np.int32),l,8,4)
            cv2.fillConvexPoly(img,np.rint(((r.project([(hx0,ya,z0+H),(hx1,ya,z0+H),(hx1,yb,z0+H),(hx0,yb,z0+H)])-[x0,y0]+.5)*S-.5)*16).astype(np.int32),1,8,4)
        return img
    near=render([0,0,22,30,12,.5]); near=cv2.dilate(near,np.ones((36,36)))>0
    if bounds_y is not None: near[int((bounds_y-y0)*S):]=False
    def cost(p):
        m=render(p); t=(m==1)|(m==2); return (np.abs(g-t)*near).sum()/S/S
    best=None
    for H0 in (11,14):
        p0=np.array([0,0,init[0],init[1],H0,init[3]]); sim=np.vstack([p0]+[p0+d for d in np.diag([3,3,1,2,2,.1])])
        q=minimize(cost,p0,method="Nelder-Mead",options=dict(initial_simplex=sim,maxiter=900,xatol=.01,fatol=.05))
        if best is None or q.fun<best.fun: best=q
    return best,J,render(best.x)
e=sh.StackHeight(c)
F=open(O+"f1713.txt").read().split()
for nm,f,slot,lv,n in (("141520 W02",R+"20261216-141520-grasp/start_overhead.png","W02",1,1),("140751s W02",R+"20261216-140751-grasp/start_overhead.png","W02",1,1),("222126 W02",R+"20261215-222126-grasp/start_overhead.png","W02",1,1),("200830e W02",R+"20261215-200830-grasp/end_overhead.png","W02",1,1),("230617 W02",R+"20261214-230617-dry/start_overhead.png","W02",1,1),("1713 full",f"outputs/integration/combined_1713/frames/{F[1500]}/rgb.png","W01",2,12),("1713b full",f"outputs/integration/combined_1713/frames/{F[700]}/rgb.png","W01",2,12)):
    I=cv2.imread(f); e.reg=None; e._refresh(I); q,J,m=fit(I,e.reg,slot,lv,n,None if n==1 and slot!="W01" else 408)
    print(nm,"eye",e.reg.eye.round(0),"dx,dy,w,L,H,greenfrom",q.x.round(2),"cost px",round(q.fun,1))
    edge=cv2.morphologyEx(((m==1)|(m==2)).astype(np.uint8),cv2.MORPH_GRADIENT,np.ones((3,3)))>0; J[edge]=(0,0,255); cv2.imwrite(O+f"d1_{nm.replace(' ','_')}.png",J)
