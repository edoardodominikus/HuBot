"""Fusion of MoGe-2 (sharp shapes) and D435i (true height). Offline evaluation, no hardware.
Fused = MoGe height + smooth(D435i height - MoGe height): low frequencies from the D435i, detail from MoGe."""
import sys,glob,json; sys.path[:0]=["/mnt/hdd/mahjongbot/calib_logs/overhead"]
from common import *
from a5 import solve
from scipy.ndimage import distance_transform_edt
H_,W_=720,1280; V_,U_=np.mgrid[:H_,:W_]; PIX=np.c_[U_.ravel(),V_.ravel(),np.ones(H_*W_)].astype(float); Ki=np.linalg.inv(K)
RAYS=PIX@Ki.T
def pose(x): return cv2.Rodrigues(rv0+x[:3])[0], t0+x[3:]
def heights_from_depth(z,R,t):           # z: camera z (mm) per pixel
    return ((RAYS*z.reshape(-1,1)-t)@R)[:,2].reshape(H_,W_)
def table_xy(R,t,zt=0.):                  # ray hit with plane z=zt, table xy per pixel
    o=-t@R; d=RAYS@R; s=(zt-o[2])/d[:,2]; return (o+d*s[:,None])[:,:2].reshape(H_,W_,2)
def d435_map(f,R,t):
    z=cv2.imread(f,-1).astype(float)*c.scale; j,i=np.nonzero(z); q=np.c_[i,j,np.ones(len(i))]@np.linalg.inv(c.K).T*z[j,i][:,None]@c.R.T+c.t
    q=q[q[:,2]>0]; p=q@K.T; u,v=np.rint(p[:,:2]/p[:,2:]).astype(int).T; ok=(u>=0)&(u<W_)&(v>=0)&(v<H_); h=((q-t)@R)[:,2]
    m=np.full((H_,W_),np.nan); o=np.argsort(-q[ok,2]); m[v[ok][o],u[ok][o]]=h[ok][o]
    dd,(a,b)=distance_transform_edt(np.isnan(m),return_indices=True); m=m[a,b]; m[dd>3]=np.nan; return m
def basis(X): x,y=X[...,0]/250,X[...,1]/250; return np.stack([np.ones_like(x),x,y,x*x,x*y,y*y],-1)
def moge_map(z,R,t,paper):                # paper: bool mask of known flat paper pixels
    xy=table_xy(R,t); zc=(np.c_[xy.reshape(-1,2),np.zeros(H_*W_)]@R.T+t)[:,2].reshape(H_,W_)   # true camera z of the paper
    k=paper&np.isfinite(z); q=np.polyfit(z[k],zc[k],1); h=heights_from_depth(np.polyval(q,z),R,t)
    w=np.linalg.lstsq(basis(xy[k]),h[k],rcond=None)[0]; return h-basis(xy)@w
def smooth(a,sig,w=None):                 # normalised Gaussian, ignores NaN
    w=np.isfinite(a).astype(float) if w is None else w*np.isfinite(a); b=np.nan_to_num(a)*w
    k=(0,0); n=cv2.GaussianBlur(b,k,sig); d=cv2.GaussianBlur(w,k,sig); return np.where(d>1e-3,n/np.maximum(d,1e-9),np.nan)
def fuse(D,M,sig):
    return M+smooth(D-M,sig)
WALLS={"right":(-64.,200.,-200.,-170.),"left":(-64.,200.,170.,200.)}
def truth(R,t,box,top=28.):              # height of the first surface each pixel sees: wall box or paper
    o=-t@R; d=RAYS@R; x0,x1,y0,y1=box; lo=np.array([x0,y0,0.]); hi=np.array([x1,y1,top])
    with np.errstate(divide="ignore",invalid="ignore"):
        a=(lo-o)/d; b=(hi-o)/d; tn=np.nanmax(np.minimum(a,b),1); tf=np.nanmin(np.maximum(a,b),1)
    hit=(tn<=tf)&(tf>0); s=-o[2]/d[:,2]; z=np.zeros(H_*W_); z[hit]=(o[2]+d[hit,2]*tn[hit]); return z.reshape(H_,W_),hit.reshape(H_,W_)
def fit_box(img,R,t,box):                 # shift the wall box (mm) so its green top matches the photo (IoU)
    hsv=cv2.cvtColor(img,cv2.COLOR_BGR2HSV); g=cv2.inRange(hsv,(30,50,30),(90,255,255))>0
    xy=table_xy(R,t,28.); roi=np.zeros_like(g); roi[100:395,700:1100]=True; g&=roi; best=None
    def iou(dx,dy):
        x0,x1,y0,y1=box; m=(xy[...,0]>x0+dx)&(xy[...,0]<x1+dx)&(xy[...,1]>y0+dy)&(xy[...,1]<y1+dy)&roi
        return (m&g).sum()/max((m|g).sum(),1)
    for dx in np.arange(-36,37,3.):
        for dy in np.arange(-15,66,3.):
            v=iou(dx,dy); best=max(best or (v,dx,dy),(v,dx,dy))
    v,dx,dy=best
    for ddx in np.arange(-2,2.1,.5):
        for ddy in np.arange(-2,2.1,.5): best=max(best,(iou(dx+ddx,dy+ddy),dx+ddx,dy+ddy))
    v,dx,dy=best; x0,x1,y0,y1=box; return (x0+dx,x1+dx,y0+dy,y1+dy),v
def paper_mask(img,R,t,hit):
    hsv=cv2.cvtColor(img,cv2.COLOR_BGR2HSV); g=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
    bad=((cv2.inRange(hsv,(25,40,25),(95,255,255))>0)|(cv2.medianBlur(g,15)<110)|hit).astype(np.uint8)
    bad[cv2.inRange(hsv,(0,0,150),(180,40,255))>0]|=0
    xy=table_xy(R,t); tab=(abs(xy)<255).all(-1); dist=cv2.distanceTransform(1-bad,cv2.DIST_L2,5)
    return tab&(dist>14), tab
def score(name,Hm,tz,hit,band,slots):
    e=Hm[band]-tz[band]; ok=np.isfinite(e)
    edge=band&~hit&(cv2.distanceTransform((~hit).astype(np.uint8),cv2.DIST_L2,5)<12)   # paper just beside the wall
    lvl=lambda h:np.digitize(h,[7,21]); cls=np.mean(lvl(Hm[band][ok])==lvl(tz[band][ok]))
    tops=[np.nanmedian(Hm[v-2:v+3,u-2:u+3]) for u,v in slots]
    return dict(name=name,mae=float(np.nanmean(abs(e))),layer_ok=float(cls),edge_bleed=float(np.nanmedian(Hm[edge])),edge_p90=float(np.nanpercentile(Hm[edge],90)),tops=float(np.nanmean(tops)),tops_min=float(np.nanmin(tops)))
def flat(a,thr=1.5):                      # pixels where a height map is locally flat (no step within ~4 px)
    a=np.nan_to_num(a,nan=-99.); k=np.ones((9,9),np.uint8)
    return (cv2.dilate(a.astype(np.float32),k)-cv2.erode(a.astype(np.float32),k))<thr*4
def fuse_flat(D,M,sig,thr=1.5):           # D435i level taken only where both maps are flat, MoGe shape everywhere
    w=(flat(D,thr)&flat(M,thr)).astype(float); f=smooth(D-M,sig,w)
    return M+np.where(np.isfinite(f),f,smooth(D-M,sig*3,w))
