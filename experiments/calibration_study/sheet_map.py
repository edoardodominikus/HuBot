"""Where is each printed cell REALLY, seen by the overhead D435i (ArUco pose), compared with the design?"""
import sys, json, glob, numpy as np, cv2
sys.path[:0]=["scripts","."]
from scripts.pickup_check import PickupCheck
from scripts import layout_register as lr
c=PickupCheck("outputs/lack_d435i/table_20261214_170338_034161/marker_pose.json","outputs/integration/d435i_factory_20261214.json")
R="/mnt/hdd/mahjongbot/grasp_runs/"
S=3  # px per mm
def warp(p):
    im=cv2.imread(p); 
    w=np.array([[275,275,0],[275,-275,0],[-275,-275,0],[-275,275,0]],float)
    H=cv2.getPerspectiveTransform(np.float32(c.s.project(w)),np.float32([[0,0],[550*S,0],[550*S,550*S],[0,550*S]]))
    return im,cv2.warpPerspective(im,H,(550*S,550*S),flags=cv2.INTER_CUBIC)
def corners(im):
    d=cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50),cv2.aruco.DetectorParameters())
    k,i,_=d.detectMarkers(im); 
    return None if i is None else k[0].reshape(4,2)
out={}
for p in [x for x in (R+"20261216-121904-dry/end_overhead.png",R+"20261216-122658-dry/end_overhead.png",R+"20261215-234808-dry/end_overhead.png") if __import__("os").path.exists(x)]:
    im,v=warp(p); k=corners(im)
    X=np.array([[48,48,0],[48,-48,0],[-48,-48,0],[-48,48,0]],float)
    if k is not None:
        e=k-c.s.project(X); print(p[-39:-19],"overhead marker corners vs saved survey px:",np.abs(e).mean().round(2),"mean shift",e.mean(0).round(2),"scale px/mm %.2f"%(np.linalg.norm(k[0]-k[1])/96))
    g=cv2.cvtColor(v,cv2.COLOR_BGR2GRAY); hsv=cv2.cvtColor(v,cv2.COLOR_BGR2HSV)
    bad=cv2.dilate(((cv2.inRange(hsv,(30,40,30),(90,255,255))>0)).astype(np.uint8),np.ones((9,9),np.uint8))>0
    bg=cv2.medianBlur(g,51).astype(int); ink=((bg-g.astype(int))>14)&~bad
    dt=np.minimum(cv2.distanceTransform((~ink).astype(np.uint8)*255,cv2.DIST_L2,5)/S,5.0)
    T=lr.TEMPLATE_MM
    for cx in range(-240,241,40):
        for cy in range(-240,241,40):
            t=T[(np.abs(T[:,0]-cx)<32)&(np.abs(T[:,1]-cy)<32)]
            if len(t)<150: continue
            best=[]
            for dx in np.arange(-10,10.01,.5):
                for dy in np.arange(-10,10.01,.5):
                    col=np.rint((275-(t[:,1]+dy))*S).astype(int); row=np.rint((275-(t[:,0]+dx))*S).astype(int)
                    ok=(col>=0)&(col<550*S)&(row>=0)&(row<550*S)
                    best.append((dt[row[ok],col[ok]].mean(),dx,dy) if ok.sum()>120 else (9,dx,dy))
            best.sort(); b=best[0]; far=[x[0] for x in best if np.hypot(x[1]-b[1],x[2]-b[2])>=4]
            if b[0]<1.6 and min(far)-b[0]>.25: out.setdefault((cx,cy),[]).append((b[1],b[2],b[0]))
g={}
print("printed position minus design (mm), dx toward far edge, dy toward left; rows = x")
print("        "+"".join(f"{cy:>13d}" for cy in range(240,-241,-40)))
for cx in range(240,-241,-40):
    r=""
    for cy in range(240,-241,-40):
        v=out.get((cx,cy))
        if v: m=np.median(np.array(v),0); g[f"{cx},{cy}"]=m.tolist(); r+=f"({m[0]:+.1f},{m[1]:+.1f})".rjust(13)
        else: r+="-".rjust(13)
    print(f"{cx:6d}  {r}")
json.dump(g,open("/mnt/hdd/mahjongbot/calib_logs/sheet_map.json","w"))
im,v=warp(R+"20261216-122658-dry/end_overhead.png")
for q in lr.TEMPLATE_MM[::2]: cv2.circle(v,(int((275-q[1])*S),int((275-q[0])*S)),1,(0,0,255),-1)
cv2.imwrite("/mnt/hdd/mahjongbot/calib_logs/sheet_overlay.png",cv2.resize(v,(1100,1100),interpolation=cv2.INTER_AREA))
