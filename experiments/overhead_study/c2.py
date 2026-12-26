from common import *
from scripts import stack_height as sh
im=cv2.imread("outputs/integration/combined_1713/frames/%s/rgb.png"%open(O+"f1713.txt").read().split()[1500])
im2=cv2.imread(R+"20261216-141520-grasp/start_overhead.png")
for nm,I,k in (("1713",im,"W01"),("1216",im2,"W02")):
    e=sh.StackHeight(c); e._refresh(I); r=e.reg; print(nm,"eye",r.eye.round(1),"rms",r.rms_px,"marker err",(sh._marker(I)-r.project(sh.MARKER_MM)).round(1).tolist() if sh._marker(I) is not None else None)
    S=9; c0=r.printed([WALL[k][0][0],-185]); uv=r.project([[*c0,10]])[0]; x0,y0=int(uv[0])-50,int(uv[1])-50; o=cv2.resize(I[y0:y0+100,x0:x0+100],None,fx=S,fy=S,interpolation=cv2.INTER_CUBIC); raw=o.copy()
    for z in ((0,7,14,21,28) if nm=="1713" else (0,8,11,14)):
        q=((r.project([[c0[0]+a*11,c0[1]+b*15,z] for a,b in ((-1,-1),(1,-1),(1,1),(-1,1))])-[x0,y0]+.5)*S).round().astype(np.int32); cv2.polylines(o,[q],True,(0,0,255) if z==0 else (255,9*z,0),1); cv2.putText(o,str(z),tuple(q[0].tolist()),0,.5,(0,0,255),1)
    cv2.imwrite(O+"c2_%s.png"%nm,np.hstack([raw,o]))
