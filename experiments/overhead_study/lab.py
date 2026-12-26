"""Labelling aid: raw crop | z=0 cells | z=14 tops | z=28 tops, numbered.  lab.py out file side lo hi"""
from common import *
from scripts import stack_height as sh
out,f,lo,hi=sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4])
I=cv2.imread(f); e=sh.StackHeight(c); e._refresh(I); r=e.reg
S=int(sys.argv[5]) if len(sys.argv)>5 else 8
pts=np.vstack([r.project([[*(r.printed(WALL[f"W{k:02}"][0])+[a*11,b*15]),z] for a in(-1,1) for b in(-1,1) for z in (0,28)]) for k in range(lo,hi+1)])
x0,y0=np.floor(pts.min(0)).astype(int)-6; x1,y1=np.ceil(pts.max(0)).astype(int)+6
raw=cv2.resize(I[y0:y1,x0:x1],None,fx=S,fy=S,interpolation=cv2.INTER_CUBIC); V=[raw]
for z,col in ((0,(0,0,255)),(14,(255,255,0)),(28,(255,0,255))):
    o=raw.copy()
    for k in range(lo,hi+1):
        c0=r.printed(WALL[f"W{k:02}"][0]); q=((r.project([[*(c0+[a*11,b*15]),z] for a,b in ((-1,-1),(1,-1),(1,1),(-1,1))])-[x0,y0]+.5)*S).round().astype(np.int32)
        cv2.polylines(o,[q],True,col,1); cv2.putText(o,str(k),tuple((q.mean(0)-[8,-5]).astype(int).tolist()),0,.6,col,2)
    V.append(o)
cv2.imwrite(out,np.vstack([np.hstack(V[:2]),np.hstack(V[2:])])) if V[0].shape[1]>V[0].shape[0] else cv2.imwrite(out,np.hstack(V))
