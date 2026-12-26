from common import *
from scripts import stack_height as sh
I=cv2.imread(R+"20261216-141706-grasp/end_overhead.png")
e=sh.StackHeight(c); e._refresh(I); r=e.reg; S=7; x0,y0=870,330; o=cv2.resize(I[y0:y0+110,x0:x0+200],None,fx=S,fy=S,interpolation=cv2.INTER_CUBIC)
for k,cc,w,d in sh._cells():
    for pr,col in ((1,(0,0,255)),(0,(255,120,0))):
        q=[cc+[a*d/2,b*w/2] for a,b in ((-1,-1),(1,-1),(1,1),(-1,1))]; q=[r.printed(p) if pr else p for p in q]
        q=((r.project([[*p,0] for p in q])-[x0,y0]+.5)*S).round().astype(np.int32); cv2.polylines(o,[q],True,col,1)
cv2.imwrite(O+"c3.png",o)
for p,s in zip(r.patches,r.shifts): 
    if p[1]<-100: print(p,s.round(1))
for k in ("W01","W03","W06","W09","W12"): print(k,(r.printed(WALL[k][0])-WALL[k][0]).round(1))
