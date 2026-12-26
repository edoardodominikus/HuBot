import sys; sys.path[:0]=["/mnt/hdd/mahjongbot/calib_logs/overhead"]
from common import *
from scripts import stack_height as sh, overhead_perception as op
from scripts.depth_fusion import Fusion
from scripts.live_perception import unpack_depth
J=json.load(open("/mnt/hdd/mahjongbot/calib_logs/moge_test/real_runs.json")); e=sh.StackHeight(c); P=[]
for d in ("20261216-162501-grasp","20261216-161655-grasp"):
    f=R+d+"/start_overhead.png"; r=J[f]; I=cv2.imread(f); e.estimate(I,None); F=Fusion(c,e.reg); M=F.moge(unpack_depth(r["moge"]),F.paper(I,np.zeros((720,1280)))); slots={p.key:p.xy for p in e.places if p.wall}
    T=F.tops(M,slots); print(d,{k:(T[k][0] and round(T[k][0],1),T[k][1],T[k][2] and round(T[k][2],1),T[k][3] and round(T[k][3],1)) for k in [f"W{i:02}" for i in range(1,13)]})
    x0,x1,y0,y1=845,1035,185,405; Z=4; A=cv2.resize(I[y0:y1,x0:x1],None,fx=Z,fy=Z,interpolation=cv2.INTER_CUBIC); B=A.copy(); C=cv2.resize(op.colour_heights(M)[y0:y1,x0:x1],None,fx=Z,fy=Z)
    for t in r["tiles"]:
        q=((np.array(t["poly"])-[x0,y0])*Z).astype(np.int32); cv2.polylines(B,[q],True,(255,90,255),2)
    for k,xy in slots.items():
        if k[:2]!="W0" and k not in("W10","W11","W12"): continue
        for im in (B,C):
            q=((e.reg.project([[xy[0]+a*11,xy[1]+b*15,0] for a,b in((1,1),(1,-1),(-1,-1),(-1,1))])-[x0,y0])*Z).astype(np.int32); cv2.polylines(im,[q],True,(0,255,255),1); cv2.putText(im,k,tuple(int(v) for v in q.mean(0)-[14,0]),0,.55,(255,255,255),2)
    P.append(np.hstack([A,B,C]))
cv2.imwrite("/mnt/hdd/mahjongbot/calib_logs/moge_test/w06_look.png",np.vstack(P)); print(e.reg.eye)
