import sys; sys.path[:0]=["/mnt/hdd/mahjongbot/calib_logs/overhead"]
from common import *
from scripts import stack_height as sh, tile_fit as tf, overhead_perception as op
from scripts.depth_fusion import Fusion
from scripts.live_perception import unpack_depth
J=json.load(open("/mnt/hdd/mahjongbot/calib_logs/moge_test/real_runs.json")); e=sh.StackHeight(c); f=R+"20261216-162802-grasp/start_overhead.png"; r=J[f]; I=cv2.imread(f); e.estimate(I,None); F=Fusion(c,e.reg); M=F.moge(unpack_depth(r["moge"]),F.paper(I,np.zeros((720,1280)))); slots={p.key:p.xy for p in e.places if p.wall}
P=[]
for x0,x1,y0,y1 in ((330,600,185,405),(840,1040,185,405)):
    Z=4; A=cv2.resize(I[y0:y1,x0:x1],None,fx=Z,fy=Z,interpolation=cv2.INTER_CUBIC); B=A.copy()
    for t in r["tiles"]:
        q=((np.array(t["poly"])-[x0,y0])*Z).astype(np.int32); cv2.polylines(B,[q],True,(255,90,255),2)
        p=tf.place(t["poly"],e.reg,M); fz=tf.fit(t["poly"],e.reg,28.0)
        if fz["iou"]>.5: h=((e.reg.project(fz["top"])-[x0,y0])*Z).astype(np.int32); cv2.polylines(B,[h],True,(0,255,0) if p["layers"] else (0,0,255),2); cv2.putText(B,"%.2f"%fz["iou"],tuple(int(v) for v in h.mean(0)-[16,0]),0,.5,(255,255,255),2)
    for k,xy in slots.items():
        u=((e.reg.project([[*xy,28.]])[0]-[x0,y0])*Z).astype(int); cv2.circle(B,tuple(int(v) for v in u),4,(0,255,255),-1)
    P.append(np.hstack([A,B]))
cv2.imwrite("/mnt/hdd/mahjongbot/calib_logs/moge_test/left_fit.png",P[0]); cv2.imwrite("/mnt/hdd/mahjongbot/calib_logs/moge_test/right_fit.png",P[1])
