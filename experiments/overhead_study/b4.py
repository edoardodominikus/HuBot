"""depth_tops on every distinct RGBD frame we have"""
from common import *
from scripts import stack_height as sh
F=open(O+"f1713.txt").read().split(); e=sh.StackHeight(c)
for i in (5,300,700,1000,1300,1500,1600,1900,2500,2900):
    d="outputs/integration/combined_1713/frames/"+F[i]; I=cv2.imread(d+"/rgb.png"); D=cv2.imread(d+"/depth.png",-1)
    r=e.estimate(I,D); t=sh.depth_tops(c,e.reg,D,{p.key:p.xy for p in e.places if p.wall})
    print(i,"fit",e.reg.fitted," ".join(f"{k[1:]}:{r[k]['height']}/{'-' if v[0] is None else round(v[0],1)}({v[1]})" for k,v in t.items()))
