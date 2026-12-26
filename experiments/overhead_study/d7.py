from common import *
from scripts import stack_height as sh
F=open(O+"f1713.txt").read().split()
TR={"1216":(R+"20261216-141520-grasp/start_overhead.png",dict(zip([f"W{i:02}" for i in range(1,13)],[0,1,0,1,2,0,2,1,2,2,2,1]))),
 "1713":(f"outputs/integration/combined_1713/frames/{F[1500]}/rgb.png",{f"W{i:02}":2 for i in range(1,13)})}
for nm,(f,t) in TR.items():
    I=cv2.imread(f); e=sh.StackHeight(c); r=e.estimate(I); look=sh._likelihood(I); P=[p for p in e.places if p.side=="right"]
    g={k:r[k]["guess"] for k in t}; print(nm,"found",list(g.values()))
    by={p.key:p for p in P}
    for lab,q in (("found",g),("truth",t),("alt12=0",{**t,"W12":0}),("alt12=2",{**t,"W12":2}),("alt11=1",{**t,"W11":1})):
        s,h=sh._solve(P,look,e.reg,force=q); print("  ",lab,round(s),[(k[1:],by[k].offsets[cc]) for k,(n,cc) in h.items() if k[0]=="W" and n])
