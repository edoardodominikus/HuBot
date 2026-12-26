import sys; sys.path[:0]=["/mnt/hdd/mahjongbot/calib_logs/overhead"]
from common import *
from scripts import stack_height as sh
from collections import Counter
def table(name,pairs):
    C=Counter(pairs); labs=[0,1,2]; preds=[0,1,2,None]
    print(f"\n{name}: n={len(pairs)}  (rows truth, cols answer 0/1/2/unsure)")
    for t in labs:
        if any(p[0]==t for p in pairs): print("  truth",t," ".join("%5d"%C[(t,p)] for p in preds))
    dec=[p for p in pairs if p[1] is not None]; wrong=[p for p in dec if p[0]!=p[1]]
    print("  decided %d/%d, wrong %d, unsure %d"%(len(dec),len(pairs),len(wrong),len(pairs)-len(dec)))
rows=json.load(open(O+"v_depth.json"))
truth=lambda i,k: (2 if i<1600 else 0) if int(k[1:])<=12 else 0
tune=lambda i: i in (1500,)
fused=[(truth(i,k),v[0]) for i,r in rows for k,v in r.items() if not tune(i)]
rgbo=[(truth(i,k),v[1]) for i,r in rows for k,v in r.items() if not tune(i)]
table("combined_1713 held out frames, FUSED depth+RGB (29 frames x 24 slots)",fused)
table("combined_1713 held out frames, RGB fit alone (forced answer, no unsure)",rgbo)
# RGB only images, 12-16 right wall: operator confirmed W04=1, W05=2, rest hand labelled
T=dict(zip([f"W{i:02}" for i in range(1,13)],[0,1,0,1,2,0,2,1,2,2,2,1]))
e=sh.StackHeight(c); out={}
for nm,f,t in (("141520 start (TUNED ON)",R+"20261216-141520-grasp/start_overhead.png",T),("141706 end (held out)",R+"20261216-141706-grasp/end_overhead.png",{**T,"W02":0})):
    r=e.estimate(cv2.imread(f)); e.last=None
    p=[(t[k],r[k]["height"]) for k in t]; table(nm+" RGB only (no depth), with unsure",p)
    print("  ",{k:(t[k],r[k]["height"],r[k]["rgb_height"]) for k in t})
