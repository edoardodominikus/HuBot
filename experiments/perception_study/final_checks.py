import sys; sys.path[:0]=["/mnt/hdd/mahjongbot/calib_logs/overhead"]
from common import *
from scripts import overhead_perception as op, stack_height as sh
from scripts.depth_fusion import Fusion
from scripts.live_perception import unpack_depth
F=open(O+"f1713.txt").read().split(); P=[cv2.resize(cv2.imread(f"outputs/integration/combined_1713/frames/{F[i]}/rgb.png")[100:460,560:1060],None,fx=1.5,fy=1.5) for i in (1500,1550)]
cv2.imwrite("/mnt/hdd/mahjongbot/calib_logs/moge_test/f1550.png",np.hstack(P))
J=json.load(open("/mnt/hdd/mahjongbot/calib_logs/moge_test/real_runs.json")); e=sh.StackHeight(c); ov=op.Overhead(c,None)
for f,r in J.items():
    if "start" not in f: continue
    E=json.load(open(os.path.dirname(f)+"/events.json")); lt=next((x["layout_target"] for x in E if "layout_target" in x),{}); s=lt.get("slot")
    if not s or s[:2]=="W3" or s=="W40": continue
    I=cv2.imread(f); e.estimate(I,None); slots={p.key:p.xy for p in e.places if p.wall}; M=Fusion(c,e.reg); M=M.moge(unpack_depth(r["moge"]),M.paper(I,np.zeros((720,1280))))
    q=op.sam_counts(ov._tiles(r["tiles"],M,e.reg,slots),[k for k in slots if slots[k][1]<0]); n=q[s][0]; want={"lower":1,"upper":2}[lt["layer"]]
    print(f.split("/")[-2],s,lt["layer"],"D435i mm",lt.get("depth_mm"),"planning accepted as",want,"| SAM fit:",n,"->","agrees" if n==want else "can not tell" if n is None else "REFUSE")
