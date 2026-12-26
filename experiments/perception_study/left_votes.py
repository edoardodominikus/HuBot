import sys; sys.path[:0]=["/mnt/hdd/mahjongbot/calib_logs/overhead"]
from common import *
from scripts import overhead_perception as op, stack_height as sh
from scripts.depth_fusion import Fusion
from scripts.live_perception import unpack_depth
J=json.load(open("/mnt/hdd/mahjongbot/calib_logs/moge_test/real_runs.json")); e=sh.StackHeight(c); ov=op.Overhead(c,None)
for f,r in J.items():
    I=cv2.imread(f); e.estimate(I,None); slots={p.key:p.xy for p in e.places if p.wall}; F=Fusion(c,e.reg)
    try: M=F.moge(unpack_depth(r["moge"]),F.paper(I,np.zeros((720,1280))))
    except ValueError: continue
    v=op.visible_slots(slots,e.reg,M); q=op.sam_counts(ov._tiles(r["tiles"],M,e.reg,slots),v)
    sym=lambda k: "-" if k not in q else "?" if q[k][0] is None else str(q[k][0])
    print(f.split("/")[-2][4:]+f.split("/")[-1][:5],"R","".join(sym(f"W{i:02}") for i in range(1,13)),"L W40..W29","".join(sym(f"W{i}") for i in range(40,28,-1)))
