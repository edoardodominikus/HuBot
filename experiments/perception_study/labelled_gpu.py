import json,os,cv2
from scripts.commission_table import Survey
from scripts.live_perception import Perception
p=Perception(Survey("outputs/lack_d435i/table_20261214_170338_034161/marker_pose.json")); p._load()
F=open("/mnt/hdd/mahjongbot/calib_logs/overhead/f1713.txt").read().split(); ix=[i for i in range(0,len(F),50)]; out={}
for n,i in enumerate(ix):
    print(f"progress {n+1}/{len(ix)}",flush=True); r=p.once(n+1,cv2.imread(f"outputs/integration/combined_1713/frames/{F[i]}/rgb.png")); out[str(i)]=dict(r,frame=F[i])
json.dump(out,open("/mnt/hdd/mahjongbot/calib_logs/moge_test/labelled.json","w"))
