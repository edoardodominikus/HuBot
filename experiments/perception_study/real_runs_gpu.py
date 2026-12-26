import glob,json,cv2
from scripts.commission_table import Survey
from scripts.live_perception import Perception
p=Perception(Survey("outputs/lack_d435i/table_20261214_170338_034161/marker_pose.json")); p._load()
fs=sorted(glob.glob("/mnt/hdd/mahjongbot/grasp_runs/2026121[4-6]*/*_overhead.png")); fs=[f for f in fs if f.split("/")[-1] in("start_overhead.png","end_overhead.png")]; out={}
for i,f in enumerate(fs):
    print(f"progress {i+1}/{len(fs)}",flush=True); I=cv2.imread(f)
    if I is None or I.shape!=(720,1280,3): print("skip",f); continue
    r=p.once(i+1,I); r.pop("crops",None); out[f]=r
json.dump(out,open("/mnt/hdd/mahjongbot/calib_logs/moge_test/real_runs.json","w")); print("saved",len(out))
