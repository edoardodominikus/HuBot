"""Validation of the depth path on every 100th RGBD frame of combined_1713 (static walls, right wall changes)."""
import sys,time; sys.path[:0]=["/mnt/hdd/mahjongbot/calib_logs/overhead"]
from common import *
from scripts import stack_height as sh
F=open(O+"f1713.txt").read().split(); e=sh.StackHeight(c); T=[]
rows=[]
for i in range(0,len(F),100):
    d="outputs/integration/combined_1713/frames/"+F[i]; I=cv2.imread(d+"/rgb.png"); D=cv2.imread(d+"/depth.png",-1)
    t=time.perf_counter(); r=e.estimate(I,D); T.append(time.perf_counter()-t)
    rows.append((i,{k:(v["height"],v["rgb_height"],v["depth_mm"]) for k,v in r.items()}))
    print(i,"%3.0f ms"%(T[-1]*1e3)," ".join(f"{k[1:]}:{'?' if v['height'] is None else v['height']}{'' if v['height'] is None or v['rgb_height']==v['height'] else '*'}" for k,v in r.items()),flush=True)
print("median ms after warm-up",np.median(T[1:])*1e3,"max",max(T[1:])*1e3)
json.dump(rows,open(O+"v_depth.json","w"))
