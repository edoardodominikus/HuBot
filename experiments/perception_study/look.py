import sys,glob,json,cv2,numpy as np
sys.path[:0]=["/mnt/hdd/mahjongbot/calib_logs/overhead"]
from common import *
fs=sorted(glob.glob("outputs/integration/combined_1713/frames/*/bundle.json"))
v={}
for f in fs: v.setdefault(json.load(open(f))["calibration"],[]).append(f)
print("now",c.s.version,{k:(len(x),x[0].split('/')[-2],x[-1].split('/')[-2]) for k,x in v.items()})
S=sys.argv[1]; good=v.get(c.s.version) or fs
pick=[good[int(i)] for i in np.linspace(0,len(good)-1,6)]
T=[]
for f in pick:
    d=f.rsplit('/',1)[0]; a=cv2.imread(d+"/rgb.png"); cv2.putText(a,d.split('/')[-1],(20,40),0,1,(0,0,255),2); T.append(cv2.resize(a,(640,360)))
cv2.imwrite(S+"/sheet.png",np.vstack([np.hstack(T[:2]),np.hstack(T[2:4]),np.hstack(T[4:])]))
