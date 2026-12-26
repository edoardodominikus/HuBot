import sys,time; sys.path[:0]=["/mnt/hdd/mahjongbot/calib_logs/overhead"]
from common import *
from scripts import stack_height as sh
F=open(O+"f1713.txt").read().split(); e=sh.StackHeight(c); T=[]
L=lambda i:(cv2.imread("outputs/integration/combined_1713/frames/"+F[i]+"/rgb.png"),cv2.imread("outputs/integration/combined_1713/frames/"+F[i]+"/depth.png",-1))
e.estimate(*L(1400))
for i in range(1401,1431):
    a=L(i); t=time.perf_counter(); e.estimate(*a); T.append(time.perf_counter()-t)
print("median %.0f ms  p90 %.0f ms  max %.0f ms"%(1e3*np.median(T),1e3*np.percentile(T,90),1e3*max(T)))
