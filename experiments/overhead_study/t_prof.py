import sys,time,cProfile,pstats; sys.path[:0]=["/mnt/hdd/mahjongbot/calib_logs/overhead"]
from common import *
from scripts import stack_height as sh
F=open(O+"f1713.txt").read().split(); e=sh.StackHeight(c)
L=lambda i:(cv2.imread("outputs/integration/combined_1713/frames/"+F[i]+"/rgb.png"),cv2.imread("outputs/integration/combined_1713/frames/"+F[i]+"/depth.png",-1))
e.estimate(*L(1400)); A=[L(i) for i in range(1401,1411)]
pr=cProfile.Profile(); pr.enable()
for a in A: e.estimate(*a)
pr.disable(); pstats.Stats(pr).sort_stats("tottime").print_stats(12)
