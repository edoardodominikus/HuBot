from common import *
F=open(O+"f1713.txt").read().split()
def smp(I,name,pts):
    print(name,{k:np.median(I[v-1:v+2,u-1:u+2].reshape(-1,3),0).astype(int).tolist() for k,(u,v) in pts.items()})
I=cv2.imread(R+"20261216-141520-grasp/start_overhead.png")
smp(I,"1216 W02",dict(top=(970,360),near_green=(973,376),left_green=(948,362),near_white=(973,381),left_white=(945,370),paper=(1010,360),cell=(982,398),wood=(1060,200),sleeve=(1060,400)))
I=cv2.imread(f"outputs/integration/combined_1713/frames/{F[1500]}/rgb.png")
smp(I,"1713",dict(top=(1010,360),near_green=(1010,386),lowgreen=(1005,400),near_white=(1005,393),paper=(1010,250),leftgreen=(935,290)))
