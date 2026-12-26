from common import *
import a5
from scripts import layout_target as lt
D="outputs/integration/combined_1713/frames/"; ids=open(O+"f1713.txt").read().split()
X=np.array([[48,48,0],[48,-48,0],[-48,-48,0],[-48,48,0]],float)
ar=cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50),cv2.aruco.DetectorParameters())
for i in (5,700,1300,1600,2900):
    im=cv2.imread(D+ids[i]+"/rgb.png"); dp=cv2.imread(D+ids[i]+"/depth.png",-1)
    k,_,_=ar.detectMarkers(im); print(i,(k[0].reshape(4,2)-proj(X)).round(1).tolist())
    x,P,tgt,w=a5.solve(im); e=tgt-proj(P,x); print("  fit",len(P),np.sqrt((e**2).mean(0)).round(2),x.round(4))
    for L,z in lt.LAYERS.items(): print("  ",L,[None if (h:=lt.depth_height(c,dp,WALL[f"W{j:02}"][0],z)) is None else round(h,1) for j in range(1,13)])
