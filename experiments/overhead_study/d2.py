from common import *
from scripts import stack_height as sh
V=[]
for f in ("d1_141520_W02.png","d1_200830e_W02.png","d1_1713_full.png"):
    J=cv2.imread(O+f); V.append(cv2.resize(J,(700,700)))
I=cv2.imread(R+"20261216-141520-grasp/start_overhead.png")[340:400,930:1010]; g=sh.greenness(I)
V.append(cv2.resize(np.hstack([I,cv2.cvtColor((g*255).astype(np.uint8),cv2.COLOR_GRAY2BGR)]),(1400,525))); 
cv2.imwrite(O+"d2.png",np.vstack([np.hstack(V[:3]),np.pad(V[3],((0,0),(0,700),(0,0)))]))
b,gg,r=[a.astype(int) for a in cv2.split(I)]; print((gg-np.maximum(r,b))[::4,::5])
