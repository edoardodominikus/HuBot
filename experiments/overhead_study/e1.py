from common import *
I=cv2.imread(R+"20261216-141520-grasp/start_overhead.png"); J=cv2.GaussianBlur(I,(3,3),0).astype(float)
def col(u0,v0,v1,du=0):
    for v in range(v0,v1):
        u=int(u0+du*(v-v0)); b,g,r=J[v,u]; print(v,u,"V%3d G-RB %.3f  G-R %.3f G-B %.3f  "%(max(b,g,r),(g-(r+b)/2)/(max(b,g,r)+10),(g-r)/(max(b,g,r)+10),(g-b)/(max(b,g,r)+10)),"#"*int(max(0,(g-(r+b)/2)/(max(b,g,r)+10)*200)))
print("W05->W04 column"); col(948,272,350)
