from common import *
I=cv2.imread(R+"20261216-141520-grasp/start_overhead.png")[100:420,850:1060].astype(np.float32); J=cv2.GaussianBlur(I,(3,3),0)
b,g,r=cv2.split(J); V=J.max(2)
a=np.clip((g-b)/(V+10)*400,0,255); z=np.clip((g-(r+b)/2)/(V+10)*1000,0,255); q=np.clip((g-np.maximum(r,b))/(V+10)*1500,0,255)
o=np.hstack([I]+[cv2.cvtColor(x,cv2.COLOR_GRAY2BGR) for x in (a,z,q)]); cv2.imwrite(O+"d4.png",cv2.resize(o,None,fx=2.2,fy=2.2))
