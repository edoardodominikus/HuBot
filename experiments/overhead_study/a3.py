from common import *
x=np.array([2.0e-3,-6e-4,1.12e-2,.36,.25,-1.33])
im=cv2.imread(R+"20261216-141520-grasp/start_overhead.png"); S=7; x0,y0=905,255
o=cv2.resize(im[y0:y0+140,x0:x0+130],None,fx=S,fy=S,interpolation=cv2.INTER_CUBIC); raw=o.copy()
for k in ["W01","W02","W03","W04","W05","W06"]:
    X,Y=WALL[k][0]
    for z,col in ((0,(0,0,255)),(14,(255,255,0)),(28,(255,0,255))):
        q=((proj([[X-11,Y-15,z],[X+11,Y-15,z],[X+11,Y+15,z],[X-11,Y+15,z]],x)-[x0,y0]+.5)*S).round().astype(np.int32)
        cv2.polylines(o,[q],True,col,1); cv2.putText(o,k[1:]+"/%d"%z,tuple(int(v) for v in q.mean(0)),0,.5,col,1)
cv2.imwrite(O+"a3.png",np.hstack([raw,o]))
