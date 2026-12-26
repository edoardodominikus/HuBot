from common import *
fs=[R+"20261216-141520-grasp/start_overhead.png",R+"20261216-141706-grasp/end_overhead.png",R+"20261214-230617-dry/start_overhead.png",R+"20261215-203846-grasp/start_overhead.png"]
T=lr.TEMPLATE_MM
ar=cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50),cv2.aruco.DetectorParameters())
for f in fs:
    im=cv2.imread(f); g=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY); hsv=cv2.cvtColor(im,cv2.COLOR_BGR2HSV)
    k,i,_=ar.detectMarkers(im); X=np.array([[48,48,0],[48,-48,0],[-48,-48,0],[-48,48,0]],float)
    print(f[-45:], "marker", None if i is None else (k[0].reshape(4,2)-proj(X)).round(2).tolist())
    green=cv2.inRange(hsv,(30,40,30),(90,255,255)); bg=cv2.medianBlur(g,21).astype(int)
    paper=(bg>115)&(cv2.dilate(green,np.ones((7,7)))==0)
    ink=(bg-g.astype(int)>10)
    dt=cv2.distanceTransform((~ink).astype(np.uint8)*255,cv2.DIST_L2,5).clip(0,6)
    P=np.c_[T,np.zeros(len(T))]
    def vis(x):
        uv=proj(P,x); r=np.rint(uv).astype(int); ok=(r[:,0]>2)&(r[:,0]<1277)&(r[:,1]>2)&(r[:,1]<717)
        ok[ok]=paper[r[ok,1],r[ok,0]]; return ok
    def cost(x,ok,aff=None):
        uv=proj(P[ok],x).astype(np.float32); return cv2.remap(dt,uv[None],None,1).ravel()
    x=np.zeros(6); 
    for it in range(4):
        ok=vis(x); r=least_squares(cost,x,args=(ok,),loss="soft_l1",f_scale=.7,x_scale=[.002]*3+[1]*3); x=r.x
    print(ok.sum(),"dt before",cost(np.zeros(6),ok).mean().round(2),"after",cost(x,ok).mean().round(2),"x",x.round(4))
    o=cv2.resize(im,None,fx=3,fy=3,interpolation=cv2.INTER_CUBIC)
    for (xx,col) in ((x,(0,0,255)),):
        for q in (proj(P,xx)*3+1).round().astype(int): cv2.circle(o,tuple(q),1,col,-1)
    cv2.imwrite(O+"a1_%s.png"%f.split('/')[-2],o[330:1330,2300:3400])
    cv2.imwrite(O+"a1L_%s.png"%f.split('/')[-2],o[330:1330,1200:2300])
