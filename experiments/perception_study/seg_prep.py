"""CPU only: pick frames, line the camera up with the print, fit the right wall, write SAM point seeds (one per top tile)."""
import sys,glob,json; sys.path[:0]=["/mnt/hdd/mahjongbot/calib_logs/moge_test"]
from fusion import *
I="outputs/integration/"; a=sorted(glob.glob(I+"combined_1713/frames/*/rgb.png")); pick=lambda l,n:[l[int(i)] for i in np.linspace(0,len(l)-1,n)]
sets={"dev":[a[-1]],"A":pick(a[420:640],2),"B":pick(a[900:1380],2),"C1706":pick(sorted(glob.glob(I+"combined_1706/frames/*/rgb.png")),2),"P1654":pick(sorted(glob.glob(I+"printed_trial_1654/frames/*/rgb.png")),2)}
out=[]
for s,fs in sets.items():
    for f in fs:
        img=cv2.imread(f); x,*_=solve(img); R,t=pose(x); box,iou=fit_box(img,R,t,WALLS["right"]); x0,x1,y0,y1=box
        P=np.array([[xc,(y0+y1)/2,28.] for xc in np.arange(x0+11,x1,22)]); uv=cv2.projectPoints(P,cv2.Rodrigues(R)[0],t,K,None)[0].reshape(-1,2)
        out.append(dict(set=s,frame=f,rvec=cv2.Rodrigues(R)[0].ravel().tolist(),tvec=t.tolist(),box=list(box),iou=float(iou),seeds=uv.round(1).tolist()))
        print(s,f.split("/")[-2],"wall IoU %.2f"%iou,"seeds",len(uv))
json.dump(out,open(sys.argv[1],"w"),indent=1)
