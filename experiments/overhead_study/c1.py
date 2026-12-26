from common import *
import time
from scripts import stack_height as sh
def draw(im,e,res,S=4,box=None):
    x0,y0,w,h=box; o=cv2.resize(im[y0:y0+h,x0:x0+w],None,fx=S,fy=S,interpolation=cv2.INTER_CUBIC)
    for p in e.places:
        if not p.wall: continue
        r=res[p.key]; n=r["height"]; c0=e.reg.printed(p.xy0)
        q=((e.reg.project([[*(c0+[a*11,b*15]),0] for a,b in ((-1,-1),(1,-1),(1,1),(-1,1))])-[x0,y0]+.5)*S).round().astype(np.int32); cv2.polylines(o,[q],True,(0,0,255),1)
        g=r["guess"] if n is None else n
        if g:
            d=r["offset_mm"] or [0,0]; z=14*g
            q=((e.reg.project([[*(c0+d+[a*11,b*15]),z] for a,b in ((-1,-1),(1,-1),(1,1),(-1,1))])-[x0,y0]+.5)*S).round().astype(np.int32); cv2.polylines(o,[q],True,(255,255,0) if g==1 else (255,0,255),2 if n is not None else 1)
        t=((e.reg.project([[*(c0+[0,-30 if c0[1]<0 else 30]),0]])[0]-[x0,y0])*S).astype(int)
        cv2.putText(o,f"{p.key[1:]}:{'?' if n is None else n} {r['confidence']:.1f}",(int(t[0])-25,int(t[1])),0,.5,(0,0,200),1)
    return o
BR=(860,150,200,290); BL=(310,110,160,290)
if __name__=="__main__":
    e=sh.StackHeight(c); V=[]
    for f in sys.argv[2:]:
        im=cv2.imread(f); t=time.perf_counter(); res=e.estimate(im); t1=time.perf_counter(); e.last=None; e.estimate(im); t2=time.perf_counter()
        print(f[-45:],"fit",e.reg.fitted,e.reg.rms_px,"ms",round((t1-t)*1e3),round((t2-t1)*1e3))
        print("  "," ".join(f"{k[1:]}:{r['height'] if r['height'] is not None else '?'+str(r['guess'])}/{r['confidence']:.1f}/{r['seen']:.1f}" for k,r in res.items()))
        V.append(np.hstack([draw(im,e,res,4,BL),draw(im,e,res,4,BR)]+[]) if BL[3]==BR[3] else np.hstack([draw(im,e,res,4,BL),draw(im,e,res,4,BR)]))
    cv2.imwrite(sys.argv[1],np.vstack(V))
