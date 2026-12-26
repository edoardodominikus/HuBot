"""Click a slot's visible top with the other layer selected: which slot does locate name?"""
import sys; sys.path[:0]=["/mnt/hdd/mahjongbot/calib_logs/overhead"]
from common import *
from scripts import layout_target as lt
F=open(O+"f1713.txt").read().split(); d="outputs/integration/combined_1713/frames/"+F[1500]
I=cv2.imread(d+"/rgb.png"); D=cv2.imread(d+"/depth.png",-1)
H=dict(W03=0,W04=1,W05=2,W06=0)
lt.stack_state=lambda check,image,depth,slot: dict(height=H.get(slot,2),top_layer={0:None,1:"lower",2:"upper"}[H.get(slot,2)],depth_mm=14.0*H.get(slot,2),confidence=0.95,reason="fake")
for slot,shown,chosen in (("W04","lower","upper"),("W05","upper","lower"),("W04","lower","lower"),("W05","upper","upper")):
    try: r=lt.locate(c,I,D,lt.slot_pixel(c,slot,shown),chosen); print(slot,shown,"click with",chosen,"->",r["layout"]["slot"],"ok")
    except lt.LayerRefusal as e: print(slot,shown,"click with",chosen,"->",e.slot,str(e),e.top_layer)
