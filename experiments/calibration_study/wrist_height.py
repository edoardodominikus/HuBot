import sys, json, numpy as np, cv2
sys.path[:0]=["scripts","."]
from pathlib import Path
import scripts.calib_balanced as cb
from scripts import layout_register as lr
from scripts.layout_target import WALL
R=Path("/mnt/hdd/mahjongbot/grasp_runs"); M={a:cb.current_model(a) for a in ("right","left")}
def widths(m,I,q,slot,h,c,z=.014):
    """Apparent long side (mm) of the green top at a slot, measured on the plane z, plus the rows used."""
    x,y=np.array(WALL[slot][0],float); P=lr._rot(h[1]).T@(np.array([x,y])-c-[h[2],h[3]])+c       # slot centre in the model frame
    v,ok,_=m.topdown(I,q,P/1000,z,half_mm=40); s=6; H=cv2.getRotationMatrix2D((40,40),-h[1],1.)
    v=cv2.resize(v,None,fx=s,fy=s,interpolation=cv2.INTER_CUBIC); ok=cv2.resize(ok.astype(np.uint8),None,fx=s,fy=s,interpolation=cv2.INTER_NEAREST)>0
    hsv=cv2.cvtColor(v,cv2.COLOR_BGR2HSV); g=cv2.inRange(hsv,(30,50,25),(90,255,255))>0
    W=[]; C=[]
    for r in range(int((40-9)*s),int((40+9)*s)):
        row=g[r]&ok[r]; o=ok[r]; mid=40*s
        idx=np.flatnonzero(row[mid-25*s:mid+25*s])
        if len(idx)<18*s: continue
        a,b=idx[0]+mid-25*s,idx[-1]+mid-25*s
        if not o[max(0,a-2*s):a].all() or not o[b:b+2*s].all(): continue       # both ends must be seen against paper
        W.append((b-a+1)/s); C.append(((40*s-(a+b)/2)/s))
    return (round(float(np.median(W)),1),len(W)//s,round(float(np.median(C)),1)) if len(W)>3*s else None
cases=[]
for d in sorted(R.glob("202612*")):
    if not (d/"events.json").exists(): continue
    ev=json.load(open(d/"events.json")); cp={e["calib_pose"]["frame_seq"]:e["calib_pose"] for e in ev if "calib_pose" in e}
    arm=next((e["web_start"]["arm"] for e in ev if "web_start" in e),None)
    if arm is None or cp: continue
    tg=next((e["layout_target"] for e in ev if "layout_target" in e),None)
    fr=[(d/e["frame"]["file"],e["frame"]["q_raw"]) for e in ev if "frame" in e]
    if not fr:
        pos=None
        for e in ev:
            if "slot_check_refused" in e or "align" in e: break
            x=e.get("reply") or {}
            if isinstance(x.get("pos"),dict) and len(x["pos"])>=5: pos=x["pos"]
        p=next((p for p in (d/"slot_check_wrist.png",*sorted(d.glob("align_z*_0_wrist.png"),key=lambda p:-int(p.name.split("_")[1][1:]))) if p.exists()),None)
        if p is None or pos is None: continue
        fr=[(p,pos)]
    for p,q_ in fr[:2]: cases.append((d.name,p,q_,arm,tg))
for n,p,q_,arm,tg in cases:
    m=M[arm]; I=cv2.imread(str(p)); q=m.q(q_); c=np.array(tg["center_mm"][:2],float)
    H=[h for h in lr.register(m,I,q,c)["hypotheses"] if np.hypot(h[2],h[3])<=8]
    if not H: continue
    out={}
    for k in (["W01","W02","W03","W04","W05","W06","W07","W08","W09"] if arm=="right" else [f"W{i}" for i in range(31,41)]):
        try: w=widths(m,I,q,k,H[0],c)
        except ValueError: continue
        if w: out[k]=w
    Rm,pc=m.camera(q); print(n[4:15],arm,p.name[:20],"cam h %.0f"%(pc[2]*1000),"expect 2-high looks %.1f mm"%(30*(pc[2]*1000-14)/(pc[2]*1000-28)),"|",out)
