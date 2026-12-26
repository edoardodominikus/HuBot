import sys, json, numpy as np
sys.path[:0]=["scripts","."]
import scripts.calib_balanced as cb
from scripts import grasp_tile as gt
from scripts.layout_target import WALL
for arm in ("right","left"):
    new=cb.current_model(arm); old=cb.original_model(arm)
    if arm=="right": old.base=np.array([-0.252635,-0.185,0.0024])
    else: old.base=np.array([-0.252635,0.185,0.0024])
    hov=json.load(open(gt.WS/gt.POSES_BY_ARM[arm]))["hover_test"]["raw"]
    for k in (["W01","W02","W04","W06"] if arm=="right" else ["W32","W34","W36","W38","W40"]):
        xy,yaw=WALL[k]; row=[]
        for n,m in (("old",old),("new",new)):
            for lay,top in (("lower",.014),("upper",.028)):
                try:
                    q=m.q(hov); roll,res=m.roll_for_yaw(q,yaw+90.); z=top-(gt.TILE_TOP-gt.GRASP_TIP_Z)
                    for zz in (top+.08,top+.045,z): 
                        q,err,tilt=m.ik(np.array([xy[0]/1000,xy[1]/1000-0.021*0,zz]),roll,q)
                        roll,res=m.roll_for_yaw(q,yaw+90.); q,err,tilt=m.ik(np.array([xy[0]/1000,xy[1]/1000,zz]),roll,q)
                    body=m.lowest_body(q)*1000; link=m.lowest_link(q)*1000
                    m.raw(q); row.append(f"{n} {lay}: ik {err*1000:.1f} tilt {tilt:.0f} roll off {res:.0f} housing {body:.0f} links {link:.0f}")
                except Exception as e: row.append(f"{n} {lay}: {type(e).__name__} {str(e)[:50]}")
        print(arm,k," | ".join(row))
m=cb.current_model("left"); o=cb.original_model("left")
# the flip test's relocate grab
for n,mm in (("old map",o),("new",m)):
    for x,y in ((-31,62),(-82,210)):
        q=mm.q(json.load(open(gt.WS/gt.POSES_BY_ARM["left"]))["hover_test"]["raw"]); b=[]
        for z in (.08,.04,.01): q,e,t=mm.ik(np.array([x/1000,y/1000,z]),q[4],q); b.append((int(z*1000),round(e*1000,1),round(t),round(mm.lowest_body(q)*1000)))
        print(n,(x,y),"(jaw z, ik err, tilt, housing height mm)",b)
