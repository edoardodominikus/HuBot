"""Root cause of 'W04 upper accepted with depth 22.7 mm'."""
from common import *
from scripts import stack_height as sh, layout_target as lt
pin=[958,297]
eye=c.s.eye; print("camera eye (table mm)",eye.round(1))
for z in (28,24,22.7,20,14,0):
    print(" ray through pin",pin,"at z=%5.1f -> table xy"%z,c.s.plane([pin],z)[0][:2].round(1))
print("W04 centre",WALL["W04"][0],"W05 centre",WALL["W05"][0],"-> W05 spans x",WALL["W05"][0][0]-11,"to",WALL["W05"][0][0]+11)
# where does the ray enter the W05 block (x from 23 to 45, z 0..28)?
for z in np.arange(28,0,-0.5):
    x,y=c.s.plane([pin],z)[0][:2]
    if x>=WALL["W05"][0][0]-11: print(" ray meets the HuBot side face of W05 at z=%.1f mm (x=%.1f): a two tile stack there reads about this height"%(z,x)); break
# reproduce the old numbers by mapping: depth points within 6 px of pin
print("old lower click on the same pixel: plane(pin,14) ->",c.s.plane([pin],14)[0][:2].round(1),"ray_wall_hit ->",(lt.ray_wall_hit(c,pin,14) or [None])[0])
print("parallax: a top 14 mm higher moves along the wall by %.1f mm in this view"%(c.s.plane([pin],14)[0][0]-c.s.plane([pin],28)[0][0]))
# survey error at the walls
for f in (R+"20261216-141520-grasp/start_overhead.png",R+"20261216-141706-grasp/end_overhead.png"):
    I=cv2.imread(f); r=sh.register(c,I)
    print(f.split("/")[-2],"refit rms px",round(r.rms_px,2))
    for k in ("W01","W04","W06","W12","W29","W34","W40","DR10"):
        xy=WALL[k][0] if k in WALL else None
        if xy is None: continue
        uv=r.project([[*r.printed(xy),0]]); saved=c.s.plane(uv,0)[0][:2]
        uv14=r.project([[*r.printed(xy),14]]); px=np.linalg.norm(uv14-c.s.project([[*xy,14]]))
        print("  %s printed cell centre, as the saved survey sees it, minus design: %s mm (%.1f px at 14 mm)"%(k,(saved-xy).round(1),px))
