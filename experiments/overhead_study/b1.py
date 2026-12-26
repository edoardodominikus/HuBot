from common import *
from scripts import layout_target as lt
for d in sorted(glob.glob(R+"2026121[4-6]*")):
    ev=json.load(open(d+"/events.json")); 
    for e in ev:
        if "web_start" in e:
            w=e["web_start"]; s,l,u,v=w["target"].split("/"); pin=[int(u),int(v)]
            snap={}
            for L,z in lt.LAYERS.items():
                h=lt.ray_wall_hit(c,pin,z) or lt.snap_wall(c.s.plane([pin],z)[0][:2]); snap[L]=h and h[0]
            print(d.split("/")[-1],w["arm"],w["target"],"depth",w.get("layout",{}).get("depth_mm"),"snap",snap); break
for l in open("outputs/integration/web_motion/refusals.jsonl"):
    j=json.loads(l); r=j["row"]
    if j["time"]>"2026-12-15" and r.get("pin"):
        print(j["time"],r["pin"],r["layer"],j["why"][:60],{L:(h:=lt.ray_wall_hit(c,r["pin"],z) or lt.snap_wall(c.s.plane([r["pin"]],z)[0][:2])) and h[0] for L,z in lt.LAYERS.items()})
