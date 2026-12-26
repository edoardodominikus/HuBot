"""Dashboard with saved frames and a FAKE arm, for checking the page. No cameras, no GPU, no serial port, no motors.
The real ArmClient, the joint reader and subprocess starts of the workspace are replaced before anything runs."""
import sys; sys.path[:0]=["/mnt/hdd/mahjongbot/calib_logs/overhead"]
from common import *
import threading,time
from pathlib import Path
from types import SimpleNamespace
from http.server import ThreadingHTTPServer
from scripts import grasp_tile as gt, web_motion as wm, default_pose as dp, check_rest_pose as cr, overhead_perception as op
from scripts.play_table import CameraDebugHandler, GameServer
sys.modules["grasp_tile"]=gt   # flip_tile imports it by this name: never a second, unpatched motor client
PORT=int(sys.argv[1]); SLOW=float(sys.argv[2]) if len(sys.argv)>2 else 0.0; T=Path(sys.argv[3]); T.mkdir(exist_ok=True,parents=True)
REST={"left":[2079,1201,2830,1977,2914],"right":[2138,969,3138,1898,2048]}; LOG=[]
class FakeArm:
    """Answers like arm_server.py, with the same step limit, measured from its last goal."""
    def __init__(s,log,arm="left"):
        s.log,s.arm,s.halt=log,arm,False; s.pos=dict(zip(gt.ARM,REST[arm]),gripper=2062 if arm=="left" else 1925); s.hello=dict(ok=True,pos=dict(s.pos),ranges=rng(arm),grasp=json.loads((gt.WS/gt.MOTION_BY_ARM[arm]).read_text())["grasp"]); s.hello["streaming"]={k:v for k,v in json.loads((gt.WS/gt.MOTION_BY_ARM[arm]).read_text())["streaming"].items() if k!="fast"}
    def call(s,cmd,**k):
        LOG.append((s.arm,cmd,k)); r=dict(ok=True)
        if s.halt and cmd not in("positions","temps","release","enable"): r=dict(ok=False,stop=True,reason="operator stop",pos=dict(s.pos)); s.halt=False; return r
        if cmd=="move":
            d=max(abs(k["goal"][j]-s.pos[j]) for j in gt.ARM)
            if d>800: return dict(ok=False,stop=True,reason=f"Move of {d} counts exceeds 800",pos=dict(s.pos))
            for _ in range(int(d/800*SLOW*10)):
                time.sleep(.1)
                if s.halt: s.halt=False; return dict(ok=False,stop=True,reason="operator stop",pos=dict(s.pos))
            s.pos.update(k["goal"]); 
        elif cmd=="gripper":   # closing ends on a 22 mm tile
            st=k["goal"]<s.pos["gripper"] and s.pos["gripper"]>2400 and s.arm=="left"; s.pos["gripper"]=2330 if st else k["goal"]
            r.update(reached=not st,stalled=st,goal=k["goal"]); s.log({"call":dict(cmd=cmd,**k)}); return dict(r,pos=s.pos["gripper"])
        elif cmd=="traj":
            s.pos.update({j:int(round(k["points"][-1]["q"][j])) for j in gt.ARM}); g=[p["g"] for p in k["points"] if "g" in p]
            time.sleep(min(3.0,len(k["points"])*k["dt"]*SLOW/10)); k={"points":len(k["points"]),"label":k.get("label")}
            if g: s.pos["gripper"]=g[-1]; r["gripper"]=dict(pos=g[-1],goal=g[-1])
        elif cmd=="temps": return dict(ok=True,temps={j:33 for j in s.pos})
        elif cmd=="release": REST[s.arm]=[s.pos[j] for j in gt.ARM]; return dict(ok=True,released=True)
        s.log({"call":dict(cmd=cmd,**k)}); return dict(r,pos=dict(s.pos))
    def stop(s): s.halt=True
    def close(s): pass
def rng(arm): return {k:list(v) for k,v in json.loads((gt.WS/gt.MOTION_BY_ARM[arm]).read_text())["validated_ranges_raw"].items()}
def boom(*a,**k): raise RuntimeError("mock: no processes")
wm.REFUSALS=T/"refusals.jsonl"; gt.ArmClient=FakeArm; gt.subprocess=SimpleNamespace(Popen=boom,run=boom,PIPE=None); cr.subprocess=gt.subprocess
def read(arm): time.sleep(1.5); return dict(zip(gt.ARM,REST[arm]),gripper=2062 if arm=="left" else 1925)
dp.save.__defaults__=(read,); dp.FILE=T/"default_pose.json"; wm.STATE=T/"state.json"; gt.runs_dir=lambda: T/"runs"; (T/"runs").mkdir(exist_ok=True); wm.other_arm_processes=lambda: []
wm.STATE.write_text(json.dumps({a:dict(survey="SURVEY",dry_run_ok=True) for a in ("right","left")}))
HAND="1m 2m 3m 4m 5m 7p 7p 2s 3s 4s 6s 8s 5z 5z 1z 9p".split()+[None]
J=json.load(open("/mnt/hdd/mahjongbot/calib_logs/moge_test/labelled.json"))["0"]
d="outputs/integration/combined_1713/frames/"+J["frame"]; A={k:cv2.imread(f"{d}/{k}.png",-1 if k=="depth" else 1) for k in("rgb","depth","left","right")}
class Feed:
    error=None; device={}; printed_grid=False
    def __init__(s,f): s.f=f
    def recent(s): t=time.monotonic(); return ((s.f.copy(),t-.1),(s.f.copy(),t))
    def get(s): return s.recent()[-1]
    def wait_newer(s,t,timeout=5): time.sleep(.05); return s.f.copy()
srv=GameServer.__new__(GameServer); ThreadingHTTPServer.__init__(srv,("127.0.0.1",PORT),CameraDebugHandler); srv.room="/r/"; srv.debug_path=srv.recording=None
from scripts.player_debug import saved_intrinsics
srv.intrinsics=saved_intrinsics()[:2]; srv.pickup_check=c; c.survey=json.load(open("outputs/lack_d435i/table_20261214_170338_034161/survey.json")); srv.feeds={k:Feed(v) for k,v in A.items() if v is not None}
s0=json.loads(wm.STATE.read_text()); s0["right"]["survey"]=s0["left"]["survey"]=c.survey["calibration"]; wm.STATE.write_text(json.dumps(s0))
ov=srv.overhead=op.Overhead(c,srv.feeds["depth"]); op.attach(c,ov); hub=SimpleNamespace(latest=None,perception_status=None,first_row=None)
srv.live_yolo=SimpleNamespace(server=hub,read=lambda: dict(stamp=time.monotonic_ns(),rack=HAND) if hub.latest else dict(error="Waiting for queued live YOLO"))
from scripts.hand_advice import HandWatch; srv.hand_watch=HandWatch(srv.live_yolo)
def worker():
    time.sleep(4); hub.first_row=time.monotonic(); ov.worker_status=dict(moge="loading",sam="loading"); t0=time.monotonic()
    while True:
        now=time.monotonic_ns(); hub.latest=dict(stamp=now)
        if time.monotonic()-t0>12: ov.sent(now,A["rgb"],now/1e9); ov.received(dict(J,stamp=now))
        time.sleep(2)
threading.Thread(target=worker,daemon=True).start()
from scripts import web_flip as wf; ft=wf.flip_module(); assert ft.gt.ArmClient is FakeArm and ft.st.gt.ArmClient is FakeArm
# no flip scene in the saved wrist frames: the wrist reading answers with the tile under the jaws
def under(m,f,q,**k):
    j=srv.web_motion.job
    if hasattr(j,"fetch_from"): xy,yaw=j.fetch_from or j.goal
    else: g=j.selected["geometry"]; xy,yaw=np.asarray(g["center_mm"][:2])/1000,g["yaw_deg"] or 0.0   # a pick
    return [dict(x_mm=float(xy[0]*1000),y_mm=float(xy[1]*1000),yaw_deg=float(yaw),size_mm=[30.,22.],fill=.9)],None,None
from scripts import layout_target as lt
if len(sys.argv)>4:   # the saved picture has no loose tile on the left: pretend one lies where the page clicks
    lt.rgb_face=lambda ch,im,xy,z:(xy,0.0 if xy[0]>-45 else 30.0); lt.depth_height=lambda *a:11.0
if len(sys.argv)>4: ft.st.fit_tile_wrist=gt.fit_tile_wrist=under; ft.back_fraction=lambda *a,**k:(.9,400)
srv.web_motion=wm.WebMotion(srv); srv.web_motion.start_prefill(); print("mock on",PORT,flush=True); srv.serve_forever()
