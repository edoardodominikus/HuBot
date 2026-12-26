"""Rehearsal of the live perception with saved frames: real worker, real socket, real dashboard classes. No hardware."""
import sys,time,json,base64,subprocess,threading,resource; sys.path[:0]=["/mnt/hdd/mahjongbot/calib_logs/overhead"]
from common import *
from pathlib import Path
from scripts import overhead_perception as op, stack_height as sh
from scripts.live_yolo import LiveView
POSE="outputs/lack_d435i/table_20261214_170338_034161/marker_pose.json"
OUT=Path("/mnt/hdd/mahjongbot/calib_logs/moge_test/e2e"); OUT.mkdir(exist_ok=True)
root=Path("outputs/integration/combined_1713/frames"); fs=sorted(p for p in root.iterdir() if (p/"depth.png").is_file())
pick=[fs[int(len(fs)*q)] for q in (.05,.35,.65,.95)]; data=[(cv2.imread(str(p/"rgb.png")),cv2.imread(str(p/"depth.png"),-1)) for p in pick]
SECONDS=40
class Feed:
    error=None
    def __init__(s,i): s.i=i; s.h=[]; s.lock=threading.Lock()
    def push(s,f,t):
        with s.lock: s.h=(s.h+[(f,t)])[-4:]
    def recent(s):
        with s.lock: return tuple(s.h)
    def get(s):
        with s.lock: return (s.h[-1][0].copy(),s.h[-1][1]) if s.h else (None,0)
rgb,dep=Feed(0),Feed(1); stop=False; cur=0
def pump():
    while not stop:
        a,b=data[cur]; t=time.monotonic(); rgb.push(a.copy(),t); dep.push(b.copy(),t-.01); time.sleep(.1)
threading.Thread(target=pump,daemon=True).start()
lv=LiveView(rgb); ov=op.Overhead(c,dep); lv.server.overhead=ov; op.attach(c,ov)
w=subprocess.Popen(["bash","jobs/live_yolo.sh",str(lv.path),POSE,"--seconds","600"],stdout=open(OUT/"worker.log","w"),stderr=subprocess.STDOUT)
from scripts.play_table import CameraDebugHandler,GameServer
from http.server import ThreadingHTTPServer
srv=GameServer.__new__(GameServer); ThreadingHTTPServer.__init__(srv,("127.0.0.1",0),CameraDebugHandler); srv.room="/r/"; srv.feeds={}; srv.overhead=ov; srv.live_yolo=lv; threading.Thread(target=srv.serve_forever,daemon=True).start()
PROBE="""import sys,time,urllib.request as u,json
L=[];n=0;P=[]
try:
    while True:
        t=time.time();u.urlopen(sys.argv[1]+"live-yolo",timeout=9).read();L.append(1e3*(time.time()-t));n+=1
        if n%10==0: t=time.time();u.urlopen(sys.argv[1]+"perception",timeout=9).read();P.append(1e3*(time.time()-t))
        if n%25==0: s=sorted(L);q=sorted(P);print(len(L),"live-yolo ms median %.0f p95 %.0f max %.0f | perception median %.0f max %.0f"%(s[len(s)//2],s[int(.95*len(s))],s[-1],q[len(q)//2],q[-1]),flush=True)
        time.sleep(.1)
except Exception as e: print("probe end",e)
"""
probe=subprocess.Popen([sys.executable,"-c",PROBE,f"http://127.0.0.1:{srv.server_port}/r/"],stdout=open(OUT/"probe.log","w"),stderr=subprocess.STDOUT)
t0=time.monotonic(); ages=[]; stale=0; pages=[]; saved={}; counts=[]; first=None; gpu=rss=0
for n in range(SECONDS*4):
    if n%4==0: print(f"progress {n//4+1}/{SECONDS}",flush=True)
    time.sleep(.25); cur=min(3,n*4//(SECONDS*4)) if first else 0
    r=lv.read()
    if first and "error" in r: stale+=1
    elif "error" not in r: ages.append(r["age_ms"]); counts.append((time.monotonic(),r["count"]))
    v=ov.view()
    if v["state"]=="ready":
        if first is None: first=time.monotonic()-t0
        pages.append(v["age_s"]); key=ov.latest["stamp"]
        if cur not in saved or saved[cur][0]!=key: saved[cur]=(key,v)
    if n%8==0:
        q=subprocess.run(["nvidia-smi","--query-compute-apps=used_memory","--format=csv,noheader,nounits"],capture_output=True,text=True).stdout.split()
        gpu=max([gpu]+[int(x) for x in q if x.isdigit()])
        for pid in subprocess.run(["pgrep","-f","scripts.live_yolo"],capture_output=True,text=True).stdout.split():
            try: rss=max(rss,int([l for l in open(f"/proc/{pid}/status") if l.startswith("VmRSS")][0].split()[1])//1024)
            except (OSError,IndexError): pass
    if w.poll() is not None: print("WORKER EXITED",w.returncode); break
print("first fused result after %.1f s"%(first or -1),"error",ov.error,"status",ov.worker_status,"received",ov.received_count,"dropped",ov.dropped)
if ages: print("YOLO age ms median %d p95 %d, stale polls after start %d of %d"%(np.median(ages),np.percentile(ages,95),stale,n))
if len(counts)>9: print("YOLO fps %.1f"%((counts[-1][1]-counts[0][1])/(counts[-1][0]-counts[0][0])))
if pages: print("fused age s median %.1f p95 %.1f max %.1f, over limit %.0f%%"%(np.median(pages),np.percentile(pages,95),max(pages),100*np.mean(np.array(pages)>op.FRESH_S)))
print("worker RAM MiB",rss,"GPU MiB (largest process)",gpu)
for i,(k,v) in saved.items():
    I,D=data[i]; base=sh.for_check(c).estimate(I,D); fused={x["slot"]:x["fused_height"] for x in v["slots"]}
    d=[s for s in base if base[s]["height"] is not None and fused.get(s) is not None and fused[s]!=base[s]["height"]]
    tl=[t for t in v["tiles"] if t["slot"]]
    print(f"frame {i} {pick[i].name}: moge {v['moge_ms']} sam {v['sam_ms']} fusion {v['fusion_ms']} ms; D435i unsure {[s for s in base if base[s]['height'] is None]}; fused unsure {[s for s in fused if fused[s] is None]}; disagree {d}; SAM {len(v['tiles'])} outlines, {len(set(t['slot'] for t in tl))} slots; notes {v['notes']}")
    for m in ("d435","moge","fused","sam"):
        if v.get(m+"_jpeg"): (OUT/f"{i}_{m}.jpg").write_bytes(base64.b64decode(v[m+"_jpeg"]))
    if i==3: json.dump(dict(view={a:b for a,b in v.items()},yolo=lv.server.latest and lv.server.latest["count"]),open(OUT/"view.json","w"))
probe.terminate(); probe.wait(); print("DASHBOARD ANSWER TIMES",open(OUT/"probe.log").read().strip().split("\n")[-1])
lv.close(); stop=True
try: print("worker exit",w.wait(timeout=30))
except subprocess.TimeoutExpired: w.terminate(); print("worker had to be terminated",w.wait())
