"""Exercise the actual camera page in an isolated replay server and Chrome profile."""

import argparse
import json
import secrets
import subprocess
import tempfile
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path

from scripts.play_table import ROOT, CameraDebugHandler
from scripts.table_twin import TwinEndpoint
from scripts.verify_twin import stats

PROBE = r"""
(async()=>{
 const by=id=>document.getElementById(id)
 const report=data=>fetch("result",{method:"POST",body:JSON.stringify(data)})
 try {
  const frame=()=>new Promise(r=>requestAnimationFrame(()=>r(performance.now())))
  const wait=async test=>{
    const start=performance.now()
    while(!test()){
      if(performance.now()-start>20000)throw Error(by("ttStatus").textContent)
      await frame()
    }
  }
  await wait(()=>by("ttStats").textContent.includes("Draw")&&by("ttStatus").textContent.includes("orbit"))
  const ready=performance.now(),c=by("ttCanvas")
  c.scrollIntoView({block:"center"})
  const out={ready_ms:ready,canvas:[c.width,c.height],source:by("ttLabel").textContent,
    initial:by("ttStats").textContent,user_agent:navigator.userAgent,views:{}}
  const settings=[["native",["Native depth"]],["fused",["Fused"]],["combined",["Native depth","Fused","MoGe 2"]]]
  for(const [key,on] of settings){
    for(const lab of by("ttLayers").children){
      const title=lab.textContent.trim(),box=lab.querySelector("input")
      if(["Native depth","Fused","MoGe 2"].includes(title)&&box.checked!==on.includes(title))box.click()
    }
    await frame()
    const samples=[],durations=[]
    // The canvas uses pointer capture for genuine drag events. Drive the orbit directly
    // via its pointer handler with a synthetic pointer and no physical input.
    const capture=c.setPointerCapture
    c.setPointerCapture=()=>{}
    c.onpointerdown({clientX:0,clientY:0})
    c.setPointerCapture=capture
    for(let i=0;i<135;i++){
      c.onpointermove({clientX:i*2,clientY:18*Math.sin(i/18)})
      const now=await frame()
      if(i>=15){
        samples.push(now)
        durations.push(parseFloat(by("ttStats").textContent.split("Draw ")[1]))
      }
    }
    c.onpointercancel()
    out.views[key]={samples,durations}
  }
  await report(out)
 }catch(e){await report({error:String(e)})}
})()
"""


class Probe(CameraDebugHandler):
    def do_GET(self):
        r = self.route()
        if r == "":
            html = (ROOT / "scripts/dashboard/cameras.html").read_bytes()
            return self.reply(
                200,
                "text/html; charset=utf-8",
                html + b"<script>" + PROBE.encode() + b"</script>",
            )
        if r and r.startswith(("twin/", "diagnostics", "recorded/", "twin.js")):
            return super().do_GET()
        self.send_error(404)

    def do_POST(self):
        n = int(self.headers.get("Content-Length", "0"))
        if self.route() != "result" or not 0 < n < 65536:
            return self.send_error(405)
        self.server.result = json.loads(self.rfile.read(n))
        self.reply(200, "text/plain", b"ok")
        self.server.done.set()


def benchmark(session, factory, archive):
    with (
        ThreadingHTTPServer(("127.0.0.1", 0), Probe) as s,
        tempfile.TemporaryDirectory() as profile,
    ):
        s.room = "/debug/" + secrets.token_urlsafe(16) + "/"
        s.recording = None
        s.feeds = {}
        s.debug_path = session
        s.twin = TwinEndpoint(s, factory, archive)
        s.done = threading.Event()
        thread = threading.Thread(target=s.serve_forever)
        thread.start()
        try:
            with subprocess.Popen(
                [
                    "google-chrome",
                    "--headless",
                    "--disable-gpu",
                    "--disable-extensions",
                    "--no-first-run",
                    "--disable-background-networking",
                    "--user-data-dir=" + profile,
                    "--window-size=1440,1050",
                    f"http://127.0.0.1:{s.server_port}{s.room}",
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            ) as chrome:
                try:
                    if not s.done.wait(70):
                        raise TimeoutError("No replay measurement returned")
                finally:
                    chrome.terminate()
                    chrome.wait(timeout=10)
        finally:
            s.shutdown()
            thread.join()
        result = s.result
        if "error" in result:
            raise ValueError(result)
        result["mode"] = "Headless Chrome, software canvas, replay only"
        result["version"] = s.twin.twin.cal.version
        for v in result["views"].values():
            t = v.pop("samples")
            v.update(
                fps=round(1000 * (len(t) - 1) / (t[-1] - t[0]), 2),
                frame_ms=stats([b - a for a, b in zip(t, t[1:])]),
                draw_ms=stats(v.pop("durations")),
            )
        return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("session", "factory", "archive", "report"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    report = benchmark(a.session, a.factory, a.archive)
    with a.report.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    print(report)
