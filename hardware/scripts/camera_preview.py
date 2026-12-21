"""OpenCV capture with a local browser preview, no desktop OpenCV GUI required."""
import argparse
import json
import signal
import subprocess
import threading
import time
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", required=True, help="Explicit /dev/v4l/by-path/... capture device")
    p.add_argument("--width", type=int, required=True)
    p.add_argument("--height", type=int, required=True)
    p.add_argument("--fps", type=float, required=True)
    p.add_argument("--fourcc", default="MJPG")
    p.add_argument("--seconds", type=float, default=0, help="0 serves preview until Ctrl+C")
    p.add_argument("--http-port", type=int, default=8765)
    p.add_argument("--output", type=Path, default=Path(__file__).resolve().parents[1] / "camera")
    a = p.parse_args()
    if not a.device.startswith("/dev/") or min(a.width, a.height, a.fps) <= 0 or a.seconds < 0 or len(a.fourcc) != 4:
        p.error("Use a device path, positive dimensions/FPS, four character FOURCC and seconds >= 0")
    if not Path(a.device).exists():
        p.error("Camera device is not visible. Run with approved host device access.")
    use = subprocess.run(["fuser", str(Path(a.device).resolve())], capture_output=True, text=True)
    if use.returncode == 0 and use.stdout.strip():
        p.error(f"Camera is held by process(es) {use.stdout.strip()}. Release that camera before preview.")
    if use.returncode not in (0, 1) or "Cannot" in use.stderr:
        p.error("Could not inspect camera users. Check from the host before opening the camera.")
    import cv2
    cap = cv2.VideoCapture(a.device, cv2.CAP_V4L2)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open {a.device}")
    server = None
    a.output.mkdir(parents=True, exist_ok=True)
    report = {"status": "NOT TESTED", "timestamp_utc": datetime.now(timezone.utc).isoformat(), "device": a.device,
              "requested": {"width": a.width, "height": a.height, "fps": a.fps, "fourcc": a.fourcc},
              "frames": 0, "read_failures": 0, "estimated_missing_intervals": 0,
              "drop_count_limit": "OpenCV does not expose V4L2 sequence numbers. Missing intervals are timing estimates, not a verified driver dropped-frame count."}
    state = {"jpeg": None, "sequence": 0}
    lock = threading.Lock()
    stop = threading.Event()
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    def snapshot():
        with lock:
            jpg = state["jpeg"]
        if jpg is None:
            return None
        path = a.output / (datetime.now(timezone.utc).strftime("test_%Y%m%dT%H%M%S_%fZ.jpg"))
        path.write_bytes(jpg)
        return str(path)

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/":
                body = b'<!doctype html><title>SO101 camera</title><h1>SO101 camera</h1><img src="/stream"><form method="post" action="/capture"><button>Save test image</button></form><p><a href="/stats">Live statistics</a></p>'
                self.send_response(200); self.send_header("Content-Type", "text/html"); self.end_headers(); self.wfile.write(body)
            elif self.path == "/stats":
                with lock:
                    body = json.dumps(report, indent=2).encode()
                self.send_response(200); self.send_header("Content-Type", "application/json"); self.end_headers(); self.wfile.write(body)
            elif self.path == "/stream":
                self.send_response(200); self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame"); self.end_headers()
                seq = -1
                try:
                    while not stop.is_set():
                        with lock:
                            jpg, newseq = state["jpeg"], state["sequence"]
                        if jpg is not None and newseq != seq:
                            self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: " + str(len(jpg)).encode() + b"\r\n\r\n" + jpg + b"\r\n")
                            seq = newseq
                        stop.wait(0.01)
                except (BrokenPipeError, ConnectionResetError):
                    pass
            else:
                self.send_error(404)
        def do_POST(self):
            # Limit state-changing requests to the local preview origin.
            if self.path != "/capture" or self.headers.get("Host") not in (f"127.0.0.1:{a.http_port}", f"localhost:{a.http_port}"):
                self.send_error(403); return
            origin = self.headers.get("Origin")
            if origin and origin not in (f"http://127.0.0.1:{a.http_port}", f"http://localhost:{a.http_port}"):
                self.send_error(403); return
            saved = snapshot()
            self.send_response(200 if saved else 503); self.end_headers(); self.wfile.write(str(saved or "No frame yet").encode())
        def log_message(self, *_):
            pass

    try:
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*a.fourcc))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, a.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, a.height)
        cap.set(cv2.CAP_PROP_FPS, a.fps)
        report["reported"] = {"width": cap.get(cv2.CAP_PROP_FRAME_WIDTH), "height": cap.get(cv2.CAP_PROP_FRAME_HEIGHT), "fps": cap.get(cv2.CAP_PROP_FPS)}
        if not a.seconds:
            server = ThreadingHTTPServer(("127.0.0.1", a.http_port), Handler)
            server.daemon_threads = True
            thread = threading.Thread(target=server.serve_forever)
            thread.start()
            print(f"Preview: http://127.0.0.1:{a.http_port}  Ctrl+C stops it.", flush=True)
        start = time.monotonic()
        first = last = None
        consecutive_failures = 0
        while not stop.is_set() and (not a.seconds or time.monotonic() - start < a.seconds):
            ok, frame = cap.read()
            now = time.monotonic()
            # SIGINT can interrupt a blocking V4L2 read. This is a requested stop,
            # not evidence that a frame was lost while capture was running.
            if stop.is_set():
                report["stopped_by_operator"] = True
                break
            if not ok:
                report["read_failures"] += 1
                consecutive_failures += 1
                if consecutive_failures >= 5:
                    raise RuntimeError("Five consecutive camera reads failed")
                stop.wait(0.05)
                continue
            consecutive_failures = 0
            if last is not None:
                report["estimated_missing_intervals"] += max(0, round((now - last) * a.fps) - 1)
            first = now if first is None else first
            last = now
            report["frames"] += 1
            report["actual_frame_size"] = {"width": frame.shape[1], "height": frame.shape[0]}
            report["achieved_fps"] = (report["frames"] - 1) / (now - first) if now > first else 0
            ok, encoded = cv2.imencode(".jpg", frame)
            if not ok:
                raise RuntimeError("JPEG encoding failed")
            with lock:
                state["jpeg"] = encoded.tobytes()
                state["sequence"] += 1
            if report["frames"] % max(1, round(a.fps)) == 0:
                print(json.dumps(report), flush=True)
        if report["frames"]:
            report["test_image"] = snapshot()
            report["status"] = "PASS" if not report["read_failures"] else "FAIL"
        report["elapsed_seconds"] = time.monotonic() - start
    except Exception as e:
        report["status"] = "FAIL"
        report["error"] = str(e)
    finally:
        stop.set()
        cap.release()
        if server is not None:
            server.shutdown()
            thread.join(timeout=3)
            server.server_close()
        report["status_note"] = "Capture PASS does not certify mounting, wrist identity, requested format match, or zero dropped frames."
        path = a.output / (Path(a.device).resolve().name + "_report.json")
        text = json.dumps(report, indent=2) + "\n"
        path.write_text(text)
        archive = a.output / (Path(a.device).resolve().name + "_" + report["timestamp_utc"].replace(":", "").replace("+", "_") + "_report.json")
        archive.write_text(text)
        print(json.dumps(report, indent=2), flush=True)
    return 0 if report["status"] == "PASS" else 1

if __name__ == "__main__":
    raise SystemExit(main())
