"""Serve a local HuBot simulation run or export its final state and camera checkpoints as a standalone page."""

import argparse
import base64
import json
import re
import time
from functools import partial
from html import escape
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

PAGE = Path(__file__).with_name("dashboard") / "index.html"


FEEDS = ("overhead", "operator", "left_wrist", "right_wrist")


def checkpoints(run):
    return sorted(int(p.stem) for p in (run / "history").glob("[0-9]*.json"))


def embedded_image(path):
    return "data:image/jpeg;base64," + base64.b64encode(path.read_bytes()).decode()


def table_zones(run):
    path = run / "table_zones.json"
    return json.loads(path.read_bytes()) if path.exists() else {}


def export(run, destination):
    history = run / "history"
    data = {
        "state": json.loads((run / "state.json").read_bytes()),
        "events": events(run),
        "zones": table_zones(run),
        "views": {
            name: embedded_image(run / f"{name}.jpg")
            for name in FEEDS
            if (run / f"{name}.jpg").is_file()
        },
        "history": {
            index: {
                "state": json.loads((history / f"{index}.json").read_bytes()),
                "image": embedded_image(history / f"{index}.jpg"),
            }
            for index in checkpoints(run)
        },
    }
    payload = json.dumps(data, separators=(",", ":")).replace("<", r"\u003c")
    destination.write_text(PAGE.read_text().replace("/*EXPORT*/null", payload))


def events(run):
    path = run / "events.jsonl"
    if not path.exists():
        return []
    return [
        json.loads(line)
        for line in path.read_bytes().splitlines(keepends=True)
        if line.endswith(b"\n")
    ]


class Handler(BaseHTTPRequestHandler):
    def __init__(self, *args, run, player_room=None, **kwargs):
        self.run = run
        self.player_room = player_room
        super().__init__(*args, **kwargs)

    def reply(self, mime, data):
        self.send_response(200)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        path = urlsplit(self.path).path
        try:
            if path == "/":
                page = PAGE.read_text()
                if self.player_room:
                    page = page.replace(
                        "<!--PLAYER_ROOM-->",
                        f'<a class="pill" href="{escape(self.player_room, quote=True)}">Join player table</a>',
                    )
                return self.reply("text/html; charset=utf-8", page.encode())
            if path == "/api/table-zones":
                return self.reply(
                    "application/json", json.dumps(table_zones(self.run)).encode()
                )
            if path == "/api/events":
                return self.reply(
                    "application/json", json.dumps(events(self.run)).encode()
                )
            if path == "/api/state":
                return self.reply(
                    "application/json", (self.run / "state.json").read_bytes()
                )
            if path == "/api/history":
                return self.reply(
                    "application/json",
                    json.dumps(checkpoints(self.run)).encode(),
                )
            if path in {f"/{name}.jpg" for name in FEEDS} or re.fullmatch(
                r"/history/\d+\.(json|jpg)", path
            ):
                mime = "image/jpeg" if path.endswith(".jpg") else "application/json"
                return self.reply(mime, (self.run / path[1:]).read_bytes())
            if path == "/api/events/stream":
                return self.stream(None)
            for name in FEEDS:
                if path == f"/video/{name}.mjpg":
                    return self.stream(name)
            self.send_error(404)
        except FileNotFoundError:
            self.send_error(404)
        except (BrokenPipeError, ConnectionResetError):
            return

    def stream(self, video):
        self.send_response(200)
        self.send_header(
            "Content-Type",
            "multipart/x-mixed-replace; boundary=frame"
            if video
            else "text/event-stream",
        )
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        last = 0
        while True:
            if video:
                path = self.run / f"{video}.jpg"
                stamp = path.stat().st_mtime_ns
                if stamp != last:
                    data = path.read_bytes()
                    self.wfile.write(
                        b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + data + b"\r\n"
                    )
                    last = stamp
            else:
                rows = events(self.run)
                for row in rows[last:]:
                    self.wfile.write(b"data: " + json.dumps(row).encode() + b"\n\n")
                last = len(rows)
            self.wfile.flush()
            if (
                json.loads((self.run / "state.json").read_bytes())["status"]
                != "running"
            ):
                return
            time.sleep(0.25)

    def reject(self):
        self.send_error(405)

    do_POST = do_PUT = do_PATCH = do_DELETE = reject


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--export", type=Path)
    parser.add_argument(
        "--player-room", help="Link to an active playable room from this local monitor"
    )
    args = parser.parse_args()
    if args.player_room and urlsplit(args.player_room).scheme not in ("http", "https"):
        parser.error("--player-room requires an HTTP address")
    if args.export:
        export(args.run, args.export)
        return
    with ThreadingHTTPServer(
        ("127.0.0.1", args.port),
        partial(Handler, run=args.run, player_room=args.player_room),
    ) as server:
        print(f"Dashboard http://127.0.0.1:{server.server_port}", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
