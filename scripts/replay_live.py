"""Play recorded camera frames as if they were live, through the real recorder, twin, turn flow, page and server.

For tests and for trying the page. No camera, no detector, no serial port and no arm: there is no web motion here. Frames
are saved again with the present time, with the boxes the detector found in the recording. The boxes of combined_1713
come from an OLDER checkpoint and are only labelled as the current one, so this tests the software, not the detector.

    PYTHONPATH=src:. python scripts/replay_live.py --port 8799 --out outputs/auto_turns/page1
Then type on stdin which part of the recording to show: empty (16 rack tiles, no discard), tile (a real 4p on DR08).
"""

import argparse
import sys
import threading
import time
from http.server import ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import cv2

from scripts.commission_table import ROOT
from scripts.physical_session import CHANNELS, Session, read_json
from scripts.session_scan import CHECKPOINT, save_result

RECORDED = ROOT / "outputs/integration/combined_1713"
GRID = ROOT / "outputs/integration/aruco_e04l6qyg/0.png"
FACTORY = ROOT / "outputs/integration/d435i_factory_20261214.json"
# Parts of the recording (index into its sorted detections): the 4p was lifted away near index 1330
PARTS = dict(tile=(900, 1000), empty=(1400, 1500))


class Feed:
    error, device = None, {}

    def __init__(self):
        self.now = None, 0.0

    def get(self):
        return self.now


def build(out, port=0, supervisor=True):
    from scripts.pickup_check import PickupCheck
    from scripts.play_table import CameraDebugHandler, GameServer
    from scripts.player_debug import saved_intrinsics
    from scripts.table_advisor import Advisor
    from scripts.table_twin import TwinEndpoint
    from scripts.twin_geometry import Calibration

    srv = GameServer.__new__(GameServer)
    ThreadingHTTPServer.__init__(srv, ("127.0.0.1", port), CameraDebugHandler)
    srv.room = "/r/"
    srv.intrinsics = saved_intrinsics()[:2]
    srv.pickup_check = PickupCheck(RECORDED / "pose.json", FACTORY)
    srv.debug_path = Path(out)
    srv.recording = Session(out, RECORDED / "pose.json", device_map={}, keep_s=90)
    srv.recording.bind_calibration(Calibration(srv.pickup_check, FACTORY))
    srv.feeds = {}
    srv.hub = SimpleNamespace(latest=None, recorded=True, perception_status=None, first_row=None)
    srv.live_yolo = SimpleNamespace(server=srv.hub, read=lambda: dict(error="Recorded frames, no live preview"))
    if supervisor:
        from scripts.execution_supervisor import Supervisor

        srv.supervisor = Supervisor(Path(out) / "supervisor.jsonl")
    srv.advisor = Advisor(srv.debug_path, True, "slide", empty_grid=GRID, registration=FACTORY, auto_turns=True)
    srv.twin = TwinEndpoint(srv, FACTORY)
    srv.twin.start_observer()
    return srv


class Player:
    """Feeds one recorded part in a loop until another part is chosen."""

    def __init__(self, srv, hz=5):
        self.srv, self.dt = srv, 1 / hz
        self.keys = sorted((p.stem for p in (RECORDED / "detections").glob("*.json")), key=int)
        self.feeds = {k: Feed() for k in CHANNELS}
        self.part, self.i = "empty", 0
        self.stop = threading.Event()
        self.error = None

    def step(self):
        a, b = PARTS[self.part]
        key = self.keys[a + self.i % (b - a)]
        self.i += 1
        folder = RECORDED / "frames" / key
        images = {k: cv2.imread(str(folder / (k + ".png")), cv2.IMREAD_UNCHANGED) for k in CHANNELS}
        now = time.monotonic()
        for k, f in self.feeds.items():
            f.now = images[k], now
        before = self.srv.recording.accepted
        self.srv.recording.collect(self.feeds)
        if self.srv.recording.accepted == before:
            raise RuntimeError(str(self.srv.recording.status))
        meta = read_json(self.srv.debug_path / "latest.json")
        boxes = [{k: x[k] for k in ("box", "tile", "confidence")} for x in read_json(RECORDED / "detections" / (key + ".json"))["boxes"]]
        save_result(self.srv.debug_path, meta, images["rgb"], boxes, 30, CHECKPOINT)
        self.srv.hub.latest = dict(stamp=int(meta["bundle"]))

    def run(self):
        try:
            while not self.stop.is_set():
                t = time.monotonic()
                self.step()
                self.srv.recording.prune()
                self.stop.wait(max(0.0, self.dt - (time.monotonic() - t)))
        except Exception as exc:  # shown by the caller
            self.error = exc

    def start(self):
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()
        return self


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--port", type=int, default=8799)
    p.add_argument("--out", type=Path, required=True, help="New folder")
    args = p.parse_args()
    srv = build(args.out, args.port)
    player = Player(srv).start()
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    print(f"http://127.0.0.1:{srv.server_port}{srv.room}", flush=True)
    for line in sys.stdin:
        if line.strip() in PARTS:
            player.part, player.i = line.strip(), 0
            print("showing", line.strip(), flush=True)
        if player.error:
            raise player.error
    player.stop.set()
    srv.twin.close()


if __name__ == "__main__":
    main()
