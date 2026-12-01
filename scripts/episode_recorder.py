"""Raw dataset episodes for learning (VLA) from supervised stand-up runs.

One episode = one run folder's `episode/` directory:

    episode.json        what was recorded, outcome, the operator's success label, setup
    arm_state.json      written by the motor server (record_start/record_stop): every position read and
                        commanded goal of all six joints with its time.monotonic(); about 9 Hz in ordinary
                        moves, 50 Hz in continuous trajectories, plus gripper reads
    <camera>.mp4        every frame each camera delivered (no resampling), and
    <camera>_t.json     its capture time (time.monotonic(), the same clock as the server and events.json)

Nothing is resampled here: so101_workspace/scripts/build_lerobot_dataset.py turns episodes into a
LeRobot dataset at a chosen frame rate. Recording never commands the arm; a recorder failure is
reported and the run goes on (the arm's safety does not depend on it).
"""
import json
import threading
import time
from pathlib import Path

import cv2

TASK = "Stand the mahjong tile upright on the table."
POLL_S = 0.004


class _CameraWriter(threading.Thread):
    def __init__(self, name, feed, out):
        super().__init__(daemon=True)
        self.name, self.feed, self.out = name, feed, out
        self.times, self.shape, self.error = [], None, None
        self.writer = None
        self.stopping = threading.Event()

    def run(self):
        last = None
        try:
            while not self.stopping.is_set():
                f, t = self.feed.get()
                if f is None or t == last:
                    self.stopping.wait(POLL_S)
                    continue
                last = t
                if self.writer is None:
                    h, w = f.shape[:2]
                    self.shape = [h, w, 3]
                    fps = 15 if self.name == "overhead" else 30   # container rate only; the _t file is the truth
                    self.writer = cv2.VideoWriter(str(self.out / f"{self.name}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                                  fps, (w, h))
                    if not self.writer.isOpened():
                        raise RuntimeError("could not open the video writer")
                self.writer.write(f)
                self.times.append(round(t, 4))
        except Exception as exc:
            self.error = f"{type(exc).__name__}: {exc}"

    def finish(self):
        self.stopping.set()
        self.join(timeout=5)
        if self.writer is not None:
            self.writer.release()
        (self.out / f"{self.name}_t.json").write_text(json.dumps(self.times) + "\n")
        span = self.times[-1] - self.times[0] if len(self.times) > 1 else 0.0
        return {"file": f"{self.name}.mp4", "times": f"{self.name}_t.json", "frames": len(self.times),
                "shape": self.shape, "fps_measured": round((len(self.times) - 1) / span, 2) if span else None,
                "error": self.error}


class EpisodeRecorder:
    def __init__(self, run_dir, feeds, client, info=None, task=TASK, subdir="episode"):
        """feeds: {name: Feed}; client: the ArmClient (record_start is sent now).
        subdir: "episode" (one episode per run, cut later to the torque-on window), or e.g. "episodes/003_flip"
        when one run holds several (flip_tile.py --loop): then episode.json carries its own time window."""
        self.dir = (Path(run_dir) / subdir).resolve()
        self.dir.mkdir(parents=True, exist_ok=True)
        self.own_window = subdir != "episode"
        self.client, self.task = client, task
        self.meta = {"format": "mahjongbot-raw-episode-1", "task": task, "clock": "time.monotonic",
                     "started": round(time.monotonic(), 4), "stopped": None, "arm_state": None, "cameras": {},
                     "outcome": None, "success": None,
                     "events": str(Path(*[".."] * len(Path(subdir).parts)) / "events.json"), "info": info or {}}
        r = client.call("record_start", path=str(self.dir / "arm_state.json"))
        if not r.get("ok"):
            raise RuntimeError(f"motor server could not start recording: {r.get('error') or r}")
        self.cams = [_CameraWriter(n, f, self.dir) for n, f in feeds.items() if f is not None]
        for c in self.cams:
            c.start()
        self.done = False
        self._write()

    def _write(self):
        (self.dir / "episode.json").write_text(json.dumps(self.meta, indent=1) + "\n")

    def stop(self, outcome, recorded=None):
        """outcome: short text (e.g. 'completed', 'stopped: ...'). recorded: the server's reply to release or
        record_stop ({'rows', 'path'}); asked for here if not given."""
        if self.done:
            return self.meta
        self.done = True
        self.meta["stopped"] = round(time.monotonic(), 4)
        if self.own_window:
            self.meta["window"] = [self.meta["started"], self.meta["stopped"]]
        if recorded is None:
            try:
                recorded = self.client.call("record_stop").get("recorded")
            except Exception as exc:
                recorded = {"error": str(exc)}
        self.meta["arm_state"] = recorded
        for c in self.cams:
            self.meta["cameras"][c.name] = c.finish()
        self.meta["outcome"] = outcome
        self._write()
        return self.meta

    def label(self, success):
        self.meta["success"] = success
        self._write()
