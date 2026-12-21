"""Dry runs that still wait for the operator's answer ("was the tile centred?"), kept on disk (2026-12-16).

The question used to belong to the dashboard's current job. Starting anything else, or restarting the dashboard, lost
it and the arm stayed locked (left dry run 20261216-191442). Each arm keeps its newest unanswered dry run per kind."""

import json
import time
from pathlib import Path

import cv2
import numpy as np

KINDS = ("dry", "hu-dry", "flip")


class Reviews:
    def __init__(self, path):
        self.path = Path(path)
        try:
            self.items = json.loads(self.path.read_text())
        except (OSError, ValueError):
            self.items = {}

    def _save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.items, indent=1) + "\n")
        tmp.replace(self.path)

    def keep(self, arm, kind, survey, run, tile=None, offset_mm=None):
        self.items[f"{arm}|{kind}"] = dict(arm=arm, kind=kind, survey=survey, run=str(run), tile=tile,
                                           offset_mm=offset_mm, time=time.strftime("%Y-%m-%d %H:%M:%S"))
        self._save()

    def pending(self, survey):
        """Only this camera survey's: an answer about another one would not unlock anything."""
        return sorted((dict(v) for v in self.items.values() if v.get("survey") == survey), key=lambda v: v["time"])

    def find(self, run, survey):
        return next((v for v in self.pending(survey) if v["run"] == run), None)

    def drop(self, arm, kind):
        if self.items.pop(f"{arm}|{kind}", None) is not None:
            self._save()


def picture(run, model):
    """The last line-up frame of a dry run with the tile it found (green) and the jaw centre (magenta cross), or None.
    Everything comes from the run folder: the frame, the joint positions read with it and the measured tile."""
    run = Path(run)
    try:
        events = json.loads((run / "events.json").read_text())
    except (OSError, ValueError):
        return None
    frames = {e["frame"]["seq"]: e["frame"] for e in events if "frame" in e}
    align = next((e for e in reversed(events) if "align" in e and e.get("frame_seq") in frames), None)
    if align is None:
        return None
    f = frames[align["frame_seq"]]
    img = cv2.imread(str(run / Path(f["file"]).name))
    if img is None:
        return None
    start = next((e["web_start"] for e in events if "web_start" in e), {})
    top = {"upper": 0.028}.get((start.get("layout") or {}).get("layer"), 0.014)
    q = model.q(f["q_raw"])
    a = np.deg2rad(align["yaw_deg"])
    u, w = np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)])
    c = np.asarray(align["tile_mm"], float) / 1000
    box = [np.r_[c + i * 0.015 * u + j * 0.011 * w, top] for i, j in ((1, 1), (1, -1), (-1, -1), (-1, 1))]
    cv2.polylines(img, [model.project(q, box).round().astype(np.int32)], True, (0, 255, 0), 3, cv2.LINE_AA)
    tip = model.tip(q)
    p = model.project(q, [[tip[0], tip[1], top]])[0]
    cv2.drawMarker(img, (int(p[0]), int(p[1])), (255, 0, 255), cv2.MARKER_CROSS, 34, 3)
    return img
