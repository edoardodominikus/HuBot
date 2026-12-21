"""GPU side of the overhead perception, run inside jobs/live_yolo.sh next to YOLO.

Every PERIOD_S it takes the newest RGB frame the dashboard sent and runs
  1. MoGe-2 large (camera depth, its own scale; the dashboard scales and fuses it with the D435i, scripts/depth_fusion),
  2. SAM 3 with the text prompt "green rectangular tile" on a crop around each wall (outlines, information only).
It runs in its own thread, so YOLO keeps its rate, and each model is optional: if one fails to load the other one and
YOLO still run, and the error is reported to the dashboard. No motor, camera or serial access: frames come from the
dashboard socket.

Measured offline 2026-12-16 (calib_logs/moge_test): MoGe-2 about 112 ms and 3.1 GB, SAM 3 about 155 ms per crop.
"""

import atexit
import base64
import os
import sys
import threading
import time
import zlib

import cv2
import numpy as np

# Optional models, downloaded separately. A missing one is reported and the rest keeps running.
MODELS = os.environ.get("MAHJONG_MODELS", "models")
MOGE_PKG = f"{MODELS}/moge/pkg"
MOGE_WEIGHTS = f"{MODELS}/moge/moge-2-vitl-normal.pt"
SAM_WEIGHTS = f"{MODELS}/sam/sam3.pt"
SAM_PROMPT = "green rectangular tile"
SAM_SIZE = 1008          # the full frame is shrunk too much at 640: tiles were only about 15 px
SAM_CONF = 0.5           # tile tops scored 0.76 and up in the 16 Dec rehearsal, most side faces below 0.5
CROP_PAD_PX = 60
PERIOD_S = 2.0
# Table frame (mm): right wall W01..W12 at y = -185, left wall W29..W40 at y = +185, x from -53 to 189.
WALLS = {"right": -185.0, "left": 185.0}


def wall_crops(survey, shape=(720, 1280)):
    """{side: (x0, y0, x1, y1)} pixel box around each wall's slots (tile tops and the table at their foot)."""
    out = {}
    for side, y in WALLS.items():
        pts = [[x, y + dy, z] for x in (-53 - 15, 189 + 15) for dy in (-20, 20) for z in (0, 28)]
        uv = survey.project(pts)
        x0, y0 = np.maximum(uv.min(0) - CROP_PAD_PX, 0).astype(int)
        x1, y1 = np.minimum(uv.max(0) + CROP_PAD_PX, [shape[1], shape[0]]).astype(int)
        if x1 - x0 > 32 and y1 - y0 > 32:
            out[side] = (int(x0), int(y0), int(x1), int(y1))
    return out


def pack_depth(z):
    """float16 camera z map -> JSON-safe dict (zlib + base64)."""
    z = np.ascontiguousarray(np.asarray(z, np.float16))
    return dict(shape=list(z.shape), dtype="float16", data=base64.b64encode(zlib.compress(z.tobytes(), 1)).decode("ascii"))


def unpack_depth(d):
    a = np.frombuffer(zlib.decompress(base64.b64decode(d["data"])), np.dtype(d["dtype"]))
    return a.reshape(d["shape"]).astype(np.float32)


def outlines(masks, scores, box):
    """SAM masks of one crop -> [dict(score, poly=[[u, v], ...] in full frame pixels)]."""
    x0, y0, x1, y1 = box
    rows = []
    for m, s in zip(masks, scores):
        m = cv2.resize(m.astype(np.uint8), (x1 - x0, y1 - y0), interpolation=cv2.INTER_NEAREST)
        cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cs:
            continue
        c = max(cs, key=cv2.contourArea)
        if cv2.contourArea(c) < 40:
            continue
        c = cv2.approxPolyDP(c, 1.0, True).reshape(-1, 2) + [x0, y0]
        rows.append(dict(score=round(float(s), 3), poly=c.astype(int).tolist()))
    return rows


class Perception(threading.Thread):
    """offer() the newest frame from the YOLO loop, take() a finished result (once) to attach to the next row."""

    def __init__(self, survey, period=PERIOD_S):
        super().__init__(daemon=True, name="moge-sam")
        self.survey, self.period = survey, period
        self.fov_x = float(np.degrees(2 * np.arctan(640.0 / survey.K[0, 0])))
        self.crops = wall_crops(survey)
        self.lock = threading.Lock()
        self.frame = None
        self.result = None
        self.status = dict(moge="loading", sam="loading")
        self.moge = self.sam = None
        self.halt = threading.Event()
        atexit.register(self.close)   # a thread still inside CUDA at interpreter exit aborts the job (exit -6)

    def close(self):
        self.halt.set()
        if self.is_alive():
            self.join(timeout=30)

    def offer(self, stamp, frame):
        with self.lock:
            self.frame = (stamp, frame)

    def take(self):
        with self.lock:
            r, self.result = self.result, None
        return r

    def _load(self):
        import torch
        try:
            if MOGE_PKG not in sys.path:
                sys.path.insert(0, MOGE_PKG)
            from moge.model.v2 import MoGeModel
            self.moge = MoGeModel.from_pretrained(MOGE_WEIGHTS).cuda().eval()
            self.torch = torch
            self.status["moge"] = "ready"
        except Exception as exc:  # noqa: BLE001  YOLO keeps running without it
            self.status["moge"] = f"failed: {type(exc).__name__}: {exc}"
        try:
            from ultralytics.models.sam import SAM3SemanticPredictor
            self.sam = SAM3SemanticPredictor(overrides=dict(conf=SAM_CONF, task="segment", mode="predict",
                                                            model=SAM_WEIGHTS, half=True, save=False,
                                                            verbose=False, imgsz=SAM_SIZE))
            self.status["sam"] = "ready"
        except Exception as exc:  # noqa: BLE001
            self.status["sam"] = f"failed: {type(exc).__name__}: {exc}"
        print("Perception models:", self.status, flush=True)

    def _moge(self, frame):
        torch = self.torch
        x = torch.tensor(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), dtype=torch.float32, device="cuda")
        x = x.permute(2, 0, 1) / 255.0
        with torch.inference_mode():
            z = self.moge.infer(x, fov_x=self.fov_x, resolution_level=9)["depth"]
        return z.float().cpu().numpy()

    def _sam(self, frame):
        rows = []
        for side, box in self.crops.items():
            x0, y0, x1, y1 = box
            self.sam.set_image(np.ascontiguousarray(frame[y0:y1, x0:x1]))
            res = self.sam(text=[SAM_PROMPT])[0]
            if res.masks is None:
                continue
            masks = res.masks.data.cpu().numpy() > 0.5
            scores = (res.boxes.conf.cpu().numpy() if res.boxes is not None and len(res.boxes)
                      else np.ones(len(masks)))
            rows += [dict(side=side, **r) for r in outlines(masks, scores, box)]
        return rows

    def once(self, stamp, frame):
        out = dict(stamp=stamp, status=dict(self.status), crops=self.crops)
        if self.moge is not None:
            t = time.monotonic()
            try:
                out["moge"] = pack_depth(self._moge(frame))
            except Exception as exc:  # noqa: BLE001
                out["moge_error"] = f"{type(exc).__name__}: {exc}"
            out["moge_ms"] = round(1000 * (time.monotonic() - t))
        if self.sam is not None:
            t = time.monotonic()
            try:
                out["tiles"] = self._sam(frame)
            except Exception as exc:  # noqa: BLE001
                out["sam_error"] = f"{type(exc).__name__}: {exc}"
            out["sam_ms"] = round(1000 * (time.monotonic() - t))
        return out

    def run(self):
        self._load()
        last_stamp, last_t = 0, 0.0
        while not self.halt.wait(0.05):
            with self.lock:
                item = self.frame
            if item is None or item[0] == last_stamp or time.monotonic() - last_t < self.period:
                continue
            last_stamp, last_t = item[0], time.monotonic()
            result = self.once(*item)
            with self.lock:
                self.result = result
