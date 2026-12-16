#!/bin/bash
# Run the HuBot detector on saved image files (offline, inference only, no cameras, nothing moves).
#   tspgpu -L hubot-yolo-frames bash jobs/yolo_frames.sh OUT_DIR IMAGE [IMAGE ...]
# Writes OUT_DIR/detections.json and an annotated copy of each image. Model, conf and size via env:
#   YOLO_WEIGHTS (default projects/vision/weights/hubot_with_real3_1280.pt), YOLO_CONF (0.25), YOLO_IMGSZ (1280)
set -euo pipefail
cd "$(dirname "$0")/.."
export YOLO_CONFIG_DIR="${YOLO_CONFIG_DIR:-.cache/ultralytics}"
mkdir -p "$YOLO_CONFIG_DIR"
export OMP_NUM_THREADS=4
PYTHON="${MAHJONG_YOLO_PYTHON:-.venv-yolo/bin/python}"
exec "$PYTHON" - "$@" <<'EOF'
import json, os, sys
from pathlib import Path

import cv2
import torch
from ultralytics import YOLO

out, images = Path(sys.argv[1]), sys.argv[2:]
out.mkdir(parents=True, exist_ok=True)
weights = os.environ.get("YOLO_WEIGHTS", "projects/vision/weights/hubot_with_real3_1280.pt")
conf, imgsz = float(os.environ.get("YOLO_CONF", 0.25)), int(os.environ.get("YOLO_IMGSZ", 1280))
model = YOLO(weights)
gpu = torch.device("cuda:0")   # keeps the queue's CUDA_VISIBLE_DEVICES (see scripts/yolo_live.py)
log = []
for i, path in enumerate(images, 1):
    print(f"progress {i}/{len(images)}", flush=True)
    frame = cv2.imread(path)
    if frame is None:
        log.append(dict(image=path, error="unreadable"))
        continue
    r = model.predict(frame, imgsz=imgsz, conf=conf, iou=0.7, agnostic_nms=True, max_det=300, device=gpu, verbose=False)[0]
    tiles = [dict(tile=r.names[int(k)], confidence=round(c, 3), box=[round(v, 1) for v in b])
             for b, c, k in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist(), r.boxes.cls.tolist())]
    log.append(dict(image=path, weights=weights, conf=conf, imgsz=imgsz, tiles=tiles))
    shown = r.plot()
    cv2.imwrite(str(out / f"{i:03d}_{Path(path).parent.name}_{Path(path).stem}.jpg"), shown)
    print(f"  {path}: " + (" ".join(f"{t['tile']}:{t['confidence']:.2f}" for t in tiles) or "no tiles"), flush=True)
(out / "detections.json").write_text(json.dumps(log, indent=1))
print("saved", out, flush=True)
EOF
