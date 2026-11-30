"""Real-time check with a webcam / RGB camera.

    python realtime.py runs/from_mahjong/weights/best.pt [camera_index] [conf] [imgsz]

Keys:  + / -  confidence threshold      ] / [  NMS IoU (higher keeps touching tiles apart)
       i      switch input size 960 <-> 1280            a  class-agnostic NMS on/off
       Esc    quit
Class-agnostic NMS (default on) keeps only the best box when two boxes of different classes cover one tile.
"""
import sys, time, cv2
from ultralytics import YOLO

model = YOLO(sys.argv[1])
cam = cv2.VideoCapture(int(sys.argv[2]) if len(sys.argv) > 2 else 0)
cam.set(cv2.CAP_PROP_FRAME_WIDTH, 1920); cam.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)   # ask for full resolution
conf = float(sys.argv[3]) if len(sys.argv) > 3 else 0.6
imgsz = int(sys.argv[4]) if len(sys.argv) > 4 else 1280
agnostic = True           # one box per tile even if two classes compete for it
iou = 0.7                 # with agnostic NMS, 0.7 kept every tile apart on real photos; 0.9 lets duplicates through

while True:
    ok, frame = cam.read()
    if not ok: break
    t = time.time()
    r = model(frame, imgsz=imgsz, conf=conf, iou=iou, agnostic_nms=agnostic, max_det=300, verbose=False)[0]
    out = r.plot(line_width=1, font_size=10)
    cv2.putText(out, f'{1 / (time.time() - t):.0f} FPS  conf {conf:.2f}  iou {iou:.2f}{" agn" if agnostic else ""}  size {imgsz}  tiles {len(r.boxes)}',
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    cv2.imshow('HuBot', out)
    k = cv2.waitKey(1) & 0xFF
    if k == 27: break
    if k in (ord('+'), ord('=')): conf = min(0.95, conf + 0.05)
    if k in (ord('-'), ord('_')): conf = max(0.05, conf - 0.05)
    if k == ord(']'): iou = min(0.95, iou + 0.05)
    if k == ord('['): iou = max(0.3, iou - 0.05)
    if k == ord('i'): imgsz = 960 if imgsz == 1280 else 1280
    if k == ord('a'): agnostic = not agnostic
