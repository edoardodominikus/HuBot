"""Fine-tune a YOLOv11 detector for Taiwanese mahjong (42 classes) on the school RTX 3080.

    pip install ultralytics
    python train.py                       # start from Mahjong-YOLO weights (recommended)
    python train.py --base yolo11s.pt     # comparison: COCO-pretrained weights (auto-downloaded)
    python train.py --imgsz 1280 --batch 8

The 37-class head of Mahjong-YOLO is replaced by a 42-class head automatically; all other layers are reused.
"""
import argparse, os
from ultralytics import YOLO

ROOT = os.path.dirname(os.path.abspath(__file__))
NAMES = [f'{i}{s}' for s in 'mps' for i in range(1, 10)] + [f'{i}z' for i in range(1, 8)] + [f'{i}f' for i in range(1, 9)]

ap = argparse.ArgumentParser()
REPO = os.path.dirname(os.path.dirname(ROOT))
ap.add_argument('--base', default=os.path.join(REPO, 'assets', 'models', 'mahjong-yolo11s', 'yolo11s_best.pt'))
ap.add_argument('--imgsz', type=int, default=960)
ap.add_argument('--epochs', type=int, default=100)
ap.add_argument('--batch', type=int, default=16)        # 3080 10 GB: 16 @ 960, ~8 @ 1280
ap.add_argument('--name', default=None)
a = ap.parse_args()

# dataset yaml with an absolute path, so it works wherever the folder is copied
yaml_path = os.path.join(ROOT, 'hubot.yaml')
with open(yaml_path, 'w', encoding='utf8') as f:
    f.write(f"path: {os.path.join(ROOT, 'data')}\ntrain: images/train\nval: images/val\n")
    if os.path.isdir(os.path.join(ROOT, 'data', 'images', 'test')): f.write('test: images/test\n')
    f.write(f'nc: {len(NAMES)}\nnames: {NAMES}\n')

model = YOLO(a.base)
model.train(
    data=yaml_path, imgsz=a.imgsz, epochs=a.epochs, batch=a.batch, device=0, workers=8,
    fliplr=0.0,              # never mirror: mirrored characters/layouts are wrong tiles
    flipud=0.0,
    degrees=10, translate=0.1, scale=0.5, perspective=0.0005,
    hsv_h=0.01, hsv_s=0.4, hsv_v=0.4,
    mosaic=1.0, close_mosaic=10,
    patience=25, cos_lr=True,
    project=os.path.join(ROOT, 'runs'),
    name=a.name or ('from_mahjong' if 'mahjong' in a.base.lower() else 'from_coco'),
)
metrics = model.val(data=yaml_path, split='test' if os.path.isdir(os.path.join(ROOT, 'data', 'images', 'test')) else 'val')
print('mAP50 =', metrics.box.map50, ' mAP50-95 =', metrics.box.map)
