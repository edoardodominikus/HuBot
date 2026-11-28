"""Comparison run: RF-DETR (DINOv2 backbone, Apache 2.0) on the same data as train.py.

    pip install rfdetr
    python train_rfdetr.py                         # RF-DETR Small at 896 px
    python train_rfdetr.py --size medium --res 896 --epochs 40

Notes
  * aug_config={} switches OFF RF-DETR's default 50% horizontal flip. Mirrored tiles are wrong tiles.
    (Our images are already photometrically augmented by make_synth.py / make_sim.py.)
  * Default resolution 512 is too small for tiles in a 1280 px frame (a tile would be ~14 px), so 896 is used.
    Resolution must be divisible by 32 for Small/Medium. Lower --res if the 3080 runs out of memory.
  * Result: runs/rfdetr_<size>/checkpoint_best_total.pth
"""
import argparse, os

ROOT = os.path.dirname(os.path.abspath(__file__))
NAMES = [f'{i}{s}' for s in 'mps' for i in range(1, 10)] + [f'{i}z' for i in range(1, 8)] + [f'{i}f' for i in range(1, 9)]

ap = argparse.ArgumentParser()
ap.add_argument('--size', choices=['nano', 'small', 'medium'], default='small')
ap.add_argument('--res', type=int, default=896)
ap.add_argument('--epochs', type=int, default=40)
ap.add_argument('--batch', default='auto')
a = ap.parse_args()
if a.res % 32:
    raise SystemExit('--res must be divisible by 32')

data = os.path.join(ROOT, 'data')
with open(os.path.join(data, 'data.yaml'), 'w', encoding='utf8') as f:   # RF-DETR wants data.yaml inside the dataset
    f.write('train: images/train\nval: images/val\n')
    if os.path.isdir(os.path.join(data, 'images', 'test')): f.write('test: images/test\n')
    f.write(f'nc: {len(NAMES)}\nnames: {NAMES}\n')

from rfdetr import RFDETRMedium, RFDETRNano, RFDETRSmall
model = {'nano': RFDETRNano, 'small': RFDETRSmall, 'medium': RFDETRMedium}[a.size](resolution=a.res)
model.train(
    dataset_dir=data, epochs=a.epochs,
    batch_size=a.batch if a.batch == 'auto' else int(a.batch),
    lr=1e-4, aug_config={},
    early_stopping=True, early_stopping_patience=8,
    output_dir=os.path.join(ROOT, 'runs', f'rfdetr_{a.size}'),
)
