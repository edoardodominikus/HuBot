"""Draw the current labels of a real-photo set onto its photos, for checking by eye.

    python tools/make_review.py            # set s003 -> review_s003/
    python tools/make_review.py s002       # any other set

Reads real/<set> and real_test/<set> (images + labels) and writes, each run from scratch:
  review_<set>/frames/kNNN_<split>.jpg   every photo at 1.5x with its boxes and class names
  review_<set>/classes/NN_<cls>.jpg      every box of one class side by side (a wrong one stands out)
Run it again after changing labels (for example with tools/labeler.html); the images do not update by themselves.
"""
import collections, glob, os, shutil, sys
import cv2, numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SET = sys.argv[1] if len(sys.argv) > 1 else 's003'
CL = [f'{i}{s}' for s in 'mps' for i in range(1, 10)] + [f'{i}z' for i in range(1, 8)] + [f'{i}f' for i in range(1, 9)]
OUT = os.path.join(ROOT, f'review_{SET}')
shutil.rmtree(OUT, ignore_errors=True)
os.makedirs(os.path.join(OUT, 'frames')); os.makedirs(os.path.join(OUT, 'classes'))

vf = os.path.join(ROOT, 'real', SET, 'val.txt')
val = {l.strip() for l in open(vf) if l.strip()} if os.path.exists(vf) else set()
items, n_frames = [], 0
for sub, tag in (('real', 'train'), ('real_test', 'test')):
    for lab in sorted(glob.glob(os.path.join(ROOT, sub, SET, 'labels', '*.txt'))):
        stem = os.path.basename(lab)[:-4]
        im = cv2.imread(os.path.join(ROOT, sub, SET, 'images', stem + '.jpg'))
        if im is None: continue
        split = 'val' if stem in val else tag
        H, W = im.shape[:2]; s = 1.5
        vis = cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC); n = 0
        for line in open(lab):
            p = line.split()
            if len(p) < 5: continue
            c = CL[int(p[0])]; x, y, w, h = float(p[1]) * W, float(p[2]) * H, float(p[3]) * W, float(p[4]) * H
            x1, y1, x2, y2 = int(x - w / 2), int(y - h / 2), int(x + w / 2), int(y + h / 2); n += 1
            cv2.rectangle(vis, (int(x1 * s), int(y1 * s)), (int(x2 * s), int(y2 * s)), (0, 200, 0), 1)
            cv2.putText(vis, c, (int(x1 * s) + 2, int(y1 * s) - 3), 0, 0.5, (0, 0, 255), 1, cv2.LINE_AA)
            crop = im[max(0, y1 - 4):y2 + 4, max(0, x1 - 4):x2 + 4]
            if crop.size: items.append((c, stem, cv2.resize(crop, (80, 80))))
        k = stem.rsplit('_k', 1)[-1]
        cv2.putText(vis, f'k{k}  {split}  {n} boxes', (15, 40), 0, 1.2, (255, 0, 255), 2)
        cv2.imwrite(os.path.join(OUT, 'frames', f'k{k}_{split}.jpg'), vis); n_frames += 1

by = collections.defaultdict(list)
for c, stem, cr in sorted(items, key=lambda t: t[1]):
    cv2.putText(cr, 'k' + stem.rsplit('_k', 1)[-1].lstrip('0'), (1, 11), 0, 0.36, (0, 0, 255), 1); by[c].append(cr)
for c, v in by.items():
    rows = [v[i:i + 20] for i in range(0, len(v), 20)]
    rows = [r + [np.zeros_like(v[0])] * (20 - len(r)) for r in rows]
    cv2.imwrite(os.path.join(OUT, 'classes', f'{CL.index(c):02d}_{c}.jpg'), np.vstack([np.hstack(r) for r in rows]))
print(f'{n_frames} photos, {len(items)} boxes -> {OUT}')
