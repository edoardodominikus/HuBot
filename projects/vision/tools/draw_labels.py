"""Draw YOLO labels on images to check them: python draw_labels.py data/images/train out.jpg [n]"""
import sys, os, glob, cv2, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_synth import CLASSES
imgs = sorted(glob.glob(os.path.join(sys.argv[1], '*.jpg')))[: int(sys.argv[3]) if len(sys.argv) > 3 else 4]
tiles = []
for p in imgs:
    im = cv2.imread(p); h, w = im.shape[:2]
    lp = p.replace(os.sep + 'images' + os.sep, os.sep + 'labels' + os.sep).replace('/images/', '/labels/')[:-4] + '.txt'
    for line in open(lp):
        c, x, y, bw, bh = line.split(); c = int(c)
        x0, y0 = int((float(x) - float(bw) / 2) * w), int((float(y) - float(bh) / 2) * h)
        x1, y1 = int((float(x) + float(bw) / 2) * w), int((float(y) + float(bh) / 2) * h)
        cv2.rectangle(im, (x0, y0), (x1, y1), (0, 0, 255), 2)
        cv2.putText(im, CLASSES[c], (x0, max(12, y0 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    tiles.append(cv2.resize(im, (w // 2, h // 2)))
while len(tiles) % 2: tiles.append(np.zeros_like(tiles[0]))
cv2.imwrite(sys.argv[2], np.vstack([np.hstack(tiles[i:i + 2]) for i in range(0, len(tiles), 2)]))
