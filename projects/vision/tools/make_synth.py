"""Synthetic YOLO *detection* data for Taiwanese mahjong, built from the 42 scanned tiles.

Each image mixes three scene types:
  * hand row  - 10-18 upright tiles side by side, seen from above at an angle (like HuBot's rack)
  * discards  - tiles lying face up in loose rows, any rotation (like the discard area)
  * scatter   - random tiles anywhere, plus face-down tile backs as distractors
Boxes are known exactly, so labels are automatic.

    python tools/make_synth.py --train 3000 --val 400        # tiles_raw/ -> data/ by default
"""
import argparse, glob, os, zlib
from multiprocessing import Pool
import cv2, numpy as np

CLASSES = [f'{i}{s}' for s in 'mps' for i in range(1, 10)] + [f'{i}z' for i in range(1, 8)] + [f'{i}f' for i in range(1, 9)]
W, H = 1280, 960
TILES = {}

# ---------------------------------------------------------------- background
def background(rng):
    kind = rng.integers(5)
    if kind == 0:   base = (95, 120, 40)  + rng.normal(0, 20, 3)          # green / teal felt (BGR)
    elif kind == 1: base = (130, 90, 40)  + rng.normal(0, 20, 3)          # blue felt
    elif kind == 2: base = (60, 100, 150) + rng.normal(0, 25, 3)          # wood
    elif kind == 3: base = np.full(3, rng.uniform(30, 90))                # dark table
    else:           base = np.full(3, rng.uniform(150, 220))              # light grey / white desk
    img = np.ones((H, W, 3), np.float32) * base
    low = cv2.resize(rng.normal(0, 1, (6, 8)).astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC)
    img += low[..., None] * rng.uniform(5, 20)                            # large-scale unevenness
    if kind == 2:                                                         # wood grain
        y = np.arange(H, dtype=np.float32)[:, None]
        grain = np.sin(y / rng.uniform(4, 12) + 3 * cv2.resize(rng.normal(0, 1, (4, 40)).astype(np.float32), (W, H)))
        img += grain[..., None] * rng.uniform(6, 16)
    img += rng.normal(0, rng.uniform(2, 7), (H, W, 1))                    # fabric texture
    for _ in range(rng.integers(0, 4)):                                   # table edges / rack bars / stray objects
        c = tuple(float(v) for v in rng.uniform(0, 255, 3))
        p1 = (int(rng.integers(-200, W)), int(rng.integers(-200, H)))
        p2 = (p1[0] + int(rng.integers(50, 900)), p1[1] + int(rng.integers(20, 400)))
        cv2.rectangle(img, p1, p2, c, -1)
    return np.clip(img, 0, 255)

def tile_back(rng, w, h):
    """Face-down tile (distractor): coloured back with a thin white layer."""
    col = [(40, 160, 220), (60, 140, 40), (160, 90, 30), (200, 200, 200)][int(rng.integers(4))]
    t = np.zeros((h, w, 3), np.float32); t[:] = col
    t[:, : max(2, w // 5)] = (235, 235, 235)
    return t

# ---------------------------------------------------------------- compositing helpers
def paste(canvas, src, M, shadow=True, rng=None):
    """Warp src (float BGR) by homography M onto canvas; returns the visible mask (uint8)."""
    h, w = src.shape[:2]
    mask = cv2.warpPerspective(np.full((h, w), 255, np.uint8), M, (W, H))
    if mask.max() == 0: return mask
    warped = cv2.warpPerspective(src, M, (W, H), flags=cv2.INTER_LINEAR)
    if shadow:
        dx, dy = rng.integers(2, 9, 2)
        sh = np.roll(cv2.GaussianBlur(mask, (15, 15), 0), (int(dy), int(dx)), (0, 1)).astype(np.float32) / 255
        canvas *= (1 - 0.45 * sh)[..., None]
    m = cv2.GaussianBlur(mask, (3, 3), 0).astype(np.float32)[..., None] / 255
    canvas[:] = warped * m + canvas * (1 - m)
    return mask

def box_from_pts(pts):
    x0, y0 = pts.min(0); x1, y1 = pts.max(0)
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
    return (x0, y0, x1, y1) if x1 - x0 > 6 and y1 - y0 > 6 else None

def homography(src_w, src_h, dst):
    return cv2.getPerspectiveTransform(np.float32([[0, 0], [src_w, 0], [src_w, src_h], [0, src_h]]), np.float32(dst))

def pick_classes(rng, n, counts):
    """Draw tiles with at most 4 copies of each type per image (as in a real set)."""
    out = []
    while len(out) < n:
        c = int(rng.integers(len(CLASSES)))
        if counts[c] < 4: counts[c] += 1; out.append(c)
    return out

def free(occ, poly):
    x0, y0 = np.maximum(np.floor(poly.min(0)).astype(int), 0); x1, y1 = np.ceil(poly.max(0)).astype(int) + 1
    x1, y1 = min(x1, W), min(y1, H)
    if x1 <= x0 or y1 <= y0: return False
    m = np.zeros((y1 - y0, x1 - x0), np.uint8); cv2.fillConvexPoly(m, (poly - [x0, y0]).astype(np.int32), 1)
    o = occ[y0:y1, x0:x1]
    if (m & o).sum() > 0.03 * m.sum(): return False
    o |= m; return True

# ---------------------------------------------------------------- scene types
def hand_row(rng, canvas, labels, counts, occ):
    th = int(rng.uniform(45, 130))                 # face height in the final image (px, before perspective)
    tw = int(th * 0.73); body = int(th * rng.uniform(0.15, 0.35)); gap = int(rng.integers(0, 4))
    n = int(min(rng.integers(8, 19), (W - 40) // (tw + gap)))      # keep tiles at their size: fit the row
    back = np.array([(40, 160, 220), (60, 140, 40), (160, 90, 30), (230, 230, 230)][int(rng.integers(4))], np.float32)
    rw, rh = n * (tw + gap), th + body
    plane = np.zeros((rh, rw, 3), np.float32); faces = []
    for i, c in enumerate(pick_classes(rng, n, counts)):
        x = i * (tw + gap)
        plane[:th, x:x + tw] = cv2.resize(TILES[c], (tw, th), interpolation=cv2.INTER_AREA)
        plane[th:, x:x + tw] = back * rng.uniform(0.85, 1.0)           # tile thickness / back below the face
        plane[th:th + 3, x:x + tw] = 235
        faces.append((c, np.float32([[x, 0], [x + tw, 0], [x + tw, th], [x, th]])))
    # where the row lands in the image, viewed at an angle (top edge narrower)
    scale = rng.uniform(0.7, 1.0) * min(1.0, (W - 40) / rw)
    fw, fh = rw * scale, rh * scale * rng.uniform(0.75, 1.0)
    cx, cy = rng.uniform(fw / 2 + 10, max(fw / 2 + 11, W - fw / 2 - 10)), rng.uniform(fh / 2 + 10, H - fh / 2 - 10)
    k = rng.uniform(0, 0.12) * fw
    dst = np.float32([[-fw / 2 + k, -fh / 2], [fw / 2 - k, -fh / 2], [fw / 2, fh / 2], [-fw / 2, fh / 2]])
    a = np.deg2rad(rng.uniform(-10, 10)); R = np.float32([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    dst = dst @ R.T + [cx, cy]
    if not free(occ, dst): return
    M = homography(rw, rh, dst)
    paste(canvas, plane, M, rng=rng)
    for c, q in faces:
        b = box_from_pts(cv2.perspectiveTransform(q[None], M)[0])
        if b: labels.append((c, b))

def loose_tiles(rng, canvas, labels, counts, occ, n, any_rotation, distractors):
    th0 = rng.uniform(45, 140)
    for c in pick_classes(rng, n, counts):
        th = th0 * rng.uniform(0.85, 1.15); tw = th * 0.73
        is_back = distractors and rng.random() < 0.15
        src = tile_back(rng, 60, 82) if is_back else TILES[c]
        h, w = src.shape[:2]
        ang = rng.uniform(0, 360) if any_rotation else rng.choice([0, 90, 180, 270]) + rng.uniform(-12, 12)
        a = np.deg2rad(ang); R = np.float32([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        q = np.float32([[-tw / 2, -th / 2], [tw / 2, -th / 2], [tw / 2, th / 2], [-tw / 2, th / 2]])
        q += rng.uniform(-0.05, 0.05, (4, 2)) * [tw, th]                  # mild perspective
        for _ in range(15):
            ctr = rng.uniform([th, th], [W - th, H - th])
            dst = q @ R.T + ctr
            if free(occ, dst): break
        else:
            continue
        M = homography(w, h, dst)
        paste(canvas, src, M, rng=rng)
        if not is_back:
            b = box_from_pts(dst)
            if b: labels.append((c, b))

# ---------------------------------------------------------------- photometric
def photometric(rng, img):
    f = img * rng.uniform(0.6, 1.25) + rng.uniform(-30, 25)
    f *= rng.uniform(0.94, 1.06, 3)
    if rng.random() < 0.5:
        g = cv2.resize(rng.uniform(0.65, 1.15, (2, 2)).astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)
        f *= g[..., None]
    if rng.random() < 0.3:
        yy, xx = np.mgrid[:H, :W].astype(np.float32)
        cy, cx, r = rng.uniform(0, H), rng.uniform(0, W), rng.uniform(60, 250)
        f += (np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * r * r)) * rng.uniform(30, 90))[..., None]
    f = np.clip(f, 0, 255).astype(np.uint8)
    if rng.random() < 0.4: f = cv2.GaussianBlur(f, (3, 3) if rng.random() < 0.6 else (5, 5), 0)
    if rng.random() < 0.15:
        k = int(rng.integers(3, 9)); ker = np.zeros((k, k), np.float32); ker[k // 2] = 1 / k
        ker = cv2.warpAffine(ker, cv2.getRotationMatrix2D((k / 2, k / 2), rng.uniform(0, 180), 1), (k, k))
        f = cv2.filter2D(f, -1, ker / max(ker.sum(), 1e-6))
    if rng.random() < 0.3:
        d = rng.uniform(0.4, 0.75); f = cv2.resize(cv2.resize(f, None, fx=d, fy=d, interpolation=cv2.INTER_AREA), (W, H))
    f = np.clip(f.astype(np.float32) + rng.normal(0, rng.uniform(0, 7), f.shape), 0, 255).astype(np.uint8)
    return f, int(rng.integers(60, 95))

# ---------------------------------------------------------------- one image
def make(args):
    split, idx, out = args
    rng = np.random.default_rng([zlib.crc32(split.encode()), idx])
    canvas = background(rng); labels = []; counts = [0] * len(CLASSES); occ = np.zeros((H, W), np.uint8)
    scene = rng.random()
    if scene < 0.45:                                 # rack view: 1-2 hand rows (+ some discards)
        for _ in range(int(rng.integers(1, 3))): hand_row(rng, canvas, labels, counts, occ)
        if rng.random() < 0.6: loose_tiles(rng, canvas, labels, counts, occ, int(rng.integers(3, 15)), False, True)
    elif scene < 0.8:                                # discard area
        loose_tiles(rng, canvas, labels, counts, occ, int(rng.integers(8, 30)), False, True)
    else:                                            # anything goes
        loose_tiles(rng, canvas, labels, counts, occ, int(rng.integers(5, 25)), True, True)
    img, q = photometric(rng, canvas)
    name = f'synth_{split}_{idx:05d}'
    cv2.imwrite(os.path.join(out, 'images', split, name + '.jpg'), img, [cv2.IMWRITE_JPEG_QUALITY, q])
    with open(os.path.join(out, 'labels', split, name + '.txt'), 'w') as fh:
        for c, (x0, y0, x1, y1) in labels:
            fh.write(f'{c} {(x0 + x1) / 2 / W:.6f} {(y0 + y1) / 2 / H:.6f} {(x1 - x0) / W:.6f} {(y1 - y0) / H:.6f}\n')
    return len(labels)

def init(tiles_dir):
    for i, c in enumerate(CLASSES):
        TILES[i] = cv2.imread(os.path.join(tiles_dir, c + '.png')).astype(np.float32)

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ap.add_argument('--tiles', default=os.path.join(here, 'tiles_raw'))
    ap.add_argument('--out', default=os.path.join(here, 'data'))
    ap.add_argument('--train', type=int, default=3000)
    ap.add_argument('--val', type=int, default=400)
    ap.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 2) - 2))
    a = ap.parse_args()
    missing = [c for c in CLASSES if not os.path.exists(os.path.join(a.tiles, c + '.png'))]
    assert not missing, missing
    for s in ('train', 'val'):
        for d in ('images', 'labels'):
            os.makedirs(os.path.join(a.out, d, s), exist_ok=True)
            for f in glob.glob(os.path.join(a.out, d, s, 'synth_*')): os.remove(f)
    jobs = [('train', i, a.out) for i in range(a.train)] + [('val', i, a.out) for i in range(a.val)]
    with Pool(a.workers, initializer=init, initargs=(a.tiles,)) as p:
        n = p.map(make, jobs, chunksize=8)
    print(f'{len(jobs)} images, {sum(n)} boxes, {sum(n) / len(jobs):.1f} per image')
