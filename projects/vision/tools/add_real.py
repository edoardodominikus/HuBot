"""Add labelled real photos to data/ for fine-tuning.

    python tools/add_real.py                       # every set in real/, 5 copies each, every 7th frame -> val
    python tools/add_real.py --copies 5 --val-every 7

Input:  real/<set>/images/*.jpg  and  real/<set>/labels/*.txt   (YOLO format, same 42 classes)
Also redraws review_<set>/ (tools/make_review.py) unless --no-review.
Output: data/images/{train,val}/real_*.jpg  and  data/labels/{train,val}/real_*.txt

* Real photos are few (tens) next to thousands of synthetic ones, so each training frame is copied
  --copies times (YOLO's random augmentation makes every copy look a little different).
* Every --val-every-th frame goes to val (one copy, never in train) so best.pt is also chosen on real data.
  Frames of one session are very similar, so this val score is still optimistic: use a separately shot session as test.
* A set with a val.txt (one image stem a line) sends exactly those frames to val; other sets use --val-every.
* Old real_* files are deleted first, so it is safe to run again after fixing labels. synth_* and sim_* are untouched.
"""
import argparse, glob, os, shutil

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ap = argparse.ArgumentParser()
ap.add_argument('--src', default=os.path.join(ROOT, 'real'))
ap.add_argument('--data', default=os.path.join(ROOT, 'data'))
ap.add_argument('--copies', type=int, default=5)
ap.add_argument('--val-every', type=int, default=7, help='0 = no real frames in val')
ap.add_argument('--no-review', action='store_true', help='skip redrawing review_<set>/ (tools/make_review.py)')
a = ap.parse_args()

for split in ('train', 'val'):
    for kind in ('images', 'labels'):
        d = os.path.join(a.data, kind, split)
        os.makedirs(d, exist_ok=True)
        for f in glob.glob(os.path.join(d, 'real_*')):
            os.remove(f)

n_train = n_val = n_box = 0
for set_dir in sorted(glob.glob(os.path.join(a.src, '*', ''))):
    imgs = sorted(glob.glob(os.path.join(set_dir, 'images', '*.jpg')))
    vf = os.path.join(set_dir, 'val.txt')   # optional: this set's val frames, one stem a line
    fixed_val = {l.strip() for l in open(vf) if l.strip()} if os.path.exists(vf) else None
    for i, img in enumerate(imgs):
        stem = os.path.splitext(os.path.basename(img))[0]
        lab = os.path.join(set_dir, 'labels', stem + '.txt')
        if not os.path.exists(lab):
            print('no label, skipped:', img); continue
        n_box += sum(1 for l in open(lab) if l.strip())
        if (stem in fixed_val) if fixed_val is not None else (a.val_every and (i + 1) % a.val_every == 0):
            targets = [('val', f'real_{stem}')]; n_val += 1
        else:
            targets = [('train', f'real_{stem}_c{c}') for c in range(a.copies)]; n_train += 1
        for split, name in targets:
            shutil.copy(img, os.path.join(a.data, 'images', split, name + '.jpg'))
            shutil.copy(lab, os.path.join(a.data, 'labels', split, name + '.txt'))

print(f'real frames: {n_train} train (x{a.copies} = {n_train * a.copies} images), {n_val} val, {n_box} boxes')
for split in ('train', 'val'):
    files = os.listdir(os.path.join(a.data, 'images', split))
    by = {}
    for f in files: by[f.split('_')[0]] = by.get(f.split('_')[0], 0) + 1
    print(f'{split}: {by}')

# test frames: real_test/<set>/images|labels are copied as-is into data/{images,labels}/test (same file names),
# so label fixes made there reach train.py's final evaluation too
TEST_SRC = os.path.join(ROOT, 'real_test')
n_test = 0
for set_dir in sorted(glob.glob(os.path.join(TEST_SRC, '*', ''))):
    for img in sorted(glob.glob(os.path.join(set_dir, 'images', '*.jpg'))):
        stem = os.path.splitext(os.path.basename(img))[0]
        lab = os.path.join(set_dir, 'labels', stem + '.txt')
        if not os.path.exists(lab): continue
        os.makedirs(os.path.join(a.data, 'images', 'test'), exist_ok=True); os.makedirs(os.path.join(a.data, 'labels', 'test'), exist_ok=True)
        shutil.copy(img, os.path.join(a.data, 'images', 'test', stem + '.jpg'))
        shutil.copy(lab, os.path.join(a.data, 'labels', 'test', stem + '.txt'))
        n_test += 1
print(f'test: {n_test} frames copied from real_test')

# redraw the check images (review_<set>/) from the labels just copied, so they always match data/
if not a.no_review:
    import subprocess, sys
    for set_dir in sorted(glob.glob(os.path.join(a.src, '*', ''))):
        subprocess.run([sys.executable, os.path.join(ROOT, 'tools', 'make_review.py'), os.path.basename(os.path.normpath(set_dir))], check=False)
