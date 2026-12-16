# Handoff: HuBot tile detection

This page is for whoever continues the vision work. It covers what works, where everything is, how to run it, and what to do next. The README explains the data generators, and `weights/README.md` describes the five released models.

## Goal

Detect every visible Taiwanese mahjong tile face in real time, with one box and one of 42 classes per tile, so the arms know what is on the table. Demos are on 12/7 and 12/21.

## Where things stand

| Part | State |
| --- | --- |
| Copy-paste data (`tools/make_synth.py`) | Works. Uses 3,000 train and 400 val images |
| Simulator data (`tools/make_sim.py`) | Works on Linux with EGL. Previews were checked and fixed twice. Uses 3,000 train and 300 val images |
| Real photos | Three sessions from the overhead camera: s001 (42 photos, 2,241 boxes), s002 (110 lab photos on 12/7, 1,881 boxes, 28 of them negatives) and s003 (99 photos on 12/14 at the new table with the grid paper, 2,535 boxes, 12 of them paper-only negatives). Not in git (see below) |
| Models | `weights/hubot_with_real3_1280.pt` is the default (run at imgsz 1280). `weights/hubot_with_real3.pt` is the fallback |
| Live test (`realtime.py`) | Works with a USB camera. Class-agnostic NMS is on by default. `s` to save frames is **not** added yet |
| RF-DETR (`train_rfdetr.py`), YOLO26 | Scripts or ideas only, never trained |
| Negatives, real test set | Done with s002 and s003: empty-table and grid-paper negatives in training, 23 held-out test frames in `data/images/test` |
| Labelling tools | `tools/labeler.html` (browser, edits `real/<set>/labels`), `tools/make_review.py` (draws labels for checking), `tools/add_real.py` (rebuilds `data/` and the review images) |

The six held-out real frames went from 17 missed tiles to 1 when going from `with_sim` to `with_real`. `with_real2` then roughly halved the wrong classes and extra boxes on every real set (for example 15 → 6 wrong classes on the 20 s002 val frames). Its remaining errors are an upside-down `3m` read as `2m`, a few honours and flowers, and the calibration marker read as `6s`. At the new table with the grid paper, `with_real2` put hundreds of boxes on the printed cells. `with_real3`, trained with s003, puts none there, makes fewer class errors and is not worse on s002. `with_real3_1280` is the same data trained at imgsz 1280, and halves the remaining test errors at 1280 (4 → 2 of 495 tiles). See `weights/README.md` for the numbers and their caveats.

**Open question.** In one evening live test, `with_real` felt slightly worse than `with_sim` had that afternoon. Three things changed together: the model, the NMS settings (agnostic, IoU 0.9 → 0.7) and the lighting. To tell them apart in `realtime.py`:

1. Press `a` to turn off agnostic NMS, and `]` to raise IoU back to 0.9.
2. Run `hubot_with_sim.pt` under the same light.

## Running it

Run everything from `projects/vision`.

```bash
# live test on a laptop (Windows works). Camera index, confidence, input size
python realtime.py weights/hubot_with_real3_1280.pt 1 0.6 1280
#   + / -  confidence     ] / [  NMS IoU     a  agnostic NMS on/off     i  960 <-> 1280     Esc  quit

# data generation (Linux GPU server)
python tools/make_synth.py --train 3000 --val 400
MUJOCO_GL=egl ../../.venv/bin/python tools/make_sim.py --preview 12          # look at data/sim_preview first
MUJOCO_GL=egl ../../.venv/bin/python tools/make_sim.py --train 3000 --val 300

# real photos: put them in real/<set>/{images,labels}/, then
python tools/add_real.py                    # 5 copies per train frame, every 7th frame (or real/<set>/val.txt) to val, real_test/ to test, redraws review_<set>/; safe to re-run

# fine-tune from the current best model
python train.py --base weights/hubot_with_real3_1280.pt --name <new_run> --imgsz 1280 --batch 8 --epochs 40
```

Training was done on the school GPU server (2× RTX 2080 Ti) inside `tmux`, so it survives SSH disconnects. Batch 16 at imgsz 960 fits. Use batch 8 at 1280. Results land in `runs/<name>/`. Copy back `weights/best.pt`, `results.csv`, `args.yaml` and the plots.

## Rules that must not change

- **Never mirror.** A mirrored tile is a different tile, or not a tile at all. `train.py` sets `fliplr=0` and `flipud=0`, and `train_rfdetr.py` passes `aug_config={}`. Keep this in any new training script.
- **Label the face only, as an axis-aligned box.** Label a face when at least half of it is visible and it is seen at less than about 65°. Never label tile backs. Upright hand tiles are labelled when their face is visible.
- **Class order** is `1m`–`9m`, `1p`–`9p`, `1s`–`9s`, `1z`–`7z` (東南西北白發中), `1f`–`8f` (春夏秋冬梅蘭菊竹). It is **not** Unicode block order: the dragons, flowers and suit order differ. Use `classes.json`.
- **File prefixes.** Generators and tools delete only their own prefix: `synth_`, `sim_` or `real_`. Name hand-labelled test images anything else.

## Real data

The 42 labelled photos (`day_roomlight_s001_k*.jpg` plus YOLO labels, about 8 MB) are kept outside git by the team. Ask for the `real/s001` folder. To relabel or add a session:

1. Draft labels with the current model (`model.predict(..., conf=0.1, agnostic_nms=True)`), then save them as YOLO `.txt`.
2. Fix them in Roboflow, CVAT or Label Studio, and export as YOLO.
3. Use the fact that the set has at most three copies of each tile. Any frame with four of one class has an error.
4. Put the session in `real/<set>/` and run `tools/add_real.py`.

## Next steps, in order

1. **Real test set.** Shoot 15–20 overhead photos from a different game and different lighting (evening, lights only). Label them and put them in `data/images/test` and `data/labels/test`. Do not train on them. `train.py` evaluates on this split automatically. Every model comparison should use it.
2. **Negatives.** Collect about 300–400 photos with **no tile face visible**, each with an empty `.txt`:
   - D435i: 150–200
   - each wrist camera: 75–100

   Include fluorescent lights, white rectangles (paper, phones), hands, the grippers, the clamps and the empty table. Name them `neg_*`, split 80/20 into train and val, then fine-tune. This targets the light-as-tile false positives.
3. **Weak classes.** Photograph `5s`, `6s`, `9s`, `6z`, `1z`, `4z` and `3m` in all four orientations, flat and upright, and label them.
4. **Save-frame key.** Add `s` to `realtime.py` to save the raw frame, for steps 1–3.
5. **Wrist cameras.** Tiles there are large and close up, which none of the data covers. They need their own labelled positives.
6. **Simulator.** Add more low-angle flat tiles, and relax the 65° face-angle rule for flat tiles only.
7. **Optional comparisons.** Run these only after a real test set exists:
   - `python train.py --base yolo26s.pt --name yolo26s --epochs 100`. YOLO26 is NMS-free, but it cannot reuse the Mahjong-YOLO weights.
   - RF-DETR Small at 896 px.

## Pitfalls already hit

- **Line endings.** Shell scripts copied from Windows carry CRLF line endings, which fails with `set: pipefail: invalid option`. Fix with `sed -i 's/\r$//' scripts/*.sh`.
- **Missing venv.** `python3.12-venv` may be missing on the server. A conda env with Python 3.12 works for `scripts/setup.sh` dependencies.
- **Grey simulator frames.** These mean the camera was inside the D435i housing or an arm. `make_sim.py` now retries the camera pose.
- **Edge-on faces.** These were labelled once. The face-angle threshold is now cos ≥ 0.42.
- **Missing model argument.** `realtime.py` without one raises `IndexError`. Always pass a `.pt` path.
