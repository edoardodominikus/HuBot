# HuBot tile detection

A real-time detector for all 42 Taiwanese mahjong tile faces, trained only on generated images. A YOLO11s model starts from the Mahjong-YOLO weights already in `assets/models/mahjong-yolo11s/` and is fine-tuned on two kinds of data. Both are made from scans of the team's own tiles, so no hand labelling is needed:

1. **Copy-paste images** (`tools/make_synth.py`): scanned faces warped onto random backgrounds as hand rows, discard areas and scattered tiles, with tile-back distractors.
2. **Simulator images** (`tools/make_sim.py`): the LACK rig in MuJoCo, with both arms, clamps and the D435i, and the scans as tile faces. Layout, arm poses, colours, lights and camera are randomised for every frame. Labels come from the simulator.

Both label the tile **face** with an axis-aligned box. A face is labelled only when at least half of it is visible, it is seen at less than about 65°, and it is not cut by the image border.

## Classes

There are 42 classes, using the Mahjong-YOLO naming. `classes.json` maps each name to its Chinese name.

| Range | Tiles |
| --- | --- |
| `1m`–`9m` | characters (萬) |
| `1p`–`9p` | dots (筒) |
| `1s`–`9s` | bamboo (條) |
| `1z`–`7z` | East, South, West, North, White, Green, Red (東南西北白發中) |
| `1f`–`8f` | Spring, Summer, Autumn, Winter, Plum, Orchid, Chrysanthemum, Bamboo (春夏秋冬梅蘭菊竹) |

`tiles_raw/` holds the 42 scanned faces at 160 × 220 px.

## Files

| Path | What it does |
| --- | --- |
| `tools/make_synth.py` | Copy-paste dataset. Writes `data/{images,labels}/{train,val}/synth_*` |
| `tools/make_sim.py` | Simulator dataset. Writes `sim_*` files into the same folders. `--preview N` writes labelled previews to `data/sim_preview/` |
| `tools/draw_labels.py` | Draws YOLO labels on a few images to check them |
| `train.py` | Fine-tunes YOLO11s with Ultralytics. Mirroring is off, because a mirrored tile is a different tile |
| `train_rfdetr.py` | Comparison run with RF-DETR on the same data. Its default horizontal flip is turned off |
| `realtime.py` | Live camera test with keys to change the confidence threshold, NMS IoU and input size |

`data/`, `runs/` and weights are not committed (see `.gitignore`).

## Usage

The copy-paste data and training run on any machine with a GPU and `pip install ultralytics`. The simulator data needs this repository's simulation environment on Linux (`bash scripts/setup.sh` at the repo root). Run everything from `projects/vision`.

```bash
python tools/make_synth.py --train 3000 --val 400
MUJOCO_GL=egl ../../.venv/bin/python tools/make_sim.py --preview 12      # check data/sim_preview first
MUJOCO_GL=egl ../../.venv/bin/python tools/make_sim.py --train 3000 --val 300
python train.py --name from_mahjong                                      # about 10 GB of GPU memory at batch 16, imgsz 960
python realtime.py runs/from_mahjong/weights/best.pt 0 0.6 1280          # camera index, confidence, input size
```

The two generators only delete their own prefix (`synth_` or `sim_`), so either dataset can be regenerated without touching the other. To continue from an earlier model, pass `--base runs/<name>/weights/best.pt`.

## Status

These are results on generated validation images. They are optimistic and do not measure real-camera accuracy.

| Run | Data | Val mAP50 | Val mAP50-95 |
| --- | --- | --- | --- |
| `from_mahjong` | 3,400 copy-paste images | 0.995 | 0.877 |
| `with_sim` | the same, plus 3,300 simulator images, starting from `from_mahjong` | 0.983 | 0.850 |

The two rows use different validation sets, so they cannot be compared directly. The weakest classes are the flowers (`1f`–`8f`), some characters pairs (`4m`/`5m`, `6m`/`9m`) and `6z` against the flowers.

In live tests the first model still flagged some non-tile objects and merged adjacent identical tiles into one box. No real photographs have been labelled yet. The next step is 20–30 labelled real photos in `data/images/test` and `data/labels/test`. `train.py` evaluates on this split automatically when it exists.

## Licences

The Mahjong-YOLO starting weights are MIT (`assets/models/mahjong-yolo11s/UPSTREAM_LICENSE`). Ultralytics is AGPL-3.0. RF-DETR is Apache 2.0.
