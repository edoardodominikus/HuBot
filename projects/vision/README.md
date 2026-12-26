# HuBot tile detection

A real-time detector for all 42 Taiwanese mahjong tile faces. A YOLO11s model starts from the Mahjong-YOLO weights already in `assets/models/mahjong-yolo11s/` and is fine-tuned mostly on two kinds of generated data, then on a small set of labelled real photos. The generated data is made from scans of the team's own tiles, so it needs no hand labelling. Trained models are in `weights/` (see `weights/README.md`), and `HANDOFF.md` lists the current state and next steps.

1. **Copy-paste images** (`tools/make_synth.py`): scanned faces warped onto random backgrounds as hand rows, discard areas and scattered tiles, with tile-back distractors.
2. **Simulator images** (`tools/make_sim.py`): the LACK rig in MuJoCo, with both arms, clamps and the D435i, and the scans as tile faces. Layout, arm poses, colours, lights and camera are randomised for every frame. Labels come from the simulator.

Both label the tile **face** with an axis-aligned box. The simulator requires at least half the projected face to be visible, a viewing angle within about 65° of the face normal and at least 70% of the box inside the image. It also rejects very small boxes.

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
| `tools/add_real.py` | Copies labelled real photos from `real/<set>/` into `data/` as `real_*` (5 copies per train frame, every 7th frame or the frames in `real/<set>/val.txt` to val), copies `real_test/<set>/` to the test split, and redraws `review_<set>/` |
| `tools/labeler.html` | Browser labelling tool (Edge or Chrome, no install). Opens `real/<set>/`, and draws, moves, relabels and deletes boxes, saving straight into `labels/*.txt` |
| `tools/make_review.py` | Draws the current labels of a set onto its photos and makes one mosaic per class, in `review_<set>/` |
| `realtime.py` | Live camera test with keys to change the confidence threshold, NMS IoU, class-agnostic NMS and input size |
| `discard_watch.py` | Prototype. Reads the overhead camera, waits for the table to settle, and reports `discard` / `taken` / `meld` (chi, pong, kong, including a pong upgraded to a kong) / `back` events with the seat and the tile. The seat comes from the table quarter (using the marker frame), or from per-seat discard and meld zones given with `--zones` (the zone format of `claim_observation.py`, in pixels or table mm). Optional turn-order check that follows claims. Tested on three scripted MuJoCo games (29/29 events each, stills and video with arm occlusion) and, with zones, on the `mahjong_claims_round.mp4` demo of the `game-state-claims` branch (all 10 table events, plus a few extra events from the robot's own tile handling) |
| `weights/` | Released models `hubot_with_real3_1280.pt` (default), `hubot_with_real3.pt`, `hubot_with_real2.pt`, `hubot_with_real.pt` and `hubot_with_sim.pt`, with a model card |
| `HANDOFF.md` | State of the work, rules, and next steps |

`data/`, `runs/` and `real/` are not committed. Weights are only committed in `weights/` (see `.gitignore`).

## Usage

The copy-paste data and training run on any machine with a GPU and `pip install ultralytics`. The simulator data needs this repository's simulation environment on Linux (`bash scripts/setup.sh` at the repo root). Run everything from `projects/vision`.

```bash
python tools/make_synth.py --train 3000 --val 400
MUJOCO_GL=egl ../../.venv/bin/python tools/make_sim.py --preview 12      # check data/sim_preview first
MUJOCO_GL=egl ../../.venv/bin/python tools/make_sim.py --train 3000 --val 300
python train.py --name from_mahjong                                      # about 10 GB of GPU memory at batch 16, imgsz 960
python tools/add_real.py                                                 # optional: labelled real photos in real/<set>/
python realtime.py weights/hubot_with_real3_1280.pt 0 0.6 1280            # camera index, confidence, input size
```

The generators and `add_real.py` only delete their own prefix (`synth_`, `sim_` or `real_`), so either dataset can be regenerated without touching the other. To continue from an earlier model, pass `--base runs/<name>/weights/best.pt`.

## Status

These are results on generated validation images. They are optimistic and do not measure real-camera accuracy.

| Run | Data | Val mAP50 | Val mAP50-95 |
| --- | --- | --- | --- |
| `from_mahjong` | 3,400 copy-paste images | 0.995 | 0.877 |
| `with_sim` | the same, plus 3,300 simulator images, starting from `from_mahjong` | 0.983 | 0.850 |
| `with_real` | the same, plus 36 labelled real frames × 5 and 6 in val, starting from `with_sim` | 0.987 | 0.866 |
| `with_real2` | the same, plus 84 lab frames (s002) × 5 and 14 in val, starting from `with_real` | 0.988 | 0.875 |
| `with_real3` | the same, plus 85 frames at the new table with grid paper (s003) × 5 and 3 in val, starting from `with_real2` | 0.990 | 0.881 |
| `with_real3_1280` | the same data, trained at imgsz 1280 (batch 8) instead of 960, starting from `with_real3` | 0.994 | 0.896 |

The rows use different validation sets, so they cannot be compared directly. On six validation photos from s001 (356 tiles), `with_real` missed one tile and `with_sim` missed 17. Sideways `5s`/`6s`/`9s` read as `7s`, and `6z`/`1z` read as `4z`. In live tests fluorescent lights are sometimes detected as tiles. `with_real2` adds the s002 lab session with negatives and confusable tiles, and roughly halves the wrong classes and extra boxes on real frames. `with_real3` adds s003, taken at a new table with a printed grid paper. `with_real2` put hundreds of boxes on the grid paper's printed cells, and `with_real3` puts none there. The original evaluation used 23 test photos from s002 and s003. The complete test images and labels are absent from this release. The final detector classified 494 of 495 labelled tiles correctly, missed none and produced one extra box. See `weights/README.md` and `HANDOFF.md`.

## Licences

The Mahjong-YOLO starting weights are MIT (`assets/models/mahjong-yolo11s/UPSTREAM_LICENSE`). Ultralytics is AGPL-3.0. RF-DETR is Apache 2.0.
