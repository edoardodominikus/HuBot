# Released models

All five are YOLO11s detectors for the 42 tile faces. Class order and names are in `../classes.json`. Each file is about 19 MB.

| File | Use it for | Trained from | Training data |
| --- | --- | --- | --- |
| `hubot_with_real3_1280.pt` | **Default.** The overhead D435i view of the rig, including the table with the printed grid paper. Run it at imgsz 1280 only | `hubot_with_real3.pt` | The same data as `hubot_with_real3.pt`, trained again at imgsz 1280 (the photos' own width) instead of 960 |
| `hubot_with_real3.pt` | Previous default. Trained at 960 | `hubot_with_real2.pt` | Copy-paste, simulator and 205 labelled real photos from three sessions, including empty grid photos |
| `hubot_with_real2.pt` | Fallback and comparisons. Puts many boxes on the grid paper | `hubot_with_real.pt` | Copy-paste, simulator and 120 labelled real photos from two sessions, 23 of them empty-table negatives |
| `hubot_with_real.pt` | Older fallback | `hubot_with_sim.pt` | Copy-paste, simulator and 36 labelled real photos |
| `hubot_with_sim.pt` | Comparisons. Has not seen real photos | Mahjong-YOLO → `from_mahjong` | Copy-paste and simulator only |

```bash
python realtime.py weights/hubot_with_real3_1280.pt 0 0.6 1280      # camera index, confidence, input size
```

```python
from ultralytics import YOLO
model = YOLO('weights/hubot_with_real3_1280.pt')
r = model(frame, imgsz=1280, conf=0.4, iou=0.7, agnostic_nms=True)[0]
```

Use imgsz 1280. It makes clearly fewer class errors than 960 (see Results), and `hubot_with_real3_1280.pt` was trained at that size. On an RTX 3050 Ti laptop GPU, YOLO11s takes about 23 ms a frame at 1280 and 16 ms at 960.

## How they were made

The lineage is `assets/models/mahjong-yolo11s/yolo11s_best.pt`, then `from_mahjong`, then `with_sim`, then `with_real`, then `with_real2`, then `with_real3`, then `with_real3_1280`. At each step the previous `best.pt` is fine-tuned with `train.py`, with mirroring off.

| | `hubot_with_sim.pt` | `hubot_with_real.pt` | `hubot_with_real2.pt` | `hubot_with_real3.pt` | `hubot_with_real3_1280.pt` |
| --- | --- | --- | --- | --- | --- |
| Run name in `runs/` | `with_sim` | `with_real` | `with_real2` | `with_real3-2` | `with_real3_1280` |
| Epochs (best epoch) | 80 (65) | 60 (40) | 60, early stop at 57 (32) | 80, early stop at 76 (51) | 80, early stop at 74 (49) |
| Image size, batch | 960, 16 | 960, 16 | 960, 16 | 960, 16 | 1280, 8 |
| Train images | 3,000 copy-paste + 3,000 simulator | the same, plus 36 real frames × 5 copies | the same, plus 120 real frames × 5 copies (6,600) | the same, plus 205 real frames × 5 copies (7,025) | as `with_real3` |
| Val images | 400 copy-paste + 300 simulator | the same, plus 6 real frames | the same, plus 20 real frames (720) | the same, plus 23 real frames (723) | as `with_real3` |
| Test images | – | – | 12 real frames | 23 real frames (12 s002 + 11 s003) |

**Session s001.** 42 photos of one game (`day_roomlight_s001_k01`–`k42`), 1280 × 720, from the overhead camera in daylight with room lights on, holding 2,241 boxes. Labels were drafted by `with_sim`, then checked tile by tile. A rule that each tile type has at most three physical copies on the table was used to catch errors.

**Session s002.** 110 photos shot in the lab on 12/7 (`lab1207_s002_k001`–`k110`), 1280 × 720, with a wider overhead view in which the arms are visible. They hold 28 negatives (empty table, tile walls, face-down tiles), confusable tiles (`1z`/`2z`/`4z`/`6z`, `1m`–`3m`, `5s`/`6s`/`7s`/`9s`), all 8 flowers and every suit laid out in order. Labels were drafted by `with_real` and `with_sim` at two sizes, then each frame's known tile set was assigned to the boxes with a capacity per class, boxes off the table were dropped, and the result was checked by eye. 12 frames (k001, k010, k020, k028, k036, k046, k056, k066, k076, k086, k094, k106) are held out as the test set. The other 98 go through `tools/add_real.py`.

**Session s003.** 100 photos shot on 12/14 (`lab1214_s003_k001`–`k100`), 1280 × 720, after the table moved to a new spot with warmer, dimmer light and a printed grid paper on it. `with_real2` put 15–50 boxes a frame on the paper's printed cells. The set holds 12 photos of the paper alone (k004–k015, negatives), every suit, honour and flower laid out, and the confusable `1m`–`3m`. This set has only three `8s` and three `3s`. k020 was dropped (a hand covers the tiles). Labels were made as follows: an empty-paper photo was warped onto each frame through the paper's homography (SIFT + RANSAC, three references, minimum difference), so a printed cell matches and a tile does not. The detector boxes that changed against the empty paper were assigned to each frame's known tile set, every box was re-read on an enlarged crop, and the disagreements were checked by eye against rotated reference tiles. The remaining errors were then fixed by hand with `tools/labeler.html`. k001–k003 are val (listed in `real/s003/val.txt`). k009, k022, k030, k040, k046, k055, k064, k070, k080, k090 and k097 are the test set, in `real_test/s003/`.

`tools/add_real.py` copies each training frame five times and puts every seventh frame in val, or the frames listed in a set's `val.txt`. It also copies `real_test/<set>/` into `data/images/test` and redraws `review_<set>/` (see `tools/make_review.py`). `tools/labeler.html` is a browser labelling tool (Edge or Chrome, no install) that reads and writes `real/<set>/labels` directly.

## Results

**Generated validation set.** This set is mostly copy-paste and simulator images. The numbers are optimistic, and the rows use different val sets. The values below are the saved checkpoint metrics rounded to three decimal places.

| Model | P | R | mAP50 | mAP50-95 |
| --- | --- | --- | --- | --- |
| `with_sim` | 0.970 | 0.940 | 0.983 | 0.850 |
| `with_real` | 0.975 | 0.952 | 0.987 | 0.866 |
| `with_real2` | 0.979 | 0.956 | 0.988 | 0.875 |
| `with_real3` | 0.982 | 0.961 | 0.990 | 0.881 |
| `with_real3_1280` | 0.987 | 0.977 | 0.994 | 0.896 |

**Real frames that no model trained on.** conf 0.4, class-agnostic NMS at IoU 0.6, imgsz 960. A prediction matches a label at IoU 0.5 or more. Each cell is correct / wrong class / missed / extra boxes.

| Frames | Tiles | `with_real` | `with_real2` |
| --- | --- | --- | --- |
| s001 val (6 frames) | 356 | 350 / 5 / 1 / 2 | 354 / 1 / 1 / 3 |
| s002 val (20 frames, 2 of them empty) | 246 | 229 / 15 / 2 / 1 | 240 / 6 / 0 / 0 |
| s002 test (12 frames, 3 of them empty) | 206 | 194 / 8 / 4 / 1 | 200 / 5 / 1 / 1 |

At conf 0.25 and imgsz 1280, `with_real2` has 1 wrong class and 2 extra boxes on the test frames, against 3 and 8 for `with_real`. Neither model put a box on an empty-table frame.

The labels of all these frames were drafted by the older models, which should favour `with_real`. The frames also come from only two sessions. Read this as a sanity check, not as real-camera accuracy in a new room.

**`with_real3` against `with_real2` on the held-out test frames.** conf 0.5, class-agnostic NMS at IoU 0.6. Each cell is correct / wrong class / missed / extra boxes.

| Frames | Tiles | `with_real2` 960 | `with_real2` 1280 | `with_real3` 960 | `with_real3` 1280 |
| --- | --- | --- | --- | --- | --- |
| s003 test (11 frames, new table with grid paper) | 288 | 274 / 11 / 3 / 379 | 276 / 3 / 9 / 261 | 284 / 4 / 0 / 0 | 285 / 1 / 2 / 0 |
| s002 test (12 frames) | 206 | 200 / 5 / 1 / 1 | 205 / 1 / 0 / 1 | 202 / 4 / 0 / 1 | 206 / 0 / 0 / 1 |

Almost all of the extra boxes of `with_real2` on s003 sit on the grid paper's printed cells. `with_real3` puts none there, and does not get worse on s002. Only 11 s003 test frames exist, so check it live as well.

**`with_real3_1280` against `with_real3`.** The same test frames and settings, after a missing `1m` label in s002 k076 was added (207 tiles in s002). Each cell is correct / wrong class / missed / extra boxes.

| Frames | Tiles | `with_real3` 960 | `with_real3` 1280 | `with_real3_1280` 960 | `with_real3_1280` 1280 |
| --- | --- | --- | --- | --- | --- |
| s003 test | 288 | 284 / 4 / 0 / 0 | 285 / 1 / 2 / 0 | 287 / 0 / 1 / 0 | 287 / 1 / 0 / 0 |
| s002 test | 207 | 203 / 4 / 0 / 0 | 206 / 1 / 0 / 0 | 205 / 1 / 1 / 0 | 207 / 0 / 0 / 1 |

At 1280 the final model correctly classified 494 of 495 labelled tiles. It read one `3m` as `2m`, missed no tiles and produced one extra `3m` box near a `7m`. The previous model made two class errors and missed two tiles. The difference is small on these 23 photos.

The test above used confidence 0.5 and NMS IoU 0.6. The [dashboard detector](../../../scripts/live_yolo.py) runs at 1280 with confidence 0.25 and class agnostic NMS IoU 0.7. The [game flow](../../../scripts/turn_flow.py) applies a further confidence threshold of 0.5 when assigning detections to cells. The standalone examples above use their own settings.

## Known weaknesses

- **`1m`–`3m`.** A `2m` read as `1m` or a `3m` as `2m` still happens now and then, mostly when the top stroke is near the tile edge or hidden. `with_real3_1280` at 1280 makes this less often than `with_real3`.
- **Bamboo turned sideways.** `5s` and `9s` are sometimes read as `7s`, less often than with `with_real`.
- **Honours and flowers.** `2z` is sometimes read as `3z` or `6z`, `1z` as `4z`, and `8f` as `6f`.
- **The calibration marker.** The black-and-white marker board can be detected as `6s` (conf 0.5–0.7). Filter boxes outside the table, or train on frames of the marker with no tiles.
- **Duplicate boxes.** Two boxes with different classes can sit on one tile. Use `agnostic_nms=True` with `iou=0.7`, which `realtime.py` does by default.
- **Untested views.** No model has seen night lighting, the wrist cameras, or very close-up tiles.

## Licence

These are fine-tuned from Mahjong-YOLO (MIT, `../../../assets/models/mahjong-yolo11s/UPSTREAM_LICENSE`). They were trained with Ultralytics (AGPL-3.0).
