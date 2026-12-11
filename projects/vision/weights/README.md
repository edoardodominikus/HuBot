# Released models

All three are YOLO11s detectors for the 42 tile faces. Class order and names are in `../classes.json`. Each file is about 19 MB.

| File | Use it for | Trained from | Training data |
| --- | --- | --- | --- |
| `hubot_with_real2.pt` | **Default.** The overhead D435i view of the rig | `hubot_with_real.pt` | Copy-paste, simulator and 120 labelled real photos from two sessions, 23 of them empty-table negatives |
| `hubot_with_real.pt` | Previous default. Fallback and comparisons | `hubot_with_sim.pt` | Copy-paste, simulator and 36 labelled real photos |
| `hubot_with_sim.pt` | Comparisons. Has not seen real photos | Mahjong-YOLO → `from_mahjong` | Copy-paste and simulator only |

```bash
python realtime.py weights/hubot_with_real2.pt 0      # camera index 0
```

```python
from ultralytics import YOLO
model = YOLO('weights/hubot_with_real2.pt')
r = model(frame, imgsz=1280, conf=0.4, iou=0.7, agnostic_nms=True)[0]
```

Use imgsz 1280 if the frame rate allows it. It makes clearly fewer class errors than 960 (see Results).

## How they were made

The lineage is `assets/models/mahjong-yolo11s/yolo11s_best.pt`, then `from_mahjong`, then `with_sim`, then `with_real`, then `with_real2`. At each step the previous `best.pt` is fine-tuned with `train.py`, with mirroring off.

| | `hubot_with_sim.pt` | `hubot_with_real.pt` | `hubot_with_real2.pt` |
| --- | --- | --- | --- |
| Run name in `runs/` | `with_sim` | `with_real` | `with_real2` |
| Epochs (best epoch) | 80 (65) | 60 (40) | 60, early stop at 57 (32) |
| Image size, batch | 960, 16 | 960, 16 | 960, 16 |
| Train images | 3,000 copy-paste + 3,000 simulator | the same, plus 36 real frames × 5 copies | the same, plus 120 real frames × 5 copies (6,600) |
| Val images | 400 copy-paste + 300 simulator | the same, plus 6 real frames | the same, plus 20 real frames (720) |
| Test images | – | – | 12 real frames |

**Session s001.** 42 photos of one game (`day_roomlight_s001_k01`–`k42`), 1280 × 720, from the overhead camera in daylight with room lights on, holding 2,241 boxes. Labels were drafted by `with_sim`, then checked tile by tile. A rule that each tile type has at most three physical copies on the table was used to catch errors.

**Session s002.** 110 photos shot in the lab on 12/7 (`lab1207_s002_k001`–`k110`), 1280 × 720, with a wider overhead view in which the arms are visible. They hold 28 negatives (empty table, tile walls, face-down tiles), confusable tiles (`1z`/`2z`/`4z`/`6z`, `1m`–`3m`, `5s`/`6s`/`7s`/`9s`), all 8 flowers and every suit laid out in order. Labels were drafted by `with_real` and `with_sim` at two sizes, then each frame's known tile set was assigned to the boxes with a capacity per class, boxes off the table were dropped, and the result was checked by eye. 12 frames (k001, k010, k020, k028, k036, k046, k056, k066, k076, k086, k094, k106) are held out as the test set. The other 98 go through `tools/add_real.py`.

`tools/add_real.py` copies each training frame five times and puts every seventh frame in val.

## Results

**Generated validation set.** This set is mostly copy-paste and simulator images. The numbers are optimistic, and the rows use different val sets.

| Model | P | R | mAP50 | mAP50-95 |
| --- | --- | --- | --- | --- |
| `with_sim` | 0.970 | 0.940 | 0.983 | 0.850 |
| `with_real` | 0.975 | 0.952 | 0.987 | 0.866 |
| `with_real2` | 0.979 | 0.956 | 0.988 | 0.875 |

**Real frames that no model trained on.** conf 0.4, class-agnostic NMS at IoU 0.6, imgsz 960. A prediction matches a label at IoU 0.5 or more. Each cell is correct / wrong class / missed / extra boxes.

| Frames | Tiles | `with_real` | `with_real2` |
| --- | --- | --- | --- |
| s001 val (6 frames) | 356 | 350 / 5 / 1 / 2 | 354 / 1 / 1 / 3 |
| s002 val (20 frames, 2 of them empty) | 246 | 229 / 15 / 2 / 1 | 240 / 6 / 0 / 0 |
| s002 test (12 frames, 3 of them empty) | 206 | 194 / 8 / 4 / 1 | 200 / 5 / 1 / 1 |

At conf 0.25 and imgsz 1280, `with_real2` has 1 wrong class and 2 extra boxes on the test frames, against 3 and 8 for `with_real`. Neither model put a box on an empty-table frame.

The labels of all these frames were drafted by the older models, which should favour `with_real`. The frames also come from only two sessions. Read this as a sanity check, not as real-camera accuracy in a new room.

## Known weaknesses

- **Upside-down `3m`** is still read as `2m` at imgsz 960. At 1280 this mostly goes away.
- **Bamboo turned sideways.** `5s` and `9s` are sometimes read as `7s`, less often than with `with_real`.
- **Honours and flowers.** `2z` is sometimes read as `3z` or `6z`, `1z` as `4z`, and `8f` as `6f`.
- **The calibration marker.** The black-and-white marker board can be detected as `6s` (conf 0.5–0.7). Filter boxes outside the table, or train on frames of the marker with no tiles.
- **Duplicate boxes.** Two boxes with different classes can sit on one tile. Use `agnostic_nms=True` with `iou=0.7`, which `realtime.py` does by default.
- **Untested views.** No model has seen night lighting, the wrist cameras, or very close-up tiles.

## Licence

These are fine-tuned from Mahjong-YOLO (MIT, `../../../assets/models/mahjong-yolo11s/UPSTREAM_LICENSE`). They were trained with Ultralytics (AGPL-3.0).
