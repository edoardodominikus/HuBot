# Released models

Both are YOLO11s detectors for the 42 tile faces. Class order and names are in `../classes.json`. Each file is about 19 MB.

| File | Use it for | Trained from | Training data |
| --- | --- | --- | --- |
| `hubot_with_real.pt` | **Default.** The overhead D435i view of the rig | `hubot_with_sim.pt` | Copy-paste, simulator and 36 labelled real photos |
| `hubot_with_sim.pt` | Fallback, and comparisons. Has not seen real photos | Mahjong-YOLO → `from_mahjong` | Copy-paste and simulator only |

```bash
python realtime.py weights/hubot_with_real.pt 0      # camera index 0
```

```python
from ultralytics import YOLO
model = YOLO('weights/hubot_with_real.pt')
r = model(frame, imgsz=1280, conf=0.4, iou=0.7, agnostic_nms=True)[0]
```

## How they were made

The lineage is `assets/models/mahjong-yolo11s/yolo11s_best.pt`, then `from_mahjong`, then `with_sim`, then `with_real`. At each step the previous `best.pt` is fine-tuned with `train.py`, with mirroring off.

| | `hubot_with_sim.pt` | `hubot_with_real.pt` |
| --- | --- | --- |
| Run name in `runs/` | `with_sim` | `with_real` |
| Epochs (best epoch) | 80 (65) | 60 (40) |
| Image size, batch | 960, 16 | 960, 16 |
| Train images | 3,000 copy-paste + 3,000 simulator | the same, plus 36 real frames × 5 copies |
| Val images | 400 copy-paste + 300 simulator | the same, plus 6 real frames |

The real frames are 42 photos of one game (`day_roomlight_s001_k01`–`k42`), 1280 × 720, from the overhead camera in daylight with room lights on. They hold 2,241 boxes. Labels were drafted by `with_sim`, then checked tile by tile. A rule that each tile type has at most three physical copies on the table was used to catch errors. `tools/add_real.py` copies each training frame five times and puts every seventh frame (k07, k14, k21, k28, k35, k42) in val.

## Results

**Generated validation set.** This set is mostly copy-paste and simulator images. The numbers are optimistic, and the two rows use slightly different val sets.

| Model | P | R | mAP50 | mAP50-95 |
| --- | --- | --- | --- | --- |
| `with_sim` | 0.970 | 0.940 | 0.983 | 0.850 |
| `with_real` | 0.975 | 0.952 | 0.987 | 0.866 |

**The six held-out real frames.** There are 356 tiles. The run used imgsz 960 and conf 0.4, and a prediction matches a label at IoU 0.5 or more.

| Model | Correct | Wrong class | Missed |
| --- | --- | --- | --- |
| `with_sim` | 329 | 10 | 17 |
| `with_real` | 346 | 9 | 1 |

These frames come from the same game as the training frames, and their labels were drafted by `with_sim`. Read this as a sanity check, not as real-camera accuracy. A separately shot session is still needed as a test set.

## Known weaknesses

- **Bamboo turned sideways.** `5s`, `6s` and `9s` are read as `7s`.
- **Winds and dragons.** `6z` (發) and `1z` (東) are sometimes read as `4z` (北). An upside-down `3m` is read as `2m`.
- **Duplicate boxes.** Two boxes with different classes can sit on one tile. Use `agnostic_nms=True` with `iou=0.7`, which `realtime.py` does by default. Re-check the IoU setting on low camera angles, where boxes of neighbouring tiles overlap more.
- **Non-tile objects.** Fluorescent lights and other white rectangles can be detected as tiles. No negative images (empty labels) have been trained on yet.
- **Untested views.** Neither model has seen night lighting, the wrist cameras, or very close-up tiles.

## Licence

These are fine-tuned from Mahjong-YOLO (MIT, `../../../assets/models/mahjong-yolo11s/UPSTREAM_LICENSE`). They were trained with Ultralytics (AGPL-3.0).
