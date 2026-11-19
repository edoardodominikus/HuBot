# YOLO camera testing in MuJoCo

The downloaded YOLO11s model is now loaded through an optional RGB perception adapter in `src/xlerobot_mahjong/yolo.py`. MuJoCo continues running CPU physics. Its virtual camera renders an RGB image, YOLO identifies boxes and face classes on one GPU, and `CameraCalibration` projects box centers onto a known flat tile face plane. This does not require a physical camera.

`YoloPerception.observe(rgb)` accepts only an image. It receives no simulation poses, identities or segmentation. `tabletop_centers` receives detections and calibrated camera geometry. Returned entries are observations, not tracked physical tile instances. Box centers alone do not establish grasp orientation. Upright hands, stacked walls and partially hidden tiles need additional geometry and tracking. The current robot manipulation demos still use their existing oracle or marker modes. The YOLO benchmark does not command an arm.

## Run

From the project root, with the optional environment installed:

```bash
gpu-status
tspgpu -L mahjong-yolo-eval bash jobs/yolo_benchmark.sh
tsp -c JOB_ID
```

All inference runs from `jobs/yolo_benchmark.sh` under the shared GPU reservation system. The wrapper sets the visible physical GPU. PyTorch uses logical device 0 within that reservation. EGL uses the allocated physical device index. The script preserves the shared queue configuration.

The original test reused an existing CUDA PyTorch installation on the lab workstation. Use the clean setup below on your own machine.

For a clean environment on another compatible NVIDIA workstation or laptop:

```bash
python3.12 -m venv .venv-yolo
.venv-yolo/bin/python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
.venv-yolo/bin/python -m pip install -r requirements-yolo.txt
```

The clean installation recipe has not been separately executed. Use an environment location on a filesystem that supports venv symlinks. CUDA wheels still require compatible installed NVIDIA drivers. No driver changes are included. The original physics environment remains separate.

## Evaluation protocol

The synthetic evaluation has 18 controlled images. Each image contains the 34 standard faces. Seeds 21 and 22 shuffle their positions with small offsets. Camera heights are 0.45, 0.65 and 0.85 m. Orientations are upright, sideways and random. Rendered images and detector input are 640 by 640, batch size 1, FP32. The same procedural faces appear throughout, so this is a diagnostic simulation benchmark, not an independent real world validation set.

Ground truth boxes come from MuJoCo segmentation and cover each visible rigid tile silhouette. Multisampling is disabled to prevent segmentation ID colors from blending at edges. The largest connected component rejects isolated label artifacts. A regression test requires all 34 controlled tiles to have local silhouette boxes. Only flat face up tiles with at least 12 visible face pixels are scored. The segmentation is used exclusively by the evaluator. It is never sent to YOLO. A playing turn frame and full Taiwanese table frame are evaluated separately. Hidden, face down and upright faces are excluded from labels, but predictions on them still count as false positives.

Predictions are saved down to confidence 0.001. Precision and recall use confidence 0.25, IoU 0.5 and one to one greedy matching in confidence order. Class aware scoring requires the correct face code. Class agnostic scoring ignores the face code. Custom AP uses 101 recall samples and is averaged over the 34 labeled classes at IoU 0.50 and 0.50 through 0.95. These values are not the upstream dataset results or a COCO server evaluation.

Timing uses 10 warmup frames followed by 100 measured frames. CUDA is synchronized around each call. Detector time includes RGB to BGR conversion, preprocessing, model forward pass, NMS, output transfer and parsing. Rendering time and rendering plus detection are reported separately. Timing excludes physics stepping, overlay drawing and video encoding. Throughput FPS is not the playback FPS of the saved video. Torch peak allocated and reserved memory do not include EGL allocations.

## Artifacts

`outputs/yolo_benchmark/metrics.json` contains accuracy and performance results. `predictions.json` stores boxes, confidence, labels, projected positions and evaluator truth. `*_comparison.jpg` shows truth on the left and predictions at confidence 0.25 on the right. `live_detection.mp4` records repeated live rendering and inference. No model training was performed.

The checkpoint and SHA256 are pinned in `assets/models/mahjong-yolo11s/manifest.json`. The checkpoint contains 38 classes, including red fives and UNKNOWN. Its upstream repository is [nikmomo/Mahjong-YOLO](https://github.com/nikmomo/Mahjong-YOLO). RGB arrays are converted to BGR according to the [Ultralytics input documentation](https://docs.ultralytics.com/modes/predict/). Upstream MIT licensing does not replace the separate Ultralytics software terms.

## Measured result, 2026-11-07

Shared queue job 34 completed with exit status 0 on physical GPU 0, an RTX 3090. The three detector and evaluator tests passed. The corrected evaluator disabled MSAA and passed its local silhouette regression test. Initial diagnostic results from job 33 are retained separately and are superseded by job 34.

YOLO detection averaged 4.09 ms (244.3 FPS), rendering 0.70 ms, and rendering plus detection 4.79 ms (208.6 FPS). Detector p95 was 4.28 ms. Torch peak allocated memory was 110.3 MiB and reserved memory was 132 MiB. These figures exclude EGL memory, physics stepping and video recording. They are not laptop measurements.

Across 18 controlled frames and 612 labeled tile appearances, correct face recognition at confidence 0.25 and IoU 0.5 yielded 40 true positives, 91 false positives and 572 false negatives. Precision was 30.5 percent and recall was 6.5 percent. Custom mAP50 was 9.36 percent and mAP50 through 95 was 4.49 percent. Ignoring face identity, box precision was 86.3 percent and recall was 18.5 percent. Among the 40 correctly identified and matched detections, mean horizontal localization error was 1.41 mm, maximum 4.78 mm. This localization figure excludes all missed and misidentified objects.

The playing turn snapshot had no detections at confidence 0.25, with two flat faces visible after settling. The full table snapshot had six detections and no correct face labels among 43 visible flat faces. Flower tiles are outside this checkpoint's class set. These two single frame checks are diagnostic examples rather than reliable aggregate task estimates.

The model is fast enough for camera experiments, but its accuracy on the current procedural tile artwork is inadequate for grasp selection. Recognition deteriorates with distance and rotation. The synthetic faces differ from the real photographs used upstream, which is a likely cause rather than a proven explanation. The next useful comparison is with held out real photographs and realistic tile face assets. Fine tuning would be a separate, explicitly requested training task. No training has been performed.
