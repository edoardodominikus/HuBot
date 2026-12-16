"""Read calibrated game camera images using the trained HuBot checkpoint."""

import json
import sys
from pathlib import Path

import cv2

from xlerobot_mahjong.yolo import YoloPerception


def read_slots(detections, centers):
    labels = []
    used = set()
    for x, y in centers:
        matches = [
            i
            for i, d in enumerate(detections)
            if d.box[0] <= x <= d.box[2] and d.box[1] <= y <= d.box[3]
        ]
        if len(matches) != 1 or matches[0] in used:
            labels.append(None)
        else:
            used.add(matches[0])
            labels.append(detections[matches[0]].tile_type)
    return labels


def main(directory):
    views = json.loads((directory / "slots.json").read_text())
    detector = YoloPerception(
        Path(__file__).resolve().parents[1]
        / "projects/vision/weights/hubot_with_real3_1280.pt",
        confidence=0.4,
        image_size=1280,
        agnostic_nms=True,
    )
    observed = {}
    boxes = {}
    for index, (name, centers) in enumerate(views.items(), 1):
        print(f"progress {index}/{len(views)}", flush=True)
        image = cv2.imread(str(directory / (name + ".png")))
        detections = detector.observe(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        boxes[name] = [
            dict(tile=d.tile_type, confidence=d.confidence, xyxy=d.box)
            for d in detections
        ]
        observed[name] = (
            [d.tile_type for d in detections]
            if name == "hubot_pov"
            else read_slots(detections, centers)
        )
        overlay = detector.last_result.plot(line_width=1)
        if not cv2.imwrite(str(directory / (name + ".jpg")), overlay):
            raise OSError("Could not save detection overlay")
    (directory / "detections.json").write_text(json.dumps(boxes))
    (directory / "result.json").write_text(json.dumps(observed))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
