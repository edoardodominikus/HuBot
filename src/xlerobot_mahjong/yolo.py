"""Optional RGB only detector. No simulation object poses or instance IDs are used."""

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Detection:
    tile_type: str
    confidence: float
    box: list[float]


class YoloPerception:
    def __init__(self, weights, device="0", confidence=0.25, image_size=640, iou=0.7, agnostic_nms=False):
        from ultralytics import YOLO

        self.model = YOLO(str(weights))
        import torch

        # A torch.device keeps the queue's CUDA_VISIBLE_DEVICES. Ultralytics overwrites it for a plain index.
        self.device = torch.device(f"cuda:{device}" if str(device).isdigit() else device)
        self.confidence = confidence
        self.image_size = image_size
        self.iou = iou
        self.agnostic_nms = agnostic_nms
        self.last_result = None

    def observe(self, rgb):
        # Ultralytics numpy input is BGR, while MuJoCo renders RGB.
        self.last_result = self.model.predict(
            cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
            device=self.device,
            imgsz=self.image_size,
            conf=self.confidence,
            iou=self.iou,
            agnostic_nms=self.agnostic_nms,
            verbose=False,
            half=False,
            max_det=300,
        )[0]
        return [
            Detection(self.model.names[int(cls)], float(conf), box.tolist())
            for box, conf, cls in zip(
                self.last_result.boxes.xyxy.cpu().numpy(),
                self.last_result.boxes.conf.cpu().numpy(),
                self.last_result.boxes.cls.cpu().numpy(),
            )
        ]

    def tabletop_centers(self, detections, calibration, face_height=0.0142):
        """For flat, face up tiles only. No orientation or physical instance tracking."""
        if not detections:
            return []
        pixels = [(np.array(d.box[:2]) + d.box[2:]) / 2 for d in detections]
        centers = calibration.pixel_to_plane(pixels, face_height)
        return [
            dict(tile_type=d.tile_type, confidence=d.confidence, position=p.tolist())
            for d, p in zip(detections, centers)
        ]

    def annotated_rgb(self):
        if self.last_result is None:
            raise RuntimeError("Call observe first")
        return cv2.cvtColor(self.last_result.plot(), cv2.COLOR_BGR2RGB)
