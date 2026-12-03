"""Read mahjong faces from calibrated RGB pixels."""

import cv2
import numpy as np

from .scene import ROOT, face_print_half, face_texture
from .yolo import Detection


class OverheadFaceReader:
    """Find and read separated, flat tiles in the fixed simulated overhead view."""

    def __init__(self, pixels_per_metre, config):
        self.tile_pixels = np.asarray(config["tile_size"][:2]) * pixels_per_metre
        self.print_pixels = np.asarray(face_print_half(config)) * (2 * pixels_per_metre)
        self.templates = {}
        for path in sorted((ROOT / "assets/textures/mahjong").glob("*.png")):
            image = cv2.imread(
                str(face_texture(path.stem, config.get("tile_photo_dir"))),
                cv2.IMREAD_GRAYSCALE,
            )
            self.templates[path.stem] = cv2.GaussianBlur(
                cv2.resize(image, (30, 36), interpolation=cv2.INTER_AREA), (3, 3), 0.7
            )

    def observe(self, rgb):
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        white = cv2.inRange(hsv, (0, 0, 130), (179, 85, 255))
        white = cv2.morphologyEx(white, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        contours, _ = cv2.findContours(
            white, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        detections = []
        for contour in contours:
            x, y, width, height = cv2.boundingRect(contour)
            center, (rect_width, rect_height), angle = cv2.minAreaRect(contour)
            if np.any(
                np.abs(np.sort([rect_width, rect_height]) / self.tile_pixels - 1)
                > 0.24
            ):
                continue
            if rect_width > rect_height:
                angle += 90
            angle = np.deg2rad(angle)
            across = np.array([np.cos(angle), np.sin(angle)]) * self.print_pixels[0] / 2
            along = np.array([-np.sin(angle), np.cos(angle)]) * self.print_pixels[1] / 2
            pixels = np.float32(
                [
                    center - across - along,
                    center + across - along,
                    center - across + along,
                ]
            )
            transform = cv2.getAffineTransform(
                pixels, np.float32([[0, 0], [29, 0], [0, 35]])
            )
            patch = cv2.warpAffine(gray, transform, (30, 36))
            patch = patch[3:-3, 3:-3]
            if patch.std() < 5:
                continue
            reverse = cv2.rotate(patch, cv2.ROTATE_180)
            scores = sorted(
                (
                    max(_similarity(template, patch), _similarity(template, reverse)),
                    face,
                )
                for face, template in self.templates.items()
            )
            confidence, face = scores[-1]
            if confidence >= 0.65 and confidence - scores[-2][0] >= 0.04:
                detections.append(
                    Detection(face, confidence, [x, y, x + width, y + height])
                )
        return detections


def _similarity(template, patch):
    return float(cv2.matchTemplate(template, patch, cv2.TM_CCOEFF_NORMED).max())


def read_hand_face(
    rgb, calibration, slot_center, tile_size, photo_dir=None, print_half=None
):
    """Rectify the expected slot face and compare it with every tile template.
    print_half: half size of the face print (default: as the sim draws it, scene.face_print_half)."""
    x, y, z = slot_center
    width, length, thickness = tile_size
    half_width, half_length = print_half or face_print_half({"tile_size": tile_size})
    front = x - thickness / 2 - 0.0002
    corners = [
        [front, y + half_width, z + half_length],
        [front, y - half_width, z + half_length],
        [front, y - half_width, z - half_length],
        [front, y + half_width, z - half_length],
    ]
    pixels = calibration.world_to_pixel(corners).astype(np.float32)
    rows, cols = rgb.shape[:2]
    if np.any(pixels < 0) or np.any(pixels >= [cols, rows]):
        raise ValueError("The upright hand slot is outside the RGB frame")
    output_width, output_height = 30, 36
    rect = np.float32([[0, 0], [29, 0], [29, 35], [0, 35]])
    transform = cv2.getPerspectiveTransform(pixels, rect)
    patch = cv2.warpPerspective(rgb, transform, (output_width, output_height))
    gray = cv2.cvtColor(patch, cv2.COLOR_RGB2GRAY)[3:-3, 3:-3]
    scores = []
    for default in sorted((ROOT / "assets/textures/mahjong").glob("*.png")):
        template = cv2.imread(
            str(face_texture(default.stem, photo_dir)), cv2.IMREAD_GRAYSCALE
        )
        if template is None:
            raise ValueError(f"Could not read tile template {default.stem}")
        template = cv2.resize(
            template, (output_width, output_height), interpolation=cv2.INTER_AREA
        )
        template = cv2.GaussianBlur(template, (3, 3), 0.7)
        score = _similarity(template, gray)
        scores.append((score, default.stem))
    scores.sort(reverse=True)
    best, second = scores[:2]
    margin = best[0] - second[0]
    detected = (
        best[1] if gray.std() >= 5 and best[0] >= 0.65 and margin >= 0.04 else None
    )
    result = {
        "tile_type": detected,
        "similarity": best[0],
        "margin": margin,
        "pixel_corners": pixels.tolist(),
    }
    return result, patch
