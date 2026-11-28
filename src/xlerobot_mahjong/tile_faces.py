"""Read a known upright hand slot from calibrated RGB pixels."""

import cv2
import numpy as np

from .scene import ROOT, face_texture, face_print_half


def read_hand_face(rgb, calibration, slot_center, tile_size, photo_dir=None, print_half=None):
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
        score = float(cv2.matchTemplate(template, gray, cv2.TM_CCOEFF_NORMED).max())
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
