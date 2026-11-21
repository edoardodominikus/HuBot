"""Rectify individual faces from the user's Mahjong group photos."""

from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageOps

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "assets/mahjong_tiles"
DESTINATION = ROOT / "assets/textures/lack_tile_photos"

# Corners are TL, TR, BR, BL in the EXIF-corrected photos at half resolution.
# Keep inside each bevel so the wall, table and neighbouring tiles stay out.
FACES = {
    "2p": (87, [(109, 403), (268, 398), (282, 616), (127, 616)]),
    "4p": (87, [(281, 397), (452, 398), (455, 614), (295, 617)]),
    "6s": (87, [(466, 395), (621, 395), (625, 613), (473, 613)]),
    "7m": (87, [(640, 393), (794, 393), (794, 610), (639, 611)]),
    "5m": (87, [(808, 392), (959, 392), (958, 606), (808, 605)]),
    "4m": (87, [(979, 392), (1126, 396), (1120, 605), (973, 606)]),
    "1s": (88, [(515, 416), (675, 416), (672, 630), (517, 631)]),
    "4s": (88, [(690, 416), (843, 416), (839, 622), (689, 625)]),
    "5p": (88, [(858, 418), (1015, 418), (1009, 628), (854, 628)]),
    "3z": (89, [(754, 437), (914, 437), (902, 624), (751, 627)]),
}


def main():
    size = (176, 240)  # 22 × 30 mm face
    width, height = size
    target = np.float32(
        [(0, 0), (width - 1, 0), (width - 1, height - 1), (0, height - 1)]
    )
    DESTINATION.mkdir(parents=True, exist_ok=True)
    source_images = {}
    sheet = Image.new("RGB", (940, 568), "#303338")
    labels = ImageDraw.Draw(sheet)
    for i, (tile_type, (suffix, corners)) in enumerate(FACES.items()):
        if suffix not in source_images:
            file = SOURCE / f"S__615710{suffix}.jpg"
            with Image.open(file) as photo:
                rgb = ImageOps.exif_transpose(photo).convert("RGB")
                if rgb.size != (2364, 1774):
                    raise ValueError(
                        f"Unexpected source dimensions for {file.name}: {rgb.size}"
                    )
                source_images[suffix] = np.asarray(rgb)
        transform = cv2.getPerspectiveTransform(np.float32(corners) * 2, target)
        pixels = cv2.warpPerspective(source_images[suffix], transform, size)
        asset = Image.fromarray(pixels)
        asset.save(DESTINATION / f"{tile_type}.png")
        x, y = (i % 5) * 188 + 6, (i // 5) * 284 + 8
        sheet.paste(asset, (x, y))
        labels.text((x + 8, y + height + 10), tile_type, fill="white", font_size=22)

    output = ROOT / "outputs/lack_setup/photo_faces.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output)
    print(f"Saved {len(FACES)} tile face textures and {output}")


if __name__ == "__main__":
    main()
