"""Crop all 42 tile faces from the flatbed scans into MuJoCo face textures.

Inputs: assets/mahjong_tiles/Scan.jpg (suits) and Scan1.jpg (honors, flowers),
200 dpi scans with the tiles lying sideways, tile top pointing left.
Output: assets/textures/mahjong_scanned/<identity>.png, 160 x 220 like the
procedural faces in assets/textures/mahjong, plus a labelled contact sheet.

Tiles are found as bright regions on the grey scanner lid, deskewed with
minAreaRect, inset past the rounded edge and rotated upright. Labels come from
the fixed scan layout (columns left to right, tiles top to bottom).
"""

from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "assets/mahjong_tiles"
DESTINATION = ROOT / "assets/textures/mahjong_scanned"
SIZE = (160, 220)
SCAN_SIZE = (250, 176)  # 30 x 22 mm at 200 dpi, landscape as scanned
# Trim in scan px per side of the upright face. The scanner lamp leaves a faint
# shadow line along the tile top (scan left), so that side is trimmed further.
INSET = {"top": 14, "bottom": 4, "left": 4, "right": 4}

# Per scan: columns left to right, each listed top to bottom.
LAYOUT = {
    "Scan.jpg": [
        [f"{r}m" for r in range(9, 0, -1)],
        [f"{r}s" for r in range(9, 0, -1)],
        [f"{r}p" for r in range(9, 0, -1)],
    ],
    "Scan1.jpg": [
        ["6z", "5z", "7z", "4z", "2z", "3z", "1z"],
        ["8f", "7f", "6f", "5f", "4f", "3f", "2f", "1f"],
    ],
}


def tile_mask(image, threshold=246):
    """White tile faces, with enclosed glyph holes filled."""
    gray = cv2.medianBlur(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), 3)
    mask = (gray >= threshold).astype(np.uint8) * 255
    holes = 255 - mask
    h, w = mask.shape
    cv2.floodFill(holes, np.zeros((h + 2, w + 2), np.uint8), (0, 0), 0)
    return mask | holes


def find_tiles(image):
    """Rotated rectangles of single tiles; touching tiles are split by erosion."""
    found = []
    pending = [(tile_mask(image), 7)]
    while pending:
        mask, erosion = pending.pop()
        eroded = cv2.erode(mask, np.ones((erosion, erosion), np.uint8))
        count, labels, stats, _ = cv2.connectedComponentsWithStats(eroded)
        for i in range(1, count):
            if stats[i, 4] < 5000:
                continue
            component = (labels == i).astype(np.uint8)
            contours, _ = cv2.findContours(
                component, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
            )
            center, (w, h), angle = cv2.minAreaRect(contours[0])
            size = (w + erosion, h + erosion)
            long_side, short_side = max(size), min(size)
            if 210 < long_side < 265 and 150 < short_side < 190:
                found.append((center, size, angle))
            elif long_side > 265 and short_side > 120 and erosion < 41:
                pending.append((component * 255, erosion + 6))
    return found


def rectify(image, rect):
    box = cv2.boxPoints(rect)
    sums, diffs = box.sum(1), np.diff(box, axis=1).ravel()
    corners = [box[sums.argmin()], box[diffs.argmin()], box[sums.argmax()], box[diffs.argmax()]]
    w, h = SCAN_SIZE
    target = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    transform = cv2.getPerspectiveTransform(np.float32(corners), target)
    face = cv2.warpPerspective(image, transform, SCAN_SIZE, flags=cv2.INTER_CUBIC)
    # Upright top/bottom are scan left/right; upright left/right are scan bottom/top.
    face = face[
        INSET["right"] : h - INSET["left"], INSET["top"] : w - INSET["bottom"]
    ]
    face = cv2.rotate(face, cv2.ROTATE_90_CLOCKWISE)
    return cv2.resize(face, SIZE, interpolation=cv2.INTER_AREA)


def main():
    DESTINATION.mkdir(parents=True, exist_ok=True)
    faces = {}
    for name, columns in LAYOUT.items():
        image = cv2.imread(str(SOURCE / name))
        if image is None:
            raise FileNotFoundError(SOURCE / name)
        rects = find_tiles(image)
        expected = sum(map(len, columns))
        if len(rects) != expected:
            raise ValueError(f"{name}: found {len(rects)} tiles, expected {expected}")
        rects.sort(key=lambda r: r[0][0])
        start = 0
        for identities in columns:
            column = sorted(rects[start : start + len(identities)], key=lambda r: r[0][1])
            xs = [r[0][0] for r in column]
            if max(xs) - min(xs) > 120:
                raise ValueError(f"{name}: column grouping failed at {identities[0]}")
            for identity, rect in zip(identities, column):
                faces[identity] = rectify(image, rect)
            start += len(identities)

    names = sorted(faces, key=lambda t: ("mpszf".index(t[1]), t[0]))
    for identity in names:
        cv2.imwrite(str(DESTINATION / f"{identity}.png"), faces[identity])
    w, h = SIZE
    sheet = np.full((5 * (h + 30), 9 * (w + 8), 3), 60, np.uint8)
    for row, suit in enumerate("mpszf"):
        for col, identity in enumerate(t for t in names if t[1] == suit):
            x, y = col * (w + 8), row * (h + 30)
            sheet[y : y + h, x : x + w] = faces[identity]
            cv2.putText(sheet, identity, (x + 60, y + h + 22), 0, 0.7, (255, 255, 255), 2)
    output = ROOT / "outputs/scanned_tile_faces.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output), sheet)
    print(f"Saved {len(faces)} faces to {DESTINATION} and {output}")


if __name__ == "__main__":
    main()
