"""Procedural suit marks, authored for this project, no external image assets."""

from pathlib import Path

import cv2
import numpy as np

out = Path(__file__).resolve().parents[1] / "assets/textures"
out.mkdir(parents=True, exist_ok=True)
for i, name in enumerate(["bamboo", "characters", "dots", "honors"]):
    img = np.full((96, 64, 3), 255, np.uint8)
    if i == 0:
        for x in [22, 42]:
            cv2.line(img, (x, 22), (x, 74), (20, 20, 20), 5)
            for y in [32, 48, 64]:
                cv2.line(img, (x - 5, y), (x + 5, y), (20, 20, 20), 2)
    elif i == 2:
        for x, y in [(22, 27), (42, 48), (22, 69)]:
            cv2.circle(img, (x, y), 7, (20, 20, 20), 3)
    else:
        cv2.putText(
            img,
            "1" if i == 1 else "E",
            (15, 65),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.6,
            (20, 20, 20),
            3,
            cv2.LINE_AA,
        )
    cv2.imwrite(str(out / (name + ".png")), img)
