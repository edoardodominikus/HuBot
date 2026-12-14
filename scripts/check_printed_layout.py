"""Project the printed table grid at paper height for visual calibration review."""

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

from scripts.commission_table import ROOT, Survey


def render(pose, layout):
    survey = Survey(pose)
    image = cv2.imread(str(pose.with_name("rgb.png")))
    if image is None or image.shape != (720, 1280, 3):
        raise ValueError("Expected the original RGB capture alongside the pose")

    def project(points):
        return np.rint(survey.project(points)).astype(np.int32)

    corners = project(
        [[x, y, 0] for x, y in ((275, 275), (275, -275), (-275, -275), (-275, 275))]
    )
    cv2.polylines(image, [corners], True, (0, 230, 255), 2, cv2.LINE_AA)
    with (ROOT / f"HUBOT_{layout.upper()}_MARKS.csv").open() as file:
        for mark in csv.DictReader(file):
            x = float(mark["from_HuBot_cm"]) * 10 - 275
            y = 275 - float(mark["from_left_cm"]) * 10
            w = float(mark["width_cm"]) * 5
            d = float(mark["depth_cm"]) * 5
            box = project(
                [
                    [x + i * d, y + j * w, 0]
                    for i, j in ((1, 1), (1, -1), (-1, -1), (-1, 1))
                ]
            )
            color = (255, 185, 0) if mark["ID"].startswith("W") else (95, 220, 65)
            cv2.polylines(image, [box], True, color, 1, cv2.LINE_AA)
            cv2.drawMarker(
                image, tuple(project([[x, y, 0]])[0]), color, cv2.MARKER_CROSS, 7, 1
            )
    return image


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pose", type=Path)
    parser.add_argument("--layout", choices=("connected", "slide"), default="connected")
    args = parser.parse_args()
    ok, data = cv2.imencode(".png", render(args.pose, args.layout))
    if not ok:
        raise RuntimeError("Could not encode review image")
    path = args.pose.with_name(f"paper_{args.layout}.png")
    with path.open("xb") as file:
        file.write(data.tobytes())
    print(path, "Visual check only. No calibration activated.")
