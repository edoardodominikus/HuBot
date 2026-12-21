"""Classify printed public marks using local ink and registered depth together.

Raw detections stay intact. An RGB match alone is never sufficient to remove
a candidate. A changed patch at paper height is ambiguous, not an empty slot.
"""

from pathlib import Path

import cv2
import numpy as np

from scripts.commission_table import digest
from scripts.local_table import estimate_table
from scripts.pickup_check import PickupCheck


def classify(reference, gray, cloud, center):
    x, y = center
    if not (11 <= x < 1269 and 8 <= y < 712) or len(cloud) < 15:
        return dict(kind="uncertain", reason="insufficient support")
    patch = gray[y - 5 : y + 6, x - 8 : x + 9]
    search = reference[y - 8 : y + 9, x - 11 : x + 12]
    if patch.std() < 6 or search.std() < 6:
        return dict(kind="uncertain", reason="insufficient ink contrast")
    _, score, _, (u, v) = cv2.minMaxLoc(
        cv2.matchTemplate(search, patch, cv2.TM_CCOEFF_NORMED)
    )
    low, h, high = np.percentile(cloud[:, 2], [10, 50, 90])
    kind = "uncertain"
    # Keep mixed or displaced edges out of turn confirmations. A high visual
    # match conflicting with a raised surface also needs human inspection.
    if high - low <= 6:
        if (
            abs(h) <= 4
            and high < 8
            and score >= 0.72
            and max(abs(u - 3), abs(v - 3)) <= 2
        ):
            kind = "paper"
        elif abs(h - 14) <= 4 and low > 6 and score < 0.6:
            kind = "raised"
    return dict(
        kind=kind,
        ink_match=round(score, 3),
        height_mm=round(h, 2),
        spread_mm=round(high - low, 2),
        shift_px=[u - 3, v - 3],
    )


class PrintedGrid:
    def __init__(self, path, reference, registration, marks):
        self.path = Path(path)
        self.reference = cv2.imread(str(reference), cv2.IMREAD_GRAYSCALE)
        if self.reference is None or self.reference.shape != (720, 1280):
            raise ValueError("Need original 1280 by 720 grid reference")
        self.reference_sha = digest(Path(reference))
        self.check = PickupCheck(self.path / "pose.json", registration)
        self.marks = marks

    def review(self, scan, meta):
        key = meta["bundle"]
        folder = self.path / "frames" / key
        rgb, depth = folder / "rgb.png", folder / "depth.png"
        times = meta["arrival_monotonic_ns"]
        if (
            not key.isdecimal()
            or scan["bundle"] != key
            or scan["calibration"] != self.check.s.version
            or meta["calibration"] != self.check.s.version
            or meta["session"] != scan["session"]
            or int(key) != times["rgb"]
            or abs(times["depth"] - times["rgb"]) > 80_000_000
            or scan["rgb_sha256"] != meta["rgb_sha256"]
            or digest(rgb) != meta["rgb_sha256"]
            or digest(depth) != meta["image_sha256"]["depth"]
        ):
            raise ValueError("Need synchronized original grid evidence")
        gray = cv2.imread(str(rgb), cv2.IMREAD_GRAYSCALE)
        frame = cv2.imread(str(depth), cv2.IMREAD_UNCHANGED)
        if (
            gray is None
            or gray.shape != self.reference.shape
            or frame is None
            or frame.shape != (480, 848)
            or frame.dtype != np.uint16
        ):
            raise ValueError("Invalid grid capture")
        kept = []
        evidence = []
        color = None
        for index, box in enumerate(scan["boxes"]):
            xy = box.get("flat_xy_mm")
            if box["slots"] or not xy:
                kept.append(box)
                continue
            distance2, mark = min(
                ((xy[0] - x) ** 2 + (xy[1] - y) ** 2, k) for k, x, y in self.marks
            )
            if distance2 > 12**2:
                kept.append(box)
                continue
            left, top, right, bottom = map(round, box["box"])
            pixel = ((left + right) // 2, (top + bottom) // 2)
            cloud = self.check.points(frame, pixel, radius=8)
            result = classify(self.reference, gray, cloud, pixel)
            # Never use an inferred offset to erase a detection. For an ink
            # mismatch at a raised surface, require surrounding paper, apply
            # the same local model as the grasp preview, and recheck the layer.
            if (
                result["kind"] == "uncertain"
                and result.get("ink_match", 1) < 0.6
                and result.get("height_mm", 0) > 6
            ):
                if color is None:
                    color = cv2.imread(str(rgb))
                try:
                    table = estimate_table(self.check, color, frame, pixel, 14)
                except ValueError as exc:
                    result["reason"] = str(exc)
                else:
                    if table.margin >= 5:
                        relative = cloud.copy()
                        relative[:, 2] -= table.level(cloud)
                        local = classify(self.reference, gray, relative, pixel)
                        result.update(
                            raw_height_mm=result["height_mm"],
                            corrected_height_mm=local.get("height_mm"),
                            reference_count=len(table.samples),
                        )
                        if local["kind"] == "raised":
                            result["kind"] = "raised"
            evidence.append(dict(index=index, slot=mark, **result))
            if result["kind"] != "paper":
                kept.append(box)
        return dict(
            scan,
            boxes=kept,
            paper_checks=evidence,
            paper_reference=self.reference_sha,
            paper_registration=self.check.registration,
        )
