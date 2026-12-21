"""Diagnose why the ChArUco board is not detected by the wrist camera.

Hold the board in front of the wrist camera and press SPACE (or wait 8 s).
Saves the raw frame and prints how many board markers each detection variant
finds, so the cause (size, blur, exposure, inversion, mirroring) is visible.
"""

import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from d435i_preview import read_frame  # noqa: E402
from wrist_intrinsics import (  # noqa: E402
    SIZE,
    board_candidates,
    find_wrist_camera,
    wrist_stream,
)

CANDIDATES = board_candidates((8, 11), 15.0, 11.0, "DICT_4X4_50")

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/wrist_camera"


def report(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    dictionary = CANDIDATES[0][1].getDictionary()
    variants = {
        "normal": (gray, {}),
        "inverted (dark-mode screen)": (gray, {"detectInvertedMarker": True}),
        "mirrored": (cv2.flip(gray, 1), {}),
        "contrast-stretched": (cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX), {}),
        "half resolution": (cv2.resize(gray, None, fx=0.5, fy=0.5), {}),
    }
    print(f"brightness mean {gray.mean():.0f}, 1%..99% = {np.percentile(gray, 1):.0f}..{np.percentile(gray, 99):.0f}"
          f"  (saturated pixels {np.mean(gray >= 250) * 100:.1f}%)")
    print(f"sharpness (Laplacian variance) {cv2.Laplacian(gray, cv2.CV_64F).var():.0f}  (below ~50 is blurry)")
    for name, (img, opts) in variants.items():
        params = cv2.aruco.DetectorParameters()
        for k, v in opts.items():
            setattr(params, k, v)
        det = cv2.aruco.ArucoDetector(dictionary, params)
        corners, ids, rejected = det.detectMarkers(img)
        n = 0 if ids is None else len(ids)
        side = np.median([np.linalg.norm(c[0][0] - c[0][1]) for c in corners]) if n else 0
        print(f"  {name:<28} board markers {n:2d}/44  median side {side:5.1f}px  rejected candidates {len(rejected)}")
    # Any ArUco from other common dictionaries? Catches showing the wrong image.
    for dname in ("DICT_5X5_100", "DICT_6X6_250", "DICT_ARUCO_ORIGINAL"):
        det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dname)))
        _, ids, _ = det.detectMarkers(gray)
        if ids is not None:
            print(f"  note: found {len(ids)} markers from {dname} (ids {ids.ravel()[:8].tolist()})")
    for label, board in CANDIDATES:
        cc, ci, _, _ = cv2.aruco.CharucoDetector(board).detectBoard(frame)
        print(f"  ChArUco {label:<28} corners {0 if cc is None else len(cc):3d} (calibration needs 12+)")


def main():
    with wrist_stream(find_wrist_camera()) as stream:
        start = time.monotonic()
        while True:
            frame = np.ascontiguousarray(read_frame(stream, (SIZE[1], SIZE[0], 3), "uint8", "wrist"))
            view = frame.copy()
            cv2.putText(view, "hold the board in view, SPACE to analyse", (12, 32),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 200, 255), 2, cv2.LINE_AA)
            cv2.imshow("Board diagnostic", view)
            key = cv2.waitKey(1) & 0xFF
            if key == ord(" ") or time.monotonic() - start > 8 or key in (ord("q"), 27):
                break
    cv2.destroyAllWindows()
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "board_diag.jpg"
    cv2.imwrite(str(path), frame)
    print(f"Saved {path}")
    report(frame)


if __name__ == "__main__":
    main()
