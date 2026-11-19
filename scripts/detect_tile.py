"""Find mahjong tiles lying on the table with the overhead D435i (RGB only).

The camera pose relative to the table marker is known (marker_pose.json), so
the image is warped to a 1 mm/px top-down view of the plane at the tile-top
height. Tiles are compact patches of printed characters and edges that differ
from the plain tabletop; the marker paper and dark arm regions are ignored.

    python scripts/detect_tile.py            # one live frame
    python scripts/detect_tile.py --image outputs/tile_detect/overhead.png
    python scripts/detect_tile.py --live     # keep updating, q to quit

Prints each tile's centre in world mm (table frame: +X away from the player,
+Y to the player's left), its long-axis angle, and its size. Accuracy is a few
mm; the wrist camera does the final alignment.
"""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

CAMERA = ROOT / "outputs/lack_d435i/first_pick_camera/marker_pose.json"
HALF = 275          # table half-size, mm
TILE_TOP_MM = 15.0  # tile lying flat: top face height
MARKER_PAPER = 78   # ignore |x|,|y| below this (marker paper and tape), mm
TILE_SIDES = (15, 55)  # plausible rectangle side lengths, mm


class TableView:
    def __init__(self, path=CAMERA, z_mm=TILE_TOP_MM):
        c = json.loads(Path(path).read_text())
        self.K = np.array(c["camera_matrix"])
        self.R = np.array(c["marker_to_camera_rotation"])
        self.t = np.array(c["marker_to_camera_translation_m"])
        self.z = z_mm
        corners = np.float32([[0, 0], [2 * HALF, 0], [2 * HALF, 2 * HALF], [0, 2 * HALF]])
        img = np.float32([self.project(self.to_world(u, v)) for u, v in corners])
        self.H = cv2.getPerspectiveTransform(img, corners)

    @staticmethod
    def to_world(u, v, z=TILE_TOP_MM):
        """Top-down pixel -> world mm. Up in the view is +X (away from the player), left is +Y."""
        return np.array([HALF - v, HALF - u, z], float)

    def project(self, w_mm):
        x, y, z = np.asarray(w_mm, float) / 1000
        p = self.K @ (self.R @ np.array([-y, x, z]) + self.t)  # world -> marker frame -> camera
        return p[:2] / p[2]

    def warp(self, frame):
        return cv2.warpPerspective(frame, self.H, (2 * HALF, 2 * HALF))


def detect(top, ignore=None, to_world=None):
    """Return tiles found in a top-down view, best first.

    Default: the overhead table view (marker paper and table border ignored).
    For other views pass ignore (bool mask of pixels to skip, e.g. the jaws or
    the marker paper) and to_world(u, v) -> metres for that view.
    """
    gray = cv2.cvtColor(top, cv2.COLOR_BGR2GRAY).astype(np.float32)
    hsv = cv2.cvtColor(top, cv2.COLOR_BGR2HSV)
    bg = cv2.medianBlur(gray.astype(np.uint8), 41).astype(np.float32)
    ink = (bg - gray) > 22                                   # characters, outline shadows
    sat = cv2.medianBlur(hsv[..., 1], 41).astype(np.int16)
    colour = (hsv[..., 1].astype(np.int16) - sat) > 35         # red/green characters, green back
    edges = cv2.Canny(cv2.GaussianBlur(top, (5, 5), 0), 30, 80) > 0
    cand = (ink | colour | edges).astype(np.uint8)

    # Ignore the arm and other large dark objects, the marker paper and the table border.
    # Only large dark regions count as the arm: the tile's own black characters are small.
    n_d, lab_d, st_d, _ = cv2.connectedComponentsWithStats((hsv[..., 2] < 70).astype(np.uint8))
    big = np.isin(lab_d, [i for i in range(1, n_d) if st_d[i, cv2.CC_STAT_AREA] > 1500])
    dark = cv2.dilate(big.astype(np.uint8), np.ones((25, 25), np.uint8))
    cand[dark > 0] = 0
    if ignore is None:
        c = HALF
        cand[c - MARKER_PAPER:c + MARKER_PAPER, c - MARKER_PAPER:c + MARKER_PAPER] = 0
    else:
        cand[cv2.dilate(ignore.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0] = 0
    cand[:8], cand[-8:], cand[:, :8], cand[:, -8:] = 0, 0, 0, 0
    # Thin fold lines on the table: remove long straight strokes before merging.
    lines = cv2.HoughLinesP(cand * 255, 1, np.pi / 180, 60, minLineLength=60, maxLineGap=6)
    if lines is not None:
        for x1, y1, x2, y2 in np.asarray(lines).reshape(-1, 4):
            cv2.line(cand, (x1, y1), (x2, y2), 0, 3)

    blob = cv2.morphologyEx(cand, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13)))
    blob = cv2.morphologyEx(blob, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(blob)
    tiles = []
    for i in range(1, n):
        area = stats[i, cv2.CC_STAT_AREA]
        if not 250 <= area <= 3000:
            continue
        pts = np.column_stack(np.nonzero(labels == i))[:, ::-1].astype(np.float32)
        (u, v), (w, h), ang = cv2.minAreaRect(pts)
        short, long_ = sorted((w, h))
        if not (TILE_SIDES[0] <= short and long_ <= TILE_SIDES[1]):
            continue
        fill = area / max(w * h, 1)
        if fill < 0.45:
            continue
        # Long-axis direction in the view, converted to a world yaw (degrees from +X).
        a = np.deg2rad(ang if w >= h else ang + 90)
        du, dv = np.cos(a), np.sin(a)
        yaw = float(np.degrees(np.arctan2(-du, -dv)))
        yaw = (yaw + 90) % 180 - 90  # a tile looks the same rotated 180 deg
        if to_world is None:
            x, y, _ = TableView.to_world(u, v)
        else:
            x, y = to_world(u, v)[:2] * 1000
        tiles.append(dict(x_mm=round(float(x), 1), y_mm=round(float(y), 1), z_top_mm=TILE_TOP_MM,
                          yaw_deg=round(yaw, 1), size_mm=[round(float(long_), 1), round(float(short), 1)],
                          fill=round(float(fill), 2), view_px=[round(float(u), 1), round(float(v), 1)],
                          box_view=cv2.boxPoints(((u, v), (w, h), ang)).tolist()))
    tiles.sort(key=lambda t: -t["fill"])
    return tiles, cand


def draw(top, tiles):
    out = top.copy()
    for k, t in enumerate(tiles):
        box = np.int32(np.round(t["box_view"]))
        cv2.polylines(out, [box], True, (0, 0, 255), 2)
        u, v = map(int, t["view_px"])
        cv2.circle(out, (u, v), 3, (0, 0, 255), -1)
        cv2.putText(out, f"#{k} ({t['x_mm']:.0f},{t['y_mm']:.0f}) {t['yaw_deg']:+.0f}deg", (u + 12, v - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1, cv2.LINE_AA)
    c = HALF
    cv2.arrowedLine(out, (c, c), (c, c - 60), (0, 0, 200), 2)
    cv2.putText(out, "+X", (c + 4, c - 62), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 200), 1)
    cv2.arrowedLine(out, (c, c), (c - 60, c), (0, 160, 0), 2)
    cv2.putText(out, "+Y", (c - 82, c - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 160, 0), 1)
    return out


def grab():
    from d435i_preview import capture, find_d435i_stream, read_frame
    with capture(find_d435i_stream("RGB"), (1280, 720), "yuyv422", "bgr24") as s:
        for _ in range(10):
            frame = np.ascontiguousarray(read_frame(s, (720, 1280, 3), "uint8", "RGB"))
    return frame


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image", type=Path, help="Use a saved overhead frame instead of the camera")
    ap.add_argument("--live", action="store_true", help="Keep detecting from the camera; q to quit")
    ap.add_argument("--out", type=Path, default=ROOT / "outputs/tile_detect")
    a = ap.parse_args()
    view = TableView()
    a.out.mkdir(parents=True, exist_ok=True)
    if a.live:
        from d435i_preview import capture, find_d435i_stream, read_frame
        with capture(find_d435i_stream("RGB"), (1280, 720), "yuyv422", "bgr24") as s:
            while True:
                frame = np.ascontiguousarray(read_frame(s, (720, 1280, 3), "uint8", "RGB"))
                top = view.warp(frame)
                tiles, _ = detect(top)
                cv2.imshow("tiles (top-down, 1 mm/px)", draw(top, tiles))
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    break
        cv2.destroyAllWindows()
        return
    frame = cv2.imread(str(a.image)) if a.image else grab()
    top = view.warp(frame)
    tiles, cand = detect(top)
    cv2.imwrite(str(a.out / "detect_topdown.png"), draw(top, tiles))
    cv2.imwrite(str(a.out / "detect_candidates.png"), cand * 255)
    if not tiles:
        print("No tile found.")
    for k, t in enumerate(tiles):
        print(f"tile #{k}: centre ({t['x_mm']:.1f}, {t['y_mm']:.1f}) mm, top {t['z_top_mm']:.0f} mm, "
              f"long axis {t['yaw_deg']:+.1f} deg from +X, size {t['size_mm'][0]:.0f} x {t['size_mm'][1]:.0f} mm")
    (a.out / "tiles.json").write_text(json.dumps([{k: v for k, v in t.items() if k != "box_view"} for t in tiles], indent=1) + "\n")


if __name__ == "__main__":
    main()
