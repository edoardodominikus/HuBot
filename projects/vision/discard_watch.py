"""Who discarded which tile: watch the overhead camera and report discard events.

    python discard_watch.py --camera 0                              # live, with a window
    python discard_watch.py --images path/to/frames                 # offline: each image is one settled table
    python discard_watch.py --video clip.mp4 --log events.jsonl

How it works
  1. The tile detector finds every face-up tile in a frame.
  2. Each box centre is mapped to the table frame in mm, on the plane of a flat tile's top face.
     It uses the same frame as scripts/detect_tile.py: +X away from HuBot, +Y to HuBot's left.
     The camera pose comes from the ArUco marker (ID 0) when it is visible in the first frames,
     otherwise from configs/d435i_marker_pose.json.
  3. Hands and arms make detections flicker while a tile is being placed, so the table is read only
     once it has settled: the same tiles, in the same places, for --settle consecutive frames.
  4. Each settled table is compared with the previous one. A tile that is new in the discard area
     becomes {"event": "discard", "seat": ..., "tile": ...}. The seat is the table quarter the tile
     landed in, using the corner-to-corner diagonals (the lines drawn on the table).
     A tile that vanished from the discard area becomes "taken", which is a claim (chi, pong, kong)
     or a missed detection.
  5. With --first, the expected seat follows turn order (hubot -> right -> across -> left). An event
     from any other seat is flagged "expected": <seat>, so the game logic can ask a helper.

This needs every player to discard in front of their own seat. If discards go to the middle of the
table, the position says nothing about the player, so the turn order must decide.
"""
import argparse, glob, json, os, sys, time
import cv2
import numpy as np
from ultralytics import YOLO

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
NAMES = [f'{i}{s}' for s in 'mps' for i in range(1, 10)] + [f'{i}z' for i in range(1, 8)] + [f'{i}f' for i in range(1, 9)]
SEATS = {'hubot': (-1, 0), 'right': (0, -1), 'across': (1, 0), 'left': (0, 1)}   # unit directions in the table frame
ORDER = ['hubot', 'right', 'across', 'left']                                     # play passes to the right

ap = argparse.ArgumentParser(description='Report which seat discarded which tile.')
src = ap.add_mutually_exclusive_group(required=True)
src.add_argument('--camera', type=int)
src.add_argument('--video')
src.add_argument('--images', help='folder of frames, sorted by name, each one already settled')
ap.add_argument('--model', default=os.path.join(HERE, 'weights', 'hubot_with_real2.pt'))
ap.add_argument('--pose', default=os.path.join(REPO, 'configs', 'd435i_marker_pose.json'))
ap.add_argument('--tile-top-mm', type=float, default=15.0, help='height of a flat tile face above the table')
ap.add_argument('--discard-max-mm', type=float, default=200, help='discard area: tiles closer to the centre than this, '
                'measured along the seat direction. Hands and walls sit further out')
ap.add_argument('--match-mm', type=float, default=15, help='a tile that moved less than this is the same tile')
ap.add_argument('--settle', type=int, default=8, help='frames the table must stay unchanged before it is read')
ap.add_argument('--conf', type=float, default=0.5)
ap.add_argument('--imgsz', type=int, default=1280)
ap.add_argument('--exclude', type=float, nargs=4, action='append', metavar=('X0', 'X1', 'Y0', 'Y1'), default=[],
                help='table-frame mm box to ignore, e.g. where HuBot keeps its own upright hand. Repeatable')
ap.add_argument('--first', choices=ORDER, help='seat that discards first; turns on the turn-order check')
ap.add_argument('--log', help='append events as JSON lines')
ap.add_argument('--show', action='store_true', help='draw a window (default on for --camera)')
a = ap.parse_args()


class TablePlane:
    """Pixel -> table-frame mm on the plane z = tile top, from the marker pose."""

    def __init__(self, pose_path):
        c = json.load(open(pose_path))
        self.K = np.array(c['camera_matrix'], float)
        self.dist = np.array(c['distortion_coefficients'], float)
        self.marker_mm = c['marker_black_width_mm']
        self.set_pose(np.array(c['marker_to_camera_rotation']), np.array(c['marker_to_camera_translation_m']))
        self.source = 'json'

    def set_pose(self, R, t):
        self.R, self.t = R, t.reshape(3)

    def try_marker(self, frame):
        """Re-estimate the pose from marker ID 0 in this frame. Returns True if it was found."""
        det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50))
        corners, ids, _ = det.detectMarkers(frame)
        if ids is None or np.count_nonzero(ids == 0) != 1:
            return False
        h = self.marker_mm / 2000
        square = np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]])
        img = corners[int(np.flatnonzero(ids.ravel() == 0)[0])].reshape(4, 2)
        ok, rvec, tvec = cv2.solvePnP(square, img, self.K, self.dist, flags=cv2.SOLVEPNP_IPPE_SQUARE)
        if not ok or tvec[2, 0] <= 0:
            return False
        self.set_pose(cv2.Rodrigues(rvec)[0], tvec)
        self.source = 'marker'
        return True

    def to_table_mm(self, uv, z_mm):
        """uv: (N, 2) pixels -> (N, 2) table mm. Marker frame (mx, my) = (-y, x), as in detect_tile.py."""
        uv = np.asarray(uv, np.float64).reshape(-1, 1, 2)
        n = cv2.undistortPoints(uv, self.K, self.dist).reshape(-1, 2)
        rays = self.R.T @ np.c_[n, np.ones(len(n))].T            # ray directions in the marker frame
        origin = -self.R.T @ self.t                               # camera centre in the marker frame
        s = (z_mm / 1000 - origin[2]) / rays[2]
        m = origin[:, None] + rays * s                            # hit points, marker frame, metres
        return np.c_[m[1], -m[0]] * 1000


def seat_of(xy):
    """Seat whose quarter (split by the diagonals) holds xy, and the distance along that seat's direction."""
    best = max(SEATS, key=lambda k: xy[0] * SEATS[k][0] + xy[1] * SEATS[k][1])
    return best, xy[0] * SEATS[best][0] + xy[1] * SEATS[best][1]


def detect(model, plane, frame):
    r = model(frame, imgsz=a.imgsz, conf=a.conf, iou=0.7, agnostic_nms=True, max_det=300, verbose=False)[0]
    if not len(r.boxes):
        return [], r
    b = r.boxes.xyxy.cpu().numpy()
    xy = plane.to_table_mm(np.c_[(b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2], a.tile_top_mm)
    tiles = []
    for c, s, p in zip(r.boxes.cls.int().tolist(), r.boxes.conf.tolist(), xy):
        seat, depth = seat_of(p)
        excluded = any(x0 <= p[0] <= x1 and y0 <= p[1] <= y1 for x0, x1, y0, y1 in a.exclude)
        tiles.append({'tile': NAMES[c], 'xy': p, 'conf': s, 'seat': seat,
                      'discard_area': depth <= a.discard_max_mm and not excluded})
    return tiles, r


def match(old, new, same_class=True):
    """Greedy match by distance (and class). Returns (matched pairs, unmatched old, unmatched new)."""
    pairs = sorted(((np.linalg.norm(o['xy'] - n['xy']), i, j) for i, o in enumerate(old) for j, n in enumerate(new)
                    if o['tile'] == n['tile'] or not same_class), key=lambda x: x[0])
    used_o, used_n, out = set(), set(), []
    for d, i, j in pairs:
        if d > a.match_mm or i in used_o or j in used_n:
            continue
        used_o.add(i); used_n.add(j); out.append((i, j))
    return out, [o for i, o in enumerate(old) if i not in used_o], [n for j, n in enumerate(new) if j not in used_n]


def frames():
    if a.images:
        for p in sorted(glob.glob(os.path.join(a.images, '*.jpg')) + glob.glob(os.path.join(a.images, '*.png'))):
            yield os.path.basename(p), cv2.imread(p)
        return
    cap = cv2.VideoCapture(a.camera if a.camera is not None else a.video)
    if a.camera is not None:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280); cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    i = 0
    while True:
        ok, f = cap.read()
        if not ok:
            return
        i += 1
        yield f'frame{i:06d}', f


def main():
    model = YOLO(a.model)
    plane = TablePlane(a.pose)
    log = open(a.log, 'a', encoding='utf8') if a.log else None
    show = a.show or a.camera is not None
    settle_needed = 1 if a.images else a.settle
    expected = a.first
    committed = None          # last settled table (discard-area tiles only)
    candidate, still = None, 0
    marker_tries = 0

    for name, frame in frames():
        if plane.source == 'json' and marker_tries < 30:          # use the live marker while it is uncovered
            marker_tries += 1
            if plane.try_marker(frame):
                print(f'camera pose from marker in {name}', file=sys.stderr)
        tiles, r = detect(model, plane, frame)
        area = [t for t in tiles if t['discard_area']]

        # settle: the same discard-area tiles, in the same places, for settle_needed frames
        if candidate is not None:
            m, lost, extra = match(candidate, area, same_class=False)   # class flicker alone does not reset
            still = still + 1 if not lost and not extra else 1
        else:
            still = 1
        candidate = area

        if still == settle_needed:
            if committed is None:
                committed = area
                print(f'{name}: start with {len(area)} tiles in the discard area', file=sys.stderr)
            else:
                _, gone, new = match(committed, area)
                # a tile that stayed put but changed class is a misread, not a discard: keep the new reading quietly
                old_gone, old_new = gone, new
                still_there, gone, new = match(gone, new, same_class=False)
                for i, j in still_there:
                    print(f"{name}: misread at {np.round(old_new[j]['xy']).astype(int).tolist()} mm, "
                          f"{old_gone[i]['tile']} -> {old_new[j]['tile']} (no event)", file=sys.stderr)
                if len(new) > 1:
                    print(f'{name}: {len(new)} new tiles at once; only one discard per turn is expected', file=sys.stderr)
                for kind, group in (('discard', new), ('taken', gone)):
                    for t in group:
                        ev = {'time': round(time.time(), 2), 'frame': name, 'event': kind, 'seat': t['seat'],
                              'tile': t['tile'], 'xy_mm': [round(float(v)) for v in t['xy']], 'conf': round(t['conf'], 2)}
                        if kind == 'discard' and expected:
                            if t['seat'] != expected:
                                ev['expected'] = expected
                            expected = ORDER[(ORDER.index(t['seat']) + 1) % 4]
                        line = json.dumps(ev, ensure_ascii=False)
                        print(line)
                        if log:
                            log.write(line + '\n'); log.flush()
                committed = area

        if show:
            out = r.plot(line_width=1, font_size=8)
            cv2.putText(out, f'settled {min(still, settle_needed)}/{settle_needed}  discard area {len(area)}  pose {plane.source}'
                        + (f'  next: {expected}' if expected else ''), (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.imshow('discard watch', out)
            if (cv2.waitKey(0 if a.images else 1) & 0xFF) == 27:
                break
    if log:
        log.close()


if __name__ == '__main__':
    main()
