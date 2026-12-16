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
  5. A discard that vanishes stays pending. The table (inside the discard area or not) is searched for
     the claimer's meld: new tiles close together that form a pong, kong or chi with it. Then it becomes
     "taken" followed by {"event": "meld", "kind": ..., "seat": <claimer>, "from": <discarder>, "tiles": [...]}
     and those tiles are not discards. The meld's owner is the table edge its row runs along. A pending
     tile that reappears in place was a detection dropout and gives no event. One with no meld after
     --claim-steps settled changes becomes "taken" with "meld_seen": false, and if it shows up again
     later in place, {"event": "back"} cancels that. The meld may have been laid before the discard
     was taken (the claimer often exposes its own tiles first), so everything new since the discard counts.
     A pong that later gets a fourth copy beside it is reported again as a kong with "upgrade": true.
  With --zones, a JSON file of discard and meld areas per seat (image pixels or table mm) replaces the
  table quarters: a tile belongs to a seat only inside exactly one zone, and tiles outside every zone
  (hands, walls, the robot's rack) are ignored.
  6. With --first, the expected seat follows turn order (hubot -> right -> across -> left). An event
     from any other seat is flagged "expected": <seat>, so the game logic can ask a helper. After a
     meld the claimer is expected next. While a claim is pending without a meld, a discard from an
     unexpected seat is accepted and marked "after_claim".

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
ap.add_argument('--model', default=os.path.join(HERE, 'weights', 'hubot_with_real3_1280.pt'))
ap.add_argument('--pose', default=os.path.join(REPO, 'configs', 'd435i_marker_pose.json'))
ap.add_argument('--tile-top-mm', type=float, default=15.0, help='height of a flat tile face above the table')
ap.add_argument('--discard-max-mm', type=float, default=200, help='discard area: tiles closer to the centre than this, '
                'measured along the seat direction. Hands and walls sit further out')
ap.add_argument('--match-mm', type=float, default=15, help='a tile that moved less than this is the same tile')
ap.add_argument('--moved-mm', type=float, default=50, help='a vanished tile that reappears this close, same seat and class, was only nudged')
ap.add_argument('--meld-spread-mm', type=float, default=60, help='meld tiles lie within this of their centre')
ap.add_argument('--claim-steps', type=int, default=4, help='settled changes to wait for a vanished tile\'s meld or return')
ap.add_argument('--settle', type=int, default=8, help='frames the table must stay unchanged before it is read')
ap.add_argument('--conf', type=float, default=0.5)
ap.add_argument('--imgsz', type=int, default=1280)
ap.add_argument('--exclude', type=float, nargs=4, action='append', metavar=('X0', 'X1', 'Y0', 'Y1'), default=[],
                help='table-frame mm box to ignore, e.g. where HuBot keeps its own upright hand. Repeatable')
ap.add_argument('--zones', help='JSON list of {"seat": 0-3, "kind": "discard"|"meld", "box": [left, top, right, bottom]} in '
                'image pixels (the format of claim_observation.py) or "box_mm": [x_min, y_min, x_max, y_max] in table mm. '
                'Seat 0 is HuBot, then right, across, left. Replaces the table quarters; tiles outside every zone are ignored')
ap.add_argument('--first', choices=ORDER, help='seat that discards first; turns on the turn-order check')
ap.add_argument('--log', help='append events as JSON lines')
ap.add_argument('--show', action='store_true', help='draw a window (default on for --camera)')
a = ap.parse_args()


def load_zones(path):
    raw = json.load(open(path, encoding='utf8'))
    raw = raw['zones'] if isinstance(raw, dict) else raw
    zones = []
    for z in raw:
        seat = ORDER[z['seat']] if isinstance(z['seat'], int) else z['seat']
        if seat not in ORDER or z['kind'] not in ('discard', 'meld') or ('box' in z) == ('box_mm' in z):
            raise ValueError(f'bad zone {z}: needs seat 0-3 or a seat name, kind discard/meld, and box or box_mm')
        zones.append({'seat': seat, 'kind': z['kind'], 'px': 'box' in z, 'box': [float(v) for v in z.get('box', z.get('box_mm'))]})
    return zones


ZONES = load_zones(a.zones) if a.zones else None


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
    uv = np.c_[(b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2]
    xy = plane.to_table_mm(uv, a.tile_top_mm)
    tiles = []
    for c, s, p, q in zip(r.boxes.cls.int().tolist(), r.boxes.conf.tolist(), xy, uv):
        seat, depth = seat_of(p)
        excluded = any(x0 <= p[0] <= x1 and y0 <= p[1] <= y1 for x0, x1, y0, y1 in a.exclude)
        zone = None
        if ZONES is not None:                  # a tile belongs to a seat only inside exactly one zone
            inside = [z for z in ZONES if (z['box'][0] <= (q if z['px'] else p)[0] < z['box'][2]
                                           and z['box'][1] <= (q if z['px'] else p)[1] < z['box'][3])]
            if len(inside) == 1:
                zone, seat = inside[0]['kind'], inside[0]['seat']
            excluded = excluded or zone is None
            in_area = zone == 'discard' and not excluded
        else:
            in_area = depth <= a.discard_max_mm and not excluded
        tiles.append({'tile': NAMES[c], 'xy': p, 'conf': s, 'seat': seat, 'excluded': excluded, 'zone': zone,
                      'discard_area': in_area})
    return tiles, r


def meld_seat(group, discarder):
    """Owner of a meld. A meld is laid as a row parallel to its owner's table edge, so the row direction
    picks the axis and the side of the table picks the seat. This still works in a corner, where the
    quarter of the centre is ambiguous. Falls back to the quarters for a short or unclear row."""
    if all(t.get('zone') == 'meld' for t in group):                # zones say whose meld area it is
        seats = [t['seat'] for t in group]
        return max(set(seats), key=seats.count)
    xy = np.array([t['xy'] for t in group], float)
    c = xy.mean(axis=0)
    if len(xy) >= 2:
        ext = xy.max(axis=0) - xy.min(axis=0)
        if max(ext) >= 1.5 * min(ext) and max(ext) > 20:          # a clear row
            if ext[0] >= ext[1]:                                   # row along X: right (-Y) or left (+Y)
                seat = 'left' if c[1] > 0 else 'right'
            else:                                                  # row along Y: hubot (-X) or across (+X)
                seat = 'across' if c[0] > 0 else 'hubot'
            if seat != discarder:
                return seat
    seats = [seat_of(p)[0] for p in xy if seat_of(p)[0] != discarder] or [seat_of(c)[0]]
    return max(set(seats), key=seats.count)


def find_meld(tile, appeared):
    """Tiles among `appeared` that form a pong, kong or chi with the claimed `tile`, or None.

    The claimed tile itself usually shows up again in the meld, so a pong is 2 or more new tiles of the
    same class (3 seen, or 2 if one is hidden), a kong 4, and a chi a run of three in the claimed tile's
    suit that includes it. The meld tiles must lie close together.
    """
    def tight(group):
        c = np.mean([t['xy'] for t in group], axis=0)
        return all(np.linalg.norm(t['xy'] - c) <= a.meld_spread_mm for t in group)
    same = sorted((t for t in appeared if t['tile'] == tile), key=lambda t: -t['conf'])[:4]
    if len(same) >= 2 and tight(same):
        return ('kong' if len(same) == 4 else 'pong'), same
    if tile[1] in 'mps':
        n, suit = int(tile[0]), tile[1]
        by = {}
        for t in sorted(appeared, key=lambda t: t['conf']):
            if t['tile'][1] == suit:
                by[int(t['tile'][0])] = t
        for run in ((n - 2, n - 1, n), (n - 1, n, n + 1), (n, n + 1, n + 2)):
            others = [by[k] for k in run if k != n and k in by]
            if len(others) == 2:
                group = others + ([by[n]] if n in by else [])
                if tight(group):
                    return 'chi', group
    return None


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
    committed_all = None      # last settled table, every tile outside --exclude (melds may lie outside the area)
    claims = []               # discards that vanished and whose meld has not been seen yet
    melds = []                # pongs seen so far, watched for a fourth tile (kong)
    used = []                 # positions of tiles already counted in a meld
    history = []              # every discard with the table as it was just before it
    missing = []              # tiles reported "taken" with no meld: if one reappears, it is reported "back"
    candidate, still = None, 0
    marker_tries = 0

    def emit(ev):
        line = json.dumps(ev, ensure_ascii=False)
        print(line)
        if log:
            log.write(line + '\n'); log.flush()

    for name, frame in frames():
        if plane.source == 'json' and marker_tries < 30:          # use the live marker while it is uncovered
            marker_tries += 1
            if plane.try_marker(frame):
                print(f'camera pose from marker in {name}', file=sys.stderr)
        tiles, r = detect(model, plane, frame)
        area = [t for t in tiles if t['discard_area']]
        visible = [t for t in tiles if not t['excluded']]

        # settle: the same discard-area tiles, in the same places, for settle_needed frames
        # while a claim is pending, the claimer's meld may land outside the discard area: watch every tile then
        watch = visible if claims else area
        if candidate is not None:
            m, lost, extra = match(candidate, watch, same_class=False)  # class flicker alone does not reset
            still = still + 1 if not lost and not extra else 1
        else:
            still = 1
        candidate = watch

        if still == settle_needed:
            if committed is None:
                committed, committed_all = area, visible
                print(f'{name}: start with {len(area)} tiles in the discard area', file=sys.stderr)
            else:
                _, gone, new = match(committed, area)
                # a tile that stayed put but changed class is a misread, not a discard: keep the new reading quietly
                old_gone, old_new = gone, new
                still_there, gone, new = match(gone, new, same_class=False)
                for i, j in still_there:
                    print(f"{name}: misread at {np.round(old_new[j]['xy']).astype(int).tolist()} mm, "
                          f"{old_gone[i]['tile']} -> {old_new[j]['tile']} (no event)", file=sys.stderr)
                base = lambda t, kind: {'time': round(time.time(), 2), 'frame': name, 'event': kind, 'seat': t['seat'],
                                        'tile': t['tile'], 'xy_mm': [round(float(v)) for v in t['xy']],
                                        'conf': round(t['conf'], 2)}
                # 0. a pong that now has a fourth copy next to it became a kong
                for md in melds:
                    if md['kind'] != 'pong':
                        continue
                    near = [t for t in visible if t['tile'] == md['tile'] and np.linalg.norm(t['xy'] - md['xy']) <= 1.5 * a.meld_spread_mm
                            and (ZONES is None or (t['zone'] == 'meld' and t['seat'] == md['seat']))]
                    if len(near) >= 4:
                        md['kind'] = 'kong'
                        emit({'time': round(time.time(), 2), 'frame': name, 'event': 'meld', 'kind': 'kong', 'upgrade': True,
                              'seat': md['seat'], 'tile': md['tile'], 'tiles': [md['tile']] * 4,
                              'xy_mm': [round(float(v)) for v in md['xy']]})
                        new = [t for t in new if not any(t is n for n in near)]
                # 1. a discard that vanished was claimed (chi, pong, kong), or the detector lost it for a while.
                #    It stays pending until its meld shows up, it reappears in place, or --claim-steps pass.
                for t in gone:
                    # the table as it was when this tile was discarded (found by seat and place, as dropouts
                    # and misreads replace the detection), so a meld laid out before the tile was taken still counts
                    h = [h for h in history if h['seat'] == t['seat'] and np.linalg.norm(h['xy'] - t['xy']) <= a.moved_mm]
                    claims.append({'t': t, 'before': h[-1]['before'] if h else committed_all, 'age': 0})
                for c in list(claims):
                    back = [n for n in new if n['tile'] == c['t']['tile'] and n['seat'] == c['t']['seat']
                            and np.linalg.norm(n['xy'] - c['t']['xy']) <= a.moved_mm]
                    if back:                                       # a detection dropout, or the tile was nudged
                        print(f"{name}: {c['t']['tile']} at {np.round(c['t']['xy']).astype(int).tolist()} mm is back"
                              f" at {np.round(back[0]['xy']).astype(int).tolist()} mm (no event)", file=sys.stderr)
                        new = [n for n in new if n is not back[0]]; claims = [x for x in claims if x is not c]
                for l_ in list(missing):                              # an earlier "taken" was a long dropout after all
                    back = [n for n in new if n['tile'] == l_['tile'] and n['seat'] == l_['seat']
                            and np.linalg.norm(n['xy'] - l_['xy']) <= a.moved_mm]
                    if back:
                        emit(base(back[0], 'back'))
                        new = [n for n in new if n is not back[0]]; missing = [x for x in missing if x is not l_]
                # 2. look for the claimer's meld anywhere on the table, newest claim first
                for c in sorted(claims, key=lambda c: c['age']):
                    _, _, appeared = match(c['before'], visible)     # everything new since that tile was discarded
                    appeared = [t for t in appeared if all(np.linalg.norm(t['xy'] - u) > a.match_mm for u in used)]
                    if ZONES is not None:
                        appeared = [t for t in appeared if t['zone'] == 'meld']
                    found = find_meld(c['t']['tile'], appeared)
                    if not found:
                        continue
                    kind, group = found
                    seat = meld_seat(group, c['t']['seat'])
                    if seat == c['t']['seat']:                     # nobody claims their own discard
                        continue
                    emit(base(c['t'], 'taken'))
                    emit({'time': round(time.time(), 2), 'frame': name, 'event': 'meld', 'kind': kind, 'seat': seat,
                          'tile': c['t']['tile'], 'from': c['t']['seat'], 'tiles': [t['tile'] for t in group],
                          'xy_mm': [round(float(v)) for v in np.mean([t['xy'] for t in group], axis=0)]})
                    new = [t for t in new if not any(t is g for g in group)]
                    used += [t['xy'] for t in group]
                    if kind == 'pong':
                        melds.append({'seat': seat, 'tile': c['t']['tile'],
                                      'xy': np.mean([t['xy'] for t in group], axis=0), 'kind': 'pong'})
                    if expected:
                        expected = seat                            # the claimer discards next
                    claims = [x for x in claims if x is not c]
                    break
                # 3. discards
                if len(new) > 1:
                    print(f'{name}: {len(new)} new tiles at once; only one discard per turn is expected', file=sys.stderr)
                for t in new:
                    history.append({'seat': t['seat'], 'xy': t['xy'], 'before': committed_all})
                    ev = base(t, 'discard')
                    if expected and t['seat'] != expected:
                        if claims:                                 # a claim whose meld was not seen: any seat may discard
                            ev['after_claim'] = True
                        else:
                            ev['expected'] = expected
                    if expected:
                        expected = ORDER[(ORDER.index(t['seat']) + 1) % 4]
                    emit(ev)
                # 4. claims with no meld and no return after --claim-steps settled changes
                for c in list(claims):
                    c['age'] += 1
                    if c['age'] > a.claim_steps:
                        ev = base(c['t'], 'taken'); ev['meld_seen'] = False
                        emit(ev); claims = [x for x in claims if x is not c]; missing.append(c['t'])
                committed, committed_all = area, visible

        if show:
            out = r.plot(line_width=1, font_size=8)
            cv2.putText(out, f'settled {min(still, settle_needed)}/{settle_needed}  discard area {len(area)}  pose {plane.source}'
                        + (f'  next: {expected}' if expected else ''), (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.imshow('discard watch', out)
            if (cv2.waitKey(0 if a.images else 1) & 0xFF) == 27:
                break
    for c in claims:                                             # end of input: report what is still pending
        emit({'time': round(time.time(), 2), 'frame': 'end', 'event': 'taken', 'seat': c['t']['seat'], 'tile': c['t']['tile'],
              'xy_mm': [round(float(v)) for v in c['t']['xy']], 'conf': round(c['t']['conf'], 2), 'meld_seen': False})
    if log:
        log.close()


if __name__ == '__main__':
    main()
