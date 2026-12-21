"""Dashboard side of the overhead perception: D435i + MoGe-2 fused height map and SAM 3 tile outlines.

The queued GPU job (scripts/live_yolo.py with scripts/live_perception.py) sends, every 2 s or so, MoGe-2's depth and
SAM 3's tile outlines for one RGB frame it received from this dashboard. Overhead.sent() remembers the D435i depth
frame captured with each RGB frame we hand out, so the fusion always pairs MoGe-2 with the D435i depth of the same
moment. The fusion runs on the CPU in a background thread (about 0.7 s) and never blocks the socket.

How the result is used (estimate(), the only entry point for planning code):
  1. The fused depth inside the slot is the main answer. The D435i alone (scripts/stack_height) is the cross-check,
     and the answer where the fused depth is unsure or older than FRESH_S.
  2. SAM 3 checks it where no arm covers the slot (a tile it misses does not outvote two agreeing depths): each outline is fitted with a real tile (scripts/tile_fit), which names
     its slot and layer. SAM alone names the count where both depths are unsure.
  3. Any two sources that contradict each other refuse the pick (row["conflict"]), with both readings in the reason.
  Slots under an arm or its cloth are not judged by SAM (visible_slots): half a tile can not be fitted.
  The fitted centre is not used to aim: it sat about 4 mm toward the camera of what the wrist camera measured.
Measured 2026-12-16 (calib_logs/moge_test): 696 hand labelled slots, D435i 689 decided, fused 695, none wrong (only
empty and two-tile slots labelled). On saved pictures of real runs the fit named W04 as one tile in every run where
planning had read two, and W06 as empty where the D435i had read one tile (run 20261216-162501).

Read only: no motors and no cameras (frames come from the dashboard's own feeds).
"""

import base64
import collections
import threading
import time

import cv2
import numpy as np

from scripts import depth_fusion, stack_height, tile_fit
from scripts.live_perception import unpack_depth

FRESH_S = 6.0            # a fused answer from an RGB frame older than this is not used for planning
PAIR_SKEW_S = 0.08       # D435i depth must be this close in time to the RGB frame MoGe-2 saw
RING = 40                # RGB frames remembered (with their depth) until the worker's answer comes back
SAM_SNAP_MM = (11.0, 12.0)   # a fitted tile farther than this (along, across the wall) names no slot
HIDING_MM = 45.0         # something this high above the table over a slot (an arm, its cloth) hides it
HIDDEN_SHARE = 0.08      # a slot with more of its tile area covered than this is not judged by SAM
FUSED_CONFIDENCE = 0.6

_active = {}


def attach(check, overhead):
    _active[id(check)] = overhead


def detach(check):
    _active.pop(id(check), None)


def active(check):
    return _active.get(id(check))


def estimate(check, image, depth):
    """scripts/stack_height answer for every wall slot, with the fused depth's second opinion when one is fresh."""
    rows = stack_height.for_check(check).estimate(image, depth)
    ov = active(check)
    return ov.second_opinion(rows) if ov is not None else rows


def _name(n):
    return {0: "is empty", 1: "has one tile", 2: "has two tiles"}[n]


LAYER = {None: None, 0: None, 1: "lower", 2: "upper"}


def second_opinion(rows, fused, age_s, sam=None):
    """New {slot: row} from stack_height rows, fused {slot: (count or None, why, mm)} and sam {slot: (count or None,
    details)} for the slots SAM 3 can judge (count 0: no tile there, None: can not tell). Never mutates rows."""
    out = {}
    for k, row in rows.items():
        n, why, mm = fused.get(k, (None, "no reading", None))
        d, said = row.get("height"), row["reason"].removeprefix(k + " ")
        row = dict(row, d435_height=d, d435_mm=row.get("depth_mm"), fused_height=n, fused_mm=mm,
                   fused_age_s=round(age_s, 1), conflict=False)
        s, details = (None, None) if sam is None or k not in sam else sam[k]
        row["sam_height"], row["sam"] = s, details
        if s == 0 and n is not None and n == d:
            s = None      # a missing outline is weak evidence: it does not outvote two depth readings that agree
        claims = [(name, v) for name, v in (("fused depth", n), ("D435i", d), ("SAM 3", s)) if v is not None]
        if len({v for _, v in claims}) > 1:
            row.update(height=None, confidence=0.3, offset_mm=None, top_layer=None, conflict=True,
                       reason=f"{k} unclear: " + ", ".join(f"{name} says it {_name(v)}" for name, v in claims))
        elif claims and (n is not None or d is not None or s):
            v = claims[0][1]
            names = [name for name, _ in claims]
            detail = why if n is not None else said if d is not None else f"height {details['top_mm']:.0f} mm"
            row.update(height=v, top_layer=LAYER[v], confidence=0.95 if len(names) > 1 else FUSED_CONFIDENCE,
                       reason=f"{k} {_name(v)} ({' + '.join(names)}: {detail})")
            if n is not None:
                row["depth_mm"] = mm
            if v != d:
                row["offset_mm"] = None
        else:
            row["reason"] = f"{row['reason']} · fused depth: {why}"
        out[k] = row
    return out


def nearest(xy, slots):
    k, c = min(slots.items(), key=lambda kv: np.hypot(*(np.asarray(kv[1]) - xy)))
    off = np.asarray(xy) - c
    if abs(off[0]) > SAM_SNAP_MM[0] or abs(off[1]) > SAM_SNAP_MM[1]:
        return None, None
    return k, off.round(1).tolist()


def near_wall(uv, reg, z=21.0, band=32.0):
    """The outline's middle lies within band mm of a wall line (at mid stack height): worth fitting."""
    ray = np.array([(uv[0] - reg.K[0, 2]) / reg.K[0, 0], (uv[1] - reg.K[1, 2]) / reg.K[1, 1], 1.0]) @ reg.R
    y = reg.eye[1] + ray[1] * (z - reg.eye[2]) / ray[2]
    return abs(abs(y) - 185.0) < band


def visible_slots(slots, reg, height):
    """Wall slots SAM can judge: no arm or cloth over the place where one or two tiles would show."""
    out = []
    for k, (x, y) in slots.items():
        pts = [[x + a * 11, y + b * 15, z] for a in (1, -1) for b in (1, -1) for z in (0, 28)]
        uv = reg.project(pts)
        if (uv < 0).any() or (uv[:, 0] >= height.shape[1]).any() or (uv[:, 1] >= height.shape[0]).any():
            continue
        mask = np.zeros(height.shape, np.uint8)
        cv2.fillConvexPoly(mask, cv2.convexHull(uv.astype(np.float32)).round().astype(np.int32), 1)
        h = height[mask > 0]
        if np.mean(~np.isfinite(h) | (h > HIDING_MM)) <= HIDDEN_SHARE:
            out.append(k)
    return out


def sam_counts(tiles, slots):
    """{slot: (0, 1, 2 or None, best fitted tile or None)} for the slots SAM 3 can judge."""
    out = {}
    for k in slots:
        best = max((t for t in tiles if t["slot"] == k), key=lambda t: t["iou"], default=None)
        if best is not None:
            out[k] = (best["layers"], {a: best[a] for a in ("iou", "top_mm", "offset_mm", "yaw_deg")})
        else:
            out[k] = (None if any(k in t["maybe"] for t in tiles) else 0, None)
    return out


def colour_heights(h, lo=-2.0, hi=34.0):
    """Height map (mm) -> BGR picture: dark blue at the table, yellow at two tiles, black where unknown."""
    a = np.clip((np.nan_to_num(h, nan=lo) - lo) / (hi - lo), 0, 1)
    img = cv2.applyColorMap((a * 255).astype(np.uint8), cv2.COLORMAP_VIRIDIS)
    img[~np.isfinite(h)] = 0
    return img


def _jpeg(img, width=640, quality=80):
    if img.shape[1] != width:
        img = cv2.resize(img, (width, round(img.shape[0] * width / img.shape[1])), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return base64.b64encode(buf).decode("ascii") if ok else None


class Overhead:
    def __init__(self, check, depth_feed):
        self.check, self.depth_feed = check, depth_feed
        self.ring = collections.deque(maxlen=RING)
        self.detections = collections.deque(maxlen=RING)
        self.lock = threading.Lock()
        self.busy = False
        self.latest = None
        self.error = None
        self.worker_status = None
        self.received_count = self.dropped = 0
        self._fusion = (None, None)
        self._view = (None, None)

    # socket side (called from scripts/live_yolo.Exchange, must stay fast) ------------------------------------
    def sent(self, stamp, frame, t):
        depth = None
        depth_ns = None
        if self.depth_feed is not None:
            frames = self.depth_feed.recent() if hasattr(self.depth_feed, "recent") else [self.depth_feed.get()]
            best = min(((abs(td - t), d, td) for d, td in frames if d is not None), default=None, key=lambda x: x[0])
            if best is not None and best[0] <= PAIR_SKEW_S:
                depth = best[1]
                depth_ns = round(best[2] * 1e9)
        with self.lock:
            self.ring.append((stamp, frame, depth, depth_ns))

    def detected(self, row):
        # Keep only numeric evidence. The queued worker can return fusion several frames later.
        with self.lock:
            self.detections.append({k: row.get(k) for k in ("stamp", "pose_sha256", "weights", "boxes")})

    def received(self, perception):
        self.worker_status = perception.get("status")
        with self.lock:
            self.received_count += 1
            if self.busy:
                self.dropped += 1
                return
            item = next((x for x in self.ring if x[0] == perception.get("stamp")), None)
            if item is None:
                self.error = "the RGB frame MoGe-2 used is no longer remembered"
                return
            self.busy = True
        threading.Thread(target=self._compute, args=(item, perception), daemon=True, name="fusion").start()

    # background --------------------------------------------------------------------------------------------
    def _compute(self, item, perception):
        try:
            result = self.compute(item[:3], perception)
            result.update(depth=item[2], depth_ns=item[3])
            with self.lock:
                self.latest, self.error = result, None
        except Exception as exc:  # noqa: BLE001  shown on the page, planning falls back to the D435i alone
            with self.lock:
                self.error = f"{type(exc).__name__}: {exc}"
        finally:
            with self.lock:
                self.busy = False

    def fusion_for(self, reg):
        key, fusion = self._fusion
        if key is not reg:
            fusion = depth_fusion.Fusion(self.check, reg)
            self._fusion = (reg, fusion)
        return fusion

    def compute(self, item, perception, *, registration=None):
        stamp, rgb, depth = item
        t0 = time.monotonic()
        if registration is None:
            est = stack_height.for_check(self.check)
            if est.reg is None or est.places is None:
                est.estimate(rgb, depth)
            reg, places = est.reg, est.places
            slots = {p.key: p.xy for p in places if p.wall}
        else:
            # Offline review can seek in either direction. Never reuse a later frame's fit.
            reg = registration
            slots = {k: reg.printed(p) for k, p, *_ in stack_height._cells() if k in stack_height.SIDE_SLOTS}
        out = dict(stamp=stamp, time=stamp / 1e9, rgb=rgb,   # time: when the frame was taken (monotonic s)
                   tiles_raw=perception.get("tiles") or [],
                   moge_ms=perception.get("moge_ms"), sam_ms=perception.get("sam_ms"),
                   notes=[v for v in (perception.get("moge_error"), perception.get("sam_error")) if v])
        fusion = self.fusion_for(reg)
        maps = dict(d435=None, moge=None, fused=None)
        counts = {}
        if depth is None:
            out["notes"].append("no D435i depth frame within 80 ms of the RGB frame: nothing fused")
        else:
            maps["d435"] = fusion.d435(depth)
        if "moge" in perception and maps["d435"] is not None:
            z = unpack_depth(perception["moge"])
            paper = fusion.paper(rgb, maps["d435"])
            maps["moge"] = fusion.moge(z, paper)
            maps["fused"] = fusion.fuse(maps["d435"], maps["moge"])
            for k, top in fusion.tops(maps["fused"], slots).items():
                n, why = stack_height.depth_count(top)
                counts[k] = (n, why, None if top[0] is None else round(top[0], 1))
        tiles = [] if maps["fused"] is None else self._tiles(out["tiles_raw"], maps["fused"], reg, slots)
        sam = None
        if maps["fused"] is not None and "tiles" in perception:
            sam = sam_counts(tiles, visible_slots(slots, reg, maps["fused"]))
        out.update(maps=maps, counts=counts, tiles=tiles, sam=sam, registration=reg)
        out["fusion_ms"] = round(1000 * (time.monotonic() - t0))
        return out

    def _tiles(self, raw, fused, reg, slots):
        """SAM outlines of the judged walls -> fitted tile (scripts/tile_fit), its slot and offset from the slot."""
        rows = []
        for t in raw:
            if not near_wall(np.mean(t["poly"], 0), reg):
                continue
            f = tile_fit.place(t["poly"], reg, fused)
            row = dict(f, side=t["side"], score=t.get("score"), slot=None, maybe=[],
                       pixel=np.mean(t["poly"], 0).round().astype(int).tolist())
            if f["layers"]:
                row["slot"], row["offset_mm"] = nearest(f["xy"], slots)
            else:
                row["maybe"] = [k for k in (nearest(xy, slots)[0] for xy in f["could_be"]) if k]
            row.pop("could_be")
            rows.append(row)
        return rows

    # readers -----------------------------------------------------------------------------------------------
    def fresh(self):
        with self.lock:
            r = self.latest
        if r is None or not r["counts"]:
            return None
        age = time.monotonic() - r["time"]
        return (r, age) if 0 <= age < FRESH_S else None

    def second_opinion(self, rows):
        f = self.fresh()
        return rows if f is None else second_opinion(rows, f[0]["counts"], f[1], f[0].get("sam"))

    def view(self):
        """JSON for the dashboard's "perception" route (pictures are made once per result)."""
        with self.lock:
            r, error, busy = self.latest, self.error, self.busy
            base = dict(error=error, busy=busy, received=self.received_count, dropped=self.dropped,
                        worker=self.worker_status)
        if r is None:
            base["state"] = "waiting" if error is None else "error"
            return base
        key, pictures = self._view
        if key is not r:
            pictures = self._pictures(r)
            self._view = (r, pictures)
        slots = [dict(slot=k, fused_height=n, fused_mm=mm, why=why, sam_height=(r["sam"] or {}).get(k, (None,))[0])
                 for k, (n, why, mm) in sorted(r["counts"].items())]
        return dict(base, state="ready", age_s=round(time.monotonic() - r["time"], 1), fresh_s=FRESH_S,
                    moge_ms=r["moge_ms"], sam_ms=r["sam_ms"], fusion_ms=r["fusion_ms"], notes=r["notes"],
                    slots=slots, tiles=r["tiles"], **pictures)

    def _pictures(self, r):
        out = {k: (None if r["maps"][k] is None else _jpeg(colour_heights(r["maps"][k]))) for k in r["maps"]}
        img = r["rgb"].copy()
        for t in r["tiles_raw"]:
            cv2.polylines(img, [np.asarray(t["poly"], np.int32)], True, (255, 120, 255), 2)
        for t in r["tiles"]:
            if t.get("slot"):
                cv2.putText(img, f"{t['slot']} x{t['layers']}", (t["pixel"][0] - 18, t["pixel"][1] + 4), 0, 0.36,
                            (255, 255, 255), 1, cv2.LINE_AA)
        out["sam"] = _jpeg(img, width=960, quality=82)
        return {f"{k}_jpeg": v for k, v in out.items()}
