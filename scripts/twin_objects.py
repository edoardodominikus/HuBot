"""Observation estimates only. This module cannot publish a game event."""

from collections import Counter
from math import dist

import numpy as np

from scripts import stack_height
from scripts.discard_layout import DISCARD_SEATS
from scripts.overhead_perception import second_opinion
from scripts.twin_geometry import raw_cloud


FAR_SLOTS = [f"W{i:02}" for i in range(13, 29)]
FAR_MIN_POINTS = 15  # 2026-12-16: median 25 to 55 native points inside each far slot in the recordings


def far_tops(check, reg, depth, cells):
    """Same as stack_height.depth_tops for the far row (W13 to W28), which that function filters out. Empty slots
    read 0 in the recordings (see the progress file). No recording holds far wall TILES yet, so the one and two
    tile readings use the thresholds measured on the side walls."""
    p = raw_cloud(check, reg, depth, 1)
    p = p[(abs(p[:, 0] - 215) < 25) & (abs(p[:, 2]) < 60)]
    out = {}
    for k in FAR_SLOTS:
        x, y, *_ = cells[k]
        along, across = stack_height.SLOT_HALF_MM
        h = p[(abs(p[:, 0] - x) < across) & (abs(p[:, 1] - y) < along), 2]
        if len(h) < FAR_MIN_POINTS:
            out[k] = (None, len(h), None, None)
        else:
            lo, mid, hi = np.percentile(h, [20, 50, 80])
            out[k] = (float(mid), len(h), float(lo), float(hi))
    return out


def wall_evidence(check, reg, depth, cells, fusion):
    slots = {k: cells[k][:2] for k in stack_height.SIDE_SLOTS}
    if depth is None:
        return {}
    rows = {}
    for k, top in stack_height.depth_tops(check, reg, depth, slots).items():
        count, why = stack_height.depth_count(top)
        rows[k] = dict(
            height=count,
            reason=why,
            depth_mm=top[0],
            samples=top[1],
            p20_p80_mm=top[2:],
            top_layer={1: "lower", 2: "upper"}.get(count),
        )
    if fusion.get("counts"):
        rows = second_opinion(rows, fusion["counts"], 0, fusion.get("sam"))
        for row in rows.values():
            row.pop("fused_age_s")
    for k, top in far_tops(check, reg, depth, cells).items():   # depth only, after the side wall second opinion
        count, why = stack_height.depth_count(top)
        rows[k] = dict(
            height=count,
            reason=why,
            depth_mm=top[0],
            samples=top[1],
            p20_p80_mm=top[2:],
            top_layer={1: "lower", 2: "upper"}.get(count),
        )
    for tile in fusion.get("tiles", []):
        k = tile.get("slot")
        if k in rows and tile["iou"] > rows[k].get("fit", {}).get("iou", 0):
            rows[k]["fit"] = tile
    return rows


def observations(check, reg, depth, cells, boxes):
    """Associate only unambiguous image detections. A pixel on the top is not a grasp center."""
    out = []
    for b in boxes:
        left, t, r, bottom = b["box"]
        if not (
            0 <= left < r <= 1280
            and 0 <= t < bottom <= 720
            and 0 <= b["confidence"] <= 1
        ):
            raise ValueError("Unexpected YOLO box or resolution")
        uv = [(left + r) / 2, (t + bottom) / 2]
        point = reg.table([uv])[0]
        direction = np.r_[point, 0] - reg.eye
        if direction[2] >= 0:
            continue

        def plane(z):
            return reg.eye + direction * ((z - reg.eye[2]) / direction[2])

        flat = plane(14)
        if max(abs(flat[:2])) > 275:
            continue
        slots = b.get("slots", [])
        zone = None
        if slots:
            if len(slots) == 1:
                zone = f"H{slots[0]:02}"
        else:
            near = [
                k
                for k, c in cells.items()
                if not k.startswith(("W", "H")) and dist(c[:2], flat[:2]) <= 8
            ]
            if len(near) == 1:
                zone = near[0]
        # Native Z16 patch in the same registration as the point cloud, including any print fit.
        # At native depth resolution, a 4 px RGB radius often contains only 11 points.
        pts = check.points(depth, uv, radius=6) if depth is not None else []
        sample = None
        if len(pts) >= 15:
            h = ((pts @ check.s.R.T + check.s.t - reg.tvec) @ reg.R)[:, 2]
            lo, mid, hi = np.percentile(h, [10, 50, 90])
            sample = dict(
                median_mm=round(float(mid), 2),
                spread_mm=round(float(hi - lo), 2),
                n=len(h),
            )
        xyz = None
        reason = "No consistent surface"
        dims = None
        if sample and sample["spread_mm"] <= 6 and 6 <= sample["median_mm"] <= 36:
            xyz = plane(sample["median_mm"]).round(2).tolist()
            reason = "D435i surface at box center"
        if zone and zone.startswith("H"):
            if xyz is None:
                xyz = [*cells[zone][:2], 15]
                reason = "Inferred rack cell, unverified"
            dims = [14, 22, 30]
        elif zone and xyz and 8 <= xyz[2] <= 19:
            dims = [*cells[zone][2:], 14]
        elif not xyz and depth is None and not slots:
            xyz = flat.round(2).tolist()
            reason = "Inferred flat face at 14 mm, unverified"
        out.append(
            dict(
                face=b["tile"],
                confidence=b["confidence"],
                box=b["box"],
                zone=zone,
                source=reason,
                point_mm=xyz,
                depth=sample,
                nominal_size_mm=dims,
                orientation=None,
                owner=DISCARD_SEATS.get(zone),
                role="discard cell" if zone in DISCARD_SEATS else None,
                visibility="observed",
                uv=uv,
            )
        )
    return out


class Tracks:
    """Short term association. Ambiguous matches break identity rather than transferring a face."""

    def __init__(self):
        self.last = -1
        self.rows = []
        self.pending = None
        self.baseline = None

    def update(self, stamp, rows, game):
        if stamp == self.last:
            return self.rows, self.pending
        if stamp < self.last or stamp - self.last > 1_000_000_000:
            self.__init__()
        self.last = stamp
        old = [r for r in self.rows if 0 <= stamp - r["last_ns"] <= 1_000_000_000]
        candidates = [
            [
                p["id"]
                for p in old
                if p["face"] == r["face"]
                and dist(p["uv"], r["uv"]) <= 14
                and p["zone"] == r["zone"]
            ]
            for r in rows
        ]
        counts = Counter(k for group in candidates for k in group)
        for i, (row, group) in enumerate(zip(rows, candidates)):
            key = (
                group[0]
                if len(group) == 1 and counts[group[0]] == 1
                else f"{stamp}.{i}"
            )
            row.update(id=key, last_ns=stamp)
        ids = {r["id"] for r in rows}
        self.rows = rows + [
            dict(p, visibility="occluded or unknown") for p in old if p["id"] not in ids
        ]
        self.pending = self.discard(stamp, rows, game)
        return self.rows, self.pending

    def discard(self, stamp, rows, game):
        if (
            not game
            or game["phase"] != "awaiting_discard"
            or game.get("current_seat") == 0
        ):
            self.baseline = None
            return None
        public = [r for r in rows if (r["zone"] or "").startswith("D")]
        slots = {r["zone"]: r for r in public}
        known = Counter(e["tile_type"] for pile in game["discards"] for e in pile)
        if len(slots) != len(public) or any(
            r["confidence"] < 0.4
            or not r["point_mm"]
            or not r["depth"]
            or r["depth"]["spread_mm"] > 6
            or not 8 <= r["point_mm"][2] <= 19
            for r in public
        ):
            self.baseline = None
            return dict(reason="Uncertain public evidence. Confirm manually.")
        if Counter(r["face"] for r in public) == known:
            self.baseline = game["sequence"], slots
            return None
        if not self.baseline or self.baseline[0] != game["sequence"]:
            return dict(reason="Need a clear baseline matching confirmed discards")
        prior = self.baseline[1]
        extra = slots.keys() - prior.keys()
        if len(extra) != 1 or any(
            k not in slots
            or slots[k]["id"] != r["id"]
            or dist(slots[k]["point_mm"], r["point_mm"]) > 6
            for k, r in prior.items()
        ):
            return dict(
                reason="Earlier discard changed or multiple changes. Confirm manually."
            )
        k = next(iter(extra))
        tile = slots[k]
        seat = DISCARD_SEATS.get(k)
        prev = self.pending or {}
        support = []
        if (
            prev.get("track") == tile["id"]
            and dist(prev["point_mm"], tile["point_mm"]) <= 6
        ):
            support = prev["support"][-2:]
        support = support + [stamp]
        compatible = seat in (1, 2, 3) and seat == game["current_seat"]
        return dict(
            event="discard candidate",
            seat=seat,
            slot=k,
            face=tile["face"],
            track=tile["id"],
            confidence=tile["confidence"],
            point_mm=tile["point_mm"],
            support=support,
            compatible=compatible,
            reason=(
                "Ambiguous or out of turn. Confirm manually."
                if not compatible
                else "Stable, confirm actor and clearance manually."
                if len(support) == 3
                else "Waiting for three observations"
            ),
            confirmed=False,
        )
