"""Temporal public observations. Never assign an unseen face or publish a game event."""

from collections import deque
from math import dist

import numpy as np

from scripts.discard_layout import DISCARD_SEATS
from scripts.table_advisor import draw_hint
from scripts.twin_geometry import raw_cloud
from xlerobot_mahjong.engine_player import ENGINE_FACES


def public_surfaces(check, reg, depth, cells):
    """Table positions of native depth returns. No monocular or inferred metric evidence."""
    if depth is None:
        return {}
    p = raw_cloud(check, reg, depth, 2)
    p = p[(abs(p[:, 0]) < 200) & (abs(p[:, 1]) < 172)]
    # Group neighboring returns in table coordinates once per frame.
    order = p[:, 0].argsort()
    p = p[order]
    result = {}
    for k, (x, y, *_) in cells.items():
        if k not in DISCARD_SEATS:
            continue
        i, j = p[:, 0].searchsorted([x - 8, x + 8])
        patch = p[i:j]
        h = patch[abs(patch[:, 1] - y) < 8, 2]
        if len(h) < 7:
            continue
        lo, mid, hi = np.percentile(h, [15, 50, 85])
        if hi - lo > 6:
            continue
        if -5 <= mid <= 4:
            result[k] = 0
        elif 8 <= mid <= 19:
            result[k] = 1
    return result


class TurnWatch:
    """Stable before and after evidence. A proposal has no authority to change phase."""

    def __init__(self):
        self.frames = deque(maxlen=12)
        self.identity = None
        self.proposal = None
        self.review = None

    def observe(self, stamp, tiles, surfaces, walls, game, records, weights):
        identity = (weights, game and game["sequence"])
        if self.frames and (
            self.identity != identity
            or stamp < self.frames[-1][0]
            or stamp - self.frames[-1][0] > 1_000_000_000
        ):
            self.frames.clear()
            self.proposal = None
        self.identity = identity
        if self.frames and stamp == self.frames[-1][0]:
            return self.proposal
        self.frames.append((stamp, tiles, surfaces, walls))
        self.proposal = self.evaluate(game, records)
        self.review = None if self.proposal else self.uncertain()
        return self.proposal

    def uncertain(self):
        """Surface an unresolved physical change without promoting it to a turn."""
        if len(self.frames) < 6:
            return None
        frames = list(self.frames)
        after = frames[-3:]
        changes = []
        for slot, level in after[-1][2].items():
            if any(r[2].get(slot) != level for r in after):
                continue
            end = len(frames) - 3
            while end >= 3 and slot not in frames[end - 1][2]:
                end -= 1
            # Review alerts measure the observed occlusion from its first unknown
            # frame. A turn proposal below retains the stricter clear to clear gap.
            if end < 3 or after[0][0] - frames[end][0] > 1_000_000_000:
                continue
            before = frames[end - 3 : end]
            if any(r[2].get(slot) != 1 - level for r in before):
                continue
            observations = after if level else before
            changes.append(
                dict(
                    slot=slot,
                    row_owner=DISCARD_SEATS.get(slot),
                    change="occupied" if level else "cleared",
                    baseline=[r[0] for r in before],
                    occluded=[r[0] for r in frames[end:-3]],
                    faces=[
                        [b["face"] for b in r[1] if b["zone"] == slot]
                        for r in observations
                    ],
                )
            )
        if changes:
            return dict(
                event="Uncertain table change",
                stamp_ns=after[-1][0],
                support=[r[0] for r in after],
                changes=changes,
                confirmed=False,
                seat=None,
                face=None,
                reason="Check the changed cells, player and tile identity before confirming.",
            )

    def evaluate(self, game, records):
        if len(self.frames) < 6:
            return None
        frames = list(self.frames)
        # Bridge a short occlusion only if the changing cell was unknown throughout.
        # A known contrary observation must break the transition.
        for end in range(len(frames) - 3, 2, -1):
            if (
                end < len(frames) - 3
                and frames[-3][0] - frames[end - 1][0] > 1_000_000_000
            ):
                break
            candidate = self.transition(
                game, records, frames[end - 3 : end], frames[-3:]
            )
            if candidate:
                gap = frames[end:-3]
                if gap:
                    if "slot" not in candidate or any(
                        candidate["slot"] in r[2] for r in gap
                    ):
                        continue
                    candidate["occluded"] = [r[0] for r in gap]
                return candidate

    def transition(self, game, records, before, after):
        phase = game and game["phase"]
        if phase and (
            (game["current_seat"] == 0 and phase != "awaiting_response")
            or phase
            not in (
                "awaiting_draw",
                "awaiting_replacement_draw",
                "awaiting_discard",
                "awaiting_response",
            )
        ):
            return None
        common = dict(
            baseline=[r[0] for r in before],
            support=[r[0] for r in after],
            stamp_ns=after[-1][0],
            confirmed=False,
            confidence=None,
            sequence=game and game["sequence"],
        )
        if phase in ("awaiting_draw", "awaiting_replacement_draw"):
            hint = draw_hint(records, phase)
            if not hint:
                return None
            slot, layer = hint.split()
            expected = 2 if layer == "upper" else 1
            for i, (_, _, _, walls) in enumerate(before + after):
                row = walls.get(slot, {})
                if row.get("conflict") or row.get("height") != expected - int(i >= 3):
                    return None
            for k in before[0][3].keys() - {slot}:
                # 2026-12-16: a hidden neighbour says nothing. Only a seen change elsewhere breaks the proposal.
                counts = {r[3].get(k, {}).get("height") for r in before + after}
                if len(counts - {None}) > 1:
                    return None
            return dict(
                common,
                event="draw candidate",
                source=hint,
                seat=None,
                face=None,
                compatible=None,
                reason="One wall layer disappeared. Verify the actor and destination.",
            )
        added = []
        removed = []
        for k in before[0][2]:
            old = [r[2].get(k) for r in before]
            new = [r[2].get(k) for r in after]
            if old == [0] * 3 and new == [1] * 3:
                added.append(k)
            if old == [1] * 3 and new == [0] * 3:
                removed.append(k)
        if phase == "awaiting_response":
            source = game["last_discard"]["event_id"]
            slot = next(
                (
                    r.get("target", {}).get("slot")
                    for r in records
                    if r.get("event", {}).get("event_id") == source
                ),
                None,
            )
            if removed == [slot] and not added:
                return dict(
                    common,
                    event="possible claim",
                    source=source,
                    slot=slot,
                    seat=None,
                    compatible=None,
                    reason="Offered discard disappeared. Review exposed tiles and declarations.",
                )
            return None
        if len(added) != 1 or removed:
            return None
        k = added[0]
        if game:
            known = {
                e["event_id"]: e["tile_type"] for pile in game["discards"] for e in pile
            }
            prior = {
                r.get("target", {}).get("slot"): known[r["event"]["event_id"]]
                for r in records
                if r.get("event", {}).get("event_id") in known
            }
            if len(prior) != len(known) or None in prior or k in prior:
                return None
            for slot, face in prior.items():
                for _, rows, heights, _ in before + after:
                    if heights.get(slot) != 1 or [
                        r["face"] for r in rows if r["zone"] == slot
                    ] != [face]:
                        return None
        # Do not reinterpret a tile shifted from another occupied cell as a new discard.
        for other, occupied in before[-1][2].items():
            if occupied and any(r[2].get(other) != 1 for r in after):
                return None
        evidence = self.stable_face(k, after)
        if evidence is None:
            return None
        seat = DISCARD_SEATS.get(k)
        compatible = bool(game and seat in (1, 2, 3) and game["current_seat"] == seat)
        return dict(
            common,
            event="discard candidate",
            **evidence,
            attribution="assigned row" if seat is not None else "shared overflow",
            compatible=compatible,
            reason="Stable face and depth match the assigned discard row."
            if compatible
            else "Unknown, shared or out of turn. Review required.",
        )

    @staticmethod
    def stable_face(k, after):
        found = []
        for _, rows, heights, _ in after:
            if heights.get(k) != 1:
                return None
            matches = [r for r in rows if r["zone"] == k]
            if len(matches) != 1:
                return None
            r = matches[0]
            if (
                r["confidence"] < 0.4
                or r["face"] not in ENGINE_FACES[:34]
                or not r["point_mm"]
                or not 8 <= r["point_mm"][2] <= 19
                or not r["depth"]
                or r["depth"]["spread_mm"] > 6
            ):
                return None
            if found and (
                found[0].get("id") != r.get("id")
                or found[0]["face"] != r["face"]
                or dist(found[0]["point_mm"], r["point_mm"]) > 6
            ):
                return None
            found.append(r)
        return dict(
            slot=k,
            face=found[0]["face"],
            seat=DISCARD_SEATS.get(k),
            point_mm=found[-1]["point_mm"],
            confidence=min(r["confidence"] for r in found),
        )

    def board(self):
        """A tile already on the table can be assigned to a row without inventing a turn."""
        if len(self.frames) < 3:
            return []
        after = list(self.frames)[-3:]
        return [
            dict(item, support=[r[0] for r in after])
            for k in sorted(after[-1][2])
            if k in DISCARD_SEATS and (item := self.stable_face(k, after)) is not None
        ]
