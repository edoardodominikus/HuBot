"""Which tiles HuBot still needs to win, read from the live YOLO rack (dashboard only, no motors, 2026-12-16).

Taiwanese hand: five sets and one pair, 16 tiles while waiting and 17 to win. The distance comes from the project's
own solver (practice_strategy._shanten). Special hands without that shape are not considered.

"left" is four copies minus those in HuBot's own hand. Discards and other players' sets are NOT subtracted: the live
detector also fires on the printed marks of the table, so its count of other tiles can not be trusted."""

import threading
from collections import Counter, deque
from functools import lru_cache

from xlerobot_mahjong.practice_strategy import FACES, _counts, _shanten

SAMPLES, AGREE = 5, 3       # a slot counts when the same face was read in 3 of the last 5 frames


@lru_cache(maxsize=50_000)
def _blocks(counts, melds=0, pair=0, partials=0):
    """(shanten, more sets first, blocks): the same search as _shanten, but it remembers the blocks."""
    first = next((i for i, n in enumerate(counts) if n), None)
    if first is None:
        return 10 - 2 * melds - pair - min(partials, 5 - melds), -melds, -pair, ()

    def take(kind, *idx, m=0, p=0, t=0):
        rest = list(counts)
        for i in idx:
            rest[i] -= 1
        s = _blocks(tuple(rest), melds + m, pair + p, partials + t)
        return (*s[:3], ((kind, idx), *s[3]))
    options = []
    run = first < 27
    rank = first % 9
    near = run and rank < 8 and counts[first + 1]
    gap = run and rank < 7 and counts[first + 2]
    if melds < 5:
        if counts[first] >= 3:
            options.append(take("set", first, first, first, m=1))
        if near and gap:
            options.append(take("set", first, first + 1, first + 2, m=1))
    if counts[first] >= 2:
        if not pair:
            options.append(take("pair", first, first, p=1))
        if partials < 5:
            options.append(take("almost", first, first, t=1))
    if partials < 5:
        for off, ok in ((1, near), (2, gap)):
            if ok:
                options.append(take("almost", first, first + off, t=1))
    options.append(take("single", first))
    return min(options, key=lambda o: o[:3])


def completes(idx):
    """Faces that turn a two tile start into a set."""
    a, b = idx
    if a == b:
        return [FACES[a]]
    if b - a == 2:
        return [FACES[a + 1]]
    return [FACES[i] for i in (a - 1, b + 1) if 0 <= i < 27 and i // 9 == a // 9]


def _useful(counts, exposed, hand):
    s = _shanten(counts, exposed)
    out = []
    for i, face in enumerate(FACES):
        left = 4 - hand[face]
        if left <= 0:
            continue
        more = list(counts)
        more[i] += 1
        if _shanten(tuple(more), exposed) < s:
            out.append(dict(tile=face, left=left))
    return s, sorted(out, key=lambda r: (-r["left"], FACES.index(r["tile"])))


def advise(tiles):
    """dict for the page from HuBot's concealed tiles (any order)."""
    hand = Counter(t for t in tiles if t in FACES)
    n = sum(hand.values())
    out = dict(read=n, blocks=[], needs=[], discard=None, options=[], steps=None, exposed=0)
    if n == 0:
        return dict(out, state="empty", text="No hand tiles read yet")
    if max(hand.values()) > 4:
        face = hand.most_common(1)[0][0]
        return dict(out, state="unsure", text=f"The camera reads {hand[face]} copies of one tile, which is impossible")
    if n % 3 == 0 or n > 17:
        return dict(out, state="unsure", text=f"{n} tiles read. A hand has 16, or 17 after a draw (three fewer per "
                                              "declared set), so at least one face is not read yet")
    exposed = (17 - n) // 3
    counts = _counts(tuple(hand.elements()))
    drawn = n % 3 == 2
    steps = _shanten(counts, exposed)
    if drawn and steps >= 0:
        rows = []
        for i, face in enumerate(FACES):
            if counts[i]:
                rest = list(counts)
                rest[i] -= 1
                s, useful = _useful(tuple(rest), exposed, hand)
                rows.append(dict(tile=face, steps=s, useful=useful, copies=sum(u["left"] for u in useful)))
        rows.sort(key=lambda r: (r["steps"], -r["copies"], FACES.index(r["tile"])))
        best = rows[0]
        steps, out["needs"], out["discard"] = best["steps"], best["useful"], best["tile"]
        out["options"] = [dict(tile=r["tile"], steps=r["steps"], copies=r["copies"]) for r in rows[:3]]
        rest = list(counts)
        rest[FACES.index(best["tile"])] -= 1
        counts = tuple(rest)
    elif steps >= 0:
        steps, out["needs"] = _useful(counts, exposed, hand)
    for kind, idx in _blocks(counts, exposed)[3]:
        row = dict(kind=kind, tiles=[FACES[i] for i in idx])
        if kind == "almost":
            row["needs"] = [f for f in completes(idx) if hand[f] < 4]
        out["blocks"].append(row)
    out.update(steps=steps, exposed=exposed, state="win" if steps < 0 else "waiting" if steps == 0 else "building",
               sets=exposed + sum(b["kind"] == "set" for b in out["blocks"]),
               pair=any(b["kind"] == "pair" for b in out["blocks"]))
    if steps < 0:
        out["text"] = "Winning hand: five sets and a pair. Hu!"
    elif steps == 0:
        out["text"] = "One tile away. These tiles win"
    else:
        out["text"] = f"{steps + 1} tiles away from winning. These draws help most"
    if exposed:
        out["note"] = f"{n} tiles read, counted as {exposed} declared set{'s' if exposed > 1 else ''} on the table. " \
                      "If no set was declared, some faces are not read"
    return out


class HandWatch:
    """Steady rack from the latest YOLO rows, and its advice (worked out again only when the hand changes)."""

    def __init__(self, live):
        self.live, self.rows, self.lock = live, deque(maxlen=SAMPLES), threading.Lock()
        self.cache = (None, None)

    def view(self):
        row = self.live.read()
        with self.lock:
            if "error" in row:
                self.rows.clear()
                return dict(state="off", text=row["error"])
            if not self.rows or self.rows[-1][0] != row["stamp"]:
                self.rows.append((row["stamp"], tuple(row["rack"])))
            if len(self.rows) < AGREE:
                return dict(state="reading", text="Reading the hand")
            rack, shaky = [], []
            for i, seen in enumerate(zip(*(r for _, r in self.rows)), 1):
                face, votes = Counter(seen).most_common(1)[0]
                rack.append(face if votes >= AGREE else None)
                if votes < AGREE:
                    shaky.append(f"H{i:02d}")
            key = tuple(rack)
            if self.cache[0] != key:
                self.cache = (key, advise([t for t in rack if t]))
            return dict(self.cache[1], rack=rack, shaky=shaky)
