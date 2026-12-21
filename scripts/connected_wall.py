"""Temporary post deal layout. All center measurements in mm from left and HuBot."""

import csv
from itertools import combinations

from scripts.discard_layout import ROOT, positions


def stacks():
    for i in range(12):
        yield f"W{i + 1:02}", 460, 222 + 22 * i, 30, 22
    for i in range(16):
        yield f"W{i + 13:02}", 440 - 22 * i, 490, 22, 30
    for i in range(12):
        yield f"W{i + 29:02}", 90, 464 - 22 * i, 30, 22


def exposed():
    """HuBot's public tiles, face up. A fourth meld slot is reserved for Kong."""
    for i in range(8):
        yield f"FL{i + 1}", 187.5 + 25 * i, 52, 22, 30
    for group, (center, y) in enumerate(
        [(169, 134), (275, 134), (381, 134), (222, 93), (328, 93)], 1
    ):
        for i in range(4):
            yield f"M{group}{i + 1}", center + 24 * (i - 1.5), y, 22, 30


def proposed_rows():
    """Candidate centers from the left and HuBot edges in millimeters."""
    for i in range(8):
        yield f"FL{i + 1}", 150 + 23 * i, 77, 22, 30
    for i, (start, depth) in enumerate(
        [(110, 143), (220, 143), (143, 110), (235, 110), (190, 44)], 1
    ):
        for j in range(4):
            yield f"M{i}{j + 1}", start + j * (23 if i == 3 else 25), depth, 22, 30


# Which print is on the real table. 2026-12-16: the overhead camera shows the meld and flower rows of the SLIDE sheet
# (proposed_rows, HUBOT_SLIDE_A4: 0.5 mm from the printed lines) and not the exposed() rows (2.7 mm at best).
# Walls, racks, discards, B and T are the same on both. Change this if the sheet is replaced.
TABLE_SHEET = "slide"


def table_rows():
    """HuBot's meld and flower cells as printed on the sheet that is on the table."""
    yield from (proposed_rows if TABLE_SHEET == "slide" else exposed)()


def marks(public=None):
    from scripts.layout_variant import apply
    yield from apply(_marks(public or table_rows))


def _marks(public=exposed):
    with (ROOT / "HUBOT_MARKS.csv").open() as f:
        for row in csv.DictReader(f):
            if not row["ID"].startswith("W"):
                yield (
                    row["ID"],
                    *(
                        float(row[key])
                        for key in (
                            "from_left_mm",
                            "from_HuBot_mm",
                            "width_mm",
                            "depth_mm",
                        )
                    ),
                )
    yield from stacks()
    yield from public()


def check(public=exposed):
    cells = [*marks(public), *positions()]
    assert len(cells) == len(set(p[0] for p in cells)) == 210
    for k, x, y, w, h in cells:
        assert w / 2 <= x <= 550 - w / 2 and h / 2 <= y <= 550 - h / 2, k
        if k.startswith(("W", "FL", "M")):
            assert abs(x - 275) >= 48 + w / 2 or abs(y - 275) >= 48 + h / 2
    gaps = []
    for (k, x, y, w, h), (j, u, v, a, b) in combinations(cells, 2):
        dx, dy = abs(x - u) - (w + a) / 2, abs(y - v) - (h + b) / 2
        if k.startswith("W") and j.startswith("W") and int(j[1:]) == int(k[1:]) + 1:
            assert max(dx, dy) == 0 and min(dx, dy) < 0, (k, j)
        else:
            assert max(dx, dy) > 0, (k, j)
            if k.startswith("W") or j.startswith("W"):
                gaps.append((max(dx, dy), k, j))
    return min(gaps)


def configure(c):
    """Opt in for offline camera checks only."""
    check()
    layout = c.layout
    for seat in (1, 3):
        for slot in layout.racks[seat]:
            slot[1] = (seat - 2) * 0.245
    layout.rack_envelopes = [
        layout._footprint(layout.flat_pose(seat, pose[:2]))
        for seat, rack in enumerate(layout.racks)
        for pose in rack
    ]
    c.stacks = [
        layout.flat_pose(
            2 if w == 22 else (1 if x > 275 else 3),
            [(y - 275) / 1000, (275 - x) / 1000],
            face_down=True,
        )
        for _, x, y, w, h in stacks()
    ]
    return c


def write_marks(path, public=exposed):
    check(public)
    with path.open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            "ID from_left_cm from_HuBot_cm from_right_cm from_far_cm width_cm depth_cm".split()
        )
        for k, x, y, w, h in marks(public):
            writer.writerow([k, *(n / 10 for n in (x, y, 550 - x, 550 - y, w, h))])


if __name__ == "__main__":
    print("Closest wall clearance (mm)", check())
    write_marks(ROOT / "HUBOT_CONNECTED_MARKS.csv")
