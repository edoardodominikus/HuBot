"""Assigned physical discard centers in mm from left and HuBot edges."""

import csv
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


SEATS = ("HuBot", "Right", "Far", "Left")
# The printed mark identifies the player even when the turn order disagrees.
# Shared overflow has no owner until the operator identifies the player.
DISCARD_SEATS = {
    f"D{code}{n:02}": seat if code != "X" else None
    for seat, code in enumerate("HRFLX")
    for n in range(1, 9 if code == "X" else 17)
}


def positions():
    from scripts.layout_variant import apply
    yield from apply(_positions())


def _positions():
    across = [187.5 + 25 * i for i in range(8)]
    for code, ys in [("H", [246, 205]), ("F", [340, 375]), ("X", [410])]:
        for row, y in enumerate(ys):
            xs = across if y != 205 else [162, 187, 212, 237, 262, 287, 342, 367]
            for i, x in enumerate(xs):
                yield f"D{code}{1 + 8 * row + i:02}", x, y, 22, 30
    for code, xs in [("L", [155, 122]), ("R", [395, 428])]:
        for col, x in enumerate(xs):
            for i in range(8):
                yield (
                    f"D{code}{1 + 8 * col + i:02}",
                    x,
                    (
                        274 + 25 * i
                        if code == "L"
                        else (209 if i == 0 else 245 + 24 * i)
                    ),
                    30,
                    22,
                )


def check():
    with (ROOT / "HUBOT_MARKS.csv").open() as f:
        fixed = [
            (
                "fixed " + r["ID"],
                *[
                    float(r[k])
                    for k in ("from_left_mm", "from_HuBot_mm", "width_mm", "depth_mm")
                ],
            )
            for r in csv.DictReader(f)
        ]
    from scripts.layout_variant import apply
    fixed = [("fixed " + r[0], *r[1:]) for r in apply((r[0][6:], *r[1:]) for r in fixed)]
    slots = list(positions())
    assert len(slots) == len(set(r[0] for r in slots)) == 72
    gaps = []
    for (k, x, y, w, h), (j, u, v, a, b) in combinations(slots + fixed, 2):
        gap = max(abs(x - u) - (w + a) / 2, abs(y - v) - (h + b) / 2)
        assert gap >= 1, (k, j, gap)
        if not k.startswith("fixed"):
            gaps.append((gap, k, j))
    return min(gaps)


if __name__ == "__main__":
    print("Minimum nominal gap in mm", check())
    with (ROOT / "HUBOT_DISCARDS.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "discard_id",
                "from_left_cm",
                "from_HuBot_cm",
                "from_right_cm",
                "from_far_cm",
                "width_cm",
                "depth_cm",
                "overlaps_marker",
            ]
        )
        for k, x, y, w, h in positions():
            writer.writerow(
                [
                    k,
                    x / 10,
                    y / 10,
                    (550 - x) / 10,
                    (550 - y) / 10,
                    w / 10,
                    h / 10,
                    abs(x - 275) < 48 + w / 2 and abs(y - 275) < 48 + h / 2,
                ]
            )
