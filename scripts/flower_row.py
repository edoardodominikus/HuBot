"""Review HuBot's visible flower row separately from the regular hand."""

from math import dist

from scripts.connected_wall import exposed, proposed_rows
from xlerobot_mahjong.engine_player import ENGINE_FACES


def table_rows(layout):
    if layout not in ("connected", "slide"):
        raise ValueError("Unknown public tile layout")
    return proposed_rows() if layout == "slide" else exposed()


def flowers(scan, layout="connected"):
    """Require an unbroken row in exposure order, distinct from discard marks."""
    marks = [
        (k, y - 275, 275 - x)
        for k, x, y, _, _ in table_rows(layout)
        if k.startswith("FL")
    ]
    occupied = {}
    for box in scan["boxes"]:
        xy = box.get("flat_xy_mm")
        if not xy or box["slots"]:
            continue
        for k, x, y in marks:
            if dist(xy, (x, y)) > 8:
                continue
            if (
                k in occupied
                or box["confidence"] < 0.4
                or box["tile"] not in ENGINE_FACES[34:]
            ):
                raise ValueError("Check flower identity and alignment at " + k)
            occupied[k] = box["tile"]
    if set(occupied) != {f"FL{i + 1}" for i in range(len(occupied))} or len(
        set(occupied.values())
    ) != len(occupied):
        raise ValueError("Fill flower spaces in order with distinct flowers")
    return [occupied[k] for k in sorted(occupied)]
