"""Geometric checks independent of the contact benchmark."""

import pytest

from demos.public_slide import check_lane
from scripts.connected_wall import check, proposed_rows


def test_all_slide_lanes_and_blockers():
    assert check(proposed_rows)[0] == 2
    cells = list(proposed_rows())
    assert len(cells) == 28
    for k, x, y, w, h in cells:
        u, v = (y - 275) / 1000, (275 - x) / 1000
        lead = max(0.013, v - 0.086) if u < -0.14 else 0.013
        check_lane(
            u,
            v,
            lead,
            [
                (j, ((b - 275) / 1000, (275 - a) / 1000, 0.0072))
                for j, a, b, *_ in cells
                if y != b or a < x
            ],
        )
        for dy in [0, -0.025, -lead - 0.04]:
            with pytest.raises(ValueError, match="blocks"):
                check_lane(u, v, lead, [("occupied", (u, v + dy, 0.0072))])
