import json
import time
from types import SimpleNamespace

import numpy as np

from scripts.live_yolo import SHAPE, LiveView, exchange


def test_live_exchange():
    image = np.full(SHAPE, 17, np.uint8)
    t = time.monotonic()
    feed = SimpleNamespace(error=None, get=lambda: (image, t))
    view = LiveView(feed)
    try:
        stamp, frame = exchange(view.path, b"\n")
        assert np.array_equal(frame, image)
        data = json.dumps(dict(stamp=stamp, count=1)).encode() + b"\n"
        assert exchange(view.path, data) == (None, None)
        assert view.read()["count"] == 1
        view.server.latest["stamp"] -= 1_000_000_000
        assert "stale" in view.read()["error"]
        feed.error = "offline"
        assert exchange(view.path, b"\n") == (None, None)
    finally:
        view.close()
    assert not view.path.exists()


def test_wall_reference_uses_upper_and_lower_planes():
    from scripts.live_yolo import wall_projection

    class IdentitySurvey:
        @staticmethod
        def project(points):
            return np.array([[x + z, y] for x, y, z in points], float)

    result = wall_projection(IdentitySurvey())
    assert len(result) == 40
    assert result[0] == [[-25, -185], [-39, -185]]
    assert result[-1] == [[-25, 185], [-39, 185]]
