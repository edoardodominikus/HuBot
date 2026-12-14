import json
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from scripts.commission_table import digest
from scripts.compare_stack_height import reference


def test_reference_same_location_only(tmp_path):
    depth = tmp_path / "depth.png"
    cv2.imwrite(str(depth), np.zeros((480, 848), np.uint16))
    meta = dict(calibration="test", image_sha256={"depth": digest(depth)})
    (tmp_path / "bundle.json").write_text(json.dumps(meta))
    cloud = np.repeat([[22, -77, 3], [50, -77, 30]], [20, 100], axis=0)
    check = SimpleNamespace(
        s=SimpleNamespace(version="test", project=lambda xyz: [[1, 2]]),
        points=lambda *_: cloud,
    )
    assert reference(check, tmp_path, [22, -77]) == 3
    assert reference(check, tmp_path, [5, -77]) is None
    cloud[:10, 2] = 20
    assert reference(check, tmp_path, [22, -77]) is None
    check.s.version = "changed"
    with pytest.raises(ValueError):
        reference(check, tmp_path, [22, -77])
