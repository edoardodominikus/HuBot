"""Optional rendered evaluator checks, without running network inference."""

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("ultralytics")

from demos.yolo_benchmark import fixture, truth_boxes
from xlerobot_mahjong.scene import Scene


def test_visible_labels_have_local_silhouettes():
    scene = Scene(fixture(21, 0.45, "upright"))
    scene.model.vis.quality.offsamples = 0
    try:
        scene.step(0.5)
        boxes = truth_boxes(scene, "overhead", 640, 640)
        assert len(boxes) == 34
        for truth in boxes:
            extent = np.array(truth["box"][2:]) - truth["box"][:2]
            assert np.all(extent > 20)
            assert np.all(extent < 80), truth
    finally:
        scene.close()
