import numpy as np

from xlerobot_mahjong.detection_metrics import average_precision, box_iou, match
from xlerobot_mahjong.perception import CameraCalibration
from xlerobot_mahjong.yolo import Detection, YoloPerception


def test_detection_matching_duplicates_and_wrong_class():
    truth = [{"tile_type": "1m", "box": [0, 0, 10, 10]}]
    preds = [dict(truth[0], confidence=0.9), dict(truth[0], confidence=0.8)]
    records = [{"truth": truth, "predictions": preds}]
    stats = match(records)[0]
    assert (stats["tp"], stats["fp"], stats["fn"]) == (1, 1, 0)
    assert average_precision(records, 0.5)[0] == 1.0
    preds[0]["tile_type"] = "2m"
    preds.pop()
    assert match(records)[0]["recall"] == 0
    assert match(records, class_aware=False)[0]["recall"] == 1
    assert average_precision(records, 0.5)[0] == 0
    assert box_iou([0, 0, 1, 1], [2, 2, 3, 3]) == 0


def test_rgb_detector_plane_projection_without_oracle():
    detector = object.__new__(YoloPerception)
    transform = np.diag([1.0, -1.0, -1.0, 1.0])
    transform[2, 3] = 1
    cal = CameraCalibration(np.eye(3), transform)
    result = detector.tabletop_centers([Detection("5p", 0.9, [-1, -1, 1, 1])], cal)
    np.testing.assert_allclose(result[0]["position"], [0, 0, 0.0162])
    assert detector.tabletop_centers([], cal) == []
