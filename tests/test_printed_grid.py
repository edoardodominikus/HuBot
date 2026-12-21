"""Printed labels, real paired capture and synthetic positive/negative controls."""

import json
import shutil
from pathlib import Path

import cv2
import numpy as np
import pytest

from scripts.commission_table import digest
from scripts.physical_session import read_json
from scripts.printed_grid import classify
from scripts.table_advisor import Advisor

ROOT = Path("outputs/integration")
POSE = ROOT / "combined_1706"
REFERENCE = ROOT / "aruco_e04l6qyg/0.png"
REG = ROOT / "d435i_factory_20261214.json"


@pytest.mark.parametrize(
    "height,changed,expected",
    [
        (0, False, "paper"),
        (14, True, "raised"),
        (14, False, "uncertain"),
        (0, True, "uncertain"),
        (7, False, "uncertain"),
        (7, True, "uncertain"),
    ],
)
def test_paper_requires_two_sensors(height, changed, expected):
    rng = np.random.default_rng(871)
    ref = rng.integers(0, 255, (720, 1280), dtype=np.uint8)
    actual = ref.copy()
    if changed:
        actual[200:260, 490:550] = rng.integers(0, 255, (60, 60), dtype=np.uint8)
    cloud = np.zeros((40, 3))
    cloud[:, 2] = height
    assert classify(ref, actual, cloud, (520, 230))["kind"] == expected
    assert classify(ref, actual, cloud[:2], (520, 230))["kind"] == "uncertain"
    cloud[:20, 2] = 0
    cloud[20:, 2] = 14
    assert classify(ref, actual, cloud, (520, 230))["kind"] == "uncertain"


@pytest.mark.skipif(
    not (POSE.exists() and REFERENCE.exists() and REG.exists()),
    reason="Physical recording unavailable",
)
def test_actual_review_keeps_observations_and_registration(tmp_path):
    keys = sorted(
        p.stem
        for p in (POSE / "detections").glob("*.json")
        if p.stem <= "802958194372477"
    )[-3:]
    if len(keys) < 3:
        pytest.skip("Calibration evidence not present")
    for name in ["session.json", "pose.json"]:
        shutil.copyfile(POSE / name, tmp_path / name)
    (tmp_path / "detections").mkdir()
    for k in keys:
        shutil.copytree(POSE / "frames" / k, tmp_path / "frames" / k)
        shutil.copyfile(
            POSE / "detections" / (k + ".json"), tmp_path / "detections" / (k + ".json")
        )
    key = keys[-1]
    raw = tmp_path / "detections" / (key + ".json")
    before = digest(raw)
    review = Advisor(tmp_path, False, "slide", REFERENCE, REG)
    report = review.describe(key)
    assert report["actions"] == ["Start hand"]
    assert report["paper_rejected"] > 10
    assert not report["paper_uncertain"]
    assert not report["ownership"]
    assert report["observed"] == [x for x in json.loads(raw.read_text())["rack"] if x]
    assert (
        review.inspect(
            key,
            dict(sequence=0, action="Start hand", dealer=1, reviewed=True, drawable=64),
        )["saved"]
        == "table-1"
    )
    assert digest(raw) == before
    turn = read_json(tmp_path / "turn.json")
    assert turn["records"][0]["paper_reference"] == digest(REFERENCE)
    assert turn["records"][0]["paper_registration"] == digest(REG)
    assert len(turn["state"]["robot_hand"]) == 16
    depth = tmp_path / "frames" / key / "depth.png"
    cv2.imwrite(str(depth), np.ones((480, 848), np.uint16))
    assert "synchronized" in review.describe(key)["blocked"]


def test_physical_dr08_requires_game_confirmation():
    path = ROOT / "combined_1713"
    key = "803363738254851"
    if not (path / "detections" / (key + ".json")).exists():
        pytest.skip("December 14 camera evidence unavailable")
    review = Advisor(path, False, "slide", REFERENCE, REG)
    scans = review.scans(key)
    for scan in scans:
        evidence = next(c for c in scan["paper_checks"] if c["slot"] == "DR08")
        assert evidence["kind"] == "raised"
        assert abs(evidence["corrected_height_mm"] - 14) <= 4
    from scripts.table_advisor import public_ownership, stable

    hand, items = stable(scans, "slide")
    assert len(hand) == 16
    assert public_ownership(items, {}) == [
        dict(slot="DR08", tile="4p", seat=1, confirmed=False)
    ]
