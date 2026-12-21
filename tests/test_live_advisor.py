"""Integrated camera socket and advisor, using numeric detector fixtures only."""

import json
import time
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.commission_table import ROOT
from scripts.live_yolo import CHECKPOINT, SHAPE, LiveView, exchange
from scripts.physical_session import Session, read_json
from scripts.table_advisor import Advisor, draw_hint, marks_for, public_ownership

POSE = (
    ROOT
    / json.loads((ROOT / "configs/stand_setup.json").read_text())["table_calibration"]
)
HAND = "1m 1m 3m 4m 5m 6s 7s 8s 1p 2p 3p 7p 8p 1z 1z 2z".split()


def test_live_confirmation_public_history_and_green_wall(tmp_path):
    session = Session(tmp_path / "capture", POSE, device_map={})
    advisor = Advisor(session.path, True, "slide")
    image = np.full(SHAPE, 150, np.uint8)
    # A green patch at a projected wall cell should never supply a tile face.
    for x, y in advisor.samples[0, 1]:
        image[y, x] = [45, 112, 60]
    preview = SimpleNamespace(error=None, get=lambda: (None, 0))
    view = LiveView(preview, recording=session)
    seat = 1

    def sample(discard=False):
        now = time.monotonic() - 0.05
        feeds = {
            name: SimpleNamespace(error=None, get=lambda: (image, now))
            for name in ("rgb", "left", "right")
        }
        feeds["depth"] = SimpleNamespace(
            error=None, get=lambda: (np.ones((480, 848), np.uint16), now)
        )
        session.collect(feeds)
        stamp, rgb = exchange(view.path, b"\n")
        assert stamp == round(now * 1e9) and np.array_equal(rgb, image)

        def box(point, tile):
            x, y = point
            return dict(box=[x - 4, y - 4, x + 4, y + 4], tile=tile, confidence=0.98)

        boxes = [box(p, t) for p, t in zip(session.survey.rack(), HAND)]
        if discard:
            _, x, y = next(m for m in marks_for("slide") if m[0] == "DR01")
            boxes.append(box(session.survey.project([[x, y, 14]])[0], "1z"))
        result = dict(
            boxes=boxes,
            stamp=stamp,
            pose_sha256=session.survey.version,
            weights=CHECKPOINT,
            inference_ms=8,
        )
        assert exchange(view.path, json.dumps(result).encode() + b"\n") == (None, None)
        assert read_json(session.path / "latest_detection.json")["bundle"] == str(stamp)
        return advisor.describe(str(stamp))

    def confirm(data, action):
        assert action in data["actions"]
        advisor.inspect(
            data["bundle"],
            dict(
                sequence=data["sequence"],
                reviewed=True,
                dealer=seat,
                drawable=64,
                action=action,
                discard=(data.get("claim_window") or {}).get("discard"),
                responses={"0": "PASS", "2": "PASS", "3": "PASS"}
                if data.get("claim_window")
                else None,
            ),
        )

    try:
        for _ in range(3):
            data = sample()
        assert data["wall"] == ["green"] + ["unknown"] * 39
        assert data["observed"] == HAND
        confirm(data, "Start hand")
        data = sample()
        assert data["draw_hint"] == "W01 upper"
        confirm(data, "Confirm draw")
        for _ in range(3):
            data = sample(True)
        assert data["ownership"] == [
            dict(slot="DR01", seat=1, tile="1z", confirmed=False)
        ]
        assert data["decision"]["action"] == "PON"
        assert data["decision"]["response_scores"]
        assert read_json(session.path / "turn.json")["state"]["sequence"] == 2
        confirm(data, "Confirm discard")
        data = sample(True)
        assert data["ownership"][0]["confirmed"]
        assert data["target"]["slot"] == "DR01"
        confirm(data, "All players passed")
        assert sample(True)["draw_hint"] == "W01 lower"
    finally:
        view.close()


@pytest.mark.parametrize("wrong", ["pose_sha256", "weights"])
def test_mismatched_worker_blocked(tmp_path, wrong):
    session = Session(tmp_path / "case", POSE, device_map={})
    now = time.monotonic() - 0.01
    rgb = np.full(SHAPE, 140, np.uint8)
    feed = SimpleNamespace(error=None, get=lambda: (rgb, now))
    session.collect({name: feed for name in ("rgb", "depth", "left", "right")})
    view = LiveView(feed, recording=session)
    try:
        stamp, _ = exchange(view.path, b"\n")
        result = dict(
            stamp=stamp,
            boxes=[],
            pose_sha256=session.survey.version,
            weights=CHECKPOINT,
            inference_ms=8,
        )
        result[wrong] = "wrong"
        exchange(view.path, json.dumps(result).encode() + b"\n")
        assert "disagree" in view.read()["error"]
        assert not (session.path / "latest_detection.json").exists()
    finally:
        view.close()


def test_shared_ownership_and_counting():
    extra = {"DX05": dict(tile="1z")}
    assert public_ownership(extra, {})[0]["seat"] is None
    assert public_ownership(extra, {"DX05": dict(tile="1z", seat=3)})[0]["seat"] == 3
    events = [
        "HAND_STARTED",
        "DRAW_CONFIRMED",
        "DISCARD_CONFIRMED",
        "KONG_CONFIRMED",
        "FLOWER_CONFIRMED",
        "REPLACEMENT_DRAW_CONFIRMED",
    ]
    records = [dict(drawable=64, event=dict(event_type=event)) for event in events]
    assert draw_hint(records, "awaiting_draw") == "W01 lower"
    assert draw_hint(records, "awaiting_replacement_draw") == "W39 upper"
    assert draw_hint(records, "awaiting_response") is None
