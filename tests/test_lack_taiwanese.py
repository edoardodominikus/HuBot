from collections import Counter

from demos.lack_taiwanese import taiwanese_fixture
from xlerobot_mahjong.layouts import tile_set


def test_taiwanese_lack_fixture_inventory_and_zones():
    cfg = taiwanese_fixture()
    placements = cfg["player_placements"]
    assert cfg["count"] == 144
    assert Counter(cfg["tile_identities"]) == Counter(tile_set(flowers=True))
    zones = Counter(p["zone"] for p in placements)
    assert zones["robot_hand"] == 16 and zones["other_hand"] == 48
    # Flowers are never concealed in a hand.
    assert not any(p["tile_type"].endswith("f") for p in placements if "hand" in p["zone"])
    wall = sorted((p["chain_index"], p) for p in placements if p["zone"] == "wall")
    settings = cfg["taiwanese"]
    assert wall[0][1]["tile_type"] == settings["head_top"] and wall[0][1]["level"] == 1
    assert wall[-1][1]["tile_type"] == settings["tail_top"] and wall[-1][1]["level"] == 1
    assert cfg["tile_size"] == [0.022, 0.030, 0.014]


def test_concealed_hand_lies_face_down_with_peek_camera():
    import numpy as np
    import yaml
    from scipy.spatial.transform import Rotation

    from xlerobot_mahjong.scene import ROOT

    settings = yaml.safe_load((ROOT / "configs/lack_taiwanese.yaml").read_text())
    settings["hand_style"] = "concealed"
    cfg = taiwanese_fixture(settings)
    hand = [p for p in cfg["player_placements"] if p["zone"] == "robot_hand"]
    assert len(hand) == 16
    for p in hand:
        axes = Rotation.from_quat(np.roll(p["pose"][3:], -1)).as_matrix()
        assert axes[2, 2] < -0.99  # face down
        assert abs(axes[0, 1]) > 0.99  # 30 mm length points at the robot
        assert abs(p["pose"][2] - 0.007) < 0.001
    assert "peek_cam" in cfg["camera_overrides"]
