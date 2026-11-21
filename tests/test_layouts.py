from collections import Counter

import numpy as np
import pytest

from xlerobot_mahjong.layouts import RULESETS, table_config, tile_set
from xlerobot_mahjong.scene import Scene


@pytest.mark.parametrize("variant", ["taiwanese", "riichi"])
@pytest.mark.parametrize("stage", ["walls", "dealt", "playing"])
def test_layout_inventory_geometry_and_physics(variant, stage):
    cfg = table_config(variant, stage)
    placements = cfg["table_fixture"]["placements"]
    assert cfg["count"] == RULESETS[variant]["tiles"]
    assert Counter(cfg["tile_identities"]) == Counter(tile_set(variant == "taiwanese"))
    if stage == "walls":
        assert len(placements) == 4 * RULESETS[variant]["stacks"] * 2
    if stage == "dealt":
        hands = Counter(p["seat"] for p in placements if p["zone"] == "hand")
        assert hands["east"] == RULESETS[variant]["hand"] + 1
        assert all(
            hands[s] == RULESETS[variant]["hand"] for s in ["south", "west", "north"]
        )
    scene = Scene(cfg)
    initial = scene.data.qpos.copy()
    assert all(c.dist > -0.00001 for c in scene.data.contact)
    scene.step(3)
    for i in range(cfg["count"]):
        assert (
            np.linalg.norm(scene.tile_pose(i)[:3] - np.array(placements[i]["pose"][:3]))
            < 0.003
        )
        assert abs(np.dot(scene.tile_pose(i)[3:], placements[i]["pose"][3:])) > 0.999
    assert np.max(np.abs(scene.data.qvel)) < 0.001
    assert not scene.outside_workspace()
    scene.reset()
    np.testing.assert_allclose(scene.data.qpos, initial, atol=1e-12)


def test_layout_unknown_variant_rejected():
    with pytest.raises(ValueError):
        table_config("unknown")
