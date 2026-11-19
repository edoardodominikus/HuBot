import pytest
import yaml

from demos.lack_wall_turn import run_turn as run_lack_wall_turn
from demos.playing_turn import run_turn
from xlerobot_mahjong.scene import ROOT
from xlerobot_mahjong.turns import PlayerTurn


@pytest.mark.parametrize("side", ["left", "right"])
def test_lack_discard_then_draw_from_wall(side, tmp_path):
    rig = yaml.safe_load((ROOT / "configs/lack_d435i.yaml").read_text())
    settings = yaml.safe_load((ROOT / "configs/lack_wall_turn.yaml").read_text())
    result = run_lack_wall_turn(side, rig, settings[side], tmp_path, False, 1, 2)
    assert result["success"], result
    assert result["physical_tile_count"] == 136
    discard, draw = result["operations"]
    assert discard["operation"] == "discard" and discard["face_up_alignment"] > 0.98
    assert draw["wall_stack"] == "near" and draw["face_up_alignment"] < -0.98
    assert draw["initial_position_m"][2] > 0.020
    assert draw["grasp"]["min_hold_lift_mm"] > 25
    assert discard["tile_id"] != draw["tile_id"]


def test_lack_reveal_stands_the_draw_and_reads_the_face(tmp_path):
    rig = yaml.safe_load((ROOT / "configs/lack_d435i.yaml").read_text())
    settings = yaml.safe_load((ROOT / "configs/lack_wall_turn.yaml").read_text())
    result = run_lack_wall_turn(
        "right", rig, settings["right"], tmp_path, False, 1, 2, reveal=True
    )
    assert result["success"], result
    discard, draw = result["operations"]
    assert discard["face_up_alignment"] > 0.98
    assert draw["wall_stack"] == "near"
    assert draw["first_regrasp"]["success"] and draw["second_regrasp"]["success"]
    assert draw["upright_alignment"] > 0.98 and draw["player_facing_alignment"] > 0.98
    assert draw["position_error_mm"] < 4
    assert discard["motion"]["park_moves"] == 0
    assert draw["motion"]["park_moves"] == 1
    assert result["rgb_readout"]["tile_type"] == draw["tile_type"] == "8s"


@pytest.mark.parametrize("hand_size", [13, 16])
@pytest.mark.parametrize("discard", ["1m", "5p"])
def test_physical_draw_discard_turn(hand_size, discard, tmp_path):
    result = run_turn(hand_size, discard, output_dir=tmp_path)
    assert result["success"], result
    assert [r["hand_count"] for r in result["hand_history"]] == [
        hand_size,
        hand_size + 1,
        hand_size,
        hand_size,
    ]
    assert result["phase"] == "complete"
    assert result["physical_tile_count"] == hand_size + 1
    assert len(result["operations"]) == (2 if discard == "5p" else 3)


def test_unavailable_discard_refuses_before_drawing(tmp_path):
    result = run_turn(16, "7z", output_dir=tmp_path, expect_refusal=True)
    assert result["success"] and result["robot_state_unchanged"], result
    assert result["operations"] == []
    assert result["phase"] == "ready"
    assert len(result["final_hand_instances"]) == 16


def test_turn_order_and_duplicate_draw_are_rejected():
    turn = PlayerTurn(set(range(16)), 16)
    with pytest.raises(ValueError):
        turn.confirm_discard(0)
    turn.confirm_draw(16)
    with pytest.raises(ValueError):
        turn.confirm_draw(16)
    with pytest.raises(ValueError):
        turn.confirm_discard(55)
    turn.confirm_discard(0)
    with pytest.raises(ValueError):
        turn.confirm_discard(1)
    turn.finish()
    assert len(turn.hand) == 16


def test_invalid_hand_configuration_rejected():
    with pytest.raises(ValueError):
        PlayerTurn({0, 1}, 2)
    with pytest.raises(ValueError):
        PlayerTurn(set(range(13)), 0)
