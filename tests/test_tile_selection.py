import numpy as np
import pytest
import yaml

from demos.select_tiles import definitions, run_case
from xlerobot_mahjong.manipulation import (
    MujocoRobotBackend,
    OraclePerception,
    TileState,
)
from xlerobot_mahjong.planning import TaskCoordinator, TileSelectionError
from xlerobot_mahjong.scene import ROOT, Scene


@pytest.mark.parametrize("case_name", list(definitions()["cases"]))
def test_requested_tile_is_physically_selected(case_name, tmp_path):
    result = run_case(case_name, definitions()["cases"][case_name], tmp_path)
    assert result["success"], result


def test_type_and_instance_are_distinct_and_unknown_faces_refused():
    cfg = yaml.safe_load((ROOT / "configs/simulation.yaml").read_text())
    cfg["tile_identities"] = ["5p", "5p", "1m", "7s"]
    scene = Scene(cfg, arms=1)
    observed = OraclePerception(scene).observe()
    assert observed[0].tile_type == observed[1].tile_type == "5p"
    assert observed[0].identity != observed[1].identity
    unknown = TileState(0, np.array([-0.07, -0.14, 0.008]), np.array([1, 0, 0, 0]))
    coordinator = TaskCoordinator({"left": MujocoRobotBackend(scene)})
    with pytest.raises(TileSelectionError, match="not observed"):
        coordinator.select_tile([unknown], "5p", [-0.04, -0.205, 0.008])
