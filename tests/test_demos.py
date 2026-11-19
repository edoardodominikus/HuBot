"""Smoke tests for all four public commands, including measured task outcomes."""

import subprocess
import sys

import pytest


@pytest.mark.parametrize(
    "module",
    ["view_scene", "single_arm_control", "single_arm_pick_place", "dual_arm_sort"],
)
def test_public_demo(module, tmp_path):
    args = [sys.executable, "-m", "demos." + module, "--headless"]
    if module == "view_scene":
        args += ["--output", str(tmp_path / "scene.png")]
    elif module != "single_arm_control":
        args += ["--output-dir", str(tmp_path)]
    result = subprocess.run(args, text=True, capture_output=True, timeout=45)
    assert result.returncode == 0, result.stdout + result.stderr
    assert '"success": true' in result.stdout
