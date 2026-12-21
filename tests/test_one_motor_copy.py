"""The dashboard process must hold ONE copy of grasp_tile, whatever its page loaded first (2026-12-17: the "Take a tile"
tab loaded a second one on the first status poll, so every flip was refused until the cause was found).

Each case runs in its own process: in the shared test process another test may already have loaded either copy."""
import ast
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
ENTRY = ("play_table", "web_motion")


def loaded_by_the_dashboard():
    """Every scripts module the dashboard can load, also from inside its functions."""
    seen, todo = [], list(ENTRY)
    while todo:
        name = todo.pop(0)
        path = ROOT / "scripts" / f"{name}.py"
        if name in seen or not path.exists():
            continue
        seen.append(name)
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.ImportFrom) and node.module == "scripts":
                todo += [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and (node.module or "").startswith("scripts."):
                todo.append(node.module.split(".")[1])
            elif isinstance(node, ast.Import):
                todo += [a.name.split(".")[1] for a in node.names if a.name.startswith("scripts.")]
    return seen


def run(code):
    env = dict(os.environ, PYTHONPATH=f"{ROOT / 'src'}{os.pathsep}{ROOT}")
    r = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr[-3000:]


FLIP = "from scripts import grasp_tile as gt, web_flip; ft = web_flip.flip_module(); assert ft.gt is gt is ft.st.gt; "


def test_the_scan_finds_the_tabs():
    assert {"web_take", "hand_move", "web_flip", "hu_push", "web_dual_hu"} <= set(loaded_by_the_dashboard())


@pytest.mark.parametrize("first", ["web_take", "transfer_zone", "web_dual_hu"])
def test_flip_works_after_another_tab_was_used(first):
    run(f"from scripts import web_motion, {first}; " + FLIP)


def test_flip_works_after_everything_the_dashboard_can_load():
    lines = "".join(f"import scripts.{m}\n" for m in loaded_by_the_dashboard())
    run(lines + FLIP)


def test_take_works_after_the_flip():
    run(FLIP + "from scripts import web_take, hand_move; assert hand_move.gt is gt")
