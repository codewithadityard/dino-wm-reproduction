"""Every script loads: the runner-side ones import, the two that run inside the DINO-WM venv byte-compile
(they import the official repo's modules, e.g. `plan`, so they only import there)."""
import importlib
import py_compile
from pathlib import Path

import pytest

RUNNER_SIDE = ["scripts.p2_env", "scripts.p2_setup", "scripts.p2_run", "scripts.make_readme", "scripts.kaggle_run",
               "scripts.build_runner_notebook", "p2.stats", "p2.cem_diag"]
VENV_SIDE = ["scripts/p2_fastdata.py", "scripts/p2_pred_error.py", "scripts/p2_cem_diag_plan.py"]  # copied into the official repo by p2_run


def test_every_script_is_listed():
    listed = {m.replace(".", "/") + ".py" for m in RUNNER_SIDE} | set(VENV_SIDE)
    assert {p.as_posix() for p in Path("scripts").glob("*.py")} <= listed


@pytest.mark.parametrize("module", RUNNER_SIDE)
def test_runner_side_imports(module):
    importlib.import_module(module)


@pytest.mark.parametrize("path", VENV_SIDE)
def test_venv_side_compiles(path):
    py_compile.compile(path, doraise=True)
