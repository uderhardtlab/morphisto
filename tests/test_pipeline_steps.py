"""
tests/test_pipeline_steps.py
The step bar of the notebooks (morphisto_widgets.PIPELINE_STEPS) and the
results folders of morphisto_init follow the lettered notebooks in notebooks/morphisto/:
every step names an existing notebook, every lettered notebook is a step.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import morphisto_widgets as mw  # noqa: E402
from morphisto_init import _NOTEBOOK_NAMES  # noqa: E402

LETTERED = {p.stem for p in (ROOT / "notebooks" / "morphisto").glob("[A-W]_*.ipynb")}


def test_every_step_names_an_existing_notebook():
    for step in mw.PIPELINE_STEPS:
        assert step in mw.STEP_NAMES, step
        assert _NOTEBOOK_NAMES.get(step) in LETTERED, step


def test_every_lettered_notebook_is_a_step():
    assert {name[0] for name in LETTERED} == set(mw.PIPELINE_STEPS)
