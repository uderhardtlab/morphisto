"""
tests/test_plot_style.py
plot_style must work without seaborn: the deepcadrt environment has none,
and morphisto_init.init() sets the plot theme in every notebook.
"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import plot_style  # noqa: E402


def test_set_theme_without_seaborn(monkeypatch):
    monkeypatch.setitem(sys.modules, "seaborn", None)
    try:
        style = importlib.reload(plot_style)
        assert style.HAS_SEABORN is False
        style.set_theme("light", verbose=False)
        import matplotlib.pyplot as plt

        cycle = [c["color"] for c in plt.rcParams["axes.prop_cycle"]]
        assert cycle[: len(style.CATEGORICAL_COLORS)] == list(
            style.CATEGORICAL_COLORS
        )
    finally:
        monkeypatch.undo()
        importlib.reload(plot_style)
