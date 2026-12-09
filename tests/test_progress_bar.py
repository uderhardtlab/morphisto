"""
tests/test_progress_bar.py
The shared progress bar (src/morphisto_widgets.py): fraction, counts,
elapsed time and an estimate of the time left; green when done, red on
failure.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import morphisto_widgets as mw  # noqa: E402


def test_progress_bar_shows_counts_elapsed_and_time_left(monkeypatch):
    clock = iter([100.0, 160.0, 220.0])
    monkeypatch.setattr(mw.time, "time", lambda: next(clock))
    bar = mw.ProgressBar("Writing:")
    bar.update(1, 4)                                  # 60 s for 1 of 4
    assert bar.bar.value == 0.25
    assert "25%" in bar.label.value and "1/4" in bar.label.value
    assert "1 min elapsed" in bar.label.value and "~3 min left" in bar.label.value
    bar.update(4, 4)
    assert bar.bar.bar_style == "success" and "left" not in bar.label.value


def test_progress_bar_turns_red_on_failure():
    bar = mw.ProgressBar()
    bar.fail()
    assert bar.bar.bar_style == "danger"


def test_durations_read_naturally():
    assert mw.format_duration(42) == "42 s"
    assert mw.format_duration(730) == "12 min"
    assert mw.format_duration(3900) == "1 h 05 min"
