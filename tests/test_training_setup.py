"""
tests/test_training_setup.py
Cellpose fine-tuning setup: normalize arguments never mutate Cellpose's
module-level default, and the learning-rate schedule description matches
train_seg's schedule.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import training_utils as tu  # noqa: E402


def test_norm_dict():
    assert tu._norm_dict(False) == {"normalize": False}
    assert tu._norm_dict(True) == {"normalize": True}
    d = {"lowhigh": [1.0, 60.0]}
    out = tu._norm_dict(d)
    assert out == d and out is not d


def test_guard_restores_cellpose_default():
    models = pytest.importorskip("cellpose.models")
    before = dict(models.normalize_default)
    ref = models.normalize_default
    with tu._CellposeDefaultsGuard():
        models.normalize_default["normalize"] = False     # what train_seg does
        models.normalize_default["norm3D"] = False
    assert models.normalize_default is ref and models.normalize_default == before


def test_lr_schedule_description():
    assert "no decay" in tu.describe_lr_schedule(30)
    assert "halved every 5" in tu.describe_lr_schedule(100)
    assert "constant to epoch 50" in tu.describe_lr_schedule(100)
    assert "halved every 10" in tu.describe_lr_schedule(400)
