"""Tests for fine-tuned Cellpose model discovery (src/widgets.py).

Cellpose writes model weights without a file extension, next to small
side-car files (``*_norm.json``, ``*_notes.txt``); the picker must list the
weights and skip the side-cars.
"""
import os
import sys
import time
from pathlib import Path

_root = Path(__file__).resolve().parent.parent
for _p in (str(_root / "src"), str(_root)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import pytest

from widgets import find_cellpose_models


def _touch(path: Path, size: int, mtime: float) -> Path:
    path.write_bytes(b"\0" * size)
    os.utime(path, (mtime, mtime))
    return path


def test_find_cellpose_models_orders_and_filters(tmp_path):
    now = time.time()
    old = _touch(tmp_path / "nuclei_finetuned_20260121_1608", 2_000_000, now - 100)
    new = _touch(tmp_path / "nuclei_finetuned_20260803_1548", 2_000_000, now)
    pt = _touch(tmp_path / "weights.pt", 2_000_000, now - 50)
    _touch(tmp_path / "nuclei_finetuned_20260803_1548_norm.json", 200, now)
    _touch(tmp_path / "nuclei_finetuned_20260127_1415_notes.txt", 200, now)
    _touch(tmp_path / "training_curve.png", 2_000_000, now)
    _touch(tmp_path / "tiny", 10, now)
    (tmp_path / "subdir").mkdir()

    found = find_cellpose_models(tmp_path)
    assert found == [new, pt, old]


def test_find_cellpose_models_missing_dir(tmp_path):
    assert find_cellpose_models(tmp_path / "nope") == []
    assert find_cellpose_models(None) == []
    assert find_cellpose_models("") == []


def test_real_models_folder_is_found():
    models = _root / "results" / "repair_model" / "models"
    if not models.is_dir():
        pytest.skip("no local models folder")
    names = [p.name for p in find_cellpose_models(models)]
    assert names, "expected fine-tuned models in results/repair_model/models"
    assert not any(n.endswith((".json", ".txt")) for n in names)
