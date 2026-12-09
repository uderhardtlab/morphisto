"""
tests/test_dataset_range.py
Dataset range (src/normalization.py): a crop is normalized with the tissue
range of its uncropped original -- chosen by the user -- computed once and
stored with it, so every crop of a dataset gets the same numbers.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import normalization as nz  # noqa: E402
from ims_writer import write_ims  # noqa: E402


def test_crops_share_the_dataset_range(tmp_path):
    rng = np.random.default_rng(0)
    vol = np.zeros((40, 64, 64), np.uint16)
    vol[:, :, :32] = rng.integers(10, 60, (40, 64, 32))       # dim tissue
    vol[:, :, 32:] = rng.integers(200, 900, (40, 64, 32))     # bright tissue
    write_ims(tmp_path / "brain.ims", vol[None], voxel_um=(1, 1, 1))

    whole = nz.dataset_range(tmp_path / "brain.ims", 0)
    expect = np.percentile(vol[vol > 2], [1, 99])
    np.testing.assert_allclose(whole["lowhigh"], expect, rtol=0.02)
    again = nz.dataset_range(tmp_path / "brain.ims", 0)
    assert again == whole                                        # stored, read back
    # the crops' own tissue ranges differ -- which is what this avoids
    assert nz.tissue_range(vol[:, :, 40:])[0] > whole["lowhigh"][0] + 50
    store = tmp_path / "brain_dataset_range.json"
    assert store.is_file() and "ch0_t2_p1-99" in json.loads(store.read_text())


def test_selector_preselects_dataset_range(tmp_path):
    vol = np.full((8, 32, 32), 100, np.uint16)
    vol[:, :, 16:] = 500
    write_ims(tmp_path / "s.ims", vol[None], voxel_um=(1, 1, 1))
    # a crop is loaded; its original was chosen by the user
    sel = nz.NormalizationSelector(image=vol[:, :, 16:], original_path=str(tmp_path / "s.ims"),
                                   channel=0)
    assert sel.selected["mode"] == "dataset"
    low, high = sel.get_normalize_param()["lowhigh"]
    assert low == pytest.approx(100) and high == pytest.approx(500)
    assert "s.ims" in sel.ranges["dataset"]["detail"]


def test_missing_original_is_an_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        nz.dataset_range(tmp_path / "nope.ims", 0)
