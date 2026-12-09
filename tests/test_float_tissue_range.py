"""
tests/test_float_tissue_range.py
Tissue range of float data (src/normalization.py): integer data keeps the
fixed threshold of a few grey levels, float data -- which has no fixed scale --
gets the same threshold on an 8-bit rendering of itself, so a deconvolved
volume on a 0-6 scale keeps its tissue, the normalized result does not depend
on the scale, and training (crop_norm_ranges) and inference (tissue_range,
dataset_range) apply the same rule.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import tifffile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import crop_training as ct  # noqa: E402
import normalization as nz  # noqa: E402
from ims_writer import write_ims  # noqa: E402


def _volume(scale: float = 1.0, shape=(12, 96, 96), seed: int = 0) -> np.ndarray:
    """Deconvolved-like float volume: ~0 background with ringing, nuclei ~0.6."""
    rng = np.random.default_rng(seed)
    vol = rng.normal(0.0, 0.01, shape).astype(np.float32)
    zz, yy, xx = np.mgrid[:shape[0], :shape[1], :shape[2]]
    for z, y, x in rng.integers((2, 8, 8), (shape[0] - 2, shape[1] - 8, shape[2] - 8), (25, 3)):
        r2 = (zz - z) ** 2 * 4 + (yy - y) ** 2 + (xx - x) ** 2
        vol += (rng.uniform(0.4, 0.9) * np.exp(-r2 / 30.0)).astype(np.float32)
    vol[rng.random(shape) < 2e-4] = 5.6                       # a few hot voxels
    return vol * np.float32(scale)


def test_integer_data_keeps_the_fixed_threshold():
    vol = (np.arange(4 * 32 * 32) % 200).reshape(4, 32, 32).astype(np.uint8)
    assert nz.tissue_cutoff(vol) == nz.TISSUE_THRESHOLD
    np.testing.assert_allclose(nz.tissue_range(vol), np.percentile(vol[vol > 2], [1, 99]))


def test_small_scale_float_keeps_its_tissue():
    vol = _volume()
    low, high = nz.tissue_range(vol)
    nuclei = vol[vol > 0.3]
    normalized = (np.median(nuclei) - low) / (high - low)
    assert 0.05 < normalized < 0.95            # a fixed threshold of 2 left ~nothing
    assert nz.tissue_cutoff(vol) < 0.1


def test_float_normalization_does_not_depend_on_scale():
    lo1, hi1 = nz.tissue_range(_volume(1.0))
    lo2, hi2 = nz.tissue_range(_volume(100.0))
    np.testing.assert_allclose((lo2, hi2), (100 * lo1, 100 * hi1), rtol=1e-4)


@pytest.mark.parametrize("suffix", [".tif", ".ims"])
def test_dataset_range_applies_the_same_float_rule(tmp_path, suffix):
    vol = _volume()
    path = tmp_path / f"deconv{suffix}"
    if suffix == ".tif":
        tifffile.imwrite(path, vol)
    else:
        write_ims(path, vol[None], voxel_um=(1, 1, 1))
    info = nz.dataset_range(path, 0)
    np.testing.assert_allclose(info["lowhigh"], nz.tissue_range(vol), rtol=0.03)
    stored = json.loads((tmp_path / f"deconv{nz.DATASET_RANGE_SUFFIX}").read_text())
    assert list(stored) == ["ch0_t2_p1-99_float"]      # integer keys stay as they were


def test_training_ranges_use_the_inference_rule(tmp_path):
    for i in range(3):
        img = _volume(seed=i)
        masks = (img > 0.3).astype(np.uint16)
        tifffile.imwrite(tmp_path / f"repair_20260731_12000{i}_{i + 1}_img.tif", img)
        tifffile.imwrite(tmp_path / f"repair_20260731_12000{i}_{i + 1}_masks.tif", masks)
    rows = ct.survey_repair_crops(tmp_path)
    ranges = ct.crop_norm_ranges(rows, tmp_path)
    pooled = np.concatenate([tifffile.imread(p).ravel() for p in sorted(
        tmp_path.glob("*_img.tif"))])
    expected = nz.tissue_range(pooled)
    for r in rows:
        assert ranges[r["name"]]["how"] == "pooled crops"
        np.testing.assert_allclose(ranges[r["name"]]["lowhigh"], expected, rtol=0.03)
