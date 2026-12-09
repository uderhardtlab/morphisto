"""
tests/test_ims_writer_streamed_speed.py
The streamed writer's per-slab work on all cores (src/ims_writer.py): the
threaded 2x pooling and the compiled value count give exactly what the
sequential NumPy versions give.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import numpy.testing as npt
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import ims_writer as iw  # noqa: E402


def _pool_reference(vol, axes):
    band = vol.astype(np.float32)
    for ax in sorted(axes):
        n = (band.shape[ax] // 2) * 2
        sl = [slice(None)] * band.ndim
        sl[ax] = slice(0, n)
        band = band[tuple(sl)].reshape(*band.shape[:ax], n // 2, 2,
                                       *band.shape[ax + 1:]).mean(axis=ax + 1, dtype=np.float32)
    if np.issubdtype(vol.dtype, np.integer):
        info = np.iinfo(vol.dtype)
        band = np.clip(np.rint(band), info.min, info.max)
    return band.astype(vol.dtype)


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.float32])
@pytest.mark.parametrize("axes", [[0, 1, 2], [1, 2]])
def test_threaded_pooling_equals_sequential(dtype, axes):
    rng = np.random.default_rng(0)
    vol = (rng.random((23, 31, 18)) * 250).astype(dtype)       # odd sizes: cropped
    plane = 31 * 18 * 4
    got = iw._downsample2(vol, axes, band_bytes=2 * plane)       # many bands, threaded
    npt.assert_array_equal(got, _pool_reference(vol, axes))


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
def test_value_count_equals_bincount(dtype):
    rng = np.random.default_rng(1)
    block = rng.integers(0, np.iinfo(dtype).max, (7, 50, 60), dtype=dtype)
    h = iw.ValueHistogram(dtype).add(block).add(block[:3])
    ref = np.bincount(np.concatenate([block.ravel(), block[:3].ravel()]),
                      minlength=1 << (8 * np.dtype(dtype).itemsize))
    npt.assert_array_equal(h.counts, ref)
