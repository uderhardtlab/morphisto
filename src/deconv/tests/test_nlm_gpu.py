"""Tests for deconv.nlm_gpu.

The reference is a direct transcription of the non-local means definition --
every voxel against every voxel in its search window, no shifts, no boxes --
so it independently checks the shift-and-box formulation the GPU path uses.
"""
from __future__ import annotations

import numpy as np
import pytest

from deconv.nlm_gpu import (
    HAS_CUPY,
    _offsets,
    denoise_nlm_gpu,
    nlm_search_window,
)

pytestmark = pytest.mark.skipif(not HAS_CUPY, reason="requires CuPy")


def _brute_force_nlm(image, h, sigma, patch_size, distance):
    """Textbook NLM, O(n * window * patch).  Small volumes only."""
    o = patch_size // 2
    pad = 2 * distance + o
    p = np.pad(image, pad, mode="reflect").astype(np.float64)
    n = image.shape
    acc = np.zeros(n)
    wsum = np.zeros(n)
    var_sum = 2.0 * sigma ** 2 * patch_size ** 3
    for tz in range(-distance, distance + 1):
        for ty in range(-distance, distance + 1):
            for tx in range(-distance, distance + 1):
                for iz in range(n[0]):
                    for iy in range(n[1]):
                        for ix in range(n[2]):
                            c = (iz + pad, iy + pad, ix + pad)
                            q = (c[0] + tz, c[1] + ty, c[2] + tx)
                            a = p[c[0] - o:c[0] + o + 1,
                                  c[1] - o:c[1] + o + 1,
                                  c[2] - o:c[2] + o + 1]
                            b = p[q[0] - o:q[0] + o + 1,
                                  q[1] - o:q[1] + o + 1,
                                  q[2] - o:q[2] + o + 1]
                            ssd = float(((a - b) ** 2).sum()) - var_sum
                            w = np.exp(-max(ssd, 0.0)
                                       / (h * h * patch_size ** 3))
                            acc[iz, iy, ix] += w * p[q]
                            wsum[iz, iy, ix] += w
    return acc / wsum


def test_matches_brute_force():
    rng = np.random.default_rng(1)
    img = rng.normal(10.0, 1.0, (12, 12, 12)).astype(np.float32)
    ref = _brute_force_nlm(img, h=0.8, sigma=1.0, patch_size=3, distance=2)
    got = denoise_nlm_gpu(img, h=0.8, sigma=1.0, patch_size=3,
                          patch_distance=2)
    assert np.abs(ref - got).max() < 1e-4


def test_tiling_matches_untiled():
    """A tiled run must reproduce the untiled one, halo included."""
    rng = np.random.default_rng(2)
    img = rng.normal(5.0, 1.0, (40, 24, 24)).astype(np.float32)
    kw = dict(h=1.2, sigma=1.0, patch_size=3, patch_distance=3)
    whole = denoise_nlm_gpu(img, tile_z=1000, **kw)
    tiled = denoise_nlm_gpu(img, tile_z=7, **kw)
    assert np.abs(whole - tiled).max() < 1e-4


def test_anisotropic_window_is_cheaper_and_sane():
    rng = np.random.default_rng(3)
    img = rng.normal(5.0, 1.0, (16, 32, 32)).astype(np.float32)
    full = denoise_nlm_gpu(img, h=1.5, patch_distance=4)
    thin = denoise_nlm_gpu(img, h=1.5, patch_distance=4,
                           search_window=(1, 4, 4))
    assert len(_offsets(1, 4, 4)) < len(_offsets(4, 4, 4))
    # Both must smooth; the thinner window simply averages fewer neighbours.
    assert full.std() < img.std()
    assert thin.std() < img.std()
    assert full.std() <= thin.std() + 1e-3


def test_denoising_reduces_noise_and_keeps_structure():
    rng = np.random.default_rng(4)
    z, y, x = np.indices((24, 64, 64)).astype(np.float32)
    truth = 20.0 + 100.0 * (x > 32)
    noisy = rng.normal(truth, 5.0).astype(np.float32)
    out = denoise_nlm_gpu(noisy, h=2.0, sigma=5.0, patch_distance=4)
    assert np.abs(out - truth).mean() < np.abs(noisy - truth).mean() / 2
    # The step must survive: means either side stay put.
    assert abs(out[:, :, :28].mean() - 20.0) < 2.0
    assert abs(out[:, :, 36:].mean() - 120.0) < 2.0


def test_constant_volume_is_preserved():
    img = np.full((10, 16, 16), 7.5, dtype=np.float32)
    out = denoise_nlm_gpu(img, h=1.5, patch_distance=3)
    assert np.allclose(out, 7.5, atol=1e-4)


def test_offsets_cover_half_the_window():
    for dz, dy, dx in [(1, 1, 1), (2, 3, 3), (5, 5, 5)]:
        n = (2 * dz + 1) * (2 * dy + 1) * (2 * dx + 1)
        offs = _offsets(dz, dy, dx)
        assert len(offs) == (n - 1) // 2
        # No offset and its negation both present, and never the zero shift.
        s = set(offs)
        assert (0, 0, 0) not in s
        assert not any((-t[0], -t[1], -t[2]) in s for t in offs)


def test_search_window_follows_anisotropy():
    assert nlm_search_window(5, None) == (5, 5, 5)
    assert nlm_search_window(5, (2.6, 1.0, 1.0)) == (2, 5, 5)
    assert nlm_search_window(5, (1.0, 1.0, 1.0)) == (5, 5, 5)
    # Never wider than the lateral window, never degenerate.
    assert nlm_search_window(5, (0.2, 1.0, 1.0)) == (5, 5, 5)
    assert nlm_search_window(3, (100.0, 1.0, 1.0)) == (1, 3, 3)


def test_rejects_non_3d_input():
    with pytest.raises(ValueError):
        denoise_nlm_gpu(np.zeros((8, 8), dtype=np.float32), h=1.0)
