"""
tests/test_multichannel_edges.py
Multichannel edge landscape for the seeded watershed (src/cell_segmentation.py):
two touching cells with the same summed brightness but opposite marker mix are
separated from the individual channels and not from their composite; nuclear
holes do not ring the seeds; Z slabs give the same map as one pass; IMS boxes
read through ims_edge_map match the in-memory result.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import ndimage
from skimage import segmentation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cell_segmentation import ims_edge_map, multichannel_edge_map  # noqa: E402
from ims_writer import write_ims  # noqa: E402

SPACING = (1.2, 0.5, 0.5)
BORDER_X = 40


def _scene():
    """Cell 1 (x < 40) is bright in A, cell 2 in B; A + B is flat across the border."""
    shape = (8, 40, 60)
    _, _, xx = np.indices(shape)
    mask = np.zeros(shape, bool)
    mask[:, 5:35, 5:55] = True
    truth = np.where(mask, np.where(xx < BORDER_X, 1, 2), 0).astype(np.int32)
    nuclei = np.zeros(shape, np.int32)
    nuclei[2:6, 17:23, 14:20] = 1
    nuclei[2:6, 17:23, 44:50] = 2

    rng = np.random.default_rng(0)
    a = np.select([truth == 1, truth == 2], [1000.0, 200.0], 50.0)
    b = np.select([truth == 1, truth == 2], [200.0, 1000.0], 50.0)
    channels = []
    for ch in (a, b):
        ch[nuclei > 0] = 50.0  # nuclei are dark holes in cytoplasmic markers
        ch = ch + rng.normal(0, 20, shape)
        channels.append(np.clip(ch, 0, 65535).astype(np.uint16))
    return channels, mask, truth, nuclei


def _segment(edge_map, mask, nuclei, weight=0.7):
    dist = ndimage.distance_transform_edt(mask, sampling=SPACING)
    landscape = -(1 - weight) * dist / dist.max() + weight * edge_map
    return segmentation.watershed(landscape, markers=nuclei, mask=mask | (nuclei > 0))


def _accuracy(labels, truth, mask):
    return float((labels[mask] == truth[mask]).mean())


def test_marker_mix_border_needs_the_separate_channels():
    (a, b), mask, truth, nuclei = _scene()
    composite = (a.astype(np.uint32) + b).astype(np.uint16)

    separate = multichannel_edge_map([a, b], mask, SPACING, nuclei=nuclei)
    merged = multichannel_edge_map([composite], mask, SPACING, nuclei=nuclei)

    acc_separate = _accuracy(_segment(separate, mask, nuclei), truth, mask)
    acc_merged = _accuracy(_segment(merged, mask, nuclei), truth, mask)
    assert acc_separate >= 0.97
    assert acc_merged < acc_separate - 0.05


def test_edge_ridge_sits_on_the_border():
    (a, b), mask, _, nuclei = _scene()
    edge_map = multichannel_edge_map([a, b], mask, SPACING, nuclei=nuclei)
    profile = edge_map[4, 10:30, 25:52].mean(axis=0)  # away from the nuclei rows' ends
    assert abs(25 + int(np.argmax(profile)) - BORDER_X) <= 1


def test_nuclear_holes_do_not_ring_the_seeds():
    (a, b), mask, _, nuclei = _scene()
    rim = ndimage.binary_dilation(nuclei > 0, iterations=2) & (nuclei == 0)
    filled = multichannel_edge_map([a, b], mask, SPACING, nuclei=nuclei)
    holed = multichannel_edge_map([a, b], mask, SPACING)
    assert filled[rim].mean() < 0.5 * holed[rim].mean()


def test_output_contract():
    (a, b), mask, _, nuclei = _scene()
    edge_map = multichannel_edge_map(iter([a, b]), mask, SPACING, nuclei=nuclei)
    assert edge_map.shape == mask.shape
    assert edge_map.dtype == np.float32
    assert edge_map.min() >= 0.0 and edge_map.max() <= 1.0
    assert not edge_map[~mask].any()


def test_slabs_match_a_single_pass():
    (a, b), mask, _, nuclei = _scene()
    whole = multichannel_edge_map([a, b], mask, SPACING, nuclei=nuclei, slab_z=64)
    slabs = multichannel_edge_map([a, b], mask, SPACING, nuclei=nuclei, slab_z=1)
    np.testing.assert_allclose(slabs, whole, atol=1e-6)


def test_no_channels_is_an_error():
    _, mask, _, _ = _scene()
    with pytest.raises(ValueError):
        multichannel_edge_map([], mask, SPACING)


def test_ims_volume_and_crop_match_in_memory(tmp_path):
    (a, b), mask, _, nuclei = _scene()
    composite = (a.astype(np.uint32) + b).astype(np.uint16)
    path = write_ims(tmp_path / "cells.ims", np.stack([composite, a, b]),
                     voxel_um=SPACING, build_pyramid=False)

    full = ims_edge_map(path, [1, 2], mask, SPACING, nuclei=nuclei)
    np.testing.assert_allclose(
        full, multichannel_edge_map([a, b], mask, SPACING, nuclei=nuclei), atol=1e-6)

    box = (slice(1, 7), slice(8, 32), slice(20, 58))
    crop = ims_edge_map(path, [1, 2], mask[box], SPACING, nuclei=nuclei[box],
                        origin=(1, 8, 20))
    np.testing.assert_allclose(
        crop, multichannel_edge_map([a[box], b[box]], mask[box], SPACING,
                                    nuclei=nuclei[box]), atol=1e-6)
