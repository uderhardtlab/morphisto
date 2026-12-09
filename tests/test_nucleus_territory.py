"""Tests for nucleus_territory: nearest-nucleus owner and distance maps."""
import sys
from pathlib import Path

_root = Path(__file__).resolve().parent.parent
for _p in (str(_root / "src"), str(_root)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import pytest

import nucleus_territory as nt

SPACING = (2.0, 0.5, 0.5)


def _volume(shape=(7, 16, 18)):
    """Three nuclei of different sizes, one cut by the volume border."""
    labels = np.zeros(shape, np.int32)
    labels[3, 4:7, 3:6] = 1
    labels[2:5, 9:13, 10:14] = 2
    labels[0, 14:16, 0:3] = 3
    return labels


def _brute_force(labels, spacing, max_um):
    """Distance (um) to the nearest nucleus voxel and, where one label is
    strictly nearest, its id (0 where two labels tie)."""
    grid = np.indices(labels.shape).reshape(3, -1).T
    per_label = []
    for lid in range(1, labels.max() + 1):
        pts = np.argwhere(labels == lid)
        d = np.sqrt((((grid[:, None, :] - pts[None]) * spacing) ** 2).sum(-1)).min(1)
        per_label.append(d)
    per_label = np.array(per_label)
    order = np.sort(per_label, axis=0)
    nearest = order[0].reshape(labels.shape)
    unique = (order[1] - order[0] > 1e-9).reshape(labels.shape)
    owner = (np.argmin(per_label, axis=0) + 1).reshape(labels.shape)
    owner = np.where(unique, owner, 0)
    return nearest, owner, unique


def test_matches_brute_force():
    labels = _volume()
    owner, dist = nt.territory_map(labels, SPACING, max_um=3.0, gpu=False)
    nearest, true_owner, unique = _brute_force(labels, SPACING, 3.0)
    within = nearest <= 3.0
    assert owner.dtype == labels.dtype and dist.dtype == np.float32
    np.testing.assert_allclose(dist[within], nearest[within], rtol=1e-6)
    assert np.isinf(dist[~within]).all() and (owner[~within] == 0).all()
    assert np.array_equal(owner[within & unique], true_owner[within & unique])
    assert np.array_equal(owner[labels > 0], labels[labels > 0])
    assert (dist[labels > 0] == 0).all()


def test_block_size_does_not_change_result():
    labels = _volume()
    a = nt.territory_map(labels, SPACING, 3.0, block=2, gpu=False)
    b = nt.territory_map(labels, SPACING, 3.0, block=64, gpu=False)
    assert all(np.array_equal(x, y) for x, y in zip(a, b))


def test_planes_without_nuclei_in_reach():
    labels = np.zeros((12, 6, 6), np.int32)
    labels[0, 2, 2] = 5
    owner, dist = nt.territory_map(labels, SPACING, 3.0, block=2, gpu=False)
    assert owner[1, 2, 2] == 5 and dist[1, 2, 2] == pytest.approx(2.0)
    assert (owner[2:] == 0).all() and np.isinf(dist[2:]).all()      # > 3 um away


@pytest.mark.skipif(not nt.gpu_available(), reason="no usable GPU")
def test_gpu_matches_cpu():
    labels = _volume()
    owner, dist = nt.territory_map(labels, SPACING, 3.0, block=3, gpu=True)
    nearest, true_owner, unique = _brute_force(labels, SPACING, 3.0)
    within = nearest <= 3.0
    np.testing.assert_allclose(dist[within], nearest[within], rtol=1e-5)
    assert np.isinf(dist[~within]).all()
    assert np.array_equal(owner[within & unique], true_owner[within & unique])
