"""Tests for centroid_spheres: spheres at label centroids, round in um."""
import sys
from pathlib import Path

_root = Path(__file__).resolve().parent.parent
for _p in (str(_root / "src"), str(_root)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import numpy.testing as npt

import centroid_spheres as cs


def test_label_centroids():
    labels = np.zeros((5, 10, 10), np.int32)
    labels[1:4, 2:5, 2:5] = 3
    labels[2, 7, 7] = 8
    centroids = cs.label_centroids(labels)
    assert set(centroids) == {3, 8}
    npt.assert_allclose(centroids[3], (2, 3, 3))
    npt.assert_allclose(centroids[8], (2, 7, 7))


def test_sphere_is_round_in_um_and_stretched_by_z_radius():
    spacing = (2.0, 0.5, 0.5)
    shape = (15, 21, 21)
    zz, yy, xx = np.indices(shape)
    for z_radius, semi_z in ((None, 1.0), (4.0, 4.0)):
        region, distance = cs.sphere_distance((7, 10, 10), spacing, 1.0, z_radius, shape)
        painted = np.zeros(shape, bool)
        painted[region] = distance <= 1 + 1e-9
        inside = (((zz - 7) * 2.0 / semi_z) ** 2 + ((yy - 10) * 0.5) ** 2
                  + ((xx - 10) * 0.5) ** 2) <= 1.0
        npt.assert_array_equal(painted, inside)


def test_overlapping_spheres_go_to_the_nearest_centre():
    shape = (9, 9, 21)
    spheres = cs.paint_spheres(shape, {1: (4, 4, 6), 2: (4, 4, 12)}, (1.0, 1.0, 1.0), 4.0)
    zz, yy, xx = np.indices(shape)
    d1 = (zz - 4) ** 2 + (yy - 4) ** 2 + (xx - 6) ** 2
    d2 = (zz - 4) ** 2 + (yy - 4) ** 2 + (xx - 12) ** 2
    expected = np.where((d1 <= 16) & ((d1 <= d2) | (d2 > 16)), 1,
                        np.where(d2 <= 16, 2, 0))
    npt.assert_array_equal(spheres, expected)


def test_spheres_on_one_centre_go_whole_to_the_earlier_id():
    """Two labels whose centroids round to the same voxel (one nucleus split
    in two): the sphere is not split voxel by voxel by rounding noise."""
    spheres = cs.paint_spheres((20, 60, 60), {1887: (10.2, 30.1, 30.3),
                                              1889: (9.9, 29.8, 30.4)},
                               (2.0, 0.461, 0.461), 2.5)
    assert set(np.unique(spheres)) == {0, 1887}


def test_spheres_are_cut_at_the_volume_edge():
    spheres = cs.paint_spheres((3, 9, 9), {5: (0, 0, 0)}, (1.0, 1.0, 1.0), 2.0)
    assert spheres[0, 0, 0] == 5 and spheres.shape == (3, 9, 9)
    assert (spheres == 5).sum() == sum(
        1 for z in range(3) for y in range(9) for x in range(9)
        if z * z + y * y + x * x <= 4)
