"""
tests/test_shape_isotropy.py
Shape features of notebook H in micrometres, not voxels (src/morphology_pipeline.py):
masks resampled to cubic voxels before the meshes, meshes in um, orientation
read in (x, y, z), autoencoder and Zernike grids that keep each cell's aspect,
and tissue polarity on axial (sign-free) principal axes.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from morphology_config import create_default_config  # noqa: E402
from morphology_pipeline import (MorphologyPipeline, fit_to_cube,  # noqa: E402
                                 isotropic_mask)

SPACING = (2.0, 0.5, 0.5)       # z, y, x in um: 4x anisotropy


def _ellipsoid(semi_um, spacing=SPACING, pad=5):
    """Mask of an ellipsoid with semi-axes (z, y, x) in um, sampled at *spacing*."""
    half = [int(np.ceil(a / s)) + pad for a, s in zip(semi_um, spacing)]
    axes = [np.arange(-h, h + 1) * s for h, s in zip(half, spacing)]
    z, y, x = np.meshgrid(*axes, indexing="ij")
    inside = (z / semi_um[0]) ** 2 + (y / semi_um[1]) ** 2 + (x / semi_um[2]) ** 2 <= 1
    return inside.astype(np.uint8)


def _extent(mask, axis):
    other = tuple(a for a in range(3) if a != axis)
    hit = np.flatnonzero(mask.any(axis=other))
    return hit[-1] - hit[0] + 1


def _pipeline(masks, spacing=SPACING):
    pipeline = MorphologyPipeline(create_default_config())
    pipeline.individual_masks = [(i + 1, m, (0, m.shape[0], 0, m.shape[1], 0, m.shape[2]))
                                 for i, m in enumerate(masks)]
    pipeline.original_voxel_spacing = spacing
    pipeline.original_anisotropy = spacing[0] / spacing[2]
    return pipeline


# --------------------------------------------------------------------------
# Masks and grids
# --------------------------------------------------------------------------

def test_isotropic_mask_keeps_the_physical_shape():
    radius = 6.0
    iso = isotropic_mask(_ellipsoid((radius,) * 3), SPACING, 0.5)
    extents = [_extent(iso, a) * 0.5 for a in range(3)]
    # Within one plane of the image: a sampled plane stands for a 2 um slab
    np.testing.assert_allclose(extents, 2 * radius, atol=SPACING[0])
    assert max(extents) - min(extents) <= SPACING[0]
    volume = iso.sum() * 0.5 ** 3
    assert volume == pytest.approx(4 / 3 * np.pi * radius ** 3, rel=0.08)


def test_fit_to_cube_keeps_the_aspect_of_the_cell():
    grid = fit_to_cube(_ellipsoid((9.0, 3.0, 3.0)), SPACING, 32)
    assert grid.shape == (32, 32, 32)
    solid = grid > 0.5
    assert _extent(solid, 0) == pytest.approx(3 * _extent(solid, 2), rel=0.15)
    assert _extent(solid, 0) >= 28                       # longest axis fills the cube
    centre = np.argwhere(solid).mean(axis=0)
    np.testing.assert_allclose(centre, 15.5, atol=1.0)


# --------------------------------------------------------------------------
# Meshes and features
# --------------------------------------------------------------------------

def test_meshes_are_in_micrometres():
    pipeline = _pipeline([_ellipsoid((5.0, 5.0, 5.0))])
    pipeline.preprocess_masks(target_spacing=0.5, smooth_sigma=0.0, n_jobs=1)
    pipeline.extract_meshes(n_jobs=1)
    verts = pipeline.meshes[0][1]["vertices"]
    np.testing.assert_allclose(np.ptp(verts, axis=0), 10.0, atol=1.0)


def test_preprocessing_twice_gives_the_same_masks():
    pipeline = _pipeline([_ellipsoid((5.0, 4.0, 6.0))])
    first = pipeline.preprocess_masks(target_spacing=0.5, smooth_sigma=1.0, n_jobs=1)[0][1]
    again = pipeline.preprocess_masks(target_spacing=0.5, smooth_sigma=1.0, n_jobs=1)[0][1]
    np.testing.assert_array_equal(first, again)
    assert pipeline.mask_spacing == (0.5, 0.5, 0.5)


@pytest.mark.parametrize("semi, axis", [((8.0, 3.0, 3.0), "z"),
                                        ((3.0, 3.0, 9.0), "x"),
                                        ((3.0, 9.0, 3.0), "y")])
def test_orientation_follows_the_long_axis_in_the_tissue(semi, axis):
    pipeline = _pipeline([_ellipsoid(semi)])
    pipeline.preprocess_masks(target_spacing=0.5, smooth_sigma=0.0, n_jobs=1)
    pipeline.extract_meshes(n_jobs=1)
    elong, flat, spher, azimuth, elevation, xy_al, z_al, aniso = \
        pipeline.compute_orientation_features(n_jobs=1)[0]
    assert elong > 0.5
    if axis == "z":
        assert z_al > 0.95 and elevation == pytest.approx(np.pi / 2, abs=0.1)
    else:
        assert xy_al > 0.95 and 0 <= elevation < 0.1
        expect = 0.0 if axis == "x" else np.pi / 2
        diff = abs(azimuth - expect) % np.pi
        assert min(diff, np.pi - diff) < 0.1
    assert 0 <= azimuth < np.pi


def test_a_cell_flat_in_voxels_but_long_in_um_is_elongated():
    # 8 um along Z = 4 planes, 3 um across = 6 pixels: flat in voxel space
    pipeline = _pipeline([_ellipsoid((8.0, 3.0, 3.0))])
    pipeline.preprocess_masks(target_spacing=0.5, smooth_sigma=0.0, n_jobs=1)
    pipeline.extract_meshes(n_jobs=1)
    features = pipeline.compute_orientation_features(n_jobs=1)[0]
    assert features[6] > 0.95                            # z_alignment


def test_autoencoder_grids_keep_the_aspect():
    pipeline = _pipeline([_ellipsoid((8.0, 3.0, 3.0))])
    pipeline.preprocess_masks(target_spacing=0.5, smooth_sigma=0.0, n_jobs=1)
    grids = pipeline.prepare_masks_for_autoencoder(target_size=32, n_jobs=1)
    solid = grids[0] > 0.5
    assert _extent(solid, 0) > 2 * _extent(solid, 2)


def test_zernike_grids_come_from_the_masks_with_their_aspect():
    pipeline = _pipeline([_ellipsoid((3.0, 3.0, 9.0)), _ellipsoid((5.0, 5.0, 5.0))])
    pipeline.preprocess_masks(target_spacing=0.5, smooth_sigma=0.0, n_jobs=1)
    pipeline.extract_meshes(n_jobs=1)
    grids = pipeline.voxelize_meshes(grid_size=32, n_jobs=1)
    assert grids.shape == (2, 32, 32, 32)
    long_cell = grids[0] > 0.5
    assert _extent(long_cell, 2) > 2.5 * _extent(long_cell, 0)
    ball = 4 / 3 * np.pi * 15 ** 3                       # diameter 30 of 32 voxels
    assert grids[1].sum() > 0.75 * ball                  # filled, not a shell


def test_polarity_treats_principal_axes_as_lines():
    pipeline = _pipeline([])
    n = 40
    orientation = np.zeros((n, 8))
    # One axis direction, written as either end of the line (0.05 or pi - 0.05)
    orientation[:, 3] = np.where(np.arange(n) % 2, 0.05, np.pi - 0.05)
    orientation[:, 4] = 1.2                              # elevation must not be read
    pipeline.orientation_features = orientation
    pipeline.individual_masks = [(i + 1, np.ones((1, 1, 1), np.uint8), (0, 1, i, i + 1, 0, 1))
                                 for i in range(n)]
    polarity = pipeline.compute_polarity_features(use_spatial_graph=False, k_neighbors=5)
    assert polarity["polarity_strength"] > 0.98
    diff = polarity["mean_azimuth"] % np.pi
    assert min(diff, np.pi - diff) < 0.05
    assert polarity["alignment_with_mean"].min() > 0.95
