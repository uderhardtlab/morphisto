"""
tests/test_shape_descriptors.py
Shape descriptors of notebook H v2 (src/shape_descriptors.py): invariant to
where a cell sits, how it is turned and how large it is -- pose is read
separately -- and honest about what they cannot describe (SPHARM on cells
that are not star-shaped).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from skimage import measure

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import shape_descriptors as sd  # noqa: E402
from morphology_pipeline import fit_to_cube  # noqa: E402

TILT = Rotation.from_euler("zyx", [37.0, -61.0, 23.0], degrees=True).as_matrix()


# --------------------------------------------------------------------------
# Implicit test cells, sampled at a voxel size; body axes (a, b, c) -> (z, y, x)
# --------------------------------------------------------------------------

def _ellipsoid(a, b, c):
    return lambda q: (q[0] / a) ** 2 + (q[1] / b) ** 2 + (q[2] / c) ** 2 - 1


def _bumpy():
    """Ellipsoid with a knob off-centre: no mirror symmetry along its axes."""
    body = _ellipsoid(8.0, 5.0, 3.5)
    return lambda q: np.minimum(
        body(q), (q[0] - 5.0) ** 2 + (q[1] - 2.5) ** 2 + q[2] ** 2 - 2.5 ** 2)


def _torus(major=6.0, minor=2.0):
    return lambda q: (np.sqrt(q[1] ** 2 + q[2] ** 2) - major) ** 2 + q[0] ** 2 - minor ** 2


def _capsule(half_length=12.0, radius=3.0):
    def f(q):
        t = np.clip(q[2], -half_length, half_length)
        return q[0] ** 2 + q[1] ** 2 + (q[2] - t) ** 2 - radius ** 2
    return f


def _dome(radius=6.0):
    """Hemisphere on its flat face: broad base at low z, apex at high z."""
    def f(q):
        return np.maximum(q[0] ** 2 + q[1] ** 2 + q[2] ** 2 - radius ** 2, -q[0] * radius)
    return f


def _peanut():
    """Two balls blended into one body: the waist between them is a saddle."""
    def f(q):
        ball = lambda x0: np.sqrt(q[0] ** 2 + q[1] ** 2 + (q[2] - x0) ** 2) - 5.0
        k = 2.0     # blending radius (smooth minimum of the signed distances)
        return -k * np.log(np.exp(-ball(-5.5) / k) + np.exp(-ball(5.5) / k))
    return f


def _sample(implicit, half_um, spacing, rotation=None, smooth=False):
    """Mask (binary) or signed field (*smooth*) of a cell centred in its box.

    *half_um* is the half extent of the box, one for all axes or (z, y, x);
    *rotation* turns the cell in the image: a voxel at p holds the body point
    R^T p.
    """
    half = np.broadcast_to(np.asarray(half_um, float), (3,))
    axes = [np.arange(-np.ceil(h / s), np.ceil(h / s) + 1) * s for h, s in zip(half, spacing)]
    p = np.stack(np.meshgrid(*axes, indexing="ij"))
    q = p if rotation is None else np.einsum("ji,j...->i...", rotation, p)
    value = implicit(q)
    return -value if smooth else (value <= 0).astype(np.uint8)


def _mesh(implicit, half_um, spacing, rotation=None, smooth=True):
    field = _sample(implicit, half_um, spacing, rotation, smooth=smooth)
    level = 0.0 if smooth else 0.5
    verts, faces, _n, _v = measure.marching_cubes(field.astype(np.float32), level,
                                                  spacing=spacing)
    return verts, faces


def _iou(a, b):
    a, b = a > 0.5, b > 0.5
    return (a & b).sum() / (a | b).sum()


# --------------------------------------------------------------------------
# Pose and form
# --------------------------------------------------------------------------

def test_canonical_grid_is_the_same_for_a_turned_cell():
    spacing = (1.0, 0.5, 0.5)
    upright = _sample(_bumpy(), 11, spacing)
    turned = _sample(_bumpy(), 11, spacing, rotation=TILT)
    # The fixture really turns the cell: the plain grids no longer overlap
    assert _iou(fit_to_cube(upright, spacing, 32), fit_to_cube(turned, spacing, 32)) < 0.6
    a = sd.canonical_grid(upright, spacing, 32)
    b = sd.canonical_grid(turned, spacing, 32)
    assert a.shape == (32, 32, 32)
    assert _iou(a, b) > 0.8


CONFOCAL = (2.0, 0.4613, 0.4613)      # Z 2 um, XY 0.46 um, as on the LSM 880


def _edge_width(grid, axis):
    """10-90% width (grid voxels) of the occupancy edge on a line through the centre."""
    centre = [s // 2 for s in grid.shape]
    line = [slice(c, c + 1) for c in centre]
    line[axis] = slice(None)
    profile = grid[tuple(line)].ravel()
    above_10, above_90 = np.flatnonzero(profile > 0.1), np.flatnonzero(profile > 0.9)
    return above_90[0] - above_10[0]


def test_canonical_grid_edges_are_as_soft_along_the_image_z_axis_as_across_it():
    # A binary mask has a Z step 4x its XY pixel; resampled as it is, the 2 um
    # slabs show as blocks with soft faces in Z and hard ones in XY -- the grid
    # would record where Z was
    ball = _sample(_ellipsoid(6.0, 6.0, 6.0), 9, CONFOCAL)
    grid = sd.canonical_grid(ball, CONFOCAL, 64)
    _c, axes, _step = sd.canonical_frame(ball, CONFOCAL, 64)
    along_z = int(np.argmax(np.abs(axes[0])))      # grid axis nearest the image Z axis
    along_x = int(np.argmax(np.abs(axes[2])))
    widths = (_edge_width(grid, along_z), _edge_width(grid, along_x))
    assert max(widths) <= 3
    assert abs(widths[0] - widths[1]) <= 1


def test_canonical_grid_follows_the_true_surface_between_the_slices():
    tilt = Rotation.from_euler("zyx", [25.0, 35.0, 10.0], degrees=True).as_matrix()
    body = _ellipsoid(5.0, 4.0, 10.0)
    mask = _sample(body, 12, CONFOCAL, rotation=tilt)
    grid = sd.canonical_grid(mask, CONFOCAL, 64)
    centroid, axes, step = sd.canonical_frame(mask, CONFOCAL, 64)
    # The true cell in the grid, from the shape itself (3^3 sub-samples per voxel)
    origin = -np.ceil(12 / np.asarray(CONFOCAL)) * np.asarray(CONFOCAL)
    ticks = (np.arange(64) - 31.5) * step
    truth = np.zeros((64, 64, 64))
    for a in (-step / 3, 0, step / 3):
        for b in (-step / 3, 0, step / 3):
            for c in (-step / 3, 0, step / 3):
                g = np.stack(np.meshgrid(ticks + a, ticks + b, ticks + c, indexing="ij"), -1)
                image_um = centroid + g @ axes.T + origin
                truth += body(np.moveaxis(image_um @ tilt, -1, 0)) <= 0
    truth /= 27
    # Mean displacement of the surface, in grid voxels: below half a voxel
    surface_voxels = ((truth > 0) & (truth < 1)).sum()
    assert np.abs(grid - truth).sum() / surface_voxels < 0.5
    assert grid.sum() / truth.sum() == pytest.approx(1.0, abs=0.03)


def test_cubic_resampling_follows_the_true_surface_between_the_planes():
    # Resampled as a binary mask, a 2 um Z step leaves 2 um terraces: the
    # surface off the true one by up to 1 um wherever it slopes
    radius = 6.0
    ball = _sample(_ellipsoid(radius, radius, radius), 9, CONFOCAL)
    cubic = sd.isotropic_shape(ball, CONFOCAL, 0.5)
    verts, _faces, _n, _v = measure.marching_cubes(np.pad(cubic, 1).astype(np.float32), 0.5,
                                                   spacing=(0.5, 0.5, 0.5))
    centre = (np.array(cubic.shape) + 2) * 0.5 / 2 - 0.5 * 0.5   # the ball sits in the middle
    off = np.linalg.norm(verts - centre, axis=1) - radius
    assert np.sqrt(np.mean(off ** 2)) < 0.25
    volume = cubic.sum() * 0.5 ** 3
    assert volume == pytest.approx(4 / 3 * np.pi * radius ** 3, rel=0.05)
    assert cubic.shape == tuple(int(round(n * s / 0.5)) for n, s in zip(ball.shape, CONFOCAL))


def test_axis_flips_are_the_four_half_turns():
    # The sign of each principal axis is a guess: the canonical grid is known
    # up to a half turn about one of its axes (two axes reversed), never a mirror
    grid = np.arange(27, dtype=float).reshape(3, 3, 3)
    flips = sd.axis_flips(grid)
    half_turns = [np.flip(grid, (0, 1)), np.flip(grid, (0, 2)), np.flip(grid, (1, 2))]
    assert len(flips) == 4
    np.testing.assert_array_equal(flips[0], grid)
    for turn in half_turns:
        assert sum(np.array_equal(f, turn) for f in flips[1:]) == 1


@pytest.mark.parametrize("semi, elongation, flatness", [
    ((10.0, 5.0, 5.0), 0.5, 0.0),     # prolate: one long axis
    ((10.0, 10.0, 5.0), 0.0, 0.5),    # oblate: one short axis
    ((6.0, 6.0, 6.0), 0.0, 0.0),      # ball
])
def test_form_reads_the_axis_ratios(semi, elongation, flatness):
    spacing = (1.0, 0.5, 0.5)
    mask = _sample(_ellipsoid(*semi), 11, spacing)
    verts, faces = _mesh(_ellipsoid(*semi), 11, spacing)
    form = dict(zip(sd.FORM_FEATURES, sd.form_features(mask, spacing, verts, faces)))
    assert form["elongation"] == pytest.approx(elongation, abs=0.03)
    assert form["flatness"] == pytest.approx(flatness, abs=0.03)


def test_form_tells_a_ball_from_a_ring():
    spacing = (0.5, 0.5, 0.5)
    ball = sd.form_features(_sample(_ellipsoid(6, 6, 6), 9, spacing), spacing,
                            *_mesh(_ellipsoid(6, 6, 6), 9, spacing))
    ring = sd.form_features(_sample(_torus(), 9, spacing), spacing,
                            *_mesh(_torus(), 9, spacing))
    ball, ring = (dict(zip(sd.FORM_FEATURES, f)) for f in (ball, ring))
    assert ball["sphericity"] > 0.95 and ball["solidity"] > 0.97
    assert ring["solidity"] < 0.75          # torus in its hull: 0.66
    assert ring["sphericity"] < ball["sphericity"] - 0.1


@pytest.mark.parametrize("turn_deg, cos2, sin2", [(0.0, 1.0, 0.0), (45.0, 0.0, 1.0),
                                                  (90.0, -1.0, 0.0)])
def test_pose_reads_the_long_axis_in_the_xy_plane(turn_deg, cos2, sin2):
    spacing = (1.0, 0.5, 0.5)
    # Long axis along x (image axis 2), turned by turn_deg towards +y.  Vectors
    # are (z, y, x): a turn about component 0 is a turn about the image z axis,
    # and -turn_deg carries x towards +y.
    turn = Rotation.from_euler("x", -turn_deg, degrees=True).as_matrix()
    mask = _sample(_ellipsoid(3.0, 3.0, 10.0), 11, spacing, rotation=turn)
    pose = dict(zip(sd.POSE_FEATURES, sd.pose_features(mask, spacing)))
    assert pose["pose_cos2az"] == pytest.approx(cos2, abs=0.05)
    assert pose["pose_sin2az"] == pytest.approx(sin2, abs=0.05)
    assert pose["pose_elevation"] == pytest.approx(0.0, abs=0.05)


def test_pose_reads_a_cell_standing_in_z():
    spacing = (1.0, 0.5, 0.5)
    mask = _sample(_ellipsoid(10.0, 3.0, 3.0), 11, spacing)
    pose = dict(zip(sd.POSE_FEATURES, sd.pose_features(mask, spacing)))
    assert pose["pose_elevation"] == pytest.approx(np.pi / 2, abs=0.05)


# --------------------------------------------------------------------------
# Apico-basal polarity along the tissue normal
# --------------------------------------------------------------------------

UP = np.array([1.0, 0.0, 0.0])           # (z, y, x): towards higher z


def _polarity(mask, spacing, up=UP, nucleus=None):
    return dict(zip(sd.POLARITY_FEATURES, sd.cell_polarity(mask, spacing, up, nucleus)))


def test_polarity_reads_a_broad_base_and_a_tapered_apex():
    spacing = (0.25, 0.25, 0.25)
    dome = _sample(_dome(6.0), 8, spacing)
    # Hemisphere on its base (hand-derived): 5/11 of the lower half's volume
    # above mid-height; lateral RMS spread of the lowest and highest quarter
    # 1.107 and 0.611 times that of the whole cell
    up = _polarity(dome, spacing)
    assert up["pol_volume_balance"] == pytest.approx(5 / 11, abs=0.04)
    assert up["pol_base_breadth"] == pytest.approx(1.107, abs=0.05)
    assert up["pol_apex_breadth"] == pytest.approx(0.611, abs=0.05)
    assert up["pol_taper"] == pytest.approx(0.552, abs=0.05)
    # The same cell with the tissue the other way up: base and apex swap
    down = _polarity(dome, spacing, up=-UP)
    assert down["pol_volume_balance"] == pytest.approx(11 / 5, rel=0.1)
    assert down["pol_taper"] == pytest.approx(1 / 0.552, rel=0.1)


def test_height_extent_reaches_the_cell_surface_along_up():
    # Hemisphere of radius 6 on its base: centroid 3/8 R above the base, so the
    # base lies 2.25 um below it and the apex 3.75 um above -- within a voxel:
    # the mask's surface lies on voxel faces, and the base's voxel layer pulls
    # the centroid down
    spacing = (0.25, 0.25, 0.25)
    low, high = sd.height_extent(_sample(_dome(6.0), 8, spacing), spacing, UP)
    assert low == pytest.approx(-2.25, abs=0.25)
    assert high == pytest.approx(3.75, abs=0.25)


def test_a_ball_has_no_polarity():
    spacing = (0.25, 0.25, 0.25)
    ball = _polarity(_sample(_ellipsoid(6, 6, 6), 8, spacing), spacing)
    assert ball["pol_volume_balance"] == pytest.approx(1.0, abs=0.03)
    assert ball["pol_taper"] == pytest.approx(1.0, abs=0.03)


@pytest.mark.parametrize("semi, tilt", [((2.0, 6.0, 6.0), 0.0),        # lying flat
                                        ((6.0, 2.0, 6.0), np.pi / 2)])  # on its edge
def test_polarity_reads_how_the_short_axis_tilts_from_the_normal(semi, tilt):
    spacing = (0.5, 0.5, 0.5)
    cell = _polarity(_sample(_ellipsoid(*semi), 8, spacing), spacing)
    assert cell["pol_short_axis_tilt"] == pytest.approx(tilt, abs=0.05)


def test_polarity_places_the_nucleus_in_the_cell():
    spacing = (0.25, 0.25, 0.25)
    cell = _sample(_ellipsoid(5.0, 6.0, 6.0), 8, spacing)
    # Nucleus 2 um above the centre and 1.5 um to the side
    nucleus = _sample(lambda q: (q[0] - 2.0) ** 2 + (q[1] - 1.5) ** 2 + q[2] ** 2 - 1.0, 8, spacing)
    found = _polarity(cell, spacing, nucleus=nucleus)
    # Height (2 + 5) / 10 of the cell; offset 1.5 um over the lateral RMS
    # spread sqrt((36 + 36) / 5) = 3.79 um of the ellipsoid
    assert found["pol_nucleus_height"] == pytest.approx(0.7, abs=0.03)
    assert found["pol_nucleus_lateral"] == pytest.approx(1.5 / 3.79, abs=0.03)
    alone = _polarity(cell, spacing)
    assert np.isnan(alone["pol_nucleus_height"]) and np.isnan(alone["pol_nucleus_lateral"])


def test_tissue_up_is_the_normal_of_the_cell_layer():
    rng = np.random.default_rng(5)
    tilt = np.radians(20.0)
    normal = np.array([np.cos(tilt), np.sin(tilt), 0.0])           # (z, y, x)
    in_plane = np.array([[-np.sin(tilt), np.cos(tilt), 0.0], [0.0, 0.0, 1.0]])
    positions = rng.uniform(-200, 200, (300, 2)) @ in_plane + rng.normal(0, 3, (300, 1)) * normal
    up = sd.tissue_up(positions, radius_um=100.0, toward=(1.0, 0.0, 0.0))
    angle = np.degrees(np.arccos(np.clip(up @ normal, -1, 1)))
    assert np.median(angle) < 3 and angle.max() < 10
    down = sd.tissue_up(positions, radius_um=100.0, toward=(-1.0, 0.0, 0.0))
    np.testing.assert_allclose(down, -up)


# --------------------------------------------------------------------------
# SPHARM: per-degree amplitudes of the radial surface function
# --------------------------------------------------------------------------

def test_spharm_amplitudes_do_not_change_when_the_cell_turns():
    verts, faces = _mesh(_bumpy(), 11, (0.5, 0.5, 0.5))
    a, _ = sd.spharm_invariants(verts, faces, degree=8)
    b, _ = sd.spharm_invariants(verts @ TILT.T + 3.0, faces, degree=8)
    assert a.shape == (8,)
    np.testing.assert_allclose(b, a, rtol=1e-6, atol=1e-9)


def test_spharm_amplitudes_do_not_change_with_size():
    verts, faces = _mesh(_bumpy(), 11, (0.5, 0.5, 0.5))
    a, _ = sd.spharm_invariants(verts, faces, degree=8)
    b, _ = sd.spharm_invariants(verts * 2.5, faces, degree=8)
    np.testing.assert_allclose(b, a, rtol=1e-6, atol=1e-9)


def test_spharm_of_a_ball_has_no_shape_terms_and_an_ellipsoid_has_degree_two():
    ball, _ = sd.spharm_invariants(*_mesh(_ellipsoid(6, 6, 6), 8, (0.5,) * 3), degree=6)
    ellipsoid, _ = sd.spharm_invariants(*_mesh(_ellipsoid(8, 5, 3.5), 9, (0.5,) * 3),
                                        degree=6)
    assert ball.max() < 2e-3
    # A centred ellipsoid is even: odd degrees vanish, degree 2 dominates
    assert ellipsoid[1] > 0.1
    assert ellipsoid[0] < 0.01 and ellipsoid[2] < 0.01


def test_spharm_residual_flags_cells_that_are_not_star_shaped():
    _, ellipsoid = sd.spharm_invariants(*_mesh(_ellipsoid(8, 5, 3.5), 9, (0.5,) * 3),
                                        degree=10)
    _, ring = sd.spharm_invariants(*_mesh(_torus(), 9, (0.5,) * 3), degree=10)
    assert ellipsoid < 0.02
    assert ring > 0.1


def _exact_spharm(a, b, c, degree, n=200000):
    """Per-degree amplitudes of a centred ellipsoid's exact radial function, by
    quadrature on an even grid of directions."""
    k = np.arange(n) + 0.5
    polar, azimuth = np.arccos(1 - 2 * k / n), np.pi * (1 + 5 ** 0.5) * k
    z, y, x = np.cos(polar), np.sin(polar) * np.sin(azimuth), np.sin(polar) * np.cos(azimuth)
    radius = 1 / np.sqrt((z / a) ** 2 + (y / b) ** 2 + (x / c) ** 2)
    coeffs = sd.real_sh_basis(degree, polar, azimuth).T @ radius * (4 * np.pi / n)
    norms = np.array([np.linalg.norm(coeffs[l * l:(l + 1) ** 2]) for l in range(degree + 1)])
    return norms[1:] / norms[0]


def test_spharm_of_a_flat_cell_follows_its_exact_radial_function():
    # A disc 2.4 um thick on 1 um cubes: seen from the centroid, 1.2 um from
    # either face, the few vertices of a face span half the sphere.  The fit
    # must not swing between them (on NA13: cells whose centroid sits near a
    # wall reached amplitudes in the hundreds)
    verts, faces = _mesh(_ellipsoid(1.2, 7, 7), 8, (1.0,) * 3)
    amplitudes, _ = sd.spharm_invariants(verts, faces, degree=10)
    np.testing.assert_allclose(amplitudes, _exact_spharm(1.2, 7, 7, 10), atol=0.2)


def test_spharm_amplitudes_fail_when_the_centroid_lies_outside_the_cell():
    # From the hole of a ring a cone of directions meets no surface: no radial
    # function exists, its amplitudes are NaN -- the misfit still flags the ring
    amplitudes, misfit = sd.spharm_invariants(*_mesh(_torus(), 9, (0.5,) * 3), degree=10)
    assert np.isnan(amplitudes).all()
    assert misfit > 0.1


# --------------------------------------------------------------------------
# 3D Zernike invariants of the cell volume
# --------------------------------------------------------------------------

def test_zernike_invariants_do_not_change_when_the_cell_turns():
    spacing = (0.4, 0.4, 0.4)
    upright = sd.zernike_invariants(_sample(_bumpy(), 11, spacing), spacing, order=8)
    turned = sd.zernike_invariants(_sample(_bumpy(), 11, spacing, rotation=TILT),
                                   spacing, order=8)
    other = sd.zernike_invariants(_sample(_ellipsoid(8.0, 5.0, 3.5), 11, spacing),
                                  spacing, order=8)
    # (n, l) pairs with n - l even, n <= 8, less (1, 1): the first moment,
    # zero once the cell is centred on its centroid
    assert upright.shape == (24,)
    assert (1, 1) not in sd.zernike_pairs(8)
    d_turn = np.linalg.norm(turned - upright)
    assert d_turn / np.linalg.norm(upright) < 0.05
    assert d_turn < 0.3 * np.linalg.norm(other - upright)


def test_zernike_invariants_of_a_ball_are_radial_only_and_size_free():
    spacing = (0.4, 0.4, 0.4)
    small = sd.zernike_invariants(_sample(_ellipsoid(4, 4, 4), 6, spacing), spacing, 6)
    large = sd.zernike_invariants(_sample(_ellipsoid(8, 8, 8), 10, spacing), spacing, 6)
    pairs = sd.zernike_pairs(6)
    angular = np.array([l > 0 for _n, l in pairs])
    assert large[angular].max() < 0.02 * large[~angular].max()
    # A uniform ball has only the (0, 0) moment; the rest is voxelization, which
    # is coarser on the small ball -- compare the descriptor as a whole
    assert np.linalg.norm(small - large) / np.linalg.norm(large) < 0.05


# --------------------------------------------------------------------------
# Surface curvature: mean curvature and shape index at a physical scale
# --------------------------------------------------------------------------

def _curvature(implicit, half_um, spacing=(0.5, 0.5, 0.5)):
    verts, faces = _mesh(implicit, half_um, spacing, smooth=False)   # binary, as in H
    return dict(zip(sd.CURVATURE_FEATURES, sd.surface_curvature(verts, faces)))


def test_mean_curvature_of_a_ball_is_one_whatever_its_size():
    small = _curvature(_ellipsoid(5, 5, 5), 7)
    large = _curvature(_ellipsoid(10, 10, 10), 12)
    assert small["curv_H_mean"] == pytest.approx(1.0, abs=0.08)
    assert large["curv_H_mean"] == pytest.approx(1.0, abs=0.08)
    assert abs(small["curv_H_mean"] - large["curv_H_mean"]) < 0.05


def test_curvature_does_not_depend_on_the_winding_of_the_faces():
    verts, faces = _mesh(_bumpy(), 11, (0.5, 0.5, 0.5), smooth=False)
    np.testing.assert_allclose(sd.surface_curvature(verts, faces[:, ::-1]),
                               sd.surface_curvature(verts, faces), atol=1e-9)


def test_shape_index_sorts_caps_ridges_and_saddles():
    ball = _curvature(_ellipsoid(6, 6, 6), 8)
    rod = _curvature(_capsule(), 16)
    peanut = _curvature(_peanut(), 14)
    assert ball["curv_frac_cap"] > 0.85
    assert rod["curv_frac_ridge"] > 0.5          # cylinder wall: 80% of the area
    assert peanut["curv_frac_saddle"] > 0.05     # the waist
    assert ball["curv_frac_saddle"] < peanut["curv_frac_saddle"] / 2
    fractions = [ball[k] for k in sd.CURVATURE_FEATURES if k.startswith("curv_frac_")]
    assert sum(fractions) == pytest.approx(1.0)


def test_flat_faces_count_as_flat_not_as_saddles():
    # A flat patch has no shape index (k1 = k2 = 0); counted by the shape index
    # it falls into the saddle class.  A hemisphere's base is a third of its
    # area; read at 1 um, its sharp rim spreads over up to two scale lengths,
    # so at least (6 - 2)^2 / (3 * 6^2) of the area is flat
    dome = _curvature(_dome(6.0), 8)
    ball = _curvature(_ellipsoid(6, 6, 6), 8)
    assert (6 - 2) ** 2 / (3 * 6 ** 2) <= dome["curv_frac_flat"] <= 1 / 3
    assert dome["curv_frac_saddle"] < 0.1
    assert ball["curv_frac_flat"] < 0.05


# --------------------------------------------------------------------------
# Processes: thickness spectrum (openings) and skeleton on a fine cubic grid
# --------------------------------------------------------------------------

FINE = (0.3, 0.3, 0.3)


def _segment(start, end, radius):
    """A rod of *radius* around the segment *start* - *end* ((z, y, x) in um)."""
    a, b = np.asarray(start, float), np.asarray(end, float)
    span = max(float((b - a) @ (b - a)), 1e-12)

    def f(q):
        shape = (3,) + (1,) * (q.ndim - 1)
        offset = q - a.reshape(shape)
        axis = (b - a).reshape(shape)
        t = np.clip((offset * axis).sum(axis=0) / span, 0.0, 1.0)
        return np.sqrt(((offset - t * axis) ** 2).sum(axis=0)) - radius
    return f


def _union(*parts):
    return lambda q: np.min([part(q) for part in parts], axis=0)


def _star(arms, body=4.0):
    """A ball of radius *body* with rods ``(direction, radius, length beyond the ball)``."""
    rods = []
    for direction, radius, length in arms:
        unit = np.asarray(direction, float) / np.linalg.norm(direction)
        rods.append(_segment((0.0, 0.0, 0.0), (body + length) * unit, radius))
    return _union(_ellipsoid(body, body, body), *rods)


def _arm_shares(arms, body, half_um, spacing):
    """The star as a mask, and the share of each arm beyond the ball in the
    cell as the process features see it: resampled by its shape to the fine
    grid (thin rods gain there what the voxel staircase cut off)."""
    def fine(implicit):
        mask = _sample(implicit, half_um, spacing)
        return sd.isotropic_shape(mask, spacing, sd.fine_step(spacing)).sum()

    cell = _sample(_star(arms, body), half_um, spacing)
    whole, ball = fine(_star(arms, body)), fine(_ellipsoid(body, body, body))
    return cell, np.array([(fine(_star([arm], body)) - ball) / whole for arm in arms])


def _skeleton(mask, spacing):
    return dict(zip(sd.SKELETON_FEATURES, sd.skeleton_features(mask, spacing)))


def test_thickness_spectrum_of_a_ball_is_empty_up_to_its_radius():
    ball = _sample(_ellipsoid(5.0, 5.0, 5.0), 7, CONFOCAL)
    spectrum = sd.thickness_spectrum(ball, CONFOCAL)
    assert spectrum.shape == (len(sd.THICKNESS_RADII_UM),)
    assert spectrum.max() < 0.02


def test_a_process_one_pixel_thin_is_all_the_openings_remove():
    # A rod 0.8 um across in a focal plane, one pixel wide in the image: the
    # opening with a ball 1 um across removes it, and balls up to 4 um across
    # remove nothing more from a body 11 um across.  (Sampled every 2 um in Z,
    # the body comes back as a flat-topped pill whose rims the 6 um ball does
    # remove.)
    arms = [((0, 0, 1), 0.4, 10.0)]
    cell, (rod,) = _arm_shares(arms, 5.5, (7.5, 7.5, 17.5), CONFOCAL)
    spectrum = dict(zip(sd.THICKNESS_RADII_UM, sd.thickness_spectrum(cell, CONFOCAL)))
    assert sd.fine_step(CONFOCAL) == pytest.approx(CONFOCAL[1] / 2)
    assert spectrum[0.5] == pytest.approx(rod, rel=0.3)
    for radius in (1.0, 1.5, 2.0):
        assert spectrum[radius] == pytest.approx(spectrum[0.5], abs=0.01)


def test_thickness_spectrum_sorts_the_processes_of_a_star_by_thickness():
    # Arms 0.7, 1.4 and 2.4 um across go with the openings by balls 1, 2 and
    # 3 um across in turn; the body, 8 um across, with none of them.  The
    # ball 1 um across also takes the corners of the voxel staircase -- a
    # few percent of a thick arm, a fraction of a percent of the cell
    arms = [((0, 0, 1), 0.35, 8.0), ((0, 0, -1), 0.7, 8.0), ((0, 1, 0), 1.2, 8.0)]
    cell, (thin, mid, thick) = _arm_shares(arms, 4.0, (5, 14, 14), FINE)
    spectrum = sd.thickness_spectrum(cell, FINE)
    by_radius = dict(zip(sd.THICKNESS_RADII_UM, spectrum))
    assert thin <= by_radius[0.5] <= thin + 0.005
    assert by_radius[1.0] - by_radius[0.5] == pytest.approx(mid, rel=0.1)
    assert by_radius[1.5] - by_radius[1.0] == pytest.approx(thick, rel=0.1)
    assert by_radius[3.0] == pytest.approx(by_radius[1.5], abs=0.01)
    assert np.all(np.diff(spectrum) >= 0)


def test_process_features_refuse_an_empty_mask():
    with pytest.raises(ValueError, match="empty"):
        sd.thickness_spectrum(np.zeros((5, 5, 5), np.uint8), FINE)


def test_a_compact_cell_has_no_branches():
    # Nothing reaches a micron beyond the ball inscribed at the cell's centre
    for semi in ((5.0, 5.0, 5.0), (5.0, 5.0, 6.5)):
        cell = _skeleton(_sample(_ellipsoid(*semi), 8, CONFOCAL), CONFOCAL)
        assert cell == {"proc_endpoints": 0, "proc_branches": 0,
                        "proc_length": 0.0, "proc_longest": 0.0}


def test_the_skeleton_counts_and_measures_the_arms_of_a_star():
    # Four arms 1.2 um across reaching 7 um beyond the body, in a focal plane:
    # four tips on four branches, each from the centre to near its tip; the
    # lengths are relative to the equivalent radius, so 1.5 times the cell
    # reads the same
    body, length = 4.0, 7.0
    directions = [(0.0, np.sin(a), np.cos(a)) for a in np.radians([20, 110, 200, 290])]
    star = _sample(_star([(d, 0.6, length) for d in directions], body), (6, 12.5, 12.5),
                   CONFOCAL)
    cell = _skeleton(star, CONFOCAL)
    assert cell["proc_endpoints"] == 4 and cell["proc_branches"] == 4
    r_eq = np.cbrt(3 * star.sum() * np.prod(CONFOCAL) / (4 * np.pi))
    assert cell["proc_longest"] * r_eq == pytest.approx(body + length, rel=0.12)
    assert cell["proc_length"] / cell["proc_longest"] == pytest.approx(4, rel=0.1)
    larger = _skeleton(_sample(_star([(d, 0.9, 1.5 * length) for d in directions], 1.5 * body),
                               (8, 18.5, 18.5), CONFOCAL), CONFOCAL)
    assert larger["proc_endpoints"] == 4 and larger["proc_branches"] == 4
    assert larger["proc_length"] == pytest.approx(cell["proc_length"], rel=0.1)


def test_a_forked_process_has_one_branch_more_than_two_processes():
    # One process that splits in two: the same two tips as two processes of
    # their own, on three branches (stem and twigs) instead of two
    stem_end = (0.0, 0.0, 10.0)
    fork = _union(_ellipsoid(4.0, 4.0, 4.0), _segment((0, 0, 0), stem_end, 0.6),
                  _segment(stem_end, (0.0, 4.0, 15.0), 0.5),
                  _segment(stem_end, (0.0, -4.0, 15.0), 0.5))
    two = _star([((0, 1, 1), 0.6, 9.0), ((0, -1, 1), 0.6, 9.0)])
    forked = _skeleton(_sample(fork, (6, 6, 16), CONFOCAL), CONFOCAL)
    separate = _skeleton(_sample(two, (6, 10, 10), CONFOCAL), CONFOCAL)
    assert (forked["proc_endpoints"], forked["proc_branches"]) == (2, 3)
    assert (separate["proc_endpoints"], separate["proc_branches"]) == (2, 2)


def test_bumps_shorter_than_a_micron_are_not_branches():
    directions = np.array([(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 1), (1, 1, 1),
                           (-1, -1, 1)], float)
    centres = 5.0 * directions / np.linalg.norm(directions, axis=1, keepdims=True)
    bumps = [_segment(c, c, 0.8) for c in centres]       # balls 1.6 um across on the surface
    cell = _skeleton(_sample(_union(_ellipsoid(5.0, 5.0, 5.0), *bumps), 7, FINE), FINE)
    assert cell["proc_endpoints"] == 0 and cell["proc_branches"] == 0


def test_process_features_are_the_thickness_spectrum_and_the_skeleton():
    assert sd.PROCESS_FEATURES == sd.THICKNESS_FEATURES + sd.SKELETON_FEATURES
    assert sd.THICKNESS_FEATURES == ("proc_thin_1um", "proc_thin_2um", "proc_thin_3um",
                                     "proc_thin_4um", "proc_thin_6um")
    mask = _sample(_star([((0, 0, 1), 0.4, 6.0)], 3.0), (5, 5, 10), CONFOCAL)
    np.testing.assert_array_equal(
        sd.process_features(mask, CONFOCAL),
        np.r_[sd.thickness_spectrum(mask, CONFOCAL), sd.skeleton_features(mask, CONFOCAL)])


def test_process_features_do_not_change_when_the_cell_turns():
    # Rods 3.5 and 6 voxels in radius, read on their own grid (step_um): with
    # two voxels, the voxels themselves -- a 3 x 3 square here, a cross
    # there -- decide on which side of an opening radius a turned rod falls
    spacing = (0.2, 0.2, 0.2)
    arms = [((0, 0, 1), 0.7, 4.0), ((0, 0, -1), 0.7, 4.0), ((0, 1, 0), 1.25, 4.0),
            ((0, -1, 0), 1.25, 4.0)]
    upright = sd.process_features(_sample(_star(arms, 3.0), 8.75, spacing), spacing, 0.2)
    turned = sd.process_features(_sample(_star(arms, 3.0), 8.75, spacing, rotation=TILT),
                                 spacing, 0.2)
    n = len(sd.THICKNESS_FEATURES)
    np.testing.assert_allclose(turned[:n], upright[:n], rtol=0.15, atol=0.005)
    np.testing.assert_array_equal(turned[n:n + 2], upright[n:n + 2])   # tips, branches
    np.testing.assert_allclose(turned[n + 2:], upright[n + 2:], rtol=0.1)
