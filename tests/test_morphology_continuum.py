"""
tests/test_morphology_continuum.py
Morphology as a continuum (src/morphology_continuum.py): shape modes with
cells along them, tissue coordinates of every cell, how far shape resembles
itself across the tissue (variogram), and archetypes -- the corners of the
continuum, tested against shuffled data and read out by what is enriched
near them (Pareto task inference, Hart et al. 2015).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import morphology_continuum as mc  # noqa: E402


# --------------------------------------------------------------------------
# Tissue coordinates
# --------------------------------------------------------------------------

def _layer(gap=10.0, n_side=20):
    """Cells on a grid in a flat layer: every other cell reaches the surface
    (top at z = 20), the others sit 8 um deeper; tops 3 um above centroids."""
    y, x = np.meshgrid(np.arange(n_side) * gap, np.arange(n_side) * gap, indexing="ij")
    deep = ((np.arange(n_side)[:, None] + np.arange(n_side)[None, :]) % 2).astype(bool)
    top = np.where(deep, 12.0, 20.0)
    centroids = np.column_stack([(top - 3.0).ravel(), y.ravel(), x.ravel()])
    normals = np.tile([1.0, 0.0, 0.0], (len(centroids), 1))
    return centroids, normals, np.full(len(centroids), 3.0), deep.ravel()


def test_depth_is_measured_below_the_local_tissue_surface():
    centroids, normals, tops, deep = _layer()
    coords = mc.tissue_coordinates(centroids, normals, tops, radius_um=50.0)
    np.testing.assert_allclose(coords.loc[~deep, "layer_depth_um"], 3.0, atol=1e-6)
    np.testing.assert_allclose(coords.loc[deep, "layer_depth_um"], 11.0, atol=1e-6)


def test_neighbours_and_spacing_are_read_in_the_layer():
    centroids, normals, tops, _deep = _layer()
    centroids[:, 0] = 0.0                                     # one plane
    coords = mc.tissue_coordinates(centroids, normals, tops, density_radius_um=30.0)
    interior = (np.abs(centroids[:, 1] - 95) < 50) & (np.abs(centroids[:, 2] - 95) < 50)
    np.testing.assert_allclose(coords.loc[interior, "nn_distance_um"], 10.0)
    # Lattice points within 30 um of a lattice point (spacing 10), less itself: 28
    assert (coords.loc[interior, "n_neighbours_30um"] == 28).all()


def test_gap_to_neighbour_is_the_same_for_big_and_small_cells_packed_alike():
    small, normals, tops, _deep = _layer(gap=10.0)
    big, _normals, _tops, _deep = _layer(gap=20.0)
    small[:, 0], big[:, 0] = 0.0, 500.0                       # two layers far apart
    centroids = np.vstack([small, big])
    radii = np.concatenate([np.full(len(small), 3.0), np.full(len(big), 8.0)])
    coords = mc.tissue_coordinates(centroids, np.vstack([normals, normals]),
                                   np.concatenate([tops, tops]), radii_um=radii)
    is_big = np.arange(len(centroids)) >= len(small)
    np.testing.assert_allclose(coords.loc[~is_big, "nn_distance_um"], 10.0)
    np.testing.assert_allclose(coords.loc[is_big, "nn_distance_um"], 20.0)
    np.testing.assert_allclose(coords["gap_to_neighbour_um"], 4.0)


# Image coordinates: a volume of 20 x 50 x 50 voxels of 2 x 0.5 x 0.5 um
VOLUME, VOXEL = (20, 50, 50), (2.0, 0.5, 0.5)


def test_image_coordinates_give_every_cell_its_place_in_the_volume():
    centroids = np.array([[10.0, 12.0, 14.0], [20.0, 5.0, 7.5]])
    bounds = np.array([[3, 10, 10, 20, 30, 45], [5, 15, 5, 15, 5, 25]])
    coords = mc.image_coordinates(centroids, np.tile([1.0, 0, 0], (2, 1)), bounds,
                                  VOLUME, VOXEL)
    np.testing.assert_allclose(coords["x_um"], [14.0, 7.5])
    np.testing.assert_allclose(coords["y_um"], [12.0, 5.0])
    np.testing.assert_allclose(coords["z_um"], [10.0, 20.0])


def test_edge_gap_is_zero_for_a_cell_cut_by_a_face_of_the_volume():
    # First and last voxel of each cell along z, y, x (inclusive)
    bounds = np.array([[3, 10, 10, 20, 30, 45],               # inside: 2 um to the last x
                       [0, 10, 10, 20, 10, 20],               # cut by the first z plane
                       [5, 10, 10, 20, 30, 49]])              # cut by the last x plane
    coords = mc.image_coordinates(np.zeros((3, 3)), np.tile([1.0, 0, 0], (3, 1)), bounds,
                                  VOLUME, VOXEL)
    np.testing.assert_allclose(coords["edge_gap_um"], [2.0, 0.0, 0.0])
    unknown = mc.image_coordinates(np.zeros((3, 3)), np.tile([1.0, 0, 0], (3, 1)), bounds,
                                   None, VOXEL)
    assert unknown["edge_gap_um"].isna().all()


def test_layer_tilt_is_the_angle_of_the_layer_normal_from_the_optical_axis():
    normals = np.array([[1.0, 0, 0], [-2.0, 0, 0], [0, 1.0, 0], [1.0, 1.0, 0]])
    coords = mc.image_coordinates(np.zeros((4, 3)), normals,
                                  np.tile([3, 10, 10, 20, 30, 45], (4, 1)), VOLUME, VOXEL)
    np.testing.assert_allclose(coords["layer_tilt_deg"], [0.0, 0.0, 90.0, 45.0])


# --------------------------------------------------------------------------
# Shape modes
# --------------------------------------------------------------------------

def test_mode_representatives_walk_along_one_mode():
    rng = np.random.default_rng(0)
    modes = rng.normal(size=(500, 3))
    picks = mc.mode_representatives(modes, mode=0, steps=5)
    assert len(set(picks)) == 5
    assert np.all(np.diff(modes[picks, 0]) > 0)                # in order along the mode
    assert np.abs(modes[picks][:, 1:]).mean() < 0.6             # unremarkable otherwise


def test_mode_loadings_name_the_modes():
    rng = np.random.default_rng(1)
    named = pd.DataFrame({"a": rng.normal(size=200), "b": rng.normal(size=200)})
    modes = np.column_stack([named["a"], -named["b"]])
    loadings = mc.mode_loadings(modes, named)
    assert loadings.loc["mode 1", "a"] == pytest.approx(1.0)
    assert loadings.loc["mode 2", "b"] == pytest.approx(-1.0)


# --------------------------------------------------------------------------
# Spatial correlation of shape
# --------------------------------------------------------------------------

def _field(length, nugget, n=800, seed=2):
    """Values with an exponential correlation of *length* um and a share
    *nugget* of uncorrelated variance, at random places in 400 x 400 um."""
    rng = np.random.default_rng(seed)
    positions = np.column_stack([np.zeros(n), rng.uniform(0, 400, (n, 2))])
    d = np.linalg.norm(positions[:, None] - positions[None], axis=-1)
    cov = (1 - nugget) * np.exp(-d / length) + nugget * np.eye(n)
    values = np.linalg.cholesky(cov + 1e-9 * np.eye(n)) @ rng.normal(size=n)
    return values, positions


def test_variogram_of_noise_is_flat():
    rng = np.random.default_rng(3)
    positions = np.column_stack([np.zeros(800), rng.uniform(0, 400, (800, 2))])
    v = mc.variogram(rng.normal(size=800), positions, max_distance_um=200.0, n_permutations=20)
    assert np.all(np.abs(v["gamma"] - 1) < 0.2)
    assert v["structured"] < 0.2


def test_correlation_length_and_unstructured_share_are_recovered():
    values, positions = _field(length=40.0, nugget=0.3)
    v = mc.variogram(values, positions, max_distance_um=250.0, n_permutations=20)
    assert 25.0 < v["length_um"] < 70.0
    assert 0.5 < v["structured"] < 0.9
    assert v["gamma"][0] < v["envelope"][0][0]                 # below what chance allows
    assert v["resolved"]


def test_a_gradient_across_the_field_has_no_length_within_the_range():
    # Values that keep diverging with distance -- a trend across the whole
    # field -- give no correlation length inside the range looked at
    rng = np.random.default_rng(8)
    positions = np.column_stack([np.zeros(800), rng.uniform(0, 1000, (800, 2))])
    values = positions[:, 2] / 100 + rng.normal(0, 0.5, 800)
    v = mc.variogram(values, positions, max_distance_um=300.0, n_permutations=5)
    assert not v["resolved"]
    assert mc.correlation_summary(v) == "a gradient beyond 300 um"


def test_the_structured_share_comes_from_the_data_not_from_an_extrapolated_sill():
    # A trend across the field plus as much noise: the trend's variance
    # (1000^2 / 12) / 300^2 = 0.93, the noise's 1 -- about half the variance
    # is shared with close neighbours, whatever the sill beyond the range
    rng = np.random.default_rng(11)
    positions = np.column_stack([np.zeros(1500), rng.uniform(0, 1000, (1500, 2))])
    values = positions[:, 2] / 300 + rng.normal(0, 1, 1500)
    v = mc.variogram(values, positions, max_distance_um=300.0, n_permutations=5)
    assert v["structured"] == pytest.approx(0.93 / 1.93, abs=0.12)


def test_correlation_summary_names_length_or_its_absence():
    values, positions = _field(length=40.0, nugget=0.3)
    v = mc.variogram(values, positions, max_distance_um=250.0, n_permutations=5)
    assert mc.correlation_summary(v) == f"correlated over {v['length_um']:.0f} um"
    rng = np.random.default_rng(3)
    noise = mc.variogram(rng.normal(size=800), positions, max_distance_um=200.0, n_permutations=5)
    assert mc.correlation_summary(noise) == "no spatial structure"


# --------------------------------------------------------------------------
# Archetypes
# --------------------------------------------------------------------------

CORNERS = np.array([[0.0, 0.0], [4.0, 0.0], [2.0, 3.46]])


def _triangle(n=600, seed=4):
    rng = np.random.default_rng(seed)
    weights = rng.dirichlet(np.ones(3), n)
    return weights @ CORNERS + rng.normal(0, 0.02, (n, 2)), weights


def _matched(found, truth):
    rows, cols = linear_sum_assignment(np.linalg.norm(found[:, None] - truth[None], axis=-1))
    return cols[np.argsort(rows)]


def test_archetypes_of_a_filled_triangle_are_its_corners_and_weights_barycentric():
    # Archetypes are convex combinations of cells: they reach the cell nearest
    # each corner, about 0.07 inside it for 2000 cells in this triangle
    points, weights = _triangle(n=2000)
    fit = mc.fit_archetypes(points, 3)
    order = _matched(fit["archetypes"], CORNERS)               # fitted k -> true corner
    np.testing.assert_allclose(fit["archetypes"], CORNERS[order], atol=0.15)
    assert np.abs(fit["weights"] - weights[:, order]).mean() < 0.03
    assert fit["explained"] > 0.99


def test_the_fit_alternates_until_the_loss_settles():
    # FurthestSum starts the corners on cells: after one alternation they sit
    # about 0.05 from where the loss settles, the loss 10 % above it.  A fit
    # stopped by tol ends where one run until the loss stops falling (tol 0) ends
    points, _w = _triangle()
    fit = mc.fit_archetypes(points, 3)
    settled = mc.fit_archetypes(points, 3, tol=0.0, max_iter=5000)
    assert fit["iterations"] > 1
    assert 1 - fit["explained"] <= (1 - settled["explained"]) * (1 + 1e-4)
    np.testing.assert_allclose(fit["archetypes"], settled["archetypes"], atol=0.005)


def test_max_iter_and_tol_bound_the_alternations():
    # The loss of this triangle still falls after 4 alternations: max_iter
    # ends the fit there.  A looser tol ends it sooner than the default, which
    # ends it before max_iter
    points, _w = _triangle()
    assert mc.fit_archetypes(points, 3, max_iter=4)["iterations"] == 4
    default = mc.fit_archetypes(points, 3)["iterations"]
    assert 1 < mc.fit_archetypes(points, 3, tol=1e-4)["iterations"] < default < 1000


def test_the_t_ratio_test_finds_a_triangle_and_not_a_blob():
    # Five alternations for every fit keep the test fast; a converged fit
    # takes about 100 (its convergence is tested above)
    points, _w = _triangle()
    triangle = mc.archetype_test(points, 3, n_shuffles=40, max_iter=5)
    assert triangle["p"] <= 0.05
    blob = mc.archetype_test(np.random.default_rng(5).normal(size=(600, 2)), 3, n_shuffles=40,
                             max_iter=5)
    assert blob["p"] > 0.05
    assert 0 < triangle["t_ratio"] <= 1


def _shuffled(points, n_shuffles, seed=0):
    """The shuffles of archetype_test: every mode permuted on its own."""
    rng = np.random.default_rng(seed)
    return [np.column_stack([rng.permutation(column) for column in points.T])
            for _ in range(n_shuffles)]


def test_one_cap_bounds_the_fit_of_the_cells_and_of_every_shuffle():
    # The shuffles are fitted as the cells are, so their t-ratios stay
    # comparable when the alternations are capped
    points = _triangle()[0]
    result = mc.archetype_test(points, 3, n_shuffles=6, max_iter=3)
    assert result["fit"]["iterations"] == 3
    capped = [mc.t_ratio(sample, mc.fit_archetypes(sample, 3, max_iter=3)["archetypes"])
              for sample in _shuffled(points, 6)]
    np.testing.assert_allclose(result["t_shuffled"], capped, rtol=1e-12)


def test_the_t_ratio_test_gives_the_p_of_shuffles_fitted_one_by_one():
    points = _triangle(n=300)[0]
    result = mc.archetype_test(points, 3, n_shuffles=5)
    alone = np.array([mc.t_ratio(sample, mc.fit_archetypes(sample, 3)["archetypes"])
                      for sample in _shuffled(points, 5)])
    np.testing.assert_allclose(result["t_shuffled"], alone, rtol=1e-9)
    observed = mc.t_ratio(points, mc.fit_archetypes(points, 3)["archetypes"])
    assert result["t_ratio"] == pytest.approx(observed, rel=1e-9)
    assert result["p"] == (1 + np.sum(alone >= observed)) / 6


def _plain_fit(points, m, max_iter=1000, tol=1e-9, seed=0, vanished=None):
    """The fit as one alternation after another on one point set, each
    projection by sorting whole rows (fit_archetypes before the batch).
    *vanished* counts the gradient runs ended by a vanishing step."""
    original = np.asarray(points, float)
    x = original - original.mean(axis=0)
    c = np.zeros((m, len(x)))
    c[np.arange(m), mc._furthest_sum(x, m, seed)] = 1.0
    s = np.full((len(x), m), 1.0 / m)
    step_s = step_c = 1.0
    previous = None

    def descend(value, gradient, w, step):
        w, f, step = mc._projected_gradient(value, gradient, w, step, 10)
        if vanished is not None and step < 1e-30:
            vanished.append(step)
        return w, f, step

    for iteration in range(1, max_iter + 1):
        z = c @ x
        s, _f, step_s = descend(lambda w: float(np.sum((w @ z - x) ** 2)),
                                lambda w: 2 * (w @ z - x) @ z.T, s, step_s)
        c, loss, step_c = descend(lambda w: float(np.sum((s @ (w @ x) - x) ** 2)),
                                  lambda w: 2 * (s.T @ (s @ (w @ x) - x)) @ x.T, c, step_c)
        if previous is not None and previous - loss <= tol * max(previous, 1e-30):
            break
        previous = loss
    return {"archetypes": c @ original, "weights": s, "iterations": iteration}


def _assert_same_fit(fit, other):
    # The alternation a fit stops at depends on rounding: a fit that takes
    # other steps ends elsewhere, so the counts must match exactly
    assert fit["iterations"] == other["iterations"]
    np.testing.assert_allclose(fit["archetypes"], other["archetypes"], rtol=0, atol=1e-9)
    np.testing.assert_allclose(fit["weights"], other["weights"], rtol=0, atol=1e-9)


def test_the_fit_takes_the_steps_of_the_plain_alternation():
    points, _w = _triangle(n=300)
    _assert_same_fit(mc.fit_archetypes(points, 3), _plain_fit(points, 3))


def test_the_fast_projections_give_the_values_of_the_sorting_one():
    # Rows of few entries (each cell's mixture) by a sorting network, long
    # rows that keep few entries (each corner's cells) by sorting only the
    # entries that can stay: the same values to the last bit
    rng = np.random.default_rng(16)
    for k in (2, 3, 4, 6):
        v = rng.normal(size=(2, 300, k)) * rng.choice([0.01, 1.0, 100.0], (2, 300, 1))
        np.testing.assert_array_equal(mc._project_narrow(v),
                                      mc._project_simplex(v.reshape(-1, k)).reshape(v.shape))
    current = mc._project_simplex(3 * rng.normal(size=(12, 400))).reshape(3, 4, 400)
    v = current - 0.01 * rng.normal(size=current.shape)
    np.testing.assert_array_equal(mc._project_sparse(v, current),
                                  mc._project_simplex(v.reshape(-1, 400)).reshape(v.shape))


def test_a_batch_of_point_sets_gets_the_fits_each_gets_alone():
    # The cells and all shuffles of a test are fitted side by side; each set
    # keeps its own steps and stops when its own loss settles
    points, _w = _triangle(n=300)
    sets = [points] + _shuffled(points, 3)
    together = mc.fit_archetypes_batch(sets, 3)
    alone = [mc.fit_archetypes(sample, 3) for sample in sets]
    assert len({fit["iterations"] for fit in alone}) > 1
    for fit, other in zip(together, alone):
        _assert_same_fit(fit, other)
        assert fit["explained"] == pytest.approx(other["explained"], abs=1e-12)
    capped = mc.fit_archetypes_batch(sets, 3, max_iter=4)
    assert [fit["iterations"] for fit in capped] == [4] * len(sets)


def test_a_vanishing_step_ends_the_descent_of_its_own_set_only():
    # Far from the origin the rounding of the loss outweighs what a step can
    # gain: the step halves until it vanishes (1e-30), which ends that set's
    # gradient run for the alternation -- the other sets go on
    points, _w = _triangle(n=100)
    vanished = []
    huge = _plain_fit(points * 1e8, 3, max_iter=30, vanished=vanished)
    assert vanished
    together = mc.fit_archetypes_batch([points, points * 1e8, points[::-1]], 3, max_iter=30)
    _assert_same_fit(together[1], huge)
    _assert_same_fit(together[0], _plain_fit(points, 3, max_iter=30))
    _assert_same_fit(together[2], _plain_fit(points[::-1], 3, max_iter=30))


def test_enrichment_finds_the_feature_that_peaks_at_an_archetype():
    points, weights = _triangle()
    rng = np.random.default_rng(6)
    features = pd.DataFrame({"peak": weights[:, 0] + rng.normal(0, 0.05, len(points)),
                             "flat": rng.normal(size=len(points))})
    fit = mc.fit_archetypes(points, 3)
    first = int(np.argmin(np.linalg.norm(fit["archetypes"] - CORNERS[0], axis=1)))
    table = mc.archetype_enrichment(mc.archetype_distances(points, fit), features)
    peak = table[(table["archetype"] == first + 1) & (table["feature"] == "peak")].iloc[0]
    assert peak["effect"] > 0 and peak["q"] < 0.01 and peak["spearman_distance"] < -0.5
    assert (table.loc[table["feature"] == "flat", "q"] > 0.05).all()


def test_descriptions_of_the_shape_stay_out_of_the_tested_family():
    # Features that build the shape space differ near a shape archetype by
    # construction: they describe the corner and do not count as tests
    points, weights = _triangle()
    rng = np.random.default_rng(9)
    tested = pd.DataFrame({"peak": weights[:, 0] + rng.normal(0, 0.3, len(points)),
                           "flat": rng.normal(size=len(points))})
    shapes = tested.assign(width=points[:, 0], height=points[:, 1])
    fit = mc.fit_archetypes(points, 3)
    distances = mc.archetype_distances(points, fit)
    alone = mc.archetype_enrichment(distances, tested)
    both = mc.archetype_enrichment(distances, shapes, describe=["width", "height"])
    assert set(both.loc[both["feature"].isin(["width", "height"]), "role"]) == {"describes"}
    key = ["archetype", "feature"]
    merged = alone.merge(both[both["role"] == "tests"], on=key, suffixes=("", "_both"))
    np.testing.assert_allclose(merged["q"], merged["q_both"])


def test_the_comparison_within_tiles_tells_a_local_link_from_a_regional_one():
    # Tiles differ in a regional value g; cells near the archetype gather in
    # high-g tiles.  "regional" follows g only (no link within a tile),
    # "local" follows each cell's own distance to the archetype.
    rng = np.random.default_rng(10)
    tiles = np.repeat(np.arange(40), 30)
    g = rng.normal(size=40)[tiles]
    own = rng.normal(size=len(tiles))
    distances = (10 - g + own)[:, None]
    features = pd.DataFrame({"regional": g + rng.normal(0, 0.3, len(tiles)),
                             "local": -own + rng.normal(0, 0.3, len(tiles))})
    table = mc.archetype_enrichment(distances, features, closest=0.2, tiles=tiles).set_index("feature")
    assert table.loc["regional", "p"] < 1e-6           # cell by cell it looks enriched ...
    assert table.loc["regional", "tile_p"] > 0.05      # ... but not within the tiles
    assert table.loc["local", "tile_p"] < 0.01 and table.loc["local", "tile_effect"] > 0


def test_benjamini_hochberg_by_hand():
    np.testing.assert_allclose(mc.benjamini_hochberg([0.01, 0.04, 0.03, 0.5]),
                               [0.04, 0.04 * 4 / 3, 0.04 * 4 / 3, 0.5])


def test_archetype_scan_reports_each_number_of_archetypes():
    points, _w = _triangle()
    pcs = np.column_stack([points, np.random.default_rng(7).normal(0, 0.05, (len(points), 2))])
    scan, fits = mc.archetype_scan(pcs, m_values=(3, 4), n_shuffles=20, max_iter=5)
    assert list(scan["m"]) == [3, 4] and set(fits) == {3, 4}
    assert [fits[m]["fit"]["iterations"] for m in (3, 4)] == [5, 5]
    assert scan.set_index("m").loc[3, "p"] <= 0.05
    assert mc.choose_archetypes(scan) == 3


def test_specialists_are_the_nearest_share_of_each_archetype_the_rest_mixed():
    # Nearest 2 of 5 cells per archetype; cell 1 is near both and goes to
    # the nearer one; a cell without distances is left out (-1)
    d = np.array([[0.1, 5.0], [0.2, 0.15], [3.0, 0.3], [4.0, 4.0], [5.0, 5.0],
                  [np.nan, np.nan]])
    np.testing.assert_array_equal(mc.archetype_specialists(d, share=0.4), [1, 2, 2, 0, 0, -1])


def test_specialists_of_a_triangle_sit_nearer_their_corner_than_any_mixed_cell():
    points, _w = _triangle()
    fit = mc.fit_archetypes(points, 3)
    distances = mc.archetype_distances(points, fit)
    labels = mc.archetype_specialists(distances, share=0.1)
    n_near = round(0.1 * len(points))
    mixed = labels == 0
    for k in range(3):
        own = labels == k + 1
        assert 0.8 * n_near <= own.sum() <= n_near      # overlaps go to the nearer corner
        assert distances[own, k].max() <= distances[mixed, k].min()
    assert mixed.sum() >= len(points) - 3 * n_near


def _patch_field(seed, n=1500, edge_um=400.0):
    """Cells scattered in a plane with archetype weights; positions (z, y, x)."""
    rng = np.random.default_rng(seed)
    yx = rng.uniform(0, edge_um, (n, 2))
    return rng, np.column_stack([np.zeros(n), yx]), rng.dirichlet(np.ones(3), n)


def test_weight_hotspots_find_a_planted_patch_of_one_archetype():
    rng, positions, weights = _patch_field(4)
    radius = np.hypot(positions[:, 1] - 100, positions[:, 2] - 100)
    patch = radius < 40
    weights[patch] = 0.7 * np.array([1.0, 0.0, 0.0]) + 0.3 * weights[patch]
    result = mc.weight_hotspots(weights, positions, k=15, alpha=0.05)
    assert result["z"].shape == (len(weights), 3)
    assert (result["hot"][patch] == 1).mean() > 0.6
    assert (result["hot"][radius > 70] == 1).mean() < 0.02       # beyond the neighbourhood reach
    # What A1 replaced is scarce where a cell's whole neighbourhood lies in the patch
    assert np.isin(result["cold"][radius < 20], [2, 3]).mean() > 0.8


def test_weight_hotspots_flag_almost_nothing_without_spatial_structure():
    _rng, positions, weights = _patch_field(5)
    result = mc.weight_hotspots(weights, positions, k=15, alpha=0.05)
    assert (result["hot"] > 0).mean() < 0.02 and (result["cold"] > 0).mean() < 0.02
    one = mc.weight_hotspots(weights[:, 0], positions, k=15)      # a single column works too
    assert one["z"].shape == (len(weights), 1)


def test_weight_hotspot_z_is_getis_ord_gi_star_by_hand():
    # Six cells on a line, k = 2: cell 0's neighbourhood is cells 0, 1, 2
    positions = np.column_stack([np.zeros(6), np.zeros(6), np.arange(6.0)])
    x = np.array([5.0, 4.0, 3.0, 0.0, 1.0, 0.0])
    n, w = len(x), 3
    s = np.sqrt(np.mean(x ** 2) - x.mean() ** 2)
    expected = (x[:3].sum() - x.mean() * w) / (s * np.sqrt((n * w - w ** 2) / (n - 1)))
    z = mc.weight_hotspots(x, positions, k=2)["z"][:, 0]
    assert z[0] == pytest.approx(expected)


def test_archetype_weight_columns_are_found_in_archetype_order():
    columns = ["archetype_10_weight", "archetype_2_weight", "archetype_1_weight",
               "archetype_1_distance", "archetype", "archetype_hotspot", "x"]
    assert mc.archetype_weight_columns(columns) == [
        "archetype_1_weight", "archetype_2_weight", "archetype_10_weight"]


# --------------------------------------------------------------------------
# Archetypes of a reference: every dataset read against the same corners
# --------------------------------------------------------------------------

def _distance_to_triangle(point, corners=CORNERS):
    """Distance of a 2D point to the filled triangle, by hand: 0 inside, else
    the distance to the nearest edge."""
    edges = [(corners[i], corners[(i + 1) % 3]) for i in range(3)]
    sides = [(q - p)[0] * (point - p)[1] - (q - p)[1] * (point - p)[0] for p, q in edges]
    if min(sides) >= 0 or max(sides) <= 0:
        return 0.0

    def to_segment(p, q):
        t = np.clip(np.dot(point - p, q - p) / np.dot(q - p, q - p), 0.0, 1.0)
        return np.linalg.norm(point - (p + t * (q - p)))

    return min(to_segment(p, q) for p, q in edges)


def test_a_cell_inside_fixed_archetypes_gets_its_barycentric_weights():
    weights = np.random.default_rng(12).dirichlet(np.ones(3), 300)
    projection = mc.project_onto_archetypes(weights @ CORNERS, CORNERS)
    np.testing.assert_allclose(projection["weights"], weights, atol=1e-8)
    np.testing.assert_allclose(projection["residual"], 0.0, atol=1e-8)


def test_a_cell_outside_goes_to_the_nearest_point_of_the_polytope():
    # The residual is the distance to the polytope: how far a cell lies
    # beyond the shapes the corners span
    points = np.random.default_rng(13).uniform(-3.0, 7.0, (400, 2))
    projection = mc.project_onto_archetypes(points, CORNERS)
    w = projection["weights"]
    assert (w >= 0).all()
    np.testing.assert_allclose(w.sum(axis=1), 1.0)
    expected = [_distance_to_triangle(p) for p in points]
    np.testing.assert_allclose(projection["residual"], expected, atol=1e-7)
    np.testing.assert_allclose(np.linalg.norm(w @ CORNERS - points, axis=1), expected, atol=1e-7)


def test_projection_onto_the_fitted_archetypes_refines_the_weights_of_the_fit():
    # The fit's weights are its last few gradient steps; the projection
    # solves the same weight step to the end: never further from a cell,
    # and close to the fit's mixtures
    points, _w = _triangle()
    fit = mc.fit_archetypes(points, 3)
    projection = mc.project_onto_archetypes(points, fit["archetypes"])
    fitted = np.linalg.norm(fit["weights"] @ fit["archetypes"] - points, axis=1)
    assert (projection["residual"] <= fitted + 1e-9).all()
    assert np.abs(projection["weights"] - fit["weights"]).mean() < 1e-3


def test_projection_reads_the_archetype_modes_and_skips_cells_without_coordinates():
    rng = np.random.default_rng(14)
    planar = rng.dirichlet(np.ones(3), 20) @ CORNERS
    points = np.column_stack([planar, rng.normal(size=(20, 3))])      # later modes: not used
    points[5] = np.nan
    projection = mc.project_onto_archetypes(points, CORNERS)
    assert np.isnan(projection["weights"][5]).all() and np.isnan(projection["residual"][5])
    rest = np.delete(np.arange(20), 5)
    np.testing.assert_allclose(projection["weights"][rest],
                               mc.project_onto_archetypes(planar[rest], CORNERS)["weights"])


def test_specialist_thresholds_lie_between_the_last_specialist_and_the_next_cell():
    # Nearest 2 of 5 cells per archetype: A1's at 0.1 and 0.2, the next cell
    # at 3.0; A2's at 0.15 and 0.3, the next at 4.0 -- halfway, no cell sits
    # on the boundary.  With fixed thresholds every cell within one is a
    # specialist (of the nearer archetype if within two), whatever share of
    # the cells that makes
    d = np.array([[0.1, 5.0], [0.2, 0.15], [3.0, 0.3], [4.0, 4.0], [5.0, 5.0],
                  [np.nan, np.nan]])
    thresholds = mc.specialist_thresholds(d, share=0.4)
    np.testing.assert_allclose(thresholds, [1.6, 2.15])
    np.testing.assert_array_equal(mc.archetype_specialists(d, thresholds=thresholds),
                                  mc.archetype_specialists(d, share=0.4))
    np.testing.assert_array_equal(mc.archetype_specialists(d, thresholds=[0.25, 0.35]),
                                  [1, 2, 2, 0, 0, -1])
    np.testing.assert_array_equal(mc.archetype_specialists(d, thresholds=[3.5, 0.1]),
                                  [1, 1, 1, 0, 0, -1])


def test_thresholds_of_the_reference_label_its_own_cells_as_the_ranks_do():
    points, _w = _triangle()
    distances = mc.archetype_distances(points, mc.fit_archetypes(points, 3))
    thresholds = mc.specialist_thresholds(distances, share=0.1)
    np.testing.assert_array_equal(mc.archetype_specialists(distances, thresholds=thresholds),
                                  mc.archetype_specialists(distances, share=0.1))


def test_the_reference_keeps_corners_thresholds_and_the_spread_of_its_residuals():
    points, _w = _triangle()
    fit = mc.fit_archetypes(points, 3)
    reference = mc.archetype_reference(points, fit["archetypes"], share=0.1)
    np.testing.assert_allclose(reference["archetypes"], fit["archetypes"])
    np.testing.assert_allclose(reference["thresholds"], mc.specialist_thresholds(
        mc.archetype_distances(points, fit), share=0.1))
    residual = mc.project_onto_archetypes(points, fit["archetypes"])["residual"]
    assert reference["residual_95"] == pytest.approx(np.percentile(residual, 95))
    assert reference["share"] == 0.1 and reference["n_cells"] == len(points)


def test_cell_archetypes_are_the_archetype_columns_of_the_results_table():
    points, _w = _triangle()
    fit = mc.fit_archetypes(points, 3)
    table = mc.cell_archetypes(points, mc.archetype_reference(points, fit["archetypes"]))
    distance_columns = [f"archetype_{k}_distance" for k in (1, 2, 3)]
    assert list(table.columns) == ["archetype_1_weight", "archetype_1_distance",
                                   "archetype_2_weight", "archetype_2_distance",
                                   "archetype_3_weight", "archetype_3_distance",
                                   "archetype_residual", "archetype"]
    distances = mc.archetype_distances(points, fit)
    np.testing.assert_allclose(table[distance_columns].values, distances)
    np.testing.assert_allclose(table[mc.archetype_weight_columns(table.columns)].values,
                               mc.project_onto_archetypes(points, fit["archetypes"])["weights"])
    np.testing.assert_array_equal(table["archetype"], mc.archetype_specialists(distances, 0.1))


def test_fixed_thresholds_let_another_animal_hold_more_specialists_of_a_corner():
    # A second animal whose cells crowd the first corner: by the reference's
    # distances it holds far more A1 specialists than the reference's 10 % --
    # ranks within the animal would give every corner its 10 % again
    points, _w = _triangle()
    reference = mc.archetype_reference(points, mc.fit_archetypes(points, 3)["archetypes"])
    first = int(np.argmin(np.linalg.norm(reference["archetypes"] - CORNERS[0], axis=1))) + 1
    crowded = np.random.default_rng(15).dirichlet([8.0, 1.0, 1.0], 600) @ CORNERS
    table = mc.cell_archetypes(crowded, reference)
    distances = table[[f"archetype_{k}_distance" for k in (1, 2, 3)]].values
    assert (table["archetype"] == first).mean() > 0.3
    assert (mc.archetype_specialists(distances, share=0.1) == first).mean() <= 0.1


# --------------------------------------------------------------------------
# Archetype numbers: the same corner keeps its number from fit to fit
# --------------------------------------------------------------------------

def test_a_new_fit_takes_the_numbers_of_the_reference_corners_it_follows():
    # The reference numbered the corners as CORNERS; a refit finds them in
    # another order: each takes the number of the reference corner whose
    # weights its own follow
    points, weights = _triangle()
    corners, numbering = mc.number_archetypes(CORNERS[[2, 0, 1]], points,
                                              reference_weights=weights)
    np.testing.assert_array_equal(corners, CORNERS)
    assert list(numbering["reference"]) == [1, 2, 3]


def test_corners_beyond_the_reference_come_after_its_own():
    # A reference of two corners (its A1 the top corner, its A2 the origin):
    # they keep 1 and 2, the third corner of the refit comes last
    points, weights = _triangle()
    corners, numbering = mc.number_archetypes(CORNERS[[1, 2, 0]], points,
                                              reference_weights=weights[:, [2, 0]])
    np.testing.assert_array_equal(corners, CORNERS[[2, 0, 1]])
    assert list(numbering["reference"]) == [1, 2, 0]


def test_fewer_corners_than_the_reference_keep_its_order():
    # Four reference corners, the first followed by no corner of the refit
    # (weights unrelated to the cells): the three matched ones are numbered
    # 1-3 in the reference's order
    points, weights = _triangle()
    unrelated = np.random.default_rng(16).dirichlet(np.ones(3), len(points))[:, :1]
    corners, numbering = mc.number_archetypes(
        CORNERS, points, reference_weights=np.column_stack([unrelated, weights[:, [2, 0, 1]]]))
    np.testing.assert_array_equal(corners, CORNERS[[2, 0, 1]])
    assert list(numbering["reference"]) == [2, 3, 4]


def test_without_a_reference_corners_are_numbered_along_the_first_mode():
    # Highest on mode 1 first, ties broken by mode 2
    corners, numbering = mc.number_archetypes(CORNERS, _triangle()[0])
    np.testing.assert_array_equal(corners, CORNERS[[1, 2, 0]])
    assert list(numbering["reference"]) == [0, 0, 0]
    tied = np.array([[1.0, 0.0], [1.0, 2.0], [0.0, 1.0]])
    np.testing.assert_array_equal(mc.number_archetypes(tied, _triangle()[0])[0],
                                  tied[[1, 0, 2]])
