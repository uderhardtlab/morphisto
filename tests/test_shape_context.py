"""
tests/test_shape_context.py
How unusual every cell's shape is for where it sits (src/shape_context.py):
each cell against the median shape of its nearest neighbours (the cell itself
left out), the residual as a robust Mahalanobis distance, standardised; where
such anomalies gather (Gi* of the capped score) a candidate local event, an
anomaly among ordinary neighbours a likely segmentation error; beside it the
autoencoder's reconstruction error and the SPHARM misfit.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import shape_context as sc  # noqa: E402

# --------------------------------------------------------------------------
# Synthetic tissue: cells on a jittered grid in a flat layer, a shape
# embedding of independent modes whose spread falls as a PCA's does
# --------------------------------------------------------------------------

GAP_UM = 12.0


def _layer(seed=0, n_side=40, n_modes=8):
    rng = np.random.default_rng(seed)
    y, x = np.meshgrid(np.arange(n_side) * GAP_UM, np.arange(n_side) * GAP_UM, indexing="ij")
    positions = np.column_stack([x.ravel(), y.ravel(), np.zeros(n_side * n_side)])
    positions[:, :2] += rng.uniform(-0.25, 0.25, (len(positions), 2)) * GAP_UM
    positions[:, 2] = rng.normal(0.0, 2.0, len(positions))
    spread = np.linspace(2.0, 1.0, n_modes)
    embedding = rng.normal(size=(len(positions), n_modes)) * spread
    return rng, positions, embedding, spread


def _direction(rng, n_modes):
    u = rng.normal(size=n_modes)
    return u / np.linalg.norm(u)


def _plant_patch(rng, positions, embedding, spread, centre, size, shift=8.0):
    """The *size* cells nearest *centre* (x, y) changed shape together: moved
    *shift* standard deviations along one direction of the embedding."""
    members = np.argsort(np.linalg.norm(positions[:, :2] - centre, axis=1))[:size]
    embedding[members] += shift * _direction(rng, embedding.shape[1]) * spread
    return members


def _plant_isolated(rng, positions, embedding, spread, n, avoid, shift=8.0, apart_um=60.0):
    """*n* single odd cells, each moved along its own direction, at least
    *apart_um* from each other and from the cells in *avoid*."""
    chosen = []
    for i in rng.permutation(len(positions)):
        taken = positions[np.concatenate([avoid, chosen]).astype(int)]
        if np.min(np.linalg.norm(taken[:, :2] - positions[i, :2], axis=1)) >= apart_um:
            chosen.append(i)
            embedding[i] += shift * _direction(rng, embedding.shape[1]) * spread
        if len(chosen) == n:
            break
    return np.array(chosen)


PATCH_CENTRES = (np.array([100.0, 100.0]), np.array([380.0, 120.0]), np.array([240.0, 380.0]))


def _planted_field(seed=1, patch_size=8):
    rng, positions, embedding, spread = _layer(seed)
    patches = [_plant_patch(rng, positions, embedding, spread, c, patch_size)
               for c in PATCH_CENTRES]
    isolated = _plant_isolated(rng, positions, embedding, spread, 12, np.concatenate(patches))
    return positions, embedding, patches, isolated


# --------------------------------------------------------------------------
# What the neighbours predict
# --------------------------------------------------------------------------

# Six cells on a line, one um apart
LINE = np.column_stack([np.arange(6.0), np.zeros(6), np.zeros(6)])


def test_the_prediction_is_the_median_of_the_k_nearest_other_cells():
    values = np.array([10.0, 0.0, 1.0, 5.0, 2.0, 9.0])
    predicted = sc.neighbour_median(values, LINE, k=2)
    # Cell 0: cells 1, 2; cell 2: cells 1, 3; cell 5: cells 4, 3
    assert predicted[0] == pytest.approx(0.5)
    assert predicted[2] == pytest.approx(2.5)
    assert predicted[5] == pytest.approx(3.5)


def test_one_odd_neighbour_does_not_move_the_prediction():
    values = np.array([10.0, 0.0, 1.0, 5.0, 2.0, 9.0])
    # Cell 2's four nearest: cells 1, 3 (1 um), 0, 4 (2 um) -- 0, 5, 10, 2
    assert sc.neighbour_median(values, LINE, k=4)[2] == pytest.approx(3.5)
    values[0] = 1000.0
    assert sc.neighbour_median(values, LINE, k=4)[2] == pytest.approx(3.5)


def test_a_cell_never_predicts_itself():
    values = np.array([10.0, 0.0, 1.0, 5.0, 2.0, 9.0])
    before = sc.neighbour_median(values, LINE, k=2)
    values[0] = 1000.0
    after = sc.neighbour_median(values, LINE, k=2)
    assert after[0] == before[0]
    assert after[1] == pytest.approx(500.5)                 # cell 1 sees cells 0 and 2


def test_two_cells_on_one_spot_still_leave_themselves_out():
    positions = np.column_stack([[0.0, 0.0, 1.0, 2.0], np.zeros(4), np.zeros(4)])
    predicted = sc.neighbour_median(np.array([100.0, 0.0, 4.0, 8.0]), positions, k=1)
    assert predicted[0] == 0.0 and predicted[1] == 100.0


def test_cells_without_a_value_or_position_get_none_and_are_no_ones_neighbours():
    values = np.array([10.0, np.nan, 1.0, 5.0, 2.0, 9.0])
    positions = LINE.copy()
    positions[4] = np.nan
    predicted = sc.neighbour_median(values, positions, k=2)
    assert np.isnan(predicted[1]) and np.isnan(predicted[4])
    assert predicted[0] == pytest.approx(3.0)               # cells 2 and 3
    assert predicted[5] == pytest.approx(3.0)               # cells 3 and 2


def test_the_prediction_keeps_every_mode_of_the_embedding():
    values = np.column_stack([np.arange(6.0), 10 * np.arange(6.0)])
    predicted = sc.neighbour_median(values, LINE, k=2)
    np.testing.assert_allclose(predicted[0], [1.5, 15.0])


# --------------------------------------------------------------------------
# Standardised scores
# --------------------------------------------------------------------------

def test_robust_z_is_standard_normal_whatever_a_few_gross_outliers_do():
    rng = np.random.default_rng(0)
    values = np.concatenate([rng.normal(5.0, 2.0, 5000), np.full(100, 1e3), [np.nan]])
    z = sc.robust_z(values)
    assert np.isnan(z[-1])
    assert abs(np.median(z[:5000])) < 0.05
    assert 0.95 < z[:5000].std() < 1.08
    assert (z[5000:5100] > 100).all()


def _correlated(rng, n, p):
    a = rng.normal(size=(p, p))
    covariance = a @ a.T + p * np.eye(p)
    residuals = rng.multivariate_normal(np.zeros(p), covariance, n)
    true = np.sqrt(np.einsum("ij,jk,ik->i", residuals, np.linalg.inv(covariance), residuals))
    return residuals, true


def test_distances_of_gaussian_residuals_are_their_mahalanobis_distances():
    residuals, true = _correlated(np.random.default_rng(1), 3000, 5)
    distance, _z = sc.robust_mahalanobis(residuals)
    assert np.corrcoef(distance, true)[0, 1] > 0.99
    assert 0.93 < np.median(distance / true) < 1.07


def test_gross_outliers_do_not_inflate_the_covariance():
    rng = np.random.default_rng(2)
    residuals, true = _correlated(rng, 3000, 5)
    outliers = rng.normal(size=(300, 5)) * 30.0
    distance, z = sc.robust_mahalanobis(np.vstack([residuals, outliers]))
    assert 0.93 < np.median(distance[:3000] / true) < 1.07
    assert (z[3000:] > 5).mean() > 0.95


def test_the_standardised_score_of_typical_cells_is_standard_normal():
    rng = np.random.default_rng(3)
    _distance, z = sc.robust_mahalanobis(rng.normal(size=(4000, 20)) * np.linspace(3, 1, 20))
    assert abs(np.median(z)) < 0.1
    assert 1.2 < np.subtract(*np.percentile(z, [75, 25])) < 1.5      # 1.35 for a normal
    assert (z >= 3).mean() < 0.01


def test_cells_without_residuals_get_no_score():
    residuals = np.random.default_rng(4).normal(size=(200, 3))
    residuals[7, 1] = np.nan
    distance, z = sc.robust_mahalanobis(residuals)
    assert np.isnan(distance[7]) and np.isnan(z[7])
    assert np.isfinite(distance[:7]).all() and np.isfinite(z[8:]).all()


# --------------------------------------------------------------------------
# Unusual for where it sits
# --------------------------------------------------------------------------

def test_a_smooth_gradient_across_the_field_is_context_not_anomaly():
    _rng, positions, embedding, _spread = _layer(5)
    plain = sc.context_anomaly(embedding, positions, k=20)["context_z"].values
    embedding[:, 0] += 0.05 * positions[:, 0]           # 24 across the field: 12 SD of mode 1
    graded = sc.context_anomaly(embedding, positions, k=20)["context_z"].values
    assert (graded >= 3).mean() < 0.01
    # The neighbours share the gradient: the scores stay what they were
    # (against the median of the whole field, r falls to 0.90)
    assert np.corrcoef(plain, graded)[0, 1] > 0.98


def test_a_shape_ordinary_in_the_tissue_is_found_where_it_does_not_belong():
    rng, positions, embedding, _spread = _layer(6)
    # Two regions of different typical shape, a smooth transition between them
    embedding[:, 0] += 8.0 * np.tanh((positions[:, 0] - 240.0) / 40.0)
    strays = rng.choice(np.flatnonzero(positions[:, 0] > 380), 6, replace=False)
    embedding[strays, 0] = -8.0 + rng.normal(0.0, 2.0, 6)     # typical of the other region
    z = sc.context_anomaly(embedding, positions, k=20)["context_z"].values
    assert (z[strays] >= 3).all()
    others = np.setdiff1d(np.arange(len(z)), strays)
    assert (z[others] >= 3).mean() < 0.015


def test_isolated_odd_cells_stand_out_against_their_neighbours():
    positions, embedding, _patches, isolated = _planted_field()
    z = sc.context_anomaly(embedding, positions, k=20)["context_z"].values
    assert (z[isolated] >= 3).all()


def test_the_score_is_the_distance_standardised_over_the_cells():
    positions, embedding, _patches, _isolated = _planted_field()
    context = sc.context_anomaly(embedding, positions, k=20)
    order = np.argsort(context["context_distance"].values)
    assert (np.diff(context["context_z"].values[order]) >= -1e-12).all()   # same ranking
    assert abs(context["context_z"].median()) < 1e-9


def test_a_patch_wider_than_the_neighbourhood_predicts_itself_but_its_corners():
    rng, positions, embedding, spread = _layer(7)
    column, row = np.round(positions[:, 0] / GAP_UM), np.round(positions[:, 1] / GAP_UM)
    block = (column >= 15) & (column < 25) & (row >= 15) & (row < 25)    # 10 x 10 cells
    embedding[block] += 8.0 * _direction(rng, embedding.shape[1]) * spread
    z = sc.context_anomaly(embedding, positions, k=20)["context_z"].values
    core = (column >= 18) & (column < 22) & (row >= 18) & (row < 22)
    corners = block & np.isin(column, [15, 24]) & np.isin(row, [15, 24])
    assert (z[core] >= 3).mean() == 0           # its own neighbours predict the interior
    assert (z[corners] >= 3).mean() >= 0.75     # most of a corner's neighbours lie outside


# --------------------------------------------------------------------------
# Clustered and isolated anomalies
# --------------------------------------------------------------------------

def test_planted_patches_are_clustered_and_isolated_odd_cells_isolated():
    positions, embedding, patches, isolated = _planted_field()
    z = sc.context_anomaly(embedding, positions, k=20)["context_z"].values
    sites = sc.anomaly_sites(z, positions, k=10)
    members = np.concatenate(patches)
    assert (sites["context_anomaly"].values[members] == "clustered").mean() >= 0.8
    assert (sites["context_anomaly"].values[isolated] == "isolated").all()


def test_each_patch_becomes_one_site():
    positions, embedding, patches, isolated = _planted_field()
    z = sc.context_anomaly(embedding, positions, k=20)["context_z"].values
    sites = sc.anomaly_sites(z, positions, k=10)
    site, anomaly = sites["context_site"].values, sites["context_anomaly"].values
    found = []
    for members in patches:
        clustered = members[anomaly[members] == "clustered"]
        assert len(np.unique(site[clustered])) == 1 and site[clustered][0] > 0
        found.append(site[clustered][0])
    assert len(set(found)) == 3 and site.max() == 3
    assert (site[anomaly == "isolated"] == 0).all()


def test_a_single_extreme_cell_makes_no_hotspot():
    _rng, positions, _embedding, _spread = _layer(8)
    z = np.random.default_rng(8).normal(size=len(positions))
    z[820] = 50.0
    sites = sc.anomaly_sites(z, positions, k=10)
    assert sites["context_anomaly"][820] == "isolated"
    assert (sites["context_q"] > 0.05).all() and (sites["context_site"] == 0).all()


def test_without_planted_anomalies_almost_nothing_is_called():
    _rng, positions, embedding, _spread = _layer(9)
    z = sc.context_anomaly(embedding, positions, k=20)["context_z"].values
    sites = sc.anomaly_sites(z, positions, k=10)
    assert (sites["context_anomaly"] != "").mean() < 0.01
    assert (sites["context_anomaly"] != "clustered").all()


# --------------------------------------------------------------------------
# What the autoencoder fails to reproduce
# --------------------------------------------------------------------------

class _Echo(torch.nn.Module):
    """An autoencoder that hands its input back, through a fixed mask: its
    reconstruction is known."""

    def __init__(self, keep=None):
        super().__init__()
        self.keep = keep

    def forward(self, x):
        return (x if self.keep is None else x * self.keep), x.flatten(1)[:, :2]


class _Fixed(torch.nn.Module):
    """An autoencoder that always answers with the same grid."""

    def __init__(self, grid):
        super().__init__()
        self.register_buffer("grid", torch.as_tensor(grid)[None, None])

    def forward(self, x):
        return self.grid.expand(len(x), -1, -1, -1, -1), x.flatten(1)[:, :2]


def _box(lo, hi, size=16):
    grid = np.zeros((size, size, size), np.float32)
    grid[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] = 1.0
    return grid


def test_a_perfect_autoencoder_has_no_reconstruction_error():
    grids = np.stack([_box((2, 3, 4), (12, 9, 8)), _box((5, 5, 5), (9, 9, 9))])
    np.testing.assert_allclose(sc.reconstruction_errors(_Echo(), grids, use_gpu=False), 0.0,
                               atol=1e-6)


def test_the_error_is_the_share_of_the_cell_not_reproduced():
    # A box symmetric about the centre in every pose; the network keeps half of it
    keep = torch.zeros(1, 1, 16, 16, 16)
    keep[..., :8, :, :] = 1.0
    grids = _box((4, 6, 7), (12, 10, 9))[None]
    error = sc.reconstruction_errors(_Echo(keep), grids, use_gpu=False)
    # Dice of half the cell against all of it: 2 (V/2) / (V/2 + V) = 2/3
    assert error[0] == pytest.approx(1 / 3, abs=1e-6)


def test_the_error_is_averaged_over_the_four_poses_of_a_canonical_grid():
    # A box in a corner: each half turn takes it to where the fixed answer is not
    corner = _box((0, 0, 0), (6, 4, 2))
    error = sc.reconstruction_errors(_Fixed(corner), corner[None], use_gpu=False)
    assert error[0] == pytest.approx((0 + 1 + 1 + 1) / 4, abs=1e-6)


def test_an_empty_grid_has_no_reconstruction_error():
    grids = np.stack([np.zeros((16, 16, 16), np.float32), _box((5, 5, 5), (9, 9, 9))])
    error = sc.reconstruction_errors(_Echo(), grids, use_gpu=False, batch_size=1)
    assert np.isnan(error[0]) and error[1] == pytest.approx(0.0, abs=1e-6)


# --------------------------------------------------------------------------
# The quality-control table
# --------------------------------------------------------------------------

def test_the_quality_table_holds_the_three_checks_side_by_side():
    positions, embedding, patches, isolated = _planted_field()
    rng = np.random.default_rng(10)
    ae_error = 0.1 * np.exp(rng.normal(0.0, 0.1, len(positions)))
    ae_error[isolated[0]], ae_error[5] = 1.0, np.nan          # ten times the typical error
    ae_error[7] = 0.01                                        # a tenth of it
    misfit = 0.08 * np.exp(rng.normal(0.0, 0.2, len(positions)))
    table = sc.quality_table(embedding, positions, ae_error=ae_error, spharm_misfit=misfit,
                             k=20, site_k=10)
    assert len(table) == len(positions)
    for column in ("context_distance", "context_z", "context_gi", "context_q", "context_anomaly",
                   "context_site", "ae_error", "ae_error_z", "spharm_misfit", "spharm_misfit_z"):
        assert column in table.columns
    assert table["ae_error_z"][isolated[0]] > 10                # log 10 over a spread of 0.1
    # On the log scale ten times and a tenth of the typical error are as far out
    assert table["ae_error_z"][7] == pytest.approx(-table["ae_error_z"][isolated[0]], rel=0.05)
    assert np.isnan(table["ae_error_z"][5]) and np.isfinite(table["ae_error_z"][6])
    assert abs(table["spharm_misfit_z"].median()) < 1e-9
    assert (table["context_anomaly"].values[isolated] == "isolated").all()
    plain = sc.quality_table(embedding, positions, k=20, site_k=10)
    assert "ae_error" not in plain.columns and "spharm_misfit_z" not in plain.columns


# --------------------------------------------------------------------------
# The tissue map
# --------------------------------------------------------------------------

def test_the_context_map_marks_the_clustered_and_the_isolated_anomalies():
    positions, embedding, _patches, _isolated = _planted_field()
    table = sc.quality_table(embedding, positions, k=20, site_k=10)
    fig = sc.plot_context_map(positions[:, 0], positions[:, 1], table)
    marks = {c.get_label(): c.get_offsets() for ax in fig.axes for c in ax.collections}
    for kind in ("clustered", "isolated"):
        expected = positions[table["context_anomaly"].values == kind][:, :2]
        np.testing.assert_allclose(np.sort(np.asarray(marks[kind]), axis=0),
                                   np.sort(expected, axis=0))
