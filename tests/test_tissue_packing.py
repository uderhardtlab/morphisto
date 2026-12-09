"""
tests/test_tissue_packing.py
Packing in the lining (src/tissue_packing.py): every cell's territory -- the
part of the layer's plane nearer its nucleus than any other, clipped to the
tissue footprint --, the cell's own footprint in the same plane, the tests of
how much of a cell's shape its territory imposes, and the intrinsic shape left
when that is taken out.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import tissue_packing as tp  # noqa: E402
from tests import packing_synth as ps  # noqa: E402


def _table(cells, **kwargs):
    return tp.packing_table(cells["cell_voxels"], cells["spacing"], cells["seeds_um"],
                            cells["normals"], **kwargs)


def _axial_deg(a, b):
    """Smallest angle (degrees) between two axes given in radians."""
    d = np.degrees(np.asarray(a) - np.asarray(b)) % 180.0
    return np.minimum(d, 180.0 - d)


# --------------------------------------------------------------------------
# The plane of the layer
# --------------------------------------------------------------------------

def test_the_plane_of_a_layer_facing_the_optical_axis_is_the_image_xy():
    frame = tp.plane_frame([1.0, 0.0, 0.0])
    np.testing.assert_allclose(frame, [[0, 0, 1], [0, 1, 0], [1, 0, 0]], atol=1e-12)


def test_the_plane_frame_is_orthonormal_and_starts_from_the_image_x_axis():
    normal = np.array([0.8, -0.36, 0.48])
    frame = tp.plane_frame(-normal)                    # the side of the normal is free
    np.testing.assert_allclose(frame @ frame.T, np.eye(3), atol=1e-12)
    np.testing.assert_allclose(np.abs(frame[2] @ normal), 1.0, atol=1e-12)
    x_in_plane = np.array([0, 0, 1.0]) - normal * (normal @ [0, 0, 1.0])
    np.testing.assert_allclose(frame[0], x_in_plane / np.linalg.norm(x_in_plane), atol=1e-12)
    assert frame[1] @ [0, 1.0, 0] > 0                  # v leans towards the image y axis


# --------------------------------------------------------------------------
# Seeds and voxels from the label images
# --------------------------------------------------------------------------

SEED_COLUMNS = ["seed_z_um", "seed_y_um", "seed_x_um"]


def _labels():
    """Cells 3, 5, 7 and the nuclei of 3 and 7 (5 has none; 7's sticks out)."""
    cells = np.zeros((5, 20, 20), np.uint16)
    nuclei = np.zeros_like(cells)
    cells[1:4, 2:12, 2:12] = 3
    nuclei[2:3, 3:5, 3:5] = 3                           # off the cell's centre
    cells[1:4, 14:18, 14:18] = 5
    cells[1:4, 2:6, 14:18] = 7
    nuclei[2:3, 4:8, 15:17] = 7                         # half of it outside its cell
    return cells, nuclei


def test_seeds_are_the_nucleus_centroids_in_um():
    cells, nuclei = _labels()
    seeds = tp.nucleus_seeds(nuclei, cells, [3, 5, 7], (2.0, 0.5, 0.5))
    np.testing.assert_allclose(seeds.loc[0, SEED_COLUMNS].to_numpy(float), [4.0, 1.75, 1.75])
    assert seeds.loc[0, "nucleus_inside"] == pytest.approx(1.0)
    assert not seeds.loc[0, "seed_from_cell"]


def test_a_cell_without_a_nucleus_is_seeded_at_its_own_centroid_and_flagged():
    cells, nuclei = _labels()
    seeds = tp.nucleus_seeds(nuclei, cells, [3, 5, 7], (2.0, 0.5, 0.5))
    np.testing.assert_allclose(seeds.loc[1, SEED_COLUMNS].to_numpy(float), [4.0, 7.75, 7.75])
    assert seeds.loc[1, "seed_from_cell"]
    assert np.isnan(seeds.loc[1, "nucleus_inside"])


def test_nucleus_inside_is_the_share_of_its_voxels_within_its_cell():
    cells, nuclei = _labels()
    seeds = tp.nucleus_seeds(nuclei, cells, [3, 5, 7], (2.0, 0.5, 0.5))
    assert seeds.loc[2, "nucleus_inside"] == pytest.approx(0.5)
    assert not seeds.loc[2, "seed_from_cell"]


def test_a_nucleus_mostly_outside_its_cell_is_not_its_seed():
    cells, nuclei = _labels()
    cells[1:4, 14:18, 2:6] = 9
    nuclei[2:3, 14:16, 8:10] = 9                       # same id, another place
    seeds = tp.nucleus_seeds(nuclei, cells, [9], (2.0, 0.5, 0.5))
    np.testing.assert_allclose(seeds.loc[0, SEED_COLUMNS].to_numpy(float), [4.0, 7.75, 1.75])
    assert seeds.loc[0, "seed_from_cell"]
    assert seeds.loc[0, "nucleus_inside"] == pytest.approx(0.0)


def test_cell_voxels_are_the_image_indices_of_each_cell_in_the_order_asked():
    cells, _nuclei = _labels()
    voxels = tp.cell_voxels(cells, [5, 3])
    for got, label in zip(voxels, (5, 3)):
        expected = np.argwhere(cells == label)
        np.testing.assert_array_equal(got[np.lexsort(got.T[::-1])], expected)


def test_mask_voxels_place_the_pipelines_boxed_masks_back_in_the_image():
    cells, _nuclei = _labels()
    masks = []
    for label in (7, 3):                                # as extract_individual_masks: padded boxes
        box = np.argwhere(cells == label)
        low, high = np.maximum(box.min(axis=0) - 2, 0), box.max(axis=0) + 3
        roi = cells[low[0]:high[0], low[1]:high[1], low[2]:high[2]]
        masks.append((label, (roi == label).astype(np.uint8),
                      (low[0], high[0], low[1], high[1], low[2], high[2]), 0, "NA13"))
    for got, label in zip(tp.mask_voxels(masks), (7, 3)):
        np.testing.assert_array_equal(got[np.lexsort(got.T[::-1])], np.argwhere(cells == label))


# --------------------------------------------------------------------------
# Territories
# --------------------------------------------------------------------------

def test_a_rectangular_lattice_gives_rectangular_territories():
    cells = ps.synthetic_lining("filled", width_um=120, depth_um=100, step_um=16,
                                lattice_kind="rect", aspect=1.6, jitter=0.0)
    table = _table(cells)
    inner = cells["interior"]
    assert inner.sum() >= 40
    np.testing.assert_allclose(table.loc[inner, "territory_area_um2"], 160.0, rtol=0.02)
    np.testing.assert_allclose(table.loc[inner, "territory_anisotropy"], 1 - 10 / 16, atol=0.02)
    assert _axial_deg(table.loc[inner, "territory_orientation"], 0.0).max() < 2.0
    assert (table.loc[inner, "territory_neighbours"] == 4).all()


def test_a_hexagonal_lattice_gives_six_neighbours_and_round_territories():
    cells = ps.synthetic_lining("filled", width_um=120, depth_um=120, step_um=12, jitter=0.0)
    table = _table(cells)
    inner = cells["interior"]
    np.testing.assert_allclose(table.loc[inner, "territory_area_um2"],
                               cells["territory_area_um2"][inner], rtol=0.02)
    # where the lattice is whole (no neighbour cut off by the domain): hexagons
    regular = inner & np.isclose(cells["territory_area_um2"], np.sqrt(3) / 2 * 12 ** 2, rtol=0.01)
    assert regular.sum() > 60
    assert table.loc[regular, "territory_anisotropy"].max() < 0.03
    assert (table.loc[regular, "territory_neighbours"] == 6).all()


def test_turning_the_lattice_turns_the_territories():
    cells = ps.synthetic_lining("filled", width_um=140, depth_um=140, step_um=16,
                                lattice_kind="rect", aspect=1.6, rotation_deg=30.0,
                                jitter=0.0)
    table = _table(cells)
    inner = cells["interior"]
    assert inner.sum() > 30
    assert _axial_deg(table.loc[inner, "territory_orientation"], np.radians(30.0)).max() < 2.0


def test_edge_cells_are_flagged_and_interior_cells_are_not():
    cells = ps.synthetic_lining("filled", width_um=120, depth_um=100, step_um=16,
                                lattice_kind="rect", aspect=1.6, jitter=0.0)
    table = _table(cells)
    np.testing.assert_array_equal(table["territory_edge"].values, ~cells["interior"])
    np.testing.assert_array_equal(tp.interior_cells(table), cells["interior"])


def test_cells_seeded_at_their_own_centroid_are_not_bounded_by_neighbours_alone():
    cells = ps.synthetic_lining("filled", width_um=120, depth_um=100, step_um=16,
                                lattice_kind="rect", aspect=1.6, jitter=0.0)
    table = _table(cells)
    own_centroid = np.zeros(len(table), bool)
    own_centroid[np.flatnonzero(cells["interior"])[:3]] = True
    flagged = table.assign(seed_from_cell=own_centroid)
    np.testing.assert_array_equal(tp.interior_cells(flagged), cells["interior"] & ~own_centroid)


def test_a_cell_far_from_the_rest_keeps_a_bounded_territory_and_is_an_edge_cell():
    near_a = ps.ellipse_region((8, 5), 0.0, (30.0, 30.0))
    near_b = near_a + [20.0, 0.0]                     # 4 um gap between the tips
    far = near_a + [100.0, 0.0]
    cells = ps.draw_cells([near_a, near_b, far], [[30, 30], [50, 30], [130, 30]])
    table = _table(cells, closing_um=10.0)
    assert table.loc[2, "territory_area_um2"] == pytest.approx(
        table.loc[2, "footprint_area_um2"], rel=0.03)
    assert table.loc[2, "territory_neighbours"] == 0
    assert table["territory_edge"].all()
    # the 4 um gap is closed: the pair meet at their bisector
    assert (table.loc[:1, "territory_neighbours"] == 1).all()
    assert (table.loc[:1, "territory_area_um2"] > table.loc[:1, "footprint_area_um2"] + 5).all()


def test_cells_off_the_layer_neither_seed_nor_claim_territory():
    left = ps.layer_raster(20, 20)
    right = left + [21.0, 0.0]
    under = ps.ellipse_region((3, 3), 0.0, (10.0, 10.0))      # beneath the left cell
    seeds = [[10, 10], [31, 10], [7, 7]]
    three = ps.draw_cells([left, right, under], seeds)
    two = ps.draw_cells([left, right], seeds[:2])
    with_under = _table(three, layer=np.array([True, True, False]))
    without = _table(two)
    np.testing.assert_allclose(with_under.loc[:1, "territory_area_um2"],
                               without["territory_area_um2"])
    assert np.isnan(with_under.loc[2, "territory_area_um2"])
    assert with_under.loc[2, "footprint_area_um2"] == pytest.approx(np.pi * 9, rel=0.15)


# --------------------------------------------------------------------------
# The cell's footprint in the same plane
# --------------------------------------------------------------------------

def test_the_footprint_of_an_ellipse_has_its_area_elongation_and_direction():
    cells = ps.draw_cells([ps.ellipse_region((9, 4.5), 30.0)], [[30, 30]])
    row = _table(cells).iloc[0]
    assert row["footprint_area_um2"] == pytest.approx(ps.shadow_area_um2(cells, 0), rel=1e-9)
    assert row["footprint_area_um2"] == pytest.approx(np.pi * 9 * 4.5, rel=0.03)
    assert row["footprint_anisotropy"] == pytest.approx(0.5, abs=0.03)
    assert _axial_deg(row["footprint_orientation"], np.radians(30.0)) < 2.0


def test_the_footprint_is_the_shadow_along_the_tissue_normal_not_along_z():
    cells = ps.draw_cells([ps.ellipse_region((8, 8), 0.0)], [[30, 30]], layer="tilted",
                          tilt_deg=40.0, spacing=(0.5, 0.5, 0.5))
    along_normal = _table(cells).iloc[0]["footprint_area_um2"]
    cells["normals"] = np.array([[1.0, 0.0, 0.0]])
    along_z = _table(cells).iloc[0]["footprint_area_um2"]
    tilt = np.radians(40.0)
    assert along_normal == pytest.approx(np.pi * 64, rel=0.10)
    # seen along z, the disc shrinks across the tilt and its 6 um thickness sweeps it
    assert along_z == pytest.approx(np.pi * 64 * np.cos(tilt) + 2 * 8 * 6 * np.sin(tilt),
                                    rel=0.10)


def test_cells_that_fill_their_territory_cover_it_and_do_not_spill():
    cells = ps.synthetic_lining("filled", width_um=150, depth_um=150, step_um=15, jitter=0.2)
    table = _table(cells)
    inner = cells["interior"]
    assert table.loc[inner, "territory_coverage"].between(0.8, 0.98).all()
    assert table.loc[inner, "footprint_spill"].max() < 0.03
    random = _table(ps.synthetic_lining("random", width_um=150, depth_um=150, step_um=15,
                                        jitter=0.2))
    assert random.loc[inner, "footprint_spill"].median() > 0.1


# --------------------------------------------------------------------------
# A bent layer: tangent planes
# --------------------------------------------------------------------------

def test_tangent_planes_keep_the_territory_areas_of_a_bent_layer():
    cells = ps.synthetic_lining("filled", width_um=240, depth_um=120, step_um=15, jitter=0.2,
                                layer="roof", tilt_deg=35.0)
    s = cells["seeds_st"][:, 0]
    away = cells["interior"] & (np.abs(s - 120.0) > 20.0)
    true = cells["territory_area_um2"][away]
    flat = _table(cells)["territory_area_um2"].values[away] / true
    bent = _table(cells, tangent_planes=True)["territory_area_um2"].values[away] / true
    assert np.median(flat) == pytest.approx(np.cos(np.radians(35.0)), abs=0.04)
    assert np.median(bent) == pytest.approx(1.0, abs=0.04)
    assert np.percentile(np.abs(bent - 1), 90) < 0.08


# --------------------------------------------------------------------------
# The map of the layer, for display
# --------------------------------------------------------------------------

def test_the_layer_map_puts_every_seed_in_its_own_territory():
    cells = ps.synthetic_lining("filled", width_um=100, depth_um=80, step_um=15, jitter=0.2)
    layer_map = tp.layer_map(cells["cell_voxels"], cells["spacing"], cells["seeds_um"],
                             cells["normals"])
    assert layer_map.owner.shape == layer_map.footprint.shape == layer_map.shadows.shape
    assert ((layer_map.owner >= 0) == layer_map.footprint).all()
    cols, rows = np.round(layer_map.pixels(cells["seeds_um"])).astype(int).T
    inner = cells["interior"]                 # seeds at the domain's edge may lie off the cells
    np.testing.assert_array_equal(layer_map.owner[rows, cols][inner], np.flatnonzero(inner))
    # the map's territories are those of the table
    table = _table(cells)
    area = np.bincount(layer_map.owner[layer_map.footprint], minlength=len(cols))
    np.testing.assert_allclose(area * layer_map.pixel_um ** 2, table["territory_area_um2"])


def test_the_plots_draw_the_map_and_one_panel_per_test():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cells = ps.synthetic_lining("filled", width_um=100, depth_um=80, step_um=15, jitter=0.2)
    table = _table(cells)
    layer_map = tp.layer_map(cells["cell_voxels"], cells["spacing"], cells["seeds_um"],
                             cells["normals"])
    figure = tp.plot_territories(layer_map, table)
    image = figure.axes[0].get_images()[0].get_array()
    assert image.shape[:2] == layer_map.footprint.shape
    window = tp.plot_territories(layer_map, table, window_um=(10.0, 5.0, 40.0, 30.0))
    assert window.axes[0].get_images()[0].get_array().shape[:2] == (60, 80)
    inner = tp.interior_cells(table)
    scores = pd.DataFrame({"test": ["footprint area", "footprint orientation", "elongation",
                                    "footprint anisotropy"], "score": [0.9, 0.8, 0.7, 0.6],
                           "null_95": [0.0] * 4, "p": [0.02] * 4})
    alignment = tp.orientation_alignment(table.loc[inner, "footprint_orientation"],
                                         table.loc[inner, "territory_orientation"], n_null=9)
    figure = tp.plot_packing(table, scores, alignment, ps.elongation(cells))
    assert len(figure.axes) == 3
    explained = pd.Series([0.5, 0.2, 0.1], index=["mode 1", "elongation", "A1 weight"])
    figure = tp.plot_explained(explained)
    assert len(figure.axes[0].patches) == 3
    plt.close("all")


# --------------------------------------------------------------------------
# Orientation: axial statistics
# --------------------------------------------------------------------------

def test_axial_differences_wrap_at_half_turns():
    a = np.radians([179.0, 1.0, 90.0, 45.0])
    b = np.radians([1.0, 179.0, 0.0, 0.0])
    np.testing.assert_allclose(np.degrees(tp.axial_difference(a, b)), [-2.0, 2.0, -90.0, 45.0],
                               atol=1e-9)


def test_cells_turned_with_their_territories_align_against_both_nulls():
    rng = np.random.default_rng(0)
    territory = rng.uniform(0, np.pi, 300)
    cell = (territory + rng.normal(0, np.radians(5), 300)) % np.pi
    result = tp.orientation_alignment(cell, territory, n_null=199, seed=1)
    assert result["alignment"] > 0.95
    assert result["rotation_p"] == pytest.approx(1 / 200)
    assert result["shuffle_p"] == pytest.approx(1 / 200)
    assert np.abs(np.degrees(result["difference"])).max() < 30


def test_unrelated_orientations_do_not_align():
    rng = np.random.default_rng(2)
    result = tp.orientation_alignment(rng.uniform(0, np.pi, 500), rng.uniform(0, np.pi, 500),
                                      n_null=199, seed=3)
    assert abs(result["alignment"]) < 0.1
    assert result["rotation_p"] > 0.05 and result["shuffle_p"] > 0.05


def test_a_shared_preferred_direction_passes_the_rotation_null_but_not_the_shuffle():
    rng = np.random.default_rng(4)
    cell = rng.normal(0, np.radians(15), 400) % np.pi          # independent of the territory,
    territory = rng.normal(0, np.radians(15), 400) % np.pi     # both near the same axis
    result = tp.orientation_alignment(cell, territory, n_null=199, seed=5)
    assert result["alignment"] > 0.5
    assert result["rotation_p"] < 0.01
    assert result["shuffle_p"] > 0.05


def test_shuffling_within_blocks_keeps_a_regional_direction():
    rng = np.random.default_rng(6)
    region = np.repeat([0, 1], 200)
    axis = np.where(region == 0, 0.0, np.pi / 2)              # two regions, two directions
    cell = (axis + rng.normal(0, np.radians(15), 400)) % np.pi
    territory = (axis + rng.normal(0, np.radians(15), 400)) % np.pi
    everywhere = tp.orientation_alignment(cell, territory, n_null=199, seed=7)
    within = tp.orientation_alignment(cell, territory, n_null=199, seed=7, blocks=region)
    assert everywhere["shuffle_p"] < 0.01                      # the regions differ
    assert within["shuffle_p"] > 0.05                          # within a region, no link


def test_round_shapes_weigh_little_in_the_alignment():
    rng = np.random.default_rng(8)
    territory = rng.uniform(0, np.pi, 400)
    round_cells = np.arange(400) % 2 == 0
    cell = np.where(round_cells, rng.uniform(0, np.pi, 400), territory)
    anisotropy = np.where(round_cells, 0.01, 0.5)
    weighted = tp.orientation_alignment(cell, territory, anisotropy, np.full(400, 0.4),
                                        n_null=19)
    plain = tp.orientation_alignment(cell, territory, n_null=19)
    assert weighted["alignment"] > 0.95
    assert plain["alignment"] < 0.6


# --------------------------------------------------------------------------
# Scores: spatial-block CV against shuffled shapes
# --------------------------------------------------------------------------

def _grid_positions(n_side=24, step=20.0):
    x, y = np.meshgrid(np.arange(n_side) * step, np.arange(n_side) * step)
    return np.column_stack([x.ravel(), y.ravel(), np.zeros(x.size)])


def test_packing_scores_find_a_planted_link_and_miss_an_absent_one():
    positions = _grid_positions()
    rng = np.random.default_rng(9)
    x = rng.uniform(0, 1, (len(positions), 1))
    tests = {"linked": (x[:, 0] + rng.normal(0, 0.05, len(x)), x),
             "unrelated": (rng.normal(size=len(x)), x)}
    scores = tp.packing_scores(tests, positions, block_um=100.0, n_permutations=19,
                               n_estimators=50).set_index("test")
    assert scores.loc["linked", "score"] > 0.8
    assert scores.loc["linked", "p"] == pytest.approx(1 / 20)
    # without a link the p-value is uniform: no single draw of it is a test; the
    # absence of skill is
    assert scores.loc["unrelated", "score"] < 0.05
    assert scores.loc["unrelated", "null_95"] < 0.05


def test_a_two_column_target_is_scored_by_its_pooled_r2():
    positions = _grid_positions()
    rng = np.random.default_rng(10)
    x = rng.uniform(-1, 1, (len(positions), 1))
    # one column the feature itself (variance 1/3), the other noise of variance 1
    target = np.column_stack([x[:, 0], rng.uniform(-np.sqrt(3), np.sqrt(3), len(x))])
    tests = {"both": (target, x), "first": (target[:, 0], x), "second": (target[:, 1], x)}
    scores = tp.packing_scores(tests, positions, block_um=100.0, n_permutations=0,
                               n_estimators=50).set_index("test")["score"]
    weights = target.var(axis=0)
    assert scores["first"] > 0.9 and scores["second"] < 0.05
    assert scores["both"] == pytest.approx(
        (scores["first"] * weights[0] + scores["second"] * weights[1]) / weights.sum(), rel=1e-9)
    assert np.isnan(tp.packing_scores({"both": (target, x)}, positions, block_um=100.0,
                                      n_permutations=0, n_estimators=50).loc[0, "p"])


def test_cells_with_a_missing_value_stay_out_of_the_score():
    positions = _grid_positions()
    rng = np.random.default_rng(11)
    x = rng.uniform(0, 1, (len(positions), 1))
    y = x[:, 0].copy()
    y[:100] = np.nan
    x[100:150] = np.nan
    scores = tp.packing_scores({"partial": (y, x)}, positions, block_um=100.0,
                               n_permutations=0, n_estimators=50)
    assert scores.loc[0, "n_cells"] == len(positions) - 150
    assert scores.loc[0, "score"] > 0.9


# --------------------------------------------------------------------------
# Intrinsic shape: cross-fitted residuals
# --------------------------------------------------------------------------

def test_cross_fitting_never_predicts_a_cell_from_a_model_that_saw_it():
    positions = _grid_positions()
    rng = np.random.default_rng(12)
    predictors = rng.normal(size=(len(positions), 3))          # every cell its own key
    values = rng.normal(size=(len(positions), 2))
    fit = tp.cross_fitted(values, predictors, positions, block_um=100.0, n_estimators=50)
    # a forest scored on the cells it learned from would explain much of this noise
    assert (fit["explained"] < 0.05).all()
    for k in range(2):
        assert np.corrcoef(fit["intrinsic"][:, k], values[:, k])[0, 1] > 0.95


def test_the_intrinsic_part_is_what_the_territory_does_not_predict():
    positions = _grid_positions()
    rng = np.random.default_rng(13)
    territory = rng.uniform(0, 1, (len(positions), 1))
    own = rng.normal(0, 0.2, len(positions))
    values = (3 * territory[:, 0] + own)[:, None]
    fit = tp.cross_fitted(values, territory, positions, block_um=100.0, n_estimators=50)
    assert fit["explained"][0] == pytest.approx(0.75 / (0.75 + 0.04), abs=0.05)
    assert np.corrcoef(fit["intrinsic"][:, 0], own)[0, 1] > 0.8
    assert np.corrcoef(fit["packed"][:, 0], 3 * territory[:, 0])[0, 1] > 0.95


def test_cells_without_a_territory_get_neither_part():
    positions = _grid_positions()
    rng = np.random.default_rng(14)
    territory = rng.uniform(0, 1, (len(positions), 1))
    territory[:20] = np.nan
    values = np.column_stack([territory[:, 0] * 2, rng.normal(size=len(positions))])
    values[np.isnan(values)] = 0.0
    fit = tp.cross_fitted(values, territory, positions, block_um=100.0, n_estimators=50)
    assert np.isnan(fit["packed"][:20]).all() and np.isnan(fit["intrinsic"][:20]).all()
    assert np.isfinite(fit["intrinsic"][20:]).all()


def test_the_packing_tests_use_only_cells_bounded_by_neighbours():
    cells = ps.synthetic_lining("filled", width_um=150, depth_um=150, step_um=15, jitter=0.25)
    table = _table(cells)
    inner = tp.interior_cells(table)
    tests = tp.packing_tests(table, ps.elongation(cells), min_anisotropy=0.1)
    assert set(tests) == {"footprint area", "footprint orientation", "elongation",
                          "footprint anisotropy"}
    for target, features in tests.values():
        target = target.reshape(len(table), -1)
        assert np.isnan(target[~inner]).all()
        assert np.isfinite(features[inner]).all()
    target, _features = tests["footprint orientation"]
    round_ = inner & ((table["footprint_anisotropy"] < 0.1)
                      | (table["territory_anisotropy"] < 0.1)).to_numpy()
    assert np.isnan(target[round_]).all()
    predictors = tp.territory_predictors(table)
    assert np.isnan(predictors[~inner]).all() and np.isfinite(predictors[inner]).all()


# --------------------------------------------------------------------------
# Synthetic tissues: packing explains all, none, or part of the shapes
# --------------------------------------------------------------------------

@pytest.fixture(scope="module")
def tissues():
    """Packing scores and alignment of three synthetic linings at the same
    seeds: cells that fill their territories, random shapes, and half of each."""
    out = {}
    for kind, shuffles in (("filled", 9), ("random", 9), ("mix", 0)):
        cells = ps.synthetic_lining(kind, width_um=300, depth_um=300, step_um=15, jitter=0.3,
                                    share_filled=0.5)
        table = _table(cells)
        tests = tp.packing_tests(table, ps.elongation(cells))
        scores = tp.packing_scores(tests, ps.positions_xyz(cells), block_um=60.0,
                                   n_permutations=shuffles, n_estimators=50).set_index("test")
        inner = tp.interior_cells(table)
        alignment = tp.orientation_alignment(
            table.loc[inner, "footprint_orientation"], table.loc[inner, "territory_orientation"],
            table.loc[inner, "footprint_anisotropy"], table.loc[inner, "territory_anisotropy"],
            n_null=199)
        out[kind] = scores, alignment
    return out


@pytest.mark.slow
def test_packing_explains_nearly_all_of_cells_that_fill_their_territories(tissues):
    scores, alignment = tissues["filled"]
    assert scores.loc["footprint area", "score"] > 0.85
    assert scores.loc["footprint orientation", "score"] > 0.8
    assert scores.loc["footprint anisotropy", "score"] > 0.8
    assert scores.loc["elongation", "score"] > 0.6
    np.testing.assert_allclose(scores["p"], 1 / 10)          # above every shuffle
    assert alignment["alignment"] > 0.9
    assert alignment["shuffle_p"] == pytest.approx(1 / 200)


@pytest.mark.slow
def test_packing_explains_none_of_random_shapes_at_the_same_positions(tissues):
    scores, alignment = tissues["random"]
    assert (scores["score"] < 0.1).all()
    assert (scores["null_95"] < 0.1).all()
    assert abs(alignment["alignment"]) < 0.15


@pytest.mark.slow
def test_packing_explains_part_of_a_mix(tissues):
    filled, mix, random = (tissues[kind][0] for kind in ("filled", "mix", "random"))
    for test in ("footprint area", "footprint orientation"):
        assert random.loc[test, "score"] + 0.15 < mix.loc[test, "score"] < \
            filled.loc[test, "score"] - 0.15
    assert 0.2 < tissues["mix"][1]["alignment"] < 0.8
