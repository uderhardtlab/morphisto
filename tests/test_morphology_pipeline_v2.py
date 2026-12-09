"""
tests/test_morphology_pipeline_v2.py
Notebook H v2 (src/morphology_pipeline_v2.py): the shape embedding holds
shape only -- pose and tissue context stay out -- and weighs every group by
its main axis, the autoencoder sees each
cell in its own axes and embeds it the same whichever way it was turned, a
trained autoencoder can be frozen and applied to other datasets, and every
feature row belongs to its cell.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from morphology_config import create_default_config  # noqa: E402
from morphology_pipeline_v2 import SHAPE_GROUPS, MorphologyPipeline  # noqa: E402
import morphology_continuum as mc  # noqa: E402
import shape_descriptors as sd  # noqa: E402

SPACING = (1.0, 0.5, 0.5)


def _cell(semi=(4.0, 6.0, 9.0), knob=True, spacing=SPACING, half=11.0):
    axes = [np.arange(-np.ceil(half / s), np.ceil(half / s) + 1) * s for s in spacing]
    z, y, x = np.meshgrid(*axes, indexing="ij")
    inside = (z / semi[0]) ** 2 + (y / semi[1]) ** 2 + (x / semi[2]) ** 2 <= 1
    if knob:
        inside |= z ** 2 + (y - 3.0) ** 2 + (x - 6.0) ** 2 <= 2.5 ** 2
    return inside.astype(np.uint8)


def _pipeline(masks, spacing=SPACING):
    pipeline = MorphologyPipeline(create_default_config())
    pipeline.individual_masks = [(i + 1, m, (0, m.shape[0], 0, m.shape[1], 0, m.shape[2]))
                                 for i, m in enumerate(masks)]
    pipeline.original_voxel_spacing = spacing
    pipeline.original_anisotropy = spacing[0] / spacing[2]
    return pipeline


def _random_groups(pipeline, n, rng):
    pipeline.spectral_features = rng.normal(size=(n, 12))
    pipeline.form_features = rng.normal(size=(n, 4))
    pipeline.pose_features = rng.normal(size=(n, 3))
    pipeline.polarity_features = rng.normal(size=(n, 2))
    pipeline.orientation_features = rng.normal(size=(n, 8))


# --------------------------------------------------------------------------
# Shape embedding: shape groups only
# --------------------------------------------------------------------------

def test_shape_embedding_leaves_pose_and_tissue_context_out():
    rng = np.random.default_rng(0)
    pipeline = _pipeline([])
    _random_groups(pipeline, 50, rng)
    flags = dict(use_spectral=True, use_autoencoder=False, use_form=True)
    before = pipeline.combine_features_balanced(4, **flags).copy()

    pipeline.pose_features = rng.normal(size=(50, 3))
    pipeline.polarity_features = rng.normal(size=(50, 2))
    pipeline.orientation_features = rng.normal(size=(50, 8))
    np.testing.assert_array_equal(pipeline.combine_features_balanced(4, **flags), before)

    pipeline.form_features = rng.normal(size=(50, 4))
    assert not np.allclose(pipeline.combine_features_balanced(4, **flags), before)


def test_a_view_of_some_groups_leaves_the_embedding_alone():
    rng = np.random.default_rng(6)
    pipeline = _pipeline([])
    _random_groups(pipeline, 40, rng)
    pipeline.autoencoder_embeddings = rng.normal(size=(40, 16))
    embedding = pipeline.combine_features_balanced(
        4, use_spectral=True, use_autoencoder=True, use_form=True).copy()
    explicit = pipeline.balanced_features(4, use_spectral=True, use_autoencoder=False,
                                          use_form=True)
    assert explicit.shape == (40, 8)
    np.testing.assert_array_equal(pipeline.combined_features, embedding)
    np.testing.assert_allclose(np.abs(explicit), np.abs(embedding[:, [0, 1, 2, 3, 8, 9, 10, 11]]))


def test_cell_volumes_are_in_cubic_micrometres():
    cube = np.zeros((5, 5, 5), np.uint8)
    cube[1:4, 1:4, 1:4] = 1                              # 27 voxels
    pipeline = _pipeline([cube], spacing=(2.0, 0.5, 0.5))
    np.testing.assert_allclose(pipeline.cell_volumes_um3(), [27 * 2.0 * 0.5 * 0.5])


def test_shape_embedding_fills_cells_whose_features_failed():
    rng = np.random.default_rng(1)
    pipeline = _pipeline([])
    _random_groups(pipeline, 30, rng)
    pipeline.form_features[3] = np.nan
    combined = pipeline.combine_features_balanced(
        4, use_spectral=True, use_autoencoder=False, use_form=True)
    assert combined.shape[0] == 30 and np.isfinite(combined).all()


# --------------------------------------------------------------------------
# Shape embedding: every group scaled by its main axis (multiple factor analysis)
# --------------------------------------------------------------------------

def _orthonormal(n, k, rng):
    """*k* centred, orthonormal columns over *n* cells."""
    x = rng.normal(size=(n, k))
    return np.linalg.qr(x - x.mean(axis=0))[0]


def test_each_group_enters_scaled_by_its_main_axis_keeping_its_minor_spread():
    # Two columns correlated 24/25: the standardised group's principal axes
    # hold 49/25 and 1/25 of its variance, SDs 7:1.  Two uncorrelated
    # columns: 1:1.  Each group's main axis enters with unit variance
    u, v, w, z = _orthonormal(100, 4, np.random.default_rng(30)).T
    pipeline = _pipeline([])
    pipeline.spectral_features = np.column_stack([w, z])
    pipeline.spharm_features = np.column_stack([u, 0.96 * u + 0.28 * v])
    embedding = pipeline.combine_features_balanced(2, use_spectral=True, use_autoencoder=False,
                                                   use_spharm=True)
    np.testing.assert_allclose(embedding.std(axis=0, ddof=1), [1.0, 1.0, 1.0, 1 / 7])


def test_components_of_almost_no_spread_do_not_become_shape_modes():
    # SPHARM-like: five columns of one factor and a trace of noise.  Its four
    # minor components weigh nothing, so ten modes hold the ten real
    # dimensions (five spectral, four form, the factor) and all the variance
    rng = np.random.default_rng(31)
    pipeline = _pipeline([])
    pipeline.spectral_features = rng.normal(size=(200, 6))
    pipeline.form_features = rng.normal(size=(200, 4))
    pipeline.spharm_features = rng.normal(size=(200, 1)) + 1e-3 * rng.normal(size=(200, 5))
    pipeline.combine_features_balanced(5, use_spectral=True, use_autoencoder=False,
                                       use_form=True, use_spharm=True)
    pipeline.apply_pca(10)
    assert pipeline.pca_model.explained_variance_ratio_.sum() > 0.999


def test_modes_of_features_side_by_side_still_standardise_every_column():
    # combine_features puts raw features of mixed units side by side: a column
    # in thousands must not make the first mode on its own
    rng = np.random.default_rng(32)
    pipeline = _pipeline([])
    pipeline.spectral_features = rng.normal(size=(200, 2)) * [1000.0, 1.0]
    pipeline.combine_features(use_spectral=True, use_autoencoder=False)
    pipeline.apply_pca(2)
    assert pipeline.pca_model.explained_variance_ratio_[0] < 0.75


def test_a_group_without_spread_adds_nothing_to_the_embedding():
    # Every cell's form failed: the group is its fill value alone, with no
    # main axis to scale it by
    pipeline = _pipeline([])
    _random_groups(pipeline, 30, np.random.default_rng(35))
    pipeline.form_features[:] = np.nan
    embedding = pipeline.combine_features_balanced(4, use_spectral=True, use_autoencoder=False,
                                                   use_form=True)
    np.testing.assert_array_equal(embedding[:, 4:], 0.0)
    assert np.isfinite(pipeline.apply_pca(4)).all()


# --------------------------------------------------------------------------
# Shape features: one row per cell, in the cells' order
# --------------------------------------------------------------------------

def test_shape_features_have_a_row_for_every_cell_even_one_that_fails():
    dot = np.zeros((5, 5, 5), np.uint8)
    dot[2, 2, 2] = 1                                   # no surface to speak of
    masks = [_cell(), dot, _cell(semi=(5.0, 5.0, 5.0), knob=False)]
    pipeline = _pipeline(masks)
    pipeline.preprocess_masks(target_spacing=0.5, smooth_sigma=0.0, n_jobs=1)
    pipeline.extract_meshes(n_jobs=1)

    form = pipeline.compute_form_features(n_jobs=1)
    pose = pipeline.compute_pose_features(n_jobs=1)
    curvature = pipeline.compute_curvature_features(n_jobs=1)
    spharm = pipeline.compute_spharm_features(degree=4, n_jobs=1)
    zernike = pipeline.compute_zernike_features(order=4)

    assert form.shape == (3, len(sd.FORM_FEATURES))
    assert pose.shape == (3, len(sd.POSE_FEATURES))
    assert curvature.shape == (3, len(sd.CURVATURE_FEATURES))
    assert spharm.shape == (3, 4) and pipeline.spharm_residual.shape == (3,)
    assert zernike.shape == (3, len(sd.zernike_pairs(4)))
    for features in (form, curvature, spharm, zernike):
        assert np.isnan(features[1]).all()             # the dot: failed, not zeros
        assert np.isfinite(features[[0, 2]]).all()
    # Rows follow the cells: the ball is rounder than the knobbed ellipsoid
    sphericity = list(sd.FORM_FEATURES).index("sphericity")
    assert form[2, sphericity] > form[0, sphericity]


def test_spatial_gradients_stay_finite_around_a_cell_whose_features_failed():
    rng = np.random.default_rng(7)
    n = 30
    pipeline = _pipeline([_cell()] * n)
    pipeline.metadata = pd.DataFrame({"label_id": np.arange(1, n + 1),
                                      "centroid_z": rng.random(n) * 5,
                                      "centroid_y": rng.random(n) * 200,
                                      "centroid_x": rng.random(n) * 200})
    pipeline.spectral_features = rng.random((n, 5))
    pipeline.spectral_features[7] = np.nan
    gradients = pipeline.compute_spatial_gradients(k_neighbors=6)
    assert np.isfinite(gradients["gradient_magnitude"]).all()


def _domed_layer(n_side=4, spacing=(0.5, 0.5, 0.5), radius=4.0, gap=12.0):
    """Hemispheres on their bases in one layer (apex towards higher z), each
    with a nucleus low in the cell."""
    size = [int(round((2 * radius + 4) / spacing[0])),
            int(round(n_side * gap / spacing[1])), int(round(n_side * gap / spacing[2]))]
    labels = np.zeros(size, np.uint16)
    nuclei = np.zeros(size, np.uint16)
    z, y, x = np.meshgrid(*[np.arange(n) * s for n, s in zip(size, spacing)], indexing="ij")
    base = 2.0
    k = 0
    for i in range(n_side):
        for j in range(n_side):
            k += 1
            cy, cx = gap * (i + 0.5), gap * (j + 0.5)
            r2 = (z - base) ** 2 + (y - cy) ** 2 + (x - cx) ** 2
            labels[(r2 <= radius ** 2) & (z >= base)] = k
            nuclei[(z - base - 1.0) ** 2 + (y - cy) ** 2 + (x - cx) ** 2 <= 1.0] = k
    return labels, nuclei


def test_cell_polarity_reads_each_cell_along_the_tissue_normal():
    labels, nuclei = _domed_layer()
    pipeline = MorphologyPipeline(create_default_config())
    pipeline.labels = labels
    pipeline.original_voxel_spacing = (0.5, 0.5, 0.5)
    pipeline.original_anisotropy = 1.0
    pipeline.extract_individual_masks()
    polarity = pipeline.compute_cell_polarity(nuclei, toward="+z", radius_um=40.0)
    named = pd.DataFrame(polarity, columns=sd.POLARITY_FEATURES)
    assert polarity.shape == (16, len(sd.POLARITY_FEATURES))
    assert (named["pol_volume_balance"] < 0.7).all()           # domes: bottom-heavy
    assert (named["pol_taper"] < 0.8).all()                    # narrowing upwards
    assert (named["pol_nucleus_height"] < 0.4).all()           # nuclei low in the cell
    # The layer is flat: every cell's "up" is the image z axis
    np.testing.assert_allclose(np.abs(pipeline.tissue_normals[:, 0]), 1.0, atol=1e-3)
    flipped = pipeline.compute_cell_polarity(nuclei, toward="-z", radius_um=40.0)
    assert (flipped[:, list(sd.POLARITY_FEATURES).index("pol_volume_balance")] > 1.4).all()
    without = pipeline.compute_cell_polarity(None, toward="+z", radius_um=40.0)
    assert np.isnan(without[:, list(sd.POLARITY_FEATURES).index("pol_nucleus_height")]).all()
    table = pipeline.shape_feature_table()
    assert {"pol_taper", "pol_nucleus_height"} <= set(table.columns)


def test_tissue_coordinates_place_every_cell_below_the_surface_of_its_layer():
    labels, nuclei = _domed_layer()
    pipeline = MorphologyPipeline(create_default_config())
    pipeline.labels = labels
    pipeline.original_voxel_spacing = (0.5, 0.5, 0.5)
    pipeline.original_anisotropy = 1.0
    pipeline.extract_individual_masks()
    pipeline.compute_cell_polarity(nuclei, toward="+z", radius_um=40.0)
    # Domes of radius 4 on one base: centroids 1.5 um above it, tops 4 um --
    # within a voxel (0.5 um): surfaces lie on voxel faces
    np.testing.assert_allclose(pipeline.cell_centroids_um[:, 0], 2.0 + 1.5, atol=0.5)
    coords = pipeline.compute_tissue_coordinates(density_radius_um=15.0)
    assert list(coords["label_id"]) == pipeline.get_label_ids()
    np.testing.assert_allclose(coords["layer_depth_um"], 2.5, atol=0.5)
    np.testing.assert_allclose(coords["nn_distance_um"], 12.0, atol=0.1)


def _polarised(labels, nuclei=None):
    """A pipeline on *labels* (0.5 um voxels) with the polarity computed."""
    pipeline = MorphologyPipeline(create_default_config())
    pipeline.labels = labels
    pipeline.original_voxel_spacing = (0.5, 0.5, 0.5)
    pipeline.original_anisotropy = 1.0
    pipeline.extract_individual_masks()
    pipeline.compute_cell_polarity(nuclei, toward="+z", radius_um=40.0)
    return pipeline


def test_tissue_coordinates_also_place_every_cell_in_the_image():
    labels, nuclei = _domed_layer()
    pipeline = _polarised(labels, nuclei)
    coords = pipeline.compute_tissue_coordinates(density_radius_um=15.0)
    np.testing.assert_allclose(coords[["z_um", "y_um", "x_um"]].values,
                               pipeline.cell_centroids_um)
    np.testing.assert_allclose(coords["layer_tilt_deg"], 0.0, atol=0.1)  # a flat layer
    # Domes on a base 2 um above the first plane: 2 um of empty image below
    # every cell (within a voxel at the far sides)
    np.testing.assert_allclose(coords["edge_gap_um"], 2.0, atol=0.5)
    # Hemispheres of radius 4 (equivalent spheres of 4 / 2^(1/3) um), 12 um apart
    np.testing.assert_allclose(coords["gap_to_neighbour_um"], 12.0 - 2 * 4.0 / 2 ** (1 / 3),
                               atol=0.3)


def test_edge_gap_marks_the_cells_cut_by_the_edge_of_the_image():
    labels, nuclei = _domed_layer()
    pipeline = _polarised(labels[:, 8:], nuclei[:, 8:])      # 4 um off y: row 0 is cut
    coords = pipeline.compute_tissue_coordinates(density_radius_um=15.0)
    cut = pipeline.cell_centroids_um[:, 1] < 6.0
    assert cut.sum() == 4
    np.testing.assert_allclose(coords.loc[cut, "edge_gap_um"], 0.0)
    assert (coords.loc[~cut, "edge_gap_um"] >= 1.5).all()


def test_edge_gap_is_read_in_the_volume_of_each_dataset(tmp_path):
    import tifffile

    labels, _nuclei = _domed_layer()
    tifffile.imwrite(tmp_path / "whole.tif", labels)
    tifffile.imwrite(tmp_path / "cut.tif", np.ascontiguousarray(labels[:, 8:]))
    pipeline = MorphologyPipeline(create_default_config())
    pipeline.load_multi_dataset_masks(
        [{"mask_path": str(tmp_path / "whole.tif"), "dataset_label": "whole"},
         {"mask_path": str(tmp_path / "cut.tif"), "dataset_label": "cut"}])
    pipeline.original_voxel_spacing = (0.5, 0.5, 0.5)
    pipeline.original_anisotropy = 1.0
    pipeline.compute_cell_polarity(None, toward="+z", radius_um=40.0)
    coords = pipeline.compute_tissue_coordinates(density_radius_um=15.0)
    in_cut = np.array([str(i).startswith("cut_") for i in coords["label_id"]])
    assert (coords.loc[~in_cut, "edge_gap_um"] >= 1.5).all()
    assert (coords.loc[in_cut, "edge_gap_um"] == 0.0).sum() == 4


def test_cell_grids_show_the_chosen_cells_in_their_own_axes():
    labels, _nuclei = _domed_layer(n_side=2)
    pipeline = MorphologyPipeline(create_default_config())
    pipeline.labels = labels
    pipeline.original_voxel_spacing = (0.5, 0.5, 0.5)
    pipeline.original_anisotropy = 1.0
    pipeline.extract_individual_masks()
    grids = pipeline.cell_grids([0, 3], size=24)
    assert grids.shape == (2, 24, 24, 24)
    mask = pipeline.individual_masks[3][1]
    np.testing.assert_allclose(grids[1], sd.canonical_grid(mask, (0.5, 0.5, 0.5), 24))


def test_preprocessing_resamples_the_cells_by_their_shape_not_in_terraces():
    cells = [_cell(spacing=(2.0, 0.5, 0.5)), _cell(knob=False, spacing=(2.0, 0.5, 0.5))]
    pipeline = _pipeline(cells, spacing=(2.0, 0.5, 0.5))
    pipeline.preprocess_masks(target_spacing=1.0, smooth_sigma=0.5, n_jobs=1)
    for raw, (_label, cubic, *_rest) in zip(cells, pipeline.individual_masks):
        np.testing.assert_array_equal(cubic, sd.isotropic_shape(raw, (2.0, 0.5, 0.5), 1.0, 0.5))


def test_cell_positions_are_in_micrometres():
    pipeline = _pipeline([_cell()], spacing=(2.0, 0.5, 0.5))
    pipeline.metadata = pd.DataFrame({"label": [1], "centroid_z": [3.0],
                                      "centroid_y": [10.0], "centroid_x": [20.0],
                                      "label_id": [1]})
    np.testing.assert_allclose(pipeline.cell_positions_um(), [[10.0, 5.0, 6.0]])


# --------------------------------------------------------------------------
# Processes: thickness spectrum and skeleton, a shape group of their own
# --------------------------------------------------------------------------

def test_process_features_are_read_on_the_masks_as_extracted():
    # Thin parts need the native pixel: the features come from the masks as
    # extracted, resampled finely by their shape -- not from the 1 um cubes
    # of preprocessing --, one row per cell, NaN for a cell too small to read
    spacing = (2.0, 0.5, 0.5)
    dot = np.zeros((5, 5, 5), np.uint8)
    dot[2, 2, 2] = 1
    cells = [_cell(spacing=spacing), dot, _cell(semi=(5.0, 5.0, 5.0), knob=False, spacing=spacing)]
    pipeline = _pipeline(cells, spacing=spacing)
    pipeline.preprocess_masks(target_spacing=1.0, smooth_sigma=0.5, n_jobs=1)
    rows = pipeline.compute_process_features(n_jobs=1)
    assert rows.shape == (3, len(sd.PROCESS_FEATURES))
    assert np.isnan(rows[1]).all()
    for k in (0, 2):
        np.testing.assert_array_equal(rows[k], sd.process_features(cells[k], spacing))
    np.testing.assert_array_equal(pipeline.compute_process_features(n_jobs=-1), rows)
    assert pipeline.feature_settings["process_step_um"] == sd.fine_step(spacing)
    assert pipeline.feature_settings["process_min_reach_um"] == 1.0


def test_the_process_group_enters_the_shape_embedding():
    rng = np.random.default_rng(8)
    pipeline = _pipeline([])
    _random_groups(pipeline, 40, rng)
    pipeline.process_features = rng.normal(size=(40, len(sd.PROCESS_FEATURES)))
    flags = dict(use_spectral=True, use_autoencoder=False, use_process=True)
    assert ("use_process", "process_features", "Process") in SHAPE_GROUPS
    assert [name for name, _values in pipeline.shape_groups(**flags)] == ["Spectral", "Process"]
    before = pipeline.combine_features_balanced(4, **flags).copy()
    assert before.shape == (40, 8)
    pipeline.process_features = rng.normal(size=(40, len(sd.PROCESS_FEATURES)))
    assert not np.allclose(pipeline.combine_features_balanced(4, **flags), before)


def test_the_named_features_include_the_processes():
    rng = np.random.default_rng(9)
    pipeline = _pipeline([_cell(), _cell(knob=False)])
    pipeline.process_features = rng.normal(size=(2, len(sd.PROCESS_FEATURES)))
    table = pipeline.shape_feature_table()
    np.testing.assert_array_equal(table[list(sd.PROCESS_FEATURES)].values,
                                  pipeline.process_features)


def test_saved_analysis_keeps_the_process_features(tmp_path):
    pytest.importorskip("anndata")
    rng = np.random.default_rng(10)
    pipeline = _pipeline([_cell(), _cell(knob=False)])
    pipeline.process_features = rng.normal(size=(2, len(sd.PROCESS_FEATURES)))
    pipeline.combined_features = rng.normal(size=(2, 5))
    pipeline.save_anndata(str(tmp_path / "g.h5ad"))
    loaded = _pipeline([_cell(), _cell(knob=False)])
    loaded.load_anndata(str(tmp_path / "g.h5ad"))
    np.testing.assert_allclose(loaded.process_features, pipeline.process_features)


# --------------------------------------------------------------------------
# Autoencoder: cells in their own axes, embedding free of the axis signs
# --------------------------------------------------------------------------

def test_aligned_autoencoder_input_is_the_same_for_a_turned_cell():
    cell = _cell(spacing=(1.0, 0.5, 0.5))
    turned = np.ascontiguousarray(np.rot90(cell, 1, axes=(1, 2)))   # exact quarter turn
    pipeline = _pipeline([cell, turned])
    plain = pipeline.prepare_masks_for_autoencoder(target_size=24, n_jobs=1, align=False)
    assert np.abs(plain[0] - plain[1]).max() > 0.5                  # the turn shows
    grids = pipeline.prepare_masks_for_autoencoder(target_size=24, n_jobs=1, align=True)
    gap = min(np.abs(g - grids[0]).max() for g in sd.axis_flips(grids[1]))
    assert gap < 1e-4


def _trained(masks_grids, tmp_size=16, epochs=1, val_fraction=0.0):
    pipeline = _pipeline([])
    pipeline.autoencoder_masks = np.asarray(masks_grids, np.float32)
    pipeline.train_autoencoder(latent_dim=4, epochs=epochs, batch_size=2,
                               learning_rate=1e-3, use_gpu=False,
                               val_fraction=val_fraction)
    return pipeline


def test_embedding_is_the_same_for_the_half_turns_of_a_grid():
    rng = np.random.default_rng(2)
    grid = (rng.random((16, 16, 16)) > 0.7).astype(np.float32)
    pipeline = _trained([grid, np.flip(grid, (0, 1)), np.flip(grid, (1, 2))])
    emb = pipeline.autoencoder_embeddings
    np.testing.assert_allclose(emb[1], emb[0], atol=1e-5)
    np.testing.assert_allclose(emb[2], emb[0], atol=1e-5)


def test_autoencoder_reports_the_loss_of_held_out_cells():
    rng = np.random.default_rng(3)
    grids = (rng.random((8, 16, 16, 16)) > 0.7).astype(np.float32)
    pipeline = _trained(grids, epochs=2, val_fraction=0.25)
    losses = pipeline.autoencoder_losses
    assert len(losses["train"]) == 2 and len(losses["val"]) == 2
    assert np.isfinite(losses["val"]).all()
    assert len(pipeline.autoencoder_val_cells) == 2


def test_frozen_autoencoder_embeds_new_cells_like_the_trained_one(tmp_path):
    rng = np.random.default_rng(4)
    grids = (rng.random((4, 16, 16, 16)) > 0.7).astype(np.float32)
    trained = _trained(grids)
    path = tmp_path / "autoencoder.pt"
    trained.save_autoencoder(path)

    frozen = _pipeline([])
    frozen.load_autoencoder(path)
    assert frozen.autoencoder_config["latent_dim"] == 4
    assert frozen.autoencoder_config["input_size"] == 16
    frozen.autoencoder_masks = grids
    np.testing.assert_allclose(frozen.encode_autoencoder(use_gpu=False),
                               trained.autoencoder_embeddings, atol=1e-6)


def test_saved_analysis_keeps_form_pose_and_the_spharm_misfit(tmp_path):
    pytest.importorskip("anndata")
    rng = np.random.default_rng(5)
    pipeline = _pipeline([_cell(), _cell(knob=False)])
    pipeline.form_features = rng.normal(size=(2, 4))
    pipeline.pose_features = rng.normal(size=(2, 3))
    pipeline.spharm_residual = rng.random(2)
    pipeline.cell_polarity = rng.normal(size=(2, len(sd.POLARITY_FEATURES)))
    pipeline.tissue_normals = rng.normal(size=(2, 3))
    pipeline.combined_features = rng.normal(size=(2, 5))
    pipeline.save_anndata(str(tmp_path / "g.h5ad"))

    loaded = _pipeline([_cell(), _cell(knob=False)])
    loaded.load_anndata(str(tmp_path / "g.h5ad"))
    np.testing.assert_allclose(loaded.form_features, pipeline.form_features)
    np.testing.assert_allclose(loaded.pose_features, pipeline.pose_features)
    np.testing.assert_allclose(loaded.spharm_residual, pipeline.spharm_residual)
    np.testing.assert_allclose(loaded.cell_polarity, pipeline.cell_polarity)
    np.testing.assert_allclose(loaded.tissue_normals, pipeline.tissue_normals)


# --------------------------------------------------------------------------
# Shape space: the embedding and its archetypes, frozen for other datasets
# --------------------------------------------------------------------------

def _embedded(rng, n=60, autoencoder=True):
    """A pipeline whose cells were embedded: spectral and form groups (one
    cell's spectrum failed), optionally a small trained autoencoder; 3 PCs
    per group, 5 shape modes."""
    pipeline = _pipeline([])
    _random_groups(pipeline, n, rng)
    pipeline.spectral_features[3] = np.nan
    if autoencoder:
        pipeline.autoencoder_masks = (rng.random((n, 16, 16, 16)) > 0.7).astype(np.float32)
        pipeline.train_autoencoder(latent_dim=4, epochs=1, batch_size=8, learning_rate=1e-3,
                                   use_gpu=False, val_fraction=0.0)
    pipeline.combine_features_balanced(3, use_spectral=True, use_form=True,
                                       use_autoencoder=autoencoder)
    pipeline.apply_pca(5)
    return pipeline


def _reference(pipeline):
    fit = mc.fit_archetypes(pipeline.pca_features[:, :2], 3)
    return mc.archetype_reference(pipeline.pca_features, fit["archetypes"], share=0.1)


def test_a_saved_shape_space_puts_the_reference_cells_back_in_place(tmp_path):
    pipeline = _embedded(np.random.default_rng(20))
    reference = _reference(pipeline)
    path = pipeline.save_shape_space(tmp_path / "shape_space.pt", reference, source="NA13")
    space = MorphologyPipeline.load_shape_space(path)
    assert space["source"] == "NA13" and space["n_cells"] == 60
    coords = pipeline.embed_in_shape_space(space, use_gpu=False)
    np.testing.assert_allclose(coords, pipeline.pca_features, atol=1e-9)
    for key in ("archetypes", "thresholds"):
        np.testing.assert_allclose(space["archetypes"][key], reference[key])
    pd.testing.assert_frame_equal(mc.cell_archetypes(coords, space["archetypes"]),
                                  mc.cell_archetypes(pipeline.pca_features, reference),
                                  check_exact=False, atol=1e-9)


def test_a_second_dataset_lands_in_the_reference_coordinates_not_in_its_own(tmp_path):
    # Some of the reference cells in another order -- the cell whose spectrum
    # failed first --, with an autoencoder of their own: the frozen transforms
    # (the reference's fill values among them) and the space's network give
    # every cell its reference coordinates, where a fit of their own would
    # move them, and the dataset keeps its own embeddings
    rng = np.random.default_rng(21)
    reference = _embedded(rng)
    space = MorphologyPipeline.load_shape_space(reference.save_shape_space(tmp_path / "space.pt"))
    assert space["archetypes"] is None
    order = np.r_[3, rng.permutation(np.delete(np.arange(60), 3))[:24]]
    second = _pipeline([])
    second.spectral_features = reference.spectral_features[order]
    second.form_features = reference.form_features[order]
    second.autoencoder_masks = reference.autoencoder_masks[order]
    second.autoencoder_embeddings = rng.normal(size=(25, 4))
    own = second.autoencoder_embeddings.copy()
    coords = second.embed_in_shape_space(space, use_gpu=False)
    np.testing.assert_allclose(coords, reference.pca_features[order], atol=1e-5)
    np.testing.assert_array_equal(second.autoencoder_embeddings, own)


def test_cells_measured_otherwise_than_the_reference_are_refused(tmp_path):
    rng = np.random.default_rng(22)
    reference = _embedded(rng)
    space = MorphologyPipeline.load_shape_space(reference.save_shape_space(tmp_path / "space.pt"))
    other = _pipeline([])
    other.spectral_features = reference.spectral_features
    other.autoencoder_masks = reference.autoencoder_masks
    with pytest.raises(ValueError, match="Form"):
        other.embed_in_shape_space(space, use_gpu=False)          # a group not computed
    other.form_features = rng.normal(size=(60, 5))
    with pytest.raises(ValueError, match="Form"):
        other.embed_in_shape_space(space, use_gpu=False)          # 5 columns, the reference 4
    other.form_features = reference.form_features
    other.autoencoder_masks = reference.autoencoder_masks[:, ::2, ::2, ::2]
    with pytest.raises(ValueError, match="16"):
        other.embed_in_shape_space(space, use_gpu=False)          # grids of another size
    other.autoencoder_masks = reference.autoencoder_masks
    other.autoencoder_aligned = False
    with pytest.raises(ValueError, match="aligned"):
        other.embed_in_shape_space(space, use_gpu=False)          # cells as they lie


def test_measurement_settings_that_differ_from_the_reference_are_reported(tmp_path, capsys):
    rng = np.random.default_rng(23)
    reference = _embedded(rng, autoencoder=False)
    space = MorphologyPipeline.load_shape_space(reference.save_shape_space(tmp_path / "space.pt"))
    same, other = _pipeline([]), _pipeline([], spacing=(2.0, 0.5, 0.5))
    for pipeline in (same, other):
        pipeline.spectral_features = reference.spectral_features
        pipeline.form_features = reference.form_features
    capsys.readouterr()
    same.embed_in_shape_space(space)
    assert "differ" not in capsys.readouterr().out
    other.embed_in_shape_space(space)
    out = capsys.readouterr().out
    assert "differ" in out and "image_spacing_um" in out


def test_the_shape_space_records_how_the_cells_were_measured(tmp_path):
    masks = [_cell(), _cell(knob=False), _cell(semi=(5.0, 5.0, 5.0), knob=False),
             _cell(semi=(3.0, 5.0, 8.0))]
    pipeline = _pipeline(masks)
    pipeline.preprocess_masks(target_spacing=0.5, smooth_sigma=0.5, n_jobs=1)
    pipeline.extract_meshes(n_jobs=1)
    pipeline.compute_spectral_features(n_eigenvalues=5, normalization="areaindex", n_jobs=1)
    pipeline.compute_curvature_features(n_jobs=1, scale_um=1.5)
    pipeline.combine_features_balanced(2, use_spectral=True, use_autoencoder=False,
                                       use_curvature=True)
    pipeline.apply_pca(2)
    settings = MorphologyPipeline.load_shape_space(
        pipeline.save_shape_space(tmp_path / "space.pt"))["settings"]
    assert settings["image_spacing_um"] == list(SPACING)
    assert settings["target_spacing_um"] == 0.5 and settings["smooth_sigma"] == 0.5
    assert settings["spectral_normalization"] == "areaindex"
    assert settings["curvature_scale_um"] == 1.5


def test_a_shape_space_needs_the_embedding_made_here(tmp_path):
    pipeline = _pipeline([])
    _random_groups(pipeline, 20, np.random.default_rng(24))
    with pytest.raises(ValueError, match="embedding"):
        pipeline.save_shape_space(tmp_path / "space.pt")          # nothing embedded yet
    pipeline.combine_features_balanced(3, use_spectral=True, use_form=True, use_autoencoder=False)
    pipeline.combine_features(use_spectral=True, use_autoencoder=False)
    pipeline.apply_pca(3)                                         # fitted on other features
    with pytest.raises(ValueError, match="embedding"):
        pipeline.save_shape_space(tmp_path / "space.pt")


def test_a_shape_space_with_autoencoder_features_needs_the_network(tmp_path):
    rng = np.random.default_rng(25)
    pipeline = _pipeline([])
    _random_groups(pipeline, 30, rng)
    pipeline.autoencoder_embeddings = rng.normal(size=(30, 4))    # e.g. resumed, no network
    pipeline.combine_features_balanced(3, use_spectral=True, use_autoencoder=True)
    pipeline.apply_pca(3)
    with pytest.raises(ValueError, match="autoencoder"):
        pipeline.save_shape_space(tmp_path / "space.pt")


def test_a_shape_space_with_the_process_group_puts_the_cells_back_in_place(tmp_path):
    rng = np.random.default_rng(26)
    pipeline = _pipeline([])
    _random_groups(pipeline, 40, rng)
    pipeline.process_features = rng.normal(size=(40, len(sd.PROCESS_FEATURES)))
    pipeline.combine_features_balanced(3, use_spectral=True, use_autoencoder=False,
                                       use_process=True)
    pipeline.apply_pca(4)
    space = MorphologyPipeline.load_shape_space(pipeline.save_shape_space(tmp_path / "space.pt"))
    np.testing.assert_allclose(pipeline.embed_in_shape_space(space, use_gpu=False),
                               pipeline.pca_features, atol=1e-9)


def _as_saved(value):
    """*value* as save_shape_space writes it: arrays as tensors."""
    if isinstance(value, np.ndarray):
        return torch.from_numpy(np.ascontiguousarray(value))
    if isinstance(value, dict):
        return {key: _as_saved(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_as_saved(item) for item in value]
    return value


def test_a_shape_space_saved_before_group_weighting_gives_the_modes_it_gave(tmp_path):
    # A version-1 file as save_shape_space wrote it before the groups were
    # scaled by their main axis: every group standardised and reduced, the
    # group scores standardised column by column, then the modes
    pipeline = _pipeline([])
    _random_groups(pipeline, 60, np.random.default_rng(33))
    pipeline.spectral_features[3] = np.nan
    groups, blocks = [], []
    for name, raw in (("Spectral", pipeline.spectral_features),
                      ("Form", pipeline.form_features)):
        fill = np.nanmedian(raw, axis=0)
        raw = np.where(np.isfinite(raw), raw, fill)
        scaler = StandardScaler().fit(raw)
        pca = PCA(3).fit(scaler.transform(raw))
        blocks.append(pca.transform(scaler.transform(raw)))
        groups.append({"name": name, "fill": fill, "mean": scaler.mean_,
                       "scale": scaler.scale_, "pca_mean": pca.mean_,
                       "components": pca.components_})
    scores = np.concatenate(blocks, axis=1)
    columns = StandardScaler().fit(scores)
    modes = PCA(4).fit(columns.transform(scores))
    path = tmp_path / "space_v1.pt"
    torch.save({**_as_saved({"version": 1, "groups": groups,
                             "modes": {"mean": columns.mean_, "scale": columns.scale_,
                                       "pca_mean": modes.mean_,
                                       "components": modes.components_,
                                       "explained": modes.explained_variance_ratio_},
                             "archetypes": None,
                             "settings": {"image_spacing_um": list(SPACING)},
                             "n_cells": 60, "source": "before"}),
                "autoencoder": None}, path)
    space = MorphologyPipeline.load_shape_space(path)
    np.testing.assert_allclose(pipeline.embed_in_shape_space(space, use_gpu=False),
                               modes.transform(columns.transform(scores)), atol=1e-9)


def test_a_shape_space_of_another_version_is_refused(tmp_path):
    pipeline = _embedded(np.random.default_rng(34), autoencoder=False)
    path = pipeline.save_shape_space(tmp_path / "space.pt")
    saved = torch.load(path, weights_only=True)
    saved["version"] = 99
    torch.save(saved, path)
    with pytest.raises(ValueError, match="version"):
        MorphologyPipeline.load_shape_space(path)
