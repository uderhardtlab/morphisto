"""
tests/test_morphology_inputs.py
Inputs of notebook H (src/morphology_inputs.py): notebook G's exports found in
the workspace, the Load data panel and loader (the image's voxel size carried
into the pipeline, cells extracted in one pass), G's per-cell table joined by
label id, marker intensities per cell from channel fields as in F and G,
structure masks and the subpopulation filter.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import tifffile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import morphology_inputs as mi  # noqa: E402
from ims_writer import write_ims  # noqa: E402


def _touch(path: Path, age_s: float = 0.0) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"x")
    stamp = time.time() - age_s
    os.utime(path, (stamp, stamp))
    return path


def _ims(path: Path, volume: np.ndarray, names) -> Path:
    write_ims(path, volume, voxel_um=(2.0, 0.5, 0.5), channel_names=names,
              build_pyramid=False)
    return path


# --------------------------------------------------------------------------
# Notebook G's exports in the workspace
# --------------------------------------------------------------------------

def test_latest_segmentation_pairs_labels_table_and_image(tmp_path):
    seg = tmp_path / "G_cell_segmentation"
    _touch(seg / "old_mac-labels.tif", age_s=100)
    _touch(seg / "old_mac-features.csv", age_s=100)
    labels = _touch(seg / "img_mac-labels.tif")
    table = _touch(seg / "img_mac-features.csv")
    image = _touch(tmp_path / "img.ims")
    _touch(tmp_path / "other.ims")
    files = mi.latest_segmentation(tmp_path)
    assert files == mi.SegmentationFiles(labels, table, image)


def test_latest_segmentation_reads_legacy_names(tmp_path):
    labels = _touch(tmp_path / "G_cell_segmentation" / "img_cell_labels.tif")
    image = _touch(tmp_path / "only.ims")
    files = mi.latest_segmentation(tmp_path)
    assert files.labels == labels and files.features is None
    assert files.image == image         # the one image of the workspace


def test_latest_segmentation_without_export(tmp_path):
    assert mi.latest_segmentation(tmp_path) == mi.SegmentationFiles()
    assert mi.latest_segmentation(None) == mi.SegmentationFiles()


def test_latest_analysis_is_the_newest_h5ad(tmp_path):
    folder = tmp_path / "H_morphology_analysis"
    _touch(folder / "a.h5ad", age_s=50)
    newest = _touch(folder / "b.h5ad")
    assert mi.latest_analysis(tmp_path) == newest
    assert mi.latest_analysis(tmp_path / "missing") is None


def test_latest_analysis_of_h_and_h_v2(tmp_path):
    g = _touch(tmp_path / "H_morphology_analysis" / "morphology_analysis.h5ad", age_s=50)
    v2 = _touch(tmp_path / "H_morphology_analysis_v2" / "morphology_analysis.h5ad")
    assert mi.latest_analysis(tmp_path) == v2                  # the newest of both (J)
    assert mi.latest_analysis(tmp_path, folders=["H_morphology_analysis"]) == g
    assert mi.latest_analysis(tmp_path, folders=["H_morphology_analysis_v2"]) == v2
    os.utime(g, None)                                          # H saved again
    os.utime(v2, (time.time() - 100, time.time() - 100))
    assert mi.latest_analysis(tmp_path) == g


# --------------------------------------------------------------------------
# Voxel size
# --------------------------------------------------------------------------

def test_image_spacing_from_ims_metadata():
    meta = {"z_spacing": 2.0, "y_spacing": 0.461, "x_spacing": 0.462}
    assert mi.image_voxel_spacing(meta) == (2.0, 0.461, 0.462)
    assert mi.image_voxel_spacing({"z_spacing": 2.0}) is None
    assert mi.image_voxel_spacing(None) is None


def test_file_spacing_is_the_one_the_ims_records(tmp_path):
    path = _ims(tmp_path / "img.ims", np.zeros((1, 3, 8, 8), np.uint8), ["a"])
    np.testing.assert_allclose(mi.file_voxel_spacing(path), (2.0, 0.5, 0.5))
    assert mi.file_voxel_spacing(tmp_path / "missing.ims") is None
    assert mi.file_voxel_spacing(_touch(tmp_path / "cells.tif")) is None
    assert mi.file_voxel_spacing("") is None


def test_spacing_source_names_where_the_voxel_size_comes_from():
    image = (2.0, 0.46, 0.46)
    assert mi.spacing_source(image, image) == "from the image"
    assert "the image's is Z 2" in mi.spacing_source((1.2, 0.46, 0.46), image)
    assert mi.spacing_source((2.0, 0.46, 0.46), None).startswith("entered")
    assert "enter it" in mi.spacing_source((0.0, 0.0, 0.0), None)


def test_apply_spacing_sets_the_anisotropy():
    pipeline = SimpleNamespace()
    mi.apply_voxel_spacing(pipeline, (2.0, 0.5, 0.5))
    assert pipeline.original_voxel_spacing == (2.0, 0.5, 0.5)
    assert pipeline.original_anisotropy == pytest.approx(4.0)


def test_cell_positions_follow_the_label_order():
    from morphology_config import create_default_config
    from morphology_pipeline import MorphologyPipeline
    pipeline = MorphologyPipeline(create_default_config())
    mask = np.ones((1, 1, 1), np.uint8)
    pipeline.individual_masks = [(1, mask, (0, 1, 0, 1, 0, 1)),
                                 (2, mask, (0, 1, 0, 1, 0, 1)),
                                 (3, mask, (0, 1, 0, 1, 0, 1))]
    pipeline.original_anisotropy = 2.0
    pipeline.metadata = pd.DataFrame({
        "label_id": [3, 9, 1, 2], "centroid_x": [30.0, 90.0, 10.0, 20.0],
        "centroid_y": [3.0, 9.0, 1.0, 2.0], "centroid_z": [0.3, 0.9, 0.1, 0.2]})
    positions = pipeline._get_cell_positions()
    np.testing.assert_allclose(positions[:, 0], [10.0, 20.0, 30.0])
    np.testing.assert_allclose(positions[:, 2], [0.2, 0.4, 0.6])


# --------------------------------------------------------------------------
# Load data
# --------------------------------------------------------------------------

def _export(tmp_path):
    """A small export of notebook G: labels, table and the image."""
    labels = np.zeros((6, 40, 40), np.uint16)
    labels[1:4, 2:9, 3:12] = 4
    labels[2:6, 20:38, 25:39] = 9
    labels[0, 30:33, 0:2] = 11            # at the volume edge: the padding clips
    image = (labels * 10 + 1).astype(np.uint16)
    tifffile.imwrite(tmp_path / "img_mac-labels.tif", labels)
    pd.DataFrame({"label": [4, 9, 11], "cell_volume_um3": [1.0, 2.0, 3.0]}).to_csv(
        tmp_path / "img_mac-features.csv", index=False)
    _ims(tmp_path / "img.ims", np.stack([image, image // 2]), ["Iba1", "CD44"])
    return labels, mi.SegmentationFiles(tmp_path / "img_mac-labels.tif",
                                        tmp_path / "img_mac-features.csv",
                                        tmp_path / "img.ims")


def _pipeline():
    from morphology_config import create_default_config
    from morphology_pipeline import MorphologyPipeline
    return MorphologyPipeline(create_default_config())


def test_check_inputs_says_what_is_missing(tmp_path):
    _, files = _export(tmp_path)
    cells = [mi.Dataset(files.labels, files.features)]
    with pytest.raises(ValueError, match="No cell labels"):
        mi.check_inputs([], files.image, 0, (2, 0.5, 0.5))
    with pytest.raises(FileNotFoundError, match="Cell labels not found"):
        mi.check_inputs([mi.Dataset(tmp_path / "gone.tif")], None, 0, (2, 0.5, 0.5))
    with pytest.raises(FileNotFoundError, match="Image not found"):
        mi.check_inputs(cells, tmp_path / "gone.ims", 0, (2, 0.5, 0.5))
    with pytest.raises(ValueError, match="Voxel size unknown"):
        mi.check_inputs(cells, None, 0, (0, 0, 0))
    with pytest.raises(ValueError, match="own name"):
        mi.check_inputs([mi.Dataset(files.labels, None, "a")] * 2, None, 0, (2, 1, 1),
                        joint=True)
    inputs = mi.check_inputs(cells, files.image, 1, (2.0, 0.5, 0.5))
    assert inputs.labels == files.labels and inputs.channel == 1
    assert inputs.spacing_note == "from the image"


def test_load_panel_reads_channels_and_voxel_size_from_the_image(tmp_path):
    _, files = _export(tmp_path)
    panel = mi.LoadPanel(files)
    assert [value for _, value in panel.channel.options] == [0, 1]
    assert panel.channel.options[1][0] == "1: CD44"
    assert panel.channel.value == 0                 # a channel shown, not blank
    panel.channel.value = 1
    panel.image.value = str(files.image) + " "      # re-read: the choice stays
    assert panel.channel.value == 1
    np.testing.assert_allclose([f.value for f in panel.voxel], (2.0, 0.5, 0.5))
    assert "from the image" in panel.voxel_note.value
    panel.voxel[0].value = 1.2                      # typed: the note says so
    assert "the image's is Z 2" in panel.voxel_note.value
    inputs = panel.inputs()
    assert inputs.spacing == (1.2, 0.5, 0.5) and inputs.datasets[0].table == files.features


def test_load_panel_names_the_results_folder_and_the_files(tmp_path):
    _, files = _export(tmp_path)
    assert "H_morphology_analysis in the workspace" in str(mi.LoadPanel(files).widget.children)
    panel = mi.LoadPanel(files, results="H_morphology_analysis_v2")
    assert "H_morphology_analysis_v2 in the workspace" in str(panel.widget.children)
    assert panel.inputs().files() == {"labels": str(files.labels),
                                      "table": str(files.features),
                                      "image": str(files.image)}
    panel.table.value = ""
    panel.joint.value = True
    panel.add_dataset(str(files.labels), "", "b")
    assert panel.inputs().files() == {"Dataset_1 labels": str(files.labels),
                                      "b labels": str(files.labels),
                                      "image": str(files.image)}


def test_load_panel_remembers_the_files_of_the_last_load(tmp_path, monkeypatch):
    import morphisto_widgets as mw
    monkeypatch.setattr(mw, "_DEFAULTS_DIR", tmp_path)
    _, files = _export(tmp_path)
    panel = mi.LoadPanel(files)
    panel.channel.value = 1
    panel.remember("Z_test").save()
    # nothing in the workspace: the last load's files and channel come back
    blank = mi.LoadPanel()
    blank.remember("Z_test").fill()
    assert blank.labels.value == str(files.labels) and blank.table.value == str(files.features)
    assert blank.image.value == str(files.image) and blank.channel.value == 1
    assert "last load" in blank._source.value
    # G's newest export of other cells: nothing of the last load joins it
    other = tmp_path / "other_mac-labels.tif"
    other.write_bytes(b"x")
    newest = mi.LoadPanel(mi.SegmentationFiles(other))
    assert newest.remember("Z_test").fill() == 0
    assert newest.table.value == "" and newest.image.value == ""
    # the same labels: the blank fields are filled, the pre-filled ones kept
    same = mi.LoadPanel(mi.SegmentationFiles(files.labels))
    same.remember("Z_test").fill()
    assert same.table.value == str(files.features) and same.image.value == str(files.image)


def test_load_panel_without_an_image_asks_for_the_voxel_size(tmp_path):
    _, files = _export(tmp_path)
    panel = mi.LoadPanel(mi.SegmentationFiles(files.labels))
    assert panel.channel.options == () or len(panel.channel.options) == 0
    assert "enter it" in panel.voxel_note.value
    with pytest.raises(ValueError, match="Voxel size unknown"):
        panel.inputs()


def test_load_panel_several_datasets_start_from_the_single_one(tmp_path):
    _, files = _export(tmp_path)
    panel = mi.LoadPanel(files)
    panel.joint.value = True
    assert len(panel.dataset_rows) == 1
    assert panel.dataset_rows[0]["labels"].value == str(files.labels)
    panel.add_dataset(str(files.labels), "", "second")
    inputs = panel.inputs()
    assert inputs.joint and [d.name for d in inputs.datasets] == ["Dataset_1", "second"]


def test_load_data_fills_the_pipeline_and_reports_one_line_each(tmp_path, capsys):
    labels, files = _export(tmp_path)
    pipeline = _pipeline()
    inputs = mi.check_inputs([mi.Dataset(files.labels, files.features)], files.image, 1,
                             (2.0, 0.5, 0.5))
    loaded = mi.load_data(pipeline, inputs)
    assert [m[0] for m in pipeline.individual_masks] == [4, 9, 11]
    assert pipeline.original_voxel_spacing == (2.0, 0.5, 0.5)
    assert pipeline.original_anisotropy == pytest.approx(4.0)
    assert list(loaded.metadata["label"]) == [4, 9, 11]
    np.testing.assert_array_equal(loaded.image, (labels * 10 + 1) // 2)
    assert loaded.channel_name == "CD44"
    out = capsys.readouterr().out.splitlines()
    assert [line.split(" : ")[0].strip() for line in out] == [
        "Cells", "Cell table", "Image", "Voxel size"]
    assert "3 in 6 x 40 x 40 voxels" in out[0] and "(CD44)" in out[2]
    assert "from the image (Z 4.00x XY)" in out[3]


def test_load_data_several_datasets_prefix_the_cell_ids(tmp_path, capsys):
    _, files = _export(tmp_path)
    pipeline = _pipeline()
    inputs = mi.check_inputs([mi.Dataset(files.labels, files.features, "a"),
                              mi.Dataset(files.labels, None, "b")], None, 0,
                             (2.0, 0.5, 0.5), joint=True)
    loaded = mi.load_data(pipeline, inputs)
    ids = [m[0] for m in pipeline.individual_masks]
    assert ids == ["a_cell4", "a_cell9", "a_cell11", "b_cell4", "b_cell9", "b_cell11"]
    assert list(loaded.metadata["cell_id"]) == ["a_cell4", "a_cell9", "a_cell11"]
    assert pipeline.original_voxel_spacing == (2.0, 0.5, 0.5)
    assert "Datasets" in capsys.readouterr().out


def test_masks_are_the_padded_bounding_boxes_of_the_cells():
    labels = np.zeros((6, 40, 40), np.uint16)
    labels[1:4, 2:9, 3:12] = 4
    labels[2:6, 20:38, 25:39] = 9
    labels[3, 10, 10] = 9                  # a second piece widens the box
    pipeline = _pipeline()
    masks = pipeline.extract_individual_masks(labels)
    for label_id, mask, bbox in masks:
        coords = np.argwhere(labels == label_id)
        lo = np.maximum(coords.min(axis=0) - 5, 0)
        hi = np.minimum(coords.max(axis=0) + 6, labels.shape)
        assert bbox == (lo[0], hi[0], lo[1], hi[1], lo[2], hi[2])
        roi = labels[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] == label_id
        np.testing.assert_array_equal(mask, roi.astype(np.uint8))
    assert [m[0] for m in masks] == [4, 9]


def test_cell_steps_keep_the_order_and_never_resize_the_pool():
    from morphology_pipeline import POOL_WORKERS, map_cells, pool_workers
    assert map_cells(lambda v: v * 2, list(range(50)), "x") == list(range(0, 100, 2))
    assert map_cells(lambda v: v * 2, [1, 2], "x", n_jobs=1) == [2, 4]
    assert pool_workers(-1) == pool_workers(8) == POOL_WORKERS
    assert pool_workers(1) == 1


# --------------------------------------------------------------------------
# G's per-cell table
# --------------------------------------------------------------------------

def test_cell_table_joins_by_label_keeping_the_cell_order():
    results = pd.DataFrame({"label_id": [5, 2, 9], "cluster": [0, 1, 0]})
    table = pd.DataFrame({"label": [2, 5, 7], "cell_volume_um3": [20.0, 50.0, 70.0],
                          "cluster": [7, 7, 7]})
    merged = mi.merge_cell_table(results, table)
    assert list(merged["label_id"]) == [5, 2, 9]
    assert list(merged["cluster"]) == [0, 1, 0]          # own column kept
    np.testing.assert_allclose(merged["cell_volume_um3"], [50.0, 20.0, np.nan])


def test_cell_table_replace_updates_columns_on_a_rerun():
    results = pd.DataFrame({"label_id": [1, 2], "Iba1_mean": [0.0, 0.0]})
    table = pd.DataFrame({"label_id": [1, 2], "Iba1_mean": [3.0, 4.0]})
    merged = mi.merge_cell_table(results, table, replace=True)
    assert list(merged.columns) == ["label_id", "Iba1_mean"]
    assert list(merged["Iba1_mean"]) == [3.0, 4.0]


def test_cell_table_without_ids_joins_by_position_when_lengths_match():
    results = pd.DataFrame({"label_id": [1, 2]})
    table = pd.DataFrame({"condition": ["a", "b"]})
    assert list(mi.merge_cell_table(results, table)["condition"]) == ["a", "b"]
    assert mi.merge_cell_table(results, table.iloc[:1]).equals(results)
    assert mi.merge_cell_table(results, None).equals(results)


# --------------------------------------------------------------------------
# Intensities per cell
# --------------------------------------------------------------------------

def _cells():
    rng = np.random.default_rng(0)
    labels = np.zeros((4, 12, 12), np.uint16)
    labels[:, :5, :5] = 3
    labels[1:3, 6:, 6:] = 7
    labels[0, 6:9, :3] = 12
    image = rng.integers(0, 1000, labels.shape).astype(np.uint16)
    return labels, image


def test_measure_intensity_matches_the_per_cell_values():
    labels, image = _cells()
    table = mi.measure_intensity(labels, image, [3, 7, 12, 40], "m", threshold=500)
    assert list(table["label_id"]) == [3, 7, 12, 40]
    for lid in (3, 7, 12):
        vals = image[labels == lid].astype(float)
        row = table.set_index("label_id").loc[lid]
        assert row["m_mean"] == pytest.approx(vals.mean())
        assert row["m_sum"] == pytest.approx(vals.sum())
        assert row["m_max"] == pytest.approx(vals.max())
        assert row["m_median"] == pytest.approx(np.median(vals))
        assert row["m_std"] == pytest.approx(vals.std())
        assert row["m_vol_frac"] == pytest.approx((vals >= 500).mean())
    assert table.set_index("label_id").loc[40].isna().all()   # no voxels


def test_intensity_columns_are_the_complete_marker_sets():
    labels, image = _cells()
    measured = mi.measure_intensity(labels, image, [3, 7], "Iba1", 1.0)
    results = measured.assign(curv_mean=0.0, curv_std=0.0, cell_volume_um3=1.0)
    columns = mi.intensity_columns(results)
    assert columns == [c for c in measured.columns if c != "label_id"]
    assert mi.intensity_markers(results) == ["Iba1"]


def test_channel_threshold_methods():
    image = np.r_[np.zeros(50), np.full(200, 10.0), np.full(200, 90.0)]
    assert mi.channel_threshold(image, "manual", 7.0) == 7.0
    assert mi.channel_threshold(image, "percentile", 50) == pytest.approx(50.0)
    assert 10.0 <= mi.channel_threshold(image, "otsu", 0) < 90.0
    assert mi.channel_threshold(np.zeros(10), "otsu", 0) == 0.0
    with pytest.raises(ValueError):
        mi.channel_threshold(image, "mean", 0)


def test_intensity_entries_are_named_after_the_channels():
    names = ["Iba1", "(name not specified)", "CD 44"]
    entries = mi.intensity_entries("0, 1, 2, c0+c2", names)
    assert [name for name, _ in entries] == ["Iba1", "c1", "CD_44", "c0+c2"]


def test_measure_channels_reads_each_entry_of_the_field(tmp_path):
    labels, image = _cells()
    volume = np.stack([image, image // 2])
    path = _ims(tmp_path / "img.ims", volume, ["Iba1", "CD44"])
    table, notes = mi.measure_channels(path, "0, c0+c1", labels, [3, 7, 12],
                                       method="manual", value=1.0)
    assert {"Iba1_mean", "c0+c1_mean"} <= set(table.columns)
    expect = (image + image // 2)[labels == 7].astype(float).mean()
    assert table.set_index("label_id").loc[7, "c0+c1_mean"] == pytest.approx(expect)
    assert len(notes) == 2


def test_measure_channels_skips_an_image_of_another_shape(tmp_path):
    labels, image = _cells()
    path = _ims(tmp_path / "img.ims", image[None, :2], ["Iba1"])
    table, notes = mi.measure_channels(path, "0", labels, [3], "manual", 1.0)
    assert list(table.columns) == ["label_id"] and "shape" in notes[0]


# --------------------------------------------------------------------------
# Structure masks
# --------------------------------------------------------------------------

def test_structure_mask_from_a_binary_tif(tmp_path):
    mask = np.zeros((3, 8, 8), np.uint8)
    mask[1, 2:4, 2:4] = 255
    tifffile.imwrite(tmp_path / "vessel.tif", mask)
    loaded, note = mi.load_structure_mask(tmp_path / "vessel.tif")
    assert loaded.dtype == bool and loaded.sum() == 4 and "binary" in note


def test_structure_mask_thresholds_an_ims_channel(tmp_path):
    volume = np.zeros((2, 3, 8, 8), np.uint16)
    volume[1] = 10
    volume[1, 1, 2:4, 2:4] = 200
    path = _ims(tmp_path / "img.ims", volume, ["a", "b"])
    loaded, note = mi.load_structure_mask(path, "1", threshold=100)
    assert loaded.sum() == 4 and "100" in note
    otsu, note = mi.load_structure_mask(path, "1", threshold=0)
    assert otsu.sum() == 4 and "Otsu" in note


# --------------------------------------------------------------------------
# Subpopulations of the UMAP selector
# --------------------------------------------------------------------------

def test_subpopulation_filter_follows_the_umap_selector():
    selector = SimpleNamespace(
        subpopulations={"tips": [0, 2]},
        get_subpopulation_mask=lambda name: np.array([True, False, True]))
    source = {"widget": None}
    subpops = mi.SubpopulationFilter(lambda: source["widget"], lambda: 3)
    assert subpops.mask().tolist() == [True, True, True]      # no selector yet
    source["widget"] = selector
    subpops.refresh()
    assert [value for _, value in subpops.dropdown.options] == [None, "tips"]
    subpops.dropdown.value = "tips"
    assert subpops.mask().tolist() == [True, False, True]


# -- the files H v2 and I find by themselves (2026-12-09) ---------------------

def _file_at(path, mtime):
    import os
    path.write_bytes(b'')
    os.utime(path, (mtime, mtime))
    return path


def test_h_v2_finds_the_nuclei_g_exported_with_the_cells(tmp_path):
    from datetime import datetime
    import cell_export

    first = cell_export.export_paths(tmp_path, 's1', time=datetime(2026, 12, 1, 10, 0))
    later = cell_export.export_paths(tmp_path, 's1', time=datetime(2026, 12, 2, 9, 30))
    other = cell_export.export_paths(tmp_path, 's1', 'v2', time=datetime(2026, 12, 3, 8, 0))
    _file_at(first['cells'], 1)
    _file_at(first['nuclei'], 1)
    _file_at(later['nuclei'], 2)
    _file_at(other['cells'], 3)
    _file_at(other['nuclei'], 3)
    assert mi.nuclei_beside(first['cells']) == later['nuclei']
    assert mi.nuclei_beside(other['cells']) == other['nuclei']
    assert other['nuclei'].name == 's1_20261203_0800_v2_repaired_nuclei.tif'


def test_h_v2_still_finds_nuclei_labels_of_earlier_versions(tmp_path):
    cells = _file_at(tmp_path / 's1_mac-labels.tif', 1)
    assert mi.nuclei_beside(cells) is None
    legacy = _file_at(tmp_path / 's1_nuclei-labels.tif', 1)
    assert mi.nuclei_beside(cells) == legacy
    assert mi.nuclei_beside(tmp_path / 's1.tif') is None


def test_i_prefills_the_newest_results_of_h_or_h_v2(tmp_path):
    assert mi.latest_results(None) is None
    assert mi.latest_results(tmp_path) is None
    v1 = tmp_path / 'H_morphology_analysis'
    v2 = tmp_path / 'H_morphology_analysis_v2'
    v1.mkdir()
    v2.mkdir()
    _file_at(v1 / 'cell_morphology_results.csv', 1)
    newest = _file_at(v2 / 'cell_morphology_results_run2.csv', 2)
    _file_at(v2 / 'combined_features.csv', 3)
    assert mi.latest_results(tmp_path) == newest
