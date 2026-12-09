"""
tests/test_cell_features.py
Per-cell features exported by G_cell_segmentation (src/cell_segmentation.py):
volumes in voxels and um^3, true centroids (not bounding-box centres), nuclear
fraction joined by label id, and a TIFF dtype that never wraps label ids.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import tifffile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cell_segmentation import extract_cell_features, label_tiff_dtype  # noqa: E402

SPACING = (1.2, 0.5, 0.5)


def _volumes():
    """Cell 1: L-shape (bbox centre != centroid) with a nucleus. Cell 2: no nucleus."""
    cells = np.zeros((4, 10, 10), np.int32)
    cells[0:2, 0:2, 0:6] = 1  # bar along X
    cells[0:2, 2:6, 0:2] = 1  # bar along Y
    cells[2:4, 6:9, 6:9] = 2
    nuclei = np.zeros_like(cells)
    nuclei[0:2, 0:2, 0:2] = 1
    return cells, nuclei


def test_volumes_in_voxels_and_um3():
    cells, nuclei = _volumes()
    table = extract_cell_features(cells, nuclei, SPACING).set_index("label")
    assert table.loc[1, "cell_voxels"] == 40
    assert table.loc[2, "cell_voxels"] == 18
    assert table.loc[1, "cell_volume_um3"] == pytest.approx(40 * 1.2 * 0.5 * 0.5)
    assert table.loc[1, "nuclear_voxels"] == 8
    assert table.loc[1, "nuclear_volume_um3"] == pytest.approx(8 * 0.3)


def test_centroid_is_centre_of_mass_not_bbox_centre():
    cells, nuclei = _volumes()
    row = extract_cell_features(cells, nuclei, SPACING).set_index("label").loc[1]
    coords = np.argwhere(cells == 1).mean(axis=0)
    assert row[["centroid_z", "centroid_y", "centroid_x"]].tolist() == pytest.approx(coords)
    assert row["centroid_x"] != pytest.approx(2.5)  # bbox centre of X [0, 6)


def test_bbox_extent_and_nc_ratio():
    cells, nuclei = _volumes()
    row = extract_cell_features(cells, nuclei, SPACING).set_index("label").loc[1]
    assert (row["cell_bbox_z"], row["cell_bbox_y"], row["cell_bbox_x"]) == (2, 6, 6)
    assert row["cell_extent"] == pytest.approx(40 / 72)
    assert row["nc_ratio"] == pytest.approx(8 / 40)


def test_cell_without_nucleus_has_nan_nuclear_columns():
    cells, nuclei = _volumes()
    row = extract_cell_features(cells, nuclei, SPACING).set_index("label").loc[2]
    assert np.isnan(row["nuclear_voxels"])
    assert np.isnan(row["nc_ratio"])


def test_empty_labels_give_empty_table_with_columns():
    empty = np.zeros((3, 4, 4), np.int32)
    table = extract_cell_features(empty, empty, SPACING)
    assert len(table) == 0
    assert {"label", "cell_voxels", "cell_volume_um3", "nc_ratio"} <= set(table.columns)


@pytest.mark.parametrize("top, expected", [(0, np.uint16), (65535, np.uint16),
                                            (65536, np.uint32), (200_000, np.uint32)])
def test_label_tiff_dtype(top, expected):
    labels = np.zeros((2, 3, 3), np.int32)
    labels[0, 0, 0] = top
    assert label_tiff_dtype(labels) == np.dtype(expected)


def test_ids_above_uint16_survive_a_tiff_round_trip(tmp_path):
    labels = np.zeros((2, 3, 3), np.int32)
    labels[1, 2, 2] = 70_000
    path = tmp_path / "labels.tif"
    tifffile.imwrite(path, labels.astype(label_tiff_dtype(labels)))
    assert int(tifffile.imread(path).max()) == 70_000
