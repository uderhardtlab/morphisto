"""population_table: notebook I's table -- one row per nucleus with its
class, measures, F's classifier columns and H's results -- and the
catalogue that groups its columns for the axis choosers."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

_root = Path(__file__).resolve().parent.parent
for _p in (str(_root / "src"), str(_root)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import object_measures as om  # noqa: E402
import population_table as pt  # noqa: E402

SPACING = (2.0, 0.5, 0.5)
CHANNELS = ["Iba1", "Hoechst"]


def _labels():
    """Nuclei 1 and 3 with cells, 2 without."""
    nuclei = np.zeros((5, 30, 40), np.uint16)
    nuclei[2, 5:9, 5:9] = 1
    nuclei[2, 5:9, 20:24] = 2
    nuclei[2, 20:24, 5:9] = 3
    cells = np.zeros(nuclei.shape, np.uint16)
    cells[1:4, 3:12, 3:12] = 1
    cells[1:4, 18:27, 3:12] = 3
    return nuclei, cells


def _measures():
    nuclei, cells = _labels()
    rng = np.random.default_rng(0)
    channels = {c: rng.integers(0, 200, nuclei.shape).astype(np.uint8) for c in CHANNELS}
    return om.measure_objects(nuclei, cells, nuclei > 0, channels, SPACING, workers=2)


def _classification():
    return pd.DataFrame({
        "label_id": [1, 2], "split_from": [0, 0], "source": ["model", "F review"],
        "class": ["positive", "negative"], "probability": [0.9, 0.1],
        "centroid_z": [2.0, 2.0], "centroid_y": [6.5, 6.5], "centroid_x": [6.5, 21.5],
        "nuc_mean": [10.0, 5.0], "ratio": [1.2, 0.8], "surface_row": [1, 2]})


def _g():
    return pd.DataFrame({"label_id": [1, 3, 99], "cluster": [0, 1, 2],
                         "UMAP1": [0.1, 0.2, 0.3]})


def _dots():
    return pd.DataFrame({"label_id": [1, 3, 77], "LYVE1_dots_n": [2, 0, 5],
                         "LYVE1_dots_cavity_frac": [0.5, np.nan, 1.0]})


def _table(g=None, dots=None):
    return pt.build_table(_measures(), _classification(), "S1", CHANNELS, g_table=g,
                          dots_table=dots)


def test_one_row_per_nucleus_with_class_and_measures():
    data = _table().data
    assert list(data.index) == [1, 2, 3] and data.index.name == "label_id"
    assert list(data["class"]) == ["positive", "negative", "unclassified"]
    assert (data["sample"] == "S1").all()
    assert list(data["has_cell"]) == [True, False, True]
    assert data.loc[1, "surface_row"] == 1 and data.loc[1, "source"] == "model"
    assert np.isnan(data.loc[2, "Iba1_cyto_mean"]) and data.loc[1, "Iba1_cyto_mean"] > 0


def test_catalogue_groups_every_column():
    table = _table(_g(), _dots())
    catalogue = table.catalogue
    assert catalogue["column"].is_unique
    assert set(catalogue["column"]) == set(table.data.columns)
    assert set(catalogue["group"]) == set(pt.GROUPS)
    assert table.columns("Intensity", channel="Iba1", compartment="cyto") == [
        om.intensity_column("Iba1", "cyto", m) for m in om.INTENSITY_MEASURES]
    nucleus, cell = table.columns("Nucleus shape"), table.columns("Cell shape")
    assert {"nuc_volume_um3", "nuc_sphericity"} <= set(nucleus)
    assert not any(c.startswith("cell_") for c in nucleus)
    assert {"cell_sphericity", "nc_ratio", "G_cluster"} <= set(cell)     # with H's
    assert "nuc_z_um" in table.columns("Position")
    assert {"nuc_mean", "ratio"} <= set(table.columns("F classifier"))
    assert not any(c.startswith("centroid_") for c in table.data.columns)
    assert {"class", "probability", "surface_row", "has_cell"} <= set(table.columns("Identity"))
    assert "class" not in table.numeric() and "Iba1_nuc_p90" in table.numeric()


def test_g_columns_joined_with_prefix():
    data = _table(_g()).data
    assert data.loc[1, "G_cluster"] == 0 and data.loc[3, "G_UMAP1"] == 0.2
    assert np.isnan(data.loc[2, "G_cluster"])
    plain = _table()
    assert not any(c.startswith("G_") for c in plain.data)
    assert "cell_sphericity" in plain.columns("Cell shape")             # I's own, no H


def test_g_table_of_another_sample_is_reported():
    table = _table(_g())
    assert any("1 H rows match no cell" in note for note in table.notes)


def test_read_g_table(tmp_path):
    assert pt.read_g_table(None) is None and pt.read_g_table(tmp_path / "none.csv") is None
    path = tmp_path / "cell_morphology_results.csv"
    _g().to_csv(path, index=False)
    assert list(pt.read_g_table(path)["label_id"]) == [1, 3, 99]


def test_check_cells():
    nuclei, cells = _labels()
    assert pt.check_cells(cells, nuclei) == ([], [])
    cells[cells == 3] = 0
    cells[1:4, 25:29, 30:36] = 3                             # off its nucleus
    cells[0, 0:2, 0:2] = 7                                   # no nucleus 7
    assert pt.check_cells(cells, nuclei) == ([7], [3])


def test_export_writes_table_gates_and_summary(tmp_path):
    import datetime
    import json

    import pytest

    import gating as g

    table = _table()
    tree = g.GatingTree(table.data)
    tree.add("Iba1 high", g.ROOT, g.RangeGate(g.Axis("Iba1_nuc_mean"), 50.0, 1e9))
    tree.add("with cell", "Iba1 high", g.PickedGate([1, 3]))
    files = pt.export(table, tree, tmp_path, "S1", datetime.datetime(2026, 10, 29, 14, 5))
    assert files["table"].name == "S1_20261029_1405_cytometry.csv"
    assert files["gates"].name == "S1_20261029_1405_gates.json"
    assert files["summary"].name == "S1_20261029_1405_populations.csv"
    data = pd.read_csv(files["table"], index_col="label_id")
    assert list(data["pop_Iba1_high"]) == list(tree.members("Iba1 high"))
    assert list(data["pop_with_cell"]) == list(tree.members("with cell"))
    summary = pd.read_csv(files["summary"]).set_index("population")
    row = summary.loc["with cell"]
    assert row["parent"] == "Iba1 high" and row["count"] == tree.count("with cell")
    assert row["pct_parent"] == pytest.approx(tree.percent_of_parent("with cell"))
    assert row["pct_all"] == pytest.approx(100 * tree.count("with cell") / 3)
    members = tree.members("Iba1 high")
    assert summary.loc["Iba1 high", "median_Iba1_nuc_mean"] == pytest.approx(
        table.data.loc[members, "Iba1_nuc_mean"].median())
    assert summary.loc[g.ROOT, "count"] == 3
    assert json.loads(files["gates"].read_text())["populations"][0]["name"] == "Iba1 high"


def test_class_and_cell_can_be_gated():
    table = _table()
    assert {"positive", "has_cell"} <= set(table.numeric())
    assert "positive" in table.columns("Identity")
    assert list(table.data["positive"]) == [True, False, False]


def test_g_rows_are_checked_against_cells():
    g_rows = pd.concat([_g(), pd.DataFrame({"label_id": [2], "cluster": [5], "UMAP1": [0.9]})])
    table = _table(g_rows)
    assert any("2 H rows match no cell" in note for note in table.notes)   # 99 and 2
    assert np.isnan(table.data.loc[2, "G_cluster"]) and table.data.loc[3, "G_cluster"] == 1


def test_export_keeps_plus_and_minus_apart(tmp_path):
    import gating as g

    table = _table()
    tree = g.GatingTree(table.data)
    tree.add_quadrant(g.ROOT, g.Axis("Iba1_nuc_mean"), g.Axis("Hoechst_nuc_mean"), (50.0, 50.0))
    tree.add("CD44-high", g.ROOT, g.PickedGate([1]))
    data = pd.read_csv(pt.export(table, tree, tmp_path, "S1")["table"], index_col="label_id")
    assert {c for c in data.columns if c.startswith("pop_")} == {
        "pop_Iba1_nuc_mean_neg_Hoechst_nuc_mean_neg", "pop_Iba1_nuc_mean_pos_Hoechst_nuc_mean_neg",
        "pop_Iba1_nuc_mean_neg_Hoechst_nuc_mean_pos", "pop_Iba1_nuc_mean_pos_Hoechst_nuc_mean_pos",
        "pop_CD44_high"}


def test_dots_table_joined_on_the_cell():
    table = _table(dots=_dots())
    data = table.data
    assert data.loc[1, "LYVE1_dots_n"] == 2 and data.loc[3, "LYVE1_dots_n"] == 0
    assert np.isnan(data.loc[2, "LYVE1_dots_n"])                 # nucleus 2 has no cell
    assert set(table.columns("Dots")) == {"LYVE1_dots_n", "LYVE1_dots_cavity_frac"}
    assert any("1 dot rows match no cell" in note for note in table.notes)


def test_read_dots_table(tmp_path):
    assert pt.read_dots_table(None) is None
    assert pt.read_dots_table(tmp_path / "none.csv") is None
    path = tmp_path / "S1_cell_dots.csv"
    _dots().to_csv(path, index=False)
    assert len(pt.read_dots_table(path)) == 3
    pd.DataFrame({"a": [1]}).to_csv(path, index=False)
    with pytest.raises(ValueError, match="label_id"):
        pt.read_dots_table(path)
