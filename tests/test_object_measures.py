"""object_measures: the nucleus mask, nuclei repaired from it, the three
compartments (nucleus, cytoplasm, cell) and what notebook I measures in
them -- intensities of every channel and the shape -- per nucleus id."""
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

_root = Path(__file__).resolve().parent.parent
for _p in (str(_root / "src"), str(_root)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import object_measures as om  # noqa: E402

SPACING = (2.0, 0.5, 0.5)


def _measure(nuclei, cells, mask, channels, spacing=SPACING):
    return om.measure_objects(nuclei, cells, mask, channels, spacing, workers=4)


# -- the nucleus mask and the repaired nuclei ---------------------------------

def test_nucleus_mask_is_threshold_or_labels():
    threshold = np.zeros((3, 4, 4), np.uint8)
    threshold[0, 0, 0] = 1
    nuclei = np.zeros((3, 4, 4), np.uint16)
    nuclei[1, 1, 1] = 3
    mask = om.nucleus_mask(threshold, nuclei)
    assert mask.dtype == bool and mask[0, 0, 0] and mask[1, 1, 1] and mask.sum() == 2


def test_repair_fills_a_dropped_plane():
    nuclei = np.zeros((7, 20, 20), np.uint16)
    nuclei[2, 5:10, 5:10] = 4
    nuclei[4, 5:10, 5:10] = 4
    mask = np.zeros(nuclei.shape, bool)
    mask[2:5, 5:10, 5:10] = True
    out = om.repair_nuclei(nuclei, mask, SPACING)
    assert out.dtype == nuclei.dtype
    assert (out[3, 5:10, 5:10] == 4).all()


def test_repair_fills_a_hole_and_reaches_1um_in_plane():
    nuclei = np.zeros((3, 30, 30), np.uint16)
    nuclei[1, 10:20, 10:20] = 7
    nuclei[1, 15, 15] = 0                                   # a hole
    mask = np.zeros(nuclei.shape, bool)
    mask[1, 10:20, 10:23] = True                            # 0.5, 1.0, 1.5 um beyond
    out = om.repair_nuclei(nuclei, mask, SPACING)
    assert out[1, 15, 15] == 7
    assert (out[1, 10:20, 20:22] == 7).all()                # within 1 um
    assert (out[1, 10:20, 22] == 0).all()                   # 1.5 um: no nucleus


def test_repair_gives_voxels_to_the_nearest_nucleus():
    nuclei = np.zeros((3, 30, 30), np.uint16)
    nuclei[1, 10:20, 5:10] = 1
    nuclei[1, 10:20, 13:18] = 2
    mask = np.zeros(nuclei.shape, bool)
    mask[1, 10:20, 5:18] = True
    out = om.repair_nuclei(nuclei, mask, SPACING)
    assert (out[1, 10:20, 10] == 1).all() and (out[1, 10:20, 12] == 2).all()


def test_repair_never_grows_into_another_plane_at_top_or_bottom():
    nuclei = np.zeros((5, 20, 20), np.uint16)
    nuclei[2, 5:10, 5:10] = 4
    mask = np.zeros(nuclei.shape, bool)
    mask[1:4, 5:10, 5:10] = True
    out = om.repair_nuclei(nuclei, mask, SPACING)
    assert not out[1].any() and not out[3].any() and (out[2, 5:10, 5:10] == 4).all()


# -- compartments --------------------------------------------------------------

def _cell_with_two_nuclei():
    """Cell 5 holds most of nucleus 5 (its row 10 lies outside the cell
    mask), nucleus 9 and a mask voxel of no nucleus."""
    nuclei = np.zeros((5, 30, 30), np.uint16)
    nuclei[2, 10:14, 10:14] = 5
    nuclei[2, 16:18, 16:18] = 9
    threshold = np.zeros(nuclei.shape, bool)
    threshold[2, 19, 12] = True
    cells = np.zeros(nuclei.shape, np.uint16)
    cells[1:4, 11:20, 8:20] = 5
    mask = om.nucleus_mask(threshold, nuclei)
    return om.repair_nuclei(nuclei, mask, SPACING), cells, mask


def test_cytoplasm_excludes_every_nucleus_and_cell_holds_its_whole_nucleus():
    nuclei, cells, mask = _cell_with_two_nuclei()
    table = _measure(nuclei, cells, mask, {"ones": np.ones(nuclei.shape, np.uint8)})
    row = table.loc[5]
    assert row["ones_nuc_sum"] == 16
    assert row["ones_cyto_sum"] == 324 - 12 - 4 - 1          # minus every mask voxel
    assert row["ones_cell_sum"] == 16 + 307                  # its whole nucleus
    assert bool(row["has_cell"]) and not bool(table.loc[9, "has_cell"])


def test_nucleus_without_a_cell_has_empty_cell_columns():
    nuclei, cells, mask = _cell_with_two_nuclei()
    table = _measure(nuclei, cells, mask, {"ones": np.ones(nuclei.shape, np.uint8)})
    row = table.loc[9]
    empty = [c for c in table.columns
             if c.startswith("cell_") or "_cyto_" in c or "_cell_" in c or c == "nc_ratio"]
    assert empty and row[empty].isna().all()
    assert row["ones_nuc_sum"] == 4 and row["nuc_volume_um3"] == pytest.approx(4 * 0.5)


def test_every_channel_compartment_and_measure_is_a_column():
    nuclei, cells, mask = _cell_with_two_nuclei()
    channels = {"a": np.ones(nuclei.shape, np.uint8), "b": np.ones(nuclei.shape, np.uint8)}
    table = _measure(nuclei, cells, mask, channels)
    expected = {om.intensity_column(ch, comp, m) for ch in channels
                for comp in om.COMPARTMENTS for m in om.INTENSITY_MEASURES}
    assert expected <= set(table.columns) and len(om.INTENSITY_MEASURES) == 15
    for part in ("nuc", "cell"):
        assert {f"{part}_{m}" for m in om.SHAPE_MEASURES} <= set(table.columns)
        assert {f"{part}_{a}_um" for a in "zyx"} <= set(table.columns)
    assert table.index.name == "label_id" and sorted(table.index) == [5, 9]
    assert table.loc[5, "nc_ratio"] == pytest.approx(16 / 323)


# -- intensity measures ---------------------------------------------------------

def test_intensity_measures_on_known_values():
    nuclei = np.zeros((3, 10, 10), np.uint16)
    nuclei[1, 2:6, 2:7] = 3
    channel = np.zeros(nuclei.shape, np.float32)
    values = np.arange(1, 21, dtype=np.float64) ** 2
    channel[nuclei == 3] = values
    table = _measure(nuclei, np.zeros_like(nuclei), nuclei > 0, {"c": channel})
    row = table.loc[3]
    p10, p25, p75, p90, p99 = np.percentile(values, [10, 25, 75, 90, 99])
    expected = {"mean": values.mean(), "median": np.median(values), "max": values.max(),
                "sum": values.sum(), "std": values.std(), "cv": values.std() / values.mean(),
                "p10": p10, "p25": p25, "p75": p75, "p90": p90, "p99": p99,
                "skew": stats.skew(values), "kurtosis": stats.kurtosis(values)}
    for measure, value in expected.items():
        assert row[f"c_nuc_{measure}"] == pytest.approx(value, rel=1e-5), measure


def test_polarity_of_a_one_sided_signal():
    nuclei = np.zeros((3, 12, 16), np.uint16)
    nuclei[1, 4:8, 4:12] = 1
    one_sided = np.zeros(nuclei.shape, np.float32)
    one_sided[1, 4:8, 8:12] = 1.0                            # the +x half
    table = _measure(nuclei, np.zeros_like(nuclei), nuclei > 0,
                     {"half": one_sided, "flat": np.ones(nuclei.shape, np.float32),
                      "none": np.zeros(nuclei.shape, np.float32)})
    row = table.loc[1]
    assert row["half_nuc_polarity_um"] == pytest.approx(1.0)   # 2 voxels x 0.5 um
    radius = (3 * 32 * 0.5 / (4 * np.pi)) ** (1 / 3)
    assert row["half_nuc_polarity_rel"] == pytest.approx(1.0 / radius)
    assert row["flat_nuc_polarity_um"] == pytest.approx(0.0, abs=1e-9)
    assert np.isnan(row["none_nuc_polarity_um"])               # no signal


# -- shape ----------------------------------------------------------------------

def _ellipsoid(semi_um, spacing, shape):
    grids = np.indices(shape).astype(float)
    centre = [(n - 1) / 2 for n in shape]
    inside = sum(((g - c) * s / a) ** 2 for g, c, s, a in zip(grids, centre, spacing, semi_um))
    return (inside <= 1).astype(np.uint16)


def test_shape_of_a_sphere_and_an_ellipsoid():
    iso = (0.5, 0.5, 0.5)
    sphere = _ellipsoid((6, 6, 6), iso, (30, 30, 30))
    row = _measure(sphere, np.zeros_like(sphere), sphere > 0, {}, iso).loc[1]
    assert row["nuc_volume_um3"] == pytest.approx(4 / 3 * np.pi * 216, rel=0.03)
    assert 0.9 <= row["nuc_sphericity"] <= 1.05
    assert row["nuc_solidity"] > 0.95
    assert row["nuc_axis1_um"] == pytest.approx(row["nuc_axis3_um"], rel=0.05)
    ellipsoid = _ellipsoid((2, 4, 8), iso, (12, 20, 36))
    row = _measure(ellipsoid, np.zeros_like(ellipsoid), ellipsoid > 0, {}, iso).loc[1]
    assert row["nuc_elongation"] == pytest.approx(2.0, rel=0.1)
    assert row["nuc_flatness"] == pytest.approx(2.0, rel=0.1)
    assert row["nuc_axis1_um"] > row["nuc_axis2_um"] > row["nuc_axis3_um"]


def test_a_one_plane_object_has_a_finite_third_axis():
    nuclei = np.zeros((3, 12, 12), np.uint16)
    nuclei[1, 3:9, 3:9] = 2
    row = _measure(nuclei, np.zeros_like(nuclei), nuclei > 0, {}).loc[2]
    assert 0 < row["nuc_axis3_um"] < np.inf and np.isfinite(row["nuc_flatness"])


# -- channel names ----------------------------------------------------------------

def test_channel_keys():
    names = ["Iba1", "b3 Tub", "(name not specified)", "(name not specified)", ""]
    assert om.channel_keys(names) == ["Iba1", "b3_Tub", "c2", "c3", "c4"]


# -- saved measures ---------------------------------------------------------------

MASK = {"channels": "5", "method": "otsu", "levels": {"c5": 12.5}}


def _saved(tmp_path):
    import pandas as pd  # noqa: F401

    nuclei, cells, mask = _cell_with_two_nuclei()
    table = _measure(nuclei, cells, mask, {"ones": np.ones(nuclei.shape, np.uint8)})
    ims = tmp_path / "x.ims"
    ims.write_bytes(b"abc")
    record = om.measures_record(nuclei, cells, ims, SPACING, MASK)
    path = tmp_path / "x_measures.csv"
    om.save_measures(table, path, record)
    return table, path, record, (nuclei, cells, ims)


def test_saved_measures_are_reused_when_the_record_matches(tmp_path):
    import pandas as pd

    table, path, record, _ = _saved(tmp_path)
    assert path.is_file() and path.with_suffix(".json").is_file()
    loaded, changes = om.load_measures(path, record)
    assert changes == []
    pd.testing.assert_frame_equal(loaded, table)


def test_saved_measures_say_what_changed(tmp_path):
    _, path, record, (nuclei, cells, ims) = _saved(tmp_path)
    other_mask = dict(MASK, levels={"c5": 20.0})
    loaded, changes = om.load_measures(
        path, om.measures_record(nuclei, cells, ims, SPACING, other_mask))
    assert loaded is None and any("mask" in line for line in changes)
    ims.write_bytes(b"abcdef")                                   # rewritten
    loaded, changes = om.load_measures(
        path, om.measures_record(nuclei, cells, ims, SPACING, MASK))
    assert loaded is None and any("ims_stamp" in line for line in changes)
    edited = nuclei.copy()
    edited[0, 0, 0] = 3
    _, changes = om.load_measures(
        path, om.measures_record(edited, cells, ims, SPACING, MASK))
    assert any(line.startswith("nuclei") for line in changes)
    assert om.load_measures(tmp_path / "none.csv", record) == (None, [])


def test_hoechst_channel():
    names = ["Iba1", "b3Tub", "Vsig4", "LYVE1", "CD44", "Hoechst"]
    assert om.hoechst_channel(names) == 5
    assert om.hoechst_channel(["dapi stain", "Iba1"]) == 0
    assert om.hoechst_channel(["Iba1", "HOECHST 33342"]) == 1
    assert om.hoechst_channel(["Iba1"]) is None
