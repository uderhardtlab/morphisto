"""NucleusRecord: notebook G's nuclei, their classes (F's table) and every
edit made in G -- re-classify, delete, split, add, undo -- with the seeds
derived from them exactly as Load data does, and the export."""
import sys
from pathlib import Path

_root = Path(__file__).resolve().parent.parent
for _p in (str(_root / "src"), str(_root)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np  # noqa: E402
import numpy.testing as npt  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

import nucleus_record as nr  # noqa: E402

SPACING = (2.0, 0.5, 0.5)
SHAPE = (10, 40, 60)


def _labels():
    """1 positive, 2 negative, 3 a positive dumbbell, 4 without a row,
    7 positive; the table also names 9, which has no voxels."""
    labels = np.zeros(SHAPE, np.int32)
    labels[3:7, 5:11, 5:11] = 1
    labels[3:7, 20:26, 5:11] = 2
    labels[3:7, 5:11, 25:31] = 3
    labels[3:7, 5:11, 35:41] = 3
    labels[4:6, 7:9, 31:35] = 3
    labels[3:7, 25:31, 40:46] = 4
    labels[3:7, 30:36, 15:21] = 7
    return labels


def _table():
    rows = [(1, "positive", 0.9), (2, "negative", 0.2), (3, "positive", 0.8),
            (7, "positive", 1.0), (9, "negative", 0.0)]
    return pd.DataFrame({
        "label_id": [r[0] for r in rows], "split_from": 0,
        "source": "prediction", "class": [r[1] for r in rows],
        "probability": [r[2] for r in rows], "centroid_z": 4.5,
        "centroid_y": 8.0, "centroid_x": 8.0, "nuc_mean": 10.0})


@pytest.fixture
def record():
    return nr.NucleusRecord(_labels(), _table(), SPACING)


def _row(rec, label_id):
    rows = rec.table[rec.table["label_id"] == label_id]
    assert len(rows) == 1
    return rows.iloc[0]


DUMBBELL_ENDS = np.array([[4.5, 7.5, 27.5], [4.5, 7.5, 37.5]])


class TestEdits:
    def test_set_class_marks_the_review(self, record):
        record.set_class([2], "positive")
        assert record.class_of(2) == "positive"
        row = _row(record, 2)
        assert row["source"] == nr.REVIEW_SOURCE and row["probability"] == 1.0
        last = record.log.iloc[-1]
        assert last["action"] == "set_class" and list(last["ids"]) == [2]
        assert list(last["before"]) == ["negative"]
        assert list(last["after"]) == ["positive"]
        record.set_class([1], "negative")
        assert _row(record, 1)["probability"] == 0.0

    def test_set_class_gives_an_unclassified_nucleus_a_row(self, record):
        assert record.class_of(4) is None
        record.set_class([4], "negative")
        row = _row(record, 4)
        assert row["class"] == "negative" and row["split_from"] == 0
        centre = np.argwhere(_labels() == 4).mean(axis=0)
        npt.assert_allclose(row[["centroid_z", "centroid_y", "centroid_x"]].to_numpy(
            float), centre)

    def test_set_class_refuses_what_is_no_nucleus(self, record):
        with pytest.raises(ValueError):
            record.set_class([9], "positive")              # a row, no voxels
        with pytest.raises(ValueError):
            record.set_class([1], "maybe")

    def test_delete_drops_voxels_and_row(self, record):
        record.delete([1])
        assert not (record.labels == 1).any()
        assert 1 not in record.table["label_id"].to_list()
        assert record.class_of(1) is None and record.box(1) is None
        assert 1 not in record.ids()

    def test_split_pieces_get_new_ids_rows_and_placed_centres(self, record):
        new_ids, region = record.split(3, DUMBBELL_ENDS, ["positive", "negative"])
        assert new_ids == [10, 11]                       # above the table's 9
        assert np.array_equal(np.isin(record.labels, new_ids), _labels() == 3)
        assert not (record.labels == 3).any()
        assert 3 not in record.table["label_id"].to_list()
        for new_id, centre, cls in zip(new_ids, DUMBBELL_ENDS,
                                       ["positive", "negative"]):
            row = _row(record, new_id)
            assert row["split_from"] == 3 and row["class"] == cls
            assert row["source"] == nr.REVIEW_SOURCE
            npt.assert_allclose(row[["centroid_z", "centroid_y", "centroid_x"]]
                                .to_numpy(float), centre)
            npt.assert_allclose(record.centre(new_id), centre)
        assert record.labels[4, 7, 27] == 10 and record.labels[4, 7, 37] == 11
        assert all(s.start <= 3 and s.stop >= 7 for s in region[:1])

    def test_split_of_a_piece_keeps_the_first_original(self, record):
        (first, _), _ = record.split(3, DUMBBELL_ENDS, ["positive", "positive"])
        centres = np.array([[4.5, 6.0, 27.5], [4.5, 9.5, 27.5]])
        pieces, _ = record.split(first, centres, ["positive", "negative"], "nearest")
        assert [int(_row(record, p)["split_from"]) for p in pieces] == [3, 3]

    def test_ids_are_never_reused_after_undo(self, record):
        first, _ = record.split(3, DUMBBELL_ENDS, ["positive", "positive"])
        record.undo()
        again, _ = record.split(3, DUMBBELL_ENDS, ["positive", "positive"])
        assert min(again) > max(first)

    def test_undo_restores_labels_table_and_log_in_order(self, record):
        start_labels, start_table = record.labels.copy(), record.table.copy()
        record.set_class([2], "positive")
        record.split(3, DUMBBELL_ENDS, ["positive", "negative"])
        record.delete([1])
        assert len(record.log) == 3 and record.can_undo
        for remaining in (2, 1, 0):
            assert record.undo() is not None
            assert len(record.log) == remaining
        npt.assert_array_equal(record.labels, start_labels)
        pd.testing.assert_frame_equal(
            record.table.sort_values("label_id").reset_index(drop=True),
            start_table.sort_values("label_id").reset_index(drop=True),
            check_dtype=False)
        assert not record.can_undo and record.undo() is None
        assert record.box(3) is not None and record.class_of(2) == "negative"

    def test_edits_replace_arrays_never_write_in_place(self, record):
        before, table = record.labels, record.table
        record.delete([1])
        assert (before == 1).any() and record.labels is not before
        assert record.table is not table and 1 in table["label_id"].to_list()

    def test_edits_are_numbered_and_never_renumbered(self, record):
        assert record.last_edit is None
        record.set_class([2], "positive")
        first = record.last_edit
        record.delete([1])
        second = record.last_edit
        assert second > first and record.has_edit(first) and record.has_edit(second)
        record.undo()
        assert record.last_edit == first and not record.has_edit(second)
        record.delete([7])
        assert record.last_edit > second              # a number is never given twice
        assert record.log["edit"].tolist() == [first, record.last_edit]

    def test_classes_and_centres_match_the_single_lookups(self, record):
        record.split(3, DUMBBELL_ENDS, ["positive", "negative"])
        classes, centres = record.classes(), record.centres()
        assert list(centres) == sorted(record.ids().tolist())
        for label_id in record.ids():
            assert classes[label_id] == record.class_of(label_id)
            npt.assert_array_equal(centres[label_id], record.centre(label_id))
        assert classes[4] is None

    def test_add_takes_free_voxels_only(self, record):
        region = (slice(3, 7), slice(5, 15), slice(5, 15))
        new_id, box = record.add(region, np.ones((4, 10, 10), bool), "positive")
        assert new_id == 10 and record.class_of(10) == "positive"
        assert (record.labels == 1).sum() == (_labels() == 1).sum()
        assert (record.labels == 10).sum() == 4 * 100 - (_labels() == 1).sum()
        assert record.box(10) is not None
        with pytest.raises(ValueError):
            record.add(region, np.ones((4, 10, 10), bool), "positive")  # no room


# -- seeds -------------------------------------------------------------------
import segmentation_inputs as si  # noqa: E402

FILTERS = ["positive", "negative", "both", "all"]
MODES = ["masks", "spheres"]
RADIUS, Z_RADIUS = 5.0, 2.5               # spheres of neighbours overlap


def _load_data(labels, table, class_filter, mode):
    """Notebook G's Load data (cell 5) before the record: the reference."""
    negative = None
    if class_filter == "all":
        nuclei = labels
    else:
        wanted = "negative" if class_filter == "negative" else "positive"
        keep = table.loc[table["class"] == wanted, "label_id"].to_numpy()
        nuclei = np.where(np.isin(labels, keep), labels, 0)
        if class_filter == "both":
            neg = table.loc[table["class"] == "negative", "label_id"].to_numpy()
            negative = np.where(np.isin(labels, neg), labels, 0)
    seeds = si.seed_labels(nuclei, SPACING, mode, RADIUS, Z_RADIUS,
                           centroids=si.split_centres(table))
    all_seeds = seeds if nuclei is labels else si.competing_seeds(seeds, labels)
    return nuclei, negative, seeds, all_seeds


def _assert_same(arrays, reference):
    for got, want in zip((arrays.nuclei, arrays.negative, arrays.seeds,
                          arrays.all_seeds), reference):
        if want is None:
            assert got is None
        else:
            npt.assert_array_equal(got, want)


def _settings(class_filter, mode):
    return nr.SeedSettings(class_filter, mode, RADIUS, Z_RADIUS)


class TestSeeds:
    @pytest.mark.parametrize("mode", MODES)
    @pytest.mark.parametrize("class_filter", FILTERS)
    def test_full_derivation_matches_load_data(self, record, class_filter, mode):
        record.split(3, DUMBBELL_ENDS, ["positive", "negative"])  # placed centres
        _assert_same(record.seeds(_settings(class_filter, mode)),
                     _load_data(record.labels, record.table, class_filter, mode))

    @pytest.mark.parametrize("mode", MODES)
    @pytest.mark.parametrize("class_filter", FILTERS)
    def test_region_rebuild_equals_full_after_each_edit(self, record, class_filter,
                                                        mode):
        settings = _settings(class_filter, mode)
        arrays = record.seeds(settings)
        edits = [lambda: record.set_class([2], "positive"),
                 lambda: record.split(3, DUMBBELL_ENDS, ["positive", "negative"])[1],
                 lambda: record.delete([1]),
                 lambda: record.add((slice(3, 7), slice(12, 18), slice(5, 11)),
                                    np.ones((4, 6, 6), bool), "positive")[1],
                 record.undo, record.undo]
        for edit in edits:
            region = edit()
            arrays = record.seeds(settings, previous=arrays, region=region)
            _assert_same(arrays, _load_data(record.labels, record.table,
                                            class_filter, mode))

    def test_all_filter_with_masks_is_one_array(self, record):
        arrays = record.seeds(_settings("all", "masks"))
        assert arrays.nuclei is record.labels
        assert arrays.seeds is arrays.nuclei and arrays.all_seeds is arrays.seeds
        region = record.delete([1])
        arrays = record.seeds(_settings("all", "masks"), previous=arrays, region=region)
        assert arrays.nuclei is record.labels and arrays.all_seeds is record.labels

    def test_rebuild_returns_new_arrays(self, record):
        settings = _settings("positive", "spheres")
        before = record.seeds(settings)
        kept = before.seeds.copy()
        region = record.delete([1])
        after = record.seeds(settings, previous=before, region=region)
        assert after.seeds is not before.seeds and after.nuclei is not before.nuclei
        npt.assert_array_equal(before.seeds, kept)              # untouched
        assert 1 in before.seeds and 1 not in after.seeds


# -- export ------------------------------------------------------------------
import tifffile  # noqa: E402

PREFIX = "image_20261029_1200"


def _edited(record):
    record.set_class([2], "positive")
    record.split(3, DUMBBELL_ENDS, ["positive", "negative"])
    record.delete([1])
    record.set_class([4], "negative")
    return record


class TestExport:
    @pytest.mark.parametrize("mode", MODES)
    def test_export_round_trip_gives_identical_seeds(self, record, tmp_path, mode):
        paths = _edited(record).export(tmp_path, PREFIX)
        again = nr.NucleusRecord.read(paths["nuclei"], paths["classification"],
                                      SPACING)
        npt.assert_array_equal(again.labels, record.labels)
        for class_filter in FILTERS:
            settings = _settings(class_filter, mode)
            mine, theirs = record.seeds(settings), again.seeds(settings)
            for a, b in zip((mine.nuclei, mine.negative, mine.seeds, mine.all_seeds),
                            (theirs.nuclei, theirs.negative, theirs.seeds,
                             theirs.all_seeds)):
                if a is None:
                    assert b is None
                else:
                    npt.assert_array_equal(a, b)

    def test_export_names_and_columns(self, record, tmp_path):
        paths = _edited(record).export(tmp_path / "G_cell_segmentation", PREFIX)
        assert {k: p.name for k, p in paths.items()} == {
            "nuclei": f"{PREFIX}_repaired_nuclei.tif",
            "classification": f"{PREFIX}_classification.csv",
            "log": f"{PREFIX}_review_log.csv"}
        table = pd.read_csv(paths["classification"])
        assert list(table.columns[:5]) == ["label_id", "split_from", "source",
                                           "class", "probability"]
        assert "nuc_mean" in table.columns
        assert table["label_id"].tolist() == sorted(table["label_id"])
        log = pd.read_csv(paths["log"])
        assert list(log.columns) == nr.LOG_COLUMNS and len(log) == 4
        assert log["action"].tolist() == ["set_class", "split", "delete", "set_class"]

    def test_export_into_explicit_paths(self, record, tmp_path):
        # notebook G's export panel names the files itself (an addition before
        # the endings); export writes exactly there
        planned = nr.export_paths(tmp_path / "G", "S1_20261208_1430_v2")
        assert {k: p.name for k, p in planned.items()} == {
            "nuclei": "S1_20261208_1430_v2_repaired_nuclei.tif",
            "classification": "S1_20261208_1430_v2_classification.csv",
            "log": "S1_20261208_1430_v2_review_log.csv"}
        paths = _edited(record).export(paths=planned)
        assert paths == planned and all(p.is_file() for p in paths.values())
        again = nr.NucleusRecord.read(paths["nuclei"], paths["classification"], SPACING)
        npt.assert_array_equal(again.labels, record.labels)
        # the names export gives itself are the same
        assert record.export(tmp_path, PREFIX) == nr.export_paths(tmp_path, PREFIX)
        with pytest.raises(ValueError):
            record.export()

    def test_export_writes_uint32_above_65535(self, tmp_path):
        labels = np.zeros((2, 4, 4), np.int32)
        labels[0, :2, :2], labels[1, 2:, 2:] = 5, 70000
        small = nr.NucleusRecord(np.where(labels == 5, 5, 0), None, SPACING)
        large = nr.NucleusRecord(labels, None, SPACING)
        assert tifffile.imread(small.export(tmp_path, "a")["nuclei"]).dtype == np.uint16
        written = tifffile.imread(large.export(tmp_path, "b")["nuclei"])
        assert written.dtype == np.uint32 and written.max() == 70000

    def test_new_ids_above_id_floor(self):
        labels, table = _labels(), _table()
        for floor in (50, 3):
            record = nr.NucleusRecord(labels, table, SPACING, id_floor=floor)
            new_ids, _ = record.split(3, DUMBBELL_ENDS, ["positive", "negative"])
            region = (slice(3, 7), slice(5, 15), slice(5, 15))
            added, _ = record.add(region, np.ones((4, 10, 10), bool), "positive")
            first = max(floor, 9) + 1
            assert new_ids == [first, first + 1] and added == first + 2

    def test_export_writes_g_lineage(self, tmp_path):
        import label_lineage
        source = tmp_path / "F" / "image_repaired_nuclei.tif"
        source.parent.mkdir()
        tifffile.imwrite(str(source), _labels().astype(np.uint16))
        label_lineage.write(source, "F", None, id_floor=40)
        record = nr.NucleusRecord.read(source, None, SPACING)
        new_ids, _ = record.split(3, DUMBBELL_ENDS, ["positive", "negative"])
        assert new_ids == [41, 42]
        record.delete([42])
        paths = record.export(tmp_path / "G", PREFIX)
        lineage = label_lineage.read(paths["nuclei"])
        assert lineage["stage"] == "G" and lineage["id_floor"] == 42
        assert lineage["input"] == str(source)
        assert lineage["classes"] == str(paths["classification"])

    def test_export_without_source_path_writes_no_lineage(self, record, tmp_path):
        import label_lineage
        paths = record.export(tmp_path, PREFIX)
        assert not label_lineage.lineage_path(paths["nuclei"]).exists()

    def test_log_lists_every_edit_in_effect(self, record, tmp_path):
        record.set_class([2], "positive")
        record.delete([1])
        record.undo()
        log = pd.read_csv(record.export(tmp_path, PREFIX)["log"])
        assert log["action"].tolist() == ["set_class"]


# -- notebooks G, H, I ---------------------------------------------------------
import json  # noqa: E402

NOTEBOOKS = _root / "notebooks" / "morphisto"


def _code_cells(name):
    nb = json.loads((NOTEBOOKS / f"{name}.ipynb").read_text(encoding="utf-8"))
    return ["".join(c["source"]) if isinstance(c["source"], list) else c["source"]
            for c in nb["cells"] if c["cell_type"] == "code"]


def _compiles(source):
    lines = [l for l in source.splitlines() if not l.lstrip().startswith(("%", "!"))]
    compile("\n".join(lines), "<cell>", "exec")


def test_notebook_g_cells_use_the_record():
    cells = _code_cells("G_cell_segmentation")
    for cell in cells:
        _compiles(cell)
    text = "\n".join(cells)
    assert "nucleus_record.NucleusRecord(" in text and "nuclei_record.seeds(" in text
    assert "SeedEditor(viewer, globals(), nuclei_record, seed_settings)" in text
    # the export panel writes the record (src/cell_export.py) into its paths
    import inspect

    import cell_export
    assert "cell_export.CellExport(globals()" in text
    assert "record.export(paths=" in inspect.getsource(cell_export.CellExport.write)
    assert "latest_inputs(" in text and "'G_cell_segmentation'" in text
    assert "seed_panel.set_class([rescue_id], 'positive')" in text
    assert "seed_panel.add_nucleus(" in text and "seed_panel.undo()" in text
    assert "'results' / 'cell_segmentation'" not in text
    # the large-label review never writes nuclei itself; it undoes its own
    # record edits only, by their number
    assert "nuclei_labels[exp] = snap['nuc_data']" not in text
    assert "nuclei_record.last_edit" in text
    # a new viewer (cell 23, both branches) gets its own Seeds box
    assert text.count("SeedEditor(viewer, globals(), nuclei_record, seed_settings)") == 3


@pytest.mark.parametrize("name", ["H_morphology_analysis", "J_comparative_analysis"])
def test_h_and_j_read_g_cell_segmentation(name):
    import morphology_inputs

    cells = _code_cells(name)
    for cell in cells:
        _compiles(cell)
    text = "\n".join(cells)
    # H finds G's export through morphology_inputs, which looks there only
    assert ("'G_cell_segmentation'" in text
            or "morphology_inputs.latest_segmentation(" in text)
    assert morphology_inputs.SEGMENTATION_DIR == "G_cell_segmentation"
    assert "'results' / 'cell_segmentation'" not in text
