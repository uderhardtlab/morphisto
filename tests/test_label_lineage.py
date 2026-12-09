"""label_lineage: the sidecar that records which label file was made from
which, the ids removed in bulk and the largest id issued so far."""
import sys
from pathlib import Path

_root = Path(__file__).resolve().parent.parent
for _p in (str(_root / "src"), str(_root)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import logging  # noqa: E402
import os  # noqa: E402

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import tifffile  # noqa: E402

import label_lineage as ll  # noqa: E402


def test_write_read_round_trip(tmp_path):
    labels = tmp_path / "s_repaired_nuclei.tif"
    source = tmp_path / "s_E-auto_ab12cd34.tif"
    classes = tmp_path / "s_classification.csv"
    removed = {"tissue_mask": [9, 3, 3], "size_filter": [7]}
    out = ll.write(labels, "F", source, id_floor=500, classes=classes,
                   removed=removed, sample="s")
    assert out == tmp_path / "s_repaired_nuclei_lineage.json"
    assert ll.lineage_path(labels) == out
    rec = ll.read(labels)
    assert rec["format"] == ll.FORMAT == 1
    assert rec["stage"] == "F"
    assert rec["labels"] == str(labels)
    assert rec["input"] == str(source)
    assert rec["classes"] == str(classes)
    assert rec["removed"]["tissue_mask"] == [3, 9]
    assert rec["removed"]["size_filter"] == [7]
    assert rec["removed"]["unclassified"] == []
    assert rec["id_floor"] == 500
    assert rec["sample"] == "s"
    assert rec["host"] and rec["created"]


def test_write_none_input_and_classes(tmp_path):
    labels = tmp_path / "a.tif"
    ll.write(labels, "E-auto", None, id_floor=3)
    rec = ll.read(labels)
    assert rec["input"] is None and rec["classes"] is None
    assert rec["sample"] is None


def test_write_never_raises(tmp_path, caplog):
    blocker = tmp_path / "file"
    blocker.write_text("x")
    with caplog.at_level(logging.WARNING, logger=ll.__name__):
        assert ll.write(blocker / "a.tif", "F", None, id_floor=1) is None
    assert any(r.levelno == logging.WARNING for r in caplog.records)


def test_read_missing_or_broken_is_none(tmp_path):
    labels = tmp_path / "a.tif"
    assert ll.read(labels) is None
    ll.lineage_path(labels).write_text("{not json")
    assert ll.read(labels) is None


def test_id_floor_takes_the_larger(tmp_path):
    labels = tmp_path / "a.tif"
    volume = np.zeros((2, 4, 4), np.uint16)
    volume[0, 0, 0] = 20
    assert ll.id_floor_of(labels, volume) == 20
    assert ll.id_floor_of(None, volume) == 20
    ll.write(labels, "F", None, id_floor=500)
    assert ll.id_floor_of(labels, volume) == 500
    assert ll.id_floor_of(labels, np.zeros((2, 2, 2), np.uint16)) == 500


def test_removals_reject_unknown_reason():
    removals = ll.Removals()
    with pytest.raises(ValueError):
        removals.add("bored", [1])
    removals.add("tissue_mask", [5, 2])
    removals.add("tissue_mask", np.array([2, 8]))
    assert removals.as_dict() == {"tissue_mask": [2, 5, 8],
                                  "unclassified": [], "size_filter": []}


def test_sha1_ignores_dtype():
    rng = np.random.default_rng(0)
    volume = rng.integers(0, 300, (7, 5, 6))
    assert (ll.labels_sha1(volume.astype(np.uint16))
            == ll.labels_sha1(volume.astype(np.int32)))
    assert ll.labels_sha1(volume.astype(np.uint16)) != ll.labels_sha1(volume * 2)


def test_save_root_writes_once(tmp_path):
    labels = np.zeros((3, 8, 8), np.uint16)
    labels[1, 2:4, 2:4] = 12
    first = ll.save_root(labels, "s1", tmp_path)
    assert first.name == f"s1_E-auto_{ll.labels_sha1(labels)[:8]}.tif"
    assert np.array_equal(tifffile.imread(first), labels)
    rec = ll.read(first)
    assert rec["stage"] == "E-auto" and rec["input"] is None
    assert rec["id_floor"] == 12
    stamp = os.stat(first).st_mtime_ns
    assert ll.save_root(labels, "s1", tmp_path) == first
    assert os.stat(first).st_mtime_ns == stamp


def test_ledger_dir_of_the_given_workspace(tmp_path, monkeypatch):
    import json

    import workspace

    persisted = tmp_path / "persisted"            # another sample's workspace
    persisted.mkdir()
    config = tmp_path / "workspace.json"
    config.write_text(json.dumps({"working_directory": str(persisted)}))
    monkeypatch.setattr(workspace, "_CONFIG_PATH", config)
    sample = tmp_path / "#joints" / "OLD-1"
    assert ll.ledger_dir(sample) == sample / "label_ledger"
    assert not (sample / "label_ledger").exists()
    assert not any(persisted.iterdir())


@pytest.mark.parametrize("folder", ["E_nuclear_segmentation",
                                    "F_nuclear_classification",
                                    "G_cell_segmentation", "label_ledger"])
def test_sample_workspace_of_a_stage_folder(tmp_path, folder):
    ws = tmp_path / "#joints" / "NA13 sample"
    assert ll.sample_workspace(ws / folder / "x.tif") == ws


def test_sample_workspace_of_a_flat_folder(tmp_path):
    flat = tmp_path / "results" / "cell_classification"
    assert ll.sample_workspace(flat / "x_repaired_nuclei.tif") == flat


def test_paths_with_spaces_and_hash(tmp_path):
    folder = tmp_path / "#j"
    folder.mkdir()
    labels = folder / "a b.tif"
    ll.write(labels, "G", folder / "in put.tif", id_floor=4)
    assert ll.read(labels)["input"] == str(folder / "in put.tif")


class _FakePanel:
    def __init__(self, source, labels):
        self.source = source
        self.labels = labels


def _panel_volumes():
    source = np.zeros((1, 2, 6), np.int32)
    source[0, 0] = [1, 2, 3, 4, 5, 6]
    restricted = source.copy()
    restricted[np.isin(restricted, [5, 6])] = 0
    return source, restricted


def test_write_e_export_reasons(tmp_path):
    source, restricted = _panel_volumes()
    removals = ll.Removals()
    removals.add("size_filter", [2])
    out = tmp_path / "x_repaired_nuclei.tif"
    path = ll.write_e_export(
        out, input_path=tmp_path / "in.tif", classes_path=tmp_path / "c.csv",
        removals=removals, tissue_panel=_FakePanel(source, restricted),
        unclassified=[4, 5, 6], id_floor=3, labels=restricted)
    record = ll.read(out)
    assert path == ll.lineage_path(out)
    assert record["stage"] == "F"
    assert record["removed"] == {"tissue_mask": [5, 6], "unclassified": [4],
                                 "size_filter": [2]}
    assert record["id_floor"] == 4
    assert record["input"] == str(tmp_path / "in.tif")


def test_write_e_export_without_mask_or_removals(tmp_path):
    source, _ = _panel_volumes()
    out = tmp_path / "x_repaired_nuclei.tif"
    ll.write_e_export(out, input_path=tmp_path / "in.tif",
                      classes_path=tmp_path / "c.csv", removals=None,
                      tissue_panel=_FakePanel(source, source),
                      unclassified=[4], id_floor=0, labels=source)
    record = ll.read(out)
    assert record["removed"] == {"tissue_mask": [], "unclassified": [4],
                                 "size_filter": []}
    assert record["id_floor"] == 6
    ll.write_e_export(out, input_path=None, classes_path=None, removals=None,
                      tissue_panel=None, unclassified=[], id_floor=9,
                      labels=source)
    assert ll.read(out)["id_floor"] == 9


def test_write_e_export_never_raises(tmp_path, caplog):
    with caplog.at_level(logging.WARNING):
        result = ll.write_e_export(
            tmp_path / "x.tif", input_path=None, classes_path=None,
            removals=object(), tissue_panel=object(), unclassified=None,
            id_floor="bad", labels=None)
    assert result is None
    assert caplog.records


def test_label_tiff_dtype_keeps_uint16_bytes_while_ids_fit():
    from cell_segmentation import label_tiff_dtype
    fits = np.array([0, 5, 65535], np.int32)
    assert label_tiff_dtype(fits) == np.uint16
    assert fits.astype(label_tiff_dtype(fits)).tobytes() == \
        fits.astype(np.uint16).tobytes()
    assert label_tiff_dtype(np.array([0, 70000], np.int32)) == np.uint32


# --- chains -----------------------------------------------------------------

NA13 = "21.10.2026_wild_NA13_cohort_image2_decon_1"
D_NA13 = f"{NA13}_refined-both_20261026_141502"


def _touch(path, mtime=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"")
    if mtime is not None:
        os.utime(path, (mtime, mtime))
    return path


def _e_export(folder, stem, mtime=None):
    """An F export: repaired labels plus the files that must never be chained."""
    labels = _touch(folder / f"{stem}_repaired_nuclei.tif", mtime)
    for tail in ("classification.csv", "classified_labels.tif",
                 "positive_labels.tif", "negative_labels.tif",
                 "positive_spheres.tif", "negative_spheres.tif"):
        _touch(folder / f"{stem}_{tail}", mtime)
    return labels


def test_chain_from_lineage_files(tmp_path):
    root = tmp_path / "s_E-auto_ab12cd34.tif"
    mid = tmp_path / "s_a_repaired_nuclei.tif"
    last = tmp_path / "s_b_repaired_nuclei.tif"
    csv = tmp_path / "s_b_classification.csv"
    ll.write(root, "E-auto", None, id_floor=9, sample="S1")
    ll.write(mid, "F", root, id_floor=9)
    ll.write(last, "F", mid, id_floor=9, classes=csv)
    chain = ll.chain_from_lineage(last)
    assert [f.path for f in chain.files] == [root, mid, last]
    assert [f.stage for f in chain.files] == ["E-auto", "F", "F"]
    assert chain.files[-1].classes == csv
    assert chain.sample == "S1"
    assert chain.root_stage == "E-auto"
    assert ll.chain_from_lineage(root).files[0].path == root
    assert ll.chain_from_lineage(tmp_path / "none.tif") is None


def test_chain_from_lineage_stops_at_file_without_lineage(tmp_path):
    old = _touch(tmp_path / "old_repaired_nuclei.tif")
    last = tmp_path / "old_x_repaired_nuclei.tif"
    ll.write(last, "F", old, id_floor=1)
    chain = ll.chain_from_lineage(last)
    assert [f.path for f in chain.files] == [old, last]
    assert chain.sample == "old_repaired_nuclei"


def _na13(tmp_path):
    ws = tmp_path / "#joints" / "NA13 sample"
    d = _touch(ws / "E_nuclear_segmentation" / f"{D_NA13}.tif")
    e_dir = ws / "F_nuclear_classification"
    e1 = _e_export(e_dir, f"{D_NA13}_20261026_1700", 1000)
    e2 = _e_export(e_dir, f"{D_NA13}_20261028_1807", 2000)
    e3 = _e_export(e_dir, f"{D_NA13}_20261028_1819", 3000)
    f_dir = ws / "G_cell_segmentation"
    f = _touch(f_dir / f"{NA13}_20261029_0930_repaired_nuclei.tif", 4000)
    _touch(f_dir / f"{NA13}_20261029_0930_classification.csv", 4000)
    _touch(f_dir / f"{NA13}_20261029_0930_review_log.csv", 4000)
    crop = _touch(ws / "crop" / "F_nuclear_classification" /
                  "21.10.2026_wild_NA13_cohort_image2_decon_crop_refined-both_"
                  "20261027_114127_20261027_1343_repaired_nuclei.tif", 2500)
    return ws, d, (e1, e2, e3), f, crop


def test_infer_chain_na13_names(tmp_path):
    ws, d, (e1, e2, e3), f, _ = _na13(tmp_path)
    chain = ll.infer_chain(ws, f)
    assert [x.path for x in chain.files] == [d, e3, f]
    assert [x.stage for x in chain.files] == ["E-auto", "F", "G"]
    assert chain.files[1].classes == e3.with_name(
        e3.name.replace("_repaired_nuclei.tif", "_classification.csv"))
    assert chain.files[2].classes.name.endswith("_0930_classification.csv")
    assert chain.files[0].classes is None
    assert chain.sample == d.stem
    chain = ll.infer_chain(ws, e2)
    assert [x.path for x in chain.files] == [d, e2]
    assert ll.find_chain(ws, e1).files[-1].path == e1


def test_find_chain_prefers_lineage(tmp_path):
    ws, d, (e1, e2, e3), f, _ = _na13(tmp_path)
    ll.write(d, "E-auto", None, id_floor=3, sample="NA13")
    ll.write(e2, "F", d, id_floor=3)
    chain = ll.find_chain(ws, e2)
    assert chain.sample == "NA13" and [x.path for x in chain.files] == [d, e2]


def test_g_without_older_f_is_a_root(tmp_path):
    ws, d, (e1, e2, e3), f, _ = _na13(tmp_path)
    os.utime(f, (10, 10))
    chain = ll.infer_chain(ws, f)
    assert [x.path for x in chain.files] == [f]


def test_infer_chain_old1_repaired_series(tmp_path):
    legacy = tmp_path / "results" / "cell_classification"
    base = "2026-02-26_OLD-1_r123_aligned-stitched_NEW-r2-HOECHST_deconv-repaired"
    a = _touch(legacy / f"{base}_20260311_1729_repaired_nuclei.tif")
    b = _touch(legacy / f"{base}_20260311_2016_repaired_nuclei.tif")
    c = _touch(legacy / f"{base}_20260311_2016_repaired_20260312_1504_repaired_nuclei.tif")
    d = _touch(legacy / f"{base}_20260311_2016_repaired_20260312_1543_repaired_nuclei.tif")
    _touch(legacy / "2026-02-26_OLD-1_r123_aligned-stitched_NUCLEI_r2-deconv"
           "_repaired_nuclei.tif")
    ws = tmp_path / "ws"
    chain = ll.infer_chain(ws, d, legacy_dirs=[legacy])
    assert [x.path for x in chain.files] == [b, d]
    assert chain.files[0].stage == "F"
    assert ll.infer_chain(ws, c, [legacy]).files[0].path == b
    assert ll.infer_chain(ws, a, [legacy]).files[0].path == a


def test_infer_chain_slcko_series_longest_prefix(tmp_path):
    legacy = tmp_path / "cc"
    stem = ("2026-03-11_SLCko_r123_aligned-stitched_ch4_HOECHST_r2_deconv_"
            "repaired_20260325_115435")
    files = []
    parent = stem
    for date in ("20260326_1805", "20260330_0902", "20260330_1039",
                 "20260330_1443", "20260330_1459"):
        stem_new = f"{parent}_{date}"
        files.append(_touch(legacy / f"{stem_new}_repaired_nuclei.tif"))
        parent = f"{stem_new}_repaired"
    chain = ll.infer_chain(tmp_path / "ws", files[-1], [legacy])
    assert [x.path for x in chain.files] == files


def test_underscore_boundary(tmp_path):
    legacy = tmp_path / "cc"
    _touch(legacy / "X_1_repaired_nuclei.tif")
    child = _touch(legacy / "X_10_20260101_1200_repaired_nuclei.tif")
    chain = ll.infer_chain(tmp_path / "ws", child, [legacy])
    assert chain.files[0].path == child


def test_never_uses_classified_or_class_stacks(tmp_path):
    ws, d, (e1, e2, e3), f, _ = _na13(tmp_path)
    chain = ll.infer_chain(ws, f)
    for x in chain.files:
        for bad in ("classified", "positive", "negative", "spheres"):
            assert bad not in x.path.name
    chain = ll.infer_chain(ws, e3)
    assert [x.path for x in chain.files] == [d, e3]


def test_crop_subfolder_not_mixed(tmp_path):
    ws, d, es, f, crop = _na13(tmp_path)
    chain = ll.infer_chain(ws, f)
    assert crop not in [x.path for x in chain.files]
    assert ll.infer_chain(ws / "crop", crop).files[-1].path == crop


def test_ledger_and_e_repair_stage(tmp_path):
    ws = tmp_path / "ws"
    root = _touch(ws / "label_ledger" / "S_E-auto_ab12cd34.tif")
    e = _touch(ws / "F_nuclear_classification" /
               "S_E-auto_ab12cd34_20261026_1700_repaired_nuclei.tif")
    chain = ll.infer_chain(ws, e)
    assert [(x.path, x.stage) for x in chain.files] == [
        (root, "E-auto"), (e, "F")]
    rep = _touch(ws / "E_nuclear_segmentation" / "img_repaired_20261026_141502.tif")
    aut = _touch(ws / "E_nuclear_segmentation" / "img_cellpose_20261026_141502.tif")
    assert ll.infer_chain(ws, rep).files[0].stage == "E-repair"
    assert ll.infer_chain(ws, aut).files[0].stage == "E-auto"


def test_chain_save_load_round_trip_with_spaces_and_hash(tmp_path):
    ws = tmp_path / "#joints" / "NA13 sample"
    a = ws / "a b.tif"
    b = ws / "c#d_repaired_nuclei.tif"
    chain = ll.Chain("S", [ll.ChainFile(a, "E-auto"),
                           ll.ChainFile(b, "F", ws / "c#d_classification.csv")],
                     image=ws / "img 1.ims", channel=2, flows=ws / "f.npz")
    out = ws / "chain.json"
    ws.mkdir(parents=True)
    chain.save(out)
    assert ll.Chain.load(out) == chain
    plain = ll.Chain("S", [ll.ChainFile(a, "E-auto")])
    plain.save(out)
    back = ll.Chain.load(out)
    assert back == plain and back.image is None and back.channel is None


def test_chain_spacing_round_trip(tmp_path):
    a = tmp_path / "a.tif"
    chain = ll.Chain("S", [ll.ChainFile(a, "E-auto")], spacing=(2.0, 0.5, 0.5))
    out = tmp_path / "chain.json"
    chain.save(out)
    assert ll.Chain.load(out).spacing == (2.0, 0.5, 0.5)
    import json
    record = json.loads(out.read_text(encoding="utf-8"))
    del record["spacing"]
    out.write_text(json.dumps(record), encoding="utf-8")
    assert ll.Chain.load(out).spacing is None
