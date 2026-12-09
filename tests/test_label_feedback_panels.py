"""label_feedback_panels: the helpers behind the notebook panels."""
import json
import sys
from pathlib import Path

_root = Path(__file__).resolve().parent.parent
for _p in (str(_root / "src"), str(_root)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402
import tifffile  # noqa: E402

import crop_ledger  # noqa: E402
import label_feedback_panels as lfp  # noqa: E402
import label_ledger as lg  # noqa: E402
import label_suspects as ls  # noqa: E402
from label_lineage import Chain, ChainFile  # noqa: E402


def test_move_up():
    items = ["a", "b", "c"]
    assert lfp.move_up(items, 2) == 1 and items == ["a", "c", "b"]
    assert lfp.move_up(items, 0) == 0 and items == ["a", "c", "b"]


def test_workspace_of():
    ws = Path("W") / "NA13"
    assert lfp.workspace_of(ws / "G_cell_segmentation" / "x.tif") == (ws, ())
    assert lfp.workspace_of(ws / "label_ledger" / "x.tif") == (ws, ())
    flat = Path("R") / "cell_classification" / "x.tif"
    assert lfp.workspace_of(flat) == (flat.parent, (flat.parent,))


@pytest.fixture
def persisted(tmp_path, monkeypatch):
    """The shared workspace setting (src/workspace.json), redirected to
    tmp_path and naming another sample's workspace, which no writer may use;
    the setting itself must stay unchanged."""
    import builtins

    import workspace

    other = tmp_path / "persisted_workspace"
    other.mkdir()
    config = tmp_path / "workspace.json"
    config.write_text(json.dumps({"working_directory": str(other)}))
    monkeypatch.setattr(workspace, "_CONFIG_PATH", config)
    monkeypatch.delattr(builtins, "MORPHISTO_NOTEBOOK_NAME", raising=False)
    before = config.read_bytes()
    yield other
    assert config.read_bytes() == before


def _two_step_sample(ws):
    """Sample s2 in workspace *ws*: E labels and an F export without label 2."""
    import label_lineage as ll

    labels = np.zeros((5, 20, 20), np.int32)
    labels[1:3, 2:6, 2:6] = 1
    labels[1:3, 10:14, 10:14] = 2
    d = ws / "E_nuclear_segmentation" / "s2_refined.tif"
    e = ws / "F_nuclear_classification" / "s2_x_repaired_nuclei.tif"
    for path, volume in ((d, labels), (e, np.where(labels == 2, 0, labels))):
        path.parent.mkdir(parents=True, exist_ok=True)
        tifffile.imwrite(path, volume, photometric="minisblack")
    ll.write(d, "E-auto", None, id_floor=2, sample="s2")
    ll.write(e, "F", d, id_floor=2, sample="s2")
    return d, e


@pytest.mark.filterwarnings("ignore:np.find_common_type:DeprecationWarning")
def test_ledger_lands_in_the_samples_own_workspace(tmp_path, persisted, monkeypatch):
    import label_lineage as ll
    import label_repair_panel as lrp

    monkeypatch.setattr(crop_ledger, "DEFAULT_ROOT", tmp_path / "label_suspects")
    ws = tmp_path / "OLD-1"
    d, e = _two_step_sample(ws)
    panel = lfp.LedgerPanel()
    panel.w_last.value = str(e)
    panel._find()
    panel._build()
    folder = ws / "label_ledger"
    assert (folder / "s2_ledger.csv").is_file()
    assert (folder / "overview.html").is_file()
    assert not any(persisted.iterdir())
    # what E+_repair_labels's "ledger fixes" looks for
    ledger = lrp.find_ledger(d, ll.labels_sha1(tifffile.imread(d)))
    assert ledger.chain.sample == "s2"
    assert Path(ledger.root_file.path) == d


def test_image_spacing_only_for_ims(tmp_path):
    tif = tmp_path / "a.tif"
    tif.write_bytes(b"")
    assert lfp.image_spacing(tif) is None
    assert lfp.image_spacing(tmp_path / "missing.ims") is None


def test_ledger_summary():
    rows = pd.DataFrame({"kind": ["split", "split", "merged"], "stage": ["F"] * 3})
    text = lfp.ledger_summary(rows, 100, 1.5)
    assert "100 root labels" in text and "3 change rows" in text and "split" in text


def test_panels_build_without_a_display(tmp_path):
    panel = lfp.LedgerPanel()
    assert panel.chain is None
    crops = lfp.CropLedgerPanel(tmp_path, tmp_path)
    assert crops.w_crops.value == str(tmp_path)
    ranker = lfp.RankerPanel(tmp_path, tmp_path)
    assert ranker.ledgers == [] and ranker.run is None
    assert ranker.w_crops.value == str(tmp_path)
    assert ranker.btn_save.disabled


# ------------------------------------------------------------------ ranker
def test_ledger_of():
    path = Path("W") / "label_ledger" / "NA13_x_ledger.csv"
    assert lfp.ledger_of(path) == (path.parent, "NA13_x")
    with pytest.raises(ValueError, match="_ledger.csv"):
        lfp.ledger_of(Path("W") / "NA13_x_chain.json")


def _rows(origin, sample, n, crop=""):
    rng = np.random.default_rng(len(sample) + n)
    return pd.DataFrame({"origin": origin, "sample": sample, "crop": crop,
                         "centroid_y": rng.uniform(0, 100, n),
                         "centroid_x": rng.uniform(0, 100, n)})


def _crop_sources():
    return [_rows("crop", "X:\\vol\\src1.ims", 7, "c1"),
            _rows("crop", "Y:/other/src2.ims", 5, "c2"),
            _rows("crop", "X:\\vol\\src1.ims", 3, "c3")]


def _assert_crop_groups(groups):
    assert groups[-15:-8].tolist() == ["crops:src1"] * 7
    assert groups[-8:-3].tolist() == ["crops:src2"] * 5
    assert groups[-3:].tolist() == ["crops:src1"] * 3


def test_training_groups_one_sample_in_spatial_blocks():
    table = pd.concat([_rows("chain", "big", 400)] + _crop_sources(),
                      ignore_index=True)
    groups = lfp.training_groups(table)
    assert groups.shape == (len(table),)
    blocks = ls.spatial_blocks(table.iloc[:400], n=4)
    assert groups[:400].tolist() == [f"big:b{k}" for k in blocks]
    assert len(set(groups[:400])) == 16
    _assert_crop_groups(groups)
    note = lfp.grouping_note(table)
    assert "within-sample estimate (spatial blocks of one sample)" in note
    assert "leave-one-sample-out" not in note


def test_training_groups_leave_one_sample_out():
    table = pd.concat([_rows("chain", "big", 400), _rows("chain", "small", 20)]
                      + _crop_sources(), ignore_index=True)
    groups = lfp.training_groups(table)
    assert set(groups[:400]) == {"big"}
    assert set(groups[400:420]) == {"small"}
    _assert_crop_groups(groups)
    note = lfp.grouping_note(table)
    assert "leave-one-sample-out" in note and "within-sample" not in note
    crops_only = pd.concat(_crop_sources(), ignore_index=True)
    _assert_crop_groups(lfp.training_groups(crops_only))
    assert "within-sample" not in lfp.grouping_note(crops_only)


def _gate_report(positives, top10, folds_without=None):
    if folds_without is None:                          # a report before the column
        return pd.DataFrame({"group": ["b1", "pooled"], "kind": ["split+merge"] * 2,
                             "positives": [1, positives], "top10": [1.0, top10]})
    # two folds; b1 lacked reshaped when folds_without is 1
    rows = [("b1", "reshaped", 0, np.nan, folds_without),
            ("b1", "split+merge", 1, 1.0, folds_without),
            ("b2", "reshaped", 0, np.nan, 0),
            ("b2", "split+merge", 0, np.nan, 0),
            ("pooled", "reshaped", 0, np.nan, folds_without),
            ("pooled", "split+merge", positives, top10, folds_without)]
    return pd.DataFrame(rows, columns=["group", "kind", "positives", "top10",
                                       "folds_without"])


def test_gate_line():
    assert lfp.gate_line(_gate_report(67, 0.63)) == (
        "GATE PASSED: pooled top 10 % holds 63 % of 67 split+merge errors")
    line = lfp.gate_line(_gate_report(67, 0.41))
    assert line.startswith("GATE NOT PASSED: pooled top 10 % holds 41 % of 67")
    assert "50 %" in line
    line = lfp.gate_line(_gate_report(12, 0.9))
    assert line.startswith("GATE NOT PASSED: not enough split/merge positives")
    assert "12" in line and "20" in line
    line = lfp.gate_line(_gate_report(40, np.nan))
    assert line.startswith("GATE NOT PASSED") and "fold" in line
    assert lfp.gate_line(_gate_report(67, 0.63, folds_without=0)) == (
        "GATE PASSED: pooled top 10 % holds 63 % of 67 split+merge errors")
    assert lfp.gate_line(_gate_report(67, 0.63, folds_without=1)) == (
        "GATE PASSED: pooled top 10 % holds 63 % of 67 split+merge errors; "
        "1 of 2 folds lacked a kind of the saved model (reshaped)")


SPACING = (2.0, 0.5, 0.5)
SAMPLE = "21.10.2026_s1"                               # dots, as real names have


def _sample(tmp_path):
    """Ledger of a 20 x 20 grid of small nuclei; every tenth label is a split
    error, drawn in two pieces."""
    labels = np.zeros((5, 160, 160), np.int32)
    split = []
    for label in range(1, 401):
        y, x = 8 * ((label - 1) // 20) + 2, 8 * ((label - 1) % 20) + 2
        if label % 10 == 0:
            labels[1:4, y:y + 2, x:x + 4] = label
            labels[1:4, y + 3:y + 5, x:x + 4] = label
            split.append(label)
        else:
            labels[1:4, y:y + 5, x:x + 4] = label
    image = np.full(labels.shape, 10, np.uint16)
    image[labels > 0] = 100
    tifffile.imwrite(tmp_path / "nuclei.tif", image)
    tifffile.imwrite(tmp_path / f"{SAMPLE}_refined.tif", labels)
    chain = Chain(SAMPLE, [ChainFile(tmp_path / f"{SAMPLE}_refined.tif", "E-auto"),
                           ChainFile(tmp_path / f"{SAMPLE}_e.tif", "F")],
                  image=tmp_path / "nuclei.tif", channel=0, spacing=SPACING)
    rows = pd.DataFrame({"kind": "split", "reason": "",
                         "root_ids": [[i] for i in split],
                         "step": 1, "stage": "F", "before_ids": [[i] for i in split],
                         "after_ids": [[1000 + i, 2000 + i] for i in split],
                         "bbox": [(0, 1, 0, 1, 0, 1)] * len(split),
                         "before_voxels": 0, "after_voxels": 0})
    unchanged = [i for i in range(1, 401) if i not in split]
    ledger = lg.Ledger(chain, rows.reindex(columns=lg.COLUMNS),
                       [{i: i for i in unchanged}], 400)
    folder = tmp_path / "label_ledger"
    return ledger.save(folder)["ledger"]


def _crops(tmp_path):
    """One repaired crop: label 2 was split, 1 / 3 / 4 kept, 5 touches a face."""
    crops = tmp_path / "crops"
    (crops / "before_repair").mkdir(parents=True)
    before = np.zeros((6, 30, 30), np.uint16)
    for label, x in ((1, 2), (2, 8), (3, 14), (4, 20)):
        before[1:4, 4:10, x:x + 4] = label
    before[1:4, 20:29, 2:30] = 5
    after = before.copy()
    after[1:4, 7:10, 8:12] = 6
    image = np.full(before.shape, 10, np.uint16)
    image[before > 0] = 120
    tifffile.imwrite(crops / "c1_img.tif", image)
    tifffile.imwrite(crops / "c1_masks.tif", after)
    tifffile.imwrite(crops / "before_repair" / "c1_masks.tif", before)
    meta = {"source_path": "X:\\vol\\src1.ims", "voxel_um": list(SPACING),
            "volume_lowhigh": [0, 200]}
    (crops / "c1_meta.json").write_text(json.dumps(meta), encoding="utf-8")
    pairs, _ = crop_ledger.scan_crops(crops, tmp_path)
    csv = crop_ledger.write_crops_ledger(crop_ledger.crop_rows(pairs), tmp_path / "ls")
    return crops, csv


# scipy 1.8 sparse (label_diff, via crop_rows) on numpy 1.26: environment noise
@pytest.mark.filterwarnings("ignore:np.find_common_type:DeprecationWarning")
def test_train_ranker_from_a_ledger_and_crops(tmp_path):
    ledger_csv = _sample(tmp_path)
    crops, crops_csv = _crops(tmp_path)
    run = lfp.train_ranker([ledger_csv], crops_csv, crops, tmp_path)
    table = run.table
    assert len(table) == 400 + 4
    assert table["origin"].value_counts().to_dict() == {"chain": 400, "crop": 4}
    assert int(table["split"].sum()) == 40 + 1
    assert (table.loc[table["origin"] == "crop", "crop"] == "c1").all()
    assert sorted(table.loc[table["origin"] == "crop", "label_id"]) == [1, 2, 3, 4]
    assert set(run.groups[table["origin"] == "crop"]) == {"crops:src1"}
    assert len(set(run.groups[table["origin"] == "chain"])) == 16
    assert sorted(run.model.models) == ["split"]
    assert run.training == [str(ledger_csv), str(crops_csv)]
    assert {"crop features", "evaluation", "final model"} <= set(run.seconds)
    pooled = run.report[(run.report["group"] == ls.POOLED)
                        & (run.report["kind"] == ls.SPLIT_MERGE)]
    assert pooled["positives"].tolist() == [41]
    assert ls.passes_gate(run.report)
    text = lfp.ranker_report(run)
    assert "within-sample estimate (spatial blocks of one sample)" in text
    assert "folds without a kind of the saved model: none" in text
    assert "pooled" in text
    assert text.splitlines()[-1] == lfp.gate_line(run.report)
    assert text.splitlines()[-1].startswith("GATE PASSED")
    assert (tmp_path / "label_ledger" / f"{SAMPLE}_features.parquet").is_file()
    assert text.splitlines()[0] == (
        f"404 training labels: {SAMPLE} 400; crops of src1 4")
    assert run.groups[0].startswith(f"{SAMPLE}:b")


def test_ranker_panel_trains_and_saves(tmp_path, capsys):
    ledger_csv = _sample(tmp_path)
    panel = lfp.RankerPanel(tmp_path / "no_crops", tmp_path)
    panel.models_root = tmp_path / "models"
    panel.w_crops_ledger.value = ""
    panel.w_processes.value = 0
    for _ in range(2):                                 # no duplicates
        panel.w_ledger.value = str(ledger_csv)
        panel._add()
    assert panel.ledgers == [ledger_csv]
    assert panel.w_ledger.value == ""
    panel._train()
    assert panel.run is not None and not panel.btn_save.disabled
    assert "GATE PASSED" in panel.status.value
    assert panel.w_name.value.startswith("ranker_")
    panel.w_name.value = "../escape"
    with pytest.raises(RuntimeError, match="name"):
        panel._save()
    panel.w_name.value = "t1"
    panel._save()
    saved = tmp_path / "models" / "t1" / "record.json"
    record = json.loads(saved.read_text())
    assert record["passes_gate"] is True
    assert record["training"] == [str(ledger_csv)]
    assert panel.w_name.value == ""                    # reset after a save
    before = saved.read_bytes()
    panel.w_name.value = "t1"
    panel._save()                                      # refused, shown, kept
    assert saved.read_bytes() == before
    out = capsys.readouterr().out
    assert "not saved" in out and str(saved.parent) in out
    assert panel.w_name.value == "t1"
    panel.files.index = 0
    panel._remove()
    assert panel.ledgers == []
    with pytest.raises(RuntimeError, match="ledger"):
        panel._train()


# ------------------------------------------------------------------ suspects
SPACING = (2.0, 0.5, 0.5)


def _blocks():
    """Forty labels (2 x 4 x 4 voxels) on a grid, with a noisy image."""
    labels = np.zeros((6, 80, 120), np.int32)
    for k in range(1, 41):
        row, col = divmod(k - 1, 8)
        labels[2:4, 5 + 15 * row:9 + 15 * row, 5 + 14 * col:9 + 14 * col] = k
    rng = np.random.default_rng(0)
    image = (rng.random(labels.shape) * 20 + labels * 5).astype(np.float32)
    return labels, image


def _model_folder(root, name="m1"):
    """A saved model trained on the features of _blocks (random targets)."""
    import joblib

    labels, image = _blocks()
    table = ls.features(labels, image, SPACING, (0.0, 120.0))
    rng = np.random.default_rng(1)
    table = table.assign(split=rng.random(len(table)) < 0.8,
                         merge=False, deleted=False, reshaped=False)
    model = ls.train(table)
    assert sorted(model.models) == ["split"]
    folder = Path(root) / name
    folder.mkdir(parents=True)
    joblib.dump({"models": model.models, "features": list(model.features),
                 "skipped": dict(model.skipped)}, folder / ls.MODEL_FILE)
    (folder / ls.RECORD_FILE).write_text(json.dumps(
        {"kinds_trained": ["split"], "passes_gate": True}))
    return folder


def test_score_sample_saves_root_caches_features_and_writes_suspects(
        tmp_path, monkeypatch):
    import label_lineage as ll

    labels, image = _blocks()
    model = _model_folder(tmp_path / "models")
    folder = tmp_path / "label_ledger"
    result = lfp.score_sample(labels, image, SPACING, (0.0, 120.0), "samp", model,
                              folder, image_source="img#0")
    sha = ll.labels_sha1(labels)
    assert result.root == folder / f"samp_E-auto_{sha[:8]}.tif"
    np.testing.assert_array_equal(tifffile.imread(result.root), labels)
    assert not result.cached and len(result.suspects) == 40
    assert (folder / "samp_features.parquet").is_file()
    table, record = ls.read_suspects(folder, "samp")
    assert record["labels"] == str(result.root) and record["sha1"] == sha
    assert record["model"] == "m1" and table["model"].eq("m1").all()
    assert list(table["rank"]) == list(range(1, 41))
    assert result.csv == folder / "samp_suspects.csv"

    def boom(*args, **kwargs):
        raise AssertionError("features recomputed")

    monkeypatch.setattr(ls, "features", boom)
    again = lfp.score_sample(labels, image, SPACING, (0.0, 120.0), "samp", model,
                             folder, image_source="img#0")
    assert again.cached
    pd.testing.assert_frame_equal(again.suspects, result.suspects)
    for change in ({"lowhigh": (0.0, 99.0)}, {"spacing": (2.0, 0.4, 0.4)},
                   {"image_source": "other#1"}):
        args = {"lowhigh": (0.0, 120.0), "spacing": SPACING,
                "image_source": "img#0", **change}
        with pytest.raises(AssertionError, match="recomputed"):
            lfp.score_sample(labels, image, args["spacing"], args["lowhigh"],
                             "samp", model, folder,
                             image_source=args["image_source"])


def test_score_sample_uses_the_flows_checkpoint(tmp_path):
    labels, image = _blocks()
    model = _model_folder(tmp_path / "models")
    flows = tmp_path / "x_flows_checkpoint.npz"
    np.savez(flows, cellprob=np.ones(labels.shape, np.float32),
             dP=np.zeros((3,) + labels.shape, np.float32))
    folder = tmp_path / "label_ledger"
    lfp.score_sample(labels, image, SPACING, (0.0, 120.0), "samp", model, folder,
                     flows_path=flows)
    table = pd.read_parquet(folder / "samp_features.parquet")
    assert table["cellprob_mean"].notna().all()
    plain = lfp.score_sample(labels, image, SPACING, (0.0, 120.0), "samp", model,
                             folder)
    assert not plain.cached                              # the flows are in the key
    assert pd.read_parquet(folder / "samp_features.parquet")["cellprob_mean"].isna().all()


def test_trainer_and_scorer_share_one_feature_cache(tmp_path, monkeypatch):
    import normalization

    labels, image = _blocks()
    tif = tmp_path / "nuclei.tif"
    tifffile.imwrite(tif, image)
    lowhigh = tuple(normalization.dataset_range(tif, 0)["lowhigh"])
    folder = tmp_path / "label_ledger"
    scored = lfp.score_sample(labels, image, SPACING, lowhigh, "samp",
                              _model_folder(tmp_path / "models"), folder,
                              image_source=str(tif), channel=0)
    assert not scored.cached
    chain = Chain("samp", [ChainFile(scored.root, "E-auto")], image=tif, channel=0,
                  spacing=SPACING)
    ledger = lg.Ledger(chain, pd.DataFrame(columns=lg.COLUMNS), [], 40)
    written = pd.read_parquet(folder / "samp_features.parquet")

    def boom(*args, **kwargs):
        raise AssertionError("features recomputed")

    monkeypatch.setattr(ls, "features", boom)
    pd.testing.assert_frame_equal(ls.sample_features(ledger, folder), written)
    again = lfp.score_sample(labels, image, SPACING, lowhigh, "samp",
                             tmp_path / "models" / "m1", folder,
                             image_source=str(tif), channel=0)
    assert again.cached


@pytest.fixture
def napari_panel(tmp_path, monkeypatch, persisted):
    """A suspects panel in notebook E, whose results folder (set from the
    picked file) is ``work/E_nuclear_segmentation``."""
    import builtins
    import os

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    napari = pytest.importorskip("napari")
    pytest.importorskip("ipywidgets")

    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.setattr(builtins, "OUTPUT_DIR", work / "E_nuclear_segmentation",
                        raising=False)
    labels, image = _blocks()
    models = tmp_path / "models"
    _model_folder(models, "m_a")
    _model_folder(models, "m_b")
    viewer = napari.Viewer(show=False)
    viewer.add_labels(labels, name="Segmentation", scale=SPACING)
    viewer.add_labels(labels.copy(), name="Refined (both)", scale=SPACING)
    panel = lfp.SuspectScorePanel(viewer, "Refined", image, SPACING, (0.0, 120.0),
                                  "samp", None, models_root=models)
    panel.w_processes.value = 0
    yield panel, viewer, labels, work
    viewer.close()


def test_suspect_panel_lists_models_and_prefers_the_refined_layer(napari_panel):
    panel, viewer, labels, work = napari_panel
    assert list(panel.w_model.options) == ["m_b", "m_a"]
    assert panel.w_layer.value == "Refined (both)"
    assert "split" in panel.model_note.value and "gate passed" in panel.model_note.value
    assert not panel.btn_score.disabled


def test_suspect_panel_scores_docks_and_replaces_the_navigator(napari_panel):
    panel, viewer, labels, work = napari_panel
    panel._score()
    assert panel.result is not None
    ledger = work / "label_ledger"
    assert panel.result.root.parent == ledger and panel.result.root.is_file()
    assert (ledger / "samp_suspects.csv").is_file()
    docks = viewer.window._dock_widgets
    assert "Suspects" in docks
    first = panel.navigator
    assert first.current() == int(panel.result.suspects["label_id"].iloc[0])
    panel._score()
    assert panel.navigator is not first
    assert list(viewer.window._dock_widgets).count("Suspects") == 1
    assert len([x for x in viewer.layers if x.name == "suspects"]) == 1


def test_scored_suspects_are_found_for_ds_export(napari_panel, persisted):
    import label_layers
    import label_lineage as ll
    import label_repair_panel as lrp

    panel, viewer, labels, work = napari_panel
    panel._score()
    export = label_layers.ExportPanel(viewer, SPACING, "samp")
    export.w_layer.value = "Refined (both)"
    path = export.export()                               # into E's results folder
    assert path.parent == work / "E_nuclear_segmentation"
    # what E+_repair_labels's "top suspects" looks for
    suspects, record = lrp.find_suspects(path, ll.labels_sha1(labels))
    assert record["sha1"] == panel.result.sha1
    assert len(suspects) == len(panel.result.suspects)
    assert not any(persisted.iterdir())


def test_scoring_without_flows_says_cellpose_features_are_missing(
        napari_panel, tmp_path, capsys):
    panel, viewer, labels, work = napari_panel
    assert panel.flows_path is None
    panel._score()
    assert "Cellpose features are missing" in capsys.readouterr().out
    flows = tmp_path / "samp_flows_checkpoint.npz"
    np.savez(flows, cellprob=np.ones(labels.shape, np.float32),
             dP=np.zeros((3,) + labels.shape, np.float32))
    panel.flows_path = flows
    panel._score()
    assert "Cellpose features are missing" not in capsys.readouterr().out


def test_suspect_panel_without_crop_repair_leaves_add_disabled_with_a_hint(
        napari_panel):
    panel, *_ = napari_panel
    panel._score()
    assert not panel.navigator.add_button.isEnabled()
    assert "crop repair" in panel.navigator.add_button.toolTip().lower()


def test_suspect_panel_wires_the_open_crop_repair_selection(napari_panel, tmp_path):
    import repair_widget as rw

    panel, viewer, labels, work = napari_panel
    crop = rw.create_crop_repair_widget(
        viewer, panel.image, labels, SPACING, output_dir=tmp_path / "crops",
        source_range=(0.0, 120.0))
    panel._score()
    nav = panel.navigator
    assert nav.add_button.isEnabled()
    nav.add_button.click()
    nav.next_button.click()
    nav.add_button.click()
    nav.add_button.click()                               # twice: still once
    ids = list(panel.result.suspects["label_id"])        # no random place in 2
    assert crop.selected_labels == [nav._order["label_id"].iloc[0],
                                    nav._order["label_id"].iloc[1]]
    assert set(crop.selected_labels) <= set(ids)


def test_suspect_panel_errors_do_not_escape_the_handler(napari_panel):
    import morphisto_widgets as mw

    panel, viewer, labels, work = napari_panel
    viewer.layers.remove("Refined (both)")
    viewer.layers.remove("Segmentation")
    panel.w_layer.value = None
    with pytest.raises(RuntimeError, match="labels layer"):
        panel._score()
    safe = mw.handler(panel.out)(panel._score)           # what the button runs
    safe()                                               # prints, never raises
    assert panel.navigator is None


def test_suspect_panel_checks_the_layer_shape(napari_panel):
    panel, viewer, labels, work = napari_panel
    viewer.add_labels(np.zeros((2, 5, 5), np.int32), name="small")
    panel.w_layer.value = "small"
    with pytest.raises(RuntimeError, match="shape"):
        panel._score()


def test_suspect_panel_without_a_model_says_so_and_disables_score(tmp_path):
    import os

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    napari = pytest.importorskip("napari")
    pytest.importorskip("ipywidgets")
    labels, image = _blocks()
    viewer = napari.Viewer(show=False)
    try:
        viewer.add_labels(labels, name="Segmentation", scale=SPACING)
        panel = lfp.SuspectScorePanel(viewer, "Refined", image, SPACING,
                                      (0.0, 120.0), "samp",
                                      models_root=tmp_path / "none")
        assert panel.btn_score.disabled
        assert "no model found" in panel.model_note.value
        with pytest.raises(RuntimeError, match="no model"):
            panel._score()
    finally:
        viewer.close()


def test_suspect_panel_range_from_the_original(napari_panel, tmp_path, monkeypatch):
    import normalization

    panel, *_ = napari_panel
    panel.lowhigh = None
    panel.range_from = (tmp_path / "orig.tif", 2)
    seen = {}

    def fake(path, channel, volume=None, **kwargs):
        seen.update(path=path, channel=channel, volume=volume)
        return {"lowhigh": [3.0, 77.0]}

    monkeypatch.setattr(normalization, "dataset_range", fake)
    assert panel._tissue_range() == (3.0, 77.0)
    assert seen["channel"] == 2 and seen["volume"] is panel.image
    panel.range_from = None
    low, high = panel._tissue_range()
    assert high > low


def test_missing_flows_file_is_ignored(tmp_path):
    import os

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    napari = pytest.importorskip("napari")
    pytest.importorskip("ipywidgets")
    labels, image = _blocks()
    viewer = napari.Viewer(show=False)
    try:
        viewer.add_labels(labels, name="Segmentation", scale=SPACING)
        panel = lfp.SuspectScorePanel(viewer, "Refined", image, SPACING,
                                      (0.0, 120.0), "s", tmp_path / "gone.npz",
                                      models_root=tmp_path)
        assert panel.flows_path is None
    finally:
        viewer.close()
