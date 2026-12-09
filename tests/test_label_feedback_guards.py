"""Lineage sidecars must stay invisible to the readers of the label folders."""
import sys
from pathlib import Path

_root = Path(__file__).resolve().parent.parent
for _p in (str(_root / "src"), str(_root)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import label_lineage  # noqa: E402,F401
import segmentation_inputs  # noqa: E402
import tissue_mask  # noqa: E402


def test_lineage_files_are_not_picked_up(tmp_path):
    (tmp_path / "x_repaired_nuclei.tif").write_bytes(b"t")
    (tmp_path / "x_classification.csv").write_text("label\n")
    (tmp_path / "x_tissue_mask.json").write_text("{}")
    csv = tmp_path / "x_classification.csv"

    before = (segmentation_inputs.latest_inputs([tmp_path]),
              tissue_mask.find_record(csv))
    (tmp_path / "x_repaired_nuclei_lineage.json").write_text("{}")
    (tmp_path / "x_classification_lineage.json").write_text("{}")
    after = (segmentation_inputs.latest_inputs([tmp_path]),
             tissue_mask.find_record(csv))

    assert before == after
    assert before[0][0] == tmp_path / "x_repaired_nuclei.tif"
    assert before[1] == tmp_path / "x_tissue_mask.json"


def test_e_export_identical_when_lineage_fails(tmp_path, monkeypatch):
    import os
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    import numpy as np
    import pytest
    napari = pytest.importorskip("napari")
    pytest.importorskip("ipywidgets")
    import label_layers
    import workspace

    import json

    work = tmp_path / "work"                     # the persisted workspace
    work.mkdir()
    config = tmp_path / "workspace.json"
    config.write_text(json.dumps({"working_directory": str(work)}))
    monkeypatch.setattr(workspace, "_CONFIG_PATH", config)
    monkeypatch.setattr(label_layers.time, "strftime", lambda fmt: "20260101_000000")
    labels = np.zeros((6, 12, 12), np.uint16)
    labels[1:3, 2:6, 2:6] = 1
    labels[3:5, 7:11, 7:11] = 2

    def run(folder):
        viewer = napari.Viewer(show=False)
        try:
            viewer.add_labels(labels, name="Segmentation")
            viewer.add_labels(labels * 2, name=label_layers.REPAIRED,
                              metadata={"repaired_from": "Segmentation"})
            panel = label_layers.ExportPanel(viewer, (0.5, 0.25, 0.25), "s")
            panel.w_layer.value = label_layers.REPAIRED
            folder.mkdir()
            path = panel.export(folder)
            return path, path.read_bytes(), panel.centroids_path.read_bytes()
        finally:
            viewer.close()

    def boom(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(label_layers.ExportPanel, "_record_lineage",
                        lambda self, *a, **k: None)
    plain = run(tmp_path / "plain")
    monkeypatch.undo()
    monkeypatch.setattr(workspace, "_CONFIG_PATH", config)
    monkeypatch.setattr(label_layers.time, "strftime", lambda fmt: "20260101_000000")
    monkeypatch.setattr(label_lineage, "write", boom)
    monkeypatch.setattr(label_lineage, "save_root", boom)
    failing = run(tmp_path / "failing")

    assert failing[0].name == plain[0].name
    assert failing[1:] == plain[1:]
    assert not any(work.iterdir())


# --- Task 3: masks before the repair ---------------------------------------

def _fake_widget(tmp_path):
    """RepairWidget commit logic without Qt: only the methods it calls."""
    from types import SimpleNamespace

    import numpy as np
    import repair_widget as rw

    source = np.zeros((6, 40, 40), np.uint16)
    source[1:5, 5:15, 5:15] = 1
    source[1:5, 20:30, 20:30] = 2
    repaired = source.copy()
    repaired[repaired == 2] = 0                      # the repair
    layers = {"Segmentation": SimpleNamespace(data=source),
              "Repaired Segmentation": SimpleNamespace(data=repaired)}
    crops = tmp_path / "crops"
    crops.mkdir(exist_ok=True)
    widget = SimpleNamespace(
        viewer=SimpleNamespace(layers=layers), scale=(0.3, 0.116, 0.116),
        labels_layer_name="Segmentation", training_dir=crops,
        image_data=np.arange(source.size, dtype=np.uint16).reshape(source.shape),
        source="vol (uint16)", source_range=(1.0, 99.0), origin_zyx=(0, 0, 0),
        source_path=None, _last_repair_labels=[2], _commit_count=0,
        commit_label=SimpleNamespace(setText=lambda text: None),
        _last_repair_region=(1, 5, 20, 30, 20, 30), _paint_label_id=None,
        _log=lambda message: None)
    widget._compute_crop_bounds = lambda: (repaired, (1, 6, 0, 40, 0, 40), None)
    for method in ("_on_commit", "_write_before_masks", "_source_layer_name"):
        setattr(widget, method, getattr(rw.RepairWidget, method).__get__(widget))
    return widget, source, repaired


def _freeze_time(monkeypatch):
    import datetime as dt
    import repair_widget as rw

    class Frozen(dt.datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(2026, 1, 1, 12, 0, 0)

    monkeypatch.setattr(rw, "datetime", Frozen)


def test_commit_writes_before_masks_from_the_source_layer(tmp_path, monkeypatch):
    import numpy as np
    import tifffile
    import crop_merge

    _freeze_time(monkeypatch)
    widget, source, repaired = _fake_widget(tmp_path)
    widget._on_commit()
    [masks] = widget.training_dir.glob("*_masks.tif")
    name = masks.name[:-len("_masks.tif")]
    before = tifffile.imread(crop_merge.before_path(widget.training_dir, name))
    after = tifffile.imread(masks)
    np.testing.assert_array_equal(before, source[1:6])
    np.testing.assert_array_equal(after, repaired[1:6])
    assert not np.array_equal(before, after)


def test_commit_before_masks_from_the_layer_the_repair_copied(tmp_path, monkeypatch):
    """The Repaired layer records the layer it was copied from; the before
    masks come from that one, whichever layer is picked now."""
    from types import SimpleNamespace

    import numpy as np
    import tifffile
    import crop_merge

    _freeze_time(monkeypatch)
    widget, source, repaired = _fake_widget(tmp_path)
    refined = source.copy()
    refined[1:5, 20:30, 20:30] = 7                   # its own id for nucleus 2
    layers = widget.viewer.layers
    layers["Refined (both)"] = SimpleNamespace(data=refined)
    layers["Repaired Segmentation"].metadata = {"repaired_from": "Refined (both)"}
    assert widget.labels_layer_name == "Segmentation"      # picked now
    widget._on_commit()
    [masks] = widget.training_dir.glob("*_masks.tif")
    name = masks.name[:-len("_masks.tif")]
    before = tifffile.imread(crop_merge.before_path(widget.training_dir, name))
    np.testing.assert_array_equal(before, refined[1:6])


def test_commit_meta_has_voxel_um(tmp_path, monkeypatch):
    import json

    _freeze_time(monkeypatch)
    widget, _, _ = _fake_widget(tmp_path)
    widget._on_commit()
    [meta] = widget.training_dir.glob("*_meta.json")
    assert json.loads(meta.read_text())["voxel_um"] == [0.3, 0.116, 0.116]


def test_commit_identical_when_before_fails(tmp_path, monkeypatch, caplog):
    import json
    import crop_merge

    _freeze_time(monkeypatch)

    def run(folder):
        widget, _, _ = _fake_widget(folder)
        widget._on_commit()
        files = {p.name: p.read_bytes() for p in widget.training_dir.glob("repair_*")}
        meta_name = next(n for n in files if n.endswith("_meta.json"))
        meta = json.loads(files.pop(meta_name))
        for key in ("voxel_um", "host", "created"):
            meta.pop(key)
        return files, meta, widget._commit_count

    (tmp_path / "ok").mkdir()
    (tmp_path / "bad").mkdir()
    plain = run(tmp_path / "ok")

    def boom(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(crop_merge, "before_path", boom)
    failing = run(tmp_path / "bad")
    assert failing == plain
    assert "not written" in caplog.text
    assert not (tmp_path / "bad" / "crops" / "before_repair").exists()


def _batch_for_import(tmp_path):
    import json
    import numpy as np
    import ipad_batches as ib

    sys.path.insert(0, str(_root / "ipad_repair" / "py"))
    import repair_core as rc

    img = np.random.default_rng(0).integers(0, 5, (8, 300, 300)).astype(np.uint16)
    labels = np.zeros(img.shape, np.uint16)
    labels[2:6, 100:120, 100:120] = 1
    folder = ib.export_batch(img, labels, [1], {"source": "v (uint16)", "source_path": "D:/v.ims", "source_range": (1.0, 9.0)},
                             (0.3, 0.116, 0.116), exchange_dir=tmp_path / "exchange")
    info = json.loads((folder / ib.BATCH_FILE).read_text())
    w = info["crops"][0]
    session = rc.Session(folder / "crops" / f"{w['name']}_img.tif",
                         folder / "crops" / f"{w['name']}_masks.tif", w, info)
    session.commit(folder / "repaired", now="2026-10-12T15:00:00")
    return tmp_path / "exchange"


def _tree(folder, skip=()):
    return {str(p.relative_to(folder)): p.read_bytes()
            for p in sorted(folder.rglob("*")) if p.is_file()
            and not any(s in p.parts for s in skip)}


def test_import_and_merge_identical_when_before_fails(tmp_path, monkeypatch, caplog):
    import shutil
    import numpy as np
    import crop_merge
    import ipad_batches as ib

    def boom(*args, **kwargs):
        raise OSError("disk full")

    exchange = _batch_for_import(tmp_path)
    ok_target, bad_target = tmp_path / "ok", tmp_path / "bad"
    plain = ib.import_repaired(exchange, ok_target, apply=True)
    assert any(ok_target.joinpath("before_repair").glob("*_masks.tif"))
    with monkeypatch.context() as m:
        m.setattr(crop_merge, "before_path", boom)
        failing = ib.import_repaired(exchange, bad_target, apply=True)
    assert failing == plain
    assert _tree(bad_target) == _tree(ok_target, skip=("before_repair",))
    assert "not written" in caplog.text

    away = tmp_path / "away"
    away.mkdir()
    for p in ok_target.glob("repair_*"):
        shutil.copyfile(p, away / p.name)
    name = next(away.glob("*_img.tif")).name[:-len("_img.tif")]
    crop_merge.write_before_masks(away, name, np.ones((2, 4, 4), np.uint16))
    merged_ok, merged_bad = tmp_path / "m_ok", tmp_path / "m_bad"
    report_ok = crop_merge.merge_repair_crops(away, merged_ok, apply=True)
    with monkeypatch.context() as m:
        m.setattr(crop_merge, "before_path", boom)
        report_bad = crop_merge.merge_repair_crops(away, merged_bad, apply=True)
    assert report_bad == report_ok
    assert _tree(merged_bad) == _tree(merged_ok, skip=("before_repair",))
    assert crop_merge.before_path(merged_ok, name).exists()


def test_crop_readers_ignore_before_repair(tmp_path):
    """Every reader of a crops folder sees the same with before_repair/ present."""
    import numpy as np
    import tifffile
    import crop_merge
    import crop_training as ct
    import ipad_batches as ib

    def make(folder, with_before):
        folder.mkdir()
        rng = np.random.default_rng(1)
        for k in range(3):
            masks = np.zeros((6, 48, 48), np.uint16)
            masks[1:5, 5:15, 5:15] = 1
            masks[1:5, 25:40, 25:40] = 2
            img = (rng.random((6, 48, 48)) * 50).astype(np.uint16) + masks * 20
            tifffile.imwrite(folder / f"repair_2026_{k}_img.tif", img)
            tifffile.imwrite(folder / f"repair_2026_{k}_masks.tif", masks)
            (folder / f"repair_2026_{k}_labels.tif").write_bytes(b"x")
            if with_before:
                crop_merge.write_before_masks(folder, f"repair_2026_{k}", masks * 2)

    plain, with_before = tmp_path / "plain", tmp_path / "with"
    make(plain, False)
    make(with_before, True)
    assert (with_before / "before_repair").is_dir()

    def readers(folder, out):
        cycler = object.__new__(ct.CropCycler)           # _find_crops: *_img.tif glob
        cycler.crops_dir = folder
        rows = ct.survey_repair_crops(folder)            # *_img.tif glob
        _, _, n_train, n_test = ct.prepare_repair_crops_for_training(
            folder, out, min_masks_per_slice=1, min_z_spacing=1)   # glob + clearing
        prepared = sorted(str(p.relative_to(out)) for p in out.rglob("*") if p.is_file())
        merge = crop_merge.merge_repair_crops(folder, out / "merged")
        return ([(a.name, b.name) for a, b in cycler._find_crops()],
                [{k: v for k, v in r.items()} for r in rows],
                (n_train, n_test, prepared), merge)

    a = readers(plain, tmp_path / "out_a")
    b = readers(with_before, tmp_path / "out_b")
    assert a[0] == b[0] and a[2] == b[2] and a[3] == b[3]
    assert [r["name"] for r in a[1]] == [r["name"] for r in b[1]]
    assert a[2][0] > 0
    assert not any("before" in n for n in a[2][2])

    # the clearing loop of prepare_focused_training_data is not recursive
    out = tmp_path / "focused"
    (out / "before_repair").mkdir(parents=True)
    (out / "before_repair" / "k_masks.tif").write_bytes(b"x")
    (out / "stale.tif").write_bytes(b"x")
    ct.prepare_focused_training_data(tmp_path / "empty", out)
    assert [p.name for p in out.rglob("*.tif")] == ["k_masks.tif"]

    exchange = _batch_for_import(tmp_path / "ex")
    listed = ib.list_batches(exchange)
    (listed[0]["folder"] / "repaired" / "before_repair").mkdir()
    (listed[0]["folder"] / "repaired" / "before_repair" / "z_masks.tif").write_bytes(b"x")
    assert ib.list_batches(exchange) == listed


def test_crop_selector_rows_ignore_before_repair(tmp_path):
    import numpy as np
    import pytest
    import tifffile
    import crop_merge

    widgets = pytest.importorskip("ipywidgets")
    pytest.importorskip("napari")
    from crop_selection_widget import CropSelector

    def rows(folder, with_before):
        folder.mkdir()
        masks = np.zeros((6, 48, 48), np.uint16)
        masks[1:5, 5:15, 5:15] = 1
        masks[1:5, 25:40, 25:40] = 2
        tifffile.imwrite(folder / "repair_2026_c_img.tif", (masks * 20 + 3).astype(np.uint16))
        tifffile.imwrite(folder / "repair_2026_c_masks.tif", masks)
        if with_before:
            crop_merge.write_before_masks(folder, "repair_2026_c", masks * 2)
        sel = CropSelector(folder, widgets.IntSlider(value=2), widgets.IntSlider(value=1))
        return [r["name"] for r in sel.rows], sel.ranges

    assert rows(tmp_path / "a", False) == rows(tmp_path / "b", True)


def _e_notebook_cells():
    import json
    nb = json.loads((_root / "notebooks" / "morphisto" / "F_nuclear_classification.ipynb")
                    .read_text(encoding="utf-8"))
    return ["".join(cell["source"]) for cell in nb["cells"]]


def test_f_notebook_hooks():
    # found by content: the export's writer is classifier_export's (house
    # standard: the EXPORT part is a morphisto_io.ExportPanel)
    import inspect
    import re
    import classifier_export

    cells = _e_notebook_cells()
    [export] = [s for s in cells if "ClassificationExport(" in s]
    [setup] = [s for s in cells if "= InteractiveCellClassifier(" in s]
    [size] = [s for s in cells if "removals.add('size_filter'" in s]
    write = inspect.getsource(classifier_export.ClassificationExport.write)

    hook = write.index("write_e_export")
    for pattern in (r"imwrite\(", r"\.to_csv\(", r"joblib\.dump\(", r"save_pool\(",
                    r"save_record\(", r"\.export_\w+"):
        assert re.search(pattern, write), pattern
        for match in re.finditer(pattern, write):
            assert match.start() < hook, pattern
    assert write.rindex("write_e_export") > write.rindex("imwrite(")
    assert "label_tiff_dtype(repaired_labels)" in write
    assert export.index("update_status('Export complete'") > export.index("exporter.write(")
    assert "removals=globals().get('removals')" in export

    assert "classifier.id_floor" in setup
    assert "label_lineage.Removals()" in setup

    at = size.index("removals.add('size_filter'")
    assert size.rindex("try:", 0, at) > size.index("def _delete")
    assert "except" in size[at:]


def test_g_export_identical_when_lineage_fails(tmp_path, monkeypatch):
    import numpy as np
    import nucleus_record

    labels = np.zeros((6, 12, 12), np.int32)    # 6 planes: not taken for RGB(A)
    labels[1:3, 2:6, 2:6] = 1
    labels[1:3, 7:11, 7:11] = 2
    source = tmp_path / "in_repaired_nuclei.tif"

    def run(folder):
        record = nucleus_record.NucleusRecord(labels, None, (2.0, 0.5, 0.5),
                                              id_floor=9, source_path=source)
        record.set_class([1], "positive")
        paths = record.export(folder, "s")
        return {k: (p.name, p.read_bytes()) for k, p in paths.items()}

    def boom(*args, **kwargs):
        raise OSError("disk full")

    plain = run(tmp_path / "plain")
    monkeypatch.setattr(label_lineage, "write", boom)
    failing = run(tmp_path / "failing")
    assert failing == plain
    assert not label_lineage.lineage_path(tmp_path / "failing" / "s_repaired_nuclei.tif"
                                          ).exists()


def test_g_notebook_passes_id_floor():
    import json
    nb = json.loads((_root / "notebooks" / "morphisto" / "G_cell_segmentation.ipynb")
                    .read_text(encoding="utf-8"))
    # found by content: sections inserted elsewhere in G move the indices
    cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    calling = [text for text in cells if "NucleusRecord(" in text]
    assert len(calling) == 3                       # Load, Resume, Export
    for text in calling:
        start = text.index("NucleusRecord(")
        call = text[start:start + 400]
        assert "id_floor=label_lineage.id_floor_of(" in call
        assert "source_path=" in call
        assert "import label_lineage" in text


# --- Task 14: the Suspect labels cell of notebook E --------------------------

def _d_notebook_cells(name="E_nuclear_segmentation"):
    import json
    nb = json.loads((_root / "notebooks" / "morphisto" / f"{name}.ipynb")
                    .read_text(encoding="utf-8"))
    return [(cell["cell_type"], "".join(cell["source"])) for cell in nb["cells"]]


def _bound_names(source):
    import ast
    tree = ast.parse(source)
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            names.add(node.id)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            names.update((a.asname or a.name).split(".")[0] for a in node.names)
        elif isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            names.add(node.name)
    return names, tree


def test_review_and_repair_live_in_e_plus_only():
    """E segments, exports and trains; refining, reviewing and repairing the
    labels is E+ (2026-12-09)."""
    d_code = "\n".join(t for k, t in _d_notebook_cells() if k == "code")
    for gone in ("RefinementPanel(", "SuspectScorePanel(", "create_repair_widget",
                 "create_crop_repair_widget", "repair_provenance"):
        assert gone not in d_code, gone
    plus = "\n".join(t for k, t in _d_notebook_cells("E+_repair_labels") if k == "code")
    for call in ("RepairPanel(crops_dir)", "RefinementPanel(", "ChecksPanel(repair)",
                 "suspects_panel(repair)", "RepairStartPanel(repair)",
                 "LabelsExport(repair)", "IpadExportPanel(", "DeleteCropsPanel("):
        assert call in plus, call


def test_e_plus_runs_without_the_suspects_option():
    """The Suspects step of E+ is an OPTION: no other cell reads a name only
    it defines, so E+ runs the same with the cell skipped."""
    import ast

    cells = _d_notebook_cells("E+_repair_labels")
    [index] = [i for i, (kind, text) in enumerate(cells)
               if kind == "code" and "suspects_panel(" in text]
    assert cells[index - 1][0] == "markdown"
    assert ">OPTION</span>Suspects" in cells[index - 1][1]
    own, tree = _bound_names(cells[index][1])
    assert not [n for n in ast.walk(tree)
                if isinstance(n, (ast.FunctionDef, ast.ClassDef))]
    elsewhere = set()
    reads = set()
    for i, (kind, text) in enumerate(cells):
        if kind != "code" or i == index:
            continue
        try:
            bound, other = _bound_names(text)
        except SyntaxError:                                # magics
            continue
        elsewhere |= bound
        reads |= {n.id for n in ast.walk(other)
                  if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
    only_here = own - elsewhere
    assert "suspects" in only_here
    assert not only_here & reads, only_here & reads


def test_f_load_cell_uses_the_module_loader():
    import json

    nb = json.loads(
        (_root / "notebooks" / "morphisto" / "F_nuclear_classification.ipynb").read_text(
            encoding="utf-8"
        )
    )
    cells = ["".join(c["source"]) for c in nb["cells"]]
    # the cell under the 'Load saved session' step (house standard: the
    # heading is the step's, no <h4> in the widget)
    loaders = [s for s in cells if "classifier.restore_session(" in s]
    assert len(loaders) == 1
    assert "interactive_classifier.load_classes_csv(classifier, " in loaders[0]
    assert "def _load_csv" not in loaders[0]
