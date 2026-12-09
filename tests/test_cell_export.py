"""
tests/test_cell_export.py
Notebook G's export (src/cell_export.py) through the shared export panel:
the files and their names (an addition before the endings H, I and G find
them by), what is written, the question before anything is replaced, the
dots of the Dots box of this sample only.
"""

from __future__ import annotations

import builtins
import sys
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import tifffile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import cell_export as ce  # noqa: E402
import morphisto_io as mio  # noqa: E402
import morphology_inputs  # noqa: E402
import nucleus_record as nr  # noqa: E402
import segmentation_inputs  # noqa: E402

SPACING = (2.0, 0.5, 0.5)
T = datetime(2026, 12, 8, 14, 30)


class _Now(datetime):
    @classmethod
    def now(cls, tz=None):
        return T


@pytest.fixture(autouse=True)
def fixed_time(monkeypatch):
    monkeypatch.setattr(ce, "datetime", _Now)
    import morphisto_audit
    monkeypatch.setattr(morphisto_audit, "_CURRENT_AUDIT", None)   # no run record
    for name in ("OUTPUT_DIR", "MORPHISTO_AUDIT_DIR"):
        monkeypatch.delattr(builtins, name, raising=False)


class _Layers(list):
    def __getitem__(self, key):
        if isinstance(key, str):
            return next(layer for layer in self if layer.name == key)
        return super().__getitem__(key)


def _scene():
    nuclei = np.zeros((3, 10, 10), np.int32)
    nuclei[1, 1:3, 1:3], nuclei[1, 6:8, 6:8] = 1, 2
    cells = np.zeros_like(nuclei)
    cells[:, :5, :5], cells[:, 5:, 5:] = 1, 2
    table = pd.DataFrame({"label_id": [1, 2], "class": ["positive", "positive"]})
    record = nr.NucleusRecord(nuclei, table, SPACING)
    viewer = SimpleNamespace(layers=_Layers([SimpleNamespace(name="cell_labels",
                                                             data=cells)]))
    return {"viewer": viewer, "nuclei_record": record, "nuclei_labels": nuclei,
            "voxel_spacing": SPACING}


def _panel(ns, out):
    job = ce.CellExport(ns, out, "S1")
    return job, job.attach(mio.ExportPanel(
        plan=job.plan, write=job.write, options=[job.dots], settings=job.settings,
        suggestion=job.suggestion))


def test_names_keep_the_endings_the_later_steps_look_for(tmp_path):
    out = tmp_path / "G_cell_segmentation"
    plain = ce.export_paths(out, "S1")
    assert {k: p.name for k, p in plain.items()} == {
        "cells": "S1_mac-labels.tif", "features": "S1_mac-features.csv",
        "nuclei": "S1_20261208_1430_repaired_nuclei.tif",
        "classification": "S1_20261208_1430_classification.csv",
        "log": "S1_20261208_1430_review_log.csv"}
    added = ce.export_paths(out, "S1", " v2 ", dots=True)
    assert {k: p.name for k, p in added.items()} == {
        "cells": "S1_v2_mac-labels.tif", "features": "S1_v2_mac-features.csv",
        "nuclei": "S1_20261208_1430_v2_repaired_nuclei.tif",
        "classification": "S1_20261208_1430_v2_classification.csv",
        "log": "S1_20261208_1430_v2_review_log.csv",
        "dots": "S1_20261208_1430_v2_dots.csv",
        "cell_dots": "S1_20261208_1430_v2_cell_dots.csv",
        "pool": "S1_20261208_1430_v2_dot_pool.json"}
    out.mkdir()
    for p in added.values():
        p.write_text("x")
    # G's Load data and I find the nuclei pair, H and I the cells
    assert segmentation_inputs.latest_inputs([out]) == (added["nuclei"],
                                                        added["classification"])
    found = morphology_inputs.latest_segmentation(tmp_path)
    assert found.labels == added["cells"] and found.features == added["features"]


def test_image_stem():
    assert ce.image_stem({"ims_path": Path("D:/d/S1.ims")}) == "S1"
    reload = {"ims_file": SimpleNamespace(value="D:/d/S2.ims")}
    assert ce.image_stem({"ims_path": Path(""), "reload_widgets": reload}) == "S2"
    assert ce.image_stem({"nuclei_path": Path("D:/d/S3_nuclei_labels.tif")}) == "S3"
    assert ce.image_stem({}) == "segmentation"


def test_export_writes_the_files_and_asks_before_replacing(tmp_path):
    out = tmp_path / "G_cell_segmentation"
    ns = _scene()
    ns["viewer"].layers.clear()
    job, panel = _panel(ns, out)
    with pytest.raises(ValueError, match="No cells"):
        job.plan("")
    panel.refresh()
    assert "No cells" in panel.files.value
    ns["viewer"].layers.append(SimpleNamespace(name="cell_labels", data=np.zeros(1)))
    edited = _scene()["viewer"].layers[0].data.copy()
    ns["viewer"].layers.append(SimpleNamespace(name="cell_labels_edited", data=edited))
    assert not job.dots.value                                   # no Dots box

    panel.export()                                              # nothing exists: written
    assert set(panel.written) == {"cells", "features", "nuclei", "classification", "log"}
    cells = tifffile.imread(out / "S1_mac-labels.tif")
    assert cells.dtype == np.uint16 and np.array_equal(cells, edited)   # the review's
    features = pd.read_csv(out / "S1_mac-features.csv")
    assert len(features) == 2 and features["nuclear_voxels"].notna().all()
    assert ns["cell_labels"] is edited and len(ns["features_df"]) == 2
    assert pd.read_csv(out / "S1_20261208_1430_classification.csv")["label_id"].tolist() \
        == [1, 2]

    panel.export()                                              # exists now: asks
    assert panel.ask.box.layout.display != "none" and panel.ask.w_add.value == "new"
    panel.ask.write_new()
    assert (out / "S1_new_mac-labels.tif").exists()
    assert (out / "S1_20261208_1430_new_repaired_nuclei.tif").exists()
    panel.export()
    assert panel.ask.w_add.value == "new-2"     # free under G's names, not with_addition's

    # an addition typed into the question that names existing files: refused
    before = (out / "S1_new_mac-labels.tif").stat().st_mtime_ns
    panel.ask.w_add.value = "new"
    panel.ask.btn_new.click()                                   # as in the notebook
    assert (out / "S1_new_mac-labels.tif").stat().st_mtime_ns == before
    assert panel.ask.btn_new.button_style == "danger"           # the error shows
    with pytest.raises(FileExistsError):
        job.write(ce.export_paths(out, "S1", "new"))

    edited[0, 0, 0] = 0                                         # another review edit
    panel.export()
    panel.ask.overwrite()                                       # asked about: replaced
    assert tifffile.imread(out / "S1_mac-labels.tif")[0, 0, 0] == 0
    settings = job.settings()
    assert settings["image"] == "S1" and settings["cells"] == "cell_labels_edited"
    assert settings["nucleus_edits"] == 0 and settings["dots"] is False


def test_small_label_merges_make_the_nuclei_negative(tmp_path):
    ns = _scene()
    ns["reviewer"] = SimpleNamespace(get_merge_log=lambda: [(1, 2), (9, 2)])
    job = ce.CellExport(ns, tmp_path, "S1")
    paths = job.write(job.plan(""))
    assert paths == {}                                          # no lineage: no source
    record = ns["nuclei_record"]
    assert record.class_of(1) == "negative" and record.class_of(2) == "positive"
    table = pd.read_csv(tmp_path / "S1_20261208_1430_classification.csv")
    assert table.set_index("label_id").loc[1, "class"] == "negative"
    assert len(pd.read_csv(tmp_path / "S1_20261208_1430_review_log.csv")) == 1


class _DotsBox:
    def __init__(self, stem="S1", trained=True):
        self.stem, self.model = stem, object() if trained else None
        self.export_note, self.calls = "", []

    def belongs_to(self, stem, shape):
        return stem == self.stem and tuple(shape) == (3, 10, 10)

    def export(self, out_dir, prefix, cells, nuclei, record=None, paths=None):
        self.calls.append((cells, nuclei, record, paths))
        for p in paths.values():
            Path(p).write_text("x")
        return paths


def test_the_dots_of_this_sample_once_trained(tmp_path):
    ns = _scene()
    ns["dots_box"] = _DotsBox(trained=False)
    job = ce.CellExport(ns, tmp_path / "G_cell_segmentation", "S1")
    assert job.dots.value                                       # a Dots box: ticked
    with pytest.raises(ValueError, match="not trained"):
        job.plan("")
    ns["dots_box"] = _DotsBox(stem="S7")
    with pytest.raises(ValueError, match="another sample"):
        job.plan("")
    job.dots.value = False
    assert "cell_dots" not in job.plan("")                      # unticked: no dots
    job.dots.value = True
    ns["dots_box"] = box = _DotsBox()
    paths = job.plan("")
    assert paths["cell_dots"].name == "S1_20261208_1430_cell_dots.csv"
    job.write(paths)
    (cells, nuclei, record, dot_paths), = box.calls
    assert nuclei is ns["nuclei_record"].labels and record is None    # no F record
    assert dot_paths == {k: paths[k] for k in ("dots", "cell_dots", "pool")}
    assert all(p.is_file() for p in paths.values())
