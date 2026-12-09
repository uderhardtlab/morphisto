"""Notebook F's export (src/classifier_export.py): the names G and I find by
pattern, an addition to them in the prefix, the files one export writes."""
import json
import os
import sys
from datetime import datetime
from pathlib import Path

_root = Path(__file__).resolve().parent.parent
for _p in (str(_root / "src"), str(_root)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np  # noqa: E402
import numpy.testing as npt  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402
import tifffile  # noqa: E402

import classifier_export as ce  # noqa: E402
import label_lineage  # noqa: E402
import segmentation_inputs  # noqa: E402
import tissue_mask  # noqa: E402
import training_pool  # noqa: E402
from interactive_classifier import (  # noqa: E402
    CLASS_NEGATIVE, CLASS_POSITIVE, ClassifierConfig, InteractiveCellClassifier,
)

T = datetime(2026, 12, 8, 14, 30)


@pytest.mark.parametrize("addition", ["", "v2"])
def test_names_keep_the_patterns_later_steps_read(tmp_path, addition):
    paths = ce.export_paths(tmp_path, "s1", addition, T, tissue=True)
    prefix = "s1_20261208_1430" + (f"_{addition}" if addition else "")
    assert paths["classification"].name == f"{prefix}_classification.csv"
    assert paths["repaired nuclei"].name == f"{prefix}_repaired_nuclei.tif"
    assert paths["model"].name == f"{prefix}_classifier.joblib"
    assert paths["training pool"].name == f"{prefix}{training_pool.POOL_SUFFIX}"
    assert paths["lineage"] == label_lineage.lineage_path(paths["repaired nuclei"])
    for p in paths.values():
        p.write_bytes(b"x")
    # G and I: the newest repaired nuclei with the classification beside them
    assert segmentation_inputs.latest_inputs([tmp_path]) == (
        paths["repaired nuclei"], paths["classification"])
    assert tissue_mask.find_record(paths["classification"]) == paths["tissue mask"]


def test_options_choose_the_files(tmp_path):
    assert set(ce.export_paths(tmp_path, "s", time=T)) == {
        "classification", "model", "training pool", "classified labels",
        "positive labels", "negative labels", "repaired nuclei", "lineage"}
    assert set(ce.export_paths(tmp_path, "s", time=T, separate=False, spheres=True,
                               pool=False, tissue=True)) == {
        "classification", "tissue mask", "model", "classified labels",
        "positive spheres", "negative spheres", "repaired nuclei", "lineage"}


def test_addition_goes_before_the_suffix(tmp_path):
    csv = tmp_path / "s_20261208_1430_classification.csv"
    assert ce.add_to_prefix(csv, "v 2").name == "s_20261208_1430_v-2_classification.csv"
    assert ce.add_to_prefix(csv, "") == csv
    lineage = tmp_path / "s_x_repaired_nuclei_lineage.json"
    assert ce.add_to_prefix(lineage, "b").name == "s_x_b_repaired_nuclei_lineage.json"
    assert ce.add_to_prefix(tmp_path / "other.txt", "b").name == "other_b.txt"
    assert ce.free_addition([csv], "new") == "new"
    csv.with_name("s_20261208_1430_new_classification.csv").write_text("x")
    assert ce.free_addition([csv], "new") == "new-2"


def test_panel_asks_with_the_addition_in_the_prefix(tmp_path):
    pytest.importorskip("ipywidgets")
    written = []

    def write(paths):
        for p in paths.values():
            p.write_text("x")
        written.append(paths)

    panel = ce.ExportPanel(lambda add: ce.export_paths(tmp_path, "s", add, T, pool=False),
                           write, suggestion="new")
    panel.export()                                  # nothing there yet: written
    assert len(written) == 1
    panel.export()                                  # every file exists: asked first
    assert len(written) == 1 and panel.ask.box.layout.display == "flex"
    assert panel.ask.w_add.value == "new"
    assert "s_20261208_1430_new_classification.csv" in panel.ask.result.value
    panel.ask.write_new()
    assert written[-1]["classification"].name == "s_20261208_1430_new_classification.csv"
    assert written[-1]["repaired nuclei"].name == "s_20261208_1430_new_repaired_nuclei.tif"
    panel.export()
    assert panel.ask.w_add.value == "new-2"         # 'new' is taken now
    panel.ask.w_add.value = "new"
    assert "exists too" in panel.ask.result.value and panel.ask.btn_new.disabled


class _Layer:
    def __init__(self, data):
        self.data = data

    def refresh(self):
        pass


class _Layers(dict):
    def remove(self, name):
        del self[name]


class _Viewer:
    def __init__(self, **layers):
        self.layers = _Layers(layers)


def _scene():
    labels = np.zeros((8, 30, 30), np.int32)
    for lid, (y, x) in enumerate([(6, 6), (6, 20), (20, 6), (20, 20)], 1):
        labels[2:6, y - 3:y + 3, x - 3:x + 3] = lid
    marker = np.random.default_rng(0).random(labels.shape).astype(np.float32)
    return labels, marker


def _classifier(nuclei, marker):
    return InteractiveCellClassifier(None, nuclei, {"int": marker}, (1.0, 1.0, 1.0),
                                     ClassifierConfig(min_samples_per_class=1))


def test_nothing_to_export_before_a_classification(tmp_path):
    labels, marker = _scene()
    export = ce.ClassificationExport(_classifier(labels.copy(), marker),
                                     _Viewer(nuclei=_Layer(labels.copy())), labels,
                                     tmp_path / "s_labels.tif", tmp_path)
    with pytest.raises(ValueError, match="nothing classified"):
        export.plan()


def test_export_writes_the_planned_files(tmp_path):
    labels, marker = _scene()
    nuclei = labels.copy()
    clf = _classifier(nuclei, marker)
    clf._annotations = {1: CLASS_POSITIVE, 2: CLASS_NEGATIVE}
    clf._predictions = {3: 0.8}                     # nucleus 4: unclassified
    viewer = _Viewer(nuclei=_Layer(nuclei))
    out = tmp_path / "F_nuclear_classification"
    out.mkdir()
    export = ce.ClassificationExport(clf, viewer, labels, tmp_path / "s1_nuclei.tif", out,
                                     removals=label_lineage.Removals())
    paths = export.plan("", T)
    assert paths["classification"].name == "s1_20261208_1430_classification.csv"
    assert "training pool" in paths and "tissue mask" not in paths
    assert export.write(paths) == {}
    assert [k for k, p in paths.items() if not p.exists()] == []

    # the unclassified nucleus: deleted from the napari layer, in place
    assert viewer.layers["nuclei"].data is nuclei and not (nuclei == 4).any()
    assert export.unclassified == [4]
    assert sorted(pd.read_csv(paths["classification"])["label_id"]) == [1, 2, 3]
    npt.assert_array_equal(tifffile.imread(paths["repaired nuclei"]), nuclei)
    assert segmentation_inputs.latest_inputs([out]) == (paths["repaired nuclei"],
                                                        paths["classification"])
    assert label_lineage.read(paths["repaired nuclei"])["input"] == str(
        tmp_path / "s1_nuclei.tif")
    settings = export.settings()
    json.dumps(settings)
    assert (settings["positive"], settings["negative"], settings["unclassified_deleted"]) == (
        2, 1, 1)
    assert export.results is not None and len(export.results) == 3
    assert os.path.getsize(paths["training pool"]) > 0
