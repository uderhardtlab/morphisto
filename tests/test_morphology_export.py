"""
tests/test_morphology_export.py
The EXPORT step of notebooks H and H v2 (src/morphology_export.py): every
file named before it is written, the choices followed, the names kept (I and
J read them), an addition in every name, and the export panel that asks
before replacing a file.
"""

from __future__ import annotations

import builtins
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import tifffile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import ipywidgets as widgets  # noqa: E402

import morphology_export as me  # noqa: E402


def _pipeline(v2=False):
    labels = np.zeros((2, 4, 4), np.uint16)
    labels[0, :2, :2], labels[1, 2:, 2:], labels[1, :2, 2:] = 3, 7, 9
    saved = []

    def save_anndata(path, results_df=None):
        Path(path).write_text("h5ad")
        saved.append(results_df)

    pipeline = SimpleNamespace(
        labels=labels, original_voxel_spacing=(2.0, 0.5, 0.5),
        get_label_ids=lambda: [3, 7, 9],
        combined_features=np.ones((3, 4)), spectral_features=np.ones((3, 2)),
        curvature_features=None, autoencoder_embeddings=np.zeros((3, 2)),
        pca_features=np.arange(6.0).reshape(3, 2), umap_features=np.ones((3, 2)),
        pca_model={"pca": 1}, umap_model=None,
        enrichment_results=None, spatial_gradients=None,
        conditional_autoencoder_model=None, save_anndata=save_anndata, saved=saved)
    if v2:
        pipeline.form_features = np.ones((3, 4))
        pipeline.autoencoder_config = {"latent_dim": 2}
        pipeline.save_autoencoder = lambda path: Path(path).write_text("ae") and Path(path)
    else:
        pipeline.autoencoder_model = None
    return pipeline


def _results():
    return pd.DataFrame({"label_id": [3, 7, 9], "cluster": [0, 1, 1],
                         "cluster_combined": [0, 1, 1], "cluster_ae": [1, 0, -1],
                         "concordant": [True, False, True], "hotspot": [-1, 0, 0]})


def _controller(**off):
    return SimpleNamespace(widgets={key: widgets.Checkbox(value=key not in off)
                                    for key, _ in me.OPTIONS})


def test_nothing_to_export_before_the_clusters(tmp_path):
    export = me.MorphologyExport(_controller(), lambda: tmp_path, lambda: _pipeline(),
                                 lambda: None)
    with pytest.raises(ValueError, match="nothing to export yet"):
        export.plan("")
    assert [box.description for box in export.options] == [d for _, d in me.OPTIONS]


def test_the_plan_names_every_file_and_follows_the_choices(tmp_path):
    pipeline, results = _pipeline(), _results()
    export = me.MorphologyExport(_controller(), lambda: tmp_path, lambda: pipeline,
                                 lambda: results)
    names = [p.name for p in export.plan("").values()]
    assert names[0] == "cell_morphology_results.csv"            # I and J read these
    assert names[-1] == "morphology_analysis.h5ad"
    assert names == [
        "cell_morphology_results.csv", "combined_features.csv", "spectral_features.csv",
        "autoencoder_embeddings.csv", "pca_features.csv", "umap_features.csv",
        "pca_model.pkl", "cluster_combined.tif", "cluster_ae.tif", "concordance.tif",
        "hotspot_labels.tif", "morphology_analysis.h5ad"]
    assert all(p.parent == tmp_path for p in export.plan("").values())
    assert [p.name for p in export.plan("v2").values()][0] == "cell_morphology_results_v2.csv"
    export.controller.widgets["export_features"].value = False
    export.controller.widgets["export_models"].value = False
    names = [p.name for p in export.plan("").values()]
    assert "spectral_features.csv" not in names and "pca_model.pkl" not in names
    assert export.settings()["export_features"] is False and export.settings()["cells"] == 3


def test_write_writes_exactly_the_planned_files(tmp_path):
    pipeline, results = _pipeline(), _results()
    pipeline.proximity = {"Blood vessel": {
        "cluster_ids": [0], "cell_distances": [1, 2, 3],
        "cluster_stats": {0: {"median_distance": 1.0, "mean_distance": 1.5, "z_score": 2.0,
                              "p_value": 0.01, "n_cells": 3}}}}
    export = me.MorphologyExport(_controller(), lambda: tmp_path, lambda: pipeline,
                                 lambda: results, proximity=lambda: pipeline.proximity)
    paths = export.plan("x")
    assert paths["proximity Blood vessel"].name == "proximity_blood_vessel_stats_x.csv"
    export.write(paths)
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(p.name for p in paths.values())
    table = pd.read_csv(paths["results"])
    assert list(table["label_id"]) == [3, 7, 9]
    pca = pd.read_csv(paths["PCA coordinates"])
    assert list(pca.columns) == ["label_id", "PC1", "PC2"]
    clusters = tifffile.imread(paths["volume: clusters (AE)"])
    assert clusters[0, 0, 0] == 2 and clusters[1, 3, 3] == 1    # value + 1
    assert clusters[1, 0, 3] == 0                                # -1: none
    concordance = tifffile.imread(paths["volume: concordance"])
    assert concordance[0, 0, 0] == 1 and concordance[1, 3, 3] == 2
    assert pipeline.saved[0] is results                          # the .h5ad holds the table


def test_h_v2_autoencoder_and_archetype_tables(tmp_path):
    pipeline, results = _pipeline(v2=True), _results()
    results["archetype"] = [1, 0, 2]
    scan = pd.DataFrame({"m": [3, 4], "p": [0.01, 0.2]})
    export = me.MorphologyExport(
        _controller(), lambda: tmp_path, lambda: pipeline, lambda: results,
        tables=lambda: {"archetype_test.csv": scan, "archetype_enrichment.csv": None})
    paths = export.plan("")
    names = [p.name for p in paths.values()]
    assert "form_features.csv" in names and "autoencoder_model.pt" in names
    assert "archetype_test.csv" in names and "archetype_enrichment.csv" not in names
    assert "archetype_specialists.tif" in names
    export.write(paths)
    specialists = tifffile.imread(paths["volume: archetype specialists"])
    assert specialists[0, 0, 0] == 1 and specialists[1, 3, 3] == 0   # k = Ak, mixed 0
    pd.testing.assert_frame_equal(pd.read_csv(paths["archetype test"]), scan)


def test_h_autoencoder_is_written_when_trained(tmp_path):
    torch = pytest.importorskip("torch")
    pipeline = _pipeline()
    pipeline.autoencoder_model = torch.nn.Linear(2, 2)
    export = me.MorphologyExport(_controller(), lambda: tmp_path, lambda: pipeline,
                                 lambda: _results())
    paths = export.plan("")
    assert paths["autoencoder"].name == "autoencoder_model.pth"
    export.write({"autoencoder": paths["autoencoder"]})
    assert set(torch.load(paths["autoencoder"], weights_only=True)) == {"weight", "bias"}


def test_the_export_panel_lists_writes_and_asks(tmp_path, monkeypatch):
    import morphisto_audit
    import morphisto_io as mio
    import morphisto_widgets as mw
    import workspace

    monkeypatch.setattr(workspace, "_CONFIG_PATH", tmp_path / "workspace.json")
    monkeypatch.setattr(mw, "_DEFAULTS_DIR", tmp_path)
    for name in ("MORPHISTO_NOTEBOOK_NAME", "OUTPUT_DIR", "MORPHISTO_OUTPUT_DIR",
                 "MORPHISTO_AUDIT_DIR"):
        monkeypatch.delattr(builtins, name, raising=False)
    monkeypatch.setattr(morphisto_audit, "_CURRENT_AUDIT", None)
    labels = tmp_path / "data" / "G_cell_segmentation" / "img_mac-labels.tif"
    labels.parent.mkdir(parents=True)
    labels.write_bytes(b"x")
    out = mio.open_results("H_morphology_analysis", labels, {"labels": labels})
    assert out == tmp_path / "data" / "H_morphology_analysis"     # beside G's folder

    pipeline, results = _pipeline(), _results()
    export = me.MorphologyExport(_controller(), lambda: out, lambda: pipeline,
                                 lambda: results)
    panel = mio.ExportPanel(export.plan, export.write, options=export.options,
                            settings=export.settings)
    panel.refresh()
    assert "cell_morphology_results.csv" in panel.files.value
    panel.export()
    assert (out / "cell_morphology_results.csv").exists()
    event = mio.current_audit().events[-1]
    assert event["event"] == "export" and event["settings"]["cells"] == 3
    panel.export()                                    # the files exist now: asks
    assert panel.ask.box.layout.display != "none"
    panel.ask.write_new()
    assert (out / "cell_morphology_results_new.csv").exists()
    assert (out / "morphology_analysis_new.h5ad").exists()
