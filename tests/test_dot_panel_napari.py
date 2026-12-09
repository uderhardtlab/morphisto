"""dot_panel: G's Dots box in napari -- find the candidates, decide the
ones of a view one by one (saved as they come), train, review the most
uncertain, export the dots per cell."""
import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

_root = Path(__file__).resolve().parent.parent
for _p in (str(_root / "src"), str(_root), str(Path(__file__).resolve().parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

napari = pytest.importorskip("napari")
import dot_panel as dp  # noqa: E402
from test_dot_candidates import SPACING, _scene  # noqa: E402


@pytest.fixture
def box(tmp_path):
    signal, cells = _scene()
    volumes = {0: (signal // 2).astype(np.uint8), 1: signal}       # 'Vsig4', 'LYVE1'
    viewer = napari.Viewer(show=False)
    panel = dp.DotPanel(viewer, volumes.__getitem__, ["Vsig4", "LYVE1"], cells, SPACING,
                        tmp_path, "S1")
    yield panel
    viewer.close()


def _view_all(panel):
    panel.viewer.camera.center = (0.0, 22.0, 22.0)
    panel.viewer.camera.zoom = 4.0                                  # the whole scene


def _decide_all(panel):
    """Every candidate of the view: dot when it stands out strongly."""
    threshold = panel.candidates["dog"].median()
    for _ in range(len(panel.queue)):
        row = panel.candidates.loc[panel.queue[panel.position]]
        panel.decide("dot" if row["dog"] > threshold else "not")


def test_channel_defaults_to_lyve1(box):
    assert box.channel.currentText() == "LYVE1"
    assert box.second.currentText() == "none"


def test_find_and_label_the_view(box, tmp_path):
    box.find()
    assert len(box.candidates) > 10 and "candidates" in box.status.text()
    _view_all(box)
    box.start_view()
    assert len(box.queue) == len(box.candidates)
    first, second = box.queue[0], box.queue[1]
    box.decide("dot")
    box.decide("dot")
    box.decide("not")
    box.back()
    box.back()
    box.decide("not")                                               # the second again
    saved = pd.read_csv(tmp_path / "S1_dot_labels.csv")
    assert len(saved) == 3
    key = tuple(box.candidates.loc[second, ["z", "y", "x"]])
    assert box.labels.get(key) == "not" and box.candidates.at[first, "label"] == "dot"
    assert len(box.viewer.layers[dp.DOT_LAYER].data) == 1
    assert len(box.viewer.layers[dp.NOT_LAYER].data) == 2
    assert box.viewer.dims.range[0].step == SPACING[0]              # whole planes


def test_a_view_too_crowded_asks_to_zoom_in(box):
    box.find()
    box.MAX_VIEW = 3
    _view_all(box)
    box.start_view()
    assert box.queue == [] and "zoom in" in box.status.text()


def test_blind_tick_marks_the_decisions_blind(box):
    box.find()
    _view_all(box)
    box.blind.setChecked(True)
    box.start_view()
    box.decide("dot")
    assert bool(box.candidates.at[box.queue[0], "blind"])


def test_train_reports_too_few_decisions_in_the_status(box):
    box.find()
    _view_all(box)
    box.start_view()
    box.decide("dot")
    box.decide("not")
    box.train()
    assert box.model is None and "dots" in box.status.text()


def test_train_then_uncertain_queue(box):
    box.find()
    _view_all(box)
    box.start_view()
    _decide_all(box)
    assert "decided" in box.status.text()
    box.train()
    assert box.model is not None
    assert np.isfinite(box.candidates["probability"]).all()
    assert len(box.viewer.layers[dp.CALLED_LAYER].data) == int(
        (box.candidates["probability"] >= 0.5).sum())
    assert "blind" in box.score.text().lower()
    box.start_uncertain()
    assert len(box.queue) <= 20
    assert not box.candidates.loc[box.queue, "label"].astype(bool).any()


def test_labels_come_back_after_find_again(box, tmp_path):
    box.find()
    _view_all(box)
    box.start_view()
    box.decide("dot")
    signal, cells = _scene()
    again = dp.DotPanel(box.viewer, {0: signal, 1: signal}.__getitem__, ["Vsig4", "LYVE1"],
                        cells, SPACING, tmp_path, "S1")
    again.find()
    assert (again.candidates["label"] == "dot").sum() == 1


def test_export_writes_three_files(box, tmp_path):
    box.find()
    with pytest.raises(RuntimeError):
        box.export(tmp_path / "out", "S1_20261029_1200", box.cells, box.cells)
    _view_all(box)
    box.start_view()
    _decide_all(box)
    box.train()
    nuclei = np.zeros_like(box.cells)
    nuclei[5, 20:24, 20:24], nuclei[5, 70:74, 20:24] = 1, 2
    paths = box.export(tmp_path / "out", "S1_20261029_1200", box.cells, nuclei)
    assert {p.name for p in paths.values()} == {"S1_20261029_1200_dots.csv",
                                                 "S1_20261029_1200_cell_dots.csv",
                                                 "S1_20261029_1200_dot_pool.json"}
    per_cell = pd.read_csv(paths["cell_dots"])
    assert per_cell["label_id"].tolist() == [1, 2]
    assert "LYVE1_dots_n" in per_cell and per_cell["LYVE1_dots_cavity_n"].isna().all()
    dots = pd.read_csv(paths["dots"])
    assert {"z", "y", "x", "z_um", "cell", "probability", "call", "label"} <= set(dots)


# -- final review fixes ---------------------------------------------------------------

def _trained(panel):
    panel.find()
    _view_all(panel)
    panel.start_view()
    _decide_all(panel)
    panel.train()
    assert panel.model is not None


def _nuclei(panel):
    nuclei = np.zeros_like(panel.cells)
    nuclei[5, 20:24, 20:24], nuclei[5, 70:74, 20:24] = 1, 2
    return nuclei


def test_a_second_box_replaces_the_first(box):
    box.add_to_viewer()
    signal, cells = _scene()
    again = dp.DotPanel(box.viewer, {0: signal, 1: signal}.__getitem__, ["Vsig4", "LYVE1"],
                        cells, SPACING, box.labels_dir, "S1")
    again.add_to_viewer()
    from qtpy.QtCore import QEvent
    from qtpy.QtWidgets import QApplication, QDockWidget

    QApplication.sendPostedEvents(None, QEvent.DeferredDelete)       # napari deletes later
    docks = [d for d in box.viewer.window._qt_window.findChildren(QDockWidget)
             if d.windowTitle() == "Dots"]
    assert len(docks) == 1                         # the first box is gone, not just renamed


def test_belongs_to_its_sample(box):
    assert box.belongs_to("S1", box.cells.shape)
    assert not box.belongs_to("S2", box.cells.shape)
    assert not box.belongs_to("S1", (1, 2, 3))


def test_export_survives_a_bad_record(box, tmp_path):
    import json

    _trained(box)
    record = tmp_path / "x_tissue_mask.json"
    record.write_text(json.dumps({"file": str(tmp_path / "gone.tif"), "channels": "0",
                                  "threshold": 1, "top": "last", "blur": 1, "surface": 4}))
    paths = box.export(tmp_path / "out", "S1_x", box.cells, _nuclei(box), record)
    assert all(p.is_file() for p in paths.values())
    assert pd.read_csv(paths["cell_dots"])["LYVE1_dots_cavity_n"].isna().all()
    assert "tissue-mask" in box.export_note


def test_export_uses_the_channel_of_find(box, tmp_path):
    _trained(box)
    box.channel.setCurrentText("Vsig4")
    paths = box.export(tmp_path / "out", "S1_x", box.cells, _nuclei(box))
    assert "LYVE1_dots_n" in pd.read_csv(paths["cell_dots"]).columns


def test_hand_decisions_override_the_call(box, tmp_path):
    _trained(box)
    c = box.candidates
    called = c.index[c["probability"] >= 0.5][0]
    uncalled = c.index[c["probability"] < 0.5][0]
    c.at[called, "label"], c.at[uncalled, "label"] = "not", "dot"
    dots = pd.read_csv(box.export(tmp_path / "out", "S1_x", box.cells, _nuclei(box))["dots"])

    def call(i):
        at = (dots["z"] == c.at[i, "z"]) & (dots["y"] == c.at[i, "y"]) & (dots["x"] == c.at[i, "x"])
        return bool(dots.loc[at, "call"].iloc[0])

    assert not call(called) and call(uncalled)


def test_export_into_explicit_paths(box, tmp_path):
    # notebook G's export panel names the files (an addition before the endings)
    import dot_classifier as dcl

    _trained(box)
    planned = dcl.export_paths(tmp_path / "out", "S1_20261208_1430_v2")
    assert {k: p.name for k, p in planned.items()} == {
        "dots": "S1_20261208_1430_v2_dots.csv",
        "cell_dots": "S1_20261208_1430_v2_cell_dots.csv",
        "pool": "S1_20261208_1430_v2_dot_pool.json"}
    paths = box.export(tmp_path / "ignored", "ignored", box.cells, _nuclei(box), paths=planned)
    assert paths == planned and all(p.is_file() for p in planned.values())
    assert not (tmp_path / "ignored").exists()
    assert box.export(tmp_path / "out", "S1_x", box.cells, _nuclei(box)) == \
        dcl.export_paths(tmp_path / "out", "S1_x")


def test_own_pool_is_refused(box, tmp_path):
    _trained(box)
    paths = box.export(tmp_path / "out", "S1_x", box.cells, _nuclei(box))
    box.add_pool(paths["pool"])
    assert box.pools == [] and "own" in box.status.text()
