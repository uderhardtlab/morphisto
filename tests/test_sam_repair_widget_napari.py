"""SAM2 correction in the repair widgets (napari, offscreen)."""

import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

_root = Path(__file__).resolve().parent.parent
for _p in (str(_root / "src"), str(_root)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

napari = pytest.importorskip("napari")

import repair_widget as rw  # noqa: E402

SCALE = (0.5, 0.25, 0.25)


@pytest.fixture
def viewer():
    v = napari.Viewer(show=False)
    yield v
    v.close()


def test_crop_mode_z_margin(viewer, tmp_path):
    labels = np.zeros((20, 64, 64), np.uint16)
    labels[8:12, 20:30, 20:30] = 1
    image = labels.astype(np.float32) * 1000
    viewer.add_labels(labels, name="Segmentation")
    widget = rw.CropRepairModeWidget(viewer, image, labels, SCALE, output_dir=tmp_path)
    assert widget.z_margin == 3 and widget.z_margin_spin.value() == 3
    widget._selected_labels = [1]
    widget._generate_crops()
    spec = widget._pending_crops[0]["spec"]
    assert (spec.z_min, spec.z_max) == (5, 15)


# --- SAM2 modes in RepairWidget (Task 8) ---------------------------------------

import json  # noqa: E402

import sam_repair as sr  # noqa: E402
from normalization import tissue_range  # noqa: E402
from tests.sam_fakes import DeferredRunner, FakeClient, box_answer  # noqa: E402

# 20 x 100 x 100 voxels of (0.5, 0.25, 0.25) um: every SAM window is the whole
# volume (Z margin 40 / 60 slices, XY side 256 px clipped to 100 px).
SHAPE = (20, 100, 100)
L, M = 1, 2
BG_CLICK = [10, 50, 50]  # background; Object writes a 5^3 box of label 3 around it
NEG = [10, 60, 60]  # background click inside every window
NEG2 = [12, 70, 70]
IN_L = [10, 25, 25]
IN_M = [10, 25, 35]
SPLIT_A, SPLIT_B = [10, 25, 22], [10, 25, 27]  # both in L


def make_labels():
    labels = np.zeros(SHAPE, np.uint16)
    labels[8:13, 20:30, 20:30] = L
    labels[8:13, 20:30, 30:40] = M  # touches L
    return labels


def make_image():
    rng = np.random.default_rng(0)
    return (make_labels() * 1000 + rng.random(SHAPE) * 100).astype(np.float32)


def make_widget(viewer, tmp_path, client=None, runner=sr.run_now, **kwargs):
    if "Segmentation" not in viewer.layers:
        viewer.add_labels(make_labels(), name="Segmentation", scale=SCALE)
    return rw.RepairWidget(
        viewer,
        make_image(),
        SCALE,
        training_dir=tmp_path,
        sam_client=client if client is not None else FakeClient(),
        sam_runner=runner,
        **kwargs,
    )


@pytest.fixture(autouse=True)
def _restore_settings():
    saved = dict(sr.SETTINGS)
    yield
    sr.SETTINGS.clear()
    sr.SETTINGS.update(saved)


@pytest.fixture
def widget(viewer, tmp_path):
    return make_widget(viewer, tmp_path)


def repaired(viewer):
    return viewer.layers["Repaired Segmentation"].data


def points(viewer, name):
    return np.asarray(viewer.layers[name].data)


def log_lines(widget):
    return widget.output.toPlainText().splitlines()


def sam_object(viewer, click=BG_CLICK):
    viewer.layers["SAM Object"].add(click)


def meta_of(tmp_path):
    [meta] = tmp_path.glob("*_meta.json")
    return json.loads(meta.read_text())


def test_sam_group_and_layers(widget, viewer):
    assert {"SAM Object", "SAM Split", "SAM Refine", "SAM Background"} <= set(
        layer.name for layer in viewer.layers
    )
    assert (
        widget.sam_model_combo.currentText() == "hvit_b_cells"
        and not widget.sam_neighbours_cb.isChecked()
    )
    assert [
        widget.sam_model_combo.itemText(i)
        for i in range(widget.sam_model_combo.count())
    ] == list(sr.MODELS)
    assert widget.sam_group.isEnabled() and widget.sam_group.title() == "SAM2 (micro-sam)"
    assert widget._auto_execute_config["SAM Object"][1] == 1
    assert widget._auto_execute_config["SAM Split"][1] == 2
    assert widget._auto_execute_config["SAM Refine"][1] == 1
    assert widget.sam_status.text().startswith("SAM2: ready | hvit_b_cells")


def test_group_disabled_without_env(viewer, tmp_path):
    client = FakeClient(available=(False, "micro-sam2 env not found at X"))
    w = make_widget(viewer, tmp_path, client)
    assert not w.sam_group.isEnabled() and "not found" in w.sam_group.toolTip()
    assert not {"SAM Object", "SAM Split", "SAM Refine", "SAM Background"} & set(
        layer.name for layer in viewer.layers
    )
    # the other modes work as before
    viewer.layers["Merge 3D"].add(IN_L)
    viewer.layers["Merge 3D"].add(IN_M)
    assert (repaired(viewer) == M).sum() == 0 and repaired(viewer)[10, 25, 35] == L
    assert client.calls == [] and client.loaded == []


def test_construction_does_not_start_the_shared_worker(viewer, tmp_path):
    import sam_bridge

    viewer.add_labels(make_labels(), name="Segmentation", scale=SCALE)
    w = rw.RepairWidget(viewer, make_image(), SCALE, training_dir=tmp_path)
    assert w._sam_client is sam_bridge.shared_worker()
    assert w._sam_client.state == "off" and w._sam_runner is rw.qt_runner


def test_sam_object_click_writes_repaired_layer(widget, viewer):
    sam_object(viewer)
    rep = viewer.layers["Repaired Segmentation"].data
    assert rep[10, 50, 50] == 3 and len(viewer.layers["SAM Object"].data) == 0
    assert widget._last_repair_region is not None and "SAM Object" in widget.output.toPlainText()
    assert "ready" in widget.sam_status.text() and "hvit_b_cells" in widget.sam_status.text()
    # the 5^3 box only, on background: L and M untouched
    expected = make_labels()
    expected[8:13, 48:53, 48:53] = 3
    np.testing.assert_array_equal(rep, expected)
    np.testing.assert_array_equal(viewer.layers["Segmentation"].data, make_labels())
    assert widget._last_repair_region == (8, 13, 48, 53, 48, 53)
    assert widget._last_repair_labels == [3]
    assert widget._previous_labels is None and widget._previous_operation == "sam_object"
    assert widget._processing is False and widget._sam.open.mode == "object"
    assert "0.01 s" in widget.sam_status.text()


def test_norm_bounds_from_source_range_or_tissue_range(viewer, tmp_path):
    client = FakeClient()
    w = make_widget(viewer, tmp_path, client)
    sam_object(viewer)
    expected = tissue_range(w.image_data)
    assert client.calls[0]["norm_bounds"] == expected and w.source_range == expected

    other = FakeClient()
    w2 = make_widget(viewer, tmp_path, other, source_range=(5.0, 500.0))
    sam_object(viewer, NEG)
    assert other.calls[0]["norm_bounds"] == (5.0, 500.0)
    assert w2.source_range == (5.0, 500.0)


def test_background_click_reruns(viewer, tmp_path):
    client = FakeClient()
    w = make_widget(viewer, tmp_path, client)
    sam_object(viewer)
    viewer.layers["SAM Background"].add(NEG)
    assert len(client.calls) == 2
    obj = client.calls[1]["objects"][0]
    assert obj["zyx"] == [BG_CLICK, NEG] and obj["labels"] == [1, 0]
    np.testing.assert_array_equal(points(viewer, "SAM Background"), [NEG])
    assert w._sam.open is not None and w._sam.open.negatives == [tuple(NEG)]
    assert repaired(viewer)[10, 50, 50] == 3
    assert "rerun, 1 negative" in w.output.toPlainText()


def test_undo_restores_window_after_reruns(viewer, tmp_path):
    client = FakeClient()
    w = make_widget(viewer, tmp_path, client)
    sam_object(viewer)
    viewer.layers["SAM Background"].add(NEG)
    viewer.layers["SAM Background"].add(NEG2)
    # the widget's own update of the Repaired layer did not close the operation
    assert len(client.calls) == 3 and len(client.calls[2]["objects"][0]["zyx"]) == 3
    np.testing.assert_array_equal(points(viewer, "SAM Background"), [NEG, NEG2])
    w._on_undo()
    np.testing.assert_array_equal(repaired(viewer), viewer.layers["Segmentation"].data)
    assert "Undone: sam_object" in w.output.toPlainText()
    assert len(points(viewer, "SAM Background")) == 0 and w._sam.open is None
    w._on_undo()
    assert log_lines(w)[-1] == "Nothing to undo"
    np.testing.assert_array_equal(repaired(viewer), make_labels())


def test_other_mode_closes_sam_operation(viewer, tmp_path):
    client = FakeClient()
    w = make_widget(viewer, tmp_path, client)
    sam_object(viewer)
    viewer.layers["Merge 3D"].add(IN_L)
    viewer.layers["Merge 3D"].add(IN_M)
    assert (repaired(viewer) == M).sum() == 0
    viewer.layers["SAM Background"].add(NEG)
    assert len(client.calls) == 1 and w._sam.pending == [tuple(NEG)]
    assert w._sam.open is None and repaired(viewer)[10, 50, 50] == 3
    np.testing.assert_array_equal(points(viewer, "SAM Background"), [NEG])
    assert "kept for the next SAM operation" in w.output.toPlainText()
    # the merge's full-copy undo is in place
    w._on_undo()
    assert "Undone: merge_3d" in w.output.toPlainText()
    assert repaired(viewer)[10, 25, 35] == M and repaired(viewer)[10, 50, 50] == 3
    w._on_undo()  # the merge's undo block replaced the SAM one
    assert log_lines(w)[-1] == "Nothing to undo" and repaired(viewer)[10, 50, 50] == 3


def test_paint_closes_sam_operation(viewer, tmp_path):
    client = FakeClient()
    w = make_widget(viewer, tmp_path, client)
    sam_object(viewer)
    viewer.layers["Repaired Segmentation"].paint((5, 5, 5), 9)
    viewer.layers["SAM Background"].add(NEG)
    assert len(client.calls) == 1 and w._sam.pending == [tuple(NEG)]
    assert repaired(viewer)[5, 5, 5] == 9 and repaired(viewer)[10, 50, 50] == 3


def test_fill_closes_sam_operation(viewer, tmp_path):
    client = FakeClient()
    w = make_widget(viewer, tmp_path, client)
    sam_object(viewer)
    viewer.layers["Repaired Segmentation"].fill((10, 50, 50), 7)
    viewer.layers["SAM Background"].add(NEG)
    assert len(client.calls) == 1 and w._sam.pending == [tuple(NEG)]
    assert repaired(viewer)[10, 50, 50] == 7


def test_paint_on_source_layer_closes_sam_operation(viewer, tmp_path):
    client = FakeClient()
    w = make_widget(viewer, tmp_path, client)
    sam_object(viewer)
    viewer.layers["Segmentation"].paint((5, 5, 5), 9)
    viewer.layers["SAM Background"].add(NEG)
    assert len(client.calls) == 1 and w._sam.pending == [tuple(NEG)]


def test_paint_event_connected_once_per_layer(viewer, tmp_path):
    w = make_widget(viewer, tmp_path)
    sam_object(viewer)
    sam_object(viewer, NEG)
    n_rep = len(viewer.layers["Repaired Segmentation"].events.paint.callbacks)
    n_src = len(viewer.layers["Segmentation"].events.paint.callbacks)
    sam_object(viewer, NEG2)
    assert len(viewer.layers["Repaired Segmentation"].events.paint.callbacks) == n_rep
    assert len(viewer.layers["Segmentation"].events.paint.callbacks) == n_src
    assert len(w._sam_watched) == 2


def test_commit_closes_and_writes_repair_tools(widget, viewer, tmp_path):
    sam_object(viewer)
    widget._on_commit()
    assert meta_of(tmp_path)["repair_tools"] == ["sam2:hvit_b_cells"]
    assert widget._sam.open is None and widget._repair_tools == []
    viewer.layers["SAM Background"].add(NEG)
    assert widget._sam.pending == [tuple(NEG)]
    assert repaired(viewer)[10, 50, 50] == 3


def test_commit_after_merge_lists_merge(widget, viewer, tmp_path):
    viewer.layers["Merge 3D"].add(IN_L)
    viewer.layers["Merge 3D"].add(IN_M)
    widget._on_commit()
    assert meta_of(tmp_path)["repair_tools"] == ["merge_3d"]


def test_undo_of_sam_drops_its_repair_tool(widget, viewer, tmp_path):
    sam_object(viewer)
    widget._on_undo()
    viewer.layers["Merge 3D"].add(IN_L)
    viewer.layers["Merge 3D"].add(IN_M)
    widget._on_commit()
    assert meta_of(tmp_path)["repair_tools"] == ["merge_3d"]


def test_commit_after_sam_undo_has_no_repair_tools(widget, viewer, tmp_path):
    sam_object(viewer)
    widget._on_undo()
    widget._on_commit()
    assert "repair_tools" not in meta_of(tmp_path)


def test_undo_after_rerun_drops_the_operation_tool(widget, viewer, tmp_path):
    sam_object(viewer)
    viewer.layers["SAM Background"].add(NEG)  # a rerun of the same operation
    widget._on_undo()
    widget._on_undo()  # nothing left to undo: the list stays
    assert widget._repair_tools == []
    widget._on_commit()
    assert "repair_tools" not in meta_of(tmp_path)


def test_undo_of_other_mode_drops_its_repair_tool(widget, viewer, tmp_path):
    sam_object(viewer)
    viewer.layers["Merge 3D"].add(IN_L)
    viewer.layers["Merge 3D"].add(IN_M)
    assert widget._repair_tools == ["sam2:hvit_b_cells", "merge_3d"]
    widget._on_undo()
    widget._on_commit()
    assert meta_of(tmp_path)["repair_tools"] == ["sam2:hvit_b_cells"]


def test_undo_of_an_edit_that_changed_nothing(widget, viewer, tmp_path):
    sam_object(viewer)
    # on background: Delete 3D changes nothing but makes an undo block
    viewer.layers["Delete 3D Point"].add([10, 5, 5])
    widget._on_undo()
    assert "Undone: delete_3d" in widget.output.toPlainText()
    widget._on_commit()
    assert meta_of(tmp_path)["repair_tools"] == ["sam2:hvit_b_cells"]


def test_undo_after_commit_keeps_the_empty_list(widget, viewer, tmp_path):
    sam_object(viewer)
    widget._on_commit()
    widget._on_undo()  # the window is restored; the tool went with the crop
    assert widget._repair_tools == []


def test_repair_tools_ordered_unique(widget, viewer, tmp_path):
    sam_object(viewer)
    viewer.layers["Merge 3D"].add(IN_L)
    viewer.layers["Merge 3D"].add(IN_M)
    sam_object(viewer, NEG)
    widget.sam_model_combo.setCurrentText("hvit_s_cells")
    sam_object(viewer, NEG2)
    viewer.layers["Delete 3D Point"].add([10, 5, 5])  # background: nothing deleted
    assert widget._repair_tools == ["sam2:hvit_b_cells", "merge_3d", "sam2:hvit_s_cells"]


def test_write_crop_meta_repair_tools_only_when_given(tmp_path):
    img = np.zeros((2, 4, 4), np.uint16)
    rw._write_crop_meta(tmp_path / "a.json", img, None, (0, 2, 0, 4, 0, 4))
    rw._write_crop_meta(tmp_path / "b.json", img, None, (0, 2, 0, 4, 0, 4), repair_tools=[])
    rw._write_crop_meta(
        tmp_path / "c.json", img, None, (0, 2, 0, 4, 0, 4), repair_tools=["sam2:x", "merge_3d"]
    )
    assert "repair_tools" not in json.loads((tmp_path / "a.json").read_text())
    assert "repair_tools" not in json.loads((tmp_path / "b.json").read_text())
    assert json.loads((tmp_path / "c.json").read_text())["repair_tools"] == ["sam2:x", "merge_3d"]


def test_clear_all_clears_sam_layers_and_pending(widget, viewer):
    viewer.layers["SAM Background"].add(NEG)
    viewer.layers["SAM Split"].add(SPLIT_A)
    assert widget._sam.pending == [tuple(NEG)] and len(points(viewer, "SAM Split")) == 1
    widget._on_clear_all()
    assert widget._sam.pending == []
    for name in ("SAM Object", "SAM Split", "SAM Refine", "SAM Background"):
        assert len(points(viewer, name)) == 0, name

    sam_object(viewer)
    viewer.layers["SAM Background"].add(NEG)
    viewer.layers["SAM Refine"].add(NEG2)  # background: refused, layer cleared
    assert widget._sam.open is not None
    widget._on_clear_all()
    assert widget._sam.open is None and widget._sam.pending == []
    assert len(points(viewer, "SAM Background")) == 0


def test_busy_click_removed_and_buttons_refused(viewer, tmp_path):
    runner = DeferredRunner()
    client = FakeClient()
    w = make_widget(viewer, tmp_path, client, runner)
    sam_object(viewer)
    assert w._sam.busy and w._processing is True and runner.pending
    assert len(points(viewer, "SAM Object")) == 0
    assert "busy" in w.sam_status.text()
    for name in ("SAM Refine", "SAM Background", "SAM Object", "Merge 3D"):
        viewer.layers[name].add(IN_L)
        assert len(points(viewer, name)) == 0, name
        assert log_lines(w)[-1] == "SAM2 busy, click ignored"
    w._on_undo()
    assert log_lines(w)[-1] == "SAM2 busy"
    w._on_commit()
    assert log_lines(w)[-1] == "SAM2 busy"
    w._on_clear_all()
    assert log_lines(w)[-1] == "SAM2 busy"
    assert "Repaired Segmentation" not in viewer.layers and list(tmp_path.glob("*")) == []
    assert len(client.calls) == 0  # the job has not run yet

    runner.finish()
    assert repaired(viewer)[10, 50, 50] == 3 and w._processing is False
    assert not w._sam.busy and "ready" in w.sam_status.text()
    # usable again: a Refine on L runs
    viewer.layers["SAM Refine"].add(IN_L)
    assert w._sam.busy
    runner.finish()
    assert w._previous_operation == "sam_refine" and w._processing is False


def test_busy_two_clicks_split_counted_right(viewer, tmp_path):
    runner = DeferredRunner()
    w = make_widget(viewer, tmp_path, FakeClient(), runner)
    sam_object(viewer)
    viewer.layers["SAM Split"].add(SPLIT_A)  # removed while busy
    runner.finish()
    viewer.layers["SAM Split"].add(SPLIT_A)
    assert not w._sam.busy and len(points(viewer, "SAM Split")) == 1
    viewer.layers["SAM Split"].add(SPLIT_B)
    assert w._sam.busy and len(points(viewer, "SAM Split")) == 0
    runner.finish()
    assert w._previous_operation == "sam_split"
    assert set(np.unique(repaired(viewer)[8:13, 20:30, 20:30])) == {L, 4}


def test_brush_while_busy_discards_result(viewer, tmp_path):
    runner = DeferredRunner()
    w = make_widget(viewer, tmp_path, FakeClient(), runner)
    sam_object(viewer)
    runner.finish()
    viewer.layers["SAM Background"].add(NEG)  # rerun in flight
    assert w._sam.busy
    np.testing.assert_array_equal(points(viewer, "SAM Background"), [NEG])
    viewer.layers["Repaired Segmentation"].paint((10, 50, 50), 9)
    runner.finish()
    assert "result discarded" in w.output.toPlainText()
    assert repaired(viewer)[10, 50, 50] == 9 and w._processing is False
    assert w._sam.open is None and len(points(viewer, "SAM Background")) == 0


def test_failed_rerun_removes_its_click(viewer, tmp_path):
    from sam_bridge import SamWorkerError

    answers = {"n": 0}

    def respond(call):
        answers["n"] += 1
        if answers["n"] == 2:
            raise SamWorkerError("SAM2 worker timed out after 120 s")
        return box_answer(call)

    w = make_widget(viewer, tmp_path, FakeClient(respond=respond))
    sam_object(viewer)
    viewer.layers["SAM Background"].add(NEG)
    assert "timed out" in w.output.toPlainText() and w._processing is False
    assert len(points(viewer, "SAM Background")) == 0
    assert w._sam.open is not None and w._sam.open.negatives == []
    assert repaired(viewer)[10, 50, 50] == 3


def test_malformed_result_is_logged_and_not_busy(viewer, tmp_path):
    w = make_widget(viewer, tmp_path, FakeClient(respond=lambda call: (None, True, 0.01)))
    sam_object(viewer)
    assert "ERROR" in w.output.toPlainText()
    assert w._processing is False and not w._sam.busy
    assert "Repaired Segmentation" not in viewer.layers
    assert len(points(viewer, "SAM Object")) == 0


def test_refusal_logged_without_client_call(viewer, tmp_path):
    client = FakeClient()
    w = make_widget(viewer, tmp_path, client)
    viewer.layers["SAM Split"].add(IN_L)
    viewer.layers["SAM Split"].add(IN_M)
    assert client.calls == [] and "SAM Split refused" in w.output.toPlainText()
    assert len(points(viewer, "SAM Split")) == 0 and w._processing is False
    viewer.layers["SAM Object"].add([10, 50, 500])  # outside the image
    assert client.calls == [] and "outside the image" in log_lines(w)[-1]


def test_settings_shared_between_widgets(viewer, tmp_path):
    w1 = make_widget(viewer, tmp_path)
    w1.sam_model_combo.setCurrentText("hvit_s_cells")
    w1.sam_neighbours_cb.setChecked(True)
    assert sr.SETTINGS == {"model": "hvit_s_cells", "take_neighbours": True}
    client = FakeClient()
    w2 = make_widget(viewer, tmp_path, client)
    assert w2.sam_model_combo.currentText() == "hvit_s_cells" and w2.sam_neighbours_cb.isChecked()
    sam_object(viewer)
    assert client.calls[0]["model"] == "hvit_s_cells"
    assert w2._sam.open.take_neighbours is True
    assert "hvit_s_cells" in w2.sam_status.text()


def test_widget_runs_the_model_it_shows(viewer, tmp_path):
    client = FakeClient()
    w1 = make_widget(viewer, tmp_path, client)
    other = napari.Viewer(show=False)
    try:
        w2 = make_widget(other, tmp_path)
        w2.sam_model_combo.setCurrentText("hvit_l_cells")
        w2.sam_neighbours_cb.setChecked(True)
        assert w1.sam_model_combo.currentText() == "hvit_b_cells"
        sam_object(viewer)
        assert client.calls[0]["model"] == "hvit_b_cells"
        assert w1._sam.open.take_neighbours is False
        assert sr.SETTINGS == {"model": "hvit_b_cells", "take_neighbours": False}
    finally:
        other.close()


def test_status_starting_while_first_request_starts_worker(viewer, tmp_path):
    runner = DeferredRunner()
    w = make_widget(viewer, tmp_path, FakeClient(state="off"), runner)
    assert w.sam_status.text() == "SAM2: off | hvit_b_cells"
    sam_object(viewer)
    assert w.sam_status.text() == "SAM2: starting | hvit_b_cells"
    w._sam_client.state = "ready"
    runner.finish()
    assert w.sam_status.text() == "SAM2: ready | hvit_b_cells | 0.01 s"


def test_start_button_loads_model(widget, viewer):
    client = widget._sam_client
    widget.btn_sam_start.click()
    assert client.loaded == ["hvit_b_cells"] and client.calls == []
    assert "ready" in widget.sam_status.text() and "0.25 s" in widget.sam_status.text()


def test_controller_follows_new_image(widget, viewer):
    sam_object(viewer)
    first = widget._sam
    widget.image_data = make_image() + 1  # crop review swaps the image
    assert widget._sam is not first and widget._sam.open is None


def new_crop_layers(viewer):
    """New 'Segmentation' layer as crop_review.py loads the next crop."""
    for name in ("Segmentation", "Repaired Segmentation"):
        if name in viewer.layers:
            viewer.layers.remove(name)
    labels = np.zeros(SHAPE, np.uint16)
    labels[2:6, 70:80, 70:80] = 5
    viewer.add_labels(labels, name="Segmentation", scale=SCALE)
    return labels


def next_crop(viewer, w):
    """What crop_review.py does between crops: layers, image, state, Clear All."""
    labels = new_crop_layers(viewer)
    w.image_data = (labels * 1000).astype(np.float32)
    w.labels_layer_name = "Segmentation"
    w._previous_labels = None
    w._last_repair_region = None
    w._last_repair_labels = None
    w._relabel_current_id = None
    w._paint_label_id = None
    w._on_clear_all()
    return labels


AUTO_LAYERS = (
    "SAM Object",
    "SAM Split",
    "SAM Refine",
    "SAM Background",
    "Merge 2D",
    "Merge 3D",
    "Delete Point",
    "Delete 3D Point",
    "Re-label Cont. Point",
    "Re-label New Point",
    "Paint Cont. Point",
    "Paint New Point",
)


def assert_usable_on(viewer, w, client, runner, labels):
    """No leftover points, not busy, old result not written, a SAM op runs."""
    assert w._processing is False and not w._sam.busy
    for name in AUTO_LAYERS:
        assert len(points(viewer, name)) == 0, name
    assert "Repaired Segmentation" not in viewer.layers  # old result not written
    np.testing.assert_array_equal(viewer.layers["Segmentation"].data, labels)
    n = len(client.calls)
    sam_object(viewer, NEG)
    assert w._sam.busy
    runner.finish()
    assert len(client.calls) == n + 1
    np.testing.assert_array_equal(client.calls[-1]["window"], w.image_data)
    expected = labels.copy()
    expected[8:13, 58:63, 58:63] = 6
    np.testing.assert_array_equal(repaired(viewer), expected)
    assert w._processing is False and len(points(viewer, "SAM Object")) == 0


def test_image_swap_while_busy(viewer, tmp_path):
    runner = DeferredRunner()
    client = FakeClient()
    w = make_widget(viewer, tmp_path, client, runner)
    sam_object(viewer)  # request on crop 1 in flight
    assert w._sam.busy and w._processing
    labels = next_crop(viewer, w)
    assert "will be discarded" in w.output.toPlainText()
    assert "busy" in w.sam_status.text()
    for name in ("SAM Object", "SAM Background", "Merge 3D"):
        viewer.layers[name].add(NEG)  # clicks on the new crop while the old job runs
        assert len(points(viewer, name)) == 0, name
        assert log_lines(w)[-1] == "SAM2 busy, click ignored"
    assert w._processing is True
    runner.finish()  # the old job returns: its result is discarded
    assert "result discarded" in w.output.toPlainText()
    assert_usable_on(viewer, w, client, runner, labels)


def test_image_swap_then_result_without_other_access(viewer, tmp_path):
    runner = DeferredRunner()
    client = FakeClient()
    w = make_widget(viewer, tmp_path, client, runner)
    sam_object(viewer)
    labels = new_crop_layers(viewer)
    w.image_data = (labels * 1000).astype(np.float32)  # nothing reads _sam until the result
    runner.finish()
    assert "result discarded" in w.output.toPlainText()
    assert_usable_on(viewer, w, client, runner, labels)


def test_existing_modes_unchanged(widget, viewer):
    viewer.layers["Merge 3D"].add(IN_L)
    viewer.layers["Merge 3D"].add(IN_M)
    merged = make_labels()
    merged[merged == M] = L
    np.testing.assert_array_equal(repaired(viewer), merged)
    assert len(points(viewer, "Merge 3D")) == 0
    viewer.layers["Delete 3D Point"].add(IN_L)
    assert (repaired(viewer) == L).sum() == 0 and widget._previous_operation == "delete_3d"
    assert widget._previous_labels is not None
    widget._on_undo()
    np.testing.assert_array_equal(repaired(viewer), merged)
    assert "Undone: delete_3d" in widget.output.toPlainText()
    assert widget._previous_labels is None and widget._previous_operation is None
    np.testing.assert_array_equal(viewer.layers["Segmentation"].data, make_labels())


def test_qt_runner_returns_and_errors(viewer):
    import time

    from qtpy.QtWidgets import QApplication

    results, errors = [], []
    rw.qt_runner(lambda: 42, results.append, errors.append)

    def boom():
        raise ValueError("no")

    rw.qt_runner(boom, results.append, errors.append)
    assert len(rw._QT_JOBS) >= 1
    deadline = time.monotonic() + 10
    while (not results or not errors or rw._QT_JOBS) and time.monotonic() < deadline:
        QApplication.processEvents()
        time.sleep(0.01)
    assert results == [42] and len(errors) == 1 and isinstance(errors[0], ValueError)
    assert len(rw._QT_JOBS) == 0


# --- final review fixes -----------------------------------------------------------


def test_in_place_edit_survives_background_click(viewer, tmp_path):
    client = FakeClient()
    w = make_widget(viewer, tmp_path, client)
    sam_object(viewer)
    rep = repaired(viewer)
    rep[rep == M] = 0  # another tool deletes M in place: no paint event
    viewer.layers["SAM Background"].add(NEG)
    assert len(client.calls) == 1 and (repaired(viewer) == M).sum() == 0
    assert repaired(viewer)[10, 50, 50] == 3
    assert w._sam.open is None and w._sam.pending == [tuple(NEG)]
    assert "labels in the window changed since the SAM operation" in log_lines(w)[-1]
    assert "kept for the next SAM operation" in log_lines(w)[-1]
    np.testing.assert_array_equal(points(viewer, "SAM Background"), [NEG])
    assert w._processing is False


def test_repair_tools_reset_for_the_next_crop(viewer, tmp_path):
    w = make_widget(viewer, tmp_path)
    sam_object(viewer)  # crop 1, not committed
    assert w._repair_tools == ["sam2:hvit_b_cells"]
    next_crop(viewer, w)
    viewer.layers["Segmentation"].data[2:8, 70:80, 80:90] = 6  # touches 5
    viewer.layers["Merge 3D"].add([4, 75, 75])
    viewer.layers["Merge 3D"].add([4, 75, 85])
    assert (repaired(viewer) == 6).sum() == 0
    w._on_commit()
    assert meta_of(tmp_path)["repair_tools"] == ["merge_3d"]


def test_clear_all_keeps_sam_undo(widget, viewer):
    sam_object(viewer)
    viewer.layers["SAM Background"].add(NEG)  # a rerun
    widget._on_clear_all()
    assert widget._sam.open is None and widget._sam.pending == []
    assert len(points(viewer, "SAM Background")) == 0
    widget._on_undo()
    np.testing.assert_array_equal(repaired(viewer), make_labels())
    assert "Undone: sam_object" in log_lines(widget)[-1]
    assert widget._repair_tools == []


def test_selection_click_keeps_sam_undo(widget, viewer):
    sam_object(viewer)
    viewer.layers["SAM Background"].add(NEG)
    viewer.layers["Re-label Cont. Point"].add(IN_L)  # first click: selects L only
    assert widget._relabel_current_id == L and "label 1 selected" in log_lines(widget)[-1]
    assert widget._sam.open is None  # closed, as by any other mode
    assert len(points(viewer, "SAM Background")) == 0
    widget._on_undo()
    np.testing.assert_array_equal(repaired(viewer), make_labels())
    assert "Undone: sam_object" in log_lines(widget)[-1]


def test_reslice_refused_while_busy(viewer, tmp_path):
    runner = DeferredRunner()
    client = FakeClient()
    w = make_widget(viewer, tmp_path, client, runner)
    sam_object(viewer)
    assert w._sam.busy
    viewer.layers["Reslice Line"].add([10, 22, 25])
    viewer.layers["Reslice Line"].add([10, 28, 25])
    w.btn_reslice_go.click()
    assert log_lines(w)[-1] == "SAM2 busy"
    assert w._sam.busy and "Repaired Segmentation" not in viewer.layers
    assert len(points(viewer, "Reslice Line")) == 2
    runner.finish()  # the SAM result is applied, not discarded
    assert repaired(viewer)[10, 50, 50] == 3 and "discarded" not in w.output.toPlainText()


def test_removing_background_point_is_refused(widget, viewer):
    sam_object(viewer)
    layer = viewer.layers["SAM Background"]
    layer.add(NEG)
    layer.add(NEG2)
    assert widget._sam.open.negatives == [tuple(NEG), tuple(NEG2)]
    layer.selected_data = {0}
    layer.remove_selected()
    assert log_lines(widget)[-1] == (
        "SAM Background: negative clicks cannot be removed; use Undo"
    )
    np.testing.assert_array_equal(points(viewer, "SAM Background"), [NEG, NEG2])
    assert widget._sam.open.negatives == [tuple(NEG), tuple(NEG2)]
    # a pending click likewise, removed by emptying the layer
    widget._on_clear_all()
    layer.add(NEG)
    assert widget._sam.pending == [tuple(NEG)]
    layer.data = np.zeros((0, 3))
    assert "cannot be removed" in log_lines(widget)[-1]
    np.testing.assert_array_equal(points(viewer, "SAM Background"), [NEG])
    assert widget._sam.pending == [tuple(NEG)]
