"""SeedEditor: notebook G's Seeds box -- a point per nucleus in its class
colour; Positive / Negative / Delete / Split / Undo edit the nuclei (a
NucleusRecord), the seeds follow; dragged or added points are seed tweaks
applied with 'Apply seeds' that survive nucleus edits."""
import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np  # noqa: E402
import numpy.testing as npt  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

_root = Path(__file__).resolve().parent.parent
for _p in (str(_root / "src"), str(_root)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

napari = pytest.importorskip("napari")

import nucleus_record as nr  # noqa: E402
import seed_editor as se  # noqa: E402
import split_controls as sc  # noqa: E402

SPACING = (2.0, 0.5, 0.5)
RED, GREY = [1.0, 0.15, 0.15], [0.6, 0.6, 0.6]


def _record():
    """1, 2 and the bar 6 positive, 5 negative."""
    labels = np.zeros((10, 40, 40), np.int32)
    labels[4:6, 5:8, 5:8] = 1
    labels[4:6, 20:23, 20:23] = 2
    labels[4:6, 30:33, 8:11] = 5
    labels[4:6, 10:13, 25:38] = 6
    table = pd.DataFrame({"label_id": [1, 2, 5, 6],
                          "class": ["positive", "positive", "negative", "positive"]})
    return nr.NucleusRecord(labels, table, SPACING)


@pytest.fixture
def editor():
    viewer = napari.Viewer(show=False)
    record = _record()
    names = {}
    viewer.add_labels(np.zeros((10, 40, 40), np.int32), name="labels", scale=SPACING)
    settings = nr.SeedSettings("positive", "spheres", 1.0)
    ed = se.SeedEditor(viewer, names, record, settings)
    yield ed, names, viewer, record
    viewer.close()


def _index(layer, seed_id):
    return list(layer.features["id"]).index(seed_id)


def _select(layer, *ids):
    layer.mode = "select"
    layer.selected_data = {_index(layer, i) for i in ids}


def _ids(volume):
    return set(np.unique(volume).tolist()) - {0}


def test_a_point_per_nucleus_in_its_class_colour(editor):
    ed, names, viewer, record = editor
    layer = viewer.layers[se.LAYER]
    assert sorted(layer.features["id"]) == [1, 2, 5, 6]
    npt.assert_allclose(layer.face_color[_index(layer, 1), :3], RED, atol=0.01)
    npt.assert_allclose(layer.face_color[_index(layer, 5), :3], GREY, atol=0.01)
    npt.assert_allclose(layer.data[_index(layer, 2)], [4.5, 21, 21])
    assert _ids(names["seed_labels"]) == {1, 2, 6}
    assert _ids(names["all_seed_labels"]) == {1, 2, 5, 6}
    assert names["nuclei_labels_full"] is record.labels
    assert names["classification_df"] is record.table


def test_buttons_reclassify_selected_points(editor):
    ed, names, viewer, record = editor
    layer = viewer.layers[se.LAYER]
    _select(layer, 1, 2)
    ed.negative_btn.click()
    assert record.class_of(1) == record.class_of(2) == "negative"
    assert _ids(names["seed_labels"]) == {6}
    npt.assert_allclose(layer.face_color[_index(layer, 1), :3], GREY, atol=0.01)
    assert "2 nuclei negative" in ed.status.text()
    ed.undo_btn.click()
    assert record.class_of(1) == "positive" and _ids(names["seed_labels"]) == {1, 2, 6}


def test_delete_key_deletes_the_nucleus(editor):
    ed, names, viewer, record = editor
    layer = viewer.layers[se.LAYER]
    _select(layer, 5)
    layer.remove_selected()
    assert 5 not in record.ids() and 5 not in _ids(names["all_seed_labels"])
    assert 5 not in _ids(names["nuclei_labels_full"])
    assert 5 not in list(layer.features["id"])


def test_undo_brings_back_the_nucleus(editor):
    ed, names, viewer, record = editor
    layer = viewer.layers[se.LAYER]
    _select(layer, 5)
    ed.delete_btn.click()
    assert 5 not in record.ids()
    ed.undo_btn.click()
    assert 5 in record.ids() and 5 in _ids(names["all_seed_labels"])
    assert 5 in list(layer.features["id"]) and not ed.undo_btn.isEnabled()


def test_split_through_the_box(editor):
    ed, names, viewer, record = editor
    _select(viewer.layers[se.LAYER], 6)
    ed.split_btn.click()
    centres = viewer.layers[sc.SPLIT_CENTRES_LAYER]
    assert viewer.layers.selection.active is centres
    assert not ed.positive_btn.isEnabled()                      # one thing at a time
    centres.add(np.array([4.5, 11.0, 27.0]))
    ed.split.neg_btn.click()
    centres.add(np.array([4.5, 11.0, 35.0]))
    ed.split.nearest_btn.click()
    ed.split.apply_btn.click()
    new = [i for i in record.ids() if i > 6]
    assert len(new) == 2 and 6 not in record.ids()
    assert [record.class_of(i) for i in new] == ["positive", "negative"]
    seeds = names["seed_labels"]
    assert seeds[4, 11, 27] == new[0] and new[1] not in _ids(seeds)
    assert names["all_seed_labels"][4, 11, 35] == new[1]
    assert ed.positive_btn.isEnabled() and sc.SPLIT_CENTRES_LAYER not in viewer.layers


def test_click_on_a_cell_selects_its_nucleus(editor):
    ed, names, viewer, record = editor
    cells = np.zeros((10, 40, 40), np.int32)
    cells[3:7, 17:28, 17:28] = 2
    viewer.add_labels(cells, name="cell_labels", scale=SPACING)
    layer = viewer.layers[se.LAYER]
    assert ed.pick(np.array([5, 26, 26]) * SPACING) == 2        # in the cell
    assert layer.selected_data == {_index(layer, 2)}
    assert se.RING_LAYER in viewer.layers
    assert ed.pick(np.array([5, 6, 6]) * SPACING) == 1          # on the nucleus
    assert layer.selected_data == {_index(layer, 1)}


def test_the_picked_nucleus_is_outlined_until_it_is_gone(editor):
    import review_highlight as rh

    ed, names, viewer, record = editor
    layer = viewer.layers[se.LAYER]
    assert ed.pick(np.array([5, 6, 6]) * SPACING) == 1
    outline, ring = viewer.layers[rh.HIGHLIGHT_LAYER], viewer.layers[rh.RING_LAYER]
    assert outline.visible and outline.contour >= 2
    assert int((outline.data == 1).sum()) == int((record.labels == 1).sum())
    npt.assert_allclose(ring.data, [layer.data[_index(layer, 1)] * np.asarray(SPACING)])
    assert ed.set_class([1], "negative") is not None
    assert outline.visible                                     # still there
    ed.delete([1])
    assert not outline.visible and not ring.visible            # nothing left to outline


def test_click_on_background_only_reports(editor):
    ed, names, viewer, record = editor
    assert ed.pick(np.array([5, 38, 2]) * SPACING) is None
    assert "no nucleus" in ed.status.text().lower()


def test_seed_tweaks_survive_a_nucleus_edit(editor):
    ed, names, viewer, record = editor
    layer = viewer.layers[se.LAYER]
    data = layer.data.copy()
    data[_index(layer, 1)] = [5, 15, 15]
    layer.data = data
    ed.apply()
    assert names["seed_labels"][5, 15, 15] == 1
    assert not (names["seed_labels"][4:6, 5:8, 5:8] == 1).any()
    ed.set_class([5], "positive")
    seeds = names["seed_labels"]
    assert seeds[5, 15, 15] == 1 and 5 in _ids(seeds)
    npt.assert_allclose(layer.data[_index(layer, 1)], [5, 15, 15])


def test_an_added_seed_gets_an_id_no_nucleus_will_take(editor):
    ed, names, viewer, record = editor
    layer = viewer.layers[se.LAYER]
    layer.selected_data = {_index(layer, 5)}         # napari copies its features
    layer.add([5, 35, 35])
    ed.apply()
    added = int(names["seed_labels"][5, 35, 35])
    assert added > 6 and added not in record.ids()
    _select(layer, 6)
    ed.split_btn.click()
    centres = viewer.layers[sc.SPLIT_CENTRES_LAYER]
    centres.add(np.array([4.5, 11.0, 27.0]))
    centres.add(np.array([4.5, 11.0, 35.0]))
    ed.split.apply_btn.click()
    assert added not in record.ids() and names["seed_labels"][5, 35, 35] == added


def test_reset_drops_seed_tweaks_not_nucleus_edits(editor):
    ed, names, viewer, record = editor
    layer = viewer.layers[se.LAYER]
    layer.add([5, 35, 35])
    ed.apply()
    _select(layer, 5)
    ed.delete_btn.click()
    ed.reset()
    assert not names["seed_labels"][5, 35, 35] and 5 not in record.ids()
    assert len(layer.data) == 3


def test_notebook_names_and_layers_follow(editor):
    ed, names, viewer, record = editor
    before = names["nuclei_labels"]
    _select(viewer.layers[se.LAYER], 1)
    ed.delete_btn.click()
    assert names["nuclei_labels"] is not before and 1 not in _ids(names["nuclei_labels"])
    assert viewer.layers["labels"].data is names["nuclei_labels"]
    assert names["nuclei_labels_full"] is record.labels
    assert names["classification_df"] is record.table


def test_class_all_keeps_one_volume():
    """Class 'all' with masks: the nuclei are the seeds and the labels."""
    viewer = napari.Viewer(show=False)
    try:
        record, names = _record(), {}
        se.SeedEditor(viewer, names, record, nr.SeedSettings("all", "masks"))
        assert names["seed_labels"] is names["all_seed_labels"] is record.labels
    finally:
        viewer.close()


@pytest.mark.parametrize("mode", ["select", "pan_zoom"])
def test_a_click_in_the_viewer_picks(editor, mode):
    """Through napari's own press / release handling (viewer, then layer)."""
    from napari.utils._proxies import ReadOnlyWrapper
    from napari.utils.events import Event
    from napari.utils.interactions import (mouse_press_callbacks,
                                           mouse_release_callbacks)

    ed, names, viewer, record = editor
    layer = viewer.layers[se.LAYER]
    viewer.layers.selection.active = layer
    layer.mode = mode
    viewer.dims.set_point(0, 5 * SPACING[0])

    def click(voxel):
        for kind, run in (("mouse_press", mouse_press_callbacks),
                          ("mouse_release", mouse_release_callbacks)):
            event = ReadOnlyWrapper(Event(
                type=kind, is_dragging=False, modifiers=[], pos=np.array([10, 10]),
                position=tuple(np.array(voxel) * SPACING), view_direction=None,
                dims_displayed=[1, 2], dims_point=[5 * SPACING[0], 0, 0]))
            run(viewer, event)
            run(layer, event)

    click([5, 6, 6])                                            # nucleus 1
    assert ed._selected_ids() == [1]
    click([5, 38, 2])                                           # background
    assert "no nucleus" in ed.status.text().lower()


def test_running_the_cell_again_replaces_the_box(editor):
    ed, names, viewer, record = editor
    ed.add_to_viewer()
    again = se.SeedEditor(viewer, names, record, nr.SeedSettings("positive", "spheres", 1.0))
    again.add_to_viewer()
    owners = [type(getattr(cb, "__self__", None)).__name__
              for cb in viewer.mouse_drag_callbacks]
    assert owners.count("SeedEditor") == 1
    assert list(viewer.window._dock_widgets).count("Seeds") == 1
    assert len(viewer.layers[se.LAYER].data) == 4


def test_editor_edits_return_their_number_or_none(editor):
    ed, names, viewer, record = editor
    assert ed.set_class([5], "positive") == record.last_edit is not None
    assert ed.set_class([999], "positive") is None
    assert "999" in ed.status.text()


def test_a_stale_box_refuses_after_load_data_made_a_new_record(editor):
    ed, names, viewer, record = editor
    names["nuclei_record"] = _record()                  # Load data run again
    before = names["seed_labels"]
    assert ed.set_class([5], "positive") is None
    assert names["seed_labels"] is before and record.class_of(5) == "negative"
    assert "run the seeds cell again" in ed.status.text().lower()
    names["nuclei_record"] = record
    assert ed.set_class([5], "positive") is not None


def test_a_slight_wobble_is_no_moved_seed(editor):
    ed, names, viewer, record = editor
    layer = viewer.layers[se.LAYER]
    data = layer.data.copy()
    data[_index(layer, 1)] += [0, 1, 1]                 # 0.7 um: under the 1 um radius
    layer.data = data
    ed.apply()
    assert "0 moved" in ed.status.text()
    npt.assert_array_equal(names["seed_labels"] == 1,
                           ed._derived.seeds == 1)       # the seed stays


def test_a_click_with_a_small_drag_in_select_mode_still_selects(editor):
    """napari's drag box replaces the selection on release: the pick waits."""
    from napari.utils._proxies import ReadOnlyWrapper
    from napari.utils.events import Event
    from napari.utils.interactions import (mouse_move_callbacks,
                                           mouse_press_callbacks,
                                           mouse_release_callbacks)
    from qtpy.QtWidgets import QApplication

    ed, names, viewer, record = editor
    layer = viewer.layers[se.LAYER]
    viewer.layers.selection.active = layer
    layer.mode = "select"
    viewer.dims.set_point(0, 5 * SPACING[0])
    position = tuple(np.array([5, 21, 24]) * SPACING)  # in nucleus 2's cell, off its point
    cells = np.zeros((10, 40, 40), np.int32)
    cells[3:7, 17:28, 17:28] = 2
    viewer.add_labels(cells, name="cell_labels", scale=SPACING)
    viewer.layers.selection.active = layer
    for kind, run, pos, dragging in (
            ("mouse_press", mouse_press_callbacks, (10, 10), False),
            ("mouse_move", mouse_move_callbacks, (13, 10), True),
            ("mouse_release", mouse_release_callbacks, (13, 10), False)):
        event = ReadOnlyWrapper(Event(
            type=kind, is_dragging=dragging, modifiers=[], pos=np.array(pos),
            position=position, view_direction=None, dims_displayed=[1, 2],
            dims_point=[5 * SPACING[0], 0, 0]))
        run(viewer, event)
        run(layer, event)
    QApplication.processEvents()
    assert ed._selected_ids() == [2]
