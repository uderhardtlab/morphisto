"""SuspectNavigator: the napari dock that walks the ranker's suspects in the
order of ``ranked_with_random`` (every tenth place a random label), filters by
kind, highlights the current label, and adds it to the crop selection."""
import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

_root = Path(__file__).resolve().parent.parent
for _p in (str(_root / "src"), str(_root)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

napari = pytest.importorskip("napari")

import label_suspects as ls  # noqa: E402
import review_highlight as rh  # noqa: E402
import suspect_navigator as sn  # noqa: E402

SPACING = (2.0, 0.5, 0.5)
N = 24


def _labels():
    """Label k (1 .. N) is a 2 x 3 x 3 block on a grid."""
    labels = np.zeros((6, 60, 60), np.int32)
    for k in range(1, N + 1):
        row, col = divmod(k - 1, 6)
        labels[2:4, 5 + 12 * row:8 + 12 * row, 5 + 8 * col:8 + 8 * col] = k
    return labels


def _suspects(labels):
    """Scored table: label k has score k / N, p_split falls with k."""
    rows = []
    for k in range(1, N + 1):
        z, y, x = (float(v.mean()) for v in np.nonzero(labels == k))
        rows.append({"label_id": k, "centroid_z": z, "centroid_y": y,
                     "centroid_x": x, "p_split": 1.0 - k / N, "p_merge": 0.1,
                     "p_deleted": 0.0, "p_reshaped": 0.05, "score": k / N})
    table = pd.DataFrame(rows).sort_values("score", ascending=False,
                                           ignore_index=True)
    table["rank"] = np.arange(1, len(table) + 1)
    table["model"] = "m"
    return table


@pytest.fixture
def navigator():
    viewer = napari.Viewer(show=False)
    labels = _labels()
    viewer.add_labels(labels, name="Segmentation", scale=SPACING)
    added = []
    nav = sn.SuspectNavigator(viewer, labels, _suspects(labels), SPACING,
                              add_to_selection=added.append)
    yield nav, viewer, labels, added
    viewer.close()


def _walk(nav, count):
    seen = [nav.current()]
    for _ in range(count - 1):
        nav.next_button.click()
        seen.append(nav.current())
    return seen


def test_navigator_walks_in_rank_order_with_random_every_tenth(navigator):
    nav, _, labels, _ = navigator
    expected = ls.ranked_with_random(_suspects(labels))
    assert _walk(nav, N) == list(expected["label_id"])
    assert list(expected["role"][[9, 19]]) == ["random", "random"]
    # the ninth step lands on the first random place
    nav.set_position(9)
    assert nav.current() == int(expected["label_id"][9])
    assert "[random]" in nav.status.text()
    nav.set_position(0)
    assert "[random]" not in nav.status.text()


def test_previous_and_next_stop_at_the_ends(navigator):
    nav, *_ = navigator
    first = nav.current()
    nav.previous_button.click()
    assert nav.current() == first
    nav.set_position(N - 1)
    last = nav.current()
    nav.next_button.click()
    assert nav.current() == last


def test_status_line_names_position_id_and_probabilities(navigator):
    nav, *_ = navigator
    text = nav.status.text()
    assert text.startswith(f"1/{N}  id {nav.current()}  score 1.00")
    assert "split 0.00" in text and "merge 0.10" in text
    assert "deleted 0.00" in text and "reshaped 0.05" in text


def test_kind_filter(navigator):
    nav, viewer, labels, _ = navigator
    assert [nav.kind_box.itemText(i) for i in range(nav.kind_box.count())] == [
        "all", "split", "merge", "deleted", "reshaped"]
    nav.set_position(5)
    nav.kind_box.setCurrentText("split")
    assert nav.position == 0                          # a new list starts over
    expected = ls.ranked_with_random(_suspects(labels), kind="split")
    assert _walk(nav, N) == list(expected["label_id"])
    # split falls with the label number: label 1 first, not label N
    nav.set_position(0)
    assert nav.current() == 1
    # the points layer follows the filter and is coloured by it
    layer = viewer.layers[sn.POINTS_LAYER]
    first = np.asarray(layer.data)[0]
    np.testing.assert_allclose(first, np.multiply(
        _suspects(labels).set_index("label_id").loc[1, list(ls.CENTROIDS)]
        .to_numpy(float), SPACING))
    nav.kind_box.setCurrentText("all")
    assert nav.current() == N
    first = np.asarray(viewer.layers[sn.POINTS_LAYER].data)[0]
    assert first[0] == pytest.approx(
        _suspects(labels).set_index("label_id").loc[N, "centroid_z"] * SPACING[0])


def test_points_layer_is_one_layer_coloured_by_score(navigator):
    nav, viewer, labels, _ = navigator
    layers = [layer for layer in viewer.layers if layer.name == sn.POINTS_LAYER]
    assert len(layers) == 1 and len(layers[0].data) == N
    values = np.asarray(layers[0].features["value"], float)
    assert values.max() == pytest.approx(1.0) and values.min() == pytest.approx(1 / N)
    nav.kind_box.setCurrentText("merge")
    assert len([layer for layer in viewer.layers if layer.name == sn.POINTS_LAYER]) == 1


def test_add_to_selection_called_with_current_id(navigator):
    nav, _, _, added = navigator
    nav.next_button.click()
    expected = nav.current()
    nav.add_button.click()
    assert added == [expected]
    nav.next_button.click()
    nav.add_button.click()
    assert added == [expected, nav.current()]


def test_add_button_disabled_with_a_hint_without_a_selection_target():
    viewer = napari.Viewer(show=False)
    try:
        labels = _labels()
        nav = sn.SuspectNavigator(viewer, labels, _suspects(labels), SPACING)
        assert not nav.add_button.isEnabled()
        assert "crop repair" in nav.add_button.toolTip().lower()
        nav.set_add_to_selection(lambda label_id: None)
        assert nav.add_button.isEnabled()
    finally:
        viewer.close()


def test_highlight_follows_current(navigator):
    nav, viewer, labels, _ = navigator
    layer = viewer.layers[rh.HIGHLIGHT_LAYER]
    assert int((layer.data == 1).sum()) == int((labels == nav.current()).sum())
    nav.next_button.click()
    assert int((layer.data == 1).sum()) == int((labels == nav.current()).sum())
    assert layer.visible and viewer.layers[rh.RING_LAYER].visible
    # the ring sits on the label
    ring = np.asarray(viewer.layers[rh.RING_LAYER].data)[0]
    where = np.argwhere(labels == nav.current()).mean(axis=0) * SPACING
    np.testing.assert_allclose(ring, where, atol=1.0)


def test_big_label_beyond_the_local_window_is_boxed_whole():
    viewer = napari.Viewer(show=False)
    try:
        labels = np.zeros((8, 200, 200), np.int32)
        labels[1:7, 5:195, 100:104] = 3                  # a 95 um bar in Y
        table = _suspects(_labels()).iloc[:1].copy()
        table["label_id"] = 3
        table[list(ls.CENTROIDS)] = [3.5, 100.0, 101.5]
        nav = sn.SuspectNavigator(viewer, labels, table, SPACING)
        layer = viewer.layers[rh.HIGHLIGHT_LAYER]
        assert int((layer.data == 1).sum()) == int((labels == 3).sum())
    finally:
        viewer.close()


def test_a_label_missing_from_the_volume_hides_the_highlight(navigator):
    nav, viewer, labels, _ = navigator
    table = _suspects(labels)
    table.loc[0, "label_id"] = 999
    nav2 = sn.SuspectNavigator(viewer, labels, table, SPACING)
    assert nav2.current() == 999
    assert not viewer.layers[rh.HIGHLIGHT_LAYER].visible


def test_no_suspects_disables_the_buttons():
    viewer = napari.Viewer(show=False)
    try:
        labels = _labels()
        nav = sn.SuspectNavigator(viewer, labels, _suspects(labels).iloc[:0],
                                  SPACING, add_to_selection=lambda i: None)
        assert nav.current() == 0
        assert not nav.next_button.isEnabled() and not nav.add_button.isEnabled()
        assert "no suspects" in nav.status.text().lower()
    finally:
        viewer.close()


def test_navigator_never_edits_the_labels(navigator):
    nav, viewer, labels, _ = navigator
    before = labels.copy()
    layer = viewer.layers["Segmentation"]
    for _ in range(5):
        nav.next_button.click()
    nav.add_button.click()
    np.testing.assert_array_equal(labels, before)
    np.testing.assert_array_equal(layer.data, before)


def test_crop_repair_widget_add_label_is_idempotent():
    import repair_widget as rw

    viewer = napari.Viewer(show=False)
    try:
        labels = _labels()
        image = np.zeros(labels.shape, np.float32)
        viewer.add_labels(labels, name="Segmentation", scale=SPACING)
        # the widget makes its output folder: build it in a temporary place
        import tempfile

        with tempfile.TemporaryDirectory() as folder:
            widget = rw.CropRepairModeWidget(viewer, image, labels, SPACING,
                                             output_dir=folder,
                                             source_range=(0.0, 1.0))
            widget.add_label(4)
            widget.add_label(4)
            widget.add_label(9)
            assert widget.selected_labels == [4, 9]
            assert widget.selection_count.text() == "Selected: 2 masks"
            assert widget.btn_generate.isEnabled()
            widget.add_label(0)                          # background: ignored
            assert widget.selected_labels == [4, 9]
    finally:
        viewer.close()


def test_status_line_says_why_a_checked_label_is_listed():
    labels = _labels()
    table = _suspects(labels)
    table["note"] = ""
    table.loc[table["score"].idxmax(), "note"] = "large 812 um3"
    viewer = napari.Viewer(show=False)
    try:
        nav = sn.SuspectNavigator(viewer, labels, table, SPACING)
        assert "large 812 um3" in nav.status.text()
        nav.next()
        assert "um3" not in nav.status.text()
    finally:
        viewer.close()
