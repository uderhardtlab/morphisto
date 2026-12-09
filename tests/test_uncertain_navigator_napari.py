"""UncertainCellNavigator in napari: the cell under review is outlined in
yellow (bounding-box sized layer placed in the volume) with a yellow ring
around it, both on top of every other layer; no crosshair.
"""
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

import interactive_classifier as icl  # noqa: E402

SPACING = (2.0, 1.0, 1.0)
HIGHLIGHT = "_review_highlight"


def _labels():
    """Six box nuclei of different sizes; odd ids are bright (positive)."""
    labels = np.zeros((10, 40, 60), np.int32)
    intensity = np.full(labels.shape, 10.0, np.float32)
    for lid in range(1, 7):
        y, x = 5 + 18 * ((lid - 1) // 3), 5 + 18 * ((lid - 1) % 3)
        labels[2:2 + lid % 4 + 3, y:y + 6 + lid, x:x + 5] = lid
        if lid % 2:
            intensity[labels == lid] = 200.0
    return labels, intensity


@pytest.fixture
def navigator():
    labels, intensity = _labels()
    viewer = napari.Viewer(show=False)
    viewer.add_shapes(np.array([[[0, 0, 0], [0, 5, 5]]]), shape_type="line",
                      name="_review_crosshair")              # from an old navigator
    clf = icl.InteractiveCellClassifier(
        viewer=viewer, labels=labels, marker={"int": intensity},
        voxel_spacing=SPACING,
        config=icl.ClassifierConfig(ring_radius_um=2.0, min_samples_per_class=1))
    clf.setup_layers()
    clf._annotations = {1: icl.CLASS_POSITIVE, 2: icl.CLASS_NEGATIVE}
    assert clf.train(feature_mode="ring")
    clf.predict()
    active = viewer.layers.selection.active
    nav = icl.UncertainCellNavigator(clf, prob_margin=0.5)
    yield nav, active
    viewer.close()


def _current(nav):
    return nav._uncertain_cells[nav._current_idx][0]


def _assert_highlights(nav, label_id):
    layer = nav.viewer.layers[HIGHLIGHT]
    labels = nav.classifier.labels
    zz, yy, xx = np.nonzero(labels == label_id)
    start = (zz.min(), yy.min(), xx.min())
    assert layer.visible
    # the box and a voxel around it, for the outline to close
    assert layer.data.shape == (np.ptp(zz) + 3, np.ptp(yy) + 3, np.ptp(xx) + 3)
    assert int(layer.data.astype(bool).sum()) == len(zz)
    np.testing.assert_allclose(layer.translate, np.multiply(np.subtract(start, 1), SPACING))
    np.testing.assert_allclose(layer.scale, SPACING)
    np.testing.assert_allclose(layer.colormap.map(1), [1.0, 1.0, 0.0, 1.0])
    assert layer.contour >= 2 and layer.opacity == 1.0      # outlined: the signal shows
    ring = nav.viewer.layers[icl.HIGHLIGHT_RING_LAYER]
    assert ring.visible and ring.symbol[0].value == "disc" and ring.out_of_slice_display
    np.testing.assert_allclose(ring.data, [np.multiply(
        nav.classifier._centroids[label_id], SPACING)])
    extent = np.multiply((np.ptp(zz) + 1, np.ptp(yy) + 1, np.ptp(xx) + 1), SPACING)
    assert ring.size[0] >= extent[1:].max() + 10                 # well around the cell
    np.testing.assert_allclose(ring.border_color[0], [1.0, 1.0, 0.0, 1.0])
    assert ring.face_color[0][3] == 0                             # a circle line
    names = [lyr.name for lyr in nav.viewer.layers]
    assert set(names[-2:]) == {HIGHLIGHT, icl.HIGHLIGHT_RING_LAYER}  # on top


def test_current_cell_is_yellow_without_crosshair(navigator):
    nav, active = navigator
    assert "_review_crosshair" not in nav.viewer.layers
    assert nav.viewer.layers.selection.active is active       # selection untouched
    _assert_highlights(nav, _current(nav))
    first = _current(nav)
    nav._go_next()
    assert _current(nav) != first
    _assert_highlights(nav, _current(nav))


def test_highlight_follows_review_and_hides_when_done(navigator):
    nav, _ = navigator
    while nav._uncertain_cells:
        nav._assign_current(True)
        if nav._uncertain_cells:
            _assert_highlights(nav, _current(nav))
    assert not nav.viewer.layers[HIGHLIGHT].visible
    assert not nav.viewer.layers[icl.HIGHLIGHT_RING_LAYER].visible


def test_the_highlight_stays_on_top_of_layers_added_later(navigator):
    nav, active = navigator
    nav.viewer.add_labels(np.zeros((4, 4, 4), np.uint8), name="added later")
    nav.viewer.layers.selection.active = active
    nav._go_next()
    _assert_highlights(nav, _current(nav))
    assert nav.viewer.layers.selection.active is active       # selection untouched


def _pick(nav, label_id):
    """A click on *label_id* with napari's picker on the 'nuclei' layer."""
    nav.viewer.layers["nuclei"].selected_label = label_id


def test_any_cell_can_be_picked_and_reclassified(navigator):
    nav, _ = navigator
    center = tuple(nav.viewer.camera.center)
    n_listed = len(nav._uncertain_cells)
    _pick(nav, 1)                                     # annotated, not in the list
    assert nav._picked == 1 and "label 1" in nav._info_label.text().lower()
    _assert_highlights(nav, 1)
    assert tuple(nav.viewer.camera.center) == center  # the user is looking at it
    nav._assign_current(False)
    assert nav.classifier._annotations[1] == icl.CLASS_NEGATIVE
    assert nav._picked is None and len(nav._uncertain_cells) == n_listed
    assert "1 new since last training" in nav._pool_label.text()


def test_picked_cell_from_the_list_leaves_it(navigator):
    nav, _ = navigator
    lid = nav._uncertain_cells[-1][0]
    _pick(nav, lid)
    nav._assign_current(True)
    assert lid not in [c for c, _ in nav._uncertain_cells]
    assert nav.classifier._annotations[lid] == icl.CLASS_POSITIVE


def test_picked_cell_can_be_deleted(navigator):
    nav, _ = navigator
    _pick(nav, 2)
    nav._delete_current()
    assert 2 not in nav.classifier._all_labels and nav._picked is None


def test_prev_next_return_to_the_list(navigator):
    nav, _ = navigator
    first = _current(nav)
    _pick(nav, 1)
    nav._go_next()
    assert nav._picked is None and _current(nav) == first
    _assert_highlights(nav, first)


def test_pick_button_enters_pick_mode(navigator):
    nav, _ = navigator
    nav._pick_btn.click()
    layer = nav.viewer.layers["nuclei"]
    assert layer.mode == "pick" and nav.viewer.layers.selection.active is layer


def test_reclassified_point_changes_layer(navigator):
    nav, _ = navigator
    clf = nav.classifier
    clf._sync_annotations_to_points()                 # as after loading a session
    clf.assign_class(1, positive=False)
    clf.sync_points()                                 # 'Set up training' re-reads points

    def on(name):
        return [int(clf.labels[tuple(np.round(p).astype(int))])
                for p in clf.viewer.layers[name].data]

    assert clf._annotations[1] == icl.CLASS_NEGATIVE
    assert 1 not in on("positive_points") and on("negative_points").count(1) == 1


@pytest.fixture
def sphere_navigator():
    """Cells shown as centroid spheres of 2 um (spacing 2, 1, 1: +-1 plane)."""
    labels, intensity = _labels()
    viewer = napari.Viewer(show=False)
    clf = icl.InteractiveCellClassifier(
        viewer=viewer, labels=labels, marker={"int": intensity}, voxel_spacing=SPACING,
        config=icl.ClassifierConfig(ring_radius_um=2.0, min_samples_per_class=1,
                                    cell_view="spheres", centroid_radius_um=2.0))
    clf.setup_layers()
    clf._annotations = {1: icl.CLASS_POSITIVE, 2: icl.CLASS_NEGATIVE}
    assert clf.train(feature_mode="ring")
    clf.predict()
    nav = icl.UncertainCellNavigator(clf, prob_margin=0.5)
    yield nav
    viewer.close()


def test_sphere_view_shows_sphere_outlines(sphere_navigator):
    nav = sphere_navigator
    layer = nav.viewer.layers[icl.SPHERES_LAYER]
    np.testing.assert_array_equal(layer.data, nav.classifier.sphere_labels())
    assert layer.contour >= 1 and not nav.viewer.layers["nuclei"].visible


def test_sphere_view_paints_classes_on_the_spheres(sphere_navigator):
    nav = sphere_navigator
    clf = nav.classifier
    shown = nav.viewer.layers["predictions"].data
    painted = np.zeros(shown.shape, bool)
    for lid in (1, 2):
        region, sphere = clf._sphere_region(lid)
        assert (shown[region][sphere] == clf._annotations[lid]).all()
        painted[region] |= sphere
    mask_only = np.isin(clf.labels, [1, 2]) & ~painted
    assert mask_only.any() and not shown[mask_only].any()   # not the masks

    clf.config.centroid_radius_um = 1.0                       # smaller sphere
    clf._update_predictions_layer()
    region, sphere = clf._sphere_region(1)
    spheres = nav.viewer.layers[icl.SPHERES_LAYER].data
    assert int((spheres == 1).sum()) == int(sphere.sum()) == 5


def test_spheres_are_picked_and_outlined(sphere_navigator):
    nav = sphere_navigator
    nav.viewer.layers[icl.SPHERES_LAYER].selected_label = 1
    assert nav._picked == 1
    region, sphere = nav.classifier._sphere_region(1)
    layer = nav.viewer.layers[HIGHLIGHT]
    assert layer.visible and int(layer.data.astype(bool).sum()) == int(sphere.sum())
    np.testing.assert_allclose(layer.translate,
                               np.multiply([s.start - 1 for s in region], SPACING))
    assert layer.contour >= 2                                 # the signal stays visible
    nav._pick_btn.click()
    assert nav.viewer.layers[icl.SPHERES_LAYER].mode == "pick"


def test_point_in_a_sphere_counts_for_its_cell(sphere_navigator):
    nav = sphere_navigator
    clf = nav.classifier
    clf.config.centroid_radius_um = 4.0                       # wider than the mask
    clf._update_predictions_layer()
    outside = np.argwhere((clf.sphere_labels() == 3) & (clf.labels != 3))[0]
    nav.viewer.layers["positive_points"].data = outside[None].astype(float)
    clf.sync_points()
    assert clf._annotations[3] == icl.CLASS_POSITIVE


def test_deleted_cell_leaves_the_spheres(sphere_navigator):
    nav = sphere_navigator
    clf = nav.classifier
    region, sphere = clf._sphere_region(2)
    clf.delete_labels(2)
    assert not nav.viewer.layers["predictions"].data[region][sphere].any()
    assert not (nav.viewer.layers[icl.SPHERES_LAYER].data == 2).any()


# ----------------------------------------------------------------------------
# Split: an undersegmented cell replaced by one cell per placed centre
# ----------------------------------------------------------------------------

def _ends(clf, label_id):
    """Two centres inside *label_id*: near both ends of its longest axis (y)."""
    voxels = np.argwhere(clf.labels == label_id)
    mid = np.round(voxels.mean(axis=0))
    lo, hi = voxels[:, 1].min(), voxels[:, 1].max()
    return np.array([[mid[0], lo + 1, mid[2]], [mid[0], hi - 1, mid[2]]])


def _start_split(nav, label_id):
    _pick(nav, label_id)
    nav._split_btn.click()
    return nav.viewer.layers[icl.SPLIT_CENTRES_LAYER]


RED, GREY = [1.0, 0.15, 0.15], [0.6, 0.6, 0.6]          # positive, negative


def test_split_places_centres_and_previews_the_pieces(navigator):
    nav, _ = navigator
    layer = _start_split(nav, 6)
    assert nav.viewer.layers.selection.active is layer and layer.mode == "add"
    assert not nav._apply_split_btn.isEnabled()                 # no centres yet
    assert "two centres" in nav._split_status.text()
    preview = nav.viewer.layers[icl.SPLIT_PREVIEW_LAYER]
    undivided = int(preview.data.max())
    np.testing.assert_allclose(preview.colormap.map(undivided)[:3], [1, 1, 0])  # yellow
    first, second = _ends(nav.classifier, 6)
    layer.add(first)                                            # positive: the default
    nav._split_neg_btn.click()
    layer.add(second)
    assert layer.features["positive"].tolist() == [True, False]
    # centres and pieces in the class colours of the predictions / nuclei
    np.testing.assert_allclose(layer.face_color[:, :3], [RED, GREY], atol=0.01)
    assert set(np.unique(preview.data)) == {0, 1, 2}
    np.testing.assert_allclose(preview.colormap.map(1)[:3], RED, atol=0.01)
    np.testing.assert_allclose(preview.colormap.map(2)[:3], GREY, atol=0.01)
    assert nav._apply_split_btn.isEnabled()
    for button in (nav._pos_btn, nav._neg_btn, nav._del_btn, nav._split_btn,
                   nav._prev_btn, nav._next_btn, nav._pick_btn):
        assert not button.isEnabled()                           # one thing at a time


def test_applied_split_replaces_the_cell(navigator):
    nav, _ = navigator
    clf = nav.classifier
    merged = clf.labels == 6
    layer = _start_split(nav, 6)
    first, second = _ends(clf, 6)
    layer.add(first)
    nav._split_neg_btn.click()
    layer.add(second)
    nav._nearest_btn.click()
    nav._apply_split_btn.click()
    assert 6 not in clf._all_labels and nav._splitting is None
    assert icl.SPLIT_CENTRES_LAYER not in nav.viewer.layers
    assert icl.SPLIT_PREVIEW_LAYER not in nav.viewer.layers
    new = [lid for lid in clf._all_labels if lid > 6]
    assert len(new) == 2 and np.array_equal(np.isin(clf.labels, new), merged)
    assert [clf._annotations[lid] for lid in new] == [icl.CLASS_POSITIVE,
                                                      icl.CLASS_NEGATIVE]
    assert "split into" in nav._status_label.text().lower()
    assert nav._split_btn.isEnabled() is False                   # nothing picked now
    clf.sync_points()                                            # points agree
    assert [clf._annotations[lid] for lid in new] == [icl.CLASS_POSITIVE,
                                                      icl.CLASS_NEGATIVE]


def test_cancelled_split_changes_nothing(navigator):
    nav, _ = navigator
    clf = nav.classifier
    before = clf.labels.copy()
    layer = _start_split(nav, 6)
    for centre in _ends(clf, 6):
        layer.add(centre)
    nav._cancel_split_btn.click()
    assert icl.SPLIT_CENTRES_LAYER not in nav.viewer.layers and nav._splitting is None
    np.testing.assert_array_equal(clf.labels, before)
    assert nav._split_btn.isEnabled() and nav._picked == 6       # still under review


def test_centre_outside_the_cell_is_refused(navigator):
    nav, _ = navigator
    layer = _start_split(nav, 6)
    first, _ = _ends(nav.classifier, 6)
    layer.add(first)
    layer.add([0, 0, 0])
    assert "outside" in nav._split_status.text()
    assert not nav._apply_split_btn.isEnabled()
    layer.selected_data = {1}
    layer.remove_selected()
    layer.add(_ends(nav.classifier, 6)[1])
    assert nav._apply_split_btn.isEnabled()


def test_selected_centres_change_class(navigator):
    nav, _ = navigator
    layer = _start_split(nav, 6)
    for centre in _ends(nav.classifier, 6):
        layer.add(centre)
    nav._split_neg_btn.click()                       # add mode: the next one only
    assert layer.features["positive"].tolist() == [True, True]
    layer.mode = "select"
    layer.selected_data = {0}
    nav._split_neg_btn.click()
    assert layer.features["positive"].tolist() == [False, True]
    np.testing.assert_allclose(layer.face_color[:, :3], [GREY, RED], atol=0.01)
    preview = nav.viewer.layers[icl.SPLIT_PREVIEW_LAYER]
    np.testing.assert_allclose(preview.colormap.map(1)[:3], GREY, atol=0.01)


def test_pieces_of_one_class_are_told_apart(navigator):
    nav, _ = navigator
    layer = _start_split(nav, 6)
    for centre in _ends(nav.classifier, 6):
        layer.add(centre)                                       # both positive
    one, two = (nav.viewer.layers[icl.SPLIT_PREVIEW_LAYER].colormap.map(i)[:3]
                for i in (1, 2))
    assert not np.allclose(one, two)
    assert one[0] > one[1] and two[0] > two[1]                  # both red


def test_split_cell_shows_as_two_spheres(sphere_navigator):
    nav = sphere_navigator
    clf = nav.classifier
    nav.viewer.layers[icl.SPHERES_LAYER].selected_label = 6
    nav._split_btn.click()
    layer = nav.viewer.layers[icl.SPLIT_CENTRES_LAYER]
    centres = _ends(clf, 6)
    for centre in centres:
        layer.add(centre)
    classes = nav.viewer.layers[icl.NUCLEI_CLASSES_LAYER].colormap
    np.testing.assert_allclose(layer.face_color[0], classes.map(1), atol=0.01)
    nav._apply_split_btn.click()
    spheres = nav.viewer.layers[icl.SPHERES_LAYER].data
    new = [lid for lid in clf._all_labels if lid > 6]
    assert [spheres[tuple(c.astype(int))] for c in centres] == new
    assert not (spheres == 6).any()
    np.testing.assert_array_equal(nav.viewer.layers[icl.NUCLEI_CLASSES_LAYER].data,
                                  _class_volume(clf))


# ----------------------------------------------------------------------------
# Classes on the nucleus masks (sphere view)
# ----------------------------------------------------------------------------

def _class_volume(clf):
    """1 positive, 2 negative, 0 unclassified -- on the nucleus masks."""
    lut = np.zeros(int(clf.labels.max()) + 1, np.uint8)
    for lid in clf._all_labels:
        lut[lid] = {"positive": 1, "negative": 2}.get(clf.get_label_class(lid), 0)
    return lut[clf.labels]


def test_sphere_view_shows_the_classes_on_the_nuclei(sphere_navigator):
    nav = sphere_navigator
    clf = nav.classifier
    layer = nav.viewer.layers[icl.NUCLEI_CLASSES_LAYER]
    assert layer.visible and layer.contour >= 1               # outlines
    np.testing.assert_allclose(layer.colormap.map(1)[:3], [1.0, 0.15, 0.15], atol=0.01)
    assert layer.colormap.map(2)[3] > 0                       # negatives shown too
    np.testing.assert_array_equal(layer.data, _class_volume(clf))
    nav._pick_btn.click()
    assert nav.viewer.layers.selection.active.name == icl.SPHERES_LAYER
    clf.assign_class(2, positive=True)                        # one cell changes
    np.testing.assert_array_equal(layer.data, _class_volume(clf))
    clf.delete_labels(4)                                      # labels change
    np.testing.assert_array_equal(layer.data, _class_volume(clf))


def test_mask_view_needs_no_second_class_layer(navigator):
    nav, _ = navigator
    assert icl.NUCLEI_CLASSES_LAYER not in nav.viewer.layers
