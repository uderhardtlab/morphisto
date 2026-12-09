"""review_highlight: the label under review outlined in yellow -- a second
label in magenta -- with a yellow ring well around, on top of every layer;
the same in every review of notebooks F and G (no boxes, no crosshairs)."""
import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np  # noqa: E402
import pytest  # noqa: E402
from scipy import ndimage  # noqa: E402

_root = Path(__file__).resolve().parent.parent
for _p in (str(_root / "src"), str(_root), str(_root / "tests")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

napari = pytest.importorskip("napari")

import class_colors as cc  # noqa: E402
import review_highlight as rh  # noqa: E402

SPACING = (2.0, 0.5, 0.5)


def _labels():
    """Label 3, and label 7 touching it."""
    labels = np.zeros((10, 40, 60), np.int32)
    labels[2:5, 5:12, 5:10] = 3
    labels[3:6, 5:9, 10:30] = 7
    return labels


def _box(mask):
    return tuple(slice(int(i.min()), int(i.max()) + 1) for i in np.nonzero(mask))


def _centre(box):
    return [(s.start + s.stop - 1) / 2 for s in box]


@pytest.fixture
def viewer():
    v = napari.Viewer(show=False)
    v.add_image(np.zeros((10, 40, 60), np.float32), name="signal", scale=SPACING)
    yield v
    v.close()


def test_one_label_outlined_in_yellow_over_its_box(viewer):
    labels = _labels()
    active = viewer.layers.selection.active
    assert rh.show_labels(viewer, labels, [3], ndimage.find_objects(labels), SPACING)
    layer = viewer.layers[rh.HIGHLIGHT_LAYER]
    box = _box(labels == 3)
    # a free voxel on every side: the outline closes at the box's edge
    np.testing.assert_array_equal(layer.data, np.pad(labels[box] == 3, 1))
    np.testing.assert_allclose(layer.translate,
                               (np.array([s.start for s in box]) - 1) * SPACING)
    np.testing.assert_allclose(layer.scale, SPACING)
    assert layer.visible and layer.contour == rh.OUTLINE >= 2 and layer.opacity == 1.0
    np.testing.assert_allclose(layer.colormap.map(1), [1.0, 1.0, 0.0, 1.0])
    assert viewer.layers.selection.active is active             # the user's layer kept


def test_the_outline_closes_at_the_box_edge(viewer):
    from napari.layers.labels._labels_utils import get_contours

    labels = _labels()
    rh.show_labels(viewer, labels, [3], ndimage.find_objects(labels), SPACING)
    plane = viewer.layers[rh.HIGHLIGHT_LAYER].data[2]           # z = 3
    outline = get_contours(plane, rh.OUTLINE, 0) > 0
    rim = plane.astype(bool) & ~ndimage.binary_erosion(plane.astype(bool))
    assert rim.sum() > 0 and outline[rim].all()


def test_a_second_label_in_magenta_and_one_ring_around_both(viewer):
    from napari.utils.colormaps.standardize_color import transform_color

    labels = _labels()
    rh.show_labels(viewer, labels, [3, 7], ndimage.find_objects(labels), SPACING)
    layer = viewer.layers[rh.HIGHLIGHT_LAYER]
    box = _box(np.isin(labels, [3, 7]))
    crop = labels[box]
    np.testing.assert_array_equal(
        layer.data, np.pad(np.select([crop == 3, crop == 7], [1, 2]), 1))
    np.testing.assert_allclose(layer.colormap.map(2), rh.SECOND_RGBA)
    for rgba in (cc.POSITIVE_RGBA, cc.NEGATIVE_RGBA, transform_color(cc.NO_CLASS_HEX)[0]):
        for value in (1, 2):                                    # no class colour
            assert not np.allclose(layer.colormap.map(value), rgba, atol=0.1)
    ring = viewer.layers[rh.RING_LAYER]
    np.testing.assert_allclose(ring.data, [np.multiply(_centre(box), SPACING)])
    extent = max((s.stop - s.start) * v for s, v in zip(box[1:], SPACING[1:]))
    assert ring.size[0] == pytest.approx(max(rh.RING_MIN_UM, extent + 2 * rh.RING_MARGIN_UM))
    assert ring.visible and ring.out_of_slice_display
    _assert_thin_circle(ring)


def _assert_thin_circle(ring):
    """A yellow circle line as wide whatever its size -- no band."""
    assert ring.symbol[0].value == "disc" and ring.face_color[0][3] == 0
    np.testing.assert_allclose(ring.border_color[0], rh.FIRST_RGBA)
    assert not ring.border_width_is_relative
    assert ring.border_width[0] == pytest.approx(rh.RING_LINE_UM)


def test_ring_at_a_given_centre(viewer):
    labels = _labels()
    rh.show_labels(viewer, labels, [3], ndimage.find_objects(labels), SPACING,
                   centre=(3.0, 8.0, 7.0))
    np.testing.assert_allclose(viewer.layers[rh.RING_LAYER].data,
                               [np.multiply((3.0, 8.0, 7.0), SPACING)])


def test_a_crop_is_placed_by_its_translate(viewer):
    labels, offset = _labels(), (4.0, 10.0, 20.0)
    rh.show_labels(viewer, labels, [3], ndimage.find_objects(labels), SPACING,
                   translate=offset)
    box = _box(labels == 3)
    np.testing.assert_allclose(
        viewer.layers[rh.HIGHLIGHT_LAYER].translate,
        np.add(offset, (np.array([s.start for s in box]) - 1) * SPACING))
    np.testing.assert_allclose(viewer.layers[rh.RING_LAYER].data,
                               [np.add(offset, np.multiply(_centre(box), SPACING))])


def test_a_mask_of_its_own(viewer):
    box = (slice(2, 5), slice(4, 9), slice(6, 9))
    mask = np.zeros((3, 5, 3), bool)
    mask[1, 1:4, 1] = True
    rh.show_mask(viewer, box, mask, SPACING)
    layer = viewer.layers[rh.HIGHLIGHT_LAYER]
    np.testing.assert_array_equal(layer.data, np.pad(mask, 1))
    np.testing.assert_allclose(layer.translate, np.multiply((1, 3, 5), SPACING))


def test_on_top_of_every_layer_in_one_layer(viewer):
    labels = _labels()
    boxes = ndimage.find_objects(labels)
    rh.show_labels(viewer, labels, [3], boxes, SPACING)
    first = viewer.layers[rh.HIGHLIGHT_LAYER]
    viewer.add_labels(np.zeros((4, 4, 4), np.uint8), name="added later")
    rh.show_labels(viewer, labels, [7], boxes, SPACING)
    names = [layer.name for layer in viewer.layers]
    assert set(names[-2:]) == {rh.HIGHLIGHT_LAYER, rh.RING_LAYER}
    assert viewer.layers[rh.HIGHLIGHT_LAYER] is first           # the same layer
    assert int((first.data == 1).sum()) == int((labels == 7).sum())


def test_a_label_not_there_hides_the_highlight(viewer):
    labels = _labels()
    boxes = ndimage.find_objects(labels)
    rh.show_labels(viewer, labels, [3], boxes, SPACING)
    assert not rh.show_labels(viewer, labels, [99], boxes, SPACING)
    assert not viewer.layers[rh.HIGHLIGHT_LAYER].visible
    assert not viewer.layers[rh.RING_LAYER].visible
    assert rh.show_labels(viewer, labels, [99, 7], boxes, SPACING)  # magenta alone
    assert set(np.unique(viewer.layers[rh.HIGHLIGHT_LAYER].data)) == {0, 2}
    assert viewer.layers[rh.HIGHLIGHT_LAYER].visible and viewer.layers[rh.RING_LAYER].visible
    rh.hide(viewer)
    assert not viewer.layers[rh.HIGHLIGHT_LAYER].visible


def test_hide_without_a_highlight_does_nothing(viewer):
    rh.hide(viewer)
    assert rh.HIGHLIGHT_LAYER not in viewer.layers


def test_an_older_highlight_layer_is_outlined_in_both_colours(viewer):
    # an open session: F's highlight layer of before, a yellow fill
    from napari.utils import DirectLabelColormap

    viewer.add_labels(np.zeros((3, 3, 3), np.uint8), name=rh.HIGHLIGHT_LAYER, opacity=0.7,
                      colormap=DirectLabelColormap(color_dict={
                          None: "transparent", 0: "transparent", 1: (1.0, 1.0, 0.0, 1.0)}))
    viewer.add_points(np.zeros((1, 3)), name=rh.RING_LAYER, symbol="ring", size=30.0,
                      face_color=np.array([[1.0, 1.0, 0.0, 1.0]]), border_width=0)
    labels = _labels()
    rh.show_labels(viewer, labels, [3, 7], ndimage.find_objects(labels), SPACING)
    layer = viewer.layers[rh.HIGHLIGHT_LAYER]
    np.testing.assert_allclose(layer.colormap.map(2), rh.SECOND_RGBA)
    assert layer.contour == rh.OUTLINE and layer.opacity == 1.0
    _assert_thin_circle(viewer.layers[rh.RING_LAYER])           # the band of before


def test_old_boxes_and_crosshairs_are_removed(viewer):
    assert set(rh.OLD_LAYERS) >= {"_review_crosshair", "_small_highlight", "_merge_crosshair",
                                  "_touch_highlight", "_shape_highlight", "_large_highlight"}
    for name in rh.OLD_LAYERS:
        viewer.add_shapes(np.array([[[0, 0, 0], [0, 5, 5]]]), shape_type="line", name=name)
    rh.remove_old_layers(viewer)
    assert not any(name in viewer.layers for name in rh.OLD_LAYERS)
    assert "signal" in viewer.layers


# ----------------------------------------------------------------------------
# Every review outlines this way
# ----------------------------------------------------------------------------

def _old_boxes(viewer, *names):
    for name in names:
        viewer.add_shapes(np.array([[[0, 0, 0], [0, 5, 5]]]), shape_type="line", name=name)


def _cells():
    """Cell 5, small, touching the big cell 4; cells 10 and 11 apart."""
    cells = np.zeros((10, 40, 60), np.int32)
    cells[2:8, 5:25, 5:25] = 4
    cells[3:5, 10:13, 25:28] = 5
    cells[2:8, 5:25, 32:42] = 10
    cells[2:8, 5:25, 44:54] = 11
    return cells


def test_small_label_review_outlines_the_label_and_its_neighbour(viewer):
    from cell_segmentation import SmallLabelReviewer

    cells = _cells()
    viewer.add_labels(cells, name="cell_labels", scale=SPACING)
    viewer.add_labels(np.zeros_like(cells), name="labels", scale=SPACING)
    _old_boxes(viewer, "_small_highlight", "_merge_crosshair")
    rev = SmallLabelReviewer(viewer=viewer, voxel_spacing=SPACING, size_percentile=10)
    assert [c["label_id"] for c in rev._candidates] == [5]
    layer = viewer.layers[rh.HIGHLIGHT_LAYER]
    assert int((layer.data == 1).sum()) == int((cells == 5).sum())   # yellow
    assert int((layer.data == 2).sum()) == int((cells == 4).sum())   # magenta
    assert viewer.layers[rh.RING_LAYER].visible
    assert "_small_highlight" not in viewer.layers and "_merge_crosshair" not in viewer.layers
    text = rev._info_label.text()
    assert "5(yellow)" in text and "4(magenta)" in text


@pytest.fixture
def classifier():
    import interactive_classifier as icl
    from test_uncertain_navigator_napari import SPACING as E_SPACING
    from test_uncertain_navigator_napari import _labels as e_labels

    labels, intensity = e_labels()
    v = napari.Viewer(show=False)
    clf = icl.InteractiveCellClassifier(
        viewer=v, labels=labels, marker={"int": intensity}, voxel_spacing=E_SPACING,
        config=icl.ClassifierConfig(ring_radius_um=2.0, min_samples_per_class=1))
    clf.setup_layers()
    yield clf, E_SPACING
    v.close()


def test_shape_review_outlines_the_label_and_each_split_piece(classifier):
    from cell_segmentation import ShapeReviewer

    clf, spacing = classifier
    viewer = clf.viewer
    _old_boxes(viewer, "_shape_highlight")
    shapes = ShapeReviewer(viewer=viewer, classifier=clf, labels_layer_name="nuclei",
                           voxel_spacing=spacing, image_data=clf.marker)
    assert "_shape_highlight" not in viewer.layers
    shapes._highlight_label(3)
    layer = viewer.layers[rh.HIGHLIGHT_LAYER]
    assert int((layer.data == 1).sum()) == int((clf.labels == 3).sum())
    shapes._split_queue, shapes._split_assignments = [5], {}
    shapes._show_next_split_part()
    assert int((layer.data == 1).sum()) == int((clf.labels == 5).sum())
    assert "_shape_highlight" not in viewer.layers


def test_notebook_g_reviews_outline_the_labels():
    import json

    nb = json.loads((_root / "notebooks" / "morphisto" / "G_cell_segmentation.ipynb")
                    .read_text(encoding="utf-8"))
    cells = ["".join(c["source"]) if isinstance(c["source"], list) else c["source"]
             for c in nb["cells"] if c["cell_type"] == "code"]
    large = next(c for c in cells if "Review Large Labels" in c)
    assert "review_highlight.show_labels(" in large
    assert "review_highlight.remove_old_layers(viewer)" in large
    assert "'_large_highlight'" not in large and "shape_type='rectangle'" not in large
    small = next(c for c in cells if "SmallLabelReviewer(" in c and "Review Small" in c)
    assert "box" not in small.lower().split("small label review:")[-1]
    assert "outline" in small.lower()
