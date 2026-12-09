"""One colour per class in every view of notebook F: red positive, grey
negative -- points, layers, buttons -- and no other red or grey that could be
read as a class."""
import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

_root = Path(__file__).resolve().parent.parent
for _p in (str(_root / "src"), str(_root), str(_root / "tests")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

napari = pytest.importorskip("napari")

import class_colors as cc  # noqa: E402
import classifier_test_set as cts  # noqa: E402
import interactive_classifier as icl  # noqa: E402
from cell_segmentation import ShapeReviewer, TouchingLabelReviewer  # noqa: E402
from test_uncertain_navigator_napari import SPACING, _labels  # noqa: E402


@pytest.fixture
def panels():
    from qtpy.QtWidgets import QPushButton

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
    touch = TouchingLabelReviewer(viewer=viewer, classifier=clf,
                                  labels_layer_name="nuclei", voxel_spacing=SPACING)
    widgets = {
        "review": icl.UncertainCellNavigator(clf, prob_margin=0.5).widget,
        "touching": touch.widget,
        "shape": ShapeReviewer(viewer=viewer, classifier=clf,
                               labels_layer_name="nuclei", voxel_spacing=SPACING,
                               image_data=clf.marker).widget,
        "blind test": cts.TestSetReviewer(clf).widget,
    }
    buttons = {name: w.findChildren(QPushButton) for name, w in widgets.items()}
    yield viewer, clf, touch, buttons
    viewer.close()


def test_points_and_layers_in_the_class_colours(panels):
    viewer, clf, _, _ = panels
    for name, rgba in (("positive_points", cc.POSITIVE_RGBA),
                       ("negative_points", cc.NEGATIVE_RGBA)):
        layer = viewer.layers[name]
        layer.add([1.0, 1.0, 1.0])
        np.testing.assert_allclose(layer.face_color[-1], rgba, atol=0.01)
    predictions = viewer.layers["predictions"]
    np.testing.assert_allclose(predictions.colormap.map(1), cc.POSITIVE_RGBA, atol=0.01)
    np.testing.assert_allclose(predictions.colormap.map(2), cc.NEGATIVE_RGBA, atol=0.01)
    classes = viewer.layers[icl.NUCLEI_CLASSES_LAYER].colormap
    np.testing.assert_allclose(classes.map(1), cc.POSITIVE_RGBA, atol=0.01)
    np.testing.assert_allclose(classes.map(2), cc.NEGATIVE_RGBA, atol=0.01)


def test_every_class_button_in_its_class_colour(panels):
    _, _, _, buttons = panels
    seen = {"positive": 0, "negative": 0}
    for name, found in buttons.items():
        for button in found:
            text, style = button.text().lower(), button.styleSheet().lower()
            for cls, colour in (("positive", cc.POSITIVE_HEX),
                                ("negative", cc.NEGATIVE_HEX)):
                if cls in text:
                    seen[cls] += 1
                    assert colour.lower() in style, (name, button.text(), style)
            if "unsure" in text:
                assert cc.NO_CLASS_HEX.lower() in style
            for old in ("#4caf50", "#f44336"):                   # green / red of old
                assert old not in style, (name, button.text())
    assert seen["positive"] >= 6 and seen["negative"] >= 6


def test_touching_pair_outlined_in_no_class_colour(panels):
    import review_highlight as rh

    viewer, clf, _, _ = panels
    viewer.add_shapes(np.array([[[0, 0, 0], [0, 5, 5]]]), shape_type="line",
                      name="_touch_highlight")
    touch = TouchingLabelReviewer(viewer=viewer, classifier=clf,
                                  labels_layer_name="nuclei", voxel_spacing=SPACING)
    assert "_touch_highlight" not in viewer.layers              # boxes of before gone
    touch._pairs = [dict(label_a=1, label_b=2, vol_a=10, vol_b=12, sph_a=0.5, sph_b=0.6,
                         contact_voxels=3, contact_center=np.array([3.0, 10.0, 10.0]))]
    touch._current_idx = 0
    touch._update_display()
    layer = viewer.layers[rh.HIGHLIGHT_LAYER]
    assert set(np.unique(layer.data)) == {0, 1, 2} and layer.contour >= 2
    assert int((layer.data == 1).sum()) == int((clf.labels == 1).sum())
    assert int((layer.data == 2).sum()) == int((clf.labels == 2).sum())
    for value in (1, 2):
        for rgba in (cc.POSITIVE_RGBA, cc.NEGATIVE_RGBA):
            assert not np.allclose(layer.colormap.map(value), rgba, atol=0.05)
    assert "A(yellow)" in touch._info_label.text() and "B(magenta)" in touch._info_label.text()
    assert "_touch_highlight" not in viewer.layers


def test_a_predictions_layer_from_before_gets_the_class_colours(panels):
    # napari 0.5 ignores the colour dict the layer was once given: an open
    # session shows napari's cycling colours until the layer is redrawn
    from napari.utils.colormaps import label_colormap

    viewer, clf, _, _ = panels
    viewer.layers["predictions"].colormap = label_colormap(50)
    clf._update_predictions_layer()
    np.testing.assert_allclose(viewer.layers["predictions"].colormap.map(1),
                               cc.POSITIVE_RGBA, atol=0.01)
