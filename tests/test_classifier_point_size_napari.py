"""Points layers of the classifier viewer (notebook F) open at size 3: the
annotation points, the uncertain rings and the points of the label reviews."""
import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest  # noqa: E402

_root = Path(__file__).resolve().parent.parent
for _p in (str(_root / "src"), str(_root), str(_root / "tests")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

napari = pytest.importorskip("napari")

import interactive_classifier as icl  # noqa: E402
from cell_segmentation import ShapeReviewer, TouchingLabelReviewer  # noqa: E402
from test_uncertain_navigator_napari import SPACING, _labels  # noqa: E402


def test_every_points_layer_of_the_classifier_viewer_opens_at_size_3():
    labels, intensity = _labels()
    viewer = napari.Viewer(show=False)
    try:
        clf = icl.InteractiveCellClassifier(
            viewer=viewer, labels=labels, marker={"int": intensity},
            voxel_spacing=SPACING, config=icl.ClassifierConfig(ring_radius_um=2.0))
        clf.setup_layers()
        clf._predictions = {1: 0.5}
        clf.show_uncertain()
        TouchingLabelReviewer(viewer=viewer, classifier=clf, labels_layer_name="nuclei",
                              voxel_spacing=SPACING)
        shapes = ShapeReviewer(viewer=viewer, classifier=clf, labels_layer_name="nuclei",
                               voxel_spacing=SPACING, image_data=clf.marker)
        shapes._items = [{"label_id": 1}]
        shapes._place_seeds()

        points = {layer.name: layer for layer in viewer.layers
                  if isinstance(layer, napari.layers.Points)}
        assert set(points) == {"positive_points", "negative_points", "uncertain",
                               "_separation", "_split_seeds"}
        assert {name: layer.current_size for name, layer in points.items()} == \
            dict.fromkeys(points, 3)
    finally:
        viewer.close()
