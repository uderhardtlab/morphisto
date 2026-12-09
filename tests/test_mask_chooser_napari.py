"""MaskChooser in napari: every threshold method side by side for the typed
channels; clicking one shows its mask, which the next notebook cell uses."""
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

import segmentation_inputs as si  # noqa: E402
from test_segmentation_inputs import _bimodal  # noqa: E402


@pytest.fixture
def chooser():
    volume, _ = _bimodal()
    channels = {0: volume, 2: volume[:, ::-1].copy()}
    viewer = napari.Viewer(show=False)
    panel = si.MaskChooser(viewer, channels.__getitem__, channels="0", method="mask",
                           scale=(2.0, 0.5, 0.5))
    yield panel, channels
    viewer.close()


def test_methods_show_their_levels_and_the_choice_is_drawn(chooser):
    panel, channels = chooser
    layer = panel.viewer.layers[si.MaskChooser.LAYER]
    np.testing.assert_array_equal(layer.data, channels[0] > 0)
    assert "%" in panel._radios["otsu"].text() and ">" in panel._radios["otsu"].text()
    panel._radios["otsu"].setChecked(True)
    level = si.threshold_volume(channels[0], "otsu")[1]
    np.testing.assert_array_equal(layer.data, channels[0] > level)
    assert panel.mask.dtype == np.uint8 and panel.method == "otsu"
    assert "Otsu" in panel._status.text()


def test_manual_value(chooser):
    panel, channels = chooser
    panel._value.setValue(50.0)
    panel._radios["manual"].setChecked(True)
    np.testing.assert_array_equal(panel.mask.astype(bool), channels[0] > 50)
    panel._value.setValue(120.0)
    panel._value.editingFinished.emit()
    np.testing.assert_array_equal(panel.mask.astype(bool), channels[0] > 120)


def test_new_channels_are_loaded(chooser):
    panel, channels = chooser
    panel._radios["manual"].setChecked(True)
    panel._value.setValue(150.0)
    panel._channels.setText("c0+c2")
    panel._apply_channels()
    np.testing.assert_array_equal(panel.mask.astype(bool),
                                  (channels[0] + channels[2]) > 150)
    assert panel.channels == "c0+c2"


def test_title_and_layer_name_the_panel():
    from qtpy.QtWidgets import QLabel

    volume, _ = _bimodal()
    viewer = napari.Viewer(show=False)
    try:
        panel = si.MaskChooser(viewer, {5: volume}.__getitem__, channels="5",
                               method="otsu", scale=(2.0, 0.5, 0.5),
                               title="Nucleus mask", layer="nucleus_mask")
        assert "nucleus_mask" in viewer.layers and "cell_mask" not in viewer.layers
        np.testing.assert_array_equal(viewer.layers["nucleus_mask"].data, panel.mask)
        labels = [w.text() for w in panel.widget.findChildren(QLabel)]
        assert "Nucleus mask" in labels and "Cell mask" not in labels
        panel.add_to_viewer()
        assert "Nucleus mask" in viewer.window._dock_widgets
    finally:
        viewer.close()
