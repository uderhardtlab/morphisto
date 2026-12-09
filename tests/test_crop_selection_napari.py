"""
tests/test_crop_selection_napari.py
Training crops in napari (src/crop_selection_widget.py): raw intensities with
the crop's training range and its masks, in a window of its own that the next
crop reuses, starting on a plane training uses; with augmentation on, the
training crops' planes in between are counted as elastic slices.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import tifffile  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

napari = pytest.importorskip("napari")
widgets = pytest.importorskip("ipywidgets")

from crop_selection_widget import CropSelector  # noqa: E402


def _crop(folder: Path, name: str, scale: float) -> np.ndarray:
    img = np.random.default_rng(0).random((6, 64, 64)) * 3
    masks = np.zeros((6, 64, 64), np.uint16)
    for k, (y, x) in enumerate([(12, 12), (12, 40), (40, 12), (40, 40)], 1):
        img[:, y - 5:y + 5, x - 5:x + 5] += scale
        masks[1:5, y - 5:y + 5, x - 5:x + 5] = k          # planes 1-4 carry masks
    tifffile.imwrite(folder / f"{name}_img.tif", img.astype(np.uint16), photometric='minisblack')
    tifffile.imwrite(folder / f"{name}_masks.tif", masks, photometric='minisblack')
    (folder / f"{name}_meta.json").write_text(json.dumps(
        {"source": "vol.ims (uint16)", "volume_lowhigh": [2.0, scale]}))
    return masks


@pytest.fixture
def selector(tmp_path):
    from qtpy.QtWidgets import QApplication
    QApplication.instance() or QApplication([])
    masks = {n: _crop(tmp_path, n, s) for n, s in (("repair_20261001_100000_1", 50.0),
                                                   ("repair_20261001_100100_2", 80.0))}
    sel = CropSelector(tmp_path, widgets.IntSlider(value=1), widgets.IntSlider(value=2))
    yield sel, masks
    if sel._viewer is not None:
        sel._viewer.close()


def test_crop_opens_with_its_training_range_and_masks(selector):
    sel, masks = selector
    name = "repair_20261001_100000_1"
    sel.open_in_napari(name)
    v = sel._viewer
    assert [layer.name for layer in v.layers] == ["raw", "masks"]
    assert tuple(v.layers["raw"].contrast_limits) == pytest.approx((2.0, 50.0))
    assert v.layers["raw"].scale[0] == pytest.approx(2.6)
    np.testing.assert_array_equal(v.layers["masks"].data, masks[name])
    assert v.dims.current_step[0] in (1, 2, 3, 4)            # a plane training uses
    assert "training planes: 1, 2, 3, 4" in v.text_overlay.text
    assert "opened in napari" in sel.preview_note.value


def test_next_crop_reuses_the_window_and_a_closed_one_is_replaced(selector):
    sel, masks = selector
    sel.open_in_napari("repair_20261001_100000_1")
    first = sel._viewer
    sel.open_in_napari("repair_20261001_100100_2")
    assert sel._viewer is first and len(first.layers) == 2
    assert tuple(first.layers["raw"].contrast_limits) == pytest.approx((2.0, 80.0))
    first.close()
    sel.open_in_napari("repair_20261001_100000_1")
    assert sel._viewer is not first and len(sel._viewer.layers) == 2


def test_failure_is_shown_not_swallowed(selector):
    sel, _ = selector
    sel.open_in_napari("repair_missing")
    assert "napari failed" in sel.preview_note.value


def test_augmentation_counts_the_planes_in_between_of_training_crops(selector, tmp_path):
    sel, _ = selector
    sel.z_spacing.value = 2           # 6 planes, centre 3: 1, 3 used; 2, 4 in between
    (tmp_path / "crop_split.json").write_text(json.dumps({"repair_20261001_100100_2": "test"}))
    toggle = widgets.Checkbox(value=False)
    sel.follow_augmentation(toggle)
    assert "elastic" not in sel.summary.value
    toggle.value = True
    assert "2 + 2 slices" in sel._counts["repair_20261001_100000_1"].value
    assert "2 slices" in sel._counts["repair_20261001_100100_2"].value   # test: never
    assert "<b>4</b> slices + <b>2</b> elastic" in sel.summary.value
    sel.open_in_napari("repair_20261001_100000_1")
    assert "elastic planes: 2, 4" in sel._viewer.text_overlay.text
