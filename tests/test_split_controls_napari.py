"""SplitControls: placing centres for a split in napari -- the class of each
centre, the cut, a preview of the pieces, Apply / Cancel -- shared by F's
review and G's Seeds box."""
import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np  # noqa: E402
import numpy.testing as npt  # noqa: E402
import pytest  # noqa: E402

_root = Path(__file__).resolve().parent.parent
for _p in (str(_root / "src"), str(_root)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

napari = pytest.importorskip("napari")

import split_controls as sc  # noqa: E402

SPACING = (2.0, 0.5, 0.5)
REGION = (slice(2, 6), slice(10, 16), slice(20, 40))


def _dumbbell():
    mask = np.zeros((4, 6, 20), bool)
    mask[:, :, :6] = mask[:, :, 14:] = True
    mask[1:3, 2:4, 6:14] = True
    return mask


@pytest.fixture
def controls():
    viewer = napari.Viewer(show=False)
    calls = {"apply": [], "cancel": 0, "answer": None}

    def on_apply(centres, positive, cut):
        calls["apply"].append((np.asarray(centres), list(positive), cut))
        return calls["answer"]

    def on_cancel():
        calls["cancel"] += 1

    yield sc.SplitControls(viewer, SPACING, on_apply, on_cancel), calls, viewer
    viewer.close()


def test_split_controls_report_centres_classes_and_cut(controls):
    split, calls, viewer = controls
    assert not split.box.isVisibleTo(None) and split.label_id is None
    split.start(6, REGION, _dumbbell())
    layer = viewer.layers[sc.SPLIT_CENTRES_LAYER]
    assert viewer.layers.selection.active is layer and layer.mode == "add"
    assert split.label_id == 6 and not split.apply_btn.isEnabled()
    first, second = np.array([3.5, 12.5, 22.5]), np.array([3.5, 12.5, 37.5])
    layer.add(first)
    split.neg_btn.click()
    layer.add(second)
    split.nearest_btn.click()
    preview = viewer.layers[sc.SPLIT_PREVIEW_LAYER]
    assert set(np.unique(preview.data)) == {0, 1, 2}
    assert split.apply_btn.isEnabled() and "2 cells" in split.status.text()

    calls["answer"] = "refused"                          # the owner refuses
    split.apply_btn.click()
    assert split.status.text() == "refused" and split.label_id == 6
    assert sc.SPLIT_CENTRES_LAYER in viewer.layers

    calls["answer"] = None
    split.apply_btn.click()
    centres, positive, cut = calls["apply"][-1]
    npt.assert_allclose(centres, [first, second])        # volume voxels
    assert positive == [True, False] and cut == "nearest"
    assert split.label_id is None
    assert sc.SPLIT_CENTRES_LAYER not in viewer.layers
    assert sc.SPLIT_PREVIEW_LAYER not in viewer.layers


def test_cancel_drops_the_centres(controls):
    split, calls, viewer = controls
    split.start(6, REGION, _dumbbell())
    viewer.layers[sc.SPLIT_CENTRES_LAYER].add(np.array([3.5, 12.5, 22.5]))
    split.cancel_btn.click()
    assert calls["cancel"] == 1 and not calls["apply"] and split.label_id is None
    assert sc.SPLIT_CENTRES_LAYER not in viewer.layers
