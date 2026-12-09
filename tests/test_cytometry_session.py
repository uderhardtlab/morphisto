"""cytometry_session: notebook I's session file -- inputs, nucleus mask,
gating box and napari's display (layers, plane, camera) -- saved small (no
volumes) and loaded back through the notebook."""
import json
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

import cytometry_session as cs  # noqa: E402


def test_session_file_round_trip(tmp_path):
    state = {"inputs": {"ims": "a.ims"}, "mask": {"method": "otsu", "levels": {"c5": np.float64(59.0)}},
             "panel": {"plots": [{"size": np.int64(5)}]}, "viewer": {"camera": {"zoom": np.float32(2.5)}}}
    path = cs.write_session(tmp_path / "S1_session.json", state)
    loaded = cs.read_session(path)
    assert loaded["version"] == cs.SESSION_VERSION and "saved" in loaded
    assert loaded["mask"]["levels"]["c5"] == 59.0 and loaded["panel"]["plots"][0]["size"] == 5
    newer = dict(loaded, version=cs.SESSION_VERSION + 1)
    (tmp_path / "newer.json").write_text(json.dumps(newer))
    with pytest.raises(ValueError, match="newer"):
        cs.read_session(tmp_path / "newer.json")


def test_mask_start():
    assert cs.mask_start(None, "5") == ("5", "otsu", None)
    otsu = {"mask": {"channels": "4", "method": "li", "levels": {"c4": 12.0}}}
    assert cs.mask_start(otsu, "5") == ("4", "li", None)
    manual = {"mask": {"channels": "5", "method": "manual", "levels": {"c5": 33.5}}}
    assert cs.mask_start(manual, "0") == ("5", "manual", 33.5)


def test_session_field_fills_the_inputs(tmp_path):
    import ipywidgets as widgets

    fields = {key: widgets.Text(value="") for key in cs.INPUT_KEYS}
    session_field = widgets.Text(value="")
    cs.link_session_field(session_field, fields)
    inputs = {key: f"D:/data/{key}.file" for key in cs.INPUT_KEYS}
    path = cs.write_session(tmp_path / "s.json", {"inputs": inputs})
    session_field.value = str(path)
    assert {key: field.value for key, field in fields.items()} == inputs
    session_field.value = str(tmp_path / "missing.json")        # nothing to fill from
    assert fields["ims"].value == inputs["ims"]


@pytest.fixture
def viewer():
    napari = pytest.importorskip("napari")
    v = napari.Viewer(show=False)
    v.add_image(np.random.default_rng(0).random((4, 20, 30)).astype(np.float32), name="Iba1",
                scale=(2.0, 0.5, 0.5))
    v.add_labels(np.zeros((4, 20, 30), np.uint16), name="cells", scale=(2.0, 0.5, 0.5))
    v.add_image(np.zeros((4, 20, 30), np.float32), name="_review_highlight")
    yield v
    v.close()


def test_viewer_state_round_trip(viewer):
    image = viewer.layers["Iba1"]
    image.colormap, image.contrast_limits, image.gamma = "green", (0.1, 0.6), 0.8
    image.opacity, image.blending, image.visible = 0.5, "additive", False
    viewer.layers["cells"].opacity = 0.3
    viewer.dims.current_step = (2, 0, 0)
    viewer.camera.zoom, viewer.camera.center = 3.0, (0.0, 4.0, 6.0)
    viewer.layers.move(viewer.layers.index("cells"), 0)
    state = json.loads(json.dumps(cs.viewer_state(viewer), default=cs.plain))
    assert "_review_highlight" not in state["layers"]           # helpers are not the setup
    image.colormap, image.contrast_limits, image.gamma = "gray", (0.0, 1.0), 1.0
    image.opacity, image.blending, image.visible = 1.0, "translucent", True
    viewer.layers["cells"].opacity = 0.9
    viewer.dims.current_step = (0, 0, 0)
    viewer.camera.zoom, viewer.camera.center = 1.0, (0.0, 0.0, 0.0)
    viewer.layers.move(viewer.layers.index("cells"), 2)
    assert cs.apply_viewer_state(viewer, state) == []
    assert image.colormap.name == "green" and tuple(image.contrast_limits) == pytest.approx((0.1, 0.6))
    assert image.gamma == pytest.approx(0.8) and image.opacity == pytest.approx(0.5)
    assert image.blending == "additive" and not image.visible
    assert viewer.layers["cells"].opacity == pytest.approx(0.3)
    assert viewer.dims.current_step[0] == 2 and viewer.camera.zoom == pytest.approx(3.0)
    assert tuple(viewer.camera.center)[1:] == pytest.approx((4.0, 6.0))
    assert [layer.name for layer in viewer.layers][0] == "cells"
    state["layers"]["gone"] = {"visible": True}
    assert cs.apply_viewer_state(viewer, state) == ["layer 'gone' not in the viewer"]
