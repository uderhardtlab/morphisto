"""
microsam2/view.py
napari display of notebook X_microsam2_segmentation.

One viewer holds the volume, the label results and two point layers for the
clicks, all at the voxel size and position of the file, so Z is to scale and
lengths read in micrometres.  The micro-sam annotator opens in a window of
its own: it brings its own (unscaled) layers and widgets.
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

from microsam2.volume import Volume, percentile_range

TITLE = "micro-sam2"
POSITIVE = "positive clicks"
NEGATIVE = "negative clicks"
_TAG = "microsam2"  # layer metadata key of the layers this module adds


def viewer_is_open(viewer) -> bool:
    """True while a napari viewer's window exists (closing it deletes the Qt side)."""
    if viewer is None:
        return False
    try:
        return viewer.window._qt_window.isVisible()
    except (AttributeError, RuntimeError):
        return False


def ensure_viewer(viewer, show: bool, title: str = TITLE):
    """
    The viewer to draw in: None when napari is off, *viewer* while its
    window is open, otherwise a new one.
    """
    if not show:
        return None
    if viewer_is_open(viewer):
        return viewer
    import napari

    return napari.Viewer(title=title)


def viewer_with_volume(viewer, vol: Volume, show: bool):
    """
    The viewer to draw results in, with *vol* shown: a closed window is
    reopened with the volume; None when napari is off.
    """
    viewer = ensure_viewer(viewer, show)
    if viewer is not None and _volume_layer_name(vol) not in viewer.layers:
        show_volume(viewer, vol)
    return viewer


def show_volume(viewer, vol: Volume) -> None:
    """Show a newly loaded volume; every layer of an earlier volume is removed."""
    for layer in [lyr for lyr in viewer.layers if lyr.metadata.get(_TAG)]:
        viewer.layers.remove(layer)
    viewer.add_image(
        vol.data,
        name=_volume_layer_name(vol),
        colormap=_colormap(vol.channel_color),
        contrast_limits=percentile_range(vol.data),
        blending="additive",
        **_placement(vol),
    )
    viewer.dims.axis_labels = ("z", "y", "x")
    try:  # in the layers' units; napari >= 0.9 keeps it with the canvas overlays
        viewer.canvas.overlays.scale_bar.visible = True
    except AttributeError:
        viewer.scale_bar.visible = True
    viewer.reset_view()


def show_labels(viewer, labels: np.ndarray, vol: Volume, name: str) -> None:
    """Show a label volume; a layer of the same name is replaced."""
    if name in viewer.layers:
        viewer.layers.remove(name)
    viewer.add_labels(labels, name=name, opacity=0.5, **_placement(vol))


def add_prompt_layers(viewer, vol: Volume) -> None:
    """
    Point layers for positive and negative clicks (kept when present), the
    positive one selected in 'add' mode.
    """
    for name, color in ((NEGATIVE, "red"), (POSITIVE, "lime")):
        if name not in viewer.layers:
            viewer.add_points(
                ndim=3,
                name=name,
                face_color=color,
                border_color="white",
                size=8,
                **_placement(vol),
            )
    layer = viewer.layers[POSITIVE]
    viewer.layers.selection.active = layer
    layer.mode = "add"


def prompt_points(viewer) -> Tuple[np.ndarray, np.ndarray]:
    """
    The clicks in voxels of the volume, ``(n, 3)`` each: positive, negative.
    Empty when the layers are missing or the viewer is closed.
    """
    empty = np.zeros((0, 3))
    if not viewer_is_open(viewer):
        return empty, empty
    found = []
    for name in (POSITIVE, NEGATIVE):
        found.append(
            np.asarray(viewer.layers[name].data) if name in viewer.layers else empty
        )
    return found[0], found[1]


def mark_prompt(viewer, vol: Volume, zyx: Tuple[int, int, int]) -> None:
    """Put an automatic click into the positive layer and go to its slice."""
    add_prompt_layers(viewer, vol)
    viewer.layers[POSITIVE].data = np.asarray([zyx], dtype=float)
    viewer.dims.set_point(0, vol.origin_um[0] + zyx[0] * vol.voxel_um[0])


def open_annotator(
    vol: Volume, labels: Optional[np.ndarray], model: str, embedding_store
):
    """
    The micro-sam annotator in a new napari window, on the cached embeddings,
    with *labels* as its committed objects.
    """
    from micro_sam.sam_annotator import annotator

    viewer = annotator(
        vol.data,
        ndim=3,
        embedding_path=str(embedding_store),
        model_type=model,
        segmentation_result=labels,
        return_viewer=True,
    )
    viewer.title = f"micro-sam annotator - {vol.source.name} ({vol.tag})"
    return viewer


def annotator_labels(viewer) -> Optional[np.ndarray]:
    """The committed objects of an annotator window; None once it is closed."""
    if not viewer_is_open(viewer) or "committed_objects" not in viewer.layers:
        return None
    return np.asarray(viewer.layers["committed_objects"].data, dtype=np.uint32).copy()


def _volume_layer_name(vol: Volume) -> str:
    return f"{vol.channel_name} ({vol.tag})"


def _placement(vol: Volume) -> dict:
    return dict(
        scale=vol.voxel_um,
        translate=vol.origin_um,
        units=vol.unit,
        metadata={_TAG: True},
    )


def _colormap(color: Tuple[float, float, float]):
    from napari.utils import Colormap

    r, g, b = (float(v) for v in color)
    if r == g == b == 0:
        r = g = b = 1.0
    return Colormap(
        [[0, 0, 0, 1], [r, g, b, 1]], name=f"{_TAG}_{r:.2f}_{g:.2f}_{b:.2f}"
    )
