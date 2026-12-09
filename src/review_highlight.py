"""The label under review, shown the same way in every review of notebooks F
and G: outlined in yellow -- a second label (a pair's other one, a small
label's neighbour) in magenta -- with a thin yellow ring a few um outside,
both on top of every layer.  No boxes and no crosshairs: the voxels stay
visible.

The outline layer holds only the box around the labels, one voxel more on
every side (napari draws no outline where a label meets the edge of its
array), placed in the volume: moving from label to label never copies the
volume.  The ring shows from the planes near the label and in 3D, where
outlines do not; it is a circle line of one width whatever its size (napari's
'ring' symbol grows into a broad band around large cells).
"""

from __future__ import annotations

from typing import Optional, Sequence, Tuple

import numpy as np

HIGHLIGHT_LAYER = '_review_highlight'
RING_LAYER = '_review_ring'
FIRST_RGBA = (1.0, 1.0, 0.0, 1.0)          # yellow: the label under review
SECOND_RGBA = (1.0, 0.3, 1.0, 1.0)         # magenta: its partner -- no class colour
OUTLINE = 2                                # pixels
RING_MARGIN_UM, RING_MIN_UM = 6.0, 12.0    # ring: this far outside the XY extent shown
RING_LINE_UM = 1.5                         # the ring's line
# The boxes and crosshairs of the reviews before
OLD_LAYERS = ('_review_crosshair', '_small_highlight', '_merge_crosshair',
              '_touch_highlight', '_shape_highlight', '_large_highlight')

Box = Tuple[slice, ...]


def show_labels(viewer, labels: np.ndarray, ids: Sequence[int],
                boxes: Sequence[Optional[Box]], spacing: Sequence[float],
                translate: Optional[Sequence[float]] = None,
                centre: Optional[Sequence[float]] = None) -> bool:
    """Outline the labels *ids* of *labels*: the first yellow, a second
    magenta, one ring around both.

    Parameters
    ----------
    viewer : napari.Viewer
    labels : np.ndarray
        The label volume.
    ids : sequence of int
        One or two labels.
    boxes : list
        Bounding boxes by label, as :func:`scipy.ndimage.find_objects` gives
        them (label ``i`` at ``i - 1``; None for a label not there).
    spacing : sequence of float
        Voxel size (Z, Y, X).
    translate : sequence of float, optional
        Where the labels' layer is placed (a crop), world units.
    centre : sequence of float, optional
        The ring's centre in voxels of *labels*; the box centre if None.

    Returns
    -------
    bool
        False, and the highlight hidden, when no label of *ids* is there.
    """
    found = [(value, boxes[i - 1]) for value, i in enumerate(ids[:2], start=1)
             if 0 < i <= len(boxes) and boxes[i - 1] is not None]
    if not found:
        hide(viewer)
        return False
    box = tuple(slice(min(b[d].start for _, b in found), max(b[d].stop for _, b in found))
                for d in range(labels.ndim))
    crop = labels[box]
    mask = np.zeros(crop.shape, np.uint8)
    for value, _ in found:
        mask[crop == ids[value - 1]] = value
    show_mask(viewer, box, mask, spacing, translate, centre)
    return True


def show_mask(viewer, box: Box, mask: np.ndarray, spacing: Sequence[float],
              translate: Optional[Sequence[float]] = None,
              centre: Optional[Sequence[float]] = None) -> None:
    """Outline *mask*, which covers *box* of the volume: 1 yellow, 2
    magenta (e.g. a centroid sphere, a piece of a split).  See
    :func:`show_labels`."""
    from napari.utils import DirectLabelColormap

    spacing = np.asarray(spacing, float)
    offset = np.zeros(len(box)) if translate is None else np.asarray(translate, float)
    start = np.array([s.start for s in box], float)
    data = np.pad(np.asarray(mask).astype(np.uint8, copy=False), 1)
    place = offset + (start - 1) * spacing
    colours = DirectLabelColormap(color_dict={None: 'transparent', 0: 'transparent',
                                              1: FIRST_RGBA, 2: SECOND_RGBA})
    active = viewer.layers.selection.active
    if HIGHLIGHT_LAYER in viewer.layers:
        layer = viewer.layers[HIGHLIGHT_LAYER]
        layer.scale, layer.translate = spacing, place
        layer.data = data
        layer.colormap, layer.visible = colours, True
    else:
        layer = viewer.add_labels(data, name=HIGHLIGHT_LAYER, scale=spacing,
                                  translate=place, colormap=colours)
    layer.contour, layer.opacity = OUTLINE, 1.0

    middle = (start + (np.array(mask.shape) - 1) / 2 if centre is None
              else np.asarray(centre, float))
    extent = max(n * v for n, v in zip(mask.shape[1:], spacing[1:]))
    _ring(viewer, offset + middle * spacing, max(RING_MIN_UM, extent + 2 * RING_MARGIN_UM))
    for name in (HIGHLIGHT_LAYER, RING_LAYER):              # above layers added since
        index = viewer.layers.index(name)
        if index != len(viewer.layers) - 1:
            viewer.layers.move(index, len(viewer.layers))
    viewer.layers.selection.active = active                 # keep the user's layer


def _ring(viewer, centre_um: np.ndarray, diameter_um: float) -> None:
    """The yellow ring at *centre_um* (world coordinates): a disc's border,
    the disc transparent."""
    point = np.asarray(centre_um, float)[None]
    colour = np.array([FIRST_RGBA])                         # napari points take arrays
    clear = np.zeros((1, 4))
    if RING_LAYER not in viewer.layers:
        viewer.add_points(point, name=RING_LAYER, symbol='disc', size=diameter_um,
                          face_color=clear, border_color=colour,
                          border_width=RING_LINE_UM, border_width_is_relative=False,
                          out_of_slice_display=True, blending='translucent_no_depth')
        return
    ring = viewer.layers[RING_LAYER]                         # also the band of before
    ring.data = point
    ring.border_width_is_relative = False
    ring.symbol, ring.size, ring.border_width = 'disc', diameter_um, RING_LINE_UM
    ring.face_color, ring.border_color, ring.visible = clear, colour, True


def hide(viewer) -> None:
    """Hide the outline and the ring."""
    for name in (HIGHLIGHT_LAYER, RING_LAYER):
        if name in viewer.layers:
            viewer.layers[name].visible = False


def remove_old_layers(viewer) -> None:
    """Remove the boxes and crosshairs of the reviews before (an open
    session)."""
    for name in OLD_LAYERS:
        if name in viewer.layers:
            viewer.layers.remove(name)
