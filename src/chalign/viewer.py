"""
src/chalign/viewer.py
napari layers for channel alignment.

Images are added with ``scale=voxel_um`` and ``translate=origin_um`` (the
shared frame, see ``chalign/__init__.py``); vectors and points are added
unscaled with data in um, so everything overlays without conversion.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd

from fusion_session import points, replace_image, replace_labels  # noqa: F401 (points re-exported)

from .blockmatch import DISP_COLS, POS_COLS

CHANNEL_COLORMAPS = ["green", "magenta", "cyan", "yellow", "red", "blue"]


def open_viewer(title: str = "Channel alignment"):
    import napari

    return napari.Viewer(title=title)


def show_channels(viewer, volume, channels: Sequence[int], level: int,
                  reference: int | None = None) -> None:
    """One image layer per channel at a (coarse) pyramid level.

    The reference channel is green, moving channels take the next colormaps;
    additive blending makes aligned structure white where channels overlap.
    """
    voxel = tuple(volume.voxel(level))
    origin = tuple(volume.origin(level))
    order = ([reference] if reference is not None else []) + \
        [c for c in channels if c != reference]
    for i, c in enumerate(order):
        data = volume.load(c, level)
        name = f"ch{c} {volume.channels[c].name}"
        replace_image(viewer, name, data, voxel, origin,
                      CHANNEL_COLORMAPS[i % len(CHANNEL_COLORMAPS)])


def show_mask(viewer, mask: np.ndarray, voxel: Sequence[float],
              origin: Sequence[float]) -> None:
    replace_labels(viewer, "specimen mask", mask, voxel, origin, "yellow", opacity=0.15)


def show_vectors(viewer, df: pd.DataFrame, channel: int, exaggerate: float = 10.0,
                 edge_width_um: float = 4.0) -> None:
    """Displacement arrows of one channel (inliers) and rejected block centres.

    Arrow length is *exaggerate* times the displacement; the colour is the
    displacement magnitude.
    """
    d = df[df["channel"] == channel]
    inl = d[d["inlier"]] if "inlier" in d else d
    rej = d[~d["inlier"]] if "inlier" in d else d.iloc[:0]
    name = f"displacement ch{channel} (x{exaggerate:g})"
    for layer in [l for l in viewer.layers if l.name.startswith(f"displacement ch{channel}")]:
        viewer.layers.remove(layer)
    if len(inl):
        pos = inl[POS_COLS].to_numpy(float)
        disp = inl[DISP_COLS].to_numpy(float)
        data = np.stack([pos, disp * exaggerate], 1)
        kwargs = dict(name=name, edge_width=edge_width_um, length=1.0,
                      features={"magnitude_um": np.linalg.norm(disp, axis=1)},
                      edge_color="magnitude_um", edge_colormap="plasma",
                      out_of_slice_display=True)
        try:
            viewer.add_vectors(data, vector_style="arrow", **kwargs)
        except TypeError:                      # older napari: no arrow style
            viewer.add_vectors(data, **kwargs)
    rname = f"rejected ch{channel}"
    if rname in viewer.layers:
        viewer.layers.remove(rname)
    if len(rej):
        viewer.add_points(rej[POS_COLS].to_numpy(float), name=rname, size=6.0,
                          face_color="gray", symbol="x", out_of_slice_display=True,
                          features={"reason": rej["reject"].to_numpy(str)})


def show_fiducials(viewer, table: pd.DataFrame, channel: int,
                   exaggerate: float = 10.0) -> None:
    """Fiducial pairs of one channel: reference spots, moving spots, and the
    displacement between them (exaggerated arrows, inliers only)."""
    for name in (f"fiducials ref ch{channel}", f"fiducials mov ch{channel}"):
        if name in viewer.layers:
            viewer.layers.remove(name)
    for layer in [l for l in viewer.layers if l.name.startswith(f"fiducial shift ch{channel}")]:
        viewer.layers.remove(layer)
    if not len(table):
        return
    inl = table[table["inlier"]]
    viewer.add_points(table[POS_COLS].to_numpy(float), name=f"fiducials ref ch{channel}",
                      size=4.0, face_color="transparent", border_color="lime",
                      out_of_slice_display=True)
    viewer.add_points(table[["mz_um", "my_um", "mx_um"]].to_numpy(float),
                      name=f"fiducials mov ch{channel}", size=4.0,
                      face_color="transparent", border_color="magenta",
                      out_of_slice_display=True)
    if len(inl):
        data = np.stack([inl[POS_COLS].to_numpy(float),
                         inl[DISP_COLS].to_numpy(float) * exaggerate], 1)
        try:
            viewer.add_vectors(data, name=f"fiducial shift ch{channel} (x{exaggerate:g})",
                               edge_width=1.5, edge_color="yellow", vector_style="arrow",
                               out_of_slice_display=True)
        except TypeError:
            viewer.add_vectors(data, name=f"fiducial shift ch{channel} (x{exaggerate:g})",
                               edge_width=1.5, edge_color="yellow")


def show_aligned(viewer, channel: int, data: np.ndarray, voxel, origin) -> None:
    """The moving channel resampled through its field, as an image layer."""
    replace_image(viewer, f"ch{channel} aligned", data, voxel, origin, "magenta")


def show_check(viewer, channel: int, box: dict) -> None:
    """Full-resolution box: reference, unaligned and aligned moving data."""
    voxel, origin = box["voxel"], box["origin"]
    replace_image(viewer, "check ref", box["ref"], voxel, origin, "green")
    replace_image(viewer, f"check ch{channel} raw", box["mov_raw"], voxel, origin,
                  "magenta", visible=False)
    replace_image(viewer, f"check ch{channel} aligned", box["mov_aligned"], voxel, origin,
                  "magenta")
