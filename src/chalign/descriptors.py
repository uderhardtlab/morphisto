"""
src/chalign/descriptors.py
Acquisition-geometry coordinates of block positions.

Chromatic misalignment in a cleared lightsheet volume is organised by the
optics, not by the voxel grid, so each displacement is related to:

* **depth below the surface** along the detection axis -- the optical path
  of the emitted light through tissue.  In a fused dual-view acquisition each
  side images the half closer to its objective, so the relevant depth is the
  smaller of the two (``side="both"``);
* **sheet path** along the illumination axis -- the excitation light's path
  through tissue from the entry side (``"both"`` for dual-sided illumination);
* **position in the field of view** -- distance from the optical axis of the
  camera frame.  In a tiled acquisition every tile has its own axis, so the
  position is taken modulo the tile pitch.

All maps are computed on the coarse specimen mask (a few tens of um per
voxel is ample: the descriptors vary slowly) and sampled at block centres.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Sequence

import numpy as np

AXIS_INDEX = {"z": 0, "y": 1, "x": 2}


@dataclass
class AcquisitionGeometry:
    """How the volume was acquired, as far as alignment needs it.

    Attributes
    ----------
    detection_axis : str
        File axis along which the detection objective looks (usually ``"z"``).
    detection_side : str
        Surface the depth is measured from: ``"start"`` (index 0),
        ``"end"`` or ``"both"`` (fused dual-view: nearest surface).
    illumination_axis : str
        File axis along which the light sheet propagates.
    illumination_side : str
        ``"start"``, ``"end"`` or ``"both"`` (dual-sided illumination).
    tile_pitch_um : (float, float) or None
        Tile pitch along (y, x) in a tiled acquisition (camera field of view
        minus overlap).  ``None`` = one field of view.
    tile_offset_um : (float, float)
        Position (y, x) of the first tile's corner in the shared frame.
    """

    detection_axis: str = "z"
    detection_side: str = "both"
    illumination_axis: str = "x"
    illumination_side: str = "both"
    tile_pitch_um: tuple[float, float] | None = None
    tile_offset_um: tuple[float, float] = (0.0, 0.0)

    def to_dict(self) -> dict:
        return asdict(self)


def depth_map(mask: np.ndarray, voxel_um: Sequence[float], axis: int,
              side: str = "start") -> np.ndarray:
    """Distance (um) from the specimen surface along one axis.

    For each line of voxels parallel to *axis* the surface is the first mask
    voxel seen from the chosen side; the depth of a voxel is its distance from
    that surface.  Lines without specimen and voxels outside the mask are NaN.

    Parameters
    ----------
    mask : (Z, Y, X) bool
    voxel_um : (dz, dy, dx)
    axis : int
        0, 1 or 2.
    side : {"start", "end", "both"}
        ``"both"`` returns the smaller of the two depths.
    """
    if side == "both":
        return np.fmin(depth_map(mask, voxel_um, axis, "start"),
                       depth_map(mask, voxel_um, axis, "end"))
    m = np.moveaxis(np.asarray(mask, bool), axis, 0)
    if side == "end":
        m = m[::-1]
    n = m.shape[0]
    has = m.any(axis=0)
    first = np.argmax(m, axis=0)
    idx = np.arange(n, dtype=np.float32)[:, None, None]
    depth = (idx - first[None]).astype(np.float32) * float(voxel_um[axis])
    depth[:, ~has] = np.nan
    depth[~m] = np.nan
    if side == "end":
        depth = depth[::-1]
    return np.moveaxis(depth, 0, axis)


def sample_nearest(volume: np.ndarray, voxel_um: Sequence[float],
                   origin_um: Sequence[float], pts_um: np.ndarray) -> np.ndarray:
    """Nearest-voxel values of *volume* at physical points (N, 3)."""
    pts = np.asarray(pts_um, float).reshape(-1, 3)
    idx = np.round((pts - np.asarray(origin_um, float)) / np.asarray(voxel_um, float))
    idx = np.clip(idx.astype(int), 0, np.array(volume.shape) - 1)
    return volume[idx[:, 0], idx[:, 1], idx[:, 2]]


def field_position(pts_yx_um: np.ndarray, geometry: AcquisitionGeometry,
                   extent_yx_um: Sequence[float]) -> tuple[np.ndarray, np.ndarray]:
    """Position (y, x) relative to the optical axis, and the tile index.

    Parameters
    ----------
    pts_yx_um : (N, 2)
    geometry : AcquisitionGeometry
    extent_yx_um : (2,)
        Physical (y, x) size of the volume; the field centre of an untiled
        acquisition is assumed at its middle.

    Returns
    -------
    (local_yx, tile_yx)
        ``local_yx`` (N, 2) um from the field centre; ``tile_yx`` (N, 2) int.
    """
    pts = np.asarray(pts_yx_um, float).reshape(-1, 2)
    if geometry.tile_pitch_um is None:
        centre = np.asarray(extent_yx_um, float) / 2.0
        return pts - centre, np.zeros_like(pts, dtype=int)
    pitch = np.asarray(geometry.tile_pitch_um, float)
    rel = pts - np.asarray(geometry.tile_offset_um, float)
    tile = np.floor(rel / pitch).astype(int)
    local = rel - (tile + 0.5) * pitch
    return local, tile


def describe(df, mask: np.ndarray, mask_voxel: Sequence[float],
             mask_origin: Sequence[float], geometry: AcquisitionGeometry,
             extent_um: Sequence[float]):
    """Add geometry columns to a block table (in place, returned).

    Columns: ``depth_um`` (detection path), ``sheet_um`` (illumination path),
    ``fov_y_um`` / ``fov_x_um`` (position relative to the optical axis),
    ``radius_um``, ``tile_y`` / ``tile_x``, and the radial component of the
    lateral displacement ``dr_um`` (positive = away from the axis) when the
    displacement columns are present.
    """
    pts = df[["z_um", "y_um", "x_um"]].to_numpy(float)
    det = depth_map(mask, mask_voxel, AXIS_INDEX[geometry.detection_axis],
                    geometry.detection_side)
    ill = depth_map(mask, mask_voxel, AXIS_INDEX[geometry.illumination_axis],
                    geometry.illumination_side)
    df["depth_um"] = sample_nearest(det, mask_voxel, mask_origin, pts)
    df["sheet_um"] = sample_nearest(ill, mask_voxel, mask_origin, pts)
    local, tile = field_position(pts[:, 1:], geometry, np.asarray(extent_um, float)[1:])
    df["fov_y_um"], df["fov_x_um"] = local[:, 0], local[:, 1]
    df["radius_um"] = np.hypot(local[:, 0], local[:, 1])
    df["tile_y"], df["tile_x"] = tile[:, 0], tile[:, 1]
    if {"dy_um", "dx_um"} <= set(df.columns):
        r = np.maximum(df["radius_um"].to_numpy(float), 1e-9)
        df["dr_um"] = (df["dy_um"] * local[:, 0] + df["dx_um"] * local[:, 1]) / r
    return df
