"""
src/chalign/warp.py
Resample a moving channel through a fitted field onto the reference grid.

For checking, not export (phase 5 streams whole volumes): a whole coarse level
for a napari overview, or one box at full resolution to judge the alignment
voxel by voxel.  The field is evaluated on a sparse grid (every
``field_step_um``, default 40 um) and interpolated trilinearly in between: on a
400 um control lattice with ~2 um local corrections the interpolation error is
~h^2 u''/8 < 0.01 um, while evaluating every voxel of a coarse level costs
minutes.  The moving data are read only around the region the box maps to.
"""

from __future__ import annotations

from typing import Callable, Sequence

import numpy as np
from scipy import ndimage

from . import interp
from .volume import ImsVolume


def _dense_field(fld: Callable, volume: ImsVolume, level: int, lo: np.ndarray,
                 hi: np.ndarray, step_um: float) -> np.ndarray:
    """Displacement (3, Z, Y, X) in um for every voxel of ``[lo, hi)``."""
    voxel = volume.voxel(level)
    shape = hi - lo
    step = np.maximum(np.round(step_um / voxel).astype(int), 1)
    axes = [np.arange(0, n + s, s)[: int(np.ceil(n / s)) + 1] for n, s in zip(shape, step)]
    for i, (a, n) in enumerate(zip(axes, shape)):
        if a[-1] < n - 1:
            axes[i] = np.append(a, n - 1)
    g = np.stack(np.meshgrid(*axes, indexing="ij"), -1)
    pts = volume.index_to_um(level, lo + g.reshape(-1, 3))
    coarse = np.asarray(fld(pts), float).reshape(*g.shape[:3], 3)
    # fractional coarse coordinates of every voxel (axes are increasing)
    frac = [np.interp(np.arange(n), a, np.arange(len(a))) for n, a in zip(shape, axes)]
    fz, fy, fx = np.meshgrid(*frac, indexing="ij", sparse=False)
    coords = np.stack([fz, fy, fx])
    return np.stack([ndimage.map_coordinates(coarse[..., k], coords, order=1, mode="nearest")
                     for k in range(3)])


def warp_region(volume: ImsVolume, channel: int, level: int, lo_idx: Sequence[int],
                hi_idx: Sequence[int], fld: Callable | None, order: int = 1,
                field_step_um: float = 40.0) -> np.ndarray:
    """Moving channel on the reference grid ``[lo, hi)`` of *level*.

    Every reference voxel ``x`` takes the moving value at ``x + u(x)``
    (``fld=None``: identity).  Outside the moving data the value is 0.
    """
    lo = np.asarray(lo_idx, int)
    hi = np.asarray(hi_idx, int)
    voxel = volume.voxel(level)
    shape = tuple(int(v) for v in hi - lo)
    plane = int(np.prod(shape[1:]))
    slab = max(1, int(8e6 // max(plane, 1)))       # ~8 M voxels per pass
    if shape[0] > slab:
        out = np.empty(shape, np.float32)
        for z0 in range(0, shape[0], slab):
            z1 = min(z0 + slab, shape[0])
            out[z0:z1] = warp_region(volume, channel, level, (lo[0] + z0, lo[1], lo[2]),
                                     (lo[0] + z1, hi[1], hi[2]), fld, order, field_step_um)
        return out
    if fld is None:
        disp = np.zeros((3,) + shape, np.float32)
    else:
        disp = _dense_field(fld, volume, level, lo, hi, field_step_um)
    vol_shape = volume.shape(level)
    if order == 1 and interp.HAS_NUMBA:
        dv = (disp / voxel[:, None, None, None]).astype(np.float32)
        mlo = np.clip(lo + np.floor(dv.reshape(3, -1).min(1)).astype(int) - 2, 0, vol_shape)
        mhi = np.clip(hi + np.ceil(dv.reshape(3, -1).max(1)).astype(int) + 3, 0, vol_shape)
        if (mhi <= mlo).any():
            return np.zeros(shape, np.float32)
        mov = volume.read(channel, level, mlo, mhi)
        return interp.displaced(mov, dv, (lo - mlo).astype(float))
    idx = np.stack(np.meshgrid(*[np.arange(l, h) for l, h in zip(lo, hi)], indexing="ij"))
    src = idx + disp / voxel[:, None, None, None]                 # moving voxel coordinates
    mlo = np.clip(np.floor(src.reshape(3, -1).min(1)).astype(int) - 2, 0, vol_shape)
    mhi = np.clip(np.ceil(src.reshape(3, -1).max(1)).astype(int) + 3, 0, vol_shape)
    if (mhi <= mlo).any():
        return np.zeros(shape, np.float32)
    mov = volume.read(channel, level, mlo, mhi).astype(np.float32)
    local = src - mlo[:, None, None, None]
    out = np.empty(shape, np.float32)
    rows = max(8, shape[1] // 32)

    def band(y0: int) -> None:
        y1 = min(y0 + rows, shape[1])
        out[:, y0:y1] = ndimage.map_coordinates(mov, local[:, :, y0:y1], order=order,
                                                mode="constant", cval=0.0, output=np.float32)

    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=16) as pool:
        list(pool.map(band, range(0, shape[1], rows)))
    return out


def check_box(volume: ImsVolume, ref_channel: int, channel: int, fld: Callable,
              centre_um: Sequence[float], size_um: Sequence[float],
              level: int = 0) -> dict:
    """Reference, unaligned moving and aligned moving data of one box.

    Returns ``ref``, ``mov_raw``, ``mov_aligned`` (float32, same grid),
    ``voxel``, ``origin`` (um of the box's first voxel) and the box indices.
    """
    voxel = volume.voxel(level)
    centre = volume.um_to_index(level, centre_um)
    half = np.asarray(size_um, float) / voxel / 2.0
    shape = volume.shape(level)
    lo = np.clip(np.round(centre - half).astype(int), 0, shape - 1)
    hi = np.clip(np.round(centre + half).astype(int), lo + 1, shape)
    ref = volume.read(ref_channel, level, lo, hi).astype(np.float32)
    raw = volume.read(channel, level, lo, hi).astype(np.float32)
    aligned = warp_region(volume, channel, level, lo, hi, fld)
    return {"ref": ref, "mov_raw": raw, "mov_aligned": aligned, "voxel": tuple(voxel),
            "origin": tuple(volume.index_to_um(level, lo)), "lo": lo, "hi": hi}


def local_ncc(a: np.ndarray, b: np.ndarray, sigma_vox: float = 0.0) -> float:
    """Normalised cross-correlation of two equally shaped arrays (optionally
    high-passed by subtracting a Gaussian of *sigma_vox*)."""
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    if sigma_vox > 0:
        a = a - ndimage.gaussian_filter(a, sigma_vox)
        b = b - ndimage.gaussian_filter(b, sigma_vox)
    a -= a.mean()
    b -= b.mean()
    den = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / den) if den > 0 else float("nan")
