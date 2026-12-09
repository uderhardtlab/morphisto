"""
src/chalign/interp.py
Parallel trilinear resampling through a displacement field (numba).

``scipy.ndimage.map_coordinates`` runs one thread per call and needs the full
coordinate arrays (3 floats per output voxel) built in memory first; threaded
over row bands it reached ~100 Mvoxel/s on the knee export and was half of
the export time.  These kernels compute the coordinates on the fly from the
displacement field and sample in parallel over all cores.

Semantics match ``map_coordinates(order=1, mode="constant", cval=0)``: a
sample outside ``[0, n - 1]`` along any axis is 0, inside it is trilinear (no
blending with the constant at the border).  Without numba every function falls
back to SciPy.
"""

from __future__ import annotations

import numpy as np

try:                                            # optional accelerator
    import numba
    from numba import njit, prange

    HAS_NUMBA = True
except Exception:                               # pragma: no cover - depends on env
    numba = None
    HAS_NUMBA = False


def set_threads(n: int | None) -> None:
    """Limit the numba threads used by the calling thread (no-op without numba)."""
    if HAS_NUMBA and n:
        numba.set_num_threads(max(1, min(int(n), numba.config.NUMBA_NUM_THREADS)))


if HAS_NUMBA:

    @njit(inline="always", nogil=True)
    def _tri(src, z, y, x):
        sz, sy, sx = src.shape
        if z < 0.0 or y < 0.0 or x < 0.0 or z > sz - 1 or y > sy - 1 or x > sx - 1:
            return 0.0
        z0 = int(z)
        y0 = int(y)
        x0 = int(x)
        z1 = min(z0 + 1, sz - 1)
        y1 = min(y0 + 1, sy - 1)
        x1 = min(x0 + 1, sx - 1)
        fz = z - z0
        fy = y - y0
        fx = x - x0
        c00 = src[z0, y0, x0] * (1.0 - fx) + src[z0, y0, x1] * fx
        c01 = src[z0, y1, x0] * (1.0 - fx) + src[z0, y1, x1] * fx
        c10 = src[z1, y0, x0] * (1.0 - fx) + src[z1, y0, x1] * fx
        c11 = src[z1, y1, x0] * (1.0 - fx) + src[z1, y1, x1] * fx
        c0 = c00 * (1.0 - fy) + c01 * fy
        c1 = c10 * (1.0 - fy) + c11 * fy
        return c0 * (1.0 - fz) + c1 * fz

    @njit(parallel=True, nogil=True, cache=True)
    def _slab_kernel(src, D, j_idx, t_arr, base, out):
        n, ny, nx = out.shape
        for r in prange(n * ny):
            k = r // ny
            y = r % ny
            j = j_idx[k]
            t = t_arr[k]
            u = 1.0 - t
            for x in range(nx):
                zz = base[0] + k + (D[j, 0, y, x] * u + D[j + 1, 0, y, x] * t)
                yy = base[1] + y + (D[j, 1, y, x] * u + D[j + 1, 1, y, x] * t)
                xx = base[2] + x + (D[j, 2, y, x] * u + D[j + 1, 2, y, x] * t)
                out[k, y, x] = _tri(src, zz, yy, xx)

    @njit(parallel=True, nogil=True, cache=True)
    def _displaced_kernel(src, disp, base, out):
        nz, ny, nx = out.shape
        for r in prange(nz * ny):
            k = r // ny
            y = r % ny
            for x in range(nx):
                out[k, y, x] = _tri(src, base[0] + k + disp[0, k, y, x],
                                    base[1] + y + disp[1, k, y, x],
                                    base[2] + x + disp[2, k, y, x])


def slab(src: np.ndarray, D: np.ndarray, zn: np.ndarray, base: np.ndarray,
         n: int) -> np.ndarray:
    """Trilinear samples of *src* for *n* output planes.

    Plane ``k``, row ``y``, column ``x`` samples ``base + (k, y, x) + d``, the
    displacement ``d`` (voxels) interpolated linearly in z between the node
    planes ``D[j]`` at slab positions ``zn[j]``.  Returns float32 (n, Y, X).
    """
    ny, nx = D.shape[2], D.shape[3]
    planes = np.arange(n, dtype=np.float64)
    j = np.clip(np.searchsorted(zn, planes, side="right") - 1, 0, len(zn) - 2)
    t = (planes - zn[j]) / np.maximum(zn[j + 1] - zn[j], 1e-9)
    out = np.empty((n, ny, nx), np.float32)
    if HAS_NUMBA:
        _slab_kernel(np.ascontiguousarray(src), np.ascontiguousarray(D, dtype=np.float32),
                     j.astype(np.int64), t, np.asarray(base, np.float64), out)
        return out
    from scipy import ndimage

    gy, gx = np.meshgrid(np.arange(ny), np.arange(nx), indexing="ij")
    for k in range(n):
        d = D[j[k]] * (1.0 - t[k]) + D[j[k] + 1] * t[k]
        coords = np.stack([base[0] + k + d[0], base[1] + gy + d[1], base[2] + gx + d[2]])
        out[k] = ndimage.map_coordinates(src, coords, order=1, mode="constant", cval=0.0)
    return out


def displaced(src: np.ndarray, disp_vox: np.ndarray, base: np.ndarray) -> np.ndarray:
    """Trilinear samples of *src* at ``base + index + disp_vox`` for every
    voxel of the output grid (shape of ``disp_vox[0]``); float32."""
    out = np.empty(disp_vox.shape[1:], np.float32)
    if HAS_NUMBA:
        _displaced_kernel(np.ascontiguousarray(src),
                          np.ascontiguousarray(disp_vox, dtype=np.float32),
                          np.asarray(base, np.float64), out)
        return out
    from scipy import ndimage

    idx = np.indices(out.shape, dtype=np.float32)
    coords = idx + disp_vox + np.asarray(base, np.float32)[:, None, None, None]
    return ndimage.map_coordinates(src, coords, order=1, mode="constant", cval=0.0,
                                   output=np.float32)
