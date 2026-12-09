"""GPU non-local means for the pre-cleaning stage.

The CPU path (``skimage.restoration.denoise_nl_means``) evaluates one patch
distance per (voxel, offset) pair and costs ~0.1 Mvoxel/s on this machine --
minutes for a preview ROI, days for a fused light-sheet volume.  This module
implements the same fast-mode algorithm on the GPU with the shift-and-box
formulation, which is what makes it tractable:

* for one search offset ``t`` the squared difference between the volume and
  its ``t``-shifted copy is computed once, then box-summed over the patch,
  giving the patch distance for *every* voxel in a handful of passes;
* offsets are visited in ``+/-t`` pairs -- the patch distance is symmetric, so
  one evaluation serves both -- halving the work;
* the search window is anisotropic, so the Z extent can be shrunk to match
  the physical anisotropy of the stack instead of wasting offsets on planes
  that are microns apart.

Weights follow the skimage fast-mode convention exactly::

    d2  = mean over patch of (u(q + k) - u(q + t + k))^2
    w   = exp(-max(d2 - 2 sigma^2, 0) / h^2)

so ``h`` keeps the meaning it has in the CPU path and tuned values carry over.
"""
from __future__ import annotations

import logging

import numpy as np

logger = logging.getLogger(__name__)

try:
    import cupy as cp

    HAS_CUPY = True
except ImportError:
    HAS_CUPY = False


# Fused elementwise stages -- each one saves a full read/write pass over an
# array that is visited once per search offset, which is where the time goes.
if HAS_CUPY:
    _DIFFSQ = cp.ElementwiseKernel(
        "float32 a, float32 b, float32 var2",
        "float32 out",
        "float d = a - b; out = d * d - var2;",
        "nlm_diffsq",
    )
    _WEIGHT = cp.ElementwiseKernel(
        "float32 dist, float32 inv_h2s",
        "float32 w",
        "float d = dist > 0.0f ? dist * inv_h2s : 0.0f; w = __expf(-d);",
        "nlm_weight",
    )
    _ACCUM = cp.ElementwiseKernel(
        "float32 w, float32 u",
        "float32 acc, float32 wsum",
        "acc += w * u; wsum += w;",
        "nlm_accum",
    )


def _axis_slice(ndim: int, axis: int, start: int, length: int) -> tuple:
    """Slice tuple selecting ``length`` entries from ``start`` along *axis*."""
    sl = [slice(None)] * ndim
    sl[axis] = slice(start, start + length)
    return tuple(sl)


def _box_sum(a, size: int):
    """Sliding-window sum of width *size* along every axis (valid part only).

    Shrinks each axis by ``size - 1``.  Implemented as slice additions rather
    than a cumulative sum: with ``size`` of 3 or 5 it is fewer passes and, more
    importantly, free of the cancellation a float32 prefix sum would introduce.
    """
    for axis in range(a.ndim):
        n_out = a.shape[axis] - size + 1
        acc = a[_axis_slice(a.ndim, axis, 0, n_out)].copy()
        for k in range(1, size):
            acc += a[_axis_slice(a.ndim, axis, k, n_out)]
        a = acc
    return a


def _offsets(dz: int, dy: int, dx: int) -> list[tuple[int, int, int]]:
    """Half of the search window: one representative per ``+/-t`` pair."""
    out = []
    for tz in range(-dz, dz + 1):
        for ty in range(-dy, dy + 1):
            for tx in range(-dx, dx + 1):
                if (tz, ty, tx) > (0, 0, 0):
                    out.append((tz, ty, tx))
    return out


def nlm_search_window(
    patch_distance: int,
    voxel_size_um: tuple[float, float, float] | None = None,
) -> tuple[int, int, int]:
    """Search half-widths (dz, dy, dx), shrunk in Z by the stack anisotropy.

    Cost scales with the number of offsets, i.e. with ``dz * dy * dx``.  On an
    anisotropic stack a Z half-width equal to the lateral one searches several
    times further in microns than laterally, buying almost nothing: candidate
    patches that far away are uncorrelated.  Matching the *physical* extent
    instead is a free 2-3x on typical light-sheet spacing.

    Parameters
    ----------
    patch_distance : int
        Lateral search half-width in voxels.
    voxel_size_um : tuple of float or None
        ``(z, y, x)`` spacing.  ``None`` keeps the window isotropic.

    Returns
    -------
    tuple of int
        ``(dz, dy, dx)`` half-widths, each at least 1.
    """
    d = int(patch_distance)
    if not voxel_size_um:
        return d, d, d
    z_um, y_um, x_um = voxel_size_um
    lateral = 0.5 * (float(y_um) + float(x_um))
    if lateral <= 0 or z_um <= 0:
        return d, d, d
    dz = int(round(d * lateral / float(z_um)))
    return max(1, min(d, dz)), d, d


def denoise_nlm_gpu(
    image: np.ndarray,
    h: float,
    sigma: float = 1.0,
    patch_size: int = 3,
    patch_distance: int = 5,
    search_window: tuple[int, int, int] | None = None,
    tile_z: int | None = None,
    max_gb: float = 4.0,
) -> np.ndarray:
    """Fast-mode 3D non-local means on the GPU.

    Numerically equivalent to ``skimage.restoration.denoise_nl_means(...,
    fast_mode=True)`` for the same parameters, bar float32 rounding.

    Parameters
    ----------
    image : ndarray
        3D float array.  Expected to be in the variance-stabilized (Anscombe)
        domain, where the noise standard deviation is ~1.
    h : float
        Filtering strength, in units of the noise sigma.
    sigma : float
        Known noise standard deviation, subtracted from the patch distances.
    patch_size : int
        Patch edge length (odd).
    patch_distance : int
        Lateral search half-width, used when *search_window* is None.
    search_window : tuple of int or None
        Explicit ``(dz, dy, dx)`` half-widths; see :func:`nlm_search_window`.
    tile_z : int or None
        Process the volume in Z tiles of this many planes.  ``None`` picks the
        largest tile whose working set fits *max_gb*.
    max_gb : float
        VRAM budget for the working set when *tile_z* is chosen automatically.
        The deconvolution itself may be holding the rest of the card.

    Returns
    -------
    ndarray
        Denoised float32 array on the host, same shape as *image*.

    Raises
    ------
    RuntimeError
        If CuPy is unavailable.
    """
    if not HAS_CUPY:
        raise RuntimeError("denoise_nlm_gpu requires CuPy")

    img = np.ascontiguousarray(image, dtype=np.float32)
    if img.ndim != 3:
        raise ValueError(f"expected a 3D volume, got shape {img.shape}")

    dz, dy, dx = search_window or (patch_distance,) * 3
    offset = patch_size // 2

    # Halo that makes a Z tile's interior identical to an untiled run: the
    # widest reach of the algorithm is one shift plus one shifted patch.
    halo = 2 * dz + offset
    nz = img.shape[0]
    if tile_z is None:
        tile_z = _auto_tile_z(img.shape, (dz, dy, dx), offset, max_gb)
    tile_z = max(1, min(int(tile_z), nz))

    if tile_z >= nz:
        return cp.asnumpy(_nlm_block(img, h, sigma, patch_size, (dz, dy, dx)))

    out = np.empty_like(img)
    for z0 in range(0, nz, tile_z):
        z1 = min(z0 + tile_z, nz)
        lo, hi = max(0, z0 - halo), min(nz, z1 + halo)
        res = _nlm_block(img[lo:hi], h, sigma, patch_size, (dz, dy, dx))
        out[z0:z1] = cp.asnumpy(res[z0 - lo:z1 - lo])
        del res
        cp.get_default_memory_pool().free_all_blocks()
    return out


def _auto_tile_z(shape, window, offset: int, max_gb: float) -> int:
    """Largest Z tile whose GPU working set stays inside *max_gb*."""
    dz, dy, dx = window
    _, ny, nx = shape
    ey, ex = ny + 2 * dy + 2 * offset, nx + 2 * dx + 2 * offset

    def peak_bytes(tz: int) -> float:
        ez = tz + 2 * dz + 2 * offset
        padded = (tz + 2 * (2 * dz + offset)) * (ny + 2 * (2 * dy + offset)) \
            * (nx + 2 * (2 * dx + offset))
        # padded volume + diffsq + two box-sum intermediates + weights
        # + accumulator + weight sum, all float32
        extended = (tz + 2 * dz) * (ny + 2 * dy) * (nx + 2 * dx)
        core = tz * ny * nx
        return 4.0 * (padded + ez * ey * ex + 2 * extended + extended
                      + 2 * core)

    budget = max_gb * 1024 ** 3
    tz = int(shape[0])
    while tz > 1 and peak_bytes(tz) > budget:
        tz = tz // 2
    return max(1, tz)


def _nlm_block(img: np.ndarray, h: float, sigma: float, patch_size: int,
               window: tuple[int, int, int]):
    """Denoise one block entirely on the GPU; returns a CuPy array."""
    dz, dy, dx = window
    D = (dz, dy, dx)
    offset = patch_size // 2
    s = 2 * offset + 1

    n = img.shape
    pad = tuple(2 * d + offset for d in D)
    P = cp.pad(cp.asarray(img), tuple((p, p) for p in pad), mode="reflect")

    # Index bookkeeping, all in padded-array coordinates:
    #   core voxel j          -> j + pad
    #   extended index q      -> q + pad,  q in [-D, n + D)
    #   extended + patch halo -> starts at D (that is pad - D - offset)
    ext = tuple(ni + 2 * d for ni, d in zip(n, D))
    ext_halo = tuple(ei + 2 * offset for ei in ext)

    inv_h2s = np.float32(1.0 / (h * h * s ** 3))
    var2 = np.float32(2.0 * sigma * sigma)

    # t = 0: patch distance is zero, so the voxel's own weight is exactly 1.
    core = P[tuple(slice(p, p + ni) for p, ni in zip(pad, n))]
    acc = core.astype(cp.float32).copy()
    wsum = cp.ones(n, dtype=cp.float32)

    for t in _offsets(dz, dy, dx):
        base = tuple(slice(d, d + e) for d, e in zip(D, ext_halo))
        shifted = tuple(slice(d + ti, d + ti + e)
                        for d, ti, e in zip(D, t, ext_halo))
        dist = _box_sum(_DIFFSQ(P[base], P[shifted], var2), s)
        w = _WEIGHT(dist, inv_h2s)
        del dist

        # +t: weight at q = j pairs voxel j with j + t
        fwd_w = w[tuple(slice(d, d + ni) for d, ni in zip(D, n))]
        fwd_u = P[tuple(slice(p + ti, p + ti + ni)
                        for p, ti, ni in zip(pad, t, n))]
        _ACCUM(fwd_w, fwd_u, acc, wsum)

        # -t: the same weight, read at q = j - t, pairs voxel j with j - t
        bwd_w = w[tuple(slice(d - ti, d - ti + ni)
                        for d, ti, ni in zip(D, t, n))]
        bwd_u = P[tuple(slice(p - ti, p - ti + ni)
                        for p, ti, ni in zip(pad, t, n))]
        _ACCUM(bwd_w, bwd_u, acc, wsum)
        del w

    acc /= wsum
    return acc
