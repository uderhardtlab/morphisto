"""
src/restoration_backend.py
Neighbourhood filters for :mod:`restoration_ops` on the GPU or the CPU, with
the same results either way.

GPU engines, in order of preference:

- **CuPy** (``cupyx.scipy.ndimage``): SciPy's own filters on the GPU, exact
  by construction.  Needs the environment's ``bin`` folder on ``PATH`` for
  NVRTC (:mod:`cuda_env` takes care of it).
- **PyTorch** (fallback when CuPy is unusable): the same filters rebuilt from
  convolutions and pooling, SciPy's ``mode='nearest'`` reproduced by edge
  replication; medians over shifted copies (windows up to
  :data:`MAX_TORCH_MEDIAN_WINDOW` voxels).

Measured on an RTX 4090, 32 x 2048 x 2048 float32, including transfers,
against SciPy on 32 CPU threads:

=================  =======  =========  ===========
filter             CuPy     PyTorch    CPU 32 thr
=================  =======  =========  ===========
median 3x3x3       0.16 s   1.08 s     1.66 s
grey opening 1x9   0.19 s   0.25 s     0.25 s
Gaussian sigma 2   0.20 s   0.45 s     0.16 s
=================  =======  =========  ===========

``'auto'`` therefore sends the filters each engine wins (:data:`GPU_WINS`) to
the GPU and keeps the rest on the CPU thread pool; ``'gpu'`` forces every
filter onto the GPU, ``'cpu'`` none.

Blocks go to the GPU in Z chunks of :data:`GPU_CHUNK_BYTES`, so VRAM use is
bounded whatever the slab size; one lock serialises GPU work across the
restoration thread pool.  Any GPU failure (out of memory, driver) falls back
to SciPy for that call.
"""

from __future__ import annotations

import logging
import math
import threading
from typing import Sequence, Tuple

import numpy as np
from scipy import ndimage as ndi

import cuda_env

logger = logging.getLogger(__name__)

try:
    import torch
    import torch.nn.functional as F
    HAS_TORCH_CUDA = torch.cuda.is_available()
except Exception:  # torch missing or broken
    HAS_TORCH_CUDA = False

try:
    import numba
    HAS_NUMBA = True
except ImportError:
    HAS_NUMBA = False

cp = cuda_env.import_cupy()
if cp is not None:
    from cupyx.scipy import ndimage as cndi
HAS_CUPY = cp is not None
ENGINE = 'cupy' if HAS_CUPY else ('torch' if HAS_TORCH_CUDA else None)

GPU_CHUNK_BYTES = 1.5e9          # input bytes per GPU chunk (temporaries ~3-6x)
MAX_TORCH_MEDIAN_WINDOW = 125    # voxels in a median window the torch engine takes
GPU_WINS = {'cupy': {'median'}, 'torch': {'median'}, None: set()}

_state = {'device': 'auto'}
_gpu_lock = threading.Lock()


def set_device(device: str) -> str:
    """``'auto'`` (GPU for the filters it speeds up), ``'gpu'`` (every
    filter) or ``'cpu'``; returns the device mode in effect."""
    if device not in ('auto', 'gpu', 'cpu'):
        raise ValueError("device must be 'auto', 'gpu' or 'cpu'")
    _state['device'] = device
    return active_device()


def active_device() -> str:
    """``'gpu'`` when GPU filters are possible in the current mode."""
    return 'gpu' if (_state['device'] != 'cpu' and ENGINE) else 'cpu'


def _use_gpu(kind: str) -> bool:
    if ENGINE is None or _state['device'] == 'cpu':
        return False
    return _state['device'] == 'gpu' or kind in GPU_WINS[ENGINE]


def describe() -> str:
    if active_device() == 'gpu':
        if ENGINE == 'cupy':
            free, total = cp.cuda.runtime.memGetInfo()
            name = cp.cuda.runtime.getDeviceProperties(0)['name'].decode()
        else:
            free, total = torch.cuda.mem_get_info()
            name = torch.cuda.get_device_name(0)
        which = ('all filters' if _state['device'] == 'gpu'
                 else ', '.join(sorted(GPU_WINS[ENGINE])))
        return (f'GPU for {which}: {name} via {"CuPy" if ENGINE == "cupy" else "PyTorch"} '
                f'({free / 1e9:.0f} of {total / 1e9:.0f} GB free); other filters on CPU threads')
    return 'CPU (SciPy, threaded)' + ('' if ENGINE else ' -- no usable CUDA GPU')


# ----------------------------------------------------------------------------
# GPU plumbing
# ----------------------------------------------------------------------------

def _chunks(nz: int, plane_bytes: int, halo: int, factor: float):
    """Z chunks (core start, core stop, read start, read stop) for the GPU."""
    per = max(1, int(GPU_CHUNK_BYTES / max(plane_bytes * factor, 1)) - 2 * halo)
    for z0 in range(0, nz, per):
        z1 = min(nz, z0 + per)
        yield z0, z1, max(0, z0 - halo), min(nz, z1 + halo)


def _on_gpu(vol: np.ndarray, fn, halo_z: int, factor: float = 4.0) -> np.ndarray:
    """Run ``fn(device_array) -> device_array`` on Z chunks of *vol*."""
    out = np.empty(vol.shape, np.float32)
    plane = vol[0].nbytes if vol.ndim == 3 else vol.nbytes
    with _gpu_lock:
        for z0, z1, a, b in _chunks(vol.shape[0], plane, halo_z, factor):
            chunk = np.ascontiguousarray(vol[a:b], np.float32)
            if ENGINE == 'cupy':
                r = fn(cp.asarray(chunk))
                out[z0:z1] = cp.asnumpy(r[z0 - a:z0 - a + (z1 - z0)])
            else:
                r = fn(torch.from_numpy(chunk).cuda())
                out[z0:z1] = r[z0 - a:z0 - a + (z1 - z0)].cpu().numpy()
            del r
    return out


def _try_gpu(cpu_fn, gpu_fn, kind: str):
    if _use_gpu(kind):
        try:
            return gpu_fn()
        except Exception as exc:          # OOM or driver trouble: CPU instead
            logger.warning('GPU filter failed (%s); using the CPU', exc)
            if ENGINE == 'cupy':
                cp.get_default_memory_pool().free_all_blocks()
            elif ENGINE == 'torch':
                torch.cuda.empty_cache()
    return cpu_fn()


# ----------------------------------------------------------------------------
# PyTorch fallback engine
# ----------------------------------------------------------------------------

def _pad_replicate(t, pads: Sequence[int]):
    """Edge-replicate padding of a (Z, Y, X) tensor; pads = (pz, py, px)."""
    pz, py, px = pads
    return F.pad(t[None, None], (px, px, py, py, pz, pz), mode='replicate')[0, 0]


def _gauss_kernel(sigma: float, truncate: float = 4.0) -> np.ndarray:
    r = int(truncate * sigma + 0.5)
    x = np.arange(-r, r + 1, dtype=np.float64)
    k = np.exp(-0.5 * (x / sigma) ** 2)
    return (k / k.sum()).astype(np.float32)


def _torch_gaussian(t, sigma_vox):
    for axis, s in enumerate(sigma_vox):
        if s <= 0:
            continue
        k = torch.from_numpy(_gauss_kernel(s)).cuda()
        pads = [0, 0, 0]
        pads[axis] = (k.numel() - 1) // 2
        shape = [1, 1, 1]
        shape[axis] = k.numel()
        t = F.conv3d(_pad_replicate(t, pads)[None, None], k.view(1, 1, *shape))[0, 0]
    return t


def _torch_pool(t, size: Tuple[int, int, int], kind: str):
    kz, ky, kx = size
    p = _pad_replicate(t, (kz // 2, ky // 2, kx // 2))[None, None]
    if kind == 'max':
        r = F.max_pool3d(p, (kz, ky, kx), stride=1)
    elif kind == 'min':
        r = -F.max_pool3d(-p, (kz, ky, kx), stride=1)
    else:
        r = F.avg_pool3d(p, (kz, ky, kx), stride=1)
    return r[0, 0]


def _torch_median(t, size):
    kz, ky, kx = size
    p = _pad_replicate(t, (kz // 2, ky // 2, kx // 2))
    Z, Y, X = t.shape
    out = torch.empty_like(t)
    for z in range(Z):                     # the stack of shifts is n x one plane
        stack = torch.stack([p[z + dz, dy:dy + Y, dx:dx + X]
                             for dz in range(kz) for dy in range(ky) for dx in range(kx)])
        out[z] = stack.median(dim=0).values
    return out


# ----------------------------------------------------------------------------
# Filters
# ----------------------------------------------------------------------------

def gaussian(vol: np.ndarray, sigma_vox: Sequence[float]) -> np.ndarray:
    """``scipy.ndimage.gaussian_filter(vol, sigma_vox, mode='nearest')``."""
    sigma_vox = [float(s) for s in sigma_vox]
    if not any(s > 0 for s in sigma_vox):
        return np.asarray(vol, np.float32)
    gpu = ((lambda a: cndi.gaussian_filter(a, sigma_vox, mode='nearest')) if ENGINE == 'cupy'
           else (lambda t: _torch_gaussian(t, sigma_vox)))
    halo = int(4.0 * sigma_vox[0] + 0.5)
    return _try_gpu(lambda: ndi.gaussian_filter(vol, sigma_vox, mode='nearest'),
                    lambda: _on_gpu(vol, gpu, halo), 'gaussian')


def grey_opening(vol: np.ndarray, size: Sequence[int]) -> np.ndarray:
    """``scipy.ndimage.grey_opening(vol, size, mode='nearest')`` (odd sizes)."""
    size = tuple(int(s) for s in size)
    gpu = ((lambda a: cndi.grey_opening(a, size=size, mode='nearest')) if ENGINE == 'cupy'
           else (lambda t: _torch_pool(_torch_pool(t, size, 'min'), size, 'max')))
    return _try_gpu(lambda: ndi.grey_opening(vol, size=size, mode='nearest'),
                    lambda: _on_gpu(vol, gpu, size[0]), 'opening')


def uniform(vol: np.ndarray, size: Sequence[int]) -> np.ndarray:
    """``scipy.ndimage.uniform_filter(vol, size, mode='nearest')`` (odd sizes)."""
    size = tuple(int(s) for s in size)
    gpu = ((lambda a: cndi.uniform_filter(a, size=size, mode='nearest')) if ENGINE == 'cupy'
           else (lambda t: _torch_pool(t, size, 'avg')))
    return _try_gpu(lambda: ndi.uniform_filter(vol, size=size, mode='nearest'),
                    lambda: _on_gpu(vol, gpu, size[0] // 2), 'uniform')


# XY-only median windows up to this many voxels run as a compiled CPU kernel:
# faster than the GPU once the planes' transfers are counted (3 x 3 on a
# 16 x 12709 x 9845 slab: ~7 s GPU, ~1 s on the CPU cores)
MAX_PLANE_MEDIAN_WINDOW = 25

if HAS_NUMBA:
    _median_lock = threading.Lock()      # one kernel at a time; each uses every core

    @numba.njit(parallel=True, cache=True)
    def _median_planes_kernel(vol, ky, kx):
        nz, ny, nx = vol.shape
        ry, rx = ky // 2, kx // 2
        k = ky * kx
        out = np.empty(vol.shape, np.float32)
        for row in numba.prange(nz * ny):
            z = row // ny
            y = row - z * ny
            buf = np.empty(k, np.float32)
            for x in range(nx):
                n = 0
                for dy in range(-ry, ry + 1):
                    yy = min(max(y + dy, 0), ny - 1)            # 'nearest' padding
                    for dx in range(-rx, rx + 1):
                        xx = min(max(x + dx, 0), nx - 1)
                        v = vol[z, yy, xx]
                        i = n                                    # insertion sort
                        while i > 0 and buf[i - 1] > v:
                            buf[i] = buf[i - 1]
                            i -= 1
                        buf[i] = v
                        n += 1
                out[z, y, x] = buf[k // 2]
        return out


def _median_planes(vol: np.ndarray, size_yx: Sequence[int]) -> np.ndarray:
    """Median over an odd ``(ky, kx)`` window in every plane, all cores."""
    with _median_lock:
        return _median_planes_kernel(np.ascontiguousarray(vol, np.float32),
                                     int(size_yx[0]), int(size_yx[1]))


def median(vol: np.ndarray, size: Sequence[int]) -> np.ndarray:
    """``scipy.ndimage.median_filter(vol, size, mode='nearest')`` (odd sizes)."""
    size = tuple(int(s) for s in size)
    n = math.prod(size)
    if n == 1:
        return np.asarray(vol, np.float32)
    if (HAS_NUMBA and vol.ndim == 3 and size[0] == 1 and all(s % 2 for s in size)
            and n <= MAX_PLANE_MEDIAN_WINDOW and _state['device'] != 'gpu'):
        return _median_planes(vol, size[1:])
    cpu = lambda: ndi.median_filter(vol, size=size, mode='nearest')   # noqa: E731
    if ENGINE == 'torch' and n > MAX_TORCH_MEDIAN_WINDOW:
        return cpu()
    gpu = ((lambda a: cndi.median_filter(a, size=size, mode='nearest')) if ENGINE == 'cupy'
           else (lambda t: _torch_median(t, size)))
    return _try_gpu(cpu, lambda: _on_gpu(vol, gpu, size[0] // 2, factor=2.0), 'median')
