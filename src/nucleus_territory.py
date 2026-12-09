"""
src/nucleus_territory.py
Nucleus territories: which nucleus every voxel near the nuclei belongs to.

A voxel within ``max_um`` of a nucleus belongs to the nearest one -- a
Voronoi partition in um, so the coarse Z sampling counts at its true size.
One distance transform with nearest-voxel indices gives owner and distance
together.  It runs in cubic blocks, each with a halo of the voxels within
reach: on the GPU when CuPy can run kernels (its transform pads every input
to a cube, so blocks keep that small), otherwise on CPU threads.

Used by :mod:`interactive_classifier` (territory features).
"""

from __future__ import annotations

import itertools
import math
from concurrent.futures import ThreadPoolExecutor
from typing import Iterator, Optional, Sequence, Tuple

import numpy as np
from scipy import ndimage as ndi


def _gpu():
    """``(cupy, cupyx.scipy.ndimage)`` when CuPy can run kernels, else Nones."""
    try:
        import cuda_env
    except ImportError:
        return None, None
    cp = cuda_env.import_cupy()
    if cp is None:
        return None, None
    from cupyx.scipy import ndimage as cndi
    return cp, cndi


def gpu_available() -> bool:
    """True when :func:`territory_map` can run on the GPU."""
    return _gpu()[0] is not None


def _blocks(shape: Sequence[int], block: int, halo: Sequence[int]
            ) -> Iterator[Tuple[Tuple[slice, ...], Tuple[slice, ...]]]:
    """``(core, padded)`` slices tiling *shape* in cubes of edge *block*,
    padded by *halo* voxels per axis."""
    for starts in itertools.product(*(range(0, n, block) for n in shape)):
        core = tuple(slice(s, min(s + block, n)) for s, n in zip(starts, shape))
        yield core, tuple(slice(max(0, c.start - h), min(n, c.stop + h))
                          for c, h, n in zip(core, halo, shape))


def territory_map(labels: np.ndarray, spacing: Sequence[float], max_um: float,
                  block: int = 256, gpu: Optional[bool] = None, n_workers: int = 16
                  ) -> Tuple[np.ndarray, np.ndarray]:
    """Owner and distance of every voxel within *max_um* of a nucleus.

    Parameters
    ----------
    labels : np.ndarray
        ``(Z, Y, X)`` nucleus labels, 0 = background.
    spacing : sequence of float
        Voxel size ``(z, y, x)`` in um.
    max_um : float
        Reach of a territory from the nucleus surface.
    block : int
        Edge of the blocks in voxels (memory and speed, not the result).
    gpu : bool or None
        None: GPU when usable; True: require it; False: CPU.
    n_workers : int
        CPU threads.

    Returns
    -------
    owner : np.ndarray
        Nearest nucleus (the label itself inside nuclei), 0 beyond *max_um*;
        dtype of *labels*.  Where two nuclei are equally near, either one.
    distance : np.ndarray
        float32 um to the nearest nucleus voxel: 0 inside nuclei, inf beyond
        *max_um*.
    """
    cp, cndi = _gpu() if gpu is not False else (None, None)
    if gpu and cp is None:
        raise RuntimeError('GPU requested, but CuPy cannot run kernels here')
    halo = [int(math.ceil(max_um / s)) for s in spacing]
    owner = np.zeros_like(labels)
    distance = np.full(labels.shape, np.inf, np.float32)

    def run(core: Tuple[slice, ...], padded: Tuple[slice, ...]) -> None:
        sub = labels[padded]
        if not sub.any():
            return
        inner = tuple(slice(c.start - p.start, c.stop - p.start)
                      for c, p in zip(core, padded))
        if cp is None:
            dist, idx = ndi.distance_transform_edt(sub == 0, sampling=spacing,
                                                   return_indices=True)
            nearest = sub[tuple(i[inner] for i in idx)]
            dist = dist[inner]
        else:
            sub = cp.asarray(sub)
            dist, idx = cndi.distance_transform_edt(
                sub == 0, sampling=tuple(spacing), return_indices=True,
                float64_distances=False)
            nearest = sub[tuple(i[inner] for i in idx)].get()
            dist = dist[inner].get()
        within = dist <= max_um
        owner[core] = np.where(within, nearest, 0)
        distance[core] = np.where(within, dist, np.inf)

    blocks = list(_blocks(labels.shape, block, halo))
    if cp is None:
        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            list(pool.map(lambda b: run(*b), blocks))
    else:
        for core, padded in blocks:
            run(core, padded)
        cp.get_default_memory_pool().free_all_blocks()
    return owner, distance
