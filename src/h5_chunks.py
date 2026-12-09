"""
src/h5_chunks.py
Parallel reads of gzip-compressed HDF5 datasets.

h5py inflates chunks inside the HDF5 library on one core and under its
global lock: a thread pool gives no read speed-up, and a writer in another
thread (the streamed ``.ims`` writer) waits for the whole read.  zlib
releases the GIL, so reading each chunk's raw bytes (fast, under the lock)
and inflating them on a thread pool uses the whole CPU and gives exactly the
array h5py would -- the inverse of ``ims_writer._write_slab_parallel``.
"""

from __future__ import annotations

import math
import os
import zlib
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from typing import Optional, Sequence, Tuple

import h5py
import numpy as np
from h5py import h5z
from h5py._objects import phil

# filter pipelines decoded here: deflate, optionally after the byte shuffle
_DEFLATE = (h5z.FILTER_DEFLATE,)
_SHUFFLE_DEFLATE = (h5z.FILTER_SHUFFLE, h5z.FILTER_DEFLATE)


def _pipeline(dset: h5py.Dataset) -> Optional[Tuple[int, ...]]:
    if dset.chunks is None:
        return None
    plist = dset.id.get_create_plist()
    return tuple(plist.get_filter(i)[0] for i in range(plist.get_nfilters()))


def parallel_readable(dset: h5py.Dataset) -> bool:
    """Chunked and compressed with deflate (optionally after shuffle)."""
    return _pipeline(dset) in (_DEFLATE, _SHUFFLE_DEFLATE)


def _decode(raw: bytes, mask: int, pipeline: Tuple[int, ...], dtype: np.dtype,
            chunks: Sequence[int]) -> np.ndarray:
    """One stored chunk as an array; bit *i* of *mask* set = filter *i* was
    skipped for this chunk when it was written."""
    applied = [f for i, f in enumerate(pipeline) if not mask & (1 << i)]
    if h5z.FILTER_DEFLATE in applied:
        # the output size is known: one inflate call, which releases the GIL
        # (a growing buffer is resized, and copied, while holding it)
        buf = zlib.decompress(raw, bufsize=math.prod(chunks) * dtype.itemsize)
    else:
        buf = raw
    a = np.frombuffer(buf, np.uint8)
    if h5z.FILTER_SHUFFLE in applied and dtype.itemsize > 1:
        a = a.reshape(dtype.itemsize, -1).T          # undo the byte transpose
    return np.ascontiguousarray(a).view(dtype).reshape(chunks)


def _place(out: np.ndarray, dst: tuple, src: tuple, raw: Optional[bytes], mask: int,
           pipeline: Tuple[int, ...], chunks: Sequence[int], fill) -> None:
    if raw is None:                                  # never written: fill value
        out[dst] = fill
    else:
        out[dst] = _decode(raw, mask, pipeline, out.dtype, chunks)[src]


def read(dset: h5py.Dataset, box: Sequence[slice], n_threads: Optional[int] = None
         ) -> np.ndarray:
    """``dset[box]``, with the chunks inflated on a thread pool.

    Parameters
    ----------
    dset : h5py.Dataset
        Any dataset; ones that are not chunked deflate (+ shuffle) data, and
        boxes with steps, are read by h5py itself.
    box : sequence of slice
        One slice per axis.
    n_threads : int, optional
        Inflating workers (``None`` = ``min(32, cpu_count)``).

    Returns
    -------
    np.ndarray
        The box, identical to ``dset[box]``.
    """
    box = tuple(box)
    pipeline = _pipeline(dset)
    if pipeline not in (_DEFLATE, _SHUFFLE_DEFLATE) or len(box) != dset.ndim:
        return dset[box]
    ranges = [s.indices(n) for s, n in zip(box, dset.shape)]
    if any(step != 1 for _, _, step in ranges):
        return dset[box]
    ranges = [(a, max(a, b)) for a, b, _ in ranges]
    out = np.empty([b - a for a, b in ranges], dset.dtype)
    if out.size == 0:
        return out
    chunks = dset.chunks
    grid = [range(a // c, -(-b // c)) for (a, b), c in zip(ranges, chunks)]
    fill = dset.fillvalue
    n_threads = n_threads or min(32, os.cpu_count() or 1)
    with ThreadPoolExecutor(n_threads) as pool:
        pending = deque()
        for idx in product(*grid):
            offset = tuple(i * c for i, c in zip(idx, chunks))
            with phil:                  # h5py is not thread-safe: the writer holds it too
                try:
                    mask, raw = dset.id.read_direct_chunk(offset)
                except (KeyError, OSError, RuntimeError, ValueError):
                    mask, raw = 0, None
            lo = [max(a, o) for (a, _), o in zip(ranges, offset)]
            hi = [min(b, o + c) for (_, b), o, c in zip(ranges, offset, chunks)]
            dst = tuple(slice(l - a, h - a) for l, h, (a, _) in zip(lo, hi, ranges))
            src = tuple(slice(l - o, h - o) for l, h, o in zip(lo, hi, offset))
            pending.append(pool.submit(_place, out, dst, src, raw, mask, pipeline,
                                       chunks, fill))
            while len(pending) > 4 * n_threads:      # bounded compressed bytes in flight
                pending.popleft().result()
        for fut in pending:
            fut.result()
    return out
