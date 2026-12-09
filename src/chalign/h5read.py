"""
src/chalign/h5read.py
Parallel reading of compressed HDF5 boxes.

h5py serialises every call through one global lock, and reading a gzip
chunk through it spends ~90% of the time decompressing (measured on the knee
file: 0.13 ms to fetch a 1 MB chunk, 1.2 ms to inflate it).  Block matching
and export read thousands of boxes from many threads, so through plain
slicing the whole pipeline queues behind that lock (~18 boxes/s of
128^3 + 152^3 voxels, whatever the thread count).

:class:`ChunkReader` fetches the raw chunk bytes through h5py's low-level
``read_direct_chunk`` (fast, still under the lock) and inflates them with
``zlib`` outside it, in the calling thread or in a pool -- ``zlib`` releases
the GIL, so this runs on all cores.  Decompressed chunks are kept in a
bounded LRU cache: neighbouring blocks, and the margins of moving blocks,
share chunks.

Supported filter pipelines: none, deflate (gzip), shuffle + deflate.  Any
other filter (LZ4, bitshuffle, scale-offset, ...) falls back to h5py slicing,
which is always correct, just serial.
"""

from __future__ import annotations

import threading
import zlib
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from typing import Sequence

import h5py
import numpy as np

FILTER_DEFLATE = 1
FILTER_SHUFFLE = 2


class ChunkCache:
    """Thread-safe LRU cache of decompressed chunks with a byte budget."""

    def __init__(self, max_bytes: int = 2 * 1024 ** 3) -> None:
        self.max_bytes = int(max_bytes)
        self._data: OrderedDict = OrderedDict()
        self._bytes = 0
        self._lock = threading.Lock()
        self.hits = 0
        self.misses = 0

    def get(self, key):
        with self._lock:
            arr = self._data.get(key)
            if arr is not None:
                self._data.move_to_end(key)
                self.hits += 1
            else:
                self.misses += 1
            return arr

    def put(self, key, arr: np.ndarray) -> None:
        if self.max_bytes <= 0:
            return
        with self._lock:
            if key in self._data:
                return
            self._data[key] = arr
            self._bytes += arr.nbytes
            while self._bytes > self.max_bytes and self._data:
                _, old = self._data.popitem(last=False)
                self._bytes -= old.nbytes

    def clear(self) -> None:
        with self._lock:
            self._data.clear()
            self._bytes = 0


class ChunkReader:
    """Box reads of one chunked dataset with parallel decompression.

    Parameters
    ----------
    dset : h5py.Dataset
        Open dataset (opened in the thread that owns the file).
    shape : (Z, Y, X)
        Logical shape (Imaris pads ``Data`` to whole chunks).
    cache : ChunkCache, optional
        Shared cache; ``key`` distinguishes datasets inside it.
    key : hashable
        Prefix of this dataset's cache keys.
    """

    def __init__(self, dset: h5py.Dataset, shape: Sequence[int],
                 cache: ChunkCache | None = None, key=None) -> None:
        self.dset = dset
        self.shape = np.asarray(shape, int)
        self.dtype = dset.dtype
        self.chunks = np.asarray(dset.chunks or dset.shape, int)
        self.cache = cache
        self.key = key if key is not None else id(dset)
        self.fill = dset.fillvalue if dset.fillvalue is not None else 0
        self.pipeline = self._pipeline()
        self.direct = dset.chunks is not None and self.pipeline is not None

    def _pipeline(self) -> list[int] | None:
        """Filter ids in write order, or None when unsupported."""
        plist = self.dset.id.get_create_plist()
        ids = [plist.get_filter(i)[0] for i in range(plist.get_nfilters())]
        if all(f in (FILTER_DEFLATE, FILTER_SHUFFLE) for f in ids):
            return ids
        return None

    def _decode(self, raw: bytes, mask: int) -> np.ndarray:
        data = raw
        # undo filters in reverse order; bit i of mask set = filter i skipped
        for i in reversed(range(len(self.pipeline))):
            if mask & (1 << i):
                continue
            if self.pipeline[i] == FILTER_DEFLATE:
                data = zlib.decompress(data)
            elif self.pipeline[i] == FILTER_SHUFFLE and self.dtype.itemsize > 1:
                b = np.frombuffer(data, np.uint8)
                data = b.reshape(self.dtype.itemsize, -1).T.tobytes()
        return np.frombuffer(data, self.dtype).reshape(tuple(self.chunks))

    def _make(self, offset: tuple, raw) -> np.ndarray:
        """Decode prefetched ``(mask, bytes)`` (None = never written) and cache."""
        if raw is None:
            arr = np.full(tuple(self.chunks), self.fill, self.dtype)
        else:
            arr = self._decode(raw[1], raw[0])
        if self.cache is not None:
            self.cache.put((self.key, offset), arr)
        return arr

    def _chunk(self, offset: tuple) -> np.ndarray:
        """Decompressed chunk at *offset*, from the cache when possible."""
        if self.cache is not None:
            hit = self.cache.get((self.key, offset))
            if hit is not None:
                return hit
        return self._make(offset, self._raw(offset))

    def _raw(self, offset: tuple):
        try:
            return self.dset.id.read_direct_chunk(offset)
        except (KeyError, ValueError, OSError, RuntimeError):
            return None

    def read(self, lo: Sequence[int], hi: Sequence[int],
             pool: ThreadPoolExecutor | None = None) -> np.ndarray:
        """Box ``[lo:hi]`` (indices inside the logical shape) in the file dtype.

        Without *pool* the chunks are inflated in the calling thread (block
        matching: many threads each read a small box).  With *pool* the raw
        bytes are fetched here and inflated in the pool (export: one thread
        reads a whole slab).
        """
        lo = np.asarray(lo, int)
        hi = np.asarray(hi, int)
        if not self.direct:
            return self.dset[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
        out = np.empty(tuple(hi - lo), self.dtype)
        c = self.chunks
        first = lo // c
        last = (hi - 1) // c
        offsets = [(int(z * c[0]), int(y * c[1]), int(x * c[2]))
                   for z in range(first[0], last[0] + 1)
                   for y in range(first[1], last[1] + 1)
                   for x in range(first[2], last[2] + 1)]

        def place(offset, arr):
            o = np.asarray(offset)
            a = np.maximum(lo, o)
            b = np.minimum(hi, o + c)
            out[a[0] - lo[0]:b[0] - lo[0], a[1] - lo[1]:b[1] - lo[1],
                a[2] - lo[2]:b[2] - lo[2]] = arr[a[0] - o[0]:b[0] - o[0],
                                                 a[1] - o[1]:b[1] - o[1],
                                                 a[2] - o[2]:b[2] - o[2]]

        if pool is None:
            for off in offsets:
                place(off, self._chunk(off))
            return out
        # raw fetches here (serial, cheap: no h5py call leaves this thread),
        # inflation in the pool
        jobs = []
        for off in offsets:
            hit = self.cache.get((self.key, off)) if self.cache is not None else None
            if hit is not None:
                place(off, hit)
            else:
                jobs.append((off, self._raw(off)))
        list(pool.map(lambda j: place(j[0], self._make(j[0], j[1])), jobs))
        return out
