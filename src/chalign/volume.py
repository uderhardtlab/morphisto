"""
src/chalign/volume.py
Block access to one multi-channel Imaris file, and its channel table.

Channel alignment reads many small blocks from several channels of one file.
``fusion_pipeline.read_block`` reopens the file and re-reads the pyramid
attributes on every call, which dominates the cost of a few hundred small
reads; :class:`ImsVolume` keeps one read-only handle per thread and the level
table in memory.  The frame convention is ``fusion_pipeline``'s (see
``chalign/__init__.py``), so coordinates computed here can be passed to any
function of that module unchanged.
"""

from __future__ import annotations

import re
import threading
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Sequence

import h5py
import numpy as np

import fusion_pipeline as fp
from ims_writer import read_geometry

from .h5read import ChunkCache, ChunkReader

# Approximate excitation / emission peaks (nm) of common labels, used only to
# pre-fill the channel table when the file carries no wavelengths.  The
# notebook shows the values for editing; nothing downstream trusts them more
# than the user does.
DYE_PEAKS_NM: dict[str, tuple[float, float]] = {
    "DAPI": (358, 461),
    "HOECHST": (350, 461),
    "A405": (401, 421),
    "A488": (490, 525),
    "GFP": (488, 507),
    "EGFP": (488, 507),
    "A514": (518, 540),
    "A532": (532, 554),
    "A546": (556, 573),
    "A555": (555, 565),
    "CY3": (550, 570),
    "TDTOMATO": (554, 581),
    "A568": (578, 603),
    "MCHERRY": (587, 610),
    "A594": (590, 617),
    "A633": (632, 647),
    "A647": (650, 665),
    "CY5": (649, 670),
    "TOPRO3": (642, 661),
    "A660": (663, 690),
    "A680": (679, 702),
    "A700": (702, 723),
    "A750": (749, 775),
    "CY7": (750, 773),
    "A790": (784, 814),
}

_TOKEN = re.compile(r"[A-Za-z]+[0-9]*|[0-9]+")

# Laser lines and emission filter band centres (nm) of the lab's Luxendo
# MuVi SPIM, keyed by the acquisition channel number that LuxControl writes
# into channel names ("chan:1 stack:0 ... cam:long").  Emission bands:
# 500-530, 580-627, 655-704, 810-874 nm.
MUVI_CHANNELS: dict[int, tuple[float, float]] = {
    0: (488.0, 515.0),
    1: (561.0, 603.5),
    2: (642.0, 679.5),
    3: (785.0, 842.0),
}

_ACQ_CHANNEL = re.compile(r"\bchan:(\d+)")


@dataclass
class ChannelInfo:
    """One channel of the file.

    Attributes
    ----------
    index : int
        Channel index in the file.
    name : str
        Display name from the file.
    ex_nm, em_nm : float or None
        Excitation / emission wavelength in nm, if known.
    source : str
        Where the wavelengths came from: ``"file"``, ``"instrument"``,
        ``"name"``, ``"user"`` (assigned in the notebook) or ``""``.
    """

    index: int
    name: str
    ex_nm: float | None = None
    em_nm: float | None = None
    source: str = ""

    def label(self) -> str:
        return f"{self.index}: {self.name}"

    def to_dict(self) -> dict:
        return asdict(self)


def _float_or_none(text: str) -> float | None:
    try:
        value = float(str(text).strip())
    except ValueError:
        return None
    return value if value > 0 else None


def wavelengths_from_name(name: str) -> tuple[float, float] | None:
    """Excitation / emission peaks of the first known label named in *name*.

    Matches tokens such as ``A488``, ``AF647``, ``Alexa 594``, ``Cy5``,
    ``DAPI`` case-insensitively.
    """
    compact = re.sub(r"(?i)alexa\s*(fluor)?\s*", "A", name)
    compact = re.sub(r"(?i)\bAF(?=\d{3})", "A", compact)
    compact = compact.replace("-", "")
    for token in _TOKEN.findall(compact):
        key = token.upper()
        if key in DYE_PEAKS_NM:
            return DYE_PEAKS_NM[key]
    return None


def channel_table(
    path: str | Path,
    instrument: dict[int, tuple[float, float]] | None = MUVI_CHANNELS,
) -> list[ChannelInfo]:
    """Channels of an IMS file with their wavelengths where available.

    Wavelengths come, in this order, from the ``LSMExcitationWavelength`` /
    ``LSMEmissionWavelength`` attributes, from the acquisition channel number
    in a LuxControl name (``chan:N``) looked up in *instrument*, or from a
    known label in the channel name (``A647``, ``Cy5``, ...).
    """
    geom = read_geometry(path)
    out = []
    with h5py.File(str(path), "r") as f:
        info = f["DataSetInfo"]
        for c, name in enumerate(geom.channel_names):
            ch = ChannelInfo(index=c, name=name)
            grp = info.get(f"Channel {c}")
            if grp is not None:
                ex = _float_or_none(fp._decode(grp.attrs.get("LSMExcitationWavelength", b"")))
                em = _float_or_none(fp._decode(grp.attrs.get("LSMEmissionWavelength", b"")))
                if ex or em:
                    ch.ex_nm, ch.em_nm, ch.source = ex, em, "file"
            hit = _ACQ_CHANNEL.search(name)
            if ch.source == "" and instrument and hit and int(hit.group(1)) in instrument:
                ch.ex_nm, ch.em_nm = (float(v) for v in instrument[int(hit.group(1))])
                ch.source = "instrument"
            if ch.source == "":
                guess = wavelengths_from_name(name)
                if guess is not None:
                    ch.ex_nm, ch.em_nm = float(guess[0]), float(guess[1])
                    ch.source = "name"
            out.append(ch)
    return out


class ImsVolume:
    """Read-only block access to the channels of one IMS file.

    Parameters
    ----------
    path : str or Path
        The ``.ims`` file.
    cache_gb : float
        Budget of the shared cache of decompressed chunks (0 disables it).

    Reads go through :class:`h5read.ChunkReader`: compressed chunks are
    fetched under h5py's lock but inflated outside it, so many threads read
    in parallel instead of queueing behind one lock.

    Attributes
    ----------
    levels : list of dict
        ``fusion_pipeline.list_levels`` output: per level ``shape_zyx``,
        ``voxel_um`` and ``origin_um``.
    channels : list of ChannelInfo
        Current channel table; wavelengths may be reassigned by the user.
    inferred_channels : list of ChannelInfo
        The table as read from the file, kept to revert an assignment.
    """

    def __init__(self, path: str | Path, cache_gb: float = 2.0) -> None:
        self.path = Path(path)
        self.geometry = read_geometry(self.path)
        self.levels = fp.list_levels(self.path, 0)
        self.inferred_channels = channel_table(self.path)
        self.channels = [replace(c) for c in self.inferred_channels]
        self.cache = ChunkCache(int(cache_gb * 1024 ** 3))
        self._local = threading.local()
        self._handles: list[h5py.File] = []
        self._lock = threading.Lock()
        self._pool = None

    # -- geometry -------------------------------------------------------------

    @property
    def n_channels(self) -> int:
        return len(self.channels)

    def level(self, level: int) -> dict:
        """Shape, voxel and origin of one pyramid level."""
        return self.levels[int(level)]

    def voxel(self, level: int) -> np.ndarray:
        return np.asarray(self.level(level)["voxel_um"], float)

    def origin(self, level: int) -> np.ndarray:
        return np.asarray(self.level(level)["origin_um"], float)

    def shape(self, level: int) -> np.ndarray:
        return np.asarray(self.level(level)["shape_zyx"], int)

    def extent_um(self, level: int = 0) -> np.ndarray:
        """Physical size (z, y, x) covered by the voxel centres of a level."""
        return (self.shape(level) - 1) * self.voxel(level)

    def index_to_um(self, level: int, idx) -> np.ndarray:
        """Voxel index (any shape ending in 3) -> um in the shared frame."""
        return self.origin(level) + np.asarray(idx, float) * self.voxel(level)

    def um_to_index(self, level: int, pts_um) -> np.ndarray:
        """um -> fractional voxel index at *level*."""
        return (np.asarray(pts_um, float) - self.origin(level)) / self.voxel(level)

    def pick_level(self, target_um: float) -> int:
        """Level whose mean voxel size is closest to *target_um*."""
        sizes = [float(np.mean(d["voxel_um"])) for d in self.levels]
        return int(np.argmin([abs(s - target_um) for s in sizes]))

    # -- data -----------------------------------------------------------------

    def _file(self) -> h5py.File:
        f = getattr(self._local, "handle", None)
        if f is None or not f.id.valid:
            f = h5py.File(str(self.path), "r")
            self._local.handle = f
            with self._lock:
                self._handles.append(f)
        return f

    def _reader(self, channel: int, level: int) -> ChunkReader:
        """This thread's reader of one dataset (shared chunk cache)."""
        readers = getattr(self._local, "readers", None)
        if readers is None or getattr(self._local, "handle", None) is None \
                or not self._local.handle.id.valid:
            readers = self._local.readers = {}
        key = (int(channel), int(level))
        r = readers.get(key)
        if r is None:
            ds = self._file()[fp._data_path(int(level), int(channel))]
            r = readers[key] = ChunkReader(ds, self.shape(level), self.cache, key)
        return r

    def _big_pool(self):
        if self._pool is None:
            from concurrent.futures import ThreadPoolExecutor
            import os

            self._pool = ThreadPoolExecutor(max_workers=min(32, os.cpu_count() or 4))
        return self._pool

    def read(self, channel: int, level: int, lo: Sequence[int],
             hi: Sequence[int]) -> np.ndarray:
        """Block ``[lo:hi]`` (z, y, x indices) of one channel, file dtype.

        Indices must lie inside the level's logical shape; the padded region
        Imaris stores beyond it is never returned.  Large boxes (> 64 M
        voxels) are inflated by a thread pool, small ones in the calling
        thread (which is itself one of many workers).
        """
        lo = np.asarray(lo, int)
        hi = np.asarray(hi, int)
        shape = self.shape(level)
        if (lo < 0).any() or (hi > shape).any() or (hi <= lo).any():
            raise IndexError(f"block {lo.tolist()}:{hi.tolist()} outside {shape.tolist()}")
        pool = self._big_pool() if np.prod(hi - lo) > 64e6 else None
        return self._reader(channel, level).read(lo, hi, pool)

    def load(self, channel: int, level: int) -> np.ndarray:
        """A whole level of one channel (use coarse levels only)."""
        return self.read(channel, level, (0, 0, 0), self.shape(level))

    def close(self) -> None:
        with self._lock:
            for f in self._handles:
                try:
                    f.close()
                except Exception:
                    pass
            self._handles.clear()
        self._local = threading.local()
        self.cache.clear()
        if self._pool is not None:
            self._pool.shutdown(wait=False)
            self._pool = None

    def __enter__(self) -> "ImsVolume":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
