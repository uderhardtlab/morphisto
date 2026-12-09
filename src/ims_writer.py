"""
src/ims_writer.py
Write NumPy volumes to Imaris 5.5 (.ims / HDF5) files.

The Imaris ``.ims`` container is an HDF5 file with a fixed group layout::

    /DataSet/ResolutionLevel {L}/TimePoint 0/Channel {C}/Data   (Z, Y, X)
    /DataSetInfo/Image        -- extents (ExtMin/ExtMax), X/Y/Z, Unit
    /DataSetInfo/Channel {C}  -- Name, Color, ColorRange, ...
    /DataSetInfo/TimeInfo     -- time points

String attributes are stored as fixed-length ``|S1`` character arrays (one
element per character); this module reproduces that layout so the resulting
file opens in Imaris, napari and the MORPHISTO readers unchanged.

The primary entry point is :func:`write_ims`.  :func:`read_geometry` reads the
extents and voxel size back from a source file so a converted volume can be
written with pixel-for-pixel identical geometry.
"""

from __future__ import annotations

import os
import zlib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Callable, Iterable, Iterator, Sequence

import h5py
from h5py._objects import phil
import numpy as np

try:
    import numba
    HAS_NUMBA = True
except ImportError:
    HAS_NUMBA = False

# Default channel colours (R G B, 0-1) cycled when the caller gives none.
_DEFAULT_COLORS: list[tuple[float, float, float]] = [
    (0.0, 0.0, 1.0),   # blue   -- typical nuclear channel
    (0.0, 1.0, 0.0),   # green
    (1.0, 0.0, 0.0),   # red
    (1.0, 1.0, 0.0),   # yellow
    (1.0, 0.0, 1.0),   # magenta
    (0.0, 1.0, 1.0),   # cyan
    (1.0, 1.0, 1.0),   # white
]


# ----------------------------------------------------------------------------
# Attribute helpers -- Imaris stores strings as |S1 char arrays
# ----------------------------------------------------------------------------

def _str_attr(value: str) -> np.ndarray:
    """Encode a Python string as an Imaris-style ``|S1`` character array."""
    value = value.encode("ascii", "replace").decode("ascii")
    return np.array(list(value), dtype="S1")


def _num_str(value: float) -> str:
    """Format a float the way Imaris does (fixed decimals, no exponent)."""
    return f"{float(value):.9f}"


def _set_str_attrs(group: h5py.Group, attrs: dict) -> None:
    for key, val in attrs.items():
        group.attrs.create(key, _str_attr(str(val)))


def _decode_attr(v) -> str:
    if isinstance(v, bytes):
        return v.decode(errors="replace")
    if isinstance(v, np.ndarray):
        return b"".join(v.flat).decode(errors="replace").strip("\x00")
    if isinstance(v, np.void):
        return v.tobytes().decode(errors="replace").strip("\x00")
    return str(v)


# ----------------------------------------------------------------------------
# Source geometry
# ----------------------------------------------------------------------------

@dataclass
class ImsGeometry:
    """Physical geometry read from (or written to) an IMS file.

    Attributes
    ----------
    shape_zyx : tuple[int, int, int]
        Logical (unpadded) pixel dimensions.
    voxel_um : list[float]
        ``[dz, dy, dx]`` voxel size in micrometres.
    ext_min : list[float]
        ``[x0, y0, z0]`` origin of the bounding box in micrometres.
    ext_max : list[float]
        ``[x1, y1, z1]`` far corner of the bounding box in micrometres.
    unit : str
        Spatial unit string (usually ``"um"``).
    channel_names : list[str]
        One display name per channel.
    channel_colors : list[tuple[float, float, float]]
        One base colour (R, G, B in 0-1) per channel.
    """

    shape_zyx: tuple[int, int, int]
    voxel_um: list[float]
    ext_min: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    ext_max: list[float] | None = None
    unit: str = "um"
    channel_names: list[str] = field(default_factory=list)
    channel_colors: list[tuple[float, float, float]] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.ext_max is None:
            z, y, x = self.shape_zyx
            dz, dy, dx = self.voxel_um
            self.ext_max = [
                self.ext_min[0] + x * dx,
                self.ext_min[1] + y * dy,
                self.ext_min[2] + z * dz,
            ]


def read_geometry(path: str | Path, resolution_level: int = 0) -> ImsGeometry:
    """Read extents, voxel size and channel metadata from an IMS file.

    Parameters
    ----------
    path : str or Path
        Source ``.ims`` file.
    resolution_level : int
        Pyramid level whose logical shape is reported (default 0).

    Returns
    -------
    ImsGeometry
        Geometry suitable for passing straight to :func:`write_ims` so the
        output matches the source dimensions and voxel size exactly.
    """
    path = Path(path)
    with h5py.File(str(path), "r") as f:
        info = f["DataSetInfo"]["Image"].attrs

        def _f(key: str, default: float = 0.0) -> float:
            try:
                return float(_decode_attr(info[key]))
            except Exception:
                return default

        nx = int(_f("X"))
        ny = int(_f("Y"))
        nz = int(_f("Z"))
        if resolution_level:
            # the level's own logical size; the extents stay, the voxel grows
            lvl = f[f"DataSet/ResolutionLevel {int(resolution_level)}/TimePoint 0/Channel 0"]
            nz, ny, nx = (int(float(_decode_attr(lvl.attrs[f"ImageSize{a}"]))) for a in "ZYX")
        ext_min = [_f("ExtMin0"), _f("ExtMin1"), _f("ExtMin2")]
        ext_max = [_f("ExtMax0", 1.0), _f("ExtMax1", 1.0), _f("ExtMax2", 1.0)]
        unit = _decode_attr(info["Unit"]) if "Unit" in info else "um"

        voxel = [
            (ext_max[2] - ext_min[2]) / max(nz, 1),
            (ext_max[1] - ext_min[1]) / max(ny, 1),
            (ext_max[0] - ext_min[0]) / max(nx, 1),
        ]

        tp0 = f["DataSet/ResolutionLevel 0/TimePoint 0"]
        n_ch = len([k for k in tp0.keys() if k.startswith("Channel")])

        names, colors = [], []
        for c in range(n_ch):
            key = f"Channel {c}"
            names.append(f"Channel {c}")
            colors.append(_DEFAULT_COLORS[c % len(_DEFAULT_COLORS)])
            grp = f["DataSetInfo"].get(key)
            if grp is None:
                continue
            if "Name" in grp.attrs:
                nm = _decode_attr(grp.attrs["Name"]).strip()
                if nm:
                    names[-1] = nm
            if "Color" in grp.attrs:
                try:
                    rgb = tuple(
                        float(x) for x in _decode_attr(grp.attrs["Color"]).split()
                    )
                    if len(rgb) == 3:
                        colors[-1] = rgb
                except Exception:
                    pass

    return ImsGeometry(
        shape_zyx=(nz, ny, nx),
        voxel_um=voxel,
        ext_min=ext_min,
        ext_max=ext_max,
        unit=unit,
        channel_names=names,
        channel_colors=colors,
    )


# ----------------------------------------------------------------------------
# Resolution pyramid
# ----------------------------------------------------------------------------

POOL_THREADS = 8            # concurrent bands in _downsample2


def _downsample2(vol: np.ndarray, axes: Sequence[int],
                 band_bytes: int = 1 << 30) -> np.ndarray:
    """Halve *vol* along the given axes by 2x2 block averaging.

    Pools in float32 one Z-band at a time so the working set stays bounded
    (about ``band_bytes`` of temporaries) whatever the input size -- a whole
    pyramid level can be tens of GB.  Integer inputs are rounded and cast
    back so integer images stay integer.  Odd-length axes are cropped by one
    before pooling.
    """
    axes = sorted(set(int(a) for a in axes if vol.shape[a] >= 2))
    if not axes:
        return vol
    out_shape = tuple((s // 2) * 2 // 2 if ax in axes else s
                      for ax, s in enumerate(vol.shape))
    out = np.empty(out_shape, dtype=vol.dtype)
    is_int = np.issubdtype(vol.dtype, np.integer)
    info = np.iinfo(vol.dtype) if is_int else None

    # Band along axis 0 with an even source depth so Z pooling pairs never
    # straddle a band boundary.
    plane = int(np.prod(vol.shape[1:], dtype=np.int64)) * 4  # float32 bytes
    step = max(2, band_bytes // max(1, plane))
    step -= step % 2
    z_src_total = (vol.shape[0] // 2) * 2 if 0 in axes else vol.shape[0]
    # Bands along Y as well: a streamed slab is a single Z band, which would
    # pool on one core (74% of write_ims_streamed's time before this split).
    # Y bands start on even rows, so pooling pairs never straddle them and
    # every output voxel is computed exactly as without the split.
    split_y = vol.ndim >= 2
    y_src_total = ((vol.shape[1] // 2) * 2 if 1 in axes else vol.shape[1]) if split_y else 0
    y_step = max(2, -(-y_src_total // (2 * POOL_THREADS))) if split_y else 0
    y_step += y_step % 2

    def pool_band(job):
        z0, y0 = job
        z1 = min(z0 + step, z_src_total)
        if split_y:
            y1 = min(y0 + y_step, y_src_total)
            band = vol[z0:z1, y0:y1].astype(np.float32)
        else:
            band = vol[z0:z1].astype(np.float32)
        for ax in axes:
            n = (band.shape[ax] // 2) * 2
            sl = [slice(None)] * band.ndim
            sl[ax] = slice(0, n)
            band = band[tuple(sl)].reshape(
                *band.shape[:ax], n // 2, 2, *band.shape[ax + 1:]
            ).mean(axis=ax + 1, dtype=np.float32)
        if is_int:
            band = np.clip(np.rint(band), info.min, info.max)
        oz0 = z0 // 2 if 0 in axes else z0
        if split_y:
            oy0 = y0 // 2 if 1 in axes else y0
            out[oz0:oz0 + band.shape[0], oy0:oy0 + band.shape[1]] = band.astype(vol.dtype)
        else:
            out[oz0:oz0 + band.shape[0]] = band.astype(vol.dtype)

    # bands on threads (NumPy releases the GIL in its loops); at most
    # POOL_THREADS bands -- each about band_bytes of temporaries -- at once
    starts = list(range(0, z_src_total, step))
    jobs = [(z0, y0) for z0 in starts
            for y0 in (range(0, y_src_total, y_step) if split_y else [0])]
    with ThreadPoolExecutor(max(1, min(POOL_THREADS, len(jobs)))) as pool:
        list(pool.map(pool_band, jobs))
    return out


def _pyramid_levels(shape_zyx: tuple[int, int, int],
                    max_levels: int | None = None,
                    min_xy: int = 256) -> list[tuple[bool, bool, bool]]:
    """Plan pyramid down-sampling per level.

    Returns a list (one entry per *additional* level beyond level 0) of
    ``(reduce_z, reduce_y, reduce_x)`` flags.  XY is halved every level; Z is
    halved only while it stays comfortably above the anisotropy floor so thin
    stacks are not crushed to a single slice.

    Levels are added until XY is at or below *min_xy*.  Imaris itself goes
    down to 256 (a 2048 x 2048 stack gets four levels) and renders the
    coarsest level first when a file opens; stopping at 512 made that first
    view eight times larger and the open noticeably slower, and a cap of six
    levels left a 12709 x 9845 volume at 397 x 307 -- Imaris did not open it.
    *max_levels* (total, including level 0) caps the depth only if given.
    """
    z, y, x = shape_zyx
    plan: list[tuple[bool, bool, bool]] = []
    for _ in range((max_levels or 64) - 1):
        if max(x, y) <= min_xy:
            break
        # a sliver axis is never halved to nothing
        red_z, red_y, red_x = z >= 32, y >= 2, x >= 2
        plan.append((red_z, red_y, red_x))
        if red_z:
            z = (z + 1) // 2
        if red_y:
            y = (y + 1) // 2
        if red_x:
            x = (x + 1) // 2
    return plan


# ----------------------------------------------------------------------------
# Writer
# ----------------------------------------------------------------------------

def _histogram_bounds(dtype: np.dtype) -> tuple[float, float]:
    if np.issubdtype(dtype, np.integer):
        info = np.iinfo(dtype)
        return float(info.min), float(info.max)
    return 0.0, 1.0


# ----------------------------------------------------------------------------
# Imaris extras: histograms, colour range, thumbnail, time tables
# ----------------------------------------------------------------------------
#
# Imaris stores a 256- and a 1024-bin histogram per (level, channel) plus a
# MIP thumbnail.  When they are missing it computes them while opening the
# file -- a full read of the level-0 data, which on a 15 GB file is the
# "takes forever to load" that a file straight from Imaris does not show.
# The counts are accumulated here during the write (a bincount per slab,
# negligible against gzip) and the thumbnail is rendered from the coarsest
# pyramid level.

_FLOAT_BINS = 65536
_COUNT_BLOCK = 1 << 24      # values binned per pass; bounds the index temporary

if HAS_NUMBA:
    @numba.njit(parallel=True, cache=True)
    def _count_values(flat, nbins):
        """Counts of each integer value of *flat*, on all cores."""
        parts = 64
        step = (flat.size + parts - 1) // parts
        counts = np.zeros((parts, nbins), np.int64)
        for p in numba.prange(parts):
            for i in range(p * step, min(flat.size, (p + 1) * step)):
                counts[p, flat[i]] += 1
        return counts.sum(axis=0)


class ValueHistogram:
    """Value counts of one image, accumulated block by block.

    ``uint8`` and ``uint16`` get one bin per value.  Every other dtype gets
    ``_FLOAT_BINS`` equal bins over a span that doubles whenever a block
    falls outside it: no value range is assumed (float data is not confined
    to [0, 1]), no pre-pass over the data is needed, and the bins end up at
    most twice as wide as bins fitted to the final data range.  Bin ``i``
    covers ``[lo + i * width, lo + (i + 1) * width)``; non-finite values are
    not counted.

    Parameters
    ----------
    dtype : numpy dtype
        Element type of the blocks that will be added.
    """

    def __init__(self, dtype) -> None:
        self.dtype = np.dtype(dtype)
        self.exact = self.dtype in (np.dtype(np.uint8), np.dtype(np.uint16))
        if self.exact:
            self.counts = np.zeros(1 << (8 * self.dtype.itemsize), np.int64)
            self.lo, self.width = 0.0, 1.0
        else:
            self.counts = np.zeros(_FLOAT_BINS, np.int64)
            self.lo = self.width = None          # fixed by the first block
        self._vmin, self._vmax = np.inf, -np.inf

    def add(self, block: np.ndarray) -> "ValueHistogram":
        """Count the values of *block*; returns ``self`` for chaining."""
        flat = np.asarray(block).ravel()
        if not self.exact and flat.size:
            vmin, vmax = float(flat.min()), float(flat.max())
            if not (np.isfinite(vmin) and np.isfinite(vmax)):
                flat = flat[np.isfinite(flat)]
                if not flat.size:
                    return self
                vmin, vmax = float(flat.min()), float(flat.max())
            self._vmin, self._vmax = min(self._vmin, vmin), max(self._vmax, vmax)
            self._cover(vmin, vmax)
        n = self.counts.size
        if self.exact and HAS_NUMBA and flat.size:
            self.counts += _count_values(np.ascontiguousarray(flat), n)
            return self
        for i in range(0, flat.size, _COUNT_BLOCK):
            part = flat[i:i + _COUNT_BLOCK]
            if not self.exact:
                part = ((part - self.lo) / self.width).astype(np.int64)
                np.clip(part, 0, n - 1, out=part)
            self.counts += np.bincount(part, minlength=n)
        return self

    def _cover(self, vmin: float, vmax: float) -> None:
        """Grow the bin span (by doubling, merging bin pairs) to hold
        ``[vmin, vmax]``."""
        n = self.counts.size
        if self.lo is None:
            self.lo = vmin
            self.width = (vmax - vmin) / n if vmax > vmin else max(abs(vmin), 1.0) / n
            return
        while vmin < self.lo:                    # old span becomes the top half
            merged = self.counts.reshape(-1, 2).sum(axis=1)
            self.counts = np.concatenate([np.zeros_like(merged), merged])
            self.lo -= n * self.width
            self.width *= 2.0
        while vmax > self.lo + n * self.width:   # old span becomes the bottom half
            merged = self.counts.reshape(-1, 2).sum(axis=1)
            self.counts = np.concatenate([merged, np.zeros_like(merged)])
            self.width *= 2.0

    @property
    def total(self) -> int:
        return int(self.counts.sum())

    def value_range(self) -> tuple[float, float] | None:
        """Smallest and largest counted value, or ``None`` when empty."""
        if self.exact:
            nz = np.flatnonzero(self.counts)
            return (float(nz[0]), float(nz[-1])) if nz.size else None
        return (self._vmin, self._vmax) if self._vmax >= self._vmin else None

    def quantile(self, q: float) -> float:
        """Value below which a fraction *q* of the counted values lies.

        Exact for 8/16-bit data; otherwise the centre of the bin holding the
        quantile.  ``q >= 1`` returns the exact maximum, ``q <= 0`` the
        exact minimum.
        """
        rng = self.value_range()
        if rng is None:
            return 0.0
        if q <= 0.0:
            return rng[0]
        if q >= 1.0:
            return rng[1]
        cum = np.cumsum(self.counts)
        i = int(np.searchsorted(cum, q * cum[-1]))
        value = self.lo + (i + (0.0 if self.exact else 0.5)) * self.width
        return float(min(max(value, rng[0]), rng[1]))

    def imaris_levels(self) -> dict:
        """Histograms and display range in Imaris' form.

        Returns
        -------
        dict
            ``hist256`` / ``hist1024`` (uint64) over ``[lo, hi]``: 0 to the
            data maximum for integers (as Imaris writes them), the data
            minimum to maximum for floats; ``color_range``: the 0.1st to
            99.9th percentile, a usable default display range.
        """
        vmin, vmax = self.value_range() or (0.0, 0.0)
        lo, hi = (0.0 if self.exact else vmin), vmax
        left = (self.lo or 0.0) + np.arange(self.counts.size) * (self.width or 0.0)
        out = {"lo": lo, "hi": hi}
        for nbins in (256, 1024):
            if hi > lo:
                # multiply before dividing: integer edges map exactly
                idx = np.floor((left - lo) * nbins / (hi - lo)).astype(np.int64)
                np.clip(idx, 0, nbins - 1, out=idx)
            else:
                idx = np.zeros(self.counts.size, np.int64)
            out[f"hist{nbins}"] = np.bincount(
                idx, weights=self.counts, minlength=nbins).astype(np.uint64)
        c_lo, c_hi = self.quantile(0.001), self.quantile(0.999)
        if c_hi <= c_lo:
            c_hi = max(hi, c_lo + 1.0)
        out["color_range"] = (c_lo, c_hi)
        return out


def _write_level_histogram(grp: h5py.Group, hist: ValueHistogram) -> dict:
    """Write ``Histogram`` / ``Histogram1024`` and their min/max attributes.

    8-bit levels get the 256-bin histogram only: Imaris never writes a
    ``Histogram1024`` for them, and crashes loading a uint8 file that has one.
    """
    h = hist.imaris_levels()
    grp.create_dataset("Histogram", data=h["hist256"])
    attrs = {"HistogramMin": _num_str(h["lo"]), "HistogramMax": _num_str(h["hi"])}
    if hist.dtype != np.uint8:
        grp.create_dataset("Histogram1024", data=h["hist1024"])
        attrs.update(HistogramMin1024=_num_str(h["lo"]),
                     HistogramMax1024=_num_str(h["hi"]))
    _set_str_attrs(grp, attrs)
    return h


def _set_color_range(f: h5py.File, c: int, lo: float, hi: float) -> None:
    # string attributes are fixed-length byte arrays: replace, not modify;
    # full precision, since float data may span far less than 0.001
    grp = f["DataSetInfo"][f"Channel {c}"]
    if "ColorRange" in grp.attrs:
        del grp.attrs["ColorRange"]
    _set_str_attrs(grp, {"ColorRange": f"{_num_str(lo)} {_num_str(hi)}"})


def _write_thumbnail(
    f: h5py.File,
    mips: Sequence[np.ndarray],
    colors: Sequence[tuple[float, float, float]],
    ranges: Sequence[tuple[float, float]],
    size: int = 256,
) -> None:
    """``Thumbnail/Data``: an RGBA *size* x *size* MIP composite stored as
    ``(size, 4 * size)`` uint8, the layout Imaris uses."""
    from scipy.ndimage import zoom

    rgb = np.zeros((size, size, 3), np.float32)
    for mip, color, (lo, hi) in zip(mips, colors, ranges):
        img = np.asarray(mip, np.float32)
        img = np.clip((img - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
        factors = (size / img.shape[0], size / img.shape[1])
        img = zoom(img, factors, order=1)[:size, :size]
        pad = np.zeros((size, size), np.float32)
        pad[: img.shape[0], : img.shape[1]] = img
        rgb += pad[..., None] * np.asarray(color, np.float32)[None, None, :]
    rgba = np.empty((size, size, 4), np.uint8)
    rgba[..., :3] = np.clip(rgb * 255.0, 0, 255).astype(np.uint8)
    rgba[..., 3] = 255
    thumb = f.require_group("Thumbnail")
    thumb.create_dataset("Data", data=rgba.reshape(size, 4 * size))


def _parse_stamp(stamp: str) -> datetime:
    """An Imaris timestamp, with or without fractional seconds."""
    stamp = stamp.strip()
    fmt = "%Y-%m-%d %H:%M:%S.%f" if "." in stamp else "%Y-%m-%d %H:%M:%S"
    return datetime.strptime(stamp, fmt)


def _write_times(f: h5py.File, time_points: Sequence[str]) -> None:
    """``DataSetTimes`` tables as Imaris writes them.

    One ``TimeBegin`` row holds the first stamp; every frame's ``Birth`` is
    its offset from it in nanoseconds and its ``Death`` the next frame's
    Birth (the last frame lasts as long as the one before, a lone frame 1 s).
    Stamps that do not increase (no time recorded) give 1-s frames, as in
    Imaris.  Imaris reads the times from these tables, not from ``TimeInfo``.
    """
    start = _parse_stamp(time_points[0])
    births = [(_parse_stamp(s) - start) // timedelta(microseconds=1) * 1000
              for s in time_points]
    if any(b <= a for a, b in zip(births, births[1:])):
        births = [t * 1_000_000_000 for t in range(len(time_points))]
    last = births[-1] - births[-2] if len(births) > 1 else 1_000_000_000
    deaths = births[1:] + [births[-1] + last]
    t_dtype = np.dtype([("ID", "<i8"), ("Birth", "<i8"), ("Death", "<i8"),
                        ("IDTimeBegin", "<i8")])
    rows = np.array([(t, birth, death, 0)
                     for t, (birth, death) in enumerate(zip(births, deaths))],
                    dtype=t_dtype)
    b_dtype = np.dtype([("ID", "<i8"), ("ObjectTimeBegin", "S256")])
    begin = np.array([(0, start.strftime("%Y-%m-%d %H:%M:%S.%f").encode() + b"000")],
                     dtype=b_dtype)
    grp = f.require_group("DataSetTimes")
    grp.create_dataset("Time", data=rows)
    grp.create_dataset("TimeBegin", data=begin)


def _coarsest_mip(level_vol: np.ndarray) -> np.ndarray:
    return np.asarray(level_vol).max(axis=0)


def _downsampled_shape(
    shape_zyx: tuple[int, int, int],
    flags: tuple[bool, bool, bool],
) -> tuple[int, int, int]:
    """Shape after one :func:`_downsample2` step with the given reduce flags.

    Matches ``_downsample2``'s floor/crop rule (odd axes lose their last
    sample), so a streamed pyramid level lands on exactly the array path's shape.
    """
    return tuple(s // 2 if r else s for s, r in zip(shape_zyx, flags))


CHUNK_SHAPE = (16, 256, 256)        # default (Z, Y, X) chunk: Z-thin blocks


def _level_chunks(lz: int, ly: int, lx: int,
                  shape: Sequence[int] = CHUNK_SHAPE) -> tuple[int, int, int]:
    """HDF5 chunk shape for one resolution level: *shape*, clipped to it."""
    return tuple(min(int(c), n) or 1 for c, n in zip(shape, (lz, ly, lx)))


def _compress_chunk(chunk: np.ndarray, level: int | None, shuffle: bool) -> bytes:
    """gzip one padded chunk exactly as the HDF5 filter pipeline would.

    The shuffle filter is a byte transpose (all first bytes of every element,
    then all second bytes, ...); applied before deflate it is what HDF5 does
    for ``shuffle=True`` datasets, so chunks written this way read back
    through the normal filter pipeline bit-for-bit.  With ``level=None`` the
    dataset has no filter at all: the padded chunk is returned as raw bytes
    (no shuffle either).
    """
    raw = np.ascontiguousarray(chunk)
    if level is None:
        return raw.tobytes()
    if shuffle and raw.itemsize > 1:
        raw = (np.frombuffer(raw.tobytes(), dtype=np.uint8)
               .reshape(-1, raw.itemsize).T)
    return zlib.compress(np.ascontiguousarray(raw).tobytes(), level)


def _check_compression(
    compression_opts: int | None, shuffle: bool
) -> tuple[int | None, bool]:
    """Validate the block writer's compression; ``None`` = no filter, no shuffle."""
    if compression_opts is None:
        return None, False
    if isinstance(compression_opts, bool) or not isinstance(
        compression_opts, (int, np.integer)
    ):
        raise ValueError(f"compression_opts must be None or 0-9; got {compression_opts!r}")
    if not 0 <= int(compression_opts) <= 9:
        raise ValueError(f"compression_opts must be None or 0-9; got {compression_opts}")
    return int(compression_opts), bool(shuffle)


def _padded_chunks(
    vol: np.ndarray, chunk: Sequence[int], skip_empty: bool = False
) -> Iterator[tuple[tuple[int, int, int], np.ndarray]]:
    """``(offset, part)`` for every chunk of the ``(z, y, x)`` array *vol*.

    Edge parts are zero-padded to the full *chunk*, which is exactly how HDF5
    stores them; with *skip_empty*, all-zero parts are left out.
    """
    cz, cy, cx = chunk
    dz, ny, nx = vol.shape
    for oz in range(0, dz, cz):
        for oy in range(0, ny, cy):
            for ox in range(0, nx, cx):
                part = vol[oz : oz + cz, oy : oy + cy, ox : ox + cx]
                if skip_empty and not part.any():
                    continue
                if part.shape != (cz, cy, cx):
                    full = np.zeros((cz, cy, cx), dtype=vol.dtype)
                    full[: part.shape[0], : part.shape[1], : part.shape[2]] = part
                    part = full
                yield (oz, oy, ox), part


def _write_slab_parallel(
    dset: "h5py.Dataset",
    slab: np.ndarray,
    z0: int,
    pool: ThreadPoolExecutor,
    level: int | None,
    shuffle: bool,
    skip_empty: bool = False,
) -> None:
    """Write one Z-aligned slab with chunk compression fanned out to *pool*.

    h5py's own gzip path compresses on one core inside the HDF5 library
    (measured 72 MB/s against 1.4 GB/s uncompressed on this machine, so
    compression IS the write time).  zlib releases the GIL, so compressing
    every chunk of a slab concurrently and handing the results to
    ``write_direct_chunk`` keeps the file format identical while using the
    whole CPU.  Chunk writes stay in the main thread -- h5py is not
    thread-safe -- but they are cheap once the bytes are compressed.

    *z0* must be chunk-aligned in Z (slabs are); edge chunks are zero-padded
    to full chunk size, which is exactly how HDF5 stores them.  With
    *skip_empty*, all-zero chunks are not written at all: they read back as
    the dataset's fill value 0.
    """
    jobs = [
        ((z0 + oz, oy, ox), pool.submit(_compress_chunk, part, level, shuffle))
        for (oz, oy, ox), part in _padded_chunks(slab, dset.chunks, skip_empty)
    ]
    for offset, fut in jobs:
        data = fut.result()
        # write_direct_chunk does not take h5py's global lock, so a
        # read_slab callback reading another file on the prefetch worker
        # would re-enter the (non-threadsafe) HDF5 library concurrently --
        # intermittent "ring type mismatch" / "no VOL object wrap context"
        # errors.  Holding the lock here serialises the two.
        with phil:
            dset.id.write_direct_chunk(offset, data)


def _resolve_geometry(
    geometry: "ImsGeometry | None",
    voxel_um: Sequence[float] | None,
    C: int,
    Z: int,
    Y: int,
    X: int,
    channel_names: Sequence[str] | None,
    channel_colors: Sequence[tuple[float, float, float]] | None,
) -> tuple["ImsGeometry", list[str], list[tuple[float, float, float]]]:
    """Resolve geometry and per-channel names/colours to the ``(Z, Y, X)`` grid."""
    if geometry is None:
        if voxel_um is None:
            raise ValueError("provide either `geometry` or `voxel_um`")
        geometry = ImsGeometry(shape_zyx=(Z, Y, X), voxel_um=list(voxel_um))
    if tuple(geometry.shape_zyx) != (Z, Y, X):
        # Geometry describes a different grid (e.g. copied from the source but
        # the volume was cropped); rebuild extents from the source voxel size.
        geometry = ImsGeometry(
            shape_zyx=(Z, Y, X),
            voxel_um=geometry.voxel_um,
            ext_min=geometry.ext_min,
            unit=geometry.unit,
            channel_names=geometry.channel_names,
            channel_colors=geometry.channel_colors,
        )

    names = list(channel_names) if channel_names is not None \
        else (geometry.channel_names or [])
    while len(names) < C:
        names.append(f"Channel {len(names)}")
    colors = list(channel_colors) if channel_colors is not None \
        else (geometry.channel_colors or [])
    while len(colors) < C:
        colors.append(_DEFAULT_COLORS[len(colors) % len(_DEFAULT_COLORS)])
    return geometry, names, colors


def _default_time_points(n: int) -> list[str]:
    """Generate *n* Imaris timestamp strings spaced one second apart."""
    stamps = []
    for t in range(n):
        h, rem = divmod(t, 3600)
        m, s = divmod(rem, 60)
        stamps.append(f"2001-01-01 {h:02d}:{m:02d}:{s:02d}.000")
    return stamps


def _write_dataset_info(
    f: h5py.File,
    geometry: "ImsGeometry",
    C: int,
    names: Sequence[str],
    colors: Sequence[tuple[float, float, float]],
    Z: int,
    Y: int,
    X: int,
    hist_lo: float,
    hist_hi: float,
    n_timepoints: int = 1,
    time_points: Sequence[str] | None = None,
    descriptions: Sequence[str] | None = None,
) -> None:
    """Write the Imaris root attributes and the ``DataSetInfo`` group tree."""
    f.attrs.create("DataSetDirectoryName", _str_attr("DataSet"))
    f.attrs.create("DataSetInfoDirectoryName", _str_attr("DataSetInfo"))
    f.attrs.create("ImarisDataSet", _str_attr("ImarisDataSet"))
    f.attrs.create("ImarisVersion", _str_attr("5.5.0"))
    f.attrs.create("ThumbnailDirectoryName", _str_attr("Thumbnail"))
    f.attrs.create("NumberOfDataSets", np.array([1], dtype=np.uint32))

    info = f.create_group("DataSetInfo")
    image = info.create_group("Image")
    _set_str_attrs(image, {
        "X": X, "Y": Y, "Z": Z,
        "Unit": geometry.unit,
        "ExtMin0": _num_str(geometry.ext_min[0]),
        "ExtMin1": _num_str(geometry.ext_min[1]),
        "ExtMin2": _num_str(geometry.ext_min[2]),
        "ExtMax0": _num_str(geometry.ext_max[0]),
        "ExtMax1": _num_str(geometry.ext_max[1]),
        "ExtMax2": _num_str(geometry.ext_max[2]),
        "Name": "MORPHISTO",
        "Description": "converted by MORPHISTO ims_writer",
        "RecordingDate": "2001-01-01 00:00:00.000",
        "Unit ": geometry.unit,
    })

    for c in range(C):
        ch_info = info.create_group(f"Channel {c}")
        r, g, b = colors[c]
        _set_str_attrs(ch_info, {
            "Name": names[c],
            "Description": (descriptions[c] if descriptions and c < len(descriptions)
                            else "(description not specified)"),
            "Color": f"{r:.3f} {g:.3f} {b:.3f}",
            "ColorMode": "BaseColor",
            "ColorOpacity": "1.000",
            "ColorRange": f"{hist_lo:.3f} {hist_hi:.3f}",
            "GammaCorrection": "1.000",
        })

    _set_str_attrs(info.create_group("ImarisDataSet"), {
        "Creator": "MORPHISTO ims_writer", "NumberOfImages": 1,
    })
    _set_str_attrs(info.create_group("Imaris"), {
        "ThumbnailMode": "thumbnailMIP", "ThumbnailSize": 256,
    })

    tinfo = info.create_group("TimeInfo")
    if time_points is None:
        time_points = _default_time_points(n_timepoints)
    if len(time_points) != n_timepoints:
        raise ValueError(
            f"time_points has {len(time_points)} entries, "
            f"expected {n_timepoints}"
        )
    time_attrs = {
        "DatasetTimePoints": n_timepoints,
        "FileTimePoints": n_timepoints,
    }
    for t, stamp in enumerate(time_points):
        time_attrs[f"TimePoint{t + 1}"] = stamp
    _set_str_attrs(tinfo, time_attrs)
    _write_times(f, list(time_points))


def _write_level_attrs(
    grp: h5py.Group, lz: int, ly: int, lx: int, hist_lo: float, hist_hi: float,
) -> None:
    """Write the per-level ``ImageSize*`` / ``Histogram*`` attributes."""
    _set_str_attrs(grp, {
        "ImageSizeX": lx,
        "ImageSizeY": ly,
        "ImageSizeZ": lz,
        "HistogramMin": _num_str(hist_lo),
        "HistogramMax": _num_str(hist_hi),
    })


def complete_pyramid(path: str | Path) -> int:
    """Add the coarse resolution levels an ``.ims`` lacks, in place.

    Files written while the pyramid was capped at six levels stop above 256
    XY when level 0 is wider than 8192 px, and Imaris does not open them in
    reasonable time.  Each missing level is down-sampled from the one above
    it as the writer makes it -- same chunks and compression, histogram and
    attributes -- for every time point and channel.

    Parameters
    ----------
    path : str or Path
        The ``.ims`` file (opened for writing; close it in Imaris first).

    Returns
    -------
    int
        Number of levels added (0 when the pyramid is complete).
    """
    def size(grp):
        return tuple(int(float(_decode_attr(grp.attrs[f"ImageSize{a}"]))) for a in "ZYX")

    with h5py.File(str(path), "r+") as f:
        ds = f["DataSet"]
        n_levels = 0
        while f"ResolutionLevel {n_levels}" in ds:
            n_levels += 1
        plan = _pyramid_levels(size(ds["ResolutionLevel 0/TimePoint 0/Channel 0"]))
        for lvl in range(n_levels, 1 + len(plan)):
            axes = [ax for ax, red in zip((0, 1, 2), plan[lvl - 1]) if red]
            above = ds[f"ResolutionLevel {lvl - 1}"]
            for tp in above:
                for ch in above[tp]:
                    prev = above[f"{tp}/{ch}"]
                    data = prev["Data"]
                    lz, ly, lx = size(prev)
                    vol = _downsample2(data[:lz, :ly, :lx], axes)
                    nz, ny, nx = vol.shape
                    kw = (dict(compression=data.compression,
                               compression_opts=data.compression_opts,
                               shuffle=data.shuffle) if data.compression else {})
                    grp = ds.require_group(f"ResolutionLevel {lvl}/{tp}/{ch}")
                    grp.create_dataset("Data", data=vol,
                                       chunks=_level_chunks(nz, ny, nx, data.chunks), **kw)
                    _write_level_attrs(grp, nz, ny, nx, *_histogram_bounds(vol.dtype))
                    _write_level_histogram(grp, ValueHistogram(vol.dtype).add(vol))
        return max(0, 1 + len(plan) - n_levels)


def write_ims(
    path: str | Path,
    volume: np.ndarray,
    geometry: ImsGeometry | None = None,
    *,
    voxel_um: Sequence[float] | None = None,
    channel_names: Sequence[str] | None = None,
    channel_colors: Sequence[tuple[float, float, float]] | None = None,
    build_pyramid: bool = True,
    compression: str | None = "gzip",
    compression_opts: int = 2,
    shuffle: bool = False,
    progress: Callable[[int, int], None] | None = None,
) -> Path:
    """Write a NumPy volume to an Imaris 5.5 ``.ims`` file.

    Parameters
    ----------
    path : str or Path
        Output ``.ims`` path.
    volume : np.ndarray
        ``(Z, Y, X)`` single-channel or ``(C, Z, Y, X)`` multi-channel data.
        ``uint8``, ``uint16`` and ``float32`` are supported.
    geometry : ImsGeometry, optional
        Physical geometry (extents, voxel size, channel metadata).  Typically
        obtained from :func:`read_geometry` on the source file to guarantee an
        identical bounding box.  If ``None``, geometry is built from
        *voxel_um* with a zero origin.
    voxel_um : sequence of float, optional
        ``[dz, dy, dx]`` in micrometres; used only when *geometry* is ``None``.
    channel_names, channel_colors : sequence, optional
        Override the per-channel names/colours from *geometry*.
    build_pyramid : bool
        Generate lower-resolution pyramid levels for fast Imaris browsing.
    compression : str or None
        HDF5 compression filter for the Data arrays (``"gzip"`` or ``None``).
    compression_opts : int
        gzip level (Imaris uses 2).
    shuffle : bool
        Apply the HDF5 byte-shuffle filter before compression.  Typically
        shrinks uint16 microscopy data by a further 15-20 percent at no
        quality cost; the filter is part of core HDF5 and files remain
        readable by Imaris and every HDF5 client.
    progress : callable, optional
        Called ``progress(done, total)`` after each ``(channel, level)`` Data
        array is written, where ``total = C * n_levels``.  Lets callers show a
        live indicator during the gzip pyramid write (the slow phase).

    Returns
    -------
    Path
        The written file path.
    """
    path = Path(path)
    vol = np.asarray(volume)
    if vol.ndim == 3:
        vol = vol[np.newaxis]  # (1, Z, Y, X)
    elif vol.ndim != 4:
        raise ValueError(f"volume must be (Z,Y,X) or (C,Z,Y,X); got {vol.shape}")

    C, Z, Y, X = vol.shape
    if vol.dtype not in (np.uint8, np.uint16, np.float32):
        raise ValueError(
            f"unsupported dtype {vol.dtype}; use uint8, uint16 or float32"
        )

    geometry, names, colors = _resolve_geometry(
        geometry, voxel_um, C, Z, Y, X, channel_names, channel_colors)
    hist_lo, hist_hi = _histogram_bounds(vol.dtype)

    plan = _pyramid_levels((Z, Y, X)) if build_pyramid else []
    n_levels = 1 + len(plan)
    ckw = dict(compression=compression, compression_opts=compression_opts,
               shuffle=shuffle) if compression else {}

    path.parent.mkdir(parents=True, exist_ok=True)

    with h5py.File(str(path), "w") as f:
        _write_dataset_info(f, geometry, C, names, colors, Z, Y, X,
                            hist_lo, hist_hi)

        dataset = f.create_group("DataSet")
        done = 0
        total = C * n_levels
        mips, ranges = [], []
        for c in range(C):
            level_vol = vol[c]
            for lvl in range(n_levels):
                if lvl > 0:
                    axes = [ax for ax, red in zip((0, 1, 2), plan[lvl - 1])
                            if red]
                    level_vol = _downsample2(level_vol, axes)
                lz, ly, lx = level_vol.shape
                grp = dataset.require_group(
                    f"ResolutionLevel {lvl}/TimePoint 0/Channel {c}"
                )
                grp.create_dataset(
                    "Data", data=level_vol,
                    chunks=_level_chunks(lz, ly, lx), **ckw,
                )
                _write_level_attrs(grp, lz, ly, lx, hist_lo, hist_hi)
                h = _write_level_histogram(
                    grp, ValueHistogram(vol.dtype).add(level_vol))
                if lvl == 0:
                    ranges.append(h["color_range"])
                    _set_color_range(f, c, *h["color_range"])
                done += 1
                if progress is not None:
                    progress(done, total)
            mips.append(_coarsest_mip(level_vol))
        _write_thumbnail(f, mips, colors, ranges)

    return path


def _as_czyx(volume: np.ndarray) -> np.ndarray:
    """Coerce a ``(Z, Y, X)`` or ``(C, Z, Y, X)`` array to ``(C, Z, Y, X)``."""
    vol = np.asarray(volume)
    if vol.ndim == 3:
        vol = vol[np.newaxis]
    elif vol.ndim != 4:
        raise ValueError(
            f"volume must be (Z,Y,X) or (C,Z,Y,X); got {vol.shape}")
    if vol.dtype not in (np.uint8, np.uint16, np.float32):
        raise ValueError(
            f"unsupported dtype {vol.dtype}; use uint8, uint16 or float32")
    return vol


def write_ims_timeseries(
    path: str | Path,
    volumes,
    geometry: ImsGeometry | None = None,
    *,
    n_timepoints: int | None = None,
    voxel_um: Sequence[float] | None = None,
    channel_names: Sequence[str] | None = None,
    channel_colors: Sequence[tuple[float, float, float]] | None = None,
    time_points: Sequence[str] | None = None,
    build_pyramid: bool = True,
    compression: str | None = "gzip",
    compression_opts: int = 2,
    shuffle: bool = False,
    progress: Callable[[int, int], None] | None = None,
) -> Path:
    """Write a time series of volumes to one multi-timepoint ``.ims`` file.

    Volumes are consumed one timepoint at a time, so a generator can be
    passed to keep only a single timepoint in memory.

    Parameters
    ----------
    path : str or Path
        Output ``.ims`` path.
    volumes : sequence or iterable of np.ndarray
        One ``(Z, Y, X)`` or ``(C, Z, Y, X)`` array per timepoint.  All
        timepoints must share shape and dtype (``uint8``, ``uint16`` or
        ``float32``).
    geometry : ImsGeometry, optional
        Physical geometry; built from *voxel_um* when ``None``.
    n_timepoints : int, optional
        Required when *volumes* is a generator (has no ``len``).
    voxel_um : sequence of float, optional
        ``[dz, dy, dx]`` in micrometres; used only when *geometry* is None.
    channel_names, channel_colors : sequence, optional
        Override per-channel metadata from *geometry*.
    time_points : sequence of str, optional
        Imaris timestamp per timepoint (``"YYYY-MM-DD hh:mm:ss.mmm"``).
        Defaults to one-second spacing.
    build_pyramid, compression, compression_opts, shuffle
        As in :func:`write_ims`.
    progress : callable, optional
        Called ``progress(done, total)`` per written ``(t, channel, level)``
        Data array, ``total = T * C * n_levels``.

    Returns
    -------
    Path
        The written file path.
    """
    path = Path(path)
    if n_timepoints is None:
        try:
            n_timepoints = len(volumes)
        except TypeError:
            raise ValueError(
                "n_timepoints is required when volumes is a generator")
    T = int(n_timepoints)
    if T < 1:
        raise ValueError("need at least one timepoint")

    it = iter(volumes)
    first = _as_czyx(next(it))
    C, Z, Y, X = first.shape

    geometry, names, colors = _resolve_geometry(
        geometry, voxel_um, C, Z, Y, X, channel_names, channel_colors)
    hist_lo, hist_hi = _histogram_bounds(first.dtype)

    plan = _pyramid_levels((Z, Y, X)) if build_pyramid else []
    n_levels = 1 + len(plan)
    ckw = dict(compression=compression, compression_opts=compression_opts,
               shuffle=shuffle) if compression else {}

    path.parent.mkdir(parents=True, exist_ok=True)

    with h5py.File(str(path), "w") as f:
        _write_dataset_info(f, geometry, C, names, colors, Z, Y, X,
                            hist_lo, hist_hi,
                            n_timepoints=T, time_points=time_points)

        dataset = f.create_group("DataSet")
        done = 0
        total = T * C * n_levels
        vol = first
        mips, ranges = [], []
        for t in range(T):
            if t > 0:
                try:
                    vol = _as_czyx(next(it))
                except StopIteration:
                    raise ValueError(
                        f"volumes yielded {t} timepoints, expected {T}")
                if vol.shape != (C, Z, Y, X):
                    raise ValueError(
                        f"timepoint {t} shape {vol.shape} != {(C, Z, Y, X)}")
                if vol.dtype != first.dtype:
                    raise ValueError(
                        f"timepoint {t} dtype {vol.dtype} != {first.dtype}")
            for c in range(C):
                level_vol = vol[c]
                for lvl in range(n_levels):
                    if lvl > 0:
                        axes = [ax for ax, red in zip((0, 1, 2),
                                                      plan[lvl - 1]) if red]
                        level_vol = _downsample2(level_vol, axes)
                    lz, ly, lx = level_vol.shape
                    grp = dataset.require_group(
                        f"ResolutionLevel {lvl}/TimePoint {t}/Channel {c}"
                    )
                    grp.create_dataset(
                        "Data", data=level_vol,
                        chunks=_level_chunks(lz, ly, lx), **ckw,
                    )
                    _write_level_attrs(grp, lz, ly, lx, hist_lo, hist_hi)
                    h = _write_level_histogram(
                        grp, ValueHistogram(first.dtype).add(level_vol))
                    if t == 0 and lvl == 0:
                        ranges.append(h["color_range"])
                        _set_color_range(f, c, *h["color_range"])
                    done += 1
                    if progress is not None:
                        progress(done, total)
                if t == 0:
                    mips.append(_coarsest_mip(level_vol))
        _write_thumbnail(f, mips, colors, ranges)

    return path


def write_ims_streamed(
    path: str | Path,
    shape_czyx: tuple[int, int, int, int],
    dtype: np.dtype | type,
    read_slab: Callable[[int, int, int], np.ndarray],
    geometry: ImsGeometry | None = None,
    *,
    voxel_um: Sequence[float] | None = None,
    channel_names: Sequence[str] | None = None,
    channel_colors: Sequence[tuple[float, float, float]] | None = None,
    channel_descriptions: Sequence[str] | None = None,
    build_pyramid: bool = True,
    compression: str | None = "gzip",
    compression_opts: int = 2,
    shuffle: bool = False,
    slab_z: int = 16,
    progress: Callable[[int, int], None] | None = None,
    n_threads: int | None = None,
    chunk_shape: Sequence[int] = CHUNK_SHAPE,
) -> Path:
    """Write an Imaris ``.ims`` file without holding the full volume in RAM.

    The full-resolution volume is supplied lazily through *read_slab* and
    written level 0 one Z-slab at a time.  The first pyramid level is
    accumulated on the fly from those same slabs (it is a fraction of level 0
    and fits in memory); coarser levels are down-sampled from it in RAM.  Peak
    memory is therefore one slab plus one level-1 array, not the whole stack --
    the streamed counterpart of :func:`write_ims`, producing an identical file.

    Parameters
    ----------
    path : str or Path
        Output ``.ims`` path.
    shape_czyx : tuple of int
        Full-resolution ``(C, Z, Y, X)`` shape.
    dtype : numpy dtype
        Output element type (``uint8``, ``uint16`` or ``float32``); *read_slab*
        must return this dtype.
    read_slab : callable
        ``read_slab(c, z0, z1) -> ndarray`` returning channel *c*'s slab
        ``[z0:z1]`` as ``(z1 - z0, Y, X)`` in *dtype*.  Any source read and
        intensity conversion happen inside this callback.
    geometry, voxel_um, channel_names, channel_colors, build_pyramid,
    compression, compression_opts, shuffle :
        As in :func:`write_ims`.
    channel_descriptions : sequence of str, optional
        Per-channel ``Description`` text shown in Imaris' image properties
        (e.g. how intensities were scaled during a conversion).
    slab_z : int
        Z-slices read per step.  Must be even so Z pooling pairs never straddle
        a slab boundary; a non-even value is rounded up.  With parallel gzip
        it is further rounded up to a multiple of the level-0 chunk height
        (16), since chunks are written directly.
    progress : callable, optional
        ``progress(done, total)`` after each slab and each coarse level, where
        ``total = C * (n_slabs + n_coarse_levels)``.
    n_threads : int, optional
        Workers for parallel gzip chunk compression (``None`` = ``min(32,
        cpu_count)``); the next slab is also produced on a worker while the
        current one compresses.  Only the gzip path parallelises.
    chunk_shape : sequence of int
        HDF5 chunk ``(Z, Y, X)`` of every level (clipped to small levels).

    Returns
    -------
    Path
        The written file path.
    """
    path = Path(path)
    C, Z, Y, X = (int(v) for v in shape_czyx)
    dtype = np.dtype(dtype)
    if dtype not in (np.dtype(np.uint8), np.dtype(np.uint16),
                     np.dtype(np.float32)):
        raise ValueError(
            f"unsupported dtype {dtype}; use uint8, uint16 or float32"
        )
    if slab_z % 2:
        slab_z += 1  # even slabs keep Z-pooling pairs within a single slab

    if n_threads is None:
        n_threads = min(32, os.cpu_count() or 1)
    parallel_gzip = compression == "gzip" and n_threads > 1
    if parallel_gzip:
        # direct chunk writes need every slab to start on a chunk boundary
        cz0 = _level_chunks(Z, Y, X, chunk_shape)[0]
        slab_z = -(-slab_z // cz0) * cz0

    geometry, names, colors = _resolve_geometry(
        geometry, voxel_um, C, Z, Y, X, channel_names, channel_colors)
    hist_lo, hist_hi = _histogram_bounds(dtype)

    plan = _pyramid_levels((Z, Y, X)) if build_pyramid else []
    n_levels = 1 + len(plan)
    ckw = dict(compression=compression, compression_opts=compression_opts,
               shuffle=shuffle) if compression else {}

    n_slabs = (Z + slab_z - 1) // slab_z
    done = 0
    total = C * (n_slabs + (n_levels - 1))

    path.parent.mkdir(parents=True, exist_ok=True)

    with h5py.File(str(path), "w") as f:
        _write_dataset_info(f, geometry, C, names, colors, Z, Y, X,
                            hist_lo, hist_hi, descriptions=channel_descriptions)
        dataset = f.create_group("DataSet")

        pool = (ThreadPoolExecutor(max_workers=n_threads)
                if parallel_gzip else None)
        prefetch = ThreadPoolExecutor(max_workers=1)
        # slab schedule across channels, so the next read/resample overlaps
        # with the current slab's compression
        slab_plan = [(c, z0, min(z0 + slab_z, Z))
                     for c in range(C) for z0 in range(0, Z, slab_z)]
        pending = (prefetch.submit(read_slab, *slab_plan[0][0:3])
                   if slab_plan else None)
        plan_idx = 0
        mips, ranges = [], []
        try:
            for c in range(C):
                # --- level 0: created empty, filled slab by slab ------------
                grp0 = dataset.require_group(
                    f"ResolutionLevel 0/TimePoint 0/Channel {c}")
                dset0 = grp0.create_dataset(
                    "Data", shape=(Z, Y, X), dtype=dtype,
                    chunks=_level_chunks(Z, Y, X, chunk_shape), **ckw)
                _write_level_attrs(grp0, Z, Y, X, hist_lo, hist_hi)
                hist0 = ValueHistogram(dtype)

                # Prepare the on-the-fly level-1 accumulator.
                if plan:
                    red1 = plan[0]
                    axes1 = [ax for ax, red in zip((0, 1, 2), red1) if red]
                    level1 = np.empty(_downsampled_shape((Z, Y, X), red1),
                                      dtype=dtype)
                    z_even = (Z // 2) * 2  # odd last slice dropped by pooling

                for z0 in range(0, Z, slab_z):
                    z1 = min(z0 + slab_z, Z)
                    slab = np.asarray(pending.result())  # (dz, Y, X)
                    plan_idx += 1
                    if plan_idx < len(slab_plan):
                        pending = prefetch.submit(read_slab,
                                                  *slab_plan[plan_idx][0:3])
                    if parallel_gzip:
                        _write_slab_parallel(dset0, slab, z0, pool,
                                             compression_opts, shuffle)
                    else:
                        dset0[z0:z1] = slab
                    hist0.add(slab)

                    if plan:
                        if red1[0]:
                            # Pool only within the even-cropped Z extent.
                            src = slab[: max(0, z_even - z0)]
                            if src.shape[0] >= 2:
                                ds = _downsample2(src, axes1)
                                oz0 = z0 // 2
                                level1[oz0:oz0 + ds.shape[0]] = ds
                        else:
                            level1[z0:z1] = _downsample2(slab, axes1)

                    done += 1
                    if progress is not None:
                        progress(done, total)

                if Z > 0:
                    h = _write_level_histogram(grp0, hist0)
                    ranges.append(h["color_range"])
                    _set_color_range(f, c, *h["color_range"])

                # --- coarser levels: down-sampled from level 1 in RAM -------
                level_vol = level1 if plan else None
                for lvl in range(1, n_levels):
                    if lvl > 1:
                        axes = [ax for ax, red in zip((0, 1, 2),
                                                      plan[lvl - 1]) if red]
                        level_vol = _downsample2(level_vol, axes)
                    lz, ly, lx = level_vol.shape
                    grp = dataset.require_group(
                        f"ResolutionLevel {lvl}/TimePoint 0/Channel {c}")
                    lchunks = _level_chunks(lz, ly, lx, chunk_shape)
                    if parallel_gzip:
                        dl = grp.create_dataset(
                            "Data", shape=(lz, ly, lx), dtype=dtype,
                            chunks=lchunks, **ckw)
                        for lz0 in range(0, lz, lchunks[0]):
                            _write_slab_parallel(
                                dl, level_vol[lz0:lz0 + lchunks[0]], lz0,
                                pool, compression_opts, shuffle)
                    else:
                        grp.create_dataset(
                            "Data", data=level_vol, chunks=lchunks, **ckw)
                    _write_level_attrs(grp, lz, ly, lx, hist_lo, hist_hi)
                    _write_level_histogram(grp, ValueHistogram(dtype).add(level_vol))
                    done += 1
                    if progress is not None:
                        progress(done, total)
                if level_vol is not None:
                    mips.append(_coarsest_mip(level_vol))
                elif Z > 0:
                    mips.append(dset0[:, :, :].max(axis=0))
            if len(mips) == C and len(ranges) == C:
                _write_thumbnail(f, mips, colors, ranges)
        finally:
            prefetch.shutdown(wait=False)
            if pool is not None:
                pool.shutdown(wait=False)

    return path


# ----------------------------------------------------------------------------
# Block writer: blocks prepared elsewhere, the pyramid built by a cascade
# ----------------------------------------------------------------------------
#
# write_ims_blocks takes level-0 blocks that were compressed, pooled to level
# 1 and counted elsewhere (make_block_result, typically in worker processes)
# and builds the coarser levels while the blocks arrive.  Each level holds
# only the planes it cannot write yet, so the pyramid of a volume far larger
# than RAM costs about one block row of level 1 per channel, where
# write_ims_streamed holds the whole of level 1.

_CASCADE_BAND_BYTES = 1 << 25  # _downsample2 bands: bounds its float32 temporaries


def _as_index(values: Sequence[int]) -> tuple[int, ...]:
    return tuple(int(v) for v in values)


def _check_block_dtype(dtype: np.dtype | type) -> None:
    # one histogram bin per value: the block counts add up exactly
    if np.dtype(dtype) not in (np.dtype(np.uint8), np.dtype(np.uint16)):
        raise ValueError(
            f"unsupported dtype {np.dtype(dtype)}; blocks are uint8 or uint16"
        )


@dataclass
class BlockResult:
    """One level-0 block, prepared for :func:`write_ims_blocks`.

    Made by :func:`make_block_result` (every field is picklable, so in a
    worker process) or by :meth:`empty` for a block that holds only zeros.

    Attributes
    ----------
    lo, hi : tuple of int
        Level-0 ``(z, y, x)`` corners of the block, *hi* exclusive.
    chunks : list of dict
        Per channel, the block's compressed level-0 chunks keyed by their
        level-0 offset; all-zero chunks are absent.
    level1 : list of np.ndarray or None
        Per channel, the block pooled to level 1; ``None`` without a pyramid
        or for an empty block.
    counts : list of np.ndarray or None
        Per channel, the number of voxels of every value; ``None`` for an
        empty block, whose voxels the writer counts as zeros.
    """

    lo: tuple[int, int, int]
    hi: tuple[int, int, int]
    chunks: list[dict[tuple[int, int, int], bytes]]
    level1: list[np.ndarray] | None
    counts: list[np.ndarray] | None

    @classmethod
    def empty(
        cls, lo: Sequence[int], hi: Sequence[int], n_channels: int
    ) -> "BlockResult":
        """An all-zero block: no chunks, no level-1 part, no counts."""
        chunks = [{} for _ in range(int(n_channels))]
        return cls(_as_index(lo), _as_index(hi), chunks, None, None)


def block_grid(
    shape_zyx: Sequence[int], block_shape: Sequence[int]
) -> list[tuple[tuple[int, int, int], tuple[int, int, int]]]:
    """``(lo, hi)`` level-0 corners of the blocks tiling *shape_zyx*.

    Row-major with z rows outermost; the last block along each axis is
    clipped to the shape (*hi* exclusive).
    """
    Z, Y, X = _as_index(shape_zyx)
    bz, by, bx = _as_index(block_shape)
    return [
        ((z, y, x), (min(z + bz, Z), min(y + by, Y), min(x + bx, X)))
        for z in range(0, Z, bz)
        for y in range(0, Y, by)
        for x in range(0, X, bx)
    ]


def check_block_shape(
    block_shape: Sequence[int], chunk_shape: Sequence[int] = CHUNK_SHAPE
) -> None:
    """Refuse a block shape :func:`write_ims_blocks` cannot assemble exactly.

    Every axis must be a multiple of the chunk axis (blocks hold whole
    chunks) and even (2x pooling pairs never straddle two blocks).

    Raises
    ------
    ValueError
        Naming the block and chunk shapes.
    """
    block, chunk = _as_index(block_shape), _as_index(chunk_shape)
    if any(b <= 0 or b % c for b, c in zip(block, chunk)):
        raise ValueError(
            f"block shape {block} is not a multiple of the chunk shape {chunk}"
        )
    if any(b % 2 for b in block):
        raise ValueError(
            f"block shape {block} must be even on every axis "
            "(2x pooling pairs may not straddle blocks)"
        )


def _pool_part(vol: np.ndarray, flags: tuple[bool, bool, bool]) -> np.ndarray:
    """Pool an even-aligned piece of a level exactly as the whole level pools.

    Odd extents along the reduced axes are cropped first, so a 1-wide last
    piece pools to nothing, as the level's odd last sample does (left to
    itself, ``_downsample2`` keeps an axis shorter than 2 unpooled).
    """
    even = tuple(
        slice(0, n - n % 2) if red else slice(None) for n, red in zip(vol.shape, flags)
    )
    axes = [ax for ax, red in enumerate(flags) if red]
    return _downsample2(vol[even], axes, band_bytes=_CASCADE_BAND_BYTES)


def make_block_result(
    core: np.ndarray,
    lo: Sequence[int],
    shape_zyx: Sequence[int],
    chunk_shape: Sequence[int] = CHUNK_SHAPE,
    compression_opts: int | None = 2,
    shuffle: bool = True,
) -> BlockResult:
    """Prepare one level-0 block for :func:`write_ims_blocks`.

    Parameters
    ----------
    core : np.ndarray
        ``(C, z, y, x)`` uint8 or uint16 block of the level-0 volume.
    lo : sequence of int
        Level-0 ``(z, y, x)`` index of the block's first voxel (a corner of
        :func:`block_grid`).
    shape_zyx : sequence of int
        Level-0 shape of the whole volume; fixes the chunks and the pyramid.
    chunk_shape, compression_opts, shuffle :
        As given to :func:`write_ims_blocks`; ``compression_opts=None``
        stores the chunks raw.

    Returns
    -------
    BlockResult
        The block's level-0 chunks compressed as HDF5 would (edge chunks
        zero-padded, all-zero chunks dropped, keyed by level-0 offset), the
        block pooled to level 1 as the whole level is pooled (``None``
        without a pyramid) and its value counts, per channel.
    """
    compression_opts, shuffle = _check_compression(compression_opts, shuffle)
    core = np.asarray(core)
    _check_block_dtype(core.dtype)
    if core.ndim != 4:
        raise ValueError(f"core must be (C, z, y, x); got shape {core.shape}")
    shape, lo = _as_index(shape_zyx), _as_index(lo)
    hi = tuple(a + n for a, n in zip(lo, core.shape[1:]))
    chunk = _level_chunks(*shape, chunk_shape)
    if any(a % c for a, c in zip(lo, chunk)):
        raise ValueError(f"block lo {lo} is not aligned to the chunks {chunk}")

    chunks: list[dict[tuple[int, int, int], bytes]] = []
    for vol in core:
        chunks.append({})
        for (oz, oy, ox), part in _padded_chunks(vol, chunk, skip_empty=True):
            offset = (lo[0] + oz, lo[1] + oy, lo[2] + ox)
            chunks[-1][offset] = _compress_chunk(part, compression_opts, shuffle)
    plan = _pyramid_levels(shape)
    level1 = [_pool_part(vol, plan[0]) for vol in core] if plan else None
    counts = [ValueHistogram(core.dtype).add(vol).counts for vol in core]
    return BlockResult(lo, hi, chunks, level1, counts)


class _BlockRows:
    """Level-1 parts of the blocks, assembled per block row.

    A row (the blocks sharing ``lo[0]``) is handed to *on_row* once all its
    blocks are in and every earlier row was handed on, as one ``(z, Y, X)``
    level-1 array per channel.
    """

    def __init__(
        self,
        grid: Sequence[tuple[tuple[int, int, int], tuple[int, int, int]]],
        flags: tuple[bool, bool, bool],
        shape_zyx: tuple[int, int, int],
        n_channels: int,
        dtype: np.dtype,
        on_row: Callable[[list[np.ndarray]], None],
    ) -> None:
        self.flags, self.yx = flags, tuple(shape_zyx[1:])
        self.n_channels, self.dtype, self.on_row = n_channels, dtype, on_row
        self.rows = sorted({lo[0] for lo, _ in grid})
        self.per_row = len(grid) // max(1, len(self.rows))
        self.arrived = dict.fromkeys(self.rows, 0)
        self.parts: dict[int, list[np.ndarray]] = {}
        self.next = 0

    def add(
        self,
        lo: tuple[int, int, int],
        hi: tuple[int, int, int],
        level1: list[np.ndarray] | None,
    ) -> None:
        """Place one block's level-1 part (``None``: zeros).

        Passes on the rows that are now complete and next in z order.
        """
        z0 = lo[0]
        if z0 not in self.parts:
            row = _downsampled_shape((hi[0] - z0,) + self.yx, self.flags)
            self.parts[z0] = [
                np.zeros(row, self.dtype) for _ in range(self.n_channels)
            ]
        if level1 is not None:
            size = tuple(b - a for a, b in zip(lo, hi))
            expected = _downsampled_shape(size, self.flags)
            oy, ox = (lo[a] // 2 if self.flags[a] else lo[a] for a in (1, 2))
            for buf, part in zip(self.parts[z0], level1):
                if part.shape != expected:
                    raise ValueError(
                        f"block {lo}: level-1 part of shape {part.shape}, "
                        f"expected {expected}"
                    )
                buf[:, oy : oy + expected[1], ox : ox + expected[2]] = part
        self.arrived[z0] += 1
        while (
            self.next < len(self.rows)
            and self.arrived[self.rows[self.next]] == self.per_row
        ):
            # no reference survives the call: a passed row is freed at once
            self.on_row(self.parts.pop(self.rows[self.next]))
            self.next += 1


class _CascadeLevel:
    """One pyramid level (>= 1) of one channel, filled plane by plane.

    Planes arrive in z order.  Whenever at least one chunk height of them
    is pending, the whole chunk heights are compressed on *pool* and written
    (all-zero chunks skipped), counted, and pooled into the coarser level;
    the rest waits.  A level so holds less than one chunk height of planes
    between calls (plus one plane carried for z pooling when its chunk
    height is odd).  The coarsest level keeps its planes for the thumbnail.
    """

    def __init__(
        self,
        dset: "h5py.Dataset",
        pool: ThreadPoolExecutor,
        compression_opts: int | None,
        shuffle: bool,
        coarser: "_CascadeLevel | None" = None,
        flags: tuple[bool, bool, bool] | None = None,
    ) -> None:
        self.dset, self.cz = dset, dset.chunks[0]
        self.pool, self.opts, self.shuffle = pool, compression_opts, shuffle
        self.coarser, self.flags = coarser, flags
        self.hist = ValueHistogram(dset.dtype)
        self.pending = np.zeros((0,) + dset.shape[1:], dset.dtype)
        self.z = 0  # planes written
        self.carry: np.ndarray | None = None  # an odd plane awaiting its z pair
        self.kept: list[np.ndarray] = []  # the coarsest level's planes

    def push(self, planes: np.ndarray) -> None:
        """Take the next planes; write every full chunk height pending."""
        if not self.pending.shape[0]:
            self.pending = planes
        elif planes.shape[0]:
            self.pending = np.concatenate([self.pending, planes])
        n = self.pending.shape[0]
        if n >= self.cz:
            self._write(n - n % self.cz)

    def flush(self) -> None:
        """Write what is left (the last chunk padded), then the coarser levels."""
        if self.pending.shape[0]:
            self._write(self.pending.shape[0])
        self.carry = None  # an odd last plane: dropped, as _downsample2 drops it
        if self.coarser is not None:
            self.coarser.flush()

    def mip(self) -> np.ndarray:
        return _coarsest_mip(np.concatenate(self.kept))

    def _write(self, k: int) -> None:
        # copy the remainder: a view would keep a whole block row alive
        slab, self.pending = self.pending[:k], self.pending[k:].copy()
        _write_slab_parallel(
            self.dset,
            slab,
            self.z,
            self.pool,
            self.opts,
            self.shuffle,
            skip_empty=True,
        )
        self.z += k
        self.hist.add(slab)
        if self.coarser is None:
            self.kept.append(slab)
            return
        if self.flags[0]:  # z pairs may straddle two writes: carry the odd plane
            if self.carry is not None:
                slab = np.concatenate([self.carry, slab])
            even = slab.shape[0] - slab.shape[0] % 2
            self.carry = slab[even:].copy() if even < slab.shape[0] else None
            slab = slab[:even]
        self.coarser.push(_pool_part(slab, self.flags))


def write_ims_blocks(
    path: str | Path,
    shape_czyx: Sequence[int],
    dtype: np.dtype | type,
    results: Iterable[BlockResult],
    geometry: ImsGeometry | None = None,
    *,
    voxel_um: Sequence[float] | None = None,
    channel_names: Sequence[str] | None = None,
    channel_colors: Sequence[tuple[float, float, float]] | None = None,
    channel_descriptions: Sequence[str] | None = None,
    block_shape: Sequence[int] = (128, 256, 256),
    compression_opts: int | None = 2,
    shuffle: bool = True,
    progress: Callable[[int, int], None] | None = None,
    n_threads: int | None = None,
    chunk_shape: Sequence[int] = CHUNK_SHAPE,
) -> Path:
    """Write an Imaris ``.ims`` file from level-0 blocks prepared elsewhere.

    The blocks of :func:`block_grid` arrive as :class:`BlockResult` (from
    :func:`make_block_result`, typically in worker processes) in any order.
    Their compressed level-0 chunks are written as they come.  Their level-1
    parts are assembled per block row; complete rows, strictly in z order,
    feed a pyramid cascade in which every level writes (parallel gzip),
    counts and pools each full chunk height of planes into the next level
    and keeps the rest.  Memory is the level-1 rows still waiting for blocks
    (one per channel when the blocks come in row order) plus less than one
    chunk height per coarser level.  Read back, the file equals
    :func:`write_ims` of the same volume at every level -- data, histograms,
    colour range and thumbnail; all-zero chunks are not stored.

    Parameters
    ----------
    path : str or Path
        Output ``.ims`` path.
    shape_czyx : sequence of int
        Full-resolution ``(C, Z, Y, X)`` shape.
    dtype : numpy dtype
        ``uint8`` or ``uint16``.
    results : iterable of BlockResult
        One result per block of ``block_grid((Z, Y, X), block_shape)``, in
        any order; consumed lazily.
    geometry, voxel_um, channel_names, channel_colors :
        As in :func:`write_ims`.
    channel_descriptions : sequence of str, optional
        As in :func:`write_ims_streamed`.
    block_shape : sequence of int
        ``(z, y, x)`` shape the blocks were cut with; see
        :func:`check_block_shape`.
    compression_opts, shuffle :
        gzip level and byte shuffle of every level (``compression_opts=None``:
        no filter at any level, shuffle forced off); level 0 must have been
        compressed with the same (by :func:`make_block_result`).
    progress : callable, optional
        ``progress(done, total)`` after each block, *total* the number of
        blocks.
    n_threads : int, optional
        Threads compressing the levels >= 1 (``None`` = ``min(32,
        cpu_count)``).
    chunk_shape : sequence of int
        HDF5 chunk ``(Z, Y, X)`` of every level (clipped to small levels);
        the one :func:`make_block_result` was given.

    Returns
    -------
    Path
        The written file path.

    Raises
    ------
    ValueError
        For another dtype, a bad block shape, a result off the block grid or
        given twice, or a block missing from the results (named by its lo).
    """
    path = Path(path)
    C, Z, Y, X = (int(v) for v in shape_czyx)
    dtype = np.dtype(dtype)
    _check_block_dtype(dtype)
    check_block_shape(block_shape, chunk_shape)
    if n_threads is None:
        n_threads = min(32, os.cpu_count() or 1)

    geometry, names, colors = _resolve_geometry(
        geometry, voxel_um, C, Z, Y, X, channel_names, channel_colors
    )
    hist_lo, hist_hi = _histogram_bounds(dtype)
    compression_opts, shuffle = _check_compression(compression_opts, shuffle)
    gzip = (
        dict(compression="gzip", compression_opts=compression_opts, shuffle=shuffle)
        if compression_opts is not None
        else {}
    )
    plan = _pyramid_levels((Z, Y, X))
    shapes = [(Z, Y, X)]
    for flags in plan:
        shapes.append(_downsampled_shape(shapes[-1], flags))
    grid = block_grid((Z, Y, X), block_shape)
    hi_of = dict(grid)

    path.parent.mkdir(parents=True, exist_ok=True)

    pool = ThreadPoolExecutor(max_workers=max(1, n_threads))
    with pool, h5py.File(str(path), "w") as f:
        _write_dataset_info(
            f,
            geometry,
            C,
            names,
            colors,
            Z,
            Y,
            X,
            hist_lo,
            hist_hi,
            descriptions=channel_descriptions,
        )
        groups, dsets = [], []  # [level][channel]
        for lvl, (lz, ly, lx) in enumerate(shapes):
            chunks = _level_chunks(lz, ly, lx, chunk_shape)
            groups.append([])
            dsets.append([])
            for c in range(C):
                grp = f.require_group(
                    f"DataSet/ResolutionLevel {lvl}/TimePoint 0/Channel {c}"
                )
                dset = grp.create_dataset(
                    "Data", shape=(lz, ly, lx), dtype=dtype, chunks=chunks, **gzip
                )
                _write_level_attrs(grp, lz, ly, lx, hist_lo, hist_hi)
                groups[-1].append(grp)
                dsets[-1].append(dset)

        # per channel, the cascade of levels 1.. (finest first), built from
        # the coarsest level up; complete level-1 rows enter at its top
        cascades: list[list[_CascadeLevel]] = []
        for c in range(C):
            levels: list[_CascadeLevel] = []
            for lvl in range(len(plan), 0, -1):
                coarser = levels[0] if levels else None
                flags = plan[lvl] if lvl < len(plan) else None
                level = _CascadeLevel(
                    dsets[lvl][c], pool, compression_opts, shuffle, coarser, flags
                )
                levels.insert(0, level)
            cascades.append(levels)

        def push_row(row: list[np.ndarray]) -> None:
            for cascade, planes in zip(cascades, row):
                cascade[0].push(planes)

        rows = (
            _BlockRows(grid, plan[0], (Z, Y, X), C, dtype, push_row) if plan else None
        )
        hist0 = [ValueHistogram(dtype) for _ in range(C)]

        seen: set[tuple[int, ...]] = set()
        for done, res in enumerate(results, 1):
            lo, hi = _as_index(res.lo), _as_index(res.hi)
            if hi_of.get(lo) != hi:
                raise ValueError(
                    f"block {lo}..{hi} is not on the {_as_index(block_shape)} "
                    f"block grid of {(Z, Y, X)}"
                )
            if lo in seen:
                raise ValueError(f"block {lo} given twice")
            per_channel = (res.chunks, res.level1, res.counts)
            if any(len(p) != C for p in per_channel if p is not None):
                raise ValueError(f"block {lo} does not hold {C} channels")
            seen.add(lo)
            for c in range(C):
                for offset, data in res.chunks[c].items():
                    with phil:  # see _write_slab_parallel
                        dsets[0][c].id.write_direct_chunk(offset, data)
                if res.counts is None:
                    hist0[c].counts[0] += int(np.prod(np.subtract(hi, lo)))
                else:
                    hist0[c].counts += res.counts[c]
            if rows is not None:
                rows.add(lo, hi, res.level1)
            if progress is not None:
                progress(done, len(grid))

        missing = [lo for lo, _ in grid if lo not in seen]
        if missing:
            raise ValueError(
                f"{len(missing)} block(s) missing from the results, "
                f"the first at lo {missing[0]}"
            )

        mips, ranges = [], []
        for c in range(C):
            h = _write_level_histogram(groups[0][c], hist0[c])
            ranges.append(h["color_range"])
            _set_color_range(f, c, *h["color_range"])
            levels = cascades[c]
            if not levels:  # no pyramid: the MIP of level 0, read back
                mips.append(dsets[0][c][:, :, :].max(axis=0))
                continue
            levels[0].flush()
            for lvl, level in enumerate(levels, 1):
                _write_level_histogram(groups[lvl][c], level.hist)
            mips.append(levels[-1].mip())
        _write_thumbnail(f, mips, colors, ranges)

    return path
