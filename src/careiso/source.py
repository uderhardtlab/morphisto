"""Sources of the isotropic reconstruction: Imaris files, TIFF stacks, arrays.

A :class:`Source` is one multichannel ``(C, Z, Y, X)`` volume with its voxel
size and channel table, read block by block in the native dtype.  Imaris files
are read with plain ``h5py`` in the calling thread (one handle per source,
closed by :meth:`Source.close`); ``chalign.volume.ImsVolume`` is not used
because its threaded chunk reader crashes the interpreter.  TIFF stacks and
arrays live in memory.  Frames: um, axes (z, y, x).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
import tifffile

from careiso import CareIsoError
from ims_writer import _DEFAULT_COLORS, ImsGeometry, _decode_attr, read_geometry

SUPPORTED_DTYPES = (np.dtype(np.uint8), np.dtype(np.uint16), np.dtype(np.float32))
SQUARE_TOLERANCE = 0.01  # |dy - dx| / dx beyond which XY voxels are not square
COARSE_VOXELS = 64_000_000  # default budget of Source.coarse
IMS_SUFFIXES = (".ims",)
TIFF_SUFFIXES = (".tif", ".tiff")
_DATA = "DataSet/ResolutionLevel {level}/TimePoint 0/Channel {channel}/Data"


class SourceError(CareIsoError):
    """A file or array cannot serve as a source (type, dtype, voxel, axes)."""


@dataclass(frozen=True)
class ChannelMeta:
    """One channel of a source.

    Attributes
    ----------
    index : int
        Position in the file.
    name : str
        Display name.
    color : tuple of float
        Base colour ``(r, g, b)`` in 0..1.
    ex_nm, em_nm : float or None
        Excitation and emission wavelength in nm when the file states them.
    """

    index: int
    name: str
    color: tuple[float, float, float]
    ex_nm: float | None
    em_nm: float | None


class _ArrayBackend:
    """A ``(C, Z, Y, X)`` array in memory; the only level is level 0."""

    def __init__(self, vol: np.ndarray) -> None:
        self.vol = vol
        self.dtype = vol.dtype
        self.level_shapes = [tuple(int(n) for n in vol.shape[1:])]

    def read(self, c: int, lo: tuple, hi: tuple) -> np.ndarray:
        block = self.vol[c, lo[0] : hi[0], lo[1] : hi[1], lo[2] : hi[2]]
        return np.array(block)

    def read_level(self, c: int, level: int, step: int) -> np.ndarray:
        return np.array(self.vol[c, :, ::step, ::step])

    def close(self) -> None:
        self.vol = None


class _ImsBackend:
    """Level-0 data and the pyramid of an open Imaris file, plain ``h5py``."""

    def __init__(self, handle: h5py.File, shape_zyx: tuple, n_channels: int) -> None:
        self.handle = handle
        self.level_shapes = [tuple(int(n) for n in shape_zyx)]
        timepoints = [
            k for k in handle["DataSet/ResolutionLevel 0"] if k.startswith("TimePoint")
        ]
        if len(timepoints) > 1:
            raise SourceError(
                f"time series ({len(timepoints)} time points) not supported"
            )
        dtypes = set()
        for c in range(n_channels):
            data = self._data(0, c)
            dtypes.add(data.dtype)
            if any(have < want for have, want in zip(data.shape, shape_zyx)):
                raise SourceError(
                    f"channel {c} holds {data.shape}, fewer voxels than the "
                    f"{tuple(shape_zyx)} the file states"
                )
        if len(dtypes) != 1:
            names = ", ".join(sorted(str(d) for d in dtypes))
            raise SourceError(f"channels differ in dtype ({names})")
        self.dtype = dtypes.pop()
        if self.dtype not in SUPPORTED_DTYPES:
            raise SourceError(_dtype_message(self.dtype))
        self._read_pyramid()

    def _data(self, level: int, c: int) -> h5py.Dataset:
        try:
            return self.handle[_DATA.format(level=level, channel=c)]
        except KeyError as err:
            raise SourceError(
                f"file has no data for level {level}, channel {c}"
            ) from err

    def _read_pyramid(self) -> None:
        """Logical shapes of the coarser levels (``ImageSize*`` of channel 0)."""
        level = 1
        while f"DataSet/ResolutionLevel {level}" in self.handle:
            data = self._data(level, 0)
            try:
                shape = tuple(
                    int(float(_decode_attr(data.parent.attrs[f"ImageSize{a}"])))
                    for a in "ZYX"
                )
            except (KeyError, ValueError):
                shape = tuple(int(n) for n in data.shape)
            if any(have < want for have, want in zip(data.shape, shape)):
                raise SourceError(
                    f"pyramid level {level} is smaller than its ImageSize"
                )
            self.level_shapes.append(shape)
            level += 1

    def read(self, c: int, lo: tuple, hi: tuple) -> np.ndarray:
        return self._data(0, c)[lo[0] : hi[0], lo[1] : hi[1], lo[2] : hi[2]]

    def read_level(self, c: int, level: int, step: int) -> np.ndarray:
        lz, ly, lx = self.level_shapes[level]
        return self._data(level, c)[0:lz, 0:ly:step, 0:lx:step]

    def close(self) -> None:
        self.handle.close()


class Source:
    """One multichannel volume read block by block.

    Build it with :func:`open_source` or :func:`array_source`.

    Attributes
    ----------
    path : Path or None
        The file, or the name given with an array.
    shape_zyx : tuple of int
        Logical ``(z, y, x)`` shape of every channel.
    voxel_um : tuple of float
        ``(dz, dy, dx)`` in um; ``dy == dx`` within 1 %.
    dtype : np.dtype
        uint8, uint16 or float32, the same for every channel.
    channels : list of ChannelMeta
    geometry : ImsGeometry
        Extents, voxel size and channel table, as ``ims_writer`` writes them.
    deconvolved : bool
        ``"decon"`` in the file name or in a channel description.
    """

    def __init__(
        self,
        backend,
        voxel_um: tuple,
        channels: list,
        geometry: ImsGeometry,
        path: Path | None = None,
        deconvolved: bool = False,
    ) -> None:
        self._backend = backend
        self.path = path
        self.shape_zyx = backend.level_shapes[0]
        self.voxel_um = tuple(float(v) for v in voxel_um)
        self.dtype = backend.dtype
        self.channels = channels
        self.geometry = geometry
        self.deconvolved = deconvolved
        self._open = True

    def __enter__(self) -> Source:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def close(self) -> None:
        """Release the file handle or the array; a second call does nothing."""
        if self._open:
            self._open = False
            self._backend.close()

    def _check(self, c: int) -> None:
        if not self._open:
            raise SourceError("source is closed")
        if not 0 <= c < len(self.channels):
            raise SourceError(
                f"channel {c} does not exist ({len(self.channels)} channels)"
            )

    def read(self, c: int, lo: Sequence[int], hi: Sequence[int]) -> np.ndarray:
        """Read a block of level 0 in the native dtype.

        Parameters
        ----------
        c : int
            Channel index.
        lo, hi : sequence of int
            ``(z, y, x)`` corners, ``hi`` exclusive.

        Returns
        -------
        np.ndarray
            ``hi - lo`` shaped copy owned by the caller.
        """
        self._check(c)
        lo, hi = tuple(int(v) for v in lo), tuple(int(v) for v in hi)
        if len(lo) != 3 or len(hi) != 3:
            raise SourceError("lo and hi need three values (z, y, x)")
        if any(stop <= start for start, stop in zip(lo, hi)):
            raise SourceError(f"empty block {lo} to {hi}")
        if min(lo) < 0 or any(stop > n for stop, n in zip(hi, self.shape_zyx)):
            raise SourceError(f"block {lo} to {hi} lies outside {self.shape_zyx}")
        return self._backend.read(c, lo, hi)

    def load(self, c: int) -> np.ndarray:
        """Channel ``c`` whole, in the native dtype."""
        return self.read(c, (0, 0, 0), self.shape_zyx)

    def coarse(
        self, c: int, max_voxels: int = COARSE_VOXELS
    ) -> tuple[np.ndarray, tuple[float, float, float]]:
        """A reduced version of channel ``c`` that holds at most ``max_voxels``.

        The finest pyramid level inside the budget (level 0 included); when
        even the coarsest level, or the whole of an array, is too large, its
        XY plane is strided by the smallest integer that fits.

        Parameters
        ----------
        c : int
            Channel index.
        max_voxels : int
            Voxel budget of the result.

        Returns
        -------
        tuple
            The data ``(z, y, x)`` and its voxel size ``(dz, dy, dx)`` in um.
        """
        self._check(c)
        shapes = self._backend.level_shapes
        step = 1
        for level, shape in enumerate(shapes):
            if math.prod(shape) <= max_voxels:
                break
        else:
            level = len(shapes) - 1
            step = _xy_step(shapes[level], max_voxels)
        data = self._backend.read_level(c, level, step)
        grow = [n0 / n for n0, n in zip(self.shape_zyx, shapes[level])]
        grow[1] *= step
        grow[2] *= step
        return data, tuple(v * g for v, g in zip(self.voxel_um, grow))


def _xy_step(shape_zyx: tuple, max_voxels: int) -> int:
    """Smallest XY stride that brings ``shape_zyx`` within ``max_voxels``."""
    nz, ny, nx = shape_zyx
    if nz > max_voxels:
        raise SourceError(f"voxel budget {max_voxels} is below the {nz} Z planes")
    step = max(1, math.isqrt(ny * nx * nz // max(max_voxels, 1)))
    while nz * math.ceil(ny / step) * math.ceil(nx / step) > max_voxels:
        step += 1
    return step


def _dtype_message(dtype: np.dtype) -> str:
    return f"dtype {dtype} is not supported (uint8, uint16 or float32)"


def _voxel(voxel_um: Sequence[float]) -> tuple[float, float, float]:
    """Validate ``(dz, dy, dx)``: positive, finite, XY square within 1 %."""
    try:
        voxel = tuple(float(v) for v in voxel_um)
    except (TypeError, ValueError):
        voxel = ()
    if len(voxel) != 3 or not all(math.isfinite(v) and v > 0 for v in voxel):
        raise SourceError(
            "voxel size needs three positive numbers (dz, dy, dx) in um, "
            f"got {voxel_um}"
        )
    dz, dy, dx = voxel
    if abs(dy - dx) / dx > SQUARE_TOLERANCE:
        raise SourceError(f"XY voxels not square: dy {dy:.3f} um, dx {dx:.3f} um")
    return dz, dy, dx


def _marks_deconvolved(path: Path | None, descriptions: Sequence[str] = ()) -> bool:
    """``"decon"`` in the file stem or in any channel description."""
    texts = list(descriptions)
    if path is not None:
        texts.append(path.stem)
    return any("decon" in text.lower() for text in texts)


def array_source(
    vol_czyx: np.ndarray,
    voxel_um: Sequence[float],
    names: Sequence[str] | None = None,
    path: Path | None = None,
) -> Source:
    """A source over an in-memory ``(C, Z, Y, X)`` array (not copied).

    Parameters
    ----------
    vol_czyx : np.ndarray
        uint8, uint16 or float32.
    voxel_um : sequence of float
        ``(dz, dy, dx)`` in um.
    names : sequence of str, optional
        One per channel; ``"Channel <k>"`` by default.
    path : Path, optional
        Where the data came from; only its name is used, for the
        ``deconvolved`` flag.

    Raises
    ------
    SourceError
        For a wrong rank, an empty axis, an unsupported dtype, an unusable
        voxel size (also XY not square) or a wrong number of names.
    """
    vol = np.asarray(vol_czyx)
    if vol.ndim != 4:
        raise SourceError(f"array must be (C, Z, Y, X), got shape {vol.shape}")
    if 0 in vol.shape:
        raise SourceError(f"array is empty, shape {vol.shape}")
    if vol.dtype not in SUPPORTED_DTYPES:
        raise SourceError(_dtype_message(vol.dtype))
    voxel = _voxel(voxel_um)
    n_ch = vol.shape[0]
    if names is None:
        names = [f"Channel {c}" for c in range(n_ch)]
    if len(names) != n_ch:
        raise SourceError(f"{len(names)} names for {n_ch} channels")
    colors = [_DEFAULT_COLORS[c % len(_DEFAULT_COLORS)] for c in range(n_ch)]
    geometry = ImsGeometry(
        shape_zyx=tuple(int(n) for n in vol.shape[1:]),
        voxel_um=list(voxel),
        channel_names=[str(n) for n in names],
        channel_colors=list(colors),
    )
    channels = [
        ChannelMeta(c, str(names[c]), tuple(colors[c]), None, None) for c in range(n_ch)
    ]
    path = None if path is None else Path(path)
    return Source(
        _ArrayBackend(vol),
        voxel,
        channels,
        geometry,
        path=path,
        deconvolved=_marks_deconvolved(path),
    )


def _wavelength(attrs, key: str) -> float | None:
    """A wavelength attribute in nm; ``None`` when absent, empty or not a number."""
    if key not in attrs:
        return None
    try:
        value = float(_decode_attr(attrs[key]).strip())
    except ValueError:
        return None
    return value if math.isfinite(value) and value > 0 else None


def _open_ims(path: Path, voxel_um: Sequence[float] | None) -> Source:
    override = None if voxel_um is None else _voxel(voxel_um)
    try:
        geometry = read_geometry(path)
        handle = h5py.File(str(path), "r")
    except (OSError, KeyError, ValueError) as err:
        raise SourceError(f"not a readable Imaris file: {path.name} ({err})") from err
    try:
        return _ims_source(path, handle, geometry, override)
    except BaseException:
        handle.close()
        raise


def _ims_source(
    path: Path, handle: h5py.File, geometry: ImsGeometry, override: tuple | None
) -> Source:
    n_ch = len(geometry.channel_names)
    if n_ch == 0:
        raise SourceError(f"{path.name} holds no channels")
    voxel = _voxel(geometry.voxel_um) if override is None else override
    if override is not None:
        nz, ny, nx = geometry.shape_zyx
        geometry.voxel_um = list(voxel)  # extents follow the stated voxel size
        geometry.ext_max = [
            geometry.ext_min[0] + nx * voxel[2],
            geometry.ext_min[1] + ny * voxel[1],
            geometry.ext_min[2] + nz * voxel[0],
        ]
    backend = _ImsBackend(handle, geometry.shape_zyx, n_ch)
    channels, descriptions = [], []
    for c in range(n_ch):
        group = handle["DataSetInfo"].get(f"Channel {c}")
        attrs = group.attrs if group is not None else {}
        descriptions.append(
            _decode_attr(attrs["Description"]) if "Description" in attrs else ""
        )
        channels.append(
            ChannelMeta(
                c,
                geometry.channel_names[c],
                tuple(float(x) for x in geometry.channel_colors[c]),
                _wavelength(attrs, "LSMExcitationWavelength"),
                _wavelength(attrs, "LSMEmissionWavelength"),
            )
        )
    return Source(
        backend,
        voxel,
        channels,
        geometry,
        path=path,
        deconvolved=_marks_deconvolved(path, descriptions),
    )


def _read_tiff(path: Path) -> np.ndarray:
    """First series of a TIFF as ``(C, Z, Y, X)``.

    Axes may be any order of Z, Y, X with an optional C; one unlabelled axis
    (a plain multi-page TIFF) is taken as Z.  Singleton axes are dropped by
    tifffile, so a stack needs more than one plane.
    """
    try:
        with tifffile.TiffFile(str(path)) as tif:
            series = tif.series[0]
            axes, data = series.axes, series.asarray()
    except (OSError, ValueError, IndexError) as err:
        raise SourceError(f"cannot read TIFF {path.name}: {err}") from err
    if "Z" not in axes and sum(a in axes for a in "QI") == 1:
        axes = axes.replace("Q", "Z").replace("I", "Z")
    if "Z" not in axes and set(axes) <= set("CYX"):
        raise SourceError(f"TIFF has no Z axis (axes '{axes}')")
    if not set(axes) <= set("CZYX") or not set("ZYX") <= set(axes):
        raise SourceError(f"unsupported TIFF axes '{axes}' (need Z, Y, X, optional C)")
    data = np.ascontiguousarray(
        np.transpose(data, [axes.index(a) for a in "CZYX" if a in axes])
    )
    return data if "C" in axes else data[np.newaxis]


def open_source(path: str | Path, voxel_um: Sequence[float] | None = None) -> Source:
    """Open an Imaris file or a TIFF stack as a :class:`Source`.

    Parameters
    ----------
    path : str or Path
        ``.ims``, ``.tif`` or ``.tiff``.
    voxel_um : sequence of float, optional
        ``(dz, dy, dx)`` in um.  Required for TIFF.  For an Imaris file it
        replaces the voxel size stated there, and the extents follow.

    Returns
    -------
    Source
        An Imaris source holds the file open until :meth:`Source.close`.

    Raises
    ------
    SourceError
        For an unknown suffix, a missing or unreadable file, an unsupported
        dtype, a TIFF without ``voxel_um`` or with unusable axes, and XY voxels
        that are not square within 1 %.
    """
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix not in IMS_SUFFIXES + TIFF_SUFFIXES:
        raise SourceError(
            f"unsupported file type '{path.suffix}' (.ims, .tif or .tiff)"
        )
    if not path.is_file():
        raise SourceError(f"file not found: {path}")
    if suffix in IMS_SUFFIXES:
        return _open_ims(path, voxel_um)
    if voxel_um is None:
        raise SourceError(
            f"{path.name}: TIFF files carry no voxel size, pass "
            "voxel_um=(dz, dy, dx) in um"
        )
    _voxel(voxel_um)  # refuse before reading the whole stack
    return array_source(_read_tiff(path), voxel_um, path=path)
