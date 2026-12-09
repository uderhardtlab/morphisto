"""
microsam2/volume.py
One channel of an Imaris file or an ImageJ TIFF, at any pyramid level and
crop, with the voxel size of that level and the physical origin of the crop.
The origin travels with the data so that every result can be written back at
the position of the source (see :meth:`Volume.geometry`).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import h5py
import numpy as np
import tifffile

from careiso.source import open_source
from ims_writer import ImsGeometry, read_geometry

IMS_SUFFIXES = (".ims",)
TIFF_SUFFIXES = (".tif", ".tiff")
_DATA = "DataSet/ResolutionLevel {level}/TimePoint 0/Channel {channel}/Data"

Shape = Tuple[int, int, int]
Voxel = Tuple[float, float, float]
Crop = Tuple[Tuple[int, int], Tuple[int, int], Tuple[int, int]]


@dataclass(frozen=True)
class FileInfo:
    """What a file holds, read without its voxel data.

    Attributes
    ----------
    path : Path
    channel_names : list of str
    channel_colors : list of tuple
        ``(r, g, b)`` in 0..1 per channel.
    level_shapes : list of tuple
        ``(z, y, x)`` per pyramid level; a TIFF has one level.
    level_voxels : list of tuple
        ``(dz, dy, dx)`` in um per level.
    dtype : np.dtype
    n_timepoints : int
        Only the first time point is read.
    unit : str
    """

    path: Path
    channel_names: List[str]
    channel_colors: List[Tuple[float, float, float]]
    level_shapes: List[Shape]
    level_voxels: List[Voxel]
    dtype: np.dtype
    n_timepoints: int = 1
    unit: str = "um"


@dataclass
class Volume:
    """One channel of a file, as read.

    Attributes
    ----------
    data : np.ndarray
        ``(z, y, x)`` in the dtype of the file.
    voxel_um : tuple of float
        ``(dz, dy, dx)`` of the level read.
    origin_um : tuple of float
        ``(z, y, x)`` corner of the first voxel in the frame of the file.
    offset : tuple of int
        ``(z, y, x)`` of the first voxel of the crop, in voxels of the level.
    level, channel : int
    channel_name : str
    channel_color : tuple of float
    source : Path
    unit : str
    cropped : bool
        True when only part of the level was read.
    """

    data: np.ndarray
    voxel_um: Voxel
    origin_um: Voxel
    offset: Shape
    level: int
    channel: int
    channel_name: str
    channel_color: Tuple[float, float, float]
    source: Path
    unit: str = "um"
    cropped: bool = False

    @property
    def tag(self) -> str:
        """Channel, level and crop for file names: ``c1_r0_z0-40_y0-512_x0-512``."""
        tag = f"c{self.channel}_r{self.level}"
        if self.cropped:
            spans = zip("zyx", self.offset, self.data.shape)
            tag += "".join(f"_{axis}{start}-{start + n}" for axis, start, n in spans)
        return tag

    def geometry(self, name: Optional[str] = None) -> ImsGeometry:
        """The Imaris geometry of the data: its shape, voxel size and position.

        Parameters
        ----------
        name : str, optional
            Channel name in the written file; the source channel's by default.
        """
        return ImsGeometry(
            shape_zyx=tuple(int(n) for n in self.data.shape),
            voxel_um=list(self.voxel_um),
            ext_min=list(self.origin_um[::-1]),
            unit=self.unit,
            channel_names=[name or self.channel_name],
            channel_colors=[tuple(self.channel_color)],
        )


def file_info(path: Path | str) -> FileInfo:
    """Channels, pyramid levels and voxel sizes of an .ims or ImageJ TIFF.

    Raises
    ------
    ValueError
        Unknown file type, missing file, or a file that cannot be read.
    """
    path = _check_path(path)
    if path.suffix.lower() in IMS_SUFFIXES:
        return _ims_info(path)
    with open_source(path, voxel_um=_tiff_voxel(path)) as source:
        return FileInfo(
            path=path,
            channel_names=[c.name for c in source.channels],
            channel_colors=[tuple(c.color) for c in source.channels],
            level_shapes=[tuple(source.shape_zyx)],
            level_voxels=[tuple(source.voxel_um)],
            dtype=np.dtype(source.dtype),
        )


def read_volume(
    path: Path | str, channel: int = 0, level: int = 0, crop: Optional[Crop] = None
) -> Volume:
    """Read one channel at one pyramid level, optionally cropped.

    Parameters
    ----------
    path : Path or str
        ``.ims``, ``.tif`` or ``.tiff``.
    channel : int
    level : int
        Pyramid level, 0 = full resolution.
    crop : tuple, optional
        ``((z0, z1), (y0, y1), (x0, x1))`` in voxels of the level, stops
        exclusive; the whole level when None.

    Returns
    -------
    Volume

    Raises
    ------
    ValueError
        A channel, level or crop the file does not have.
    """
    info = file_info(path)
    if not 0 <= channel < len(info.channel_names):
        raise ValueError(
            f"channel {channel} does not exist ({len(info.channel_names)} channels)"
        )
    if not 0 <= level < len(info.level_shapes):
        raise ValueError(
            f"level {level} does not exist ({len(info.level_shapes)} levels)"
        )
    shape = info.level_shapes[level]
    bounds = _check_crop(crop, shape)
    if info.path.suffix.lower() in IMS_SUFFIXES:
        data, origin_xyz = _read_ims_block(info.path, channel, level, bounds)
    else:
        lo, hi = zip(*bounds)
        with open_source(info.path, voxel_um=info.level_voxels[0]) as source:
            data = np.asarray(source.read(channel, lo, hi))
        origin_xyz = (0.0, 0.0, 0.0)
    voxel = info.level_voxels[level]
    offset = tuple(int(start) for start, _ in bounds)
    origin = tuple(o + n * v for o, n, v in zip(origin_xyz[::-1], offset, voxel))
    return Volume(
        data=data,
        voxel_um=tuple(float(v) for v in voxel),
        origin_um=tuple(float(o) for o in origin),
        offset=offset,
        level=level,
        channel=channel,
        channel_name=info.channel_names[channel],
        channel_color=tuple(info.channel_colors[channel]),
        source=info.path,
        unit=info.unit,
        cropped=tuple(data.shape) != tuple(shape),
    )


def centre_crop(vol: Volume, size_xy: int) -> Volume:
    """The central ``size_xy`` square of every slice; *vol* itself for 0."""
    if size_xy <= 0:
        return vol
    _, ny, nx = vol.data.shape
    y0, x0 = max(0, (ny - size_xy) // 2), max(0, (nx - size_xy) // 2)
    y1, x1 = min(ny, y0 + size_xy), min(nx, x0 + size_xy)
    if (y0, x0, y1, x1) == (0, 0, ny, nx):
        return vol
    shift = (0, y0, x0)
    part = replace(
        vol,
        data=vol.data[:, y0:y1, x0:x1],
        offset=tuple(o + s for o, s in zip(vol.offset, shift)),
        origin_um=tuple(
            o + s * v for o, s, v in zip(vol.origin_um, shift, vol.voxel_um)
        ),
        cropped=True,
    )
    return part


def percentile_range(
    data: np.ndarray, percentiles: Sequence[float] = (0.1, 99.9)
) -> Tuple[float, float]:
    """Display range of a volume from a subsample of its voxels."""
    step = max(1, int(round((data.size / 4e6) ** (1 / 3))))
    lo, hi = np.percentile(data[::step, ::step, ::step], percentiles)
    return float(lo), float(max(hi, lo + 1))


# ----------------------------------------------------------------------
# internals
# ----------------------------------------------------------------------
def _check_path(path: Path | str) -> Path:
    path = Path(str(path).strip().strip("\"'"))
    if path.suffix.lower() not in IMS_SUFFIXES + TIFF_SUFFIXES:
        raise ValueError(f"unsupported file type '{path.suffix}' (.ims, .tif or .tiff)")
    if not path.is_file():
        raise ValueError(f"file not found: {path}")
    return path


def _check_crop(crop: Optional[Crop], shape: Shape) -> Crop:
    if crop is None:
        return tuple((0, int(n)) for n in shape)
    if len(crop) != 3:
        raise ValueError("crop needs three (start, stop) pairs: z, y, x")
    bounds = tuple((int(a), int(b)) for a, b in crop)
    for axis, (start, stop), n in zip("zyx", bounds, shape):
        if not 0 <= start < stop <= n:
            raise ValueError(
                f"crop {axis} {start}-{stop} lies outside 0-{n} or is empty"
            )
    return bounds


def _ims_info(path: Path) -> FileInfo:
    with h5py.File(path, "r") as f:
        n_levels = sum(1 for key in f["DataSet"] if key.startswith("ResolutionLevel"))
        level0 = f["DataSet/ResolutionLevel 0"]
        n_timepoints = sum(1 for key in level0 if key.startswith("TimePoint"))
        dtype = f[_DATA.format(level=0, channel=0)].dtype
    geometries = [read_geometry(path, level) for level in range(n_levels)]
    return FileInfo(
        path=path,
        channel_names=list(geometries[0].channel_names),
        channel_colors=[tuple(c) for c in geometries[0].channel_colors],
        level_shapes=[tuple(int(n) for n in g.shape_zyx) for g in geometries],
        level_voxels=[tuple(float(v) for v in g.voxel_um) for g in geometries],
        dtype=np.dtype(dtype),
        n_timepoints=n_timepoints,
        unit=geometries[0].unit or "um",
    )


def _read_ims_block(
    path: Path, channel: int, level: int, bounds: Crop
) -> Tuple[np.ndarray, Tuple[float, float, float]]:
    (z0, z1), (y0, y1), (x0, x1) = bounds
    with h5py.File(path, "r") as f:
        data = f[_DATA.format(level=level, channel=channel)][z0:z1, y0:y1, x0:x1]
    return data, tuple(read_geometry(path, level).ext_min)


def _tiff_voxel(path: Path) -> Voxel:
    """``(dz, dy, dx)`` from the ImageJ tags of a TIFF; 1 um where none is stated."""
    with tifffile.TiffFile(path) as tif:
        meta = tif.imagej_metadata or {}
        page = tif.pages[0]
        dz = float(meta.get("spacing", 1.0) or 1.0)
        dy, dx = (_tag_size(page, tag) for tag in ("YResolution", "XResolution"))
    return dz, dy, dx


def _tag_size(page: tifffile.TiffPage, tag: str) -> float:
    try:
        numerator, denominator = page.tags[tag].value
        pixels_per_unit = numerator / denominator
    except (KeyError, TypeError, ValueError, ZeroDivisionError):
        return 1.0
    return 1.0 / pixels_per_unit if pixels_per_unit > 0 else 1.0
