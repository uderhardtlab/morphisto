from __future__ import annotations

"""
IMS (Imaris HDF5) file reader with native pyramid support.

IMS HDF5 structure:
  /DataSet/ResolutionLevel {N}/TimePoint {T}/Channel {C}/Data  -> 3D uint16 array (Z,Y,X)
  /DataSetInfo/Image -> Attributes: X/Y/Z voxel sizes, ExtMin/ExtMax
  /DataSetInfo/Channel {C} -> Attributes: Name, Color, etc.

Resolution levels go from finest (0) to coarsest (N-1),
each level is ~2x downsampled in each spatial dimension.
"""

import h5py
import numpy as np
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional
import logging

logger = logging.getLogger(__name__)


@dataclass
class VoxelSize:
    x: float  # um
    y: float  # um
    z: float  # um

    def to_array(self) -> np.ndarray:
        return np.array([self.z, self.y, self.x])

    def at_level(self, level: int) -> "VoxelSize":
        """Scale voxel size for a given pyramid level (each level 2x coarser)."""
        factor = 2 ** level
        return VoxelSize(self.x * factor, self.y * factor, self.z * factor)


@dataclass
class IMSMetadata:
    voxel_size: VoxelSize
    shape_level0: tuple          # (Z, Y, X) logical dimensions from metadata
    n_channels: int
    n_timepoints: int
    n_resolution_levels: int
    channel_names: list[str] = field(default_factory=list)
    channel_colors: list[str] = field(default_factory=list)
    file_path: Path = None
    _hdf5_shape_level0: tuple = None  # raw HDF5 shape (may be padded)


class IMSReader:
    """
    Lazy reader for Imaris .IMS files.

    Usage:
        reader = IMSReader("round1.ims")
        # Read DAPI channel at lowest resolution for fast registration
        dapi_coarse = reader.get_channel(channel=0, level=reader.coarsest_level)
        # Read at full resolution
        dapi_full = reader.get_channel(channel=0, level=0)
        # Read a 3D sub-region (Z1:Z2, Y1:Y2, X1:X2)
        patch = reader.get_patch(channel=0, level=0,
                                 z=(50,150), y=(200,400), x=(200,400))
    """

    def __init__(self, path: str | Path, timepoint: int = 0):
        self.path = Path(path)
        self.timepoint = timepoint
        self._h5 = h5py.File(self.path, "r")
        self.metadata = self._parse_metadata()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @property
    def n_channels(self) -> int:
        return self.metadata.n_channels

    @property
    def n_levels(self) -> int:
        return self.metadata.n_resolution_levels

    @property
    def coarsest_level(self) -> int:
        return self.metadata.n_resolution_levels - 1

    @property
    def voxel_size(self) -> VoxelSize:
        return self.metadata.voxel_size

    def shape_at_level(self, level: int) -> tuple:
        """Return (Z, Y, X) logical shape at a given pyramid level."""
        return self._logical_shape_at_level(level)

    def _logical_shape_at_level(self, level: int) -> tuple:
        """Compute logical (non-padded) shape at a pyramid level.

        Walks the pyramid level by level and snaps each per-axis
        downsampling step to the factors Imaris actually uses ({1, 2}).
        Raw HDF5 shape ratios are NOT reliable here: datasets may be
        chunk-padded DIFFERENTLY at each level (e.g. logical Z=9 stored
        as 12 slices at level 0 but 16 at level 2), which previously
        inflated the inferred logical shape and misreported the voxel
        size at the affected levels.
        """
        logical0 = self.metadata.shape_level0
        if level == 0:
            return logical0
        prev = self.metadata._hdf5_shape_level0
        cumulative = [1, 1, 1]
        for lvl in range(1, level + 1):
            cur = self.shape_at_level_internal(lvl)
            for axis in range(3):
                ratio = prev[axis] / max(cur[axis], 1)
                cumulative[axis] *= 2 if ratio > 1.5 else 1
            prev = cur
        return tuple(
            max(1, -(-log0 // c))          # ceil division
            for log0, c in zip(logical0, cumulative)
        )

    def voxel_size_at_level(self, level: int) -> VoxelSize:
        """
        Compute true voxel size at a pyramid level from actual shapes.

        IMS pyramids don't downsample all axes uniformly (Z often stays
        constant at coarser XY levels), so 2^level scaling is wrong.
        Instead: voxel_at_level = physical_extent / shape_at_level.
        """
        shape0 = self.metadata.shape_level0  # (Z, Y, X) at level 0
        vs0 = self.metadata.voxel_size
        extent = (shape0[0] * vs0.z, shape0[1] * vs0.y, shape0[2] * vs0.x)

        shape_l = self.shape_at_level(level)
        return VoxelSize(
            x=extent[2] / shape_l[2],
            y=extent[1] / shape_l[1],
            z=extent[0] / shape_l[0],
        )

    def get_channel(
        self,
        channel: int,
        level: int = 0,
        dtype: np.dtype = np.float32,
    ) -> np.ndarray:
        """
        Load an entire channel at the specified pyramid level.

        Parameters
        ----------
        channel : int
            Channel index (0-based).
        level : int
            Pyramid level (0 = full resolution, higher = coarser).
        dtype : np.dtype
            Output dtype (default float32 for registration algorithms).

        Returns
        -------
        np.ndarray  shape (Z, Y, X)
        """
        ds = self._get_dataset(channel=channel, level=level)
        data = ds[:]

        # Crop Imaris padding to logical dimensions
        logical = self._logical_shape_at_level(level)
        if data.shape != logical:
            data = data[:logical[0], :logical[1], :logical[2]]

        logger.info(
            f"Loaded channel {channel} level {level}: shape={data.shape} "
            f"dtype={data.dtype} -> {dtype}"
        )
        return data.astype(dtype)

    def get_patch(
        self,
        channel: int,
        level: int,
        z: tuple[int, int],
        y: tuple[int, int],
        x: tuple[int, int],
        dtype: np.dtype = np.float32,
    ) -> np.ndarray:
        """
        Load a 3D sub-region without reading the full volume into memory.
        Coordinate ranges are (inclusive_start, exclusive_end).
        """
        ds = self._get_dataset(channel=channel, level=level)
        data = ds[z[0]:z[1], y[0]:y[1], x[0]:x[1]]
        return data.astype(dtype)

    def get_all_channels(self, level: int = 0, dtype=np.float32) -> np.ndarray:
        """
        Load all channels at the given level.
        Returns shape (C, Z, Y, X).
        """
        channels = [self.get_channel(c, level, dtype) for c in range(self.n_channels)]
        return np.stack(channels, axis=0)

    def find_nuclear_channel(
        self, keywords=("dapi", "hoechst", "draq5", "nuclear")
    ) -> int:
        """
        Attempt to auto-detect the nuclear stain channel by name.
        Falls back to channel 0 if not found.
        """
        for i, name in enumerate(self.metadata.channel_names):
            if any(kw in name.lower() for kw in keywords):
                logger.info(f"Auto-detected nuclear channel: {i} ('{name}')")
                return i
        logger.warning(
            "Could not auto-detect nuclear channel, defaulting to channel 0."
        )
        return 0

    def close(self):
        self._h5.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _get_dataset(self, channel: int, level: int) -> h5py.Dataset:
        tp = f"TimePoint {self.timepoint}"
        rl = f"ResolutionLevel {level}"
        ch = f"Channel {channel}"
        path = f"DataSet/{rl}/{tp}/{ch}/Data"
        try:
            return self._h5[path]
        except KeyError:
            raise KeyError(
                f"Dataset not found: {path}\n"
                f"Available keys under DataSet: {list(self._h5['DataSet'].keys())}"
            )

    def _parse_metadata(self) -> IMSMetadata:
        info = self._h5["DataSetInfo"]["Image"].attrs

        def _decode(v):
            """HDF5 attrs may be bytes, str, or numpy array of bytes."""
            if isinstance(v, bytes):
                return v.decode()
            if isinstance(v, np.ndarray):
                # Character array: [b'0', b'.', b'0', ...] -> "0.000..."
                return b"".join(v.flat).decode().strip("\x00")
            if isinstance(v, np.void):
                return v.tobytes().decode().strip("\x00")
            return str(v)

        # Voxel sizes stored as ExtMin/ExtMax + image dimensions
        try:
            ex_min = [float(_decode(info[f"ExtMin{i}"])) for i in range(3)]
            ex_max = [float(_decode(info[f"ExtMax{i}"])) for i in range(3)]
            nx = int(_decode(info["X"]))
            ny = int(_decode(info["Y"]))
            nz = int(_decode(info["Z"]))
            vx = (ex_max[0] - ex_min[0]) / nx
            vy = (ex_max[1] - ex_min[1]) / ny
            vz = (ex_max[2] - ex_min[2]) / nz
            voxel_size = VoxelSize(x=vx, y=vy, z=vz)
        except Exception as e:
            logger.warning(
                f"Could not parse voxel size ({e}), defaulting to 1 um isotropic."
            )
            voxel_size = VoxelSize(1.0, 1.0, 1.0)
            nx, ny, nz = 1, 1, 1

        # Count channels and timepoints
        ds = self._h5["DataSet"]
        n_levels = len([k for k in ds.keys() if k.startswith("ResolutionLevel")])
        tp0 = ds["ResolutionLevel 0"]
        n_timepoints = len([k for k in tp0.keys() if k.startswith("TimePoint")])
        n_channels = len(
            [k for k in tp0["TimePoint 0"].keys() if k.startswith("Channel")]
        )

        # Channel metadata
        channel_names, channel_colors = [], []
        for c in range(n_channels):
            key = f"Channel {c}"
            if "DataSetInfo" in self._h5 and key in self._h5["DataSetInfo"]:
                ch_info = self._h5["DataSetInfo"][key].attrs
                name = _decode(ch_info.get("Name", f"Channel{c}"))
                color = _decode(ch_info.get("Color", "1 1 1"))
            else:
                name, color = f"Channel{c}", "1 1 1"
            channel_names.append(name)
            channel_colors.append(color)

        # Logical shape from metadata vs raw HDF5 shape (Imaris may pad)
        hdf5_shape = self.shape_at_level_internal(level=0)
        logical_shape = (nz, ny, nx)  # from Image/Z, Image/Y, Image/X

        if hdf5_shape != logical_shape:
            logger.info(
                f"IMS padding detected: HDF5={hdf5_shape} vs "
                f"logical={logical_shape} -- will crop on read"
            )

        logger.info(
            f"IMS: {self.path.name} | "
            f"Shape={logical_shape} | Voxel={voxel_size} um | "
            f"Channels={channel_names} | Levels={n_levels}"
        )

        return IMSMetadata(
            voxel_size=voxel_size,
            shape_level0=logical_shape,
            _hdf5_shape_level0=hdf5_shape,
            n_channels=n_channels,
            n_timepoints=n_timepoints,
            n_resolution_levels=n_levels,
            channel_names=channel_names,
            channel_colors=channel_colors,
            file_path=self.path,
        )

    def shape_at_level_internal(self, level: int) -> tuple:
        ds = self._h5[
            f"DataSet/ResolutionLevel {level}/TimePoint 0/Channel 0/Data"
        ]
        return tuple(ds.shape)


def load_nuclear_channel(
    ims_path: str | Path, level: int = 0
) -> tuple[np.ndarray, VoxelSize]:
    """
    Convenience function: open IMS, auto-detect nuclear channel,
    return volume + voxel size.
    """
    with IMSReader(ims_path) as reader:
        ch = reader.find_nuclear_channel()
        vol = reader.get_channel(ch, level=level)
        vs = reader.voxel_size.at_level(level)
    return vol, vs
