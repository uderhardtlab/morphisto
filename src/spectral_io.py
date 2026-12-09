"""
src/spectral_io.py
Imaris (.ims / HDF5) I/O utilities for spectral unmixing.
"""

from __future__ import annotations
from pathlib import Path
import h5py
import numpy as np
import dask.array as da
from dask import delayed


# -- helpers -------------------------------------------------------------------

def _tp_path(resolution_level: int, timepoint: int) -> str:
    return f"DataSet/ResolutionLevel {resolution_level}/TimePoint {timepoint}"


def _decode_attr(v) -> str:
    """Decode an HDF5 attribute to a Python string."""
    if isinstance(v, bytes):
        return v.decode()
    if isinstance(v, np.ndarray):
        return b"".join(v.flat).decode().strip("\x00")
    if isinstance(v, np.void):
        return v.tobytes().decode().strip("\x00")
    return str(v)


def _true_image_size(f: h5py.File) -> tuple[int, int, int] | None:
    """Read true (X, Y, Z) pixel counts from DataSetInfo/Image.

    IMS HDF5 Data arrays are padded to tile boundaries; these
    attributes give the real, unpadded image dimensions at level 0.
    Returns None if the attributes are missing.
    """
    try:
        info = f["DataSetInfo"]["Image"].attrs
        nx = int(_decode_attr(info["X"]))
        ny = int(_decode_attr(info["Y"]))
        nz = int(_decode_attr(info["Z"]))
        return nx, ny, nz
    except Exception:
        return None


def _true_shape_at_level(
    f: h5py.File, resolution_level: int, timepoint: int,
) -> tuple[int, int, int]:
    """Return (Z, Y, X) image size, unpadded.

    For level 0 uses DataSetInfo attributes. For higher levels
    the Data array shape is typically correct (Imaris only pads
    level 0), but we cap it to the level-0 true size scaled down.
    """
    data_shape = f[_tp_path(resolution_level, timepoint)][
        "Channel 0"]["Data"].shape  # (Z, Y, X) -- may be padded

    true_xyz = _true_image_size(f)
    if true_xyz is None:
        return data_shape

    nx0, ny0, nz0 = true_xyz

    if resolution_level == 0:
        return (nz0, ny0, nx0)

    # For pyramid levels: read level-0 data shape to compute the
    # downsampling factor per axis, then scale the true size.
    l0_shape = f[_tp_path(0, timepoint)]["Channel 0"]["Data"].shape
    factors = [
        max(l0_shape[d] / data_shape[d], 1.0) for d in range(3)
    ]
    true_zyx = (nz0, ny0, nx0)
    scaled = tuple(
        min(int(round(true_zyx[d] / factors[d])), data_shape[d])
        for d in range(3)
    )
    return scaled


def _voxel_size_from_file(f: h5py.File, shape_zyx: tuple) -> list[float] | None:
    """[dz, dy, dx] in um from DataSetInfo, or None when it cannot be read."""
    try:
        info = f["DataSetInfo"]["Image"].attrs
        ext = [
            float(_decode_attr(info[f"ExtMax{i}"]))
            - float(_decode_attr(info[f"ExtMin{i}"]))
            for i in range(3)
        ]
        return [
            ext[2] / shape_zyx[0],
            ext[1] / shape_zyx[1],
            ext[0] / shape_zyx[2],
        ]
    except Exception:
        return None


def _parse_voxel_size(f: h5py.File, shape_zyx: tuple) -> list[float]:
    """Return [dz, dy, dx] in um from DataSetInfo; falls back to [1,1,1]."""
    voxel = _voxel_size_from_file(f, shape_zyx)
    return voxel if voxel is not None else [1.0, 1.0, 1.0]


# -- public API ----------------------------------------------------------------

def inspect(path: Path, resolution_level: int = 0, timepoint: int = 0) -> dict:
    """Return metadata dict without loading pixel data.

    ``voxel_um`` is the voxel size at *resolution_level* ([1, 1, 1] when the
    file has none); ``voxel_from_file`` tells whether it came from the file.
    """
    with h5py.File(path, "r") as f:
        tp = f[_tp_path(resolution_level, timepoint)]
        n_ch = len(tp)
        shape = _true_shape_at_level(f, resolution_level, timepoint)
        dtype = tp["Channel 0"]["Data"].dtype
        n_lvl = len(f["DataSet"])
        voxel_file = _voxel_size_from_file(f, shape)
        voxel = voxel_file if voxel_file is not None else [1.0, 1.0, 1.0]
        ch_names_raw = []
        for i in range(n_ch):
            try:
                raw = f["DataSetInfo"][f"Channel {i}"].attrs["Name"]
                ch_names_raw.append(raw.tobytes().decode().strip())
            except Exception:
                ch_names_raw.append(f"Ch{i}")
    return dict(
        path=path, n_levels=n_lvl, n_channels=n_ch,
        shape_zyx=shape, dtype=dtype, voxel_um=voxel,
        voxel_from_file=voxel_file is not None and all(v > 0 for v in voxel_file),
        channel_names_ims=ch_names_raw,
    )


def preview_level(
    path: Path,
    timepoint: int = 0,
    max_bytes: int = 4_000_000_000,
) -> int:
    """Return the finest pyramid level whose full volume fits ``max_bytes``.

    Used to pick a small in-RAM representative of a volume too large to load at
    full resolution -- for display-range estimation and MIP previews.  Levels
    are searched finest (0) first; the coarsest level is returned if none fit.

    Parameters
    ----------
    path : Path
        IMS file.
    timepoint : int
        Timepoint index.
    max_bytes : int
        Byte budget for the full ``(C, Z, Y, X)`` volume at the chosen level.

    Returns
    -------
    int
        Resolution level index.
    """
    with h5py.File(path, "r") as f:
        n_lvl = len(f["DataSet"])
        tp = f[_tp_path(0, timepoint)]
        n_ch = len(tp)
        itemsize = tp["Channel 0"]["Data"].dtype.itemsize
        for lvl in range(n_lvl):
            Z, Y, X = _true_shape_at_level(f, lvl, timepoint)
            if n_ch * Z * Y * X * itemsize <= max_bytes:
                return lvl
    return n_lvl - 1


def load_dask(
    path: Path,
    resolution_level: int = 0,
    timepoint: int = 0,
    chunk_z: int = 16,
) -> da.Array:
    """
    Return lazy (C, Z, Y, X) Dask array cropped to true image size.

    Each delayed task opens its own HDF5 handle (required for
    thread-safety with h5py).  Reads are coalesced into Z-slabs
    of *chunk_z* slices.  The HDF5 Data arrays may be padded to
    tile boundaries; this function crops to the real extent.
    """
    with h5py.File(path, "r") as f:
        tp = f[_tp_path(resolution_level, timepoint)]
        n_ch = len(tp)
        data_shape = tp["Channel 0"]["Data"].shape  # padded (Z, Y, X)
        dtype = tp["Channel 0"]["Data"].dtype
        true_shape = _true_shape_at_level(f, resolution_level, timepoint)

    Zd, Yd, Xd = data_shape
    Z, Y, X = true_shape
    z_edges = list(range(0, Z, chunk_z)) + [Z]
    path_str = str(path)
    tp_key = _tp_path(resolution_level, timepoint)

    def _slab(ch: int, z0: int, z1: int) -> np.ndarray:
        with h5py.File(path_str, "r") as f:
            return f[tp_key][f"Channel {ch}"]["Data"][z0:z1, :Y, :X]

    channels = []
    for ch in range(n_ch):
        slabs = [
            da.from_delayed(
                delayed(_slab)(ch, z_edges[i], z_edges[i + 1]),
                shape=(z_edges[i + 1] - z_edges[i], Y, X),
                dtype=dtype,
            )
            for i in range(len(z_edges) - 1)
        ]
        channels.append(da.concatenate(slabs, axis=0))

    return da.stack(channels, axis=0)  # (C, Z, Y, X)


def load_mips(volume: da.Array) -> np.ndarray:
    """
    Compute (C, Y, X) max-intensity projections.

    Uses a single Dask graph for all channels instead of
    computing one channel at a time.
    """
    return volume.max(axis=1).compute()  # (C, Y, X)
