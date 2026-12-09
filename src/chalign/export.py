"""
src/chalign/export.py
Aligned multi-channel ``.ims``: every moving channel streamed through its
field onto the reference grid, plus a sidecar describing the transforms.

Output space is the reference file's grid at a chosen pyramid level (level 0
= full resolution), optionally cropped to a box.  Channels without a field are
copied through unchanged; channels with one are resampled: output voxel ``x``
takes the source value at ``x + u(x)`` (trilinear, or cubic), zero outside the
source data.  Any source channel can take any channel's field -- a derived
channel (an ilastik probability map of channel 2, say) must use the field of
the channel it was computed from.

Streaming
---------
``ims_writer.write_ims_streamed`` pulls one Z-slab at a time.  Per slab:

* the displacement is evaluated on planes ``field_step_um`` apart (always the
  slab's first and last; every ``field_step_um`` in y and x, upsampled by two
  sparse linear-interpolation matrices) and interpolated linearly in z
  between them -- for a field on a 400 um lattice a 16-slice slab needs just
  its two end planes;
* the source rows the slab maps to (plus margins) are read once, then the
  interpolation runs over row bands in a thread pool on that in-memory array.

HDF5 handles are opened once, in the calling thread, and only datasets are
read through them afterwards: opening or closing files from the writer's
prefetch thread while it writes breaks HDF5's API context (see
``fusion_pipeline.fuse_channels_to_ims``).
"""

from __future__ import annotations

import json
import os
import platform
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

import h5py
import numpy as np
from scipy import ndimage, sparse

import fusion_pipeline as fp
from ims_writer import ImsGeometry, read_geometry, write_ims_streamed

from . import interp
from .field import SplineField
from .h5read import ChunkCache, ChunkReader

SIDECAR_SUFFIX = ".chalign.json"


@dataclass
class ExportChannel:
    """One output channel.

    Attributes
    ----------
    channel : int
        Source channel index in the input file.
    field : SplineField or None
        Transform onto the reference grid; ``None`` copies the channel through.
    name : str
        Output channel name (blank = source name).
    field_of : int or None
        Which channel's field this is (recorded in the sidecar).
    """

    channel: int
    field: SplineField | None = None
    name: str = ""
    field_of: int | None = None


def _interp_matrix(n_out: int, nodes: np.ndarray) -> sparse.csr_matrix:
    """(n_out, len(nodes)) linear interpolation from node positions (indices)."""
    x = np.arange(n_out, dtype=float)
    j = np.clip(np.searchsorted(nodes, x, side="right") - 1, 0, len(nodes) - 2)
    t = np.clip((x - nodes[j]) / np.maximum(nodes[j + 1] - nodes[j], 1e-9), 0.0, 1.0)
    rows = np.concatenate([np.arange(n_out), np.arange(n_out)])
    cols = np.concatenate([j, j + 1])
    vals = np.concatenate([1.0 - t, t])
    return sparse.csr_matrix((vals, (rows, cols)), shape=(n_out, len(nodes)))


def _nodes(n: int, step: int) -> np.ndarray:
    nodes = np.arange(0, n, max(step, 1), dtype=float)
    if nodes[-1] != n - 1:
        nodes = np.append(nodes, n - 1)
    if len(nodes) < 2:
        nodes = np.array([0.0, max(n - 1, 1)], float)
    return nodes


class _Warper:
    """Slab-wise resampling of one source channel through one field."""

    def __init__(self, dset, fld: SplineField, info: dict, lo: np.ndarray,
                 hi: np.ndarray, order: int, field_step_um: float,
                 pool: ThreadPoolExecutor, band_rows: int) -> None:
        self.dset = dset
        self.fld = fld
        self.voxel = np.asarray(info["voxel_um"], float)
        self.origin = np.asarray(info["origin_um"], float)
        self.full = np.asarray(info["shape_zyx"], int)
        self.lo, self.hi = lo, hi
        self.order = order
        self.pool = pool
        self.band = band_rows
        self.n_threads = getattr(pool, "_max_workers", None)
        ny, nx = int(hi[1] - lo[1]), int(hi[2] - lo[2])
        step = np.maximum(np.round(field_step_um / self.voxel).astype(int), 1)
        self.step_z = int(step[0])
        self.ny_nodes = _nodes(ny, int(step[1]))
        self.nx_nodes = _nodes(nx, int(step[2]))
        self.Wy = _interp_matrix(ny, self.ny_nodes)
        self.Wx = _interp_matrix(nx, self.nx_nodes)

    def displacement_plane(self, z_mid: float) -> np.ndarray:
        """(3, Y, X) displacement in voxels of the output region at one plane."""
        gy, gx = np.meshgrid(self.ny_nodes + self.lo[1], self.nx_nodes + self.lo[2],
                             indexing="ij")
        idx = np.stack([np.full(gy.size, z_mid), gy.ravel(), gx.ravel()], 1)
        pts = self.origin + idx * self.voxel
        coarse = np.asarray(self.fld(pts), float).reshape(*gy.shape, 3)
        dense = np.empty((3, len(self.Wy.indptr) - 1, len(self.Wx.indptr) - 1), np.float32)
        for k in range(3):
            dense[k] = (self.Wy @ (self.Wx @ coarse[..., k].T).T) / self.voxel[k]
        return dense

    def slab(self, z0: int, z1: int) -> np.ndarray:
        """Output slab ``[z0, z1)`` (indices relative to the region) as float32.

        The displacement is evaluated on planes ``field_step_um`` apart in z
        (always the slab's first and last) and interpolated linearly between
        them; for a field on a 400 um lattice a 16-slice slab needs only its
        two end planes.
        """
        lo, hi = self.lo, self.hi
        ny, nx = int(hi[1] - lo[1]), int(hi[2] - lo[2])
        n = z1 - z0
        zn = _nodes(n, self.step_z)
        D = np.stack([self.displacement_plane(lo[0] + z0 + z) for z in zn])   # (nn, 3, Y, X)
        margin = 2 + (self.order > 1)
        dmin = D.min(axis=(0, 2, 3))
        dmax = D.max(axis=(0, 2, 3))
        src_lo = (np.array([lo[0] + z0, lo[1], lo[2]]) + np.floor(dmin)).astype(int) - margin
        src_hi = (np.array([lo[0] + z1, lo[1] + ny, lo[2] + nx]) + np.ceil(dmax)).astype(int) \
            + margin
        src_lo = np.clip(src_lo, 0, self.full)
        src_hi = np.clip(src_hi, 0, self.full)
        out = np.zeros((n, ny, nx), np.float32)
        if (src_hi <= src_lo).any():
            return out
        src = self.dset.read(src_lo, src_hi, self.pool)
        if self.order > 1:
            src = ndimage.spline_filter(src.astype(np.float32), order=self.order)
        base = np.array([lo[0] + z0, lo[1], lo[2]], float) - src_lo
        if self.order == 1 and interp.HAS_NUMBA:
            # numba kernel: coordinates computed on the fly, all cores
            interp.set_threads(self.n_threads)
            return interp.slab(src, D, zn, base, n)
        planes = np.arange(n, dtype=np.float32)
        j = np.clip(np.searchsorted(zn, planes, side="right") - 1, 0, len(zn) - 2)
        t = ((planes - zn[j]) / np.maximum(zn[j + 1] - zn[j], 1e-9)).astype(np.float32)
        t = t[:, None, None]
        cols = np.arange(nx, dtype=np.float32)

        def band(y0: int) -> None:
            y1 = min(y0 + self.band, ny)
            rows = np.arange(y0, y1, dtype=np.float32)[:, None]
            Db = D[:, :, y0:y1]
            dd = [Db[j, k] * (1.0 - t) + Db[j + 1, k] * t for k in range(3)]
            cz = dd[0] + (base[0] + planes)[:, None, None]
            cy = dd[1] + (rows + base[1])[None]
            cx = dd[2] + (cols[None, :] + base[2])[None]
            out[:, y0:y1] = ndimage.map_coordinates(
                src, np.stack([cz, cy, cx]), output=np.float32, order=self.order,
                mode="constant", cval=0.0, prefilter=False)

        list(self.pool.map(band, range(0, ny, self.band)))
        return out


def output_geometry(src_path: Path, level: int, lo: np.ndarray, hi: np.ndarray) -> ImsGeometry:
    """Geometry of the output region: the level's voxels, the box's extents."""
    g0 = read_geometry(src_path)
    info = fp.list_levels(src_path, 0)[level]
    voxel = np.asarray(info["voxel_um"], float)                       # z, y, x
    ext_min = np.asarray(g0.ext_min, float)                           # x, y, z
    lo_xyz = lo[::-1].astype(float)
    n_xyz = (hi - lo)[::-1].astype(float)
    new_min = ext_min + lo_xyz * voxel[::-1]
    new_max = new_min + n_xyz * voxel[::-1]
    return ImsGeometry(shape_zyx=tuple(int(v) for v in hi - lo), voxel_um=voxel.tolist(),
                       ext_min=new_min.tolist(), ext_max=new_max.tolist(), unit=g0.unit)


def export_aligned(
    src_path: str | Path,
    out_path: str | Path,
    channels: Sequence[ExportChannel],
    level: int = 0,
    roi_idx: tuple[Sequence[int], Sequence[int]] | None = None,
    order: int = 1,
    field_step_um: float = 40.0,
    slab_z: int = 16,
    n_threads: int | None = None,
    progress: Callable[[int, int], None] | None = None,
    sidecar: dict | None = None,
) -> Path:
    """Write the aligned channels of one file as a new multi-channel ``.ims``.

    Parameters
    ----------
    src_path : path
        The source ``.ims`` (reference and moving channels live in it).
    out_path : path
        Destination ``.ims``; a ``<name>.chalign.json`` sidecar is written
        next to it.
    channels : sequence of ExportChannel
        Output channels in order.
    level : int
        Pyramid level of the output grid (0 = full resolution).
    roi_idx : (lo, hi), optional
        Box of the level grid to export (z, y, x indices), default whole.
    order : int
        Interpolation order: 1 (trilinear, default) or 3 (cubic).
    field_step_um : float
        Spacing at which the field is evaluated before interpolation.
    slab_z : int
        Z-slices per streamed slab.
    n_threads : int, optional
        Threads for interpolation and compression (default min(32, CPUs)).
    progress : callable, optional
        ``progress(done, total)`` from the writer.
    sidecar : dict, optional
        Extra metadata merged into the sidecar (reference channel, results
        folder, ...).

    Returns
    -------
    Path of the written ``.ims``.
    """
    src_path, out_path = Path(src_path), Path(out_path)
    channels = list(channels)
    if not channels:
        raise ValueError("no channels to export")
    if out_path.resolve() == src_path.resolve():
        raise ValueError("the output must not overwrite the source file")
    levels = fp.list_levels(src_path, 0)
    if level >= len(levels):
        raise ValueError(f"{src_path.name} has no level {level}")
    info = levels[level]
    full = np.asarray(info["shape_zyx"], int)
    lo = np.zeros(3, int) if roi_idx is None else np.clip(np.asarray(roi_idx[0], int), 0, full)
    hi = full.copy() if roi_idx is None else np.clip(np.asarray(roi_idx[1], int), lo + 1, full)
    nz, ny, nx = (int(v) for v in hi - lo)
    g0 = read_geometry(src_path)

    with h5py.File(str(src_path), "r") as f:
        # chunk readers: raw chunks fetched in the reading thread, inflated in
        # the pool (h5py would inflate them one by one under its lock)
        # Slabs (16 planes) are thinner than the source chunks (typically
        # 64): without a cache every chunk row would be inflated once per slab
        # touching it.  Two chunk rows per channel stay cached (<= 8 GB).
        probe = f[fp._data_path(level, channels[0].channel)]
        cz, cy, cx = probe.chunks or probe.shape
        row_bytes = (-(-int(full[1]) // cy) * -(-int(full[2]) // cx) * cz * cy * cx
                     * probe.dtype.itemsize)
        cache = ChunkCache(int(min(8 * 1024 ** 3,
                                   2.2 * row_bytes * len({c.channel for c in channels}))))
        dsets = {c.channel: ChunkReader(f[fp._data_path(level, c.channel)], full, cache,
                                        key=c.channel)
                 for c in channels}
        dtypes = {k: d.dtype for k, d in dsets.items()}
        out_dtype = np.dtype(np.uint8) if all(t == np.uint8 for t in dtypes.values()) \
            else np.dtype(np.float32) if any(t == np.float32 for t in dtypes.values()) \
            else np.dtype(np.uint16)
        n_threads = n_threads or min(32, os.cpu_count() or 1)
        pool = ThreadPoolExecutor(max_workers=n_threads)
        warpers = {i: _Warper(dsets[c.channel], c.field, info, lo, hi, order, field_step_um,
                              pool, band_rows=max(8, ny // (2 * n_threads)))
                   for i, c in enumerate(channels) if c.field is not None}

        def convert(arr: np.ndarray, src_dtype: np.dtype) -> np.ndarray:
            if out_dtype == np.float32:
                return arr.astype(np.float32)
            a = arr.astype(np.float32)
            if out_dtype == np.uint16 and src_dtype == np.uint8:
                a *= 257.0
            top = 255.0 if out_dtype == np.uint8 else 65535.0
            return np.clip(np.rint(a), 0, top).astype(out_dtype)

        def read_slab(c: int, z0: int, z1: int) -> np.ndarray:
            spec = channels[c]
            if spec.field is None:
                arr = dsets[spec.channel].read((lo[0] + z0, lo[1], lo[2]),
                                               (lo[0] + z1, hi[1], hi[2]), pool)
                if arr.dtype == out_dtype:
                    return arr
                return convert(arr, dtypes[spec.channel])
            return convert(warpers[c].slab(z0, z1), dtypes[spec.channel])

        names = [c.name or g0.channel_names[c.channel] for c in channels]
        colors = [tuple(g0.channel_colors[c.channel]) for c in channels]
        descr = []
        for c in channels:
            if c.field is None:
                descr.append("chalign: copied through (reference grid)")
            else:
                src = f"ch{c.field_of}" if c.field_of is not None else "its own"
                descr.append(f"chalign: resampled through the field of {src} "
                             f"(order {order})")
        t0 = time.time()
        try:
            write_ims_streamed(out_path, (len(channels), nz, ny, nx), out_dtype, read_slab,
                               geometry=output_geometry(src_path, level, lo, hi),
                               channel_names=names, channel_colors=colors,
                               channel_descriptions=descr, shuffle=True, slab_z=slab_z,
                               progress=progress, n_threads=n_threads)
        finally:
            pool.shutdown(wait=True)
    meta = {
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "seconds": round(time.time() - t0, 1),
        "source": str(src_path),
        "output": str(out_path),
        "level": int(level),
        "roi_idx": {"lo": lo.tolist(), "hi": hi.tolist()},
        "dtype": str(out_dtype),
        "order": int(order),
        "field_step_um": float(field_step_um),
        "convention": "output voxel x takes the source value at x + u(x); um, (z, y, x), "
                      "frame of fusion_pipeline (centre of the first level-0 voxel = 0)",
        "channels": [{"output_index": i, "name": names[i], "source_channel": c.channel,
                      "field_of": c.field_of,
                      "field": c.field.to_dict() if c.field is not None else None}
                     for i, c in enumerate(channels)],
        "machine": platform.node(),
        **(sidecar or {}),
    }
    sidecar_path(out_path).write_text(json.dumps(meta, indent=1, default=str),
                                      encoding="utf-8")
    return out_path


def sidecar_path(out_path: str | Path) -> Path:
    p = Path(out_path)
    return p.with_name(p.stem + SIDECAR_SUFFIX)


def load_fields(sidecar: str | Path) -> dict[int, SplineField | None]:
    """``{output channel index: field or None}`` from an export sidecar."""
    meta = json.loads(Path(sidecar).read_text(encoding="utf-8"))
    return {int(c["output_index"]): (SplineField.from_dict(c["field"]) if c["field"] else None)
            for c in meta["channels"]}
