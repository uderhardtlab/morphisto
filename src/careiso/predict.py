"""Two-rotation restoration, tile by tile, and the streamed output files.

A restored channel is upsampled along Z onto the output grid
(``geometry.resample_z``), normalised, and predicted twice by the 2D network:
as XZ planes (fixed y) and as YZ planes (fixed x).  The two means, mapped back
to input units, are combined by the geometric mean
``sqrt(max(u_xz, 0) max(u_yz, 0))``; the Laplace scale
``(b_xz + b_yz) / 2 (p_high - p_low)`` and the disagreement ``|u_xz - u_yz|``
are its QC maps.

The volume is cut into (y, x) tiles spanning all of Z.  A tile is read with a
halo of context (``model.halo``) whose start is moved down onto the pooling
grid of the whole image, so every pixel sits at the same phase of the U-Net's
pooling windows as in the untiled prediction, and the result is cropped to the
core: tiled equals untiled.

Results go to disk-backed temporaries (``np.memmap``) in a private folder next
to the output.  ``ims_writer.write_ims_streamed`` then reads them slab by slab
into ``<out>.part``, renamed onto the output only when complete; a failed run
removes the partial files and the folder.  The writer reads slabs on a worker
thread, so its callback touches only the temporaries: every source read (and
every ``h5py`` access of this module) happens in the calling thread.  Frames:
um, axes (z, y, x).
"""

from __future__ import annotations

import gc
import math
import os
import shutil
import threading
import time
import traceback
import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import psutil
import torch

from careiso import CareIsoError
from careiso.geometry import Tile, ZGrid, output_geometry, plan_tiles, resample_z
from careiso.model import CareUNet, NetConfig, halo, plane_batch, predict_planes
from careiso.noise import Normalization
from careiso.source import Source
from ims_writer import write_ims_streamed

GB = 1e9
# RAM kept free on top of the planned peak (spec 4.3)
RAM_RESERVE_GB = 8.0
# file bytes per level-0 byte at most: the pyramid (1/7 for 2x2x2 pooling) and
# the container, no compression credit
DISK_OVERHEAD = 1.15
# share of level 0 the writer's level-1 array takes (2 x 2 x 2 pooling)
LEVEL1_SHARE = 1 / 8
# Z planes per slab handed to the writer
SLAB_Z = 16
# a QC map is stored as value x dtype_max / max(QC_PERCENTILE of the map, QC_FLOOR)
QC_PERCENTILE = 99.9
QC_FLOOR = 1e-6
# voxels sampled (whole Z planes, evenly spaced) for that percentile
QC_SAMPLE_VOXELS = 1 << 24
# relative difference between the grid's and the source's Z step taken as equal
DZ_TOLERANCE = 1e-3
# removal of a temporary on Windows waits for the last mapping to be released
REMOVE_ATTEMPTS = 25
REMOVE_WAIT_S = 0.2
TMP_PREFIX = ".careiso_tmp_"
PART_SUFFIX = ".part"


class RunError(CareIsoError):
    """A restoration run cannot start or did not finish."""


@dataclass(frozen=True)
class ChannelJob:
    """What happens to one channel of a run.

    Attributes
    ----------
    index : int
        Channel of the source.
    net : CareUNet or None
        The channel's network on the run's device; ``None``: linear Z
        interpolation only.
    norm : Normalization or None
        The channel's normalisation; required with a network.
    """

    index: int
    net: CareUNet | None
    norm: Normalization | None


@dataclass(frozen=True, eq=False)
class Restored:
    """Restoration of a block's core, float32 in input units, ``(n_out, y, x)``.

    The arrays may be transposed views of the prediction buffers (not
    C-contiguous).

    Attributes
    ----------
    mean : np.ndarray
        Geometric mean of the two rotations.
    scale : np.ndarray
        Mean Laplace scale of the two rotations.
    disagreement : np.ndarray
        ``|u_xz - u_yz|``.
    """

    mean: np.ndarray
    scale: np.ndarray
    disagreement: np.ndarray


@dataclass(frozen=True)
class RunPlan:
    """Size, memory and disk plan of a run (spec 4.3).

    Attributes
    ----------
    tile : int
        Edge of a core tile in pixels.
    halo : int
        Context pixels read around a core.
    n_tiles : int
        Tiles per channel.
    ram_gb : float
        Planned peak RAM without the reserve.
    disk_gb : float
        Temporaries plus the output files.
    free_ram_gb, free_disk_gb : float
        Available RAM and free disk in the results folder when planned.
    seconds_estimate : float or None
        Restoration time from a measured throughput, if one was given.
    fits : bool
        ``ram_gb + RAM_RESERVE_GB <= free_ram_gb`` and ``disk_gb <=
        free_disk_gb``.
    line : str
        One-line summary; ends with ``" -- does not fit: ..."`` when it does
        not fit.
    """

    tile: int
    halo: int
    n_tiles: int
    ram_gb: float
    disk_gb: float
    free_ram_gb: float
    free_disk_gb: float
    seconds_estimate: float | None
    fits: bool
    line: str


@dataclass(frozen=True)
class RunResult:
    """Outcome of :func:`run_restore`.

    Attributes
    ----------
    out_path : Path
        The restored file.
    qc_path : Path or None
        The QC file, if one was asked for.
    seconds : float
        Wall time of the run.
    clipped : dict
        Per source channel the fractions of voxels below and above the dtype
        range before clipping, ``(low, high)``.
    measures : dict
        Per restored source channel the dict returned by ``measure`` (empty
        without one).
    qc_scales : dict
        Per QC channel name the factor its float32 map was multiplied by.
    removed : tuple of str
        Temporary folders of killed runs removed before this one.
    """

    out_path: Path
    qc_path: Path | None
    seconds: float
    clipped: dict[int, tuple[float, float]]
    measures: dict[int, dict]
    qc_scales: dict[str, float]
    removed: tuple[str, ...] = ()


# ----------------------------------------------------------------------------
# Restoration of one block
# ----------------------------------------------------------------------------


def _padded(n: int, pad: int, multiple: int) -> int:
    """Side of a plane in ``predict_planes``: ``n + 2 pad`` up to the multiple."""
    return -(-(n + 2 * pad) // multiple) * multiple


def _batch(net: CareUNet, h: int, w: int, pad: int, device: torch.device) -> int:
    """Planes per forward pass for ``h x w`` planes padded by ``pad``."""
    m = net.cfg.multiple
    return plane_batch(net.cfg, _padded(h, pad, m), _padded(w, pad, m), device)


def _normalised_upsampled(
    block: np.ndarray, norm: Normalization, grid: ZGrid
) -> np.ndarray:
    """``norm.forward(resample_z(block, grid))``, normalised plane by plane."""
    up = resample_z(block, grid)
    for j in range(up.shape[0]):  # in place: no second block-sized array
        up[j] = norm.forward(up[j])
    return up


def _core_inverse(norm: Normalization, mu: np.ndarray, lo: int, hi: int) -> np.ndarray:
    """``norm.inverse(mu[:, :, lo:hi])`` plane by plane (no full-size temporaries)."""
    out = np.empty((mu.shape[0], mu.shape[1], hi - lo), np.float32)
    for i in range(mu.shape[0]):
        out[i] = norm.inverse(mu[i, :, lo:hi])
    return out


def restore_block(
    net: CareUNet,
    block: np.ndarray,
    core: tuple[int, int, int, int],
    norm: Normalization,
    grid: ZGrid,
    device: torch.device,
) -> Restored:
    """Restore the core of a raw block by the two rotations.

    The block is upsampled along Z and normalised; the XZ planes of the core
    rows (over the whole block width) and then the YZ planes of the core
    columns (over the whole block height) go through ``predict_planes``, one
    call each, reflect-padded by ``halo(net.cfg)``; both are cropped to the
    core and combined in input units.

    Parameters
    ----------
    net : CareUNet
        On ``device``.
    block : np.ndarray
        Raw ``(grid.n_in, Yb, Xb)`` block, any dtype.
    core : tuple of int
        ``(y0, y1, x0, x1)`` in block coordinates.
    norm : Normalization
        Normalisation of the channel.
    grid : ZGrid
        Z grid of the stack.
    device : torch.device
        Where the network runs.

    Returns
    -------
    Restored
        ``(grid.n_out, y1 - y0, x1 - x0)`` maps.

    Raises
    ------
    RunError
        A block that is not 3-D or a core outside it.
    GridError
        A block whose plane count is not ``grid.n_in``.
    """
    block = np.asarray(block)
    if block.ndim != 3:
        raise RunError(f"block must be (z, y, x), got shape {block.shape}")
    _, yb, xb = block.shape
    y0, y1, x0, x1 = (int(v) for v in core)
    if not (0 <= y0 < y1 <= yb and 0 <= x0 < x1 <= xb):
        raise RunError(f"core {tuple(core)} does not lie inside the {yb} x {xb} block")
    pad = halo(net.cfg)
    n_out, rows, cols = grid.n_out, y1 - y0, x1 - x0
    up = _normalised_upsampled(block, norm, grid)  # (n_out, Yb, Xb)

    # XZ planes (rows, n_out, Xb); only their core stays, axes (rows, n_out, cols)
    mu, b = predict_planes(
        net,
        up[:, y0:y1, :].transpose(1, 0, 2),
        device,
        pad=pad,
        batch=_batch(net, n_out, xb, pad, device),
    )
    u_xz = _core_inverse(norm, mu, x0, x1)
    b_xz = b[:, :, x0:x1].copy()
    del mu, b

    # YZ planes (cols, n_out, Yb); their core has axes (cols, n_out, rows)
    mu, b = predict_planes(
        net,
        up[:, :, x0:x1].transpose(2, 0, 1),
        device,
        pad=pad,
        batch=_batch(net, n_out, yb, pad, device),
    )
    del up
    u_yz = _core_inverse(norm, mu, y0, y1).transpose(1, 2, 0)
    del mu

    # combined on (n_out, rows, cols) views; the XZ arrays become mean and scale
    scale = b_xz.transpose(1, 0, 2)
    np.add(scale, b[:, :, y0:y1].transpose(1, 2, 0), out=scale)
    del b
    scale *= np.float32(norm.span / 2)
    mean = u_xz.transpose(1, 0, 2)
    disagreement = np.empty((n_out, rows, cols), np.float32)
    np.subtract(mean, u_yz, out=disagreement)
    np.abs(disagreement, out=disagreement)
    np.maximum(mean, np.float32(0), out=mean)
    np.maximum(u_yz, np.float32(0), out=u_yz)
    mean *= u_yz
    np.sqrt(mean, out=mean)
    return Restored(mean, scale, disagreement)


def restore_array(
    vol: np.ndarray,
    net: CareUNet,
    norm: Normalization,
    grid: ZGrid,
    device: torch.device,
) -> Restored:
    """Restore a whole ``(grid.n_in, Y, X)`` volume as one block.

    Parameters
    ----------
    vol : np.ndarray
        Raw stack, any dtype.
    net, norm, grid, device :
        As in :func:`restore_block`.

    Returns
    -------
    Restored
        ``(grid.n_out, Y, X)`` maps.
    """
    vol = np.asarray(vol)
    if vol.ndim != 3:
        raise RunError(f"volume must be (z, y, x), got shape {vol.shape}")
    return restore_block(
        net, vol, (0, vol.shape[1], 0, vol.shape[2]), norm, grid, device
    )


def _read_box(
    tile: Tile, pad: int, multiple: int, ny: int, nx: int
) -> tuple[int, int, int, int]:
    """Block of a tile: the halo box with its start moved onto the pooling grid.

    A U-Net with pooling is equivariant only to shifts by ``multiple``; a block
    starting on that grid keeps every pixel at its phase in the whole image.
    """
    y0, y1, x0, x1 = tile.read_box(pad, ny, nx)
    return y0 - y0 % multiple, y1, x0 - x0 % multiple, x1


def restore_tiled(
    source: Source,
    job: ChannelJob,
    grid: ZGrid,
    tile: int,
    device: torch.device,
    sink: Callable[[Tile, Restored], None],
) -> None:
    """Restore one channel tile by tile; the result of each core goes to ``sink``.

    Tiles come from ``plan_tiles`` (row-major), span all of Z and are read in
    the calling thread with a halo of ``halo(job.net.cfg)``.

    Parameters
    ----------
    source : Source
        The stack.
    job : ChannelJob
        Channel, network (on ``device``) and normalisation.
    grid : ZGrid
        Z grid of the stack.
    tile : int
        Edge of a core tile in pixels.
    device : torch.device
        Where the network runs.
    sink : callable
        ``sink(tile, restored)`` with the core's maps ``(n_out, y1 - y0, x1 -
        x0)``.

    Raises
    ------
    RunError
        A job without a network or a normalisation, or a grid of another plane
        count than the source.
    """
    if job.net is None or job.norm is None:
        raise RunError(
            f"ch {job.index}: restoration needs a network and a normalisation"
        )
    n_in, ny, nx = source.shape_zyx
    if grid.n_in != n_in:
        raise RunError(f"grid has {grid.n_in} Z planes, the source {n_in}")
    pad, m = halo(job.net.cfg), job.net.cfg.multiple
    for t in plan_tiles(ny, nx, tile):
        y0, y1, x0, x1 = _read_box(t, pad, m, ny, nx)
        block = source.read(job.index, (0, y0, x0), (n_in, y1, x1))
        core = (t.y0 - y0, t.y1 - y0, t.x0 - x0, t.x1 - x0)
        sink(t, restore_block(job.net, block, core, job.norm, grid, device))


# ----------------------------------------------------------------------------
# Plan
# ----------------------------------------------------------------------------


def _free_disk(folder: Path) -> float:
    """Free bytes on the disk of ``folder`` (or of its nearest existing parent)."""
    path = Path(folder).absolute()
    while not path.exists() and path != path.parent:
        path = path.parent
    return float(shutil.disk_usage(path).free)


def _stored_share(source: Source) -> float:
    """File bytes per level-0 byte of the source file, at most ``DISK_OVERHEAD``.

    The source's own compression and pyramid are the best guess for the
    output's; an array source has no file and gets ``DISK_OVERHEAD``.
    """
    raw = len(source.channels) * math.prod(source.shape_zyx) * source.dtype.itemsize
    try:
        size = Path(source.path).stat().st_size
    except (TypeError, OSError):
        return DISK_OVERHEAD
    return min(size / raw, DISK_OVERHEAD) if raw and size else DISK_OVERHEAD


def _duration(seconds: float) -> str:
    """``"about 40 s"``, ``"about 14 min"`` or ``"about 2.5 h"``."""
    if seconds < 90:
        return f"about {seconds:.0f} s"
    if seconds < 90 * 60:
        return f"about {seconds / 60:.0f} min"
    return f"about {seconds / 3600:.1f} h"


def plan_run(
    source: Source,
    grid: ZGrid,
    jobs: Sequence[ChannelJob],
    results_dir: Path,
    qc: bool,
    cfg: NetConfig = NetConfig(),
    throughput_vox_s: float | None = None,
    tile: int = 512,
) -> RunPlan:
    """Plan the peak RAM, the disk and the time of a run before it starts.

    RAM: one tile's raw block (core plus halo, aligned), its float32 upsampled
    block, three float32 core maps, plus ``n_channels x n_out x Y x X x
    itemsize / 8`` for the writer's level 1; it fits with the 8 GB reserve on
    top.  Disk: the temporaries (one input-dtype array per channel; with
    ``qc`` also the float32 scale and disagreement of every restored channel)
    plus 1.15 x the level-0 bytes of the output (and of the QC file when
    ``qc``).  The size on disk in the line scales the level-0 bytes by the
    source file's own bytes per level-0 byte.

    Parameters
    ----------
    source : Source
        The stack.
    grid : ZGrid
        Its Z grid.
    jobs : sequence of ChannelJob
        One per output channel.
    results_dir : Path
        Folder of the output and the temporaries (need not exist yet).
    qc : bool
        Whether the QC file is written.
    cfg : NetConfig
        Architecture of the networks (halo).
    throughput_vox_s : float, optional
        Restored output voxels per second, measured by the preview.
    tile : int
        Edge of a core tile in pixels.

    Returns
    -------
    RunPlan
    """
    n_in, ny, nx = source.shape_zyx
    if grid.n_in != n_in:
        raise RunError(f"grid has {grid.n_in} Z planes, the source {n_in}")
    if not jobs:
        raise RunError("a run needs at least one channel")
    if throughput_vox_s is not None and not throughput_vox_s > 0:
        raise RunError(f"throughput must be positive ({throughput_vox_s})")
    n_tiles = len(plan_tiles(ny, nx, tile))
    item = source.dtype.itemsize
    n_ch = len(jobs)
    n_restored = sum(job.net is not None for job in jobs)
    pad, m = halo(cfg), cfg.multiple
    ty, tx = min(tile, ny), min(tile, nx)
    yb, xb = min(ty + 2 * pad + m - 1, ny), min(tx + 2 * pad + m - 1, nx)
    voxels = grid.n_out * ny * nx
    ram = (
        n_in * yb * xb * item
        + grid.n_out * yb * xb * 4
        + 3 * grid.n_out * ty * tx * 4
        + n_ch * voxels * item * LEVEL1_SHARE
    )
    n_qc = 2 * n_restored if qc else 0
    level0 = (n_ch + n_qc) * voxels * item
    temporaries = n_ch * voxels * item + (2 * n_restored * voxels * 4 if qc else 0)
    disk = temporaries + DISK_OVERHEAD * level0
    free_ram = float(psutil.virtual_memory().available)
    free_disk = _free_disk(results_dir)
    short = [
        what
        for what, ok in (
            ("RAM", ram + RAM_RESERVE_GB * GB <= free_ram),
            ("disk", disk <= free_disk),
        )
        if not ok
    ]
    seconds = None
    if throughput_vox_s is not None:
        seconds = n_restored * voxels / throughput_vox_s
    channels = f"{n_ch} ch" + (f" + {n_qc} QC" if n_qc else "")
    line = (
        f"{grid.n_out} x {ny} x {nx} x {channels}: {level0 / GB:.1f} GB "
        f"uncompressed, about {_stored_share(source) * level0 / GB:.1f} GB on "
        f"disk, temporaries {temporaries / GB:.1f} GB; RAM {ram / GB:.1f} GB of "
        f"{free_ram / GB:.1f} GB free (+ {RAM_RESERVE_GB:g} GB reserve), disk "
        f"{free_disk / GB:.1f} GB free"
    )
    if seconds is not None:
        line += f"; {_duration(seconds)} (preview throughput)"
    if short:
        line += " -- does not fit: " + " and ".join(short)
    return RunPlan(
        tile=int(tile),
        halo=pad,
        n_tiles=n_tiles,
        ram_gb=ram / GB,
        disk_gb=disk / GB,
        free_ram_gb=free_ram / GB,
        free_disk_gb=free_disk / GB,
        seconds_estimate=seconds,
        fits=not short,
        line=line,
    )


# ----------------------------------------------------------------------------
# Run
# ----------------------------------------------------------------------------


def _remove(path: Path) -> None:
    """Delete a file or folder; on Windows wait for a mapping to go away."""
    for attempt in range(REMOVE_ATTEMPTS):
        try:
            if path.is_dir():
                shutil.rmtree(path)
            else:
                path.unlink()
            return
        except FileNotFoundError:
            return
        except OSError:
            if attempt == REMOVE_ATTEMPTS - 1:
                raise
            gc.collect()
            time.sleep(REMOVE_WAIT_S)


class _Scratch:
    """The disk-backed arrays of one run, in a private folder.

    The arrays are reachable only through this object, so :meth:`close` can
    unmap them (Windows removes no mapped file).  The writer reads slabs on a
    worker thread: :meth:`slab` holds a lock, :meth:`close` takes it, so it
    waits for a read in flight, and later reads are refused.
    """

    def __init__(self, folder: Path) -> None:
        try:
            folder.mkdir()
        except FileExistsError as err:
            raise RunError(
                f"temporary folder {folder} exists (a run of this process in "
                "progress, or left by one that was killed): remove it"
            ) from err
        self.folder = folder
        self._arrays: dict[str, np.memmap] = {}
        self._lock = threading.Lock()
        self._closed = False

    def create(self, key: str, shape: tuple[int, ...], dtype: np.dtype) -> None:
        self._arrays[key] = np.memmap(
            self.folder / f"{key}.bin", dtype=dtype, mode="w+", shape=shape
        )

    def __getitem__(self, key: str) -> np.memmap:
        return self._arrays[key]

    def read_only(self, key: str) -> np.memmap:
        view = self._arrays[key].view()
        view.flags.writeable = False
        return view

    def slab(
        self,
        key: str,
        z0: int,
        z1: int,
        convert: Callable[[np.ndarray], np.ndarray] | None = None,
    ) -> np.ndarray:
        """Planes ``[z0, z1)`` of an array as a new array (``convert`` applied)."""
        with self._lock:
            if self._closed:
                raise RunError("the temporaries of this run were removed")
            planes = self._arrays[key][z0:z1]
            return np.array(planes) if convert is None else convert(planes)

    def close(self) -> None:
        """Unmap every array and remove the folder (warns when that fails)."""
        with self._lock:
            self._closed = True
            self._arrays.clear()
        gc.collect()
        try:
            _remove(self.folder)
        except OSError as err:
            warnings.warn(
                f"temporary folder {self.folder} could not be removed ({err})",
                RuntimeWarning,
                stacklevel=3,
            )


def _part(path: Path) -> Path:
    return Path(str(path) + PART_SUFFIX)


def remove_stale_temporaries(folder: Path) -> tuple[str, ...]:
    """Remove the ``.careiso_tmp_<pid>`` folders of processes no longer running.

    A run killed before its clean-up leaves its folder of temporaries (several
    GB) behind.  A folder whose pid is this process or a running one (a run in
    progress) is left alone; one that cannot be removed is warned about.

    Parameters
    ----------
    folder : Path
        The results folder.

    Returns
    -------
    tuple of str
        Names of the folders removed.
    """
    removed = []
    folder = Path(folder)
    if not folder.is_dir():
        return ()
    for path in sorted(folder.glob(TMP_PREFIX + "*")):
        pid = path.name[len(TMP_PREFIX) :]
        if not (path.is_dir() and pid.isdigit()):
            continue
        if int(pid) == os.getpid() or psutil.pid_exists(int(pid)):
            continue
        try:
            _remove(path)
        except OSError as err:
            warnings.warn(
                f"temporary folder {path} of a killed run could not be removed "
                f"({err})",
                RuntimeWarning,
                stacklevel=2,
            )
            continue
        removed.append(path.name)
    return tuple(removed)


def _discard(part: Path) -> None:
    """Remove a partial file after a run; warn instead of masking an error."""
    try:
        _remove(part)
    except OSError as err:
        warnings.warn(
            f"partial file {part} could not be removed ({err})",
            RuntimeWarning,
            stacklevel=3,
        )


def _to_dtype(values: np.ndarray, dtype: np.dtype) -> tuple[np.ndarray, int, int]:
    """Round and clip float32 values to ``dtype``; voxels below / above the range.

    float32 output is stored as it is (nothing to round or clip).
    """
    if dtype.kind == "f":
        return values.astype(dtype, copy=False), 0, 0
    info = np.iinfo(dtype)
    rounded = np.rint(values)
    low = int(np.count_nonzero(rounded < info.min))
    high = int(np.count_nonzero(rounded > info.max))
    return np.clip(rounded, info.min, info.max).astype(dtype), low, high


def _check_run(
    source: Source,
    jobs: Sequence[ChannelJob],
    grid: ZGrid,
    out_path: Path,
    qc_path: Path | None,
    channel_names: Sequence[str],
    channel_colors: Sequence[tuple[float, float, float]],
    device: torch.device,
) -> None:
    """Refuse a run whose arguments cannot give a correct file, before any work."""
    n_src = len(source.channels)
    if not jobs:
        raise RunError("a run needs at least one channel")
    indices = [job.index for job in jobs]
    if len(set(indices)) != len(indices) or not all(0 <= c < n_src for c in indices):
        raise RunError(
            f"channels {indices} must be distinct channels of 0..{n_src - 1}"
        )
    if not len(channel_names) == len(channel_colors) == len(jobs):
        raise RunError(
            f"{len(jobs)} channels, {len(channel_names)} names and "
            f"{len(channel_colors)} colours"
        )
    if grid.n_in != source.shape_zyx[0]:
        raise RunError(
            f"grid has {grid.n_in} Z planes, the source {source.shape_zyx[0]}"
        )
    dz = source.voxel_um[0]
    if abs(grid.dz_in - dz) > DZ_TOLERANCE * dz:
        raise RunError(f"grid Z step {grid.dz_in:.4f} um, the source's {dz:.4f} um")
    if qc_path is not None and qc_path.absolute() == out_path.absolute():
        raise RunError(f"QC file and output are the same file: {out_path}")
    if qc_path is not None and all(job.net is None for job in jobs):
        raise RunError("a QC file needs at least one restored channel")
    for job in jobs:
        if job.net is None:
            continue
        if job.norm is None:
            raise RunError(
                f"ch {job.index}: a restored channel needs its normalisation"
            )
        where = next(job.net.parameters()).device
        if where.type != device.type:
            raise RunError(
                f"ch {job.index}: the network is on {where}, the run on {device}"
            )


def _restore_channel(
    source: Source,
    job: ChannelJob,
    key: str,
    grid: ZGrid,
    tile: int,
    device: torch.device,
    scratch: _Scratch,
    maps: bool,
    measure_tile: Callable[[int, Tile, Restored], None] | None,
    progress: Callable[[str, int, int], None] | None,
) -> tuple[float, float]:
    """Restore one channel into the temporaries; its clipped fractions.

    Every tile goes to ``measure_tile`` before it is stored; the float32 maps
    are stored only when ``maps`` (the QC file).
    """
    _, ny, nx = source.shape_zyx
    n_tiles = len(plan_tiles(ny, nx, tile))
    state = {"done": 0, "low": 0, "high": 0}

    def sink(t: Tile, r: Restored) -> None:
        if not all(np.isfinite(a).all() for a in (r.mean, r.scale, r.disagreement)):
            raise RunError(
                f"ch {job.index}: the restoration of tile y {t.y0}-{t.y1}, "
                f"x {t.x0}-{t.x1} is not finite -- the model is unusable"
            )
        if measure_tile is not None:
            measure_tile(job.index, t, r)
        box = (slice(None), slice(t.y0, t.y1), slice(t.x0, t.x1))
        values, low, high = _to_dtype(r.mean, source.dtype)
        scratch[key][box] = values
        if maps:
            scratch[key + "_scale"][box] = r.scale
            scratch[key + "_dis"][box] = r.disagreement
        state["low"] += low
        state["high"] += high
        state["done"] += 1
        if progress is not None:
            progress(f"restore ch {job.index}", state["done"], n_tiles)

    restore_tiled(source, job, grid, tile, device, sink)
    total = grid.n_out * ny * nx
    return state["low"] / total, state["high"] / total


def _interpolate_channel(
    source: Source,
    job: ChannelJob,
    key: str,
    grid: ZGrid,
    tile: int,
    scratch: _Scratch,
    progress: Callable[[str, int, int], None] | None,
) -> tuple[float, float]:
    """Linear Z interpolation of one channel into the temporaries."""
    n_in, ny, nx = source.shape_zyx
    tiles = plan_tiles(ny, nx, tile)
    low = high = 0
    for done, t in enumerate(tiles, 1):
        block = source.read(job.index, (0, t.y0, t.x0), (n_in, t.y1, t.x1))
        values, n_low, n_high = _to_dtype(resample_z(block, grid), source.dtype)
        scratch[key][:, t.y0 : t.y1, t.x0 : t.x1] = values
        low, high = low + n_low, high + n_high
        if progress is not None:
            progress(f"interpolate ch {job.index}", done, len(tiles))
    total = grid.n_out * ny * nx
    return low / total, high / total


def _qc_factor(scratch: _Scratch, key: str, dtype: np.dtype) -> float:
    """``dtype_max / max(p99.9, 1e-6)`` of a float32 map; 1 for float32 output.

    The percentile is taken over evenly spaced whole Z planes holding at most
    ``QC_SAMPLE_VOXELS`` voxels (all planes of a small map).
    """
    if dtype.kind == "f":
        return 1.0
    data = scratch[key]
    n_z, plane = data.shape[0], data.shape[1] * data.shape[2]
    n_take = min(n_z, max(1, QC_SAMPLE_VOXELS // plane))
    planes = np.unique(np.linspace(0, n_z - 1, n_take).round().astype(np.intp))
    sample = np.array(data[planes])
    del data
    level = float(np.percentile(sample, QC_PERCENTILE))
    return float(np.iinfo(dtype).max) / max(level, QC_FLOOR)


def _qc_values(planes: np.ndarray, factor: float, dtype: np.dtype) -> np.ndarray:
    """A float32 QC map as stored: ``rint(clip(value x factor))`` in ``dtype``."""
    if dtype.kind == "f":
        return np.array(planes, dtype=dtype)
    top = np.iinfo(dtype).max
    return np.clip(np.rint(planes * np.float32(factor)), 0, top).astype(dtype)


def run_restore(
    source: Source,
    jobs: Sequence[ChannelJob],
    grid: ZGrid,
    out_path: Path,
    plan: RunPlan,
    device: torch.device,
    *,
    qc_path: Path | None = None,
    channel_names: Sequence[str],
    channel_colors: Sequence[tuple[float, float, float]],
    description: str,
    measure_tile: Callable[[int, Tile, Restored], None] | None = None,
    measure: Callable[[int, np.ndarray], dict] | None = None,
    progress: Callable[[str, int, int], None] | None = None,
) -> RunResult:
    """Restore every channel and write the output (and QC) file.

    Each output channel is computed tile by tile (``plan.tile``) into a
    temporary ``np.memmap`` of the input dtype in
    ``<out_path.parent>/.careiso_tmp_<pid>/`` (first the folders of killed runs
    are removed, :func:`remove_stale_temporaries`): restored channels by
    :func:`restore_tiled`, rounded and clipped to the dtype range (the voxels
    outside counted first), the others by linear Z interpolation.  Every tile
    of a restored channel goes to ``measure_tile`` before it is stored, the
    whole stored channel to ``measure`` after its last tile; the float32 scale
    and disagreement are stored only for a QC file.  Then
    ``write_ims_streamed`` writes ``<out_path>.part`` (and
    ``<qc_path>.part``: per restored channel its scale and disagreement, each
    multiplied by ``dtype_max / max(p99.9, 1e-6)``, the factor recorded in
    ``qc_scales`` and in the channel description), which replace the targets
    only when complete.  A failure removes the ``.part`` files and the
    temporaries; an old output stays untouched.  When a finished file cannot
    replace its target (open in another program), it is kept as ``.part`` and
    the error names it.

    Parameters
    ----------
    source : Source
        The stack; read only in the calling thread.
    jobs : sequence of ChannelJob
        One per output channel, in output order.
    grid : ZGrid
        Z grid of the stack.
    out_path : Path
        Restored ``.ims`` file.
    plan : RunPlan
        From :func:`plan_run`; a plan that does not fit is refused.
    device : torch.device
        Where the networks run (and already are).
    qc_path : Path, optional
        QC ``.ims`` file.
    channel_names, channel_colors : sequence
        One per output channel.
    description : str
        Description of every output channel (QC channels add their factor).
    measure_tile : callable, optional
        ``measure_tile(index, tile, restored)`` in the calling thread for every
        tile of every restored channel (the cores cover the volume once), with
        the tile's float32 maps in input units before they are rounded and
        stored; the return value is ignored (the caller accumulates).
    measure : callable, optional
        ``measure(index, mean) -> dict`` once per restored channel after its
        last tile, with a read-only memmap of the stored channel (input dtype);
        it must not keep a reference to it.  The dict goes to
        ``RunResult.measures[index]``.
    progress : callable, optional
        ``progress(stage, done, total)`` with stages ``"restore ch <k>"`` and
        ``"interpolate ch <k>"`` (per tile), ``"write"`` and ``"write QC"``
        (per writer step).

    Returns
    -------
    RunResult

    Raises
    ------
    RunError
        A plan that does not fit (its line), unusable arguments, a restoration
        that is not finite, or a finished file that cannot replace its target.
    """
    if not plan.fits:
        raise RunError(plan.line)
    start = time.perf_counter()
    out_path = Path(out_path)
    qc_path = None if qc_path is None else Path(qc_path)
    _check_run(
        source, jobs, grid, out_path, qc_path, channel_names, channel_colors, device
    )
    geometry = output_geometry(source.geometry, grid)
    dtype = np.dtype(source.dtype)
    shape = (grid.n_out, *source.shape_zyx[1:])
    names = [str(n) for n in channel_names]
    colors = [tuple(float(v) for v in rgb) for rgb in channel_colors]
    targets = [out_path] + ([qc_path] if qc_path is not None else [])
    parts = [_part(p) for p in targets]
    keep: set[Path] = set()  # finished files that could not replace their target
    maps = qc_path is not None  # float32 temporaries only for the QC file
    out_path.parent.mkdir(parents=True, exist_ok=True)
    removed = remove_stale_temporaries(out_path.parent)
    scratch = _Scratch(out_path.parent / f"{TMP_PREFIX}{os.getpid()}")
    try:
        for part in parts:  # a stale part of an earlier run
            try:
                _remove(part)
            except OSError as err:
                raise RunError(f"cannot remove the stale {part} ({err})") from err
        keys = [f"ch{k}" for k in range(len(jobs))]
        for key, job in zip(keys, jobs):
            scratch.create(key, shape, dtype)
            if job.net is not None and maps:
                scratch.create(key + "_scale", shape, np.dtype(np.float32))
                scratch.create(key + "_dis", shape, np.dtype(np.float32))

        clipped: dict[int, tuple[float, float]] = {}
        measures: dict[int, dict] = {}
        for key, job in zip(keys, jobs):
            if job.net is None:
                clipped[job.index] = _interpolate_channel(
                    source, job, key, grid, plan.tile, scratch, progress
                )
                continue
            clipped[job.index] = _restore_channel(
                source,
                job,
                key,
                grid,
                plan.tile,
                device,
                scratch,
                maps,
                measure_tile,
                progress,
            )
            if measure is not None:
                measures[job.index] = dict(measure(job.index, scratch.read_only(key)))

        _write(
            parts[0],
            scratch,
            keys,
            [None] * len(keys),
            shape,
            dtype,
            geometry,
            names,
            colors,
            [description] * len(keys),
            None if progress is None else lambda d, t: progress("write", d, t),
        )
        qc_scales: dict[str, float] = {}
        if qc_path is not None:
            qc_keys, qc_factors, qc_names, qc_colors, qc_desc = [], [], [], [], []
            for key, job, name, rgb in zip(keys, jobs, names, colors):
                if job.net is None:
                    continue
                for suffix, kind in (("_scale", "scale"), ("_dis", "disagreement")):
                    factor = _qc_factor(scratch, key + suffix, dtype)
                    qc_name = f"{name} {kind}"
                    qc_scales[qc_name] = factor
                    qc_keys.append(key + suffix)
                    qc_factors.append(factor)
                    qc_names.append(qc_name)
                    qc_colors.append(rgb)
                    qc_desc.append(
                        f"{description} | {kind} of {name} in input units, "
                        f"stored x {factor:.6g}"
                    )
            _write(
                parts[1],
                scratch,
                qc_keys,
                qc_factors,
                shape,
                dtype,
                geometry,
                qc_names,
                qc_colors,
                qc_desc,
                None if progress is None else lambda d, t: progress("write QC", d, t),
            )

        for part, target in zip(parts, targets):
            try:
                os.replace(part, target)
            except OSError as err:
                keep.update(p for p in parts if p.exists())
                raise RunError(
                    f"{target.name} could not be replaced ({err.strerror}; open in "
                    f"another program?): the finished file is kept as {part.name} "
                    "-- close the other program and rename it"
                ) from err
    except BaseException as exc:
        # the frames of the failed calls hold views of the memmaps
        traceback.clear_frames(exc.__traceback__)
        raise
    finally:
        scratch.close()
        for part in parts:
            if part not in keep:
                _discard(part)
    return RunResult(
        out_path=out_path,
        qc_path=qc_path,
        seconds=time.perf_counter() - start,
        clipped=clipped,
        measures=measures,
        qc_scales=qc_scales,
        removed=removed,
    )


def _write(
    part: Path,
    scratch: _Scratch,
    keys: Sequence[str],
    factors: Sequence[float | None],
    shape: tuple[int, int, int],
    dtype: np.dtype,
    geometry,
    names: Sequence[str],
    colors: Sequence[tuple[float, float, float]],
    descriptions: Sequence[str],
    progress: Callable[[int, int], None] | None,
) -> None:
    """Stream temporaries into one ``.ims`` file; ``factors`` convert QC maps.

    ``read_slab`` runs on the writer's worker thread and touches only the
    temporaries.
    """

    def read_slab(c: int, z0: int, z1: int) -> np.ndarray:
        factor = factors[c]
        if factor is None:
            return scratch.slab(keys[c], z0, z1)
        return scratch.slab(keys[c], z0, z1, lambda p: _qc_values(p, factor, dtype))

    write_ims_streamed(
        part,
        (len(keys), *shape),
        dtype,
        read_slab,
        geometry,
        channel_names=list(names),
        channel_colors=list(colors),
        channel_descriptions=list(descriptions),
        slab_z=SLAB_Z,
        progress=progress,
    )
