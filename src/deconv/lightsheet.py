"""Lightsheet .ims -> deconvolution -> .ims pipeline.

Streams large fused lightsheet volumes (Luxendo MuVi-SPIM output) through the
MORPHISTO Richardson-Lucy engine (:mod:`deconv.algorithm`) and writes an
Imaris-compatible ``_decon.ims`` next to the source, with a JSON provenance
sidecar.

Two execution paths, chosen by volume size:

* **in-RAM**: volume float32 fits below ``ram_limit_gb`` -- single
  :func:`deconv.algorithm.deconvolve` call (the engine handles GPU bricking
  internally), written with :func:`ims_writer.write_ims`.
* **streamed**: Z-slabs with halo are read from level 0, deconvolved
  independently, halo-trimmed and fed to :func:`ims_writer.write_ims_streamed`;
  peak RAM stays at one slab + one pyramid level regardless of volume size.
"""
from __future__ import annotations

import json
import logging
import platform
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Sequence

import h5py
import numpy as np

from .algorithm import HAS_CUPY, DeconvParams, deconvolve
from .io import VoxelSize
from .nlm_gpu import nlm_search_window
from .preclean import PrecleanParams, compute_flicker_gain, preclean_block

from ims_writer import read_geometry, write_ims, write_ims_streamed

logger = logging.getLogger(__name__)


@dataclass
class LightsheetReport:
    """Summary of one file's deconvolution run."""

    source: str
    output: str
    shape_zyx: tuple[int, int, int]
    voxel_um: tuple[float, float, float]
    channels: int
    mode: str = ""                      # "in-RAM" | "streamed"
    slab_z: int = 0
    halo: int = 0
    n_slabs: int = 0
    clipped_voxels: int = 0
    wall_time_s: float = 0.0
    slab_times_s: list[float] = field(default_factory=list)
    preclean: dict | None = None


def _ims_dataset_path(channel: int, level: int = 0) -> str:
    return f"DataSet/ResolutionLevel {level}/TimePoint 0/Channel {channel}/Data"


def _read_block(
    h5: h5py.File, channel: int, z0: int, z1: int, ny: int, nx: int,
) -> np.ndarray:
    """Read a Z-slab from IMS level 0, cropped to the logical (unpadded) YX."""
    dset = h5[_ims_dataset_path(channel)]
    return np.asarray(dset[z0:z1, :ny, :nx])


def _to_uint16(block: np.ndarray) -> tuple[np.ndarray, int]:
    """Clip/round a float block to uint16; return (block, n_clipped)."""
    n_clipped = int(np.count_nonzero(block > 65535.0))
    return np.rint(np.clip(block, 0.0, 65535.0)).astype(np.uint16), n_clipped


def _auto_slab_z(
    ny: int, nx: int, psf_shape: tuple[int, int, int],
    halo: int, nz: int, pad_width: int,
    vram_fraction: float = 0.45,
    reserve_gb: float = 0.0,
) -> int | None:
    """Largest slab_z whose working set fits the fast GPU-whole path.

    The GPU-whole dispatch keeps every RL buffer on the GPU (no per-iteration
    PCIe transfers, no CPU elementwise math), so slabs are sized to just fit
    it: peak < free VRAM * vram_fraction, slightly under the 0.50 gate the
    dispatcher itself uses.  Returns None when not even a minimal slab fits
    (no GPU, or VRAM exhausted by other applications).

    *reserve_gb* is withheld from the budget for GPU work running alongside
    the deconvolution -- the prefetch thread's NLM denoiser shares the card.
    """
    if not HAS_CUPY:
        return None
    import cupy as cp
    from .utils import estimate_memory_gb

    try:
        free_gb = cp.cuda.Device().mem_info[0] / 1024**3
    except Exception:
        return None
    budget = max(free_gb - reserve_gb, 0.0) * vram_fraction

    def peak(slab: int) -> float:
        shape = (slab + 2 * halo + 2 * pad_width,
                 ny + 2 * pad_width, nx + 2 * pad_width)
        return estimate_memory_gb(shape, psf_shape)["peak_gb"]

    lo, hi = 16, max(16, nz)
    if peak(lo) > budget:
        return None
    while hi - lo > 8:
        mid = (lo + hi) // 2
        if peak(mid) <= budget:
            lo = mid
        else:
            hi = mid
    return max(16, lo - lo % 16)


class _SlabPrefetcher:
    """Read (and pre-clean) the next slab on a worker thread while the GPU
    deconvolves the current one.

    A single worker thread owns its own HDF5 handle, so all file access is
    serialized in that thread (h5py handles are not thread-safe).  Prediction
    follows write_ims_streamed's iteration order (channels outer, Z inner);
    a mispredicted key simply degrades to a synchronous read.
    """

    def __init__(self, path, ch_list, nz, ny, nx, slab_z, halo, pre):
        self._path = str(path)
        self._ch_list = ch_list
        self._nz, self._ny, self._nx = nz, ny, nx
        self._slab_z, self._halo = slab_z, halo
        self._pre = pre
        self._pool = ThreadPoolExecutor(max_workers=1)
        self._h5 = None
        self._key = None
        self._future = None

    def _read(self, c_idx: int, z0: int, z1: int) -> tuple[np.ndarray, int]:
        if self._h5 is None:  # opened lazily inside the worker thread
            self._h5 = h5py.File(self._path, "r")
        lo = max(0, z0 - self._halo)
        hi = min(self._nz, z1 + self._halo)
        c = self._ch_list[c_idx]
        block = _read_block(self._h5, c, lo, hi, self._ny, self._nx).astype(np.float32)
        return self._pre(block, lo, c), lo

    def get(self, c_idx: int, z0: int, z1: int) -> tuple[np.ndarray, int]:
        key = (c_idx, z0, z1)
        if self._future is not None and self._key == key:
            block, lo = self._future.result()
        else:
            block, lo = self._pool.submit(self._read, c_idx, z0, z1).result()
        # schedule the successor
        nz0 = z0 + self._slab_z
        if nz0 < self._nz:
            nkey = (c_idx, nz0, min(nz0 + self._slab_z, self._nz))
        elif c_idx + 1 < len(self._ch_list):
            nkey = (c_idx + 1, 0, min(self._slab_z, self._nz))
        else:
            nkey = None
        self._key = nkey
        self._future = (
            self._pool.submit(self._read, *nkey) if nkey is not None else None
        )
        return block, lo

    def close(self) -> None:
        self._future = None
        self._pool.shutdown(wait=True)
        if self._h5 is not None:
            self._h5.close()


def deconvolve_ims(
    src: str | Path,
    psf: np.ndarray,
    params: DeconvParams,
    dst: str | Path | None = None,
    channels: Sequence[int] | None = None,
    preclean: PrecleanParams | None = None,
    ram_limit_gb: float = 32.0,
    slab_gb: float | None = None,
    halo: int = 32,
    shuffle: bool = True,
    psf_info: dict | None = None,
    status_callback: Callable[[str], None] | None = None,
    progress_callback: Callable[[int, int], None] | None = None,
) -> LightsheetReport:
    """Deconvolve every requested channel of an ``.ims`` file to a new file.

    Parameters
    ----------
    src : path
        Source Imaris file (level 0 is processed).
    psf : np.ndarray
        3D PSF, same axis order (Z, Y, X) as the volume.  See
        :func:`deconv.psf.compute_lightsheet_psf`.
    params : DeconvParams
        Engine parameters (iterations, regularization, use_gpu, ...).
        ``voxel_size_um`` is filled in from the source geometry.
    dst : path or None
        Output path; default ``<src stem>_decon.ims`` next to the source.
    channels : sequence of int or None
        Channel indices to process (default: all).
    preclean : PrecleanParams or None
        Optional pre-cleaning (per-plane flicker correction, Anscombe+NLM
        denoise) applied to every block before deconvolution.  The flicker
        gain curve is computed once per channel from the whole file, so the
        streamed and in-RAM paths produce identical corrections.
    ram_limit_gb : float
        Volumes whose float32 size is below this run as a single
        ``deconvolve()`` call; larger ones are streamed in Z-slabs.
    slab_gb : float or None
        ``None`` (default) sizes slabs automatically so each fits the fast
        GPU-whole dispatch (all RL buffers on GPU, no per-iteration PCIe
        traffic).  A float forces that slab size in float32 GB instead.
    halo : int
        Z overlap (voxels) added on both sides of each slab and discarded
        after deconvolution, so slab boundaries see the same context the
        whole volume would.  Keep >= 4x the axial PSF sigma in voxels.
    shuffle : bool
        HDF5 byte-shuffle filter on output (smaller files, Imaris-safe).
    psf_info : dict or None
        Extra PSF metadata recorded in the JSON sidecar.
    status_callback, progress_callback
        Forwarded to the engine / writer for UI feedback.

    Returns
    -------
    LightsheetReport
    """
    src = Path(src)
    dst = Path(dst) if dst is not None else src.with_name(src.stem + "_decon.ims")
    if dst.resolve() == src.resolve():
        raise ValueError("dst must differ from src")

    geometry = read_geometry(src)
    nz, ny, nx = geometry.shape_zyx
    n_ch_total = len(geometry.channel_names)
    ch_list = list(channels) if channels is not None else list(range(n_ch_total))

    params.voxel_size_um = tuple(geometry.voxel_um)
    vox = VoxelSize(*geometry.voxel_um)

    volume_gb = nz * ny * nx * 4 / 1024**3
    report = LightsheetReport(
        source=str(src),
        output=str(dst),
        shape_zyx=(nz, ny, nx),
        voxel_um=tuple(geometry.voxel_um),
        channels=len(ch_list),
        halo=halo,
    )

    def _status(msg: str) -> None:
        logger.info(msg)
        if status_callback is not None:
            status_callback(msg)

    t0 = time.time()

    # Keep only requested channels in the output geometry
    geometry.channel_names = [geometry.channel_names[c] for c in ch_list]
    geometry.channel_colors = [geometry.channel_colors[c] for c in ch_list]

    # ---- Pre-cleaning setup (per channel, computed once for the whole file
    # so streamed and in-RAM paths apply identical corrections) ----
    flicker_gains: dict[int, np.ndarray] = {}
    photon_gains: dict[int, float] = {}
    if preclean is not None:
        # The NLM search window shrinks along Z by the stack anisotropy; the
        # file knows the spacing, so callers do not have to supply it.
        if preclean.nlm_voxel_size_um is None:
            preclean.nlm_voxel_size_um = tuple(geometry.voxel_um)
        if preclean.flicker:
            for c in ch_list:
                _status(f"computing flicker gain curve (channel {c})")
                fg = compute_flicker_gain(
                    src, c, shape_zyx=(nz, ny, nx),
                    ref_sigma=preclean.flicker_ref_sigma,
                    max_correction=preclean.flicker_max_correction,
                )
                flicker_gains[c] = fg["gain"]
                _status(
                    f"flicker gain: [{fg['gain'].min():.3f}, "
                    f"{fg['gain'].max():.3f}] (threshold {fg['threshold']:.0f})"
                )
        if preclean.denoise:
            from .preclean import estimate_photon_gain

            for c in ch_list:
                if preclean.photon_gain is not None:
                    photon_gains[c] = preclean.photon_gain
                else:
                    with h5py.File(str(src), "r") as h5:
                        mid = _read_block(
                            h5, c, nz // 2, min(nz // 2 + 64, nz), ny, nx,
                        ).astype(np.float32)
                    photon_gains[c] = estimate_photon_gain(mid)
                    _status(
                        f"photon gain (channel {c}): {photon_gains[c]:.3f} "
                        f"counts/photon"
                    )
        report.preclean = {
            "flicker": preclean.flicker,
            "flicker_gain_range": [
                [float(g.min()), float(g.max())] for g in flicker_gains.values()
            ],
            "denoise": preclean.denoise,
            "photon_gains": {str(c): g for c, g in photon_gains.items()},
            "nlm_h": preclean.nlm_h,
            "nlm_patch_size": preclean.nlm_patch_size,
            "nlm_patch_distance": preclean.nlm_patch_distance,
            "nlm_search_window": list(
                nlm_search_window(preclean.nlm_patch_distance,
                                  preclean.nlm_voxel_size_um)
                if preclean.nlm_search_z is None else
                (preclean.nlm_search_z, preclean.nlm_patch_distance,
                 preclean.nlm_patch_distance)
            ),
            "nlm_device": "gpu" if (preclean.nlm_gpu and HAS_CUPY) else "cpu",
        }

    def _pre(block: np.ndarray, z_start: int, c: int) -> np.ndarray:
        if preclean is None:
            return block
        return preclean_block(
            block, z_start, preclean,
            gain=flicker_gains.get(c),
            photon_gain=photon_gains.get(c),
        )

    use_in_ram = volume_gb * len(ch_list) <= ram_limit_gb
    if use_in_ram and HAS_CUPY and params.use_gpu:
        # If the whole volume cannot take the fast GPU-whole dispatch, the
        # streamed path (GPU-whole per slab + prefetch) beats brick/hybrid.
        from .utils import estimate_memory_gb

        pw = params.pad_width
        est = estimate_memory_gb(
            (nz + 2 * pw, ny + 2 * pw, nx + 2 * pw), psf.shape, use_gpu=True,
        )
        if not est["fits_gpu"]:
            use_in_ram = False

    if use_in_ram:
        report.mode = "in-RAM"
        _status(
            f"{src.name}: {nz}x{ny}x{nx}, {volume_gb:.1f} GB/channel "
            f"-> in-RAM path"
        )
        out_channels = []
        for c in ch_list:
            with h5py.File(str(src), "r") as h5:
                block = _read_block(h5, c, 0, nz, ny, nx).astype(np.float32)
            block = _pre(block, 0, c)
            result = deconvolve(
                block, psf, params,
                progress_callback=progress_callback,
                status_callback=status_callback,
            )
            u16, clipped = _to_uint16(result.image)
            report.clipped_voxels += clipped
            out_channels.append(u16)
            del block, result
        volume = out_channels[0] if len(out_channels) == 1 else np.stack(out_channels)
        write_ims(
            dst, volume, geometry, shuffle=shuffle, progress=progress_callback,
        )
    else:
        report.mode = "streamed"
        slab_z = None
        if slab_gb is None:
            nlm_reserve = (
                preclean.nlm_max_gb
                if (preclean is not None and preclean.denoise
                    and preclean.nlm_gpu and HAS_CUPY)
                else 0.0
            )
            slab_z = _auto_slab_z(ny, nx, psf.shape, halo, nz,
                                  params.pad_width, reserve_gb=nlm_reserve)
            if slab_z is not None:
                _status(f"auto slab: {slab_z} z fits GPU-whole dispatch")
        if slab_z is None:
            gb = slab_gb if slab_gb is not None else 1.0
            slab_z = max(halo * 2, int(gb * 1024**3 / (ny * nx * 4)))
        n_slabs = int(np.ceil(nz / slab_z))
        report.slab_z, report.n_slabs = slab_z, n_slabs
        _status(
            f"{src.name}: {nz}x{ny}x{nx}, {volume_gb:.1f} GB/channel -> "
            f"streamed, {n_slabs} slabs of {slab_z} z (halo {halo})"
        )

        prefetch = _SlabPrefetcher(
            src, ch_list, nz, ny, nx, slab_z, halo, _pre,
        )
        try:
            def read_slab(c_idx: int, z0: int, z1: int) -> np.ndarray:
                t_slab = time.time()
                block, lo = prefetch.get(c_idx, z0, z1)
                result = deconvolve(
                    block, psf, params, status_callback=status_callback,
                )
                if HAS_CUPY:
                    # Return every byte to the driver so the next slab's
                    # dispatch sees full free VRAM -- retained pool blocks and
                    # cached cuFFT work areas otherwise push it into the 10x
                    # slower hybrid path.  Plan re-creation costs ~1 s/slab.
                    import cupy as cp

                    cp.get_default_memory_pool().free_all_blocks()
                    cp.fft.config.get_plan_cache().clear()
                trimmed = result.image[z0 - lo:(z0 - lo) + (z1 - z0)]
                u16, clipped = _to_uint16(trimmed)
                report.clipped_voxels += clipped
                report.slab_times_s.append(round(time.time() - t_slab, 2))
                _status(
                    f"slab z[{z0}:{z1}] done in {report.slab_times_s[-1]:.1f} s"
                )
                return u16

            write_ims_streamed(
                dst,
                (len(ch_list), nz, ny, nx),
                np.uint16,
                read_slab,
                geometry,
                shuffle=shuffle,
                slab_z=slab_z,
                progress=progress_callback,
            )
        finally:
            prefetch.close()

    report.wall_time_s = round(time.time() - t0, 1)
    if report.clipped_voxels:
        _status(
            f"WARNING: {report.clipped_voxels} voxels exceeded uint16 range "
            f"and were clipped"
        )
    _status(f"{dst.name} written in {report.wall_time_s:.0f} s")

    _write_sidecar(dst, report, params, psf, psf_info)
    return report


def batch_deconvolve(
    paths: Sequence[str | Path],
    psf: np.ndarray,
    params: DeconvParams,
    status_callback: Callable[[str], None] | None = None,
    **kwargs,
) -> list[LightsheetReport]:
    """Run :func:`deconvolve_ims` over several files with shared settings.

    A failure in one file is logged (and written as an error sidecar) without
    stopping the remaining files.
    """
    reports: list[LightsheetReport] = []
    for i, p in enumerate(paths):
        p = Path(p)
        if status_callback is not None:
            status_callback(f"[{i + 1}/{len(paths)}] {p.name}")
        try:
            reports.append(
                deconvolve_ims(
                    p, psf, params, status_callback=status_callback, **kwargs,
                )
            )
        except Exception as exc:  # noqa: BLE001 -- batch must continue
            logger.exception(f"{p.name} failed")
            err = p.with_name(p.stem + "_decon.error.json")
            err.write_text(
                json.dumps({"source": str(p), "error": str(exc)}, indent=2),
                encoding="utf-8",
            )
            if status_callback is not None:
                status_callback(f"FAILED: {p.name} -- {exc}")
    return reports


def _write_sidecar(
    dst: Path,
    report: LightsheetReport,
    params: DeconvParams,
    psf: np.ndarray,
    psf_info: dict | None,
) -> None:
    """JSON provenance next to the output (style of :mod:`deconv.batch`)."""
    params_dict = asdict(params)
    if params_dict.get("noise_params") is not None:
        params_dict["noise_params"] = asdict(params.noise_params)
    sidecar = {
        "tool": "deconv.lightsheet",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "host": platform.node(),
        "report": asdict(report),
        "deconv_params": params_dict,
        "psf": {
            "shape": list(psf.shape),
            "sum": float(psf.sum()),
            **(psf_info or {}),
        },
    }
    path = dst.with_suffix(".decon.json")
    path.write_text(
        json.dumps(sidecar, indent=2, default=str, ensure_ascii=False),
        encoding="utf-8",
    )
    logger.info(f"Wrote sidecar: {path}")
