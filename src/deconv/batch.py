"""Multi-channel batch deconvolution runner.

Processes multiple files and channels sequentially, writing per-channel
TIFF outputs with provenance metadata and JSON sidecar files.
"""
from __future__ import annotations

import json
import logging
import threading
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

from .algorithm import DeconvParams, DeconvResult, deconvolve
from .io import VoxelSize, load_image, save_tiff
from .psf import MicroscopeParams, compute_psf, psf_fwhm_um

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class ChannelSpec:
    """Per-channel acquisition parameters.

    Parameters
    ----------
    channel_index : int
        Zero-based channel index in the source file.
    emission_nm : int
        Emission wavelength in nanometers.
    psf_params : MicroscopeParams
        Microscope parameters (with per-channel emission wavelength).
    """

    channel_index: int
    emission_nm: int
    psf_params: MicroscopeParams


@dataclass
class BatchJob:
    """Specification for deconvolving one input file (all listed channels).

    Parameters
    ----------
    input_path : Path
        Path to the source image (.ims, .tif, .czi).
    output_dir : Path
        Directory for output TIFF and sidecar files.
    channels : list[ChannelSpec]
        Channels to deconvolve.
    deconv_params : DeconvParams
        Deconvolution algorithm parameters (shared across channels).
    output_suffix : str
        Suffix appended to the stem before the channel tag.
    output_dtype : str
        Output data type: ``"uint16"`` or ``"float32"``.
    overwrite : bool
        Re-process channels whose output already exists.
    """

    input_path: Path
    output_dir: Path
    channels: list[ChannelSpec]
    deconv_params: DeconvParams
    output_suffix: str = "_deconv"
    output_dtype: str = "uint16"
    overwrite: bool = False


@dataclass
class BatchResult:
    """Outcome of deconvolving a single channel within a job.

    Parameters
    ----------
    job_index : int
        Index of the parent :class:`BatchJob` in the submitted list.
    channel_index : int
        Channel index that was processed.
    input_path : Path
        Source file path.
    output_path : Path or None
        Path to the written TIFF, or ``None`` on failure / skip.
    success : bool
        ``True`` if deconvolution and save completed without error.
    error : str or None
        Traceback string when ``success`` is ``False``.
    n_iterations : int
        Number of RL iterations actually executed.
    wall_time_s : float
        Wall-clock time for this channel (seconds).
    """

    job_index: int
    channel_index: int
    input_path: Path
    output_path: Path | None
    success: bool
    error: str | None = None
    n_iterations: int = 0
    wall_time_s: float = 0.0


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _output_path_for(job: BatchJob, ch: ChannelSpec) -> Path:
    """Build the output TIFF path for a given job and channel."""
    stem = job.input_path.stem
    return job.output_dir / f"{stem}{job.output_suffix}_ch{ch.channel_index}.tif"


def _cast_output(image: np.ndarray, dtype_str: str) -> np.ndarray:
    """Cast deconvolved float32 image to the requested output dtype."""
    if dtype_str == "float32":
        return image.astype(np.float32)
    # uint16: clip and scale to full range
    img = image.astype(np.float64)
    lo, hi = img.min(), img.max()
    if hi - lo > 0:
        img = (img - lo) / (hi - lo) * 65535.0
    return np.clip(img, 0, 65535).astype(np.uint16)


def _build_provenance(
    job: BatchJob,
    ch: ChannelSpec,
    voxel_size: VoxelSize,
    psf: np.ndarray,
    result: DeconvResult,
) -> dict:
    """Assemble a provenance dict for the sidecar / TIFF metadata."""
    lat_fwhm, ax_fwhm = psf_fwhm_um(psf, voxel_size)
    p = ch.psf_params
    dp = job.deconv_params
    return {
        "deconv_date": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "input_file": str(job.input_path),
        "channel_index": ch.channel_index,
        "emission_nm": ch.emission_nm,
        "na": p.numerical_aperture,
        "immersion_ri": p.immersion_ri,
        "sample_ri": p.sample_ri,
        "pinhole_au": p.pinhole_au,
        "voxel_z_um": voxel_size.z_um,
        "voxel_xy_um": voxel_size.x_um,
        "psf_fwhm_lateral_um": round(lat_fwhm, 4),
        "psf_fwhm_axial_um": round(ax_fwhm, 4),
        "n_iterations_run": result.n_iterations,
        "converged": result.converged,
        "snr": dp.snr,
        "butterworth_order": dp.butterworth_order,
        "butterworth_cutoff": dp.butterworth_cutoff,
        "output_dtype": job.output_dtype,
    }


def _write_error_sidecar(path: Path, job: BatchJob, ch: ChannelSpec, tb: str) -> None:
    """Write a JSON sidecar recording a processing failure."""
    error_info = {
        "deconv_date": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "input_file": str(job.input_path),
        "channel_index": ch.channel_index,
        "emission_nm": ch.emission_nm,
        "success": False,
        "error": tb,
    }
    sidecar = path.with_suffix(".json")
    sidecar.write_text(
        json.dumps(error_info, indent=2, default=str, ensure_ascii=False),
        encoding="utf-8",
    )
    logger.info(f"Wrote error sidecar: {sidecar}")


def _is_stopped(stop_event: threading.Event | None) -> bool:
    """Check whether the caller has requested cancellation."""
    return stop_event is not None and stop_event.is_set()


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def run_batch(
    jobs: list[BatchJob],
    progress_callback: Callable | None = None,
    stop_event: threading.Event | None = None,
) -> list[BatchResult]:
    """Run a list of deconvolution jobs sequentially.

    Parameters
    ----------
    jobs : list[BatchJob]
        Batch specifications. Each job can contain multiple channels.
    progress_callback : callable or None
        Called as ``progress_callback(job_idx, channel_idx, iteration, delta)``
        after each RL iteration.  *iteration* is 1-based; *delta* is the
        convergence metric change since the previous iteration.
    stop_event : threading.Event or None
        If set, processing stops at the next job/channel boundary.

    Returns
    -------
    list[BatchResult]
        One result per channel across all jobs.
    """
    results: list[BatchResult] = []

    for job_idx, job in enumerate(jobs):
        if _is_stopped(stop_event):
            logger.info("Batch stopped by caller before job %d.", job_idx)
            break

        job.output_dir.mkdir(parents=True, exist_ok=True)
        logger.info(
            "Job %d/%d: %s (%d channels)",
            job_idx + 1, len(jobs), job.input_path.name, len(job.channels),
        )

        for ch in job.channels:
            if _is_stopped(stop_event):
                logger.info(
                    "Batch stopped by caller before job %d ch %d.",
                    job_idx, ch.channel_index,
                )
                break

            out_path = _output_path_for(job, ch)

            # Skip existing unless overwrite requested
            if out_path.exists() and not job.overwrite:
                logger.info("Skipping existing output: %s", out_path)
                results.append(BatchResult(
                    job_index=job_idx,
                    channel_index=ch.channel_index,
                    input_path=job.input_path,
                    output_path=out_path,
                    success=True,
                    n_iterations=0,
                    wall_time_s=0.0,
                ))
                continue

            t0 = time.perf_counter()
            try:
                # Load channel
                logger.info(
                    "Loading ch %d from %s",
                    ch.channel_index, job.input_path.name,
                )
                image, voxel_size = load_image(
                    job.input_path, channel=ch.channel_index,
                )

                # Compute PSF
                logger.info(
                    "Computing PSF for ch %d (em=%d nm)",
                    ch.channel_index, ch.emission_nm,
                )
                psf = compute_psf(ch.psf_params)

                # Build per-iteration progress wrapper
                _cb: Callable | None = None
                if progress_callback is not None:
                    def _cb(iteration: int, delta: float,
                            _ji: int = job_idx, _ci: int = ch.channel_index) -> None:
                        progress_callback(_ji, _ci, iteration, delta)

                # Deconvolve
                logger.info(
                    "Deconvolving ch %d (%s, %d iter max)",
                    ch.channel_index, image.shape, job.deconv_params.n_iterations,
                )
                result: DeconvResult = deconvolve(
                    image, psf, job.deconv_params, progress_callback=_cb,
                )

                # Cast and save
                out_image = _cast_output(result.image, job.output_dtype)
                provenance = _build_provenance(job, ch, voxel_size, psf, result)
                save_tiff(
                    out_image, out_path, voxel_size, provenance=provenance,
                )

                wall = time.perf_counter() - t0
                logger.info(
                    "Job %d ch %d done: %d iter, %.1f s -> %s",
                    job_idx, ch.channel_index,
                    result.n_iterations, wall, out_path,
                )
                results.append(BatchResult(
                    job_index=job_idx,
                    channel_index=ch.channel_index,
                    input_path=job.input_path,
                    output_path=out_path,
                    success=True,
                    n_iterations=result.n_iterations,
                    wall_time_s=wall,
                ))

            except Exception:
                wall = time.perf_counter() - t0
                tb = traceback.format_exc()
                logger.error(
                    "Job %d ch %d FAILED (%.1f s):\n%s",
                    job_idx, ch.channel_index, wall, tb,
                )
                # Write error details to sidecar so the failure is inspectable
                _write_error_sidecar(out_path, job, ch, tb)
                results.append(BatchResult(
                    job_index=job_idx,
                    channel_index=ch.channel_index,
                    input_path=job.input_path,
                    output_path=None,
                    success=False,
                    error=tb,
                    wall_time_s=wall,
                ))

    succeeded = sum(1 for r in results if r.success)
    failed = sum(1 for r in results if not r.success)
    logger.info("Batch complete: %d succeeded, %d failed.", succeeded, failed)
    return results
