"""Pre-cleaning for lightsheet volumes: per-plane flicker correction and
Anscombe-domain 3D non-local-means denoising.

Both steps run before Richardson-Lucy deconvolution (:mod:`deconv.lightsheet`).

Flicker
    SPIM stacks carry plane-to-plane illumination/exposure fluctuation that is
    invisible in the blurred data but is amplified into z-stripes by axial
    deconvolution.  :func:`compute_flicker_gain` estimates one gain per plane
    from the foreground intensity trend (smooth trend / observed series), in a
    single streamed pass over the file, so the correction is identical whether
    the volume is later processed whole or in slabs.

Denoise
    Gain-calibrated Anscombe transform (Poisson -> ~unit-variance Gaussian)
    followed by 3D non-local means.  The photon gain is estimated from the
    patch-wise variance/mean slope.  NLM runs on the GPU when CuPy is
    available (:mod:`deconv.nlm_gpu`, two orders of magnitude faster than the
    threaded skimage path, which stays as the fallback).
"""
from __future__ import annotations

import logging
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import h5py
import numpy as np
from scipy.ndimage import gaussian_filter1d

from .nlm_gpu import HAS_CUPY, denoise_nlm_gpu, nlm_search_window

logger = logging.getLogger(__name__)

# skimage's fast-mode NLM approximates the exponential weight, which makes it
# suppress mid-range patch distances harder than the exact formula does; its
# equivalent strength therefore sits at a smaller h.  ``nlm_h`` is always
# quoted in the exact (GPU) convention and rescaled here for the fallback, so
# results do not shift much with the dispatch.  The factor was measured by
# matching the two outputs by RMS on three synthetic volumes (bright textured,
# dim sparse, high-contrast edges): the ratio runs 0.50-1.05 with a median of
# 0.74, so the match is approximate -- the two weight functions are not related
# by a pure rescale, and the best factor depends on image content.  skimage's
# response also saturates near h 1.1 and degrades sharply above it (7 dB of
# PSNR between h 1.0 and 1.5 on a Poisson test volume), so the rescaled value
# is clamped short of that cliff; on bright, high-contrast data the fallback
# will then smooth slightly less than the GPU path.
CPU_H_SCALE = 0.7
CPU_H_MAX = 1.1


def _cpu_equivalent_h(h_rel: float) -> float:
    """Strength for the skimage fallback matching *h_rel* in exact units."""
    return min(h_rel * CPU_H_SCALE, CPU_H_MAX)


@dataclass
class PrecleanParams:
    """Configuration for the pre-cleaning stage.

    Parameters
    ----------
    flicker : bool
        Apply per-plane gain correction.  Off by default: estimating the curve
        costs a second full streamed pass over the file (~3x the wall time of
        the deconvolution itself on gzip-compressed IMS), and on fused Luxendo
        output the correction is usually idle -- measured on the x2 aSMA stack
        (2840 planes, 2026-08-24) the median per-plane gain was 1.000 exactly,
        82% of planes moved by under 0.5%, and everything above 5% sat in one
        contiguous 14-plane glitch at z 366-379.  Turn it on for stacks that
        actually show banding.
    flicker_ref_sigma : float
        Z-Gaussian sigma (planes) of the reference used by the ratio
        estimator; fluctuation faster than this scale is treated as flicker.
    flicker_max_correction : float
        Per-plane gain is clipped to [1/x, x].
    denoise : str or None
        ``None`` or ``"nlm"`` (Anscombe + 3D non-local means).
    photon_gain : float or None
        Counts per photon for the Anscombe transform; ``None`` estimates it
        from the data (patch variance/mean slope).
    nlm_h : float
        NLM filtering strength relative to the Anscombe-domain noise sigma
        (which is ~1), in the exact-NLM convention.  1.2-2.0 typical; higher
        = smoother.  The skimage fallback is rescaled (:data:`CPU_H_SCALE`)
        so both paths smooth alike.
    nlm_patch_size, nlm_patch_distance : int
        Patch edge length and lateral search half-width, in voxels.
    nlm_gpu : bool
        Use the CuPy NLM when available.  Off forces the skimage path.
    nlm_voxel_size_um : tuple of float or None
        ``(z, y, x)`` spacing.  When set, the Z search half-width shrinks to
        the anisotropy ratio -- typically a 2-3x saving at no cost in quality,
        since patches several microns apart in Z carry no information.
    nlm_search_z : int or None
        Explicit Z search half-width, overriding *nlm_voxel_size_um*.
    nlm_max_gb : float
        VRAM budget for the GPU NLM working set; larger blocks are tiled in Z.
        Kept modest because the deconvolution owns the rest of the card.
    nlm_workers : int
        Thread count for the chunk-parallel skimage fallback (its kernel
        releases the GIL).  0 picks ``min(32, cpu_count)``.
    """

    flicker: bool = False
    flicker_ref_sigma: float = 2.0
    flicker_max_correction: float = 1.3
    denoise: str | None = None
    photon_gain: float | None = None
    nlm_h: float = 1.5
    nlm_patch_size: int = 3
    nlm_patch_distance: int = 5
    nlm_gpu: bool = True
    nlm_voxel_size_um: tuple[float, float, float] | None = None
    nlm_search_z: int | None = None
    nlm_max_gb: float = 4.0
    nlm_workers: int = 0


# ---------------------------------------------------------------------------
# Flicker
# ---------------------------------------------------------------------------

def _otsu(values: np.ndarray, nbins: int = 256) -> float:
    """Otsu threshold of a 1D sample (minimal reimplementation)."""
    hist, edges = np.histogram(values, bins=nbins)
    hist = hist.astype(np.float64)
    centers = (edges[:-1] + edges[1:]) / 2
    w0 = np.cumsum(hist)
    w1 = w0[-1] - w0
    m0 = np.cumsum(hist * centers)
    mu0 = np.divide(m0, w0, out=np.zeros_like(m0), where=w0 > 0)
    mu1 = np.divide(m0[-1] - m0, w1, out=np.zeros_like(m0), where=w1 > 0)
    var_between = w0 * w1 * (mu0 - mu1) ** 2
    return float(centers[int(np.argmax(var_between))])


def foreground_threshold(src: str | Path, channel: int = 0) -> float:
    """Otsu threshold computed on a coarse pyramid level (fast)."""
    with h5py.File(str(src), "r") as f:
        levels = sorted(int(k.split()[-1]) for k in f["DataSet"])
        lvl = min(3, levels[-1])
        d = f[f"DataSet/ResolutionLevel {lvl}/TimePoint 0/Channel {channel}/Data"][:]
    vals = d[d > 0].astype(np.float32)
    if vals.size < 1000:
        return 0.0
    return _otsu(vals)


def compute_flicker_gain(
    src: str | Path,
    channel: int = 0,
    shape_zyx: tuple[int, int, int] | None = None,
    threshold: float | None = None,
    ref_sigma: float = 2.0,
    max_correction: float = 1.3,
    slab_z: int = 256,
    min_fg_voxels: int = 200,
    max_fg_sample: int = 100_000,
    n_passes: int = 2,
    status_callback: Callable[[str], None] | None = None,
) -> dict:
    """Estimate one multiplicative gain per Z plane from the file.

    Ratio estimator: each plane is compared against the volume smoothed along
    Z with a Gaussian of *ref_sigma* planes.  Real structure appears in both
    plane and reference and cancels in the ratio; only plane-wise gain
    fluctuation faster than ~ref_sigma survives.  ``gain[z]`` is the median of
    ``ref/plane`` over foreground voxels -- robust to bright structures and
    Poisson noise.  Slow axial intensity trends are deliberately left alone
    (they are usually real: absorption, sheet divergence).

    Returns a dict with ``gain`` (float32, one per plane), the raw per-plane
    ratio ``ratio``, the foreground mean ``series`` (for plotting), and the
    ``threshold`` used.  Planes with fewer than *min_fg_voxels* foreground
    voxels keep gain 1.
    """
    src = Path(src)
    if threshold is None:
        threshold = foreground_threshold(src, channel)
    halo = int(np.ceil(4 * ref_sigma))

    with h5py.File(str(src), "r") as f:
        dset = f[f"DataSet/ResolutionLevel 0/TimePoint 0/Channel {channel}/Data"]
        nz, ny, nx = shape_zyx if shape_zyx is not None else dset.shape

        def _measure(gain_total: np.ndarray, record_series: bool):
            """One streamed pass: per-plane median of ref/plane on the
            gain-corrected volume."""
            ratio = np.full(nz, np.nan)
            series = np.full(nz, np.nan)
            rng = np.random.default_rng(0)
            for z0 in range(0, nz, slab_z):
                z1 = min(z0 + slab_z, nz)
                lo, hi = max(0, z0 - halo), min(nz, z1 + halo)
                block = dset[lo:hi, :ny, :nx].astype(np.float32)
                block *= gain_total[lo:hi, None, None]
                ref = gaussian_filter1d(
                    block, sigma=ref_sigma, axis=0, mode="nearest",
                )
                for z in range(z0, z1):
                    plane = block[z - lo]
                    rp = ref[z - lo]
                    m = (plane > threshold) & (rp > threshold)
                    n_fg = int(m.sum())
                    if n_fg < min_fg_voxels:
                        continue
                    vp = plane[m]
                    vr = rp[m]
                    if n_fg > max_fg_sample:
                        sel = rng.choice(n_fg, max_fg_sample, replace=False)
                        vp, vr = vp[sel], vr[sel]
                    ratio[z] = float(np.median(vr / vp))
                    if record_series:
                        series[z] = float(vp.mean())
                if status_callback is not None:
                    status_callback(f"flicker scan z[{z0}:{z1}]")
            return ratio, series

        # The measured ratio is (G*f)/f (G = Gaussian along z, f = residual
        # flicker): the reference itself contains the smoothed flicker, so in
        # log domain log m = -(I - S) log f, solved exactly per frequency.
        # Components slower than the reference scale (1-s_hat < 0.25) are
        # deliberately not corrected -- slow axial trends are usually real.
        # The median-ratio measurement underestimates the flicker amplitude
        # (selection and denominator-noise bias), so a second pass measures
        # and removes the residual on the corrected volume.
        s_hat = np.exp(-2.0 * (np.pi * np.fft.fftfreq(nz) * ref_sigma) ** 2)
        transfer = np.where(
            (1.0 - s_hat) >= 0.1, 1.0 / np.maximum(1.0 - s_hat, 1e-6), 0.0,
        )

        gain = np.ones(nz)
        ratio = series = None
        for p in range(max(int(n_passes), 1)):
            ratio, s = _measure(gain, record_series=(p == 0))
            if p == 0:
                series = s
            valid = np.isfinite(ratio)
            if valid.sum() < 10:
                if p == 0:
                    logger.warning(
                        "flicker: too few foreground planes -- gain disabled"
                    )
                break
            log_m = np.where(
                valid, np.log(ratio, where=valid, out=np.zeros(nz)), 0.0,
            )
            log_f = -np.real(np.fft.ifft(np.fft.fft(log_m) * transfer))
            step = np.exp(-log_f)
            step[~valid] = 1.0
            gain *= step
            gain = np.clip(gain, 1.0 / max_correction, max_correction)

    logger.info(
        "flicker: threshold=%.1f, gain range [%.3f, %.3f], "
        "residual plane-to-plane scatter %.2f%%",
        threshold, gain.min(), gain.max(),
        100 * float(np.nanstd(ratio - 1.0)),
    )
    return {"gain": gain.astype(np.float32), "ratio": ratio,
            "series": series, "threshold": float(threshold)}


def apply_flicker(block: np.ndarray, gain: np.ndarray, z0: int) -> np.ndarray:
    """Multiply each plane of *block* (starting at global plane *z0*) by its gain."""
    g = gain[z0:z0 + block.shape[0]].astype(np.float32)
    return block * g[:, None, None]


# ---------------------------------------------------------------------------
# Photon gain estimation (variance/mean slope)
# ---------------------------------------------------------------------------

def estimate_photon_gain(
    volume: np.ndarray,
    patch: int = 8,
    n_max: int = 20000,
    seed: int = 0,
) -> float:
    """Estimate counts-per-photon from patch statistics (var ~= gain * mean).

    Patches are drawn on a grid, their (mean, variance) pairs binned by mean,
    and the slope fitted through binned medians -- robust to structure because
    textured patches inflate variance and are suppressed by the median.
    """
    v = volume
    step = max(patch, int(round((v.size / n_max) ** (1 / 3))))
    zs = range(0, v.shape[0] - patch, step)
    ys = range(0, v.shape[1] - patch, step)
    xs = range(0, v.shape[2] - patch, step)
    means, variances = [], []
    for z in zs:
        for y in ys:
            for x in xs:
                p = v[z:z + patch, y:y + patch, x:x + patch]
                means.append(float(p.mean()))
                variances.append(float(p.var()))
    means = np.array(means)
    variances = np.array(variances)
    ok = means > 0
    means, variances = means[ok], variances[ok]
    if means.size < 50:
        logger.warning("photon gain: too few patches, assuming gain 1")
        return 1.0

    # Bin by mean and take a LOW quantile of variance per bin: textured
    # patches inflate variance far above the noise floor, so the lower
    # envelope tracks the noise-only variance/mean relation.
    order = np.argsort(means)
    means, variances = means[order], variances[order]
    n_bins = 20
    edges = np.quantile(means, np.linspace(0, 1, n_bins + 1))
    bm, bv = [], []
    for i in range(n_bins):
        sel = (means >= edges[i]) & (means < edges[i + 1])
        if sel.sum() >= 10:
            bm.append(np.median(means[sel]))
            bv.append(np.quantile(variances[sel], 0.1))
    bm, bv = np.array(bm), np.array(bv)
    if bm.size < 3:
        return 1.0
    slope = float(np.polyfit(bm, bv, 1)[0])
    gain = float(np.clip(slope, 0.05, 100.0))
    logger.info("photon gain estimate: %.3f counts/photon (%d patches)",
                gain, means.size)
    return gain


# ---------------------------------------------------------------------------
# Anscombe + 3D NLM
# ---------------------------------------------------------------------------

def _nlm_worker(args):
    """Denoise one Anscombe-domain chunk.

    Thread-based: skimage's NLM kernel is Cython nogil, so threads
    parallelize it without the spawn/pickling hazards of process pools
    (Windows re-imports ``__main__`` in spawned children).
    """
    chunk, h, patch_size, patch_distance = args
    from skimage.restoration import denoise_nl_means
    return denoise_nl_means(
        chunk, h=h, sigma=1.0, patch_size=patch_size,
        patch_distance=patch_distance, fast_mode=True,
        preserve_range=True,
    ).astype(np.float32)


def _nlm_cpu(
    a: np.ndarray,
    h_rel: float,
    patch_size: int,
    patch_distance: int,
    workers: int,
    chunk_z: int | None,
) -> np.ndarray:
    """Threaded skimage NLM over Z-chunks with halo (GPU fallback).

    Chunks carry a halo of ``patch_distance + patch_size`` so their interiors
    match an unchunked run.  The chunk height is derived from the worker count
    rather than fixed: a tall chunk wastes cores on a short block, a thin one
    pays the halo twice over, and the balance depends on both.
    """
    halo = patch_distance + patch_size
    nz = a.shape[0]
    if workers <= 0:
        workers = min(32, os.cpu_count() or 1)
    if chunk_z is None:
        chunk_z = max(2 * halo, int(np.ceil(nz / workers)))

    jobs, spans = [], []
    for z0 in range(0, nz, chunk_z):
        z1 = min(z0 + chunk_z, nz)
        lo, hi = max(0, z0 - halo), min(nz, z1 + halo)
        jobs.append((a[lo:hi], h_rel, patch_size, patch_distance))
        spans.append((z0, z1, lo))

    out = np.empty_like(a)
    if workers > 1 and len(jobs) > 1:
        with ThreadPoolExecutor(max_workers=min(workers, len(jobs))) as pool:
            for (z0, z1, lo), res in zip(spans, pool.map(_nlm_worker, jobs)):
                out[z0:z1] = res[z0 - lo:z1 - lo]
    else:
        for (z0, z1, lo), job in zip(spans, jobs):
            out[z0:z1] = _nlm_worker(job)[z0 - lo:z1 - lo]
    return out


def denoise_anscombe_nlm(
    block: np.ndarray,
    photon_gain: float,
    h_rel: float = 1.5,
    patch_size: int = 3,
    patch_distance: int = 5,
    workers: int = 0,
    chunk_z: int | None = None,
    use_gpu: bool = True,
    voxel_size_um: tuple[float, float, float] | None = None,
    search_z: int | None = None,
    max_gb: float = 4.0,
) -> np.ndarray:
    """Anscombe transform, 3D non-local means, algebraic inverse.

    Runs on the GPU when CuPy is available and *use_gpu* is set, otherwise on
    threaded skimage with *h_rel* rescaled by :data:`CPU_H_SCALE` so the two
    paths smooth alike.

    Parameters
    ----------
    block : ndarray
        Float volume in counts.
    photon_gain : float
        Counts per photon, for the variance-stabilizing transform.
    h_rel : float
        Filtering strength in units of the stabilized noise sigma.
    patch_size, patch_distance : int
        Patch edge length and lateral search half-width, in voxels.
    workers : int
        Threads for the CPU fallback; 0 picks ``min(32, cpu_count)``.
    chunk_z : int or None
        Z-chunk height for the CPU fallback; ``None`` derives it from
        *workers*.
    use_gpu : bool
        Prefer the CuPy path.
    voxel_size_um : tuple of float or None
        ``(z, y, x)`` spacing; shrinks the Z search window to match the
        physical anisotropy.
    search_z : int or None
        Explicit Z search half-width, overriding *voxel_size_um*.
    max_gb : float
        VRAM budget for the GPU path.

    Returns
    -------
    ndarray
        Denoised float32 volume in counts.
    """
    g = max(photon_gain, 1e-3)
    a = (2.0 * np.sqrt(np.clip(block, 0, None) / g + 0.375)).astype(np.float32)

    if use_gpu and HAS_CUPY:
        window = nlm_search_window(patch_distance, voxel_size_um)
        if search_z is not None:
            window = (max(1, int(search_z)), window[1], window[2])
        try:
            out = denoise_nlm_gpu(
                a, h=h_rel, sigma=1.0, patch_size=patch_size,
                patch_distance=patch_distance, search_window=window,
                max_gb=max_gb,
            )
        except Exception as exc:       # OOM or a driver hiccup: keep going
            logger.warning("GPU NLM failed (%s) -- falling back to CPU", exc)
            out = _nlm_cpu(a, _cpu_equivalent_h(h_rel), patch_size,
                           patch_distance, workers, chunk_z)
    else:
        out = _nlm_cpu(a, _cpu_equivalent_h(h_rel), patch_size,
                       patch_distance, workers, chunk_z)

    # Algebraic inverse (bias negligible for counts >~ 5 photons)
    return (g * ((out / 2.0) ** 2 - 0.375)).astype(np.float32)


def preclean_block(
    block: np.ndarray,
    z0: int,
    params: PrecleanParams,
    gain: np.ndarray | None = None,
    photon_gain: float | None = None,
) -> np.ndarray:
    """Apply the configured pre-cleaning to one float32 (sub)volume.

    *z0* is the block's global starting plane (for flicker gain lookup).
    """
    if params.flicker and gain is not None:
        block = apply_flicker(block, gain, z0)
    if params.denoise == "nlm":
        pg = photon_gain if photon_gain is not None else params.photon_gain
        if pg is None:
            pg = estimate_photon_gain(block)
        block = denoise_anscombe_nlm(
            block, pg, h_rel=params.nlm_h,
            patch_size=params.nlm_patch_size,
            patch_distance=params.nlm_patch_distance,
            workers=params.nlm_workers,
            use_gpu=params.nlm_gpu,
            voxel_size_um=params.nlm_voxel_size_um,
            search_z=params.nlm_search_z,
            max_gb=params.nlm_max_gb,
        )
    return block
