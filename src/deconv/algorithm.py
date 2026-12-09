"""Accelerated Richardson-Lucy deconvolution with Butterworth regularization.

Features:
- Biggs-Andrews vector acceleration (5-10x faster convergence)
- OTF-matched Butterworth frequency-domain regularization on correction
- Intensity-preserving normalization
- Pre-computed PSF FFTs reused across iterations
- scipy.fft with workers=-1 (all CPU cores) / CuPy GPU path
- Tiered dispatch: GPU whole -> GPU hybrid -> 3D brick -> CPU
"""
from __future__ import annotations

import time
import numpy as np
from dataclasses import dataclass, field
from typing import Callable
import logging

logger = logging.getLogger(__name__)

try:
    import cupy as cp

    HAS_CUPY = True
except ImportError:
    HAS_CUPY = False

from .noise import NoiseParams


@dataclass
class DeconvParams:
    n_iterations: int = 50
    butterworth_order: int = 10  # roll-off steepness (0 = no freq filtering)
    butterworth_cutoff: float = 0.5  # fraction of Nyquist [0, 1]
    snr: float = 20.0  # controls Wiener regularization strength: lambda = 1/snr^2
    roughness: float = 0.0  # Good's roughness spatial penalty (0=off, 0.001-0.01 typical)
    min_iterations: int = 0  # force at least N iterations before convergence check
    bg_every_n: int = 0  # iterative background subtraction interval (0=off)
    noise_params: NoiseParams | None = None  # None = pure Poisson
    convergence_threshold: float = 1e-2
    use_gpu: bool = False
    voxel_size_um: tuple | None = None  # (z, y, x) for anisotropic Butterworth
    pad_mode: str = "constant"  # zero-pad; reflect creates edge artifacts
    pad_width: int = 16
    acuity: float = 0.0  # post-deconv filter: -1.0=smooth, 0=off, +1.0=sharpen
    skip_rl: bool = False  # True = background reduction only
    slab_overlap_px: int = 16  # Z overlap between depth-variant slabs


@dataclass
class DeconvResult:
    image: np.ndarray
    history: list[float] = field(default_factory=list)
    n_iterations: int = 0
    converged: bool = False
    cancelled: bool = False
    wall_time_s: float = 0.0
    slab_boundaries: list[int] = field(default_factory=list)


# ---- Status helper ----

def _status(cb: Callable[[str], None] | None, msg: str) -> None:
    """Emit a status message to both callback and logger."""
    logger.info(msg)
    if cb is not None:
        cb(msg)


# ---- Huygens-style parameter mapping ----

def params_from_snr(
    snr: float = 20.0,
    quality: str = "standard",
    background: str = "auto",
    background_value: float = 0.0,
    acuity: float = 0.0,
    use_gpu: bool = False,
    image: np.ndarray | None = None,
    skip_rl: bool = False,
) -> DeconvParams:
    """Build DeconvParams from Huygens-style controls.

    Parameters
    ----------
    snr : float
        Signal-to-noise ratio (1-50). Higher = sharper, less filtering.
    quality : str
        'fast', 'standard', 'high', 'brave'.
    background : str
        'auto', 'manual', 'none'.
    """
    # Quality presets: (n_iter, roughness, conv_thresh, min_iter)
    quality_map = {
        "fast":     ( 30, 0.010, 1e-4,  15),
        "standard": ( 50, 0.025, 1e-5,  25),
        "high":     (100, 0.040, 1e-6,  50),
        "brave":    (200, 0.050, 1e-7, 100),
    }
    n_iter, roughness, conv_thresh, min_iter = quality_map.get(
        quality, quality_map["standard"]
    )

    # Butterworth cutoff as fraction of OTF support to preserve.
    # The filter prevents noise amplification beyond the OTF edge.
    # Values are placed near the OTF support boundary, not inside it.
    if snr <= 5:
        bw_cutoff = 0.65
    elif snr <= 10:
        bw_cutoff = 0.75
    elif snr <= 20:
        bw_cutoff = 0.85
    elif snr <= 35:
        bw_cutoff = 0.90
    else:
        bw_cutoff = 0.95
    bw_order = 10

    # SNR-dependent roughness: lower SNR -> stronger spatial regularization
    roughness *= max(1.0, 10.0 / max(snr, 1.0))

    # Background
    noise_params = None
    if background == "auto" and image is not None:
        bg = float(np.percentile(image, 5.0))
        noise_params = NoiseParams(1.0, 0.0, bg)
    elif background == "manual":
        noise_params = NoiseParams(1.0, 0.0, background_value)

    if noise_params is None and image is not None:
        logger.warning(
            "noise_params is None -- noise-aware deconvolution is available "
            "via the noise estimation widget"
        )

    return DeconvParams(
        n_iterations=n_iter,
        butterworth_order=bw_order,
        butterworth_cutoff=bw_cutoff,
        snr=snr,
        roughness=roughness,
        min_iterations=min_iter,
        noise_params=noise_params,
        convergence_threshold=conv_thresh,
        use_gpu=use_gpu,
        acuity=acuity,
        skip_rl=skip_rl,
    )


# ---- epsilon ----
_EPS = np.float32(1e-7)


def deconvolve_depth_variant(
    image: np.ndarray,
    psf_stack: list,
    params: DeconvParams,
    overlap: int | None = None,
    progress_callback: Callable | None = None,
    status_callback: Callable[[str], None] | None = None,
    stop_event: "threading.Event | None" = None,
) -> DeconvResult:
    """Depth-variant deconvolution using slab-specific PSFs.

    Each Z-slab is deconvolved with its depth-matched PSF, then
    overlapping regions are cosine-blended for seamless transitions.

    Parameters
    ----------
    image : np.ndarray (ZYX)
    psf_stack : list of ((z_start, z_end), psf) from compute_psf_stack
    params : DeconvParams
    overlap : int or None
        Overlap voxels between slabs. Default: half the PSF Z-size.
    status_callback : callable or None
        Called with status strings during processing.
    """
    t0 = time.time()
    image = image.astype(np.float32, copy=True)
    nz = image.shape[0]
    n_slabs = len(psf_stack)

    if overlap is None:
        overlap = params.slab_overlap_px

    _status(status_callback, f"Depth-variant: {n_slabs} slabs, overlap={overlap}")

    # Background is handled inside _rl_loop forward model -- not subtracted here

    # Process each slab -- store deconvolved results for Hann blending
    output = np.zeros_like(image)
    all_history = []
    slab_boundaries = []

    # Each entry: (z_lo, z_hi, z_start, z_end, deconv_image)
    slab_results = []

    cancelled = False
    for slab_idx, ((z_start, z_end), psf) in enumerate(psf_stack):
        # Check for cancellation between slabs
        if stop_event is not None and stop_event.is_set():
            cancelled = True
            _status(status_callback, "Depth-variant: cancelled between slabs")
            break

        # Expand slab with overlap
        z_lo = max(0, z_start - overlap)
        z_hi = min(nz, z_end + overlap)
        slab = image[z_lo:z_hi].copy()

        _status(
            status_callback,
            f"Slab {slab_idx+1}/{n_slabs}: z=[{z_lo},{z_hi}] "
            f"({z_hi-z_lo} slices)",
        )

        # Per-slab progress
        def _slab_cb(iteration, delta, _sidx=slab_idx):
            if progress_callback:
                global_iter = _sidx * params.n_iterations + iteration
                progress_callback(
                    global_iter, delta,
                    slab=_sidx + 1, n_slabs=n_slabs,
                    slab_iter=iteration, slab_max=params.n_iterations,
                )

        # Run standard deconvolution on this slab
        slab_params = DeconvParams(
            n_iterations=params.n_iterations,
            butterworth_order=params.butterworth_order,
            butterworth_cutoff=params.butterworth_cutoff,
            snr=params.snr,
            roughness=params.roughness,
            min_iterations=params.min_iterations,
            bg_every_n=params.bg_every_n,
            noise_params=params.noise_params,
            convergence_threshold=params.convergence_threshold,
            use_gpu=params.use_gpu,
            pad_mode=params.pad_mode,
            pad_width=params.pad_width,
            acuity=0.0,  # apply acuity only at the end
            skip_rl=params.skip_rl,
        )

        slab_result = deconvolve(
            slab, psf, slab_params, _slab_cb,
            status_callback=status_callback,
            stop_event=stop_event,
        )
        slab_boundaries.append(len(all_history))
        all_history.extend(slab_result.history)

        # If the inner deconvolve was cancelled, propagate
        if slab_result.cancelled:
            cancelled = True
            break

        slab_results.append((z_lo, z_hi, z_start, z_end, slab_result.image))

    # ---- Hann blending (Task A4) ----
    # Write central (non-overlap) region of each slab to output, then
    # blend overlap zones between adjacent slabs using _hann_blend.
    for idx, (z_lo, z_hi, z_start, z_end, slab_img) in enumerate(slab_results):
        # Offset of the nominal region within the extended slab
        core_start = z_start - z_lo   # local index of z_start in slab_img
        core_end = z_end - z_lo       # local index of z_end in slab_img

        # Write the central (non-overlap) region
        output[z_start:z_end] = slab_img[core_start:core_end]

    # Blend overlap zones between adjacent slabs
    for idx in range(len(slab_results) - 1):
        _, _, _, z_end_a, img_a = slab_results[idx]
        z_lo_b, _, z_start_b, _, img_b = slab_results[idx + 1]

        # The overlap zone in global coordinates is [z_start_b, z_end_a)
        # (where slab A's nominal end overlaps with slab B's nominal start)
        blend_start = z_start_b
        blend_end = z_end_a
        n_blend = blend_end - blend_start

        if n_blend <= 0:
            continue

        # In slab A: the overlap region is at the tail.
        # slab A covers [z_lo_a, z_hi_a), its nominal end is z_end_a.
        # The blend zone [blend_start, blend_end) maps to local indices
        # in slab A's deconvolved image.
        z_lo_a = slab_results[idx][0]
        local_a_start = blend_start - z_lo_a
        local_a_end = blend_end - z_lo_a
        tail_a = img_a[local_a_start:local_a_end]

        # In slab B: the overlap region is at the head.
        local_b_start = blend_start - z_lo_b
        local_b_end = blend_end - z_lo_b
        head_b = img_b[local_b_start:local_b_end]

        # Hann blend: rising half transitions from slab A to slab B
        t = np.hanning(2 * n_blend)[:n_blend]  # rising half: 0 -> ~1
        w = t[:, None, None].astype(output.dtype)
        output[blend_start:blend_end] = tail_a * (1.0 - w) + head_b * w

    output = np.clip(output, 0.0, None)

    if params.acuity != 0:
        _status(status_callback, f"Post-processing: acuity filter ({params.acuity:.2f})")
        output = _apply_acuity(output, params.acuity, voxel_size=params.voxel_size_um)

    return DeconvResult(
        image=output,
        history=all_history,
        slab_boundaries=slab_boundaries,
        n_iterations=sum(1 for _ in all_history),
        converged=not cancelled,
        cancelled=cancelled,
        wall_time_s=time.time() - t0,
    )


def deconvolve(
    image: np.ndarray,
    psf: np.ndarray,
    params: DeconvParams,
    progress_callback: Callable | None = None,
    status_callback: Callable[[str], None] | None = None,
    stop_event: "threading.Event | None" = None,
) -> DeconvResult:
    """Main entry point for 3D deconvolution.

    Dispatch order: GPU whole -> GPU hybrid -> 3D brick -> CPU.
    """
    t0 = time.time()

    image = image.astype(np.float32, copy=True)
    psf = psf.astype(np.float32, copy=False)

    if params.skip_rl:
        result = DeconvResult(image=image, n_iterations=0, converged=True)
    else:
        # Log butterworth and noise_floor settings for traceability
        _status(
            status_callback,
            f"butterworth order={params.butterworth_order} "
            f"cutoff={params.butterworth_cutoff}",
        )
        if params.noise_params is not None:
            _pcf = params.noise_params.photon_conversion_factor
            _rv = params.noise_params.readout_noise_variance
            noise_floor_info = f"noise_floor from readout_var={_rv:.2f} pcf={_pcf:.2f}"
            _status(status_callback, noise_floor_info)
            _status(
                status_callback,
                f"Background level: {params.noise_params.background_level:.1f} "
                f"(in forward model)",
            )

        # Pad
        pw = params.pad_width
        if pw > 0:
            image_padded = np.pad(image, [(pw, pw)] * 3, mode=params.pad_mode)
        else:
            image_padded = image

        # Dispatch: GPU whole -> GPU hybrid -> 3D brick -> CPU
        use_gpu = params.use_gpu and HAS_CUPY
        result = None

        if use_gpu:
            from .utils import estimate_memory_gb

            mem = estimate_memory_gb(
                image_padded.shape, psf.shape, use_gpu=True,
            )

            if mem["fits_gpu"]:
                _status(
                    status_callback,
                    f"Dispatch: GPU whole ({mem['peak_gb']:.1f} GB peak, "
                    f"FFT shape {mem['fft_shape']})",
                )
                try:
                    result = _deconvolve_gpu(
                        image_padded, psf, params, progress_callback,
                        status_callback=status_callback,
                        stop_event=stop_event,
                    )
                except Exception as exc:
                    logger.warning(f"GPU whole failed ({exc}).")
                    result = None

            if result is None and mem["fits_hybrid"]:
                _status(
                    status_callback,
                    f"Dispatch: GPU hybrid ({mem['hybrid_vram_gb']:.1f} GB VRAM, "
                    f"FFT shape {mem['fft_shape']})",
                )
                try:
                    result = _deconvolve_hybrid(
                        image_padded, psf, params, progress_callback,
                        status_callback=status_callback,
                        stop_event=stop_event,
                    )
                except Exception as exc:
                    logger.warning(f"GPU hybrid failed ({exc}).")
                    result = None

            if result is None:
                _status(status_callback, "Dispatch: GPU 3D brick decomposition")
                try:
                    result = _deconvolve_brick(
                        image_padded, psf, params, progress_callback,
                        status_callback=status_callback,
                        stop_event=stop_event,
                    )
                except Exception as exc:
                    logger.warning(
                        f"GPU brick failed ({exc}); falling back to CPU."
                    )

        if result is None:
            _status(status_callback, "Dispatch: CPU (all cores)")
            result = _deconvolve_cpu(
                image_padded, psf, params, progress_callback,
                status_callback=status_callback,
                stop_event=stop_event,
            )

        # Unpad
        if pw > 0:
            result.image = result.image[pw:-pw, pw:-pw, pw:-pw]

    result.image = np.clip(result.image, 0.0, None)

    if params.acuity != 0:
        _status(status_callback, f"Post-processing: acuity filter ({params.acuity:.2f})")
        result.image = _apply_acuity(result.image, params.acuity, voxel_size=params.voxel_size_um)

    result.wall_time_s = time.time() - t0
    _status(status_callback, f"Done in {result.wall_time_s:.1f}s")
    return result


# =========================================================================
# Edge apodization
# =========================================================================

def _tukey_taper(shape, margin, xp):
    """Build a separable 3D cosine taper to suppress FFT boundary ringing.

    Each axis gets a half-cosine ramp over ``margin`` voxels at both ends,
    equivalent to the flat-top portion of a Tukey window with alpha chosen
    so only the outermost ``margin`` voxels are tapered.
    """
    taper = xp.ones(shape, dtype=xp.float32)
    for axis in range(3):
        n = shape[axis]
        m = min(margin, n // 4)
        if m <= 0:
            continue
        ramp = xp.ones(n, dtype=xp.float32)
        t = xp.linspace(xp.float32(0), xp.float32(1), m, dtype=xp.float32)
        cos_ramp = xp.float32(0.5) * (
            xp.float32(1.0) - xp.cos(xp.float32(np.pi) * t)
        )
        ramp[:m] = cos_ramp
        ramp[n - m:] = cos_ramp[::-1]
        view_shape = [1, 1, 1]
        view_shape[axis] = n
        taper *= ramp.reshape(view_shape)
    return taper


# =========================================================================
# Post-processing
# =========================================================================


def _apply_acuity(image: np.ndarray, acuity: float,
                   voxel_size: tuple | None = None) -> np.ndarray:
    """Post-deconvolution acuity filter.

    Parameters
    ----------
    acuity : float
        -1.0 to +1.0 (maps from widget -100 to +100).
        Positive: unsharp mask (high-frequency boost).
        Negative: Gaussian smoothing (noise/ringing suppression).
        Zero: no-op.
    voxel_size : tuple or None
        (z_um, y_um, x_um). When provided, sigma is scaled per axis
        for physically isotropic smoothing.
    """
    from scipy.ndimage import gaussian_filter

    if acuity == 0:
        return image

    if acuity > 0:
        strength = min(acuity, 1.0)
        sigma = 0.8
        blurred = gaussian_filter(image, sigma=sigma)
        result = image + strength * (image - blurred)
        return np.clip(result, 0.0, None).astype(np.float32)
    else:
        base_sigma = abs(acuity) * 1.5  # -1.0 -> sigma=1.5 px
        if voxel_size is not None:
            vz, vy, vx = voxel_size
            # Isotropic in physical space: fewer Z voxels per um
            sigma = (base_sigma * vx / vz,
                     base_sigma,
                     base_sigma)
        else:
            sigma = base_sigma
        return gaussian_filter(image, sigma=sigma).astype(np.float32)


# =========================================================================
# Frequency-domain regularization masks
# =========================================================================

def _butterworth_apply(volume, cutoff, order, xp):
    """Apply Butterworth low-pass filter to a real-valued 3D volume.

    Parameters
    ----------
    volume : ndarray (ZYX)
        Real-valued volume (numpy or cupy).
    cutoff : float
        Cutoff as fraction of Nyquist (0..1+).
    order : int
        Butterworth roll-off steepness.
    xp : module
        numpy or cupy backend.

    Returns
    -------
    ndarray
        Filtered volume, same dtype and device as input.
    """
    if order <= 0 or cutoff <= 0:
        return volume
    return _butterworth_apply_with_filter(volume, None, cutoff, order, xp)


def _build_butterworth_filter(shape, rfft_last_dim, cutoff, order, xp,
                              voxel_size=None):
    """Build a 3D Butterworth low-pass filter for rFFT output shape.

    Parameters
    ----------
    shape : tuple of int
        Full spatial shape (nz, ny, nx).
    rfft_last_dim : int
        Last axis size of rFFT output (nx // 2 + 1).
    cutoff : float
        Cutoff as fraction of Nyquist (each axis normalised so
        Nyquist = 0.5 cycles/voxel maps to 1.0).
    order : int
        Roll-off steepness.
    xp : module
        numpy or cupy.
    voxel_size : tuple or None
        (z_um, y_um, x_um). When provided, builds an anisotropic
        filter where each axis is scaled by its voxel size relative
        to the smallest, so the cutoff applies uniformly in physical
        space. This prevents Z noise amplification when Z voxels
        are larger than XY voxels.

    Returns
    -------
    ndarray
        Filter of shape (nz, ny, rfft_last_dim), float32.
    """
    nz, ny, nx = shape
    fz = xp.fft.fftfreq(nz).astype(xp.float32) * 2.0   # [-1, 1)
    fy = xp.fft.fftfreq(ny).astype(xp.float32) * 2.0
    fx = xp.fft.rfftfreq(nx).astype(xp.float32) * 2.0   # [0, 1]

    if voxel_size is not None:
        vz, vy, vx = voxel_size
        min_vox = min(vz, vy, vx)
        # Scale each axis so cutoff applies at the same physical frequency
        fz = fz * xp.float32(min_vox / vz)
        fy = fy * xp.float32(min_vox / vy)
        fx = fx * xp.float32(min_vox / vx)

    rz = fz[:, None, None]
    ry = fy[None, :, None]
    rx = fx[None, None, :]
    freq = xp.sqrt(rz ** 2 + ry ** 2 + rx ** 2)

    bw_filter = xp.float32(1.0) / (
        xp.float32(1.0) + (freq / xp.float32(max(cutoff, 1e-12))) ** (2 * order)
    )
    return bw_filter


def _butterworth_apply_with_filter(volume, bw_filter, cutoff, order, xp):
    """Apply a pre-built or ad-hoc Butterworth filter to a volume.

    If *bw_filter* is None, builds one on the fly.
    """
    shape = volume.shape
    dtype = volume.dtype
    rfft_last = shape[-1] // 2 + 1

    if bw_filter is None:
        bw_filter = _build_butterworth_filter(shape, rfft_last, cutoff, order, xp)

    if xp is np:
        from scipy.fft import rfftn, irfftn
        V = rfftn(volume, workers=-1)
        V *= bw_filter
        result = irfftn(V, s=shape, workers=-1)
    else:
        V = xp.fft.rfftn(volume)
        V *= bw_filter
        result = xp.fft.irfftn(V, s=shape)

    return result.astype(dtype)


def _butterworth_otf_mask(H_fft, fft_shape, order, cutoff_fraction, xp):
    """Build a Butterworth low-pass mask matched to the PSF's OTF support.

    The cutoff is placed at cutoff_fraction * (OTF support radius),
    where OTF support is the max frequency where |OTF| > 1% of peak.
    """
    if order <= 0:
        return None

    otf_mag = xp.abs(H_fft)
    otf_peak = float(xp.max(otf_mag))
    if otf_peak == 0:
        return None

    # Build frequency radius grid for rFFT output
    nz, ny, nx_full = fft_shape
    nx_half = H_fft.shape[-1]  # nx_full // 2 + 1

    fz = xp.fft.fftfreq(nz).astype(xp.float32)
    fy = xp.fft.fftfreq(ny).astype(xp.float32)
    fx = xp.arange(nx_half, dtype=xp.float32) / nx_full

    rz = fz[:, None, None]
    ry = fy[None, :, None]
    rx = fx[None, None, :]
    radius = xp.sqrt(rz ** 2 + ry ** 2 + rx ** 2)

    # OTF support radius: max frequency where |OTF| > 1% of peak
    thresh = 0.01 * otf_peak
    support_mask = otf_mag > thresh
    if not xp.any(support_mask):
        return None
    otf_radius = float(xp.max(radius[support_mask]))
    if otf_radius < 1e-6:
        return None

    f_cutoff = cutoff_fraction * otf_radius
    # Butterworth: B(f) = 1 / (1 + (f / f_cutoff)^(2*order))
    mask = xp.float32(1.0) / (
        xp.float32(1.0) + (radius / xp.float32(f_cutoff)) ** (2 * order)
    )
    logger.info(
        f"Butterworth mask: OTF radius={otf_radius:.4f}, "
        f"cutoff={f_cutoff:.4f}, order={order}"
    )
    return mask


def _wiener_regularization_mask(H_fft, snr, xp):
    """Wiener-style soft regularization: |H|^2 / (|H|^2 + lambda).

    Unlike a hard Butterworth cutoff, this is proportional to the OTF
    strength at each frequency.  Where the OTF is strong, the mask is
    near 1.0 (no suppression).  Where the OTF is weak, suppression
    is proportional to 1/SNR^2 -- gentle, not a cliff.

    This matches how Huygens uses SNR as a regularization parameter.
    """
    # Scale by 10x: theoretical 1/SNR^2 assumes uniform SNR across the
    # field.  Real microscopy data has bright structures next to dim
    # background, so lambda must be large enough to regularize the dim
    # regions where noise dominates.
    lam = xp.float32(10.0 / max(float(snr), 1.0) ** 2)
    H_sq = xp.abs(H_fft) ** 2
    mask = H_sq / (H_sq + lam)
    logger.info(
        f"Wiener regularization: SNR={snr:.1f}, lambda={float(lam):.6f}"
    )
    return mask


def _roughness_dampen_correction(estimate, correction, roughness, xp):
    """Dampen RL correction at high-curvature voxels (Huygens-style).

    Instead of post-multiplying the estimate by 1/(1+penalty), dampens the
    *deviation* of the correction from 1.0:

        correction_new = 1 + (correction - 1) / (1 + penalty)

    where ``penalty = roughness * |laplacian(estimate)| / (estimate + eps)``
    is computed from the PRE-update estimate.  This prevents:
    - Over-concentration of bright features (correction >> 1 dampened)
    - Over-suppression of dim features (correction << 1 dampened)
    without compounding over iterations.
    """
    if roughness <= 0:
        return correction

    # Discrete 3D Laplacian via finite differences (6-connected)
    lap = xp.zeros_like(estimate)
    lap += xp.roll(estimate, 1, axis=0) + xp.roll(estimate, -1, axis=0)
    lap += xp.roll(estimate, 1, axis=1) + xp.roll(estimate, -1, axis=1)
    lap += xp.roll(estimate, 1, axis=2) + xp.roll(estimate, -1, axis=2)
    lap -= xp.float32(6.0) * estimate

    eps = xp.float32(1e-7)
    # Normalise by global mean so the penalty is effective for bright
    # voxels too (per-voxel estimate made it vanish for bright signal).
    mean_est = xp.float32(max(float(xp.mean(estimate)), float(eps)))
    penalty = xp.float32(roughness) * xp.abs(lap) / mean_est
    del lap

    # Dampen the correction deviation from unity
    deviation = correction - xp.float32(1.0)
    result = xp.float32(1.0) + deviation / (xp.float32(1.0) + penalty)
    del deviation, penalty
    return result


# =========================================================================
# Iterative background estimation
# =========================================================================

# =========================================================================
# Per-brick adaptive SNR (Huygens-style local signal estimation)
# =========================================================================

def _estimate_local_snr(brick: np.ndarray, global_snr: float) -> float:
    """Estimate local SNR from brick intensity statistics.

    Returns a value clamped to [1, 2 * global_snr] so that bricks in pure
    background get strong regularization while bright signal bricks get
    lighter regularization -- but never beyond 2x the user-specified SNR.
    """
    p10, p90 = np.percentile(brick, [10, 90])
    signal = float(np.mean(brick[brick > p90])) if np.any(brick > p90) else 0.0
    noise_region = brick[brick <= p10] if np.any(brick <= p10) else brick.ravel()[:100]
    noise_std = float(np.std(noise_region))
    if noise_std <= 0:
        return float(global_snr)
    local = signal / noise_std
    return float(np.clip(local, 1.0, 2.0 * global_snr))


# =========================================================================
# Tile coordinate helper
# =========================================================================

def _tile_coords(total: int, tile_size: int, ovlp: int) -> list[tuple[int, int]]:
    """Generate tile start/end coordinates with overlap."""
    coords = []
    pos = 0
    while pos < total:
        end = min(pos + tile_size, total)
        coords.append((pos, end))
        if end >= total:
            break
        pos = end - ovlp
    return coords


# =========================================================================
# CPU path
# =========================================================================

def _deconvolve_cpu(image, psf, params, progress_callback,
                    status_callback=None, stop_event=None):
    from scipy.fft import rfftn, irfftn, next_fast_len

    fft_shape = tuple(
        next_fast_len(s + p - 1) for s, p in zip(image.shape, psf.shape)
    )
    img_shape = image.shape
    n_workers = -1

    _status(status_callback, f"CPU: precomputing PSF FFT ({fft_shape})")
    H_fft, HT_fft = _precompute_psf_fft_cpu(psf, fft_shape)

    # Butterworth at OTF edge -- Wiener is used only for initialization,
    # not per-iteration (per-iteration Wiener compounds exponentially).
    bw_mask = _butterworth_otf_mask(
        H_fft, fft_shape, params.butterworth_order,
        params.butterworth_cutoff, np,
    )

    def fwd(x):
        return irfftn(
            rfftn(x, s=fft_shape, workers=n_workers) * H_fft,
            s=fft_shape, workers=n_workers,
        )[:img_shape[0], :img_shape[1], :img_shape[2]]

    def adj(x):
        return irfftn(
            rfftn(x, s=fft_shape, workers=n_workers) * HT_fft,
            s=fft_shape, workers=n_workers,
        )[:img_shape[0], :img_shape[1], :img_shape[2]]

    def regularize(x):
        if bw_mask is None:
            return x
        X = rfftn(x, s=fft_shape, workers=n_workers)
        X *= bw_mask
        return irfftn(X, s=fft_shape, workers=n_workers)[
            :img_shape[0], :img_shape[1], :img_shape[2]
        ]

    return _rl_loop(
        image, params, fwd, adj, regularize, np, progress_callback,
        H_fft=H_fft, fft_shape=fft_shape, snr_est=params.snr,
        status_callback=status_callback, stop_event=stop_event,
    )


def _precompute_psf_fft_cpu(psf, fft_shape):
    from scipy.fft import rfftn

    psf_padded = np.zeros(fft_shape, dtype=np.float32)
    slices = tuple(slice(0, s) for s in psf.shape)
    psf_padded[slices] = psf
    for ax in range(3):
        psf_padded = np.roll(psf_padded, -(psf.shape[ax] // 2), axis=ax)

    H_fft = rfftn(psf_padded, workers=-1)
    HT_fft = np.conj(H_fft)
    return H_fft, HT_fft


# =========================================================================
# GPU path
# =========================================================================

def _deconvolve_gpu(image, psf, params, progress_callback,
                    status_callback=None, stop_event=None):
    from scipy.fft import next_fast_len

    fft_shape = tuple(
        next_fast_len(s + p - 1) for s, p in zip(image.shape, psf.shape)
    )
    img_shape = image.shape

    _status(status_callback, f"GPU: precomputing PSF FFT ({fft_shape})")
    image_gpu = cp.asarray(image)
    H_fft, HT_fft = _precompute_psf_fft_gpu(psf, fft_shape)

    bw_mask = _butterworth_otf_mask(
        H_fft, fft_shape, params.butterworth_order,
        params.butterworth_cutoff, cp,
    )

    def fwd(x):
        return cp.fft.irfftn(
            cp.fft.rfftn(x, s=fft_shape) * H_fft, s=fft_shape,
        )[:img_shape[0], :img_shape[1], :img_shape[2]]

    def adj(x):
        return cp.fft.irfftn(
            cp.fft.rfftn(x, s=fft_shape) * HT_fft, s=fft_shape,
        )[:img_shape[0], :img_shape[1], :img_shape[2]]

    def regularize(x):
        if bw_mask is None:
            return x
        X = cp.fft.rfftn(x, s=fft_shape)
        X *= bw_mask
        return cp.fft.irfftn(X, s=fft_shape)[
            :img_shape[0], :img_shape[1], :img_shape[2]
        ]

    result = _rl_loop(
        image_gpu, params, fwd, adj, regularize, cp, progress_callback,
        H_fft=H_fft, fft_shape=fft_shape, snr_est=params.snr,
        status_callback=status_callback, stop_event=stop_event,
    )
    result.image = cp.asnumpy(result.image)
    cp.get_default_memory_pool().free_all_blocks()
    return result


def _precompute_psf_fft_gpu(psf, fft_shape):
    psf_padded = cp.zeros(fft_shape, dtype=cp.float32)
    psf_gpu = cp.asarray(psf)
    slices = tuple(slice(0, s) for s in psf.shape)
    psf_padded[slices] = psf_gpu
    for ax in range(3):
        psf_padded = cp.roll(psf_padded, -(psf.shape[ax] // 2), axis=ax)

    H_fft = cp.fft.rfftn(psf_padded)
    HT_fft = cp.conj(H_fft)
    del psf_padded, psf_gpu
    cp.get_default_memory_pool().free_all_blocks()
    return H_fft, HT_fft


def _precompute_psf_fft_gpu_single(psf, fft_shape):
    """Precompute only H_fft on GPU -- no conjugate copy.

    Saves ~4.65 GB VRAM for large FFT shapes. The adjoint is computed
    via in-place conjugation of H_fft in the hybrid path.
    """
    psf_padded = cp.zeros(fft_shape, dtype=cp.float32)
    psf_gpu = cp.asarray(psf)
    slices = tuple(slice(0, s) for s in psf.shape)
    psf_padded[slices] = psf_gpu
    for ax in range(3):
        psf_padded = cp.roll(psf_padded, -(psf.shape[ax] // 2), axis=ax)

    H_fft = cp.fft.rfftn(psf_padded)
    del psf_padded, psf_gpu
    cp.get_default_memory_pool().free_all_blocks()
    return H_fft


# =========================================================================
# Hybrid: volume in RAM, FFT convolutions dispatched to GPU
# =========================================================================

def _deconvolve_hybrid(image, psf, params, progress_callback,
                       status_callback=None, stop_event=None):
    """Hybrid CPU/GPU: iteration state in RAM, FFTs on GPU.

    Only H_fft and the Butterworth mask live on GPU permanently.
    The adjoint uses in-place conjugation (no HT_fft copy), saving
    ~4.65 GB VRAM for a 2.1 GB volume.  Each fwd/adj call transfers
    one volume to GPU, runs rfftn * H_fft + irfftn, transfers back.
    """
    from scipy.fft import next_fast_len

    fft_shape = tuple(
        next_fast_len(s + p - 1) for s, p in zip(image.shape, psf.shape)
    )
    img_shape = image.shape

    _status(
        status_callback,
        f"Hybrid: precomputing single PSF FFT on GPU ({fft_shape})",
    )
    H_fft = _precompute_psf_fft_gpu_single(psf, fft_shape)

    bw_mask = _butterworth_otf_mask(
        H_fft, fft_shape, params.butterworth_order,
        params.butterworth_cutoff, cp,
    )

    _status(
        status_callback,
        f"Hybrid GPU: volume {img_shape} in RAM, FFTs ({fft_shape}) on GPU",
    )

    def _gpu_fft_conv(x_np, kernel_fft):
        """Transfer x to GPU, FFT-convolve with kernel, transfer back."""
        x_gpu = cp.asarray(x_np)
        X = cp.fft.rfftn(x_gpu, s=fft_shape)
        del x_gpu
        cp.get_default_memory_pool().free_all_blocks()
        X *= kernel_fft
        result_gpu = cp.fft.irfftn(X, s=fft_shape)
        del X
        result_np = cp.asnumpy(
            result_gpu[:img_shape[0], :img_shape[1], :img_shape[2]]
        )
        del result_gpu
        cp.get_default_memory_pool().free_all_blocks()
        return result_np

    def fwd(x):
        return _gpu_fft_conv(x, H_fft)

    def adj(x):
        cp.conj(H_fft, out=H_fft)
        result = _gpu_fft_conv(x, H_fft)
        cp.conj(H_fft, out=H_fft)
        return result

    def regularize(x):
        if bw_mask is None:
            return x
        return _gpu_fft_conv(x, bw_mask)

    # RL loop runs in numpy (volume in RAM), but FFTs are on GPU
    result = _rl_loop(
        image, params, fwd, adj, regularize, np, progress_callback,
        H_fft=H_fft, fft_shape=fft_shape,
        snr_est=params.snr,
        status_callback=status_callback, stop_event=stop_event,
    )

    # Cleanup GPU
    del H_fft, bw_mask
    cp.get_default_memory_pool().free_all_blocks()
    return result


# =========================================================================
# 3D brick decomposition -- split large volumes into overlapping ZYX bricks
# =========================================================================

def _deconvolve_brick(image, psf, params, progress_callback,
                      status_callback=None, stop_event=None):
    """3D brick decomposition: tile in Z, Y, X with cosine blending.

    Auto-sizes bricks so each fits GPU whole at 70% free VRAM.
    Returns None if no brick size fits, so the caller can fall back to CPU.
    """
    from .utils import estimate_memory_gb

    nz, ny, nx = image.shape
    # Overlap = half PSF extent per axis
    overlap = tuple(max(s // 2, 4) for s in psf.shape)

    # Auto-size bricks so that hybrid VRAM (PSF FFT + one transient buffer)
    # fits comfortably.  Iteration state stays in RAM, so RAM is not the
    # bottleneck -- only the FFT buffer size matters for VRAM.
    free_gb = cp.cuda.Device().mem_info[0] / 1024**3
    target_vram_gb = free_gb * 0.50  # 50% of free VRAM for hybrid buffers

    brick_shape = list(image.shape)
    min_brick = [s * 2 for s in psf.shape]

    for _ in range(12):
        mem = estimate_memory_gb(tuple(brick_shape), psf.shape, use_gpu=True)
        if mem["hybrid_vram_gb"] < target_vram_gb:
            break
        # Halve the largest axis (that is still above minimum)
        largest = int(np.argmax(brick_shape))
        if brick_shape[largest] <= min_brick[largest]:
            _status(status_callback, "Brick: cannot shrink further, falling back")
            return None
        brick_shape[largest] = max(brick_shape[largest] // 2, min_brick[largest])
    else:
        _status(status_callback, "Brick: no size fits GPU, falling back to CPU")
        return None

    brick_z, brick_y, brick_x = brick_shape

    z_tiles = _tile_coords(nz, brick_z, overlap[0])
    y_tiles = _tile_coords(ny, brick_y, overlap[1])
    x_tiles = _tile_coords(nx, brick_x, overlap[2])
    n_bricks = len(z_tiles) * len(y_tiles) * len(x_tiles)

    _status(
        status_callback,
        f"Brick decomposition: {nz}x{ny}x{nx} -> "
        f"{brick_z}x{brick_y}x{brick_x} bricks, "
        f"{n_bricks} total (overlap z={overlap[0]} y={overlap[1]} x={overlap[2]})",
    )

    output = np.zeros_like(image)
    weight_map = np.zeros_like(image, dtype=np.float32)
    all_history = []

    brick_idx = 0
    for zi, (z0, z1) in enumerate(z_tiles):
        for yi, (y0, y1) in enumerate(y_tiles):
            for xi, (x0, x1) in enumerate(x_tiles):
                brick = image[z0:z1, y0:y1, x0:x1].copy()

                # Per-brick adaptive SNR: re-estimate locally
                local_snr = _estimate_local_snr(brick, params.snr)
                brick_params = params
                if abs(local_snr - params.snr) > 0.5:
                    from dataclasses import replace as _dc_replace
                    # Scale roughness inversely with local SNR
                    local_roughness = (
                        params.roughness * params.snr / max(local_snr, 1.0)
                    )
                    brick_params = _dc_replace(
                        params,
                        snr=local_snr,
                        roughness=local_roughness,
                    )

                _status(
                    status_callback,
                    f"Brick {brick_idx+1}/{n_bricks}: "
                    f"z=[{z0}:{z1}] y=[{y0}:{y1}] x=[{x0}:{x1}] "
                    f"shape={brick.shape} SNR={local_snr:.1f}",
                )

                def _brick_cb(iteration, delta):
                    # Pass through raw per-brick iteration -- don't re-offset.
                    # Brick context is shown via status_callback instead.
                    if progress_callback:
                        progress_callback(iteration, delta)

                # Use hybrid per brick -- keeps VRAM low (~3-4 GB)
                # while leveraging GPU for FFTs.  GPU-whole per brick
                # fills VRAM due to CuPy FFT plan/scratch overhead.
                brick_result = _deconvolve_hybrid(
                    brick, psf, brick_params, _brick_cb,
                    stop_event=stop_event,
                )
                all_history.extend(brick_result.history)

                # 3D cosine blend weights
                bz, by, bx = z1 - z0, y1 - y0, x1 - x0
                wz = np.ones(bz, dtype=np.float32)
                wy = np.ones(by, dtype=np.float32)
                wx = np.ones(bx, dtype=np.float32)

                for arr, start, end, total_size, ovlp in [
                    (wz, z0, z1, nz, overlap[0]),
                    (wy, y0, y1, ny, overlap[1]),
                    (wx, x0, x1, nx, overlap[2]),
                ]:
                    dim = len(arr)
                    if start > 0:
                        ramp_len = min(ovlp, dim // 2)
                        ramp = 0.5 * (1 - np.cos(
                            np.pi * np.arange(ramp_len) / ramp_len
                        ))
                        arr[:ramp_len] = ramp.astype(np.float32)
                    if end < total_size:
                        ramp_len = min(ovlp, dim // 2)
                        ramp = 0.5 * (1 + np.cos(
                            np.pi * np.arange(ramp_len) / ramp_len
                        ))
                        arr[-ramp_len:] = ramp.astype(np.float32)

                # 3D weight from outer product
                w3d = wz[:, None, None] * wy[None, :, None] * wx[None, None, :]

                output[z0:z1, y0:y1, x0:x1] += brick_result.image * w3d
                weight_map[z0:z1, y0:y1, x0:x1] += w3d

                brick_idx += 1
                cp.get_default_memory_pool().free_all_blocks()

    # Normalize by weight map
    weight_map = np.clip(weight_map, 1e-7, None)
    output /= weight_map

    return DeconvResult(
        image=output,
        history=all_history,
        n_iterations=len(all_history),
        converged=True,
    )


# =========================================================================
# Accelerated RL loop (Biggs-Andrews + Butterworth + iterative BG)
# =========================================================================

def _wiener_init(image_safe, H_fft, fft_shape, snr_est, xp,
                 status_callback=None, noise_params=None):
    """Wiener-filtered starting estimate for RL iterations.

    When ``noise_params`` provides gain and readout variance, computes
    a physically motivated regularization term instead of the flat
    1/SNR^2 proxy.  Handles hybrid mode (image in RAM, H_fft on GPU).
    """
    # Noise-aware regularization from Poisson-Gaussian model
    if (noise_params is not None
            and noise_params.readout_noise_variance > 0
            and noise_params.photon_conversion_factor > 0):
        gain = noise_params.photon_conversion_factor
        readout_var = noise_params.readout_noise_variance
        mean_sig = float(xp.mean(image_safe))
        noise_power = readout_var + gain * max(mean_sig, 0.0)
        reg = np.float32(noise_power / (gain ** 2))
        _status(
            status_callback,
            f"Wiener init: noise-aware reg "
            f"(gain={gain:.2f}, readout_var={readout_var:.1f}, reg={float(reg):.4f})",
        )
    else:
        reg = np.float32(1.0 / max(snr_est, 1.0) ** 2)

    img_shape = image_safe.shape

    # Detect hybrid mode: xp is numpy but H_fft is on GPU
    h_on_gpu = HAS_CUPY and hasattr(H_fft, "device") and xp is np

    if h_on_gpu:
        _status(status_callback, "Wiener init: hybrid mode, computing on CPU")
        from scipy.fft import rfftn, irfftn
        H_fft_cpu = cp.asnumpy(H_fft)
        Y = rfftn(image_safe, s=fft_shape, workers=-1)
        H_conj = np.conj(H_fft_cpu)
        H_sq = np.abs(H_fft_cpu) ** 2
        wiener = H_conj / (H_sq + reg)
        est = irfftn(Y * wiener, s=fft_shape, workers=-1)
        del H_fft_cpu, Y, H_conj, H_sq, wiener
        est = est[:img_shape[0], :img_shape[1], :img_shape[2]]
        return np.clip(est, 1e-7, None).astype(np.float32)
    elif xp is np:
        _status(status_callback, "Wiener init: CPU")
        from scipy.fft import rfftn, irfftn
        Y = rfftn(image_safe, s=fft_shape, workers=-1)
        H_conj = np.conj(H_fft)
        H_sq = np.abs(H_fft) ** 2
        wiener = H_conj / (H_sq + reg)
        est = irfftn(Y * wiener, s=fft_shape, workers=-1)
    else:
        _status(status_callback, "Wiener init: GPU")
        Y = cp.fft.rfftn(image_safe, s=fft_shape)
        H_conj = cp.conj(H_fft)
        H_sq = cp.abs(H_fft) ** 2
        wiener = H_conj / (H_sq + cp.float32(float(reg)))
        est = cp.fft.irfftn(Y * wiener, s=fft_shape)

    est = est[:img_shape[0], :img_shape[1], :img_shape[2]]
    return xp.clip(est, xp.float32(1e-7), None)


def _rl_loop(image, params, fwd, adj, regularize, xp, progress_callback,
             H_fft=None, fft_shape=None, snr_est=20.0,
             status_callback=None, stop_event=None):
    """Poisson-Gaussian CMLE with Biggs-Andrews acceleration and Butterworth."""
    eps = xp.float32(1e-7)

    image_safe = xp.clip(image, 0.0, None)

    # ---- Pre-RL background subtraction ----
    # Subtract the constant background offset once before iterating.
    # Intensity preservation is skipped when background was subtracted,
    # since total intensity should decrease.
    noise_p = params.noise_params
    _bg_level = float(noise_p.background_level) if noise_p is not None else 0.0
    if _bg_level > 0:
        image_safe = xp.clip(image_safe - xp.float32(_bg_level), 0.0, None)
    _has_bg = _bg_level > 0

    # ---- Edge apodization: prevent FFT ringing at volume boundaries ----
    _taper = _tukey_taper(image_safe.shape, margin=8, xp=xp)
    image_safe = image_safe * _taper

    total_intensity = float(xp.sum(image_safe))

    # ---- Shifted-Poisson CMLE (Snyder 1993) ----
    # For Poisson-Gaussian noise, the RL ratio d/(H*e) is replaced by
    #   (d + c) / (H*e + c)   where c = readout_var / gain^2
    # This is a constant shift that regularises the ratio: when c >> H*e
    # (dim regions), ratio -> 1 (no update).  When c << H*e (bright
    # regions), ratio -> d/(H*e) (standard RL).  Stable because c does
    # not depend on the current estimate.
    _cmle_shift = None
    if (noise_p is not None
            and noise_p.readout_noise_variance > 0
            and noise_p.photon_conversion_factor > 0):
        # Measured detector params: use physical CMLE shift
        gain = max(noise_p.photon_conversion_factor, 1e-12)
        _cmle_shift = xp.float32(noise_p.readout_noise_variance / gain ** 2)
    elif snr_est < 15.0:
        # SNR-derived shift for low-SNR data: damp corrections in
        # noise-dominated voxels.  Exponent 1.5 gives meaningful
        # regularization at SNR < 10 but vanishes by SNR 15.
        _mean_signal = float(xp.mean(image_safe))
        _cmle_shift = xp.float32(_mean_signal / max(snr_est ** 1.5, 1.0))

    if _cmle_shift is not None:
        _status(
            status_callback,
            f"Shifted-Poisson CMLE: shift={float(_cmle_shift):.1f}",
        )

    # ---- Wiener pre-filter initialization (Change 3: pass noise_params) ----
    if H_fft is not None and fft_shape is not None:
        estimate = _wiener_init(
            image_safe, H_fft, fft_shape, snr_est, xp,
            status_callback=status_callback,
            noise_params=noise_p,
        )
        _status(status_callback, "Initialized estimate from Wiener pre-filter")
    else:
        estimate = xp.clip(image, eps, None).copy()

    # Biggs-Andrews state
    y_prev = estimate.copy()
    g_prev = None
    alpha_scale = 1.0  # reduced when oscillation detected

    history = []
    converged = False
    n_iter = 0
    nll_prev = None  # sentinel for I-divergence convergence

    # ---- Wiener regularization mask for correction filtering ----
    # |H|^2 / (|H|^2 + lambda) -- OTF-matched soft filter.
    # Passes corrections where PSF has resolving power, suppresses where
    # the OTF is weak (noise-dominated frequencies).  Pre-computed once.
    _wiener_mask = None
    if H_fft is not None:
        _wiener_mask = _wiener_regularization_mask(H_fft, snr_est, xp)
        # Hybrid mode: the correction FFT below runs on CPU (xp is np) while
        # H_fft lives on GPU -- bring the mask to CPU to match.
        if xp is np and HAS_CUPY and hasattr(_wiener_mask, "device"):
            _wiener_mask = cp.asnumpy(_wiener_mask)
        _status(
            status_callback,
            f"Wiener correction mask: SNR={snr_est:.1f}, "
            f"lambda={1.0/max(snr_est,1)**2:.6f}",
        )

    # ---- Pre-compute fixed noise floor constant (Task A2) ----
    # Compute once from the image so the forward model stays stationary.
    _noise_floor_val = None
    if params.noise_params is not None:
        pcf = max(params.noise_params.photon_conversion_factor, 1e-12)
        rv = params.noise_params.readout_noise_variance
        _sigma2_photon = rv / (pcf ** 2)
        _noise_floor_val = xp.float32(
            _sigma2_photon / max(float(xp.mean(image_safe)), 1e-6)
        )

    _status(status_callback, f"Starting RL iterations (max {params.n_iterations})")

    cancelled = False
    for i in range(params.n_iterations):
        # Check for cancellation at the top of each iteration
        if stop_event is not None and stop_event.is_set():
            cancelled = True
            _status(status_callback, f"Cancelled at iteration {n_iter}")
            break

        # ---- Forward model ----
        blurred = fwd(estimate)

        # ---- Fixed noise floor in forward model ----
        if _noise_floor_val is not None:
            blurred = blurred + _noise_floor_val

        xp.clip(blurred, eps, None, out=blurred)

        # ---- Shifted-Poisson CMLE ratio ----
        # (d + c) / (H*e + c) -- constant shift regularises dim regions.
        if _cmle_shift is not None:
            ratio = (image_safe + _cmle_shift) / (blurred + _cmle_shift)
        else:
            ratio = image_safe / blurred
        correction = adj(ratio)

        # ---- Good's roughness: dampen correction at high-curvature voxels ----
        # Applied to pre-update estimate so penalty doesn't feed back through
        # the update.  Prevents over-concentration of bright features and
        # over-suppression of dim features (nucleoplasm preservation).
        if params.roughness > 0:
            correction = _roughness_dampen_correction(
                estimate, correction, params.roughness, xp,
            )

        # ---- Wiener mask on correction ----
        # OTF-matched: passes where PSF resolves, suppresses where noise
        # dominates.  Applied in the padded FFT space matching H_fft.
        if _wiener_mask is not None and fft_shape is not None:
            if xp is np:
                from scipy.fft import rfftn, irfftn
                C_fft = rfftn(correction, s=fft_shape, workers=-1)
                C_fft *= _wiener_mask
                correction = irfftn(C_fft, s=fft_shape, workers=-1)
                correction = correction[:image_safe.shape[0],
                                        :image_safe.shape[1],
                                        :image_safe.shape[2]]
            else:
                C_fft = xp.fft.rfftn(correction, s=fft_shape)
                C_fft *= _wiener_mask
                correction = xp.fft.irfftn(C_fft, s=fft_shape)
                correction = correction[:image_safe.shape[0],
                                        :image_safe.shape[1],
                                        :image_safe.shape[2]]
            correction = correction.astype(xp.float32)

        estimate *= correction
        xp.clip(estimate, eps, None, out=estimate)

        # ---- Intensity preservation (before acceleration) ----
        # Skip when background is being actively suppressed (either via
        # forward model or iterative subtraction) -- rescaling would
        # counteract the background removal.
        if not _has_bg:
            current_intensity = float(xp.sum(estimate))
            if current_intensity > 0 and total_intensity > 0:
                estimate *= xp.float32(total_intensity / current_intensity)

        # ---- Biggs-Andrews vector acceleration ----
        g_curr = estimate - y_prev

        if i >= 2 and g_prev is not None:
            dot_num = float(xp.sum(g_curr * g_prev))
            dot_den = float(xp.sum(g_prev * g_prev))
            if dot_den > 0:
                alpha = max(0.0, min(dot_num / dot_den, 1.0))
            else:
                alpha = 0.0

            alpha *= alpha_scale
            if alpha > 0:
                estimate = estimate + xp.float32(alpha) * g_curr
                xp.clip(estimate, eps, None, out=estimate)

        # ---- Convergence: I-divergence (Change 6) ----
        # Poisson NLL: sum(blurred - image * log(blurred))
        log_blurred = xp.log(xp.clip(blurred, eps, None))
        nll = float(xp.sum(blurred - image_safe * log_blurred))
        del log_blurred

        if nll_prev is not None:
            delta_nll = abs(nll_prev - nll) / (abs(nll) + float(eps))
        else:
            delta_nll = float("inf")
        nll_prev = nll

        # Pixel delta (secondary -- for progress callback and acceleration damping)
        diff = xp.abs(estimate - y_prev)
        img_range = float(xp.max(image_safe) - xp.min(image_safe)) + float(eps)
        delta = float(xp.mean(diff)) / img_range

        # Adaptive acceleration damping (uses pixel delta)
        if len(history) >= 2 and delta > history[-1] > history[-2]:
            alpha_scale = max(alpha_scale * 0.5, 0.0)
        elif len(history) >= 1 and delta <= history[-1]:
            alpha_scale = min(alpha_scale + 0.1, 1.0)

        y_prev = estimate.copy()
        g_prev = g_curr.copy()

        history.append(delta)
        n_iter = i + 1

        if progress_callback is not None:
            progress_callback(n_iter, delta)

        if n_iter == 1 or n_iter % 5 == 0:
            logger.info(
                f"Iter {n_iter}/{params.n_iterations}: "
                f"nll={delta_nll:.2e} delta={delta:.6f}"
            )

        if (delta_nll < params.convergence_threshold
                and delta_nll != float("inf")
                and n_iter >= params.min_iterations):
            converged = True
            _status(
                status_callback,
                f"Converged at iteration {n_iter} "
                f"(nll={delta_nll:.2e}, delta={delta:.6f})",
            )
            break

    return DeconvResult(
        image=estimate,
        history=history,
        n_iterations=n_iter,
        converged=converged,
        cancelled=cancelled,
    )
