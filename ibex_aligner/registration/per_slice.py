"""
Per-slice 2D Phase Correlation Registration
=============================================

For pre-aligned IBEX data with sparse nuclear stains, standard 3D
intensity-based registration (MI, Correlation) fails because >99% of
voxels are background, dominating the metric.

This module corrects Z-dependent XY drift by computing per-slice 2D
phase correlation shifts, filtering outliers via MAD, smoothing the
shift field along Z, and optionally applying a sub-voxel global Z shift.

Typical improvement: +5--10% Pearson on sparse nuclear data.
"""

import numpy as np
import logging
from dataclasses import dataclass, field
from typing import Optional

from concurrent.futures import ThreadPoolExecutor
from scipy.ndimage import shift as ndi_shift, gaussian_filter1d
from skimage.registration import phase_cross_correlation

logger = logging.getLogger(__name__)

# -- GPU availability ---------------------------------------------------------
from ibex_aligner.utils.preprocessing import HAS_CUPY as _HAS_CUPY
if _HAS_CUPY:
    import cupy as cp
    import cupyx.scipy.ndimage as _gpu_ndi


# -- Pearson correlation (GPU / CPU) ------------------------------------------

def _fast_pearson(a: np.ndarray, b: np.ndarray) -> float:
    """
    Pearson r in float32.  Uses GPU if available.

    Avoids the 2x memory overhead of scipy.stats.pearsonr which promotes
    to float64.  Precision is 7 significant digits -- sufficient for
    registration QC.
    """
    if _HAS_CUPY:
        try:
            a_gpu = cp.asarray(a, dtype=cp.float32).ravel()
            b_gpu = cp.asarray(b, dtype=cp.float32).ravel()
            a_c = a_gpu - a_gpu.mean()
            b_c = b_gpu - b_gpu.mean()
            denom = cp.linalg.norm(a_c) * cp.linalg.norm(b_c)
            if float(denom) == 0:
                return 0.0
            return float(cp.dot(a_c, b_c) / denom)
        except Exception:
            pass  # fall through to CPU

    a = np.asarray(a, dtype=np.float32).ravel()
    b = np.asarray(b, dtype=np.float32).ravel()
    a_c = a - a.mean()
    b_c = b - b.mean()
    denom = np.linalg.norm(a_c) * np.linalg.norm(b_c)
    if denom == 0:
        return 0.0
    return float(np.dot(a_c, b_c) / denom)


@dataclass
class PerSliceResult:
    """Result of per-slice 2D alignment."""
    shifts_y: np.ndarray        # Per-slice Y shifts (smoothed)
    shifts_x: np.ndarray        # Per-slice X shifts (smoothed)
    global_dz: float = 0.0      # Global sub-voxel Z offset
    smoothing_sigma: float = 8.0
    pearson_before: float = 0.0
    pearson_after: float = 0.0
    n_valid_slices: int = 0
    n_inliers: int = 0


def _compute_per_slice_shifts_gpu(
    fixed: np.ndarray,
    moving: np.ndarray,
    quality_threshold: float = 0.005,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Batch phase correlation on GPU for all Z slices simultaneously.

    Pixel-level shifts only (no sub-pixel upsampling in batch mode).
    """
    n_z, n_y, n_x = fixed.shape

    fixed_gpu = cp.asarray(fixed, dtype=cp.float32)
    moving_gpu = cp.asarray(moving, dtype=cp.float32)

    # Slice quality: geometric mean of nonzero fractions
    f_nz = (fixed_gpu > 5).sum(axis=(1, 2)) / (n_y * n_x)
    m_nz = (moving_gpu > 5).sum(axis=(1, 2)) / (n_y * n_x)
    slice_quality = cp.sqrt(f_nz * m_nz)
    valid_mask = slice_quality >= quality_threshold

    # Batch FFT: (Z, Y, X) -> FFT over last two axes
    F = cp.fft.fft2(fixed_gpu)
    M = cp.fft.fft2(moving_gpu)

    # Normalised cross-power spectrum
    cross = F * cp.conj(M)
    cross /= cp.abs(cross) + 1e-8

    # Inverse FFT -> correlation surface per slice
    corr = cp.fft.ifft2(cross).real

    # Find peak per slice
    corr_flat = corr.reshape(n_z, -1)
    peak_idx = cp.argmax(corr_flat, axis=1)
    peak_y = peak_idx // n_x
    peak_x = peak_idx % n_x

    # Wrap-around: shifts > half-size are negative
    peak_y = cp.where(peak_y > n_y // 2, peak_y - n_y, peak_y)
    peak_x = cp.where(peak_x > n_x // 2, peak_x - n_x, peak_x)

    # Transfer to CPU
    raw_shifts_y = cp.asnumpy(peak_y).astype(np.float64)
    raw_shifts_x = cp.asnumpy(peak_x).astype(np.float64)
    slice_quality_cpu = cp.asnumpy(slice_quality)
    valid_mask_cpu = cp.asnumpy(valid_mask)

    # Mark invalid slices as NaN
    raw_shifts_y[~valid_mask_cpu] = np.nan
    raw_shifts_x[~valid_mask_cpu] = np.nan

    return raw_shifts_y, raw_shifts_x, slice_quality_cpu, valid_mask_cpu


def _compute_per_slice_shifts_cpu(
    fixed: np.ndarray,
    moving: np.ndarray,
    quality_threshold: float = 0.005,
    upsample_factor: int = 10,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """CPU fallback: threaded per-slice phase cross correlation."""
    n_z = fixed.shape[0]
    raw_shifts_y = np.full(n_z, np.nan)
    raw_shifts_x = np.full(n_z, np.nan)
    slice_quality = np.zeros(n_z)

    fixed_f32 = fixed.astype(np.float32, copy=False)
    moving_f32 = moving.astype(np.float32, copy=False)

    def _process_slice(z):
        f_slice = fixed_f32[z]
        m_slice = moving_f32[z]
        f_nz = (f_slice > 5).sum() / f_slice.size
        m_nz = (m_slice > 5).sum() / m_slice.size
        quality = np.sqrt(f_nz * m_nz)
        if quality < quality_threshold:
            return z, np.nan, np.nan, quality
        try:
            shift_2d, _, _ = phase_cross_correlation(
                f_slice, m_slice, upsample_factor=upsample_factor,
            )
            return z, shift_2d[0], shift_2d[1], quality
        except Exception:
            return z, np.nan, np.nan, quality

    with ThreadPoolExecutor(max_workers=min(8, n_z)) as pool:
        for z, sy, sx, q in pool.map(_process_slice, range(n_z)):
            raw_shifts_y[z] = sy
            raw_shifts_x[z] = sx
            slice_quality[z] = q

    valid_mask = ~np.isnan(raw_shifts_y)
    return raw_shifts_y, raw_shifts_x, slice_quality, valid_mask


def compute_per_slice_shifts(
    fixed: np.ndarray,
    moving: np.ndarray,
    quality_threshold: float = 0.005,
    upsample_factor: int = 10,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute 2D phase correlation shift for each Z slice.

    Dispatch: GPU batch (pixel-level) with optional CPU sub-pixel
    refinement on valid slices, or pure CPU path.

    Parameters
    ----------
    fixed, moving : (Z, Y, X) arrays
    quality_threshold : minimum geometric mean of nonzero fractions
        to consider a slice valid
    upsample_factor : sub-pixel precision for phase correlation

    Returns
    -------
    raw_shifts_y, raw_shifts_x : per-slice shifts (NaN for invalid slices),
        in the convention consumed by ``apply_per_slice_correction`` (which
        samples the moving volume at ``p + shift``): the shift equals the
        displacement of the moving content relative to fixed.  NOTE: both
        the FFT peak and skimage's ``phase_cross_correlation`` return the
        NEGATED (aligning / ndimage) value, so this wrapper negates them --
        previously compute and apply disagreed in sign and the per-slice
        XY correction doubled residuals instead of removing them.
    slice_quality : signal strength per slice
    valid_mask : boolean mask of valid slices
    """
    raw_y, raw_x, quality, valid = _compute_per_slice_shifts_any(
        fixed, moving, quality_threshold, upsample_factor,
    )
    return -raw_y, -raw_x, quality, valid


def _compute_per_slice_shifts_any(
    fixed: np.ndarray,
    moving: np.ndarray,
    quality_threshold: float,
    upsample_factor: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Dispatch to GPU / hybrid / CPU; returns aligning-convention shifts."""
    if _HAS_CUPY and upsample_factor <= 1:
        # Pure GPU: pixel-level shifts
        try:
            return _compute_per_slice_shifts_gpu(
                fixed, moving, quality_threshold,
            )
        except Exception as e:
            logger.warning(f"GPU compute_per_slice_shifts failed ({e}), using CPU.")

    if _HAS_CUPY and upsample_factor > 1:
        # Hybrid: GPU batch for pixel-level, CPU sub-pixel on valid slices
        try:
            raw_y, raw_x, quality, valid = _compute_per_slice_shifts_gpu(
                fixed, moving, quality_threshold,
            )
            # Refine valid slices to sub-pixel on CPU
            valid_indices = np.where(valid)[0]
            for z in valid_indices:
                try:
                    shift_2d, _, _ = phase_cross_correlation(
                        fixed[z].astype(np.float32),
                        moving[z].astype(np.float32),
                        upsample_factor=upsample_factor,
                    )
                    raw_y[z] = shift_2d[0]
                    raw_x[z] = shift_2d[1]
                except Exception:
                    pass
            return raw_y, raw_x, quality, valid
        except Exception as e:
            logger.warning(f"GPU compute_per_slice_shifts failed ({e}), using CPU.")

    # Pure CPU fallback
    return _compute_per_slice_shifts_cpu(
        fixed, moving, quality_threshold, upsample_factor,
    )


def filter_outliers_mad(
    values: np.ndarray,
    threshold: float = 5.0,
    min_mad: float = 0.5,
) -> np.ndarray:
    """
    Flag outliers using median absolute deviation.

    Returns boolean mask (True = inlier).
    """
    median = np.median(values)
    mad = np.median(np.abs(values - median))
    return np.abs(values - median) < threshold * max(mad, min_mad)


def build_smooth_shift_field(
    raw_shifts_y: np.ndarray,
    raw_shifts_x: np.ndarray,
    valid_mask: np.ndarray,
    n_z: int,
    sigma: float = 8.0,
    outlier_threshold: float = 5.0,
    max_shift: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, int]:
    """
    Filter outliers, interpolate gaps, and smooth the shift field.

    Parameters
    ----------
    raw_shifts_y, raw_shifts_x : per-slice raw shifts (NaN for invalid)
    valid_mask : boolean mask of valid slices
    n_z : total number of Z slices
    sigma : Gaussian smoothing sigma along Z
    outlier_threshold : MAD multiplier for outlier rejection
    max_shift : float
        If > 0, clip final smoothed shifts to [-max_shift, +max_shift].
        Use a small value (e.g. 3.0) when refining an already-aligned
        volume to prevent spurious large corrections.

    Returns
    -------
    smooth_y, smooth_x : smoothed per-slice shifts (length n_z)
    n_inliers : number of inlier slices used
    """
    valid_z = np.where(valid_mask)[0]
    valid_y = raw_shifts_y[valid_mask]
    valid_x = raw_shifts_x[valid_mask]

    inlier_y = filter_outliers_mad(valid_y, threshold=outlier_threshold)
    inlier_x = filter_outliers_mad(valid_x, threshold=outlier_threshold)
    inlier = inlier_y & inlier_x

    clean_z = valid_z[inlier]
    clean_y = valid_y[inlier]
    clean_x = valid_x[inlier]

    if len(clean_z) < 3:
        logger.warning(
            f"Only {len(clean_z)} inlier slices, returning zero shifts."
        )
        return np.zeros(n_z), np.zeros(n_z), len(clean_z)

    # Interpolate to all Z positions
    interp_y = np.interp(np.arange(n_z), clean_z, clean_y)
    interp_x = np.interp(np.arange(n_z), clean_z, clean_x)

    # Smooth
    if sigma > 0:
        smooth_y = gaussian_filter1d(interp_y, sigma=sigma)
        smooth_x = gaussian_filter1d(interp_x, sigma=sigma)
    else:
        smooth_y = interp_y
        smooth_x = interp_x

    # Clip to max_shift when used as residual refinement
    if max_shift > 0:
        n_clipped_y = int(np.sum(np.abs(smooth_y) > max_shift))
        n_clipped_x = int(np.sum(np.abs(smooth_x) > max_shift))
        if n_clipped_y > 0 or n_clipped_x > 0:
            logger.info(
                f"  max_shift={max_shift:.1f}: clipping "
                f"{n_clipped_y} Y, {n_clipped_x} X slices"
            )
        np.clip(smooth_y, -max_shift, max_shift, out=smooth_y)
        np.clip(smooth_x, -max_shift, max_shift, out=smooth_x)

    return smooth_y, smooth_x, int(inlier.sum())


def apply_per_slice_correction(
    volume: np.ndarray,
    shifts_y: np.ndarray,
    shifts_x: np.ndarray,
    global_dz: float = 0.0,
) -> np.ndarray:
    """
    Apply per-slice XY shifts with optional global Z offset.

    Uses CuPy map_coordinates when available (single GPU dispatch),
    falls back to chunked CPU map_coordinates otherwise.

    Parameters
    ----------
    volume : (Z, Y, X) array to correct
    shifts_y, shifts_x : per-slice Y, X shifts
    global_dz : sub-voxel Z offset (applied via linear interpolation)

    Returns
    -------
    corrected : (Z, Y, X) float32 array
    """
    if _HAS_CUPY:
        try:
            return _apply_correction_gpu(volume, shifts_y, shifts_x, global_dz)
        except Exception as e:
            logger.warning(f"GPU apply_per_slice_correction failed ({e}), using CPU.")
    return _apply_correction_cpu(volume, shifts_y, shifts_x, global_dz)


def _apply_correction_gpu(volume, shifts_y, shifts_x, global_dz):
    """Full-volume warp on GPU via cupyx.scipy.ndimage.map_coordinates."""
    n_z, n_y, n_x = volume.shape

    vol_gpu = cp.asarray(volume, dtype=cp.float32)

    # Build coordinate arrays on GPU -- each is (Z, Y, X)
    # Z source coordinate: output_z + global_dz
    zz = cp.arange(n_z, dtype=cp.float32).reshape(n_z, 1, 1) + cp.float32(global_dz)
    # Y source: output_y + shift_y[z]
    yy = cp.arange(n_y, dtype=cp.float32).reshape(1, n_y, 1)
    yy = yy + cp.asarray(shifts_y, dtype=cp.float32).reshape(n_z, 1, 1)
    # X source: output_x + shift_x[z]
    xx = cp.arange(n_x, dtype=cp.float32).reshape(1, 1, n_x)
    xx = xx + cp.asarray(shifts_x, dtype=cp.float32).reshape(n_z, 1, 1)

    # Broadcast to full shape and flatten for map_coordinates
    zz = cp.broadcast_to(zz, (n_z, n_y, n_x)).ravel()
    yy = cp.broadcast_to(yy, (n_z, n_y, n_x)).ravel()
    xx = cp.broadcast_to(xx, (n_z, n_y, n_x)).ravel()

    coords = cp.stack([zz, yy, xx], axis=0)

    result = _gpu_ndi.map_coordinates(
        vol_gpu, coords, order=1, mode='constant', cval=0.0,
    )
    return cp.asnumpy(result.reshape(n_z, n_y, n_x))


def _apply_correction_cpu(volume, shifts_y, shifts_x, global_dz):
    """
    Chunked CPU fallback using scipy.ndimage.map_coordinates.

    Processes 16 Z-slices at a time to limit coordinate grid memory.
    """
    from scipy.ndimage import map_coordinates

    n_z, n_y, n_x = volume.shape
    volume = np.ascontiguousarray(volume, dtype=np.float32)
    result = np.empty_like(volume)
    chunk = 16

    yy_base = np.arange(n_y, dtype=np.float32).reshape(1, n_y, 1)
    xx_base = np.arange(n_x, dtype=np.float32).reshape(1, 1, n_x)

    for z0 in range(0, n_z, chunk):
        z1 = min(z0 + chunk, n_z)
        cz = z1 - z0

        zz = (
            np.arange(z0, z1, dtype=np.float32).reshape(cz, 1, 1)
            + np.float32(global_dz)
        )
        yy = np.broadcast_to(yy_base, (cz, n_y, n_x)).copy()
        xx = np.broadcast_to(xx_base, (cz, n_y, n_x)).copy()

        yy += shifts_y[z0:z1].astype(np.float32).reshape(cz, 1, 1)
        xx += shifts_x[z0:z1].astype(np.float32).reshape(cz, 1, 1)

        zz = np.broadcast_to(zz, (cz, n_y, n_x))

        coords = np.array([zz.ravel(), yy.ravel(), xx.ravel()])
        result[z0:z1] = map_coordinates(
            volume, coords, order=1, mode='constant', cval=0.0,
        ).reshape(cz, n_y, n_x)

    return result


def _z_shift_volume(volume: np.ndarray, dz: float) -> np.ndarray:
    """
    Z-shift a volume by fractional dZ using linear interpolation.

    Fully vectorized via fancy indexing -- no Python loop over slices.
    """
    n_z = volume.shape[0]
    z_src = np.arange(n_z, dtype=np.float64) + dz
    z0 = np.floor(z_src).astype(np.intp)
    frac = (z_src - z0).astype(np.float32)

    valid = (z0 >= 0) & (z0 < n_z)
    blend = valid & (z0 + 1 < n_z) & (frac > 0)
    copy_only = valid & ~blend

    out = np.zeros_like(volume)
    if copy_only.any():
        out[copy_only] = volume[z0[copy_only]]
    if blend.any():
        f = frac[blend, None, None]
        out[blend] = (1 - f) * volume[z0[blend]] + f * volume[z0[blend] + 1]
    return out


def _z_interpolate_gpu(vol_gpu, dz):
    """
    Shift volume along Z by fractional dz via linear interpolation on GPU.

    Vectorized via fancy indexing -- no Python loop.
    """
    n_z = vol_gpu.shape[0]
    z_src = cp.arange(n_z, dtype=cp.float32) + cp.float32(dz)
    z0 = cp.floor(z_src).astype(cp.int32)
    frac = z_src - z0.astype(cp.float32)

    valid = (z0 >= 0) & (z0 < n_z)
    has_next = valid & (z0 + 1 < n_z)

    out = cp.zeros_like(vol_gpu)
    # Interpolate where both z0 and z0+1 are valid
    idx = cp.where(has_next)[0]
    if len(idx) > 0:
        out[idx] = (
            (1 - frac[idx, None, None]) * vol_gpu[z0[idx]]
            + frac[idx, None, None] * vol_gpu[cp.clip(z0[idx] + 1, 0, n_z - 1)]
        )
    # Copy where only z0 is valid (edge slices)
    edge = cp.where(valid & ~has_next)[0]
    if len(edge) > 0:
        out[edge] = vol_gpu[z0[edge]]
    return out


def _fast_pearson_gpu(fixed_gpu, candidate_gpu):
    """Pearson r entirely in float32 on GPU -- no host transfer."""
    a = fixed_gpu.ravel()
    b = candidate_gpu.ravel()
    a_c = a - a.mean()
    b_c = b - b.mean()
    den = cp.linalg.norm(a_c) * cp.linalg.norm(b_c)
    if float(den) == 0:
        return -1.0
    return float(cp.dot(a_c, b_c) / den)


def _optimize_dz_gpu(fixed, xy_corrected, search_range, coarse_step, fine_step):
    """GPU dZ sweep: volumes stay on device, only scalar Pearson comes back."""
    fixed_gpu = cp.asarray(fixed, dtype=cp.float32)
    xy_gpu = cp.asarray(xy_corrected, dtype=cp.float32)

    best_dz, best_corr = 0.0, -1.0

    # Coarse sweep
    for dz in np.arange(-search_range, search_range + coarse_step / 2, coarse_step):
        candidate = _z_interpolate_gpu(xy_gpu, float(dz))
        corr = _fast_pearson_gpu(fixed_gpu, candidate)
        if corr > best_corr:
            best_corr = corr
            best_dz = float(dz)

    # Fine sweep around best
    for dz in np.arange(
        best_dz - coarse_step, best_dz + coarse_step + fine_step / 2, fine_step
    ):
        candidate = _z_interpolate_gpu(xy_gpu, float(dz))
        corr = _fast_pearson_gpu(fixed_gpu, candidate)
        if corr > best_corr:
            best_corr = corr
            best_dz = float(dz)

    logger.info(f"  Optimal global dZ: {best_dz:+.3f} (Pearson={best_corr:.6f})")
    return best_dz


def _optimize_dz_cpu(fixed, xy_corrected, search_range, coarse_step, fine_step):
    """CPU fallback: float32 Pearson with vectorized Z-shift."""
    fixed_flat = fixed.ravel().astype(np.float32)
    f_c = fixed_flat - fixed_flat.mean()
    f_norm = np.linalg.norm(f_c)

    def _pearson_at_dz(dz):
        shifted = _z_shift_volume(xy_corrected, dz)
        m = shifted.ravel()
        m_c = m - m.mean()
        m_norm = np.linalg.norm(m_c)
        if m_norm == 0:
            return -1.0
        return float(np.dot(f_c, m_c) / (f_norm * m_norm))

    best_dz, best_corr = 0.0, -1.0

    for dz in np.arange(-search_range, search_range + coarse_step / 2, coarse_step):
        corr = _pearson_at_dz(float(dz))
        if corr > best_corr:
            best_corr = corr
            best_dz = float(dz)

    for dz in np.arange(
        best_dz - coarse_step, best_dz + coarse_step + fine_step / 2, fine_step
    ):
        corr = _pearson_at_dz(float(dz))
        if corr > best_corr:
            best_corr = corr
            best_dz = float(dz)

    logger.info(f"  Optimal global dZ: {best_dz:+.3f} (Pearson={best_corr:.6f})")
    return best_dz


def optimize_global_dz(
    fixed: np.ndarray,
    moving: np.ndarray,
    shifts_y: np.ndarray,
    shifts_x: np.ndarray,
    search_range: float = 1.5,
    coarse_step: float = 0.25,
    fine_step: float = 0.05,
    fixed_f32: Optional[np.ndarray] = None,
) -> float:
    """
    Find optimal global Z offset by grid search.

    Pre-applies XY shifts once, then sweeps dZ with Z-only interpolation.
    Uses GPU if available for the entire sweep (volumes stay on device).

    Parameters
    ----------
    fixed, moving : (Z, Y, X) volumes
    shifts_y, shifts_x : smoothed per-slice shifts
    search_range, coarse_step, fine_step : grid search parameters
    fixed_f32 : precomputed fixed.ravel().astype(float32) (unused on GPU path)
    """
    # Apply XY shifts once -- reuse across all dZ candidates
    xy_corrected = apply_per_slice_correction(
        moving, shifts_y, shifts_x, global_dz=0.0,
    )

    if _HAS_CUPY:
        try:
            return _optimize_dz_gpu(
                fixed, xy_corrected, search_range, coarse_step, fine_step,
            )
        except Exception as e:
            logger.warning(f"GPU optimize_global_dz failed ({e}), using CPU.")

    return _optimize_dz_cpu(
        fixed, xy_corrected, search_range, coarse_step, fine_step,
    )


def per_slice_register(
    fixed: np.ndarray,
    moving: np.ndarray,
    smoothing_sigma: float = 8.0,
    optimize_z: bool = True,
    z_search_range: float = 1.5,
    max_shift: float = 0.0,
    on_progress: Optional[callable] = None,
) -> tuple[PerSliceResult, np.ndarray]:
    """
    Per-slice 2D phase correlation registration.

    Computes per-slice XY shifts via phase correlation, filters outliers,
    smooths the shift field, and optionally optimizes a global Z offset.

    Parameters
    ----------
    fixed, moving : (Z, Y, X) nuclear channel volumes
    smoothing_sigma : Gaussian sigma for smoothing shifts along Z
    optimize_z : whether to search for optimal global Z offset
    z_search_range : search range for Z offset (voxels)
    max_shift : float
        If > 0, clip smoothed XY shifts to this magnitude. Use when
        refining an already-aligned volume (e.g. after rigid registration)
        to prevent spurious large corrections from phase correlation.
    on_progress : optional callback f(step, total, message)

    Returns
    -------
    result : PerSliceResult with shift data
    registered : corrected (Z, Y, X) volume
    """
    logger.info("--- Per-slice 2D Phase Correlation ---")

    n_z = fixed.shape[0]
    # Compute Pearson in float32 -- avoids 2x memory from float64 promotion
    fixed_f32 = np.asarray(fixed, dtype=np.float32).ravel()
    corr_before = _fast_pearson(fixed_f32, moving)
    logger.info(f"  Baseline Pearson: {corr_before:.6f}")

    # Step 1: compute per-slice shifts (parallelized)
    if on_progress:
        on_progress(1, 4, "Computing per-slice shifts")
    raw_y, raw_x, quality, valid = compute_per_slice_shifts(fixed, moving)
    n_valid = int(valid.sum())
    logger.info(f"  Valid slices: {n_valid}/{n_z}")

    # Step 2: filter and smooth
    if on_progress:
        on_progress(2, 4, "Filtering and smoothing")
    smooth_y, smooth_x, n_inliers = build_smooth_shift_field(
        raw_y, raw_x, valid, n_z, sigma=smoothing_sigma,
        max_shift=max_shift,
    )
    logger.info(f"  Inliers: {n_inliers}/{n_valid} | sigma={smoothing_sigma}")

    # Step 3: optimize global Z (with pre-computed fixed stats)
    global_dz = 0.0
    if optimize_z:
        if on_progress:
            on_progress(3, 4, "Optimizing Z offset")
        global_dz = optimize_global_dz(
            fixed, moving, smooth_y, smooth_x,
            search_range=z_search_range,
            fixed_f32=fixed_f32,
        )

    # Step 4: apply correction
    if on_progress:
        on_progress(4, 4, "Applying correction")
    registered = apply_per_slice_correction(moving, smooth_y, smooth_x, global_dz)

    corr_after = _fast_pearson(fixed_f32, registered)
    logger.info(
        f"  Pearson after: {corr_after:.6f} "
        f"(delta: {corr_after - corr_before:+.6f}, "
        f"{(corr_after - corr_before) / corr_before * 100:+.1f}%)"
    )

    result = PerSliceResult(
        shifts_y=smooth_y,
        shifts_x=smooth_x,
        global_dz=global_dz,
        smoothing_sigma=smoothing_sigma,
        pearson_before=corr_before,
        pearson_after=corr_after,
        n_valid_slices=n_valid,
        n_inliers=n_inliers,
    )

    return result, registered


def apply_per_slice_to_channel(
    channel: np.ndarray,
    result: PerSliceResult,
    xy_scale: float = 1.0,
    z_scale: float = 1.0,
) -> np.ndarray:
    """
    Apply a precomputed per-slice correction to any channel.

    Parameters
    ----------
    channel : (Z, Y, X) volume to correct
    result : PerSliceResult from per_slice_register
    xy_scale : multiply XY shifts by this factor when applying at a
        different resolution (e.g. 3.5 to go from level 2 to level 0)
    z_scale : multiply Z shift + interpolate shift arrays when applying
        at a different Z resolution

    Returns
    -------
    corrected : (Z, Y, X) float32 array
    """
    shifts_y = result.shifts_y * xy_scale
    shifts_x = result.shifts_x * xy_scale

    if z_scale != 1.0 and z_scale > 0:
        # Interpolate shift field to the target Z sampling
        n_z_src = len(result.shifts_y)
        n_z_tgt = channel.shape[0]
        z_src = np.arange(n_z_src) * z_scale
        z_tgt = np.arange(n_z_tgt)
        shifts_y = np.interp(z_tgt, z_src, shifts_y)
        shifts_x = np.interp(z_tgt, z_src, shifts_x)

    global_dz = result.global_dz * z_scale

    return apply_per_slice_correction(
        channel, shifts_y, shifts_x, global_dz,
    )
