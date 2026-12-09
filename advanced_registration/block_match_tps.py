"""
Block-matching with thin-plate spline (TPS) interpolation for IBEX alignment.

Divides each Z-slice into overlapping blocks, computes phase correlation
per block to get a sparse grid of local shifts, rejects outliers via MAD,
then fits a thin-plate spline through the inlier shifts to produce a smooth
dense deformation field.

This is the approach used internally by BigStitcher/BigWarp and is a robust
middle ground between single-translation-per-slice and full optical flow:

    - Each block has enough signal for reliable cross-correlation
    - TPS interpolation regularizes the result (smooth, invertible)
    - More robust than optical flow for large displacements
    - Works well with sparse nuclear (DAPI) signal

Author: Uderhardt Lab
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
from scipy.ndimage import gaussian_filter1d, map_coordinates
from scipy.interpolate import RBFInterpolator

logger = logging.getLogger(__name__)


@dataclass
class BlockMatchResult:
    """Result container for block-matching + TPS registration."""

    displacement_y: np.ndarray  # (Z, Y, X) dense displacement field
    displacement_x: np.ndarray
    global_dz: float
    pearson_before: float
    pearson_after: float
    n_valid_slices: int
    n_blocks_per_slice: int
    mean_inlier_fraction: float
    smoothing_sigma_z: float
    block_size: int
    overlap: float


# ---------------------------------------------------------------------------
# Phase correlation for a single block pair
# ---------------------------------------------------------------------------
def _phase_correlate_block(
    fixed_block: np.ndarray,
    moving_block: np.ndarray,
    upsample_factor: int = 10,
) -> Tuple[float, float, float]:
    """
    Sub-pixel phase correlation for a 2D block pair.

    Returns (dy, dx, confidence) where confidence is the peak height
    normalized by the mean of the correlation surface.
    """
    from skimage.registration import phase_cross_correlation

    try:
        shift, error, phasediff = phase_cross_correlation(
            fixed_block.astype(np.float64),
            moving_block.astype(np.float64),
            upsample_factor=upsample_factor,
            normalization=None,
        )
        # Confidence: inverse of error (higher = better)
        confidence = 1.0 / (error + 1e-8)
        return shift[0], shift[1], confidence
    except Exception:
        return 0.0, 0.0, 0.0


# ---------------------------------------------------------------------------
# Extract blocks from a 2D slice
# ---------------------------------------------------------------------------
def _extract_blocks(
    image: np.ndarray,
    block_size: int = 128,
    overlap: float = 0.5,
) -> list[Tuple[int, int, np.ndarray]]:
    """
    Extract overlapping blocks from a 2D image.

    Returns list of (center_y, center_x, block_array).
    """
    ny, nx = image.shape
    step = int(block_size * (1 - overlap))
    step = max(step, 1)

    blocks = []
    for y0 in range(0, ny - block_size + 1, step):
        for x0 in range(0, nx - block_size + 1, step):
            block = image[y0 : y0 + block_size, x0 : x0 + block_size]
            cy = y0 + block_size // 2
            cx = x0 + block_size // 2
            blocks.append((cy, cx, block))

    return blocks


# ---------------------------------------------------------------------------
# Outlier rejection on sparse shift grid
# ---------------------------------------------------------------------------
def _reject_outliers_mad(
    centers_y: np.ndarray,
    centers_x: np.ndarray,
    shifts_y: np.ndarray,
    shifts_x: np.ndarray,
    confidences: np.ndarray,
    threshold: float = 3.0,
    min_confidence_percentile: float = 20.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Reject outlier shifts using MAD (Median Absolute Deviation) and confidence.

    Two-stage filtering:
    1. Remove low-confidence matches (bottom percentile)
    2. MAD-based outlier rejection on shift magnitudes

    Returns filtered (centers_y, centers_x, shifts_y, shifts_x).
    """
    n = len(shifts_y)
    if n < 4:
        return centers_y, centers_x, shifts_y, shifts_x

    mask = np.ones(n, dtype=bool)

    # Stage 1: confidence filter
    if min_confidence_percentile > 0:
        conf_thresh = np.percentile(confidences, min_confidence_percentile)
        mask &= confidences >= conf_thresh

    # Stage 2: MAD on shift magnitude
    mag = np.sqrt(shifts_y**2 + shifts_x**2)
    med = np.median(mag[mask])
    mad = np.median(np.abs(mag[mask] - med)) * 1.4826
    if mad > 0.1:
        mask &= np.abs(mag - med) < threshold * mad

    # Stage 3: reject physically implausible shifts (> half block size)
    max_shift = 64  # pixels
    mask &= np.abs(shifts_y) < max_shift
    mask &= np.abs(shifts_x) < max_shift

    n_kept = mask.sum()
    logger.debug(f"  Block outlier rejection: {n} -> {n_kept} inliers")

    return centers_y[mask], centers_x[mask], shifts_y[mask], shifts_x[mask]


# ---------------------------------------------------------------------------
# Thin-plate spline interpolation of sparse shifts -> dense field
# ---------------------------------------------------------------------------
def _tps_interpolate(
    centers_y: np.ndarray,
    centers_x: np.ndarray,
    values: np.ndarray,
    shape: Tuple[int, int],
    smoothing: float = 1.0,
) -> np.ndarray:
    """
    Interpolate sparse values at (centers_y, centers_x) to a dense 2D grid
    using RBF (thin-plate spline) interpolation.

    Uses scipy's RBFInterpolator with thin_plate_spline kernel for smooth
    interpolation. Falls back to linear if too few points.

    Parameters
    ----------
    centers_y, centers_x : np.ndarray
        Coordinates of known shift values.
    values : np.ndarray
        Shift values at those coordinates.
    shape : (ny, nx)
        Output grid shape.
    smoothing : float
        Smoothing parameter (higher = smoother, more regularized).

    Returns
    -------
    np.ndarray
        Dense 2D field of shape (ny, nx).
    """
    ny, nx = shape
    n_points = len(values)

    if n_points == 0:
        return np.zeros((ny, nx), dtype=np.float32)

    if n_points < 3:
        # Too few points -- use constant (median)
        return np.full((ny, nx), np.median(values), dtype=np.float32)

    # Build the interpolator
    points = np.column_stack([centers_y, centers_x])

    try:
        rbf = RBFInterpolator(
            points,
            values,
            kernel="thin_plate_spline",
            smoothing=smoothing,
        )

        # Evaluate on a dense grid (subsample for speed, then resize)
        subsample = max(1, min(ny, nx) // 128)
        grid_y = np.arange(0, ny, subsample)
        grid_x = np.arange(0, nx, subsample)
        gy, gx = np.meshgrid(grid_y, grid_x, indexing="ij")
        query = np.column_stack([gy.ravel(), gx.ravel()])

        interp_values = rbf(query).reshape(gy.shape)

        # Resize to full resolution if subsampled
        if subsample > 1:
            from scipy.ndimage import zoom

            zoom_y = ny / interp_values.shape[0]
            zoom_x = nx / interp_values.shape[1]
            interp_values = zoom(interp_values, (zoom_y, zoom_x), order=3)
            # Trim to exact shape
            interp_values = interp_values[:ny, :nx]

        return interp_values.astype(np.float32)

    except Exception as e:
        logger.warning(f"TPS interpolation failed: {e}. Using median fallback.")
        return np.full((ny, nx), np.median(values), dtype=np.float32)


# ---------------------------------------------------------------------------
# Process one slice: block match + TPS
# ---------------------------------------------------------------------------
def _process_slice_block_tps(
    fixed_slice: np.ndarray,
    moving_slice: np.ndarray,
    block_size: int = 128,
    overlap: float = 0.5,
    outlier_threshold: float = 3.0,
    tps_smoothing: float = 1.0,
    upsample_factor: int = 10,
) -> Tuple[np.ndarray, np.ndarray, int, int]:
    """
    Block-matching + TPS for one 2D slice pair.

    Returns (dy_field, dx_field, n_blocks, n_inliers).
    """
    ny, nx = fixed_slice.shape

    # Extract blocks
    fixed_blocks = _extract_blocks(fixed_slice, block_size, overlap)
    moving_blocks = _extract_blocks(moving_slice, block_size, overlap)

    n_blocks = len(fixed_blocks)
    if n_blocks == 0:
        return (
            np.zeros((ny, nx), dtype=np.float32),
            np.zeros((ny, nx), dtype=np.float32),
            0, 0,
        )

    # Match blocks
    centers_y = np.array([b[0] for b in fixed_blocks], dtype=np.float64)
    centers_x = np.array([b[1] for b in fixed_blocks], dtype=np.float64)
    shifts_y = np.zeros(n_blocks)
    shifts_x = np.zeros(n_blocks)
    confidences = np.zeros(n_blocks)

    for i, (fb, mb) in enumerate(zip(fixed_blocks, moving_blocks)):
        _, _, f_block = fb
        _, _, m_block = mb
        dy, dx, conf = _phase_correlate_block(f_block, m_block, upsample_factor)
        shifts_y[i] = dy
        shifts_x[i] = dx
        confidences[i] = conf

    # Outlier rejection
    cy_in, cx_in, sy_in, sx_in = _reject_outliers_mad(
        centers_y, centers_x, shifts_y, shifts_x, confidences,
        threshold=outlier_threshold,
    )
    n_inliers = len(sy_in)

    # TPS interpolation -> dense fields
    dy_field = _tps_interpolate(cy_in, cx_in, sy_in, (ny, nx), tps_smoothing)
    dx_field = _tps_interpolate(cy_in, cx_in, sx_in, (ny, nx), tps_smoothing)

    return dy_field, dx_field, n_blocks, n_inliers


# ---------------------------------------------------------------------------
# Warp + Pearson (shared with optical_flow module)
# ---------------------------------------------------------------------------
def _warp_slice(image, dy, dx, order=1):
    ny, nx = image.shape
    gy, gx = np.mgrid[0:ny, 0:nx].astype(np.float32)
    coords = np.array([gy + dy, gx + dx])
    return map_coordinates(image, coords, order=order, mode="constant", cval=0)


def _pearson_3d(a, b):
    af = a.ravel().astype(np.float64)
    bf = b.ravel().astype(np.float64)
    am, bm = af.mean(), bf.mean()
    num = np.sum((af - am) * (bf - bm))
    den = np.sqrt(np.sum((af - am) ** 2) * np.sum((bf - bm) ** 2))
    return float(num / den) if den > 1e-12 else 0.0


def _optimize_global_z(fixed, moving, search_range=5.0, step=0.5):
    nz = fixed.shape[0]
    offsets = np.arange(-search_range, search_range + step, step)
    best_corr, best_dz = -np.inf, 0.0
    f_ds = fixed[:, ::4, ::4].astype(np.float64)
    m_ds = moving[:, ::4, ::4].astype(np.float64)
    for dz in offsets:
        if abs(dz) < 0.01:
            shifted = m_ds
        else:
            coords_z = np.arange(nz, dtype=np.float64) - dz
            shifted = np.empty_like(m_ds)
            for y in range(m_ds.shape[1]):
                for x in range(m_ds.shape[2]):
                    shifted[:, y, x] = np.interp(
                        coords_z, np.arange(nz, dtype=np.float64), m_ds[:, y, x]
                    )
        corr = _pearson_3d(f_ds, shifted)
        if corr > best_corr:
            best_corr, best_dz = corr, dz
    return best_dz


def _apply_z_shift(volume, dz):
    if abs(dz) < 0.01:
        return volume.copy()
    nz, ny, nx = volume.shape
    coords_z = np.arange(nz, dtype=np.float64) - dz
    out = np.empty_like(volume)
    for y in range(ny):
        for x in range(nx):
            out[:, y, x] = np.interp(
                coords_z, np.arange(nz, dtype=np.float64),
                volume[:, y, x].astype(np.float64),
            )
    return out


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------
def block_match_register(
    fixed: np.ndarray,
    moving: np.ndarray,
    block_size: int = 128,
    overlap: float = 0.5,
    outlier_threshold: float = 3.0,
    tps_smoothing: float = 1.0,
    upsample_factor: int = 10,
    smoothing_sigma_z: float = 8.0,
    optimize_z: bool = True,
    z_search_range: float = 5.0,
    use_clahe: bool = True,
    clahe_clip: float = 0.01,
) -> Tuple[BlockMatchResult, np.ndarray]:
    """
    Per-slice block-matching + TPS registration.

    Divides each Z-slice into overlapping blocks, computes sub-pixel phase
    correlation per block, rejects outliers, fits thin-plate spline to get
    dense deformation field, smooths along Z for coherence.

    Parameters
    ----------
    fixed, moving : np.ndarray
        3D volumes (Z, Y, X), same shape.
    block_size : int
        Block size in pixels. 128 works well for 1024x1024 slices.
        Smaller blocks = more local detail but noisier.
    overlap : float
        Fractional overlap between adjacent blocks (0-1). 0.5 recommended.
    outlier_threshold : float
        MAD-based threshold for rejecting bad block matches.
    tps_smoothing : float
        TPS regularization. Higher = smoother deformation.
        1.0 is good default; increase for noisy data.
    upsample_factor : int
        Sub-pixel precision for phase correlation.
    smoothing_sigma_z : float
        Gaussian sigma for Z-axis smoothing of displacement fields.
    optimize_z : bool
        Find global Z offset before block matching.
    z_search_range : float
        Z search range in slices.
    use_clahe : bool
        Apply CLAHE before block matching.
    clahe_clip : float
        CLAHE clip limit.

    Returns
    -------
    (BlockMatchResult, registered_volume)
    """
    assert fixed.shape == moving.shape, f"Shape mismatch: {fixed.shape} vs {moving.shape}"
    nz, ny, nx = fixed.shape

    logger.info(
        f"Block-match registration: {nz}x{ny}x{nx}, "
        f"block={block_size}, overlap={overlap}, tps_smooth={tps_smoothing}"
    )

    pearson_before = _pearson_3d(fixed, moving)
    logger.info(f"Pearson before: {pearson_before:.4f}")

    # --- Global Z ---
    global_dz = 0.0
    work_moving = moving.copy()
    if optimize_z:
        global_dz = _optimize_global_z(fixed, moving, search_range=z_search_range)
        if abs(global_dz) > 0.01:
            work_moving = _apply_z_shift(moving, global_dz)
            logger.info(f"Applied global dZ={global_dz:+.1f}")

    # --- CLAHE ---
    if use_clahe:
        from .optical_flow import clahe_normalize

        logger.info("Applying CLAHE...")
        fixed_proc = clahe_normalize(fixed, clip_limit=clahe_clip)
        moving_proc = clahe_normalize(work_moving, clip_limit=clahe_clip)
    else:
        fixed_proc = fixed.astype(np.float32)
        moving_proc = work_moving.astype(np.float32)

    # --- Block matching per slice ---
    disp_y = np.zeros((nz, ny, nx), dtype=np.float32)
    disp_x = np.zeros((nz, ny, nx), dtype=np.float32)
    n_valid = 0
    total_blocks = 0
    total_inliers = 0

    for z in range(nz):
        f_slice = fixed_proc[z]
        m_slice = moving_proc[z]

        if f_slice.max() < 1e-6 or m_slice.max() < 1e-6:
            continue

        dy, dx, n_blk, n_inl = _process_slice_block_tps(
            f_slice, m_slice,
            block_size=block_size,
            overlap=overlap,
            outlier_threshold=outlier_threshold,
            tps_smoothing=tps_smoothing,
            upsample_factor=upsample_factor,
        )
        disp_y[z] = dy
        disp_x[z] = dx
        n_valid += 1
        total_blocks += n_blk
        total_inliers += n_inl

        if (z + 1) % 10 == 0 or z == nz - 1:
            logger.info(f"  Slice {z + 1}/{nz} ({n_inl}/{n_blk} inliers)")

    # --- Z smoothing ---
    if smoothing_sigma_z > 0 and nz > 2:
        disp_y = gaussian_filter1d(disp_y, sigma=smoothing_sigma_z, axis=0)
        disp_x = gaussian_filter1d(disp_x, sigma=smoothing_sigma_z, axis=0)

    # --- Apply to original moving volume ---
    registered = np.empty_like(moving)
    for z in range(nz):
        src = work_moving[z] if abs(global_dz) > 0.01 else moving[z]
        registered[z] = _warp_slice(src, disp_y[z], disp_x[z])

    pearson_after = _pearson_3d(fixed, registered)
    logger.info(f"Pearson after: {pearson_after:.4f} ({pearson_after - pearson_before:+.4f})")

    mean_inlier = total_inliers / max(total_blocks, 1)
    n_blocks_per_slice = total_blocks // max(n_valid, 1)

    result = BlockMatchResult(
        displacement_y=disp_y,
        displacement_x=disp_x,
        global_dz=global_dz,
        pearson_before=pearson_before,
        pearson_after=pearson_after,
        n_valid_slices=n_valid,
        n_blocks_per_slice=n_blocks_per_slice,
        mean_inlier_fraction=mean_inlier,
        smoothing_sigma_z=smoothing_sigma_z,
        block_size=block_size,
        overlap=overlap,
    )

    return result, registered


# ---------------------------------------------------------------------------
# Apply precomputed block-match result to an arbitrary channel
# ---------------------------------------------------------------------------
def apply_block_to_channel(
    channel: np.ndarray,
    result: BlockMatchResult,
    xy_scale: float = 1.0,
    z_scale: float = 1.0,
) -> np.ndarray:
    """
    Apply a precomputed block-match + TPS result to any channel volume.

    Delegates to ``apply_flow_to_channel`` since ``BlockMatchResult`` has
    the same displacement field layout (``displacement_y``, ``displacement_x``,
    ``global_dz``).

    Parameters
    ----------
    channel : np.ndarray
        (Z, Y, X) volume to transform.
    result : BlockMatchResult
        Precomputed result from ``block_match_register``.
    xy_scale : float
        XY scale factor.
    z_scale : float
        Z scale factor.

    Returns
    -------
    np.ndarray
        Warped volume, same shape as *channel*.
    """
    from .optical_flow import apply_flow_to_channel

    return apply_flow_to_channel(channel, result, xy_scale, z_scale)
