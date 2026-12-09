"""
Per-slice dense optical flow registration for IBEX multi-round alignment.

Replaces the single (dy, dx) translation per Z-slice from phase correlation
with a dense 2D displacement field per slice, capturing local tissue warping
caused by repeated stripping/restaining cycles.

Drop-in replacement for `per_slice_register` -- same interface, better results.

Methods available:
    - TV-L1 optical flow (robust to illumination changes, recommended)
    - Farnebäck (faster, polynomial approximation)
    - Demons (ITK-style, diffeomorphic option)

Author: Uderhardt Lab
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional, Tuple

import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d, map_coordinates

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------
@dataclass
class OpticalFlowResult:
    """Result container for per-slice optical flow registration."""

    displacement_y: np.ndarray  # (Z, Y, X) dense Y displacement in pixels
    displacement_x: np.ndarray  # (Z, Y, X) dense X displacement in pixels
    global_dz: float  # global Z offset applied (fractional slices)
    pearson_before: float
    pearson_after: float
    n_valid_slices: int
    smoothing_sigma_z: float
    method: str


class FlowMethod(str, Enum):
    TVL1 = "tvl1"
    FARNEBACK = "farneback"
    DEMONS = "demons"


# ---------------------------------------------------------------------------
# Preprocessing: CLAHE
# ---------------------------------------------------------------------------
def clahe_normalize(
    volume: np.ndarray,
    kernel_size: int = 128,
    clip_limit: float = 0.01,
    n_bins: int = 256,
) -> np.ndarray:
    """
    Apply CLAHE (Contrast Limited Adaptive Histogram Equalization) per slice.

    This is the single highest-impact preprocessing step for IBEX alignment.
    DAPI intensity varies drastically between rounds due to bleaching and
    restaining efficiency. CLAHE normalizes local contrast, making all
    downstream registration metrics (cross-correlation, mutual information,
    optical flow) significantly more reliable.

    Parameters
    ----------
    volume : np.ndarray
        3D volume (Z, Y, X), any dtype.
    kernel_size : int
        Tile size for adaptive equalization. 128 works well for 1024x1024.
    clip_limit : float
        Clipping limit for contrast amplification (0-1 range).
        Lower = less noise amplification. 0.01 is conservative.
    n_bins : int
        Number of histogram bins.

    Returns
    -------
    np.ndarray
        CLAHE-normalized volume, float32 in [0, 1].
    """
    from skimage.exposure import equalize_adapthist

    vol = volume.astype(np.float32)
    out = np.empty_like(vol)

    for z in range(vol.shape[0]):
        slice_2d = vol[z]
        # Normalize to [0, 1] for equalize_adapthist
        smin, smax = slice_2d.min(), slice_2d.max()
        if smax > smin:
            normed = (slice_2d - smin) / (smax - smin)
        else:
            normed = np.zeros_like(slice_2d)

        out[z] = equalize_adapthist(
            normed,
            kernel_size=kernel_size,
            clip_limit=clip_limit,
            nbins=n_bins,
        ).astype(np.float32)

    return out


# ---------------------------------------------------------------------------
# Core: compute optical flow per slice
# ---------------------------------------------------------------------------
def _compute_flow_tvl1(
    fixed_slice: np.ndarray,
    moving_slice: np.ndarray,
    attachment: float = 15.0,
    n_warp: int = 5,
    n_iter: int = 10,
    tightness: float = 0.3,
) -> Tuple[np.ndarray, np.ndarray]:
    """TV-L1 optical flow for one 2D slice pair."""
    from skimage.registration import optical_flow_tvl1

    # optical_flow_tvl1 returns (dy, dx) displacement field
    flow = optical_flow_tvl1(
        fixed_slice,
        moving_slice,
        attachment=attachment,
        num_warp=n_warp,
        num_iter=n_iter,
        tightness=tightness,
    )
    return flow[0], flow[1]  # dy, dx


def _compute_flow_farneback(
    fixed_slice: np.ndarray,
    moving_slice: np.ndarray,
    pyr_scale: float = 0.5,
    levels: int = 3,
    winsize: int = 15,
    iterations: int = 5,
    poly_n: int = 7,
    poly_sigma: float = 1.5,
) -> Tuple[np.ndarray, np.ndarray]:
    """Farnebäck optical flow for one 2D slice pair (requires OpenCV)."""
    try:
        import cv2
    except ImportError:
        raise ImportError(
            "OpenCV required for Farnebäck flow. Install with: "
            "pip install opencv-python-headless"
        )

    # Convert to uint8 for OpenCV
    def _to_uint8(img):
        img = img.astype(np.float64)
        mn, mx = img.min(), img.max()
        if mx > mn:
            img = (img - mn) / (mx - mn) * 255
        return img.astype(np.uint8)

    flow = cv2.calcOpticalFlowFarneback(
        _to_uint8(fixed_slice),
        _to_uint8(moving_slice),
        None,
        pyr_scale=pyr_scale,
        levels=levels,
        winsize=winsize,
        iterations=iterations,
        poly_n=poly_n,
        poly_sigma=poly_sigma,
        flags=0,
    )
    # OpenCV returns (dx, dy) -- swap to (dy, dx) for consistency
    return flow[..., 1], flow[..., 0]


def _compute_flow_demons(
    fixed_slice: np.ndarray,
    moving_slice: np.ndarray,
    n_iter: int = 50,
    smooth_sigma: float = 2.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Demons-style optical flow using SimpleITK (if available) or custom."""
    try:
        import SimpleITK as sitk

        fixed_itk = sitk.GetImageFromArray(fixed_slice.astype(np.float32))
        moving_itk = sitk.GetImageFromArray(moving_slice.astype(np.float32))

        demons = sitk.DemonsRegistrationFilter()
        demons.SetNumberOfIterations(n_iter)
        demons.SetStandardDeviations(smooth_sigma)

        disp_field = demons.Execute(fixed_itk, moving_itk)
        disp_arr = sitk.GetArrayFromImage(disp_field)  # (Y, X, 2)
        return disp_arr[..., 1], disp_arr[..., 0]  # dy, dx

    except ImportError:
        logger.warning(
            "SimpleITK not available for demons; falling back to TV-L1"
        )
        return _compute_flow_tvl1(fixed_slice, moving_slice)


# ---------------------------------------------------------------------------
# Warp a 2D slice using a displacement field
# ---------------------------------------------------------------------------
def _warp_slice(
    image: np.ndarray,
    dy: np.ndarray,
    dx: np.ndarray,
    order: int = 1,
) -> np.ndarray:
    """Apply dense displacement field to warp a 2D image."""
    ny, nx = image.shape
    grid_y, grid_x = np.mgrid[0:ny, 0:nx].astype(np.float32)
    coords = np.array([grid_y + dy, grid_x + dx])
    return map_coordinates(image, coords, order=order, mode="constant", cval=0)


# ---------------------------------------------------------------------------
# Z-coherence: smooth displacement fields along Z
# ---------------------------------------------------------------------------
def _smooth_fields_along_z(
    disp_y: np.ndarray,
    disp_x: np.ndarray,
    sigma: float = 8.0,
    outlier_threshold: float = 3.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Smooth dense displacement fields along Z for temporal coherence.

    For each (y, x) position, the displacement trajectory along Z is
    smoothed with a Gaussian. Outlier slices (where the flow magnitude
    deviates from the local median by > threshold * MAD) are replaced
    by interpolation before smoothing.

    Parameters
    ----------
    disp_y, disp_x : np.ndarray
        (Z, Y, X) displacement fields.
    sigma : float
        Gaussian sigma for Z-smoothing (in slices).
    outlier_threshold : float
        MAD-based outlier rejection threshold.

    Returns
    -------
    Smoothed (disp_y, disp_x).
    """
    nz = disp_y.shape[0]

    if sigma <= 0 or nz < 3:
        return disp_y, disp_x

    # Compute per-slice mean displacement for outlier detection
    mean_dy = np.array([disp_y[z].mean() for z in range(nz)])
    mean_dx = np.array([disp_x[z].mean() for z in range(nz)])
    mag = np.sqrt(mean_dy**2 + mean_dx**2)

    # MAD-based outlier detection on the mean displacement magnitude
    med = np.median(mag)
    mad = np.median(np.abs(mag - med)) * 1.4826  # scale to std
    if mad > 0:
        outliers = np.abs(mag - med) > outlier_threshold * mad
        n_outliers = outliers.sum()
        if n_outliers > 0:
            logger.info(f"Optical flow Z-smooth: {n_outliers} outlier slices detected")
            # Replace outlier slices with linear interpolation
            good_idx = np.where(~outliers)[0]
            bad_idx = np.where(outliers)[0]
            if len(good_idx) >= 2:
                for z in bad_idx:
                    disp_y[z] = np.interp(z, good_idx, [disp_y[g].mean() for g in good_idx]) * np.ones_like(disp_y[z])
                    disp_x[z] = np.interp(z, good_idx, [disp_x[g].mean() for g in good_idx]) * np.ones_like(disp_x[z])

    # Smooth along Z axis (axis=0)
    disp_y_smooth = gaussian_filter1d(disp_y, sigma=sigma, axis=0)
    disp_x_smooth = gaussian_filter1d(disp_x, sigma=sigma, axis=0)

    return disp_y_smooth, disp_x_smooth


# ---------------------------------------------------------------------------
# Global Z optimization (same logic as per_slice but for dense flow)
# ---------------------------------------------------------------------------
def _optimize_global_z(
    fixed: np.ndarray,
    moving: np.ndarray,
    search_range: float = 5.0,
    step: float = 0.5,
) -> float:
    """
    Find optimal global Z shift by brute-force Pearson maximization.

    Parameters
    ----------
    fixed, moving : np.ndarray
        3D volumes (Z, Y, X).
    search_range : float
        Search range in slices (symmetric around 0).
    step : float
        Step size for the search grid.

    Returns
    -------
    float
        Optimal Z shift in fractional slices.
    """
    nz = fixed.shape[0]
    z_offsets = np.arange(-search_range, search_range + step, step)
    best_corr = -np.inf
    best_dz = 0.0

    # Downsample XY for speed
    f_ds = fixed[:, ::4, ::4].astype(np.float32)
    m_ds = moving[:, ::4, ::4].astype(np.float32)

    # Precompute fixed stats
    f_flat = f_ds.ravel()
    f_c = f_flat - f_flat.mean()
    f_norm = np.linalg.norm(f_c)

    for dz in z_offsets:
        if abs(dz) < 0.01:
            shifted = m_ds
        else:
            shifted = _apply_z_shift(m_ds, dz)

        s_flat = shifted.ravel()
        s_c = s_flat - s_flat.mean()
        s_norm = np.linalg.norm(s_c)
        corr = float(np.dot(f_c, s_c) / (f_norm * s_norm)) if s_norm > 1e-12 else 0.0

        if corr > best_corr:
            best_corr = corr
            best_dz = dz

    logger.info(f"Global Z optimization: dZ={best_dz:+.1f} slices (r={best_corr:.4f})")
    return best_dz


def _apply_z_shift(volume: np.ndarray, dz: float) -> np.ndarray:
    """Shift volume along Z by fractional amount using linear interpolation."""
    if abs(dz) < 0.01:
        return volume.copy()

    nz = volume.shape[0]
    z_src = np.arange(nz, dtype=np.float64) + dz
    z0 = np.floor(z_src).astype(np.intp)
    frac = (z_src - z0).astype(np.float32)

    valid = (z0 >= 0) & (z0 < nz)
    blend = valid & (z0 + 1 < nz) & (frac > 0)
    copy_only = valid & ~blend

    out = np.zeros_like(volume, dtype=np.float32)
    if copy_only.any():
        out[copy_only] = volume[z0[copy_only]]
    if blend.any():
        f = frac[blend, None, None]
        out[blend] = (1 - f) * volume[z0[blend]] + f * volume[z0[blend] + 1]
    return out


# ---------------------------------------------------------------------------
# Pearson correlation
# ---------------------------------------------------------------------------
def _pearson_3d(a: np.ndarray, b: np.ndarray) -> float:
    """Pearson correlation between two 3D volumes (float32)."""
    a_flat = a.ravel().astype(np.float32)
    b_flat = b.ravel().astype(np.float32)
    a_c = a_flat - a_flat.mean()
    b_c = b_flat - b_flat.mean()
    den = np.linalg.norm(a_c) * np.linalg.norm(b_c)
    return float(np.dot(a_c, b_c) / den) if den > 1e-12 else 0.0


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------
def optical_flow_register(
    fixed: np.ndarray,
    moving: np.ndarray,
    method: str = "tvl1",
    smoothing_sigma_z: float = 8.0,
    optimize_z: bool = True,
    z_search_range: float = 5.0,
    use_clahe: bool = True,
    clahe_clip: float = 0.01,
    # TV-L1 params
    tvl1_attachment: float = 15.0,
    tvl1_n_warp: int = 5,
    tvl1_n_iter: int = 10,
    tvl1_tightness: float = 0.3,
    # Farnebäck params
    farneback_winsize: int = 15,
    farneback_levels: int = 3,
    farneback_poly_n: int = 7,
    # Demons params
    demons_n_iter: int = 50,
    demons_sigma: float = 2.0,
    # Spatial smoothing of flow fields
    spatial_sigma: float = 2.0,
    # Outlier params
    outlier_threshold: float = 3.0,
) -> Tuple[OpticalFlowResult, np.ndarray]:
    """
    Per-slice dense optical flow registration.

    Drop-in replacement for per_slice_register. Instead of computing one
    (dy, dx) translation per Z-slice, computes a full dense displacement
    field per slice to capture local tissue warping.

    Parameters
    ----------
    fixed, moving : np.ndarray
        3D volumes (Z, Y, X), same shape.
    method : str
        'tvl1' (recommended), 'farneback', or 'demons'.
    smoothing_sigma_z : float
        Gaussian sigma for smoothing displacement fields along Z.
    optimize_z : bool
        Whether to find optimal global Z offset first.
    z_search_range : float
        Search range for Z optimization (in slices).
    use_clahe : bool
        Apply CLAHE normalization before computing flow.
    clahe_clip : float
        CLAHE clip limit.
    spatial_sigma : float
        Gaussian sigma for spatial smoothing of each flow field (pixels).
        Regularizes the deformation. Set to 0 to disable.
    outlier_threshold : float
        MAD-based threshold for Z-outlier rejection.

    Returns
    -------
    (OpticalFlowResult, registered_volume)
        Result metadata and the warped moving volume.
    """
    assert fixed.shape == moving.shape, (
        f"Shape mismatch: {fixed.shape} vs {moving.shape}"
    )

    nz, ny, nx = fixed.shape
    logger.info(
        f"Optical flow registration: {nz}x{ny}x{nx}, method={method}, "
        f"sigma_z={smoothing_sigma_z}, spatial_sigma={spatial_sigma}"
    )

    pearson_before = _pearson_3d(fixed, moving)
    logger.info(f"Pearson before: {pearson_before:.4f}")

    # --- Global Z optimization ---
    global_dz = 0.0
    work_moving = moving.copy()
    if optimize_z:
        global_dz = _optimize_global_z(fixed, moving, search_range=z_search_range)
        if abs(global_dz) > 0.01:
            work_moving = _apply_z_shift(moving, global_dz)

    # --- CLAHE preprocessing (for flow computation only) ---
    if use_clahe:
        logger.info("Applying CLAHE normalization for flow computation...")
        fixed_proc = clahe_normalize(fixed, clip_limit=clahe_clip)
        moving_proc = clahe_normalize(work_moving, clip_limit=clahe_clip)
    else:
        fixed_proc = fixed.astype(np.float32)
        moving_proc = work_moving.astype(np.float32)

    # --- Compute flow per slice ---
    disp_y = np.zeros((nz, ny, nx), dtype=np.float32)
    disp_x = np.zeros((nz, ny, nx), dtype=np.float32)

    flow_func = {
        "tvl1": lambda f, m: _compute_flow_tvl1(
            f, m,
            attachment=tvl1_attachment,
            n_warp=tvl1_n_warp,
            n_iter=tvl1_n_iter,
            tightness=tvl1_tightness,
        ),
        "farneback": lambda f, m: _compute_flow_farneback(
            f, m,
            winsize=farneback_winsize,
            levels=farneback_levels,
            poly_n=farneback_poly_n,
        ),
        "demons": lambda f, m: _compute_flow_demons(
            f, m,
            n_iter=demons_n_iter,
            smooth_sigma=demons_sigma,
        ),
    }

    if method not in flow_func:
        raise ValueError(f"Unknown method '{method}'. Use: {list(flow_func)}")

    compute_flow = flow_func[method]

    # Precompute tissue mask for edge tapering: where both fixed and
    # moving have signal, flow is trusted.  Near tissue boundaries the
    # displacement is tapered to zero via a distance-based weight map
    # to prevent edge warping from unconstrained flow extrapolation.
    _TAPER_WIDTH = 16  # pixels -- cosine ramp width at tissue edges
    tissue_masks = {}
    for z in range(nz):
        f_ok = fixed_proc[z] > 1e-4
        m_ok = moving_proc[z] > 1e-4
        both = f_ok & m_ok
        if both.any():
            from scipy.ndimage import distance_transform_edt
            dist = distance_transform_edt(both).astype(np.float32)
            weight = np.clip(dist / _TAPER_WIDTH, 0.0, 1.0)
            tissue_masks[z] = weight

    def _process_slice(z):
        f_slice = fixed_proc[z]
        m_slice = moving_proc[z]
        if f_slice.max() < 1e-6 or m_slice.max() < 1e-6:
            return z, None, None
        try:
            dy, dx = compute_flow(f_slice, m_slice)
            if spatial_sigma > 0:
                dy = gaussian_filter(dy, sigma=spatial_sigma)
                dx = gaussian_filter(dx, sigma=spatial_sigma)
            # Taper flow to zero at tissue boundaries
            if z in tissue_masks:
                w = tissue_masks[z]
                dy = dy * w
                dx = dx * w
            return z, dy, dx
        except Exception as e:
            logger.warning(f"Flow computation failed at z={z}: {e}")
            return z, None, None

    from concurrent.futures import ThreadPoolExecutor
    import os
    n_workers = min(os.cpu_count() or 8, nz, 32)
    logger.info(f"Computing {method} flow on {n_workers} threads...")

    n_valid = 0
    with ThreadPoolExecutor(max_workers=n_workers) as pool:
        for z, dy, dx in pool.map(_process_slice, range(nz)):
            if dy is not None:
                disp_y[z] = dy
                disp_x[z] = dx
                n_valid += 1

    logger.info(f"Valid slices: {n_valid}/{nz}")

    # --- Smooth along Z for temporal coherence ---
    disp_y, disp_x = _smooth_fields_along_z(
        disp_y, disp_x,
        sigma=smoothing_sigma_z,
        outlier_threshold=outlier_threshold,
    )

    # --- Apply displacement to original (non-CLAHE) moving volume ---
    registered = np.empty_like(moving)
    for z in range(nz):
        if abs(global_dz) > 0.01:
            src_slice = work_moving[z]
        else:
            src_slice = moving[z]
        registered[z] = _warp_slice(src_slice, disp_y[z], disp_x[z])

    pearson_after = _pearson_3d(fixed, registered)
    logger.info(f"Pearson after: {pearson_after:.4f} ({pearson_after - pearson_before:+.4f})")

    result = OpticalFlowResult(
        displacement_y=disp_y,
        displacement_x=disp_x,
        global_dz=global_dz,
        pearson_before=pearson_before,
        pearson_after=pearson_after,
        n_valid_slices=n_valid,
        smoothing_sigma_z=smoothing_sigma_z,
        method=method,
    )

    return result, registered


# ---------------------------------------------------------------------------
# Apply precomputed flow to an arbitrary channel
# ---------------------------------------------------------------------------
def apply_flow_to_channel(
    channel: np.ndarray,
    result: OpticalFlowResult,
    xy_scale: float = 1.0,
    z_scale: float = 1.0,
) -> np.ndarray:
    """
    Apply a precomputed optical flow result to any channel volume.

    Scales displacement fields and global dZ for a different output
    resolution than the registration level.

    Parameters
    ----------
    channel : np.ndarray
        (Z, Y, X) volume to transform.
    result : OpticalFlowResult
        Precomputed flow from ``optical_flow_register``.
    xy_scale : float
        XY scale factor (e.g. 4.0 to go from level 2 to level 0).
    z_scale : float
        Z scale factor.

    Returns
    -------
    np.ndarray
        Warped volume, same shape and dtype as *channel*.
    """
    from scipy.ndimage import zoom

    out_nz, out_ny, out_nx = channel.shape
    reg_nz, reg_ny, reg_nx = result.displacement_y.shape

    # Scale displacement values by xy_scale (displacements are in reg-level px)
    disp_y = result.displacement_y.astype(np.float64) * xy_scale
    disp_x = result.displacement_x.astype(np.float64) * xy_scale

    # Resize displacement fields spatially (Y, X) to output shape
    if out_ny != reg_ny or out_nx != reg_nx:
        zy = 1.0  # keep Z as-is for now
        sy = out_ny / reg_ny
        sx = out_nx / reg_nx
        disp_y = zoom(disp_y, (zy, sy, sx), order=1)
        disp_x = zoom(disp_x, (zy, sy, sx), order=1)
        # Trim to exact shape in case of rounding
        disp_y = disp_y[:, :out_ny, :out_nx]
        disp_x = disp_x[:, :out_ny, :out_nx]

    # Interpolate displacement fields along Z when z_scale != 1.0
    if abs(z_scale - 1.0) > 1e-6 and reg_nz > 1:
        reg_z_coords = np.arange(reg_nz, dtype=np.float64)
        out_z_coords = np.arange(out_nz, dtype=np.float64) / z_scale

        new_disp_y = np.empty((out_nz, disp_y.shape[1], disp_y.shape[2]),
                              dtype=np.float64)
        new_disp_x = np.empty_like(new_disp_y)
        for y in range(disp_y.shape[1]):
            for x in range(disp_y.shape[2]):
                new_disp_y[:, y, x] = np.interp(
                    out_z_coords, reg_z_coords, disp_y[:, y, x],
                )
                new_disp_x[:, y, x] = np.interp(
                    out_z_coords, reg_z_coords, disp_x[:, y, x],
                )
        disp_y = new_disp_y
        disp_x = new_disp_x

    # Scale global dZ
    global_dz = result.global_dz * z_scale

    # Apply: per-slice Z-shift + warp
    out = np.empty_like(channel)
    for z in range(out_nz):
        # Fractional source Z index accounting for global dZ.
        # Sign: optical_flow_register optimizes dz for _apply_z_shift,
        # which samples src_z = z + dz; re-applying must match (this
        # previously used z - dz, silently re-shifting channels the
        # wrong way whenever optimize_z found a nonzero offset).
        src_z = z + global_dz
        z_lo = int(np.floor(src_z))
        z_hi = z_lo + 1
        frac = src_z - z_lo

        # Interpolate source slice along Z
        if z_lo < 0:
            src_slice = channel[0].astype(np.float64)
        elif z_hi >= out_nz:
            src_slice = channel[-1].astype(np.float64)
        elif abs(frac) < 1e-6:
            src_slice = channel[z_lo].astype(np.float64)
        else:
            src_slice = (
                (1.0 - frac) * channel[z_lo].astype(np.float64)
                + frac * channel[z_hi].astype(np.float64)
            )

        # Use displacement field for this output Z slice
        dy_z = disp_y[z] if z < disp_y.shape[0] else np.zeros((out_ny, out_nx))
        dx_z = disp_x[z] if z < disp_x.shape[0] else np.zeros((out_ny, out_nx))

        out[z] = _warp_slice(src_slice, dy_z, dx_z)

    return out
