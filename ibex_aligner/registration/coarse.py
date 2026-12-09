"""
Stage 1 -- Coarse Rigid Registration
====================================

Strategy:
  1. Phase cross-correlation (GPU FFT via CuPy) on the coarsest pyramid level
     -> sub-voxel translation estimate (fast, seconds not minutes)
  2. Optional: Point-cloud Coherent Point Drift (CPD) on nucleus centroids
     -> adds rotation correction on top of translation

Phase correlation is used first because it's:
  - Extremely fast on GPU (FFT-based, O(N log N))
  - Invariant to intensity differences between rounds
  - Gives a global translation with sub-pixel accuracy

CPD on centroids then corrects rotation/anisotropic scaling
that pure phase correlation misses.
"""

import numpy as np
import logging
from dataclasses import dataclass
from typing import Optional

logger = logging.getLogger(__name__)

from ibex_aligner.utils.preprocessing import HAS_CUPY
if HAS_CUPY:
    import cupy as cp
    import cupyx.scipy.fft as gpu_fft
else:
    import scipy.fft as cpu_fft

try:
    from pycpd import RigidRegistration, AffineRegistration
    HAS_PYCPD = True
except ImportError:
    HAS_PYCPD = False
    logger.warning("pycpd not found -- CPD centroid registration will be skipped.")


@dataclass
class RigidTransform:
    """Encapsulates a rigid (translation + rotation + scale) transform."""
    translation: np.ndarray      # (3,) [dz, dy, dx] in voxels at the level used
    rotation: np.ndarray         # (3, 3) rotation matrix (identity if not estimated)
    scale: float                 # isotropic scale factor (1.0 if not estimated)
    level_used: int              # pyramid level at which this was estimated
    voxel_size_at_level: tuple   # (vz, vy, vx) um

    def translation_um(self) -> np.ndarray:
        """Translation in physical units (um)."""
        return self.translation * np.array(self.voxel_size_at_level)

    def to_full_resolution(self, full_res_level: int = 0) -> "RigidTransform":
        """Scale translation to full-resolution voxel units."""
        factor = 2 ** (self.level_used - full_res_level)
        return RigidTransform(
            translation=self.translation * factor,
            rotation=self.rotation,
            scale=self.scale,
            level_used=full_res_level,
            voxel_size_at_level=tuple(
                v / factor for v in self.voxel_size_at_level
            ),
        )


# -- Phase Correlation ---------------------------------------------------------

def phase_correlation_3d(
    fixed: np.ndarray,
    moving: np.ndarray,
    upsample_factor: int = 10,
) -> np.ndarray:
    """
    GPU-accelerated 3D phase cross-correlation.

    Returns sub-voxel shift [dz, dy, dx] to apply to the moving image
    to align it with fixed. Uses CuPy FFT if available, else CPU.

    upsample_factor : subpixel precision (10 -> 0.1 voxel accuracy)
    """
    # Pad to same shape if needed
    if fixed.shape != moving.shape:
        from ibex_aligner.utils.preprocessing import pad_to_same_shape
        fixed, moving = pad_to_same_shape(fixed, moving)

    if HAS_CUPY:
        try:
            shift = _phase_corr_gpu(fixed, moving, upsample_factor)
        except Exception as e:
            logger.warning(f"CuPy phase correlation failed ({e}), using CPU.")
            shift = _phase_corr_cpu(fixed, moving, upsample_factor)
    else:
        shift = _phase_corr_cpu(fixed, moving, upsample_factor)

    logger.info(f"Phase correlation shift [Z,Y,X] = {shift}")
    return shift


def _phase_corr_gpu(
    fixed: np.ndarray, moving: np.ndarray, upsample: int
) -> np.ndarray:
    """CuPy FFT-based 3D phase correlation with subpixel upsampling."""
    f_gpu = cp.asarray(fixed.astype(np.float32))
    m_gpu = cp.asarray(moving.astype(np.float32))

    F = gpu_fft.fftn(f_gpu)
    M = gpu_fft.fftn(m_gpu)
    cross_power = F * cp.conj(M)
    eps = cp.max(cp.abs(cross_power)) * 1e-15
    cross_power /= (cp.abs(cross_power) + eps)
    corr = cp.real(gpu_fft.ifftn(cross_power))

    if upsample <= 1:
        peak = cp.unravel_index(cp.argmax(corr), corr.shape)
        shift_raw = cp.array(peak, dtype=cp.float64)
    else:
        shift_raw = _upsampled_dft_shift_gpu(F, M, corr, upsample)

    shift = cp.asnumpy(shift_raw).astype(float)
    # Convert from wrap-around index to signed shift
    shape = np.array(fixed.shape)
    for i, (s, n) in enumerate(zip(shift, shape)):
        if s > n // 2:
            shift[i] = s - n
    # F * conj(M) peaks at -d; negate to get displacement of moving vs fixed
    return -shift


def _upsampled_dft_shift_gpu(F, M, corr, upsample_factor):
    """
    Subpixel refinement using upsampled DFT (Guizar-Sicairos method).

    Uses explicit meshgrid-style coordinate generation to handle patches
    with different Z/Y/X extents (fixes broadcast_to failure).
    """
    # Find rough peak first
    peak_rough = cp.array(
        cp.unravel_index(cp.argmax(corr), corr.shape), dtype=cp.float64
    )
    shape = cp.array(corr.shape)
    # Correct for wrap-around
    for i in range(len(peak_rough)):
        if peak_rough[i] > shape[i] // 2:
            peak_rough[i] -= shape[i]

    # Refine with upsampled correlation around the rough peak
    from cupyx.scipy.ndimage import zoom as gpu_zoom

    s = corr.shape
    # Crop window around peak and upsample
    p = [int(cp.asnumpy(peak_rough[i])) % s[i] for i in range(3)]
    half = 2
    slices = tuple(
        slice(max(0, p[i] - half), min(s[i], p[i] + half + 1)) for i in range(3)
    )
    patch = corr[slices]
    if patch.size == 0:
        return peak_rough

    # Use per-axis zoom factors to handle non-cubic patches
    zoom_factors = [upsample_factor] * 3
    zoomed = gpu_zoom(patch, zoom_factors, order=3)
    peak_z = cp.array(
        cp.unravel_index(cp.argmax(zoomed), zoomed.shape), dtype=cp.float64
    )
    # Map peak back to original coordinate space
    patch_center = cp.array(
        [zoomed.shape[i] / 2.0 for i in range(3)], dtype=cp.float64
    )
    refined = peak_rough + (peak_z - patch_center) / upsample_factor
    return refined


def _phase_corr_cpu(
    fixed: np.ndarray, moving: np.ndarray, upsample: int
) -> np.ndarray:
    """CPU fallback using scipy FFT."""
    try:
        from skimage.registration import phase_cross_correlation
        shift, _, _ = phase_cross_correlation(
            fixed, moving, upsample_factor=upsample
        )
        # skimage returns the correction shift (negate to get displacement)
        return -shift
    except ImportError:
        # Manual implementation
        import scipy.fft as cpu_fft
        F = cpu_fft.fftn(fixed.astype(np.float32))
        M = cpu_fft.fftn(moving.astype(np.float32))
        cross_power = F * np.conj(M)
        cross_power /= (np.abs(cross_power) + 1e-15)
        corr = np.real(cpu_fft.ifftn(cross_power))
        peak = np.unravel_index(np.argmax(corr), corr.shape)
        shift = np.array(peak, dtype=float)
        for i, (s, n) in enumerate(zip(shift, fixed.shape)):
            if s > n // 2:
                shift[i] = s - n
        # F * conj(M) peaks at -d; negate to get displacement
        return -shift


# -- CPD Point-Cloud Registration ----------------------------------------------

def extract_centroids(
    volume: np.ndarray,
    voxel_size_zyx: tuple,
    min_distance: float = 5.0,
    max_points: int = 5000,
) -> np.ndarray:
    """
    Extract nucleus centroids as 3D point cloud from a nuclear channel volume.

    Uses local maxima detection (fast, no full segmentation needed at this stage).
    Returns (N, 3) array of [z, y, x] centroid positions in physical units (um).
    """
    from scipy.ndimage import gaussian_filter, maximum_filter
    from ibex_aligner.utils.preprocessing import percentile_normalize

    logger.info("Extracting nucleus centroids for CPD registration...")
    vol_norm = percentile_normalize(volume)

    # Smooth to reduce noise
    vz, vy, vx = voxel_size_zyx
    sigma_phys = 2.0  # um smoothing
    sigma_vox = (sigma_phys / vz, sigma_phys / vy, sigma_phys / vx)
    smoothed = gaussian_filter(vol_norm, sigma=sigma_vox)

    # Local maxima
    min_dist_vox = int(min_distance / min(vz, vy, vx))
    local_max_filter = maximum_filter(smoothed, size=min_dist_vox)
    local_maxima = (smoothed == local_max_filter) & (
        smoothed > smoothed.mean() + smoothed.std()
    )

    coords = np.column_stack(np.where(local_maxima)).astype(float)
    if len(coords) == 0:
        logger.warning("No centroids found -- check nuclear channel and threshold.")
        return coords

    # Convert to um
    coords *= np.array([vz, vy, vx])

    # Subsample if too many points (CPD scales O(N^2))
    if len(coords) > max_points:
        idx = np.random.choice(len(coords), max_points, replace=False)
        coords = coords[idx]

    logger.info(f"Found {len(coords)} nucleus centroids.")
    return coords


def cpd_rigid_registration(
    fixed_pts: np.ndarray,
    moving_pts: np.ndarray,
    initial_translation: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, np.ndarray, float]:
    """
    Coherent Point Drift -- rigid registration on 3D centroid point clouds.

    Parameters
    ----------
    fixed_pts : (N, 3) array of fixed centroids in um
    moving_pts : (M, 3) array of moving centroids in um
    initial_translation : (3,) pre-shift from phase correlation (applied before CPD)

    Returns
    -------
    translation : (3,) in um
    rotation : (3, 3) rotation matrix
    scale : float
    """
    if not HAS_PYCPD:
        raise ImportError(
            "pycpd is required for CPD registration. Install with: pip install pycpd"
        )

    moving_init = moving_pts.copy()
    if initial_translation is not None:
        moving_init += initial_translation

    logger.info(
        f"CPD rigid registration: {len(fixed_pts)} fixed, "
        f"{len(moving_init)} moving points"
    )

    reg = RigidRegistration(X=fixed_pts, Y=moving_init)
    reg.register()

    R = reg.R        # (3,3) rotation
    t = reg.t        # (3,) translation
    s = reg.s        # scale

    # Total translation = CPD t + initial translation
    total_t = t
    if initial_translation is not None:
        total_t = t + initial_translation

    logger.info(
        f"CPD result: translation={total_t.round(2)} um, "
        f"scale={s:.4f}, rotation_det={np.linalg.det(R):.4f}"
    )
    return total_t, R, s


# -- Main coarse registration function ----------------------------------------

def coarse_register(
    fixed_vol: np.ndarray,
    moving_vol: np.ndarray,
    voxel_size_zyx: tuple,
    pyramid_level: int,
    use_cpd: bool = True,
    upsample_factor: int = 10,
) -> RigidTransform:
    """
    Full coarse registration pipeline:
      1. Phase correlation -> translation estimate
      2. (Optional) CPD on centroids -> rotation + refined translation

    Parameters
    ----------
    fixed_vol, moving_vol : (Z, Y, X) nuclear channel volumes (same pyramid level)
    voxel_size_zyx : voxel size at this pyramid level
    pyramid_level : which pyramid level was used (for bookkeeping)
    use_cpd : whether to run CPD on top of phase correlation
    upsample_factor : subpixel precision for phase correlation

    Returns
    -------
    RigidTransform
    """
    from ibex_aligner.utils.preprocessing import percentile_normalize, gaussian_smooth

    # Normalize
    fixed_n = percentile_normalize(gaussian_smooth(fixed_vol, sigma=1.0))
    moving_n = percentile_normalize(gaussian_smooth(moving_vol, sigma=1.0))

    # Stage 1a: Phase correlation (translation)
    logger.info("--- Phase correlation ---")
    shift_vox = phase_correlation_3d(
        fixed_n, moving_n, upsample_factor=upsample_factor
    )
    shift_um = shift_vox * np.array(voxel_size_zyx)
    logger.info(f"Phase corr: shift = {shift_um.round(2)} um")

    rotation = np.eye(3)
    scale = 1.0

    # Stage 1b: CPD (rotation)
    if use_cpd and HAS_PYCPD:
        try:
            logger.info("--- CPD centroid registration ---")
            fixed_pts = extract_centroids(fixed_n, voxel_size_zyx)
            moving_pts = extract_centroids(moving_n, voxel_size_zyx)

            if len(fixed_pts) > 10 and len(moving_pts) > 10:
                t_um, rotation, scale = cpd_rigid_registration(
                    fixed_pts, moving_pts, initial_translation=shift_um
                )
                # Convert final translation back to voxels
                shift_vox = t_um / np.array(voxel_size_zyx)
            else:
                logger.warning(
                    "Not enough centroids for CPD, using phase corr only."
                )
        except Exception as e:
            logger.warning(f"CPD failed ({e}), using phase correlation only.")

    return RigidTransform(
        translation=shift_vox,
        rotation=rotation,
        scale=scale,
        level_used=pyramid_level,
        voxel_size_at_level=voxel_size_zyx,
    )
