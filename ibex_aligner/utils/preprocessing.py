from __future__ import annotations

"""
Preprocessing utilities for registration.

Handles:
- Intensity normalization (CLAHE, percentile, z-score)
- Gaussian smoothing for noise reduction
- GPU <-> CPU array conversion
- Isotropic resampling (important for anisotropic Z)
"""

import numpy as np
import logging
from typing import Optional

logger = logging.getLogger(__name__)

# -- Optional GPU imports ------------------------------------------------------
# CuPy may import successfully but fail at kernel compilation time due to
# CUDA header conflicts (e.g. bf16 overload mismatch when PyTorch is also
# loaded).  We use a lazy smoke test that runs on first GPU use, after all
# CUDA libraries have been imported.
try:
    import cupy as cp
    _CUPY_IMPORTED = True
except ImportError:
    _CUPY_IMPORTED = False

_cupy_validated: bool | None = None  # None = not yet tested


def _validate_cupy() -> bool:
    """Lazy one-shot smoke test for CuPy kernel compilation."""
    global _cupy_validated
    if _cupy_validated is not None:
        return _cupy_validated
    if not _CUPY_IMPORTED:
        _cupy_validated = False
        logger.info("[GPU] CuPy not installed -- all operations will use CPU.")
        return False
    try:
        import cupyx.scipy.ndimage as _ndi
        a = cp.ones((4, 4, 4), dtype=cp.float32)
        _ndi.gaussian_filter(a, sigma=1.0)
        _cupy_validated = True
        _dev = cp.cuda.Device()
        logger.info(
            "[GPU] CuPy validated -- GPU acceleration ACTIVE "
            "(device %d, %d MB free).",
            _dev.id,
            _dev.mem_info[0] // (1024 * 1024),
        )
    except Exception as _e:
        _cupy_validated = False
        logger.warning(
            "[GPU] CuPy kernel compilation failed (%s). "
            "Falling back to CPU for all operations.",
            type(_e).__name__,
        )
    return _cupy_validated


def reset_cupy_validation() -> bool:
    """Force re-validation of CuPy.  Call after changing CUDA env vars."""
    global _cupy_validated
    _cupy_validated = None
    return _validate_cupy()


class _HAS_CUPY_Descriptor:
    """Module-level attribute that lazily validates CuPy on first access."""

    def __repr__(self) -> str:
        return str(_validate_cupy())

    def __bool__(self) -> bool:
        return _validate_cupy()

    def __eq__(self, other: object) -> bool:
        return _validate_cupy() == other


HAS_CUPY = _HAS_CUPY_Descriptor()

try:
    import cucim.skimage as cuskimage
    HAS_CUCIM = True
except ImportError:
    HAS_CUCIM = False

from scipy import ndimage as cpu_ndimage
from scipy.ndimage import median_filter


# -- GPU/CPU array helpers -----------------------------------------------------

def to_gpu(arr: np.ndarray):
    """Move NumPy array to GPU if CuPy available, else return as-is."""
    if HAS_CUPY:
        return cp.asarray(arr)
    return arr


def to_cpu(arr) -> np.ndarray:
    """Move CuPy array to CPU, or return as-is if already NumPy."""
    if HAS_CUPY and isinstance(arr, cp.ndarray):
        return cp.asnumpy(arr)
    return np.asarray(arr)


# -- Normalization -------------------------------------------------------------

def percentile_normalize(
    volume: np.ndarray,
    low: float = 1.0,
    high: float = 99.5,
) -> np.ndarray:
    """
    Clip to [low, high] percentile and rescale to [0, 1].

    Uses GPU if CuPy available. Stays in float32 throughout.
    """
    if HAS_CUPY:
        try:
            vol_gpu = cp.asarray(volume, dtype=cp.float32)
            p_low = float(cp.percentile(vol_gpu, low))
            p_high = float(cp.percentile(vol_gpu, high))
            cp.clip(vol_gpu, p_low, p_high, out=vol_gpu)
            vol_gpu -= cp.float32(p_low)
            vol_gpu /= cp.float32(p_high - p_low + 1e-8)
            return cp.asnumpy(vol_gpu)
        except Exception as e:
            logger.warning(f"CuPy percentile_normalize failed ({e}), using CPU.")

    p_low, p_high = np.percentile(volume, [low, high])
    out = np.clip(volume, p_low, p_high).astype(np.float32)
    out -= np.float32(p_low)
    out /= np.float32(p_high - p_low + 1e-8)
    return out


def clahe_3d(volume: np.ndarray, clip_limit: float = 0.01) -> np.ndarray:
    """
    3D CLAHE via slice-by-slice 2D CLAHE for nuclear channel enhancement.

    Uses cucim on GPU if available, otherwise parallelized CPU via thread pool.
    """
    vol_norm = percentile_normalize(volume)

    # GPU path via cucim
    if HAS_CUCIM:
        try:
            import cucim.skimage.exposure as gpu_exposure
            vol_gpu = cp.asarray(vol_norm)
            out_gpu = cp.empty_like(vol_gpu)
            for z in range(vol_gpu.shape[0]):
                out_gpu[z] = gpu_exposure.equalize_adapthist(
                    vol_gpu[z], clip_limit=clip_limit,
                )
            return cp.asnumpy(out_gpu)
        except Exception as e:
            logger.warning(f"cucim CLAHE failed ({e}), using CPU thread pool.")

    # CPU thread-pool fallback
    from concurrent.futures import ThreadPoolExecutor

    try:
        from skimage.exposure import equalize_adapthist
    except ImportError:
        logger.warning("scikit-image not available, skipping CLAHE.")
        return vol_norm

    out = np.empty_like(vol_norm)

    def _do_slice(z):
        out[z] = equalize_adapthist(vol_norm[z], clip_limit=clip_limit)

    n_z = vol_norm.shape[0]
    with ThreadPoolExecutor(max_workers=min(8, n_z)) as pool:
        list(pool.map(_do_slice, range(n_z)))
    return out


def gaussian_smooth(volume: np.ndarray, sigma: float | tuple = 1.0) -> np.ndarray:
    """
    Gaussian smoothing -- uses GPU (CuPy) if available, CPU fallback otherwise.
    sigma can be a scalar or (sz, sy, sx) tuple for anisotropic data.
    """
    if HAS_CUPY:
        try:
            import cupyx.scipy.ndimage as gpu_ndimage
            vol_gpu = cp.asarray(volume)
            smoothed = gpu_ndimage.gaussian_filter(vol_gpu, sigma=sigma)
            return cp.asnumpy(smoothed)
        except Exception as e:
            logger.warning(f"CuPy gaussian_smooth failed ({e}), using CPU.")
    return cpu_ndimage.gaussian_filter(volume, sigma=sigma)


# -- Isotropic resampling -----------------------------------------------------

def resample_to_isotropic(
    volume: np.ndarray,
    voxel_size_zyx: tuple[float, float, float],
    target_voxel_size: Optional[float] = None,
) -> tuple[np.ndarray, tuple[float, float, float]]:
    """
    Resample a volume to isotropic voxel spacing.

    Parameters
    ----------
    volume : (Z, Y, X) ndarray
    voxel_size_zyx : (vz, vy, vx) in um
    target_voxel_size : target isotropic voxel size in um.
        If None, uses min(voxel_size_zyx).

    Returns
    -------
    resampled volume, new isotropic voxel size (repeated 3x)
    """
    vz, vy, vx = voxel_size_zyx
    target = target_voxel_size or min(vz, vy, vx)
    zoom_factors = (vz / target, vy / target, vx / target)

    logger.info(
        f"Resampling: voxel {voxel_size_zyx} -> {target:.3f} um isotropic | "
        f"zoom factors: {[f'{z:.2f}' for z in zoom_factors]}"
    )

    if HAS_CUPY:
        try:
            import cupyx.scipy.ndimage as gpu_ndimage
            resampled = cp.asnumpy(
                gpu_ndimage.zoom(cp.asarray(volume), zoom_factors, order=1)
            )
            return resampled, (target, target, target)
        except Exception as e:
            logger.warning(f"CuPy resample failed ({e}), using CPU.")
    resampled = cpu_ndimage.zoom(
        volume.astype(np.float32), zoom_factors,
        order=1, prefilter=False, output=np.float32,
    )

    return resampled, (target, target, target)


# -- Padding / cropping helpers ------------------------------------------------

def pad_to_same_shape(
    fixed: np.ndarray, moving: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """
    Zero-pad both volumes to the same shape (max in each dimension).
    Returns (padded_fixed, padded_moving).
    """
    target = np.maximum(np.array(fixed.shape), np.array(moving.shape))

    def _pad(vol):
        diff = target - np.array(vol.shape)
        pad_width = [(0, d) for d in diff]
        return np.pad(vol, pad_width, mode="constant", constant_values=0)

    return _pad(fixed), _pad(moving)


def extract_foreground_mask(
    volume: np.ndarray, threshold_percentile: float = 10.0
) -> np.ndarray:
    """
    Simple intensity-based foreground mask to focus registration on tissue regions.
    """
    threshold = np.percentile(volume, threshold_percentile)
    mask = volume > threshold
    # Morphological closing to fill gaps
    mask = cpu_ndimage.binary_closing(mask, iterations=2)
    return mask


# -- Tissue surface detection --------------------------------------------------


def tissue_surface_map(
    volume: np.ndarray,
    voxel_size_zyx: tuple = (1.2, 0.46, 0.46),
    bin_factor: int = 8,
    median_size: int = 9,
    threshold_fraction: float = 0.2,
) -> np.ndarray:
    """
    Compute the tissue surface Z index at each XY position.

    Z=0 is deep inside the tissue, Z=n_z-1 is above. For each (y,x)
    column, start from Z=n_z-1 (above tissue) and walk down like a
    raindrop until hitting signal. That first contact is the surface.

    Works on a binned XY grid for speed. The binned slices are
    median-filtered so individual nuclei merge into a continuous
    tissue field. The resulting surface map is upsampled back to
    full resolution via nearest-neighbor to preserve the topology.

    Parameters
    ----------
    volume : (Z, Y, X) ndarray
    voxel_size_zyx : tuple
        Kept for API compatibility.
    bin_factor : int
        XY bin factor. Each bin_factor x bin_factor block is averaged
        into one pixel before surface detection.
    median_size : int
        Median filter kernel on the binned slices.
    threshold_fraction : float
        Fraction between background and tissue peak that defines the
        surface contact point (0 = very sensitive, 1 = only dense tissue).

    Returns
    -------
    surface_z : (Y, X) int32 array of Z indices (tissue surface).
        Columns with no tissue are set to 0.
    """
    from concurrent.futures import ThreadPoolExecutor

    n_z, n_y, n_x = volume.shape

    # Bin in XY: reshape into blocks and average
    by = (n_y // bin_factor) * bin_factor
    bx = (n_x // bin_factor) * bin_factor
    cropped = volume[:, :by, :bx]
    binned = cropped.reshape(
        n_z, by // bin_factor, bin_factor, bx // bin_factor, bin_factor,
    ).mean(axis=(2, 4)).astype(np.float32)

    # Median-filter each binned Z slice
    smoothed = np.empty_like(binned)

    def _filter_slice(z):
        smoothed[z] = median_filter(binned[z], size=median_size)

    # Skip thread pool overhead for small binned volumes
    if binned.shape[1] * binned.shape[2] < 50_000:
        for z in range(n_z):
            _filter_slice(z)
    else:
        with ThreadPoolExecutor() as pool:
            list(pool.map(_filter_slice, range(n_z)))

    # Threshold: halfway between background and tissue signal.
    # Background = mean of top 10 slices (above tissue).
    # Tissue peak = max of mean-per-slice profile.
    bg_mean = smoothed[max(0, n_z - 10):].mean()
    tissue_peak = np.array([smoothed[z].mean() for z in range(n_z)]).max()
    noise_floor = bg_mean + threshold_fraction * (tissue_peak - bg_mean)

    # Raindrop: walk from Z=n_z-1 downward, find first signal
    above_noise = smoothed > noise_floor
    has_tissue = above_noise.any(axis=0)

    surface_z_binned = np.zeros(binned.shape[1:], dtype=np.int32)
    first_from_top = above_noise[::-1].argmax(axis=0)
    surface_z_binned[has_tissue] = n_z - 1 - first_from_top[has_tissue]

    # Upsample back to full resolution -- nearest-neighbor to
    # preserve the per-column Z variation (no smoothing)
    surface_z = np.repeat(
        np.repeat(surface_z_binned, bin_factor, axis=0),
        bin_factor, axis=1,
    )[:n_y, :n_x].copy()

    has_tissue_full = np.repeat(
        np.repeat(has_tissue, bin_factor, axis=0),
        bin_factor, axis=1,
    )[:n_y, :n_x]
    surface_z[~has_tissue_full] = 0

    np.clip(surface_z, 0, n_z - 1, out=surface_z)

    n_tissue = has_tissue_full.sum()
    if n_tissue > 0:
        logger.info(
            f"  Tissue surface: noise_floor={noise_floor:.1f}, "
            f"bin={bin_factor}x, "
            f"Z range [{surface_z[has_tissue_full].min()}, "
            f"{surface_z[has_tissue_full].max()}], "
            f"median Z={np.median(surface_z[has_tissue_full]):.0f}"
        )
    else:
        logger.warning(
            f"  Tissue surface: no tissue detected "
            f"(noise_floor={noise_floor:.1f}). "
            f"Surface filtering will have no effect."
        )

    return surface_z


# -- Surface-masked CLAHE preprocessing ----------------------------------------


def prepare_for_registration(
    volume: np.ndarray,
    voxel_size_zyx: tuple[float, float, float],
    clahe_clip: float = 0.01,
    surface_bin: int = 8,
    surface_median: int = 9,
    surface_threshold: float = 0.2,
    focus_depth_um: float = 25.0,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Prepare a nuclear channel volume for registration.

    Pipeline:
      1. Compute tissue surface map from original intensities
      2. Run CLAHE on the full volume
      3. Mask: zero everything above the surface (noise/air at high Z)
      4. Optionally taper deep tissue far below the surface

    Parameters
    ----------
    volume : (Z, Y, X)
        Raw nuclear channel.
    voxel_size_zyx : (vz, vy, vx) in um
    clahe_clip : float
        CLAHE clip limit.
    surface_bin : int
        XY bin factor for tissue surface detection.
    surface_median : int
        Median filter kernel for tissue surface detection.
    surface_threshold : float
        Fraction between background and tissue peak for surface contact.
    focus_depth_um : float
        Depth below surface (in um) to keep at full weight.
        Voxels deeper than this are tapered to zero via a cosine ramp.
        0 = no depth focus (keep everything below surface).

    Returns
    -------
    prepared : (Z, Y, X) float32
        CLAHE'd, surface-masked, depth-focused volume ready for registration.
    surface_z : (Y, X) int32
        Tissue surface map (Z index per XY column). Returned so callers
        can reuse it (e.g., for centroid filtering or visualization).
    """
    vz = voxel_size_zyx[0]
    nz = volume.shape[0]

    # 1. Surface detection on original (pre-CLAHE) intensities
    surface_z = tissue_surface_map(
        volume,
        voxel_size_zyx=voxel_size_zyx,
        bin_factor=surface_bin,
        median_size=surface_median,
        threshold_fraction=surface_threshold,
    )

    # 2. CLAHE on the full volume
    prepared = clahe_3d(volume, clip_limit=clahe_clip)

    # 3. Mask: zero everything above the tissue surface (noise/air at high Z)
    z_grid = np.arange(nz, dtype=np.int32)[:, None, None]  # (Z, 1, 1)
    above_surface = z_grid > surface_z[None, :, :]  # (Z, Y, X)
    n_masked = int(above_surface.sum())
    n_total = prepared.size
    prepared[above_surface] = 0.0

    logger.info(
        f"  Surface mask: zeroed {n_masked}/{n_total} voxels "
        f"({100.0 * n_masked / n_total:.1f}%)"
    )

    # 4. Depth focus: cosine taper for deep tissue far below the surface
    if focus_depth_um > 0:
        max_depth = focus_depth_um / vz
        # depth_vox > 0 means deeper into tissue (lower Z, away from surface)
        depth_vox = surface_z[None, :, :].astype(np.float32) - z_grid
        # Voxels within max_depth above surface: weight = 1.0
        # Voxels beyond max_depth: cosine taper over same width
        taper_zone = max_depth
        beyond = depth_vox - max_depth
        taper = np.where(
            beyond <= 0, 1.0,
            np.where(
                beyond >= taper_zone, 0.0,
                0.5 * (1.0 + np.cos(np.pi * beyond / taper_zone)),
            ),
        )
        prepared *= taper.astype(np.float32)

    # Diagnostic: check that high-Z slices are actually zeroed
    top_slice_max = float(prepared[-1].max())
    mid_z = nz // 2
    mid_slice_max = float(prepared[mid_z].max())
    logger.info(
        f"  Prepared: CLAHE (clip={clahe_clip:.3f}) -> surface mask"
        + (f" -> depth focus ({focus_depth_um:.0f} um)" if focus_depth_um > 0 else "")
        + f" | top-slice max={top_slice_max:.4f}, mid-slice max={mid_slice_max:.4f}"
    )

    return prepared, surface_z
