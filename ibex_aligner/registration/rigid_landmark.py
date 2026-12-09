from __future__ import annotations

"""
Rigid-Body Registration via Bright Nucleus Landmarks
=====================================================

Computes a single 3D rigid transform (rotation + translation) per tile
pair using the brightest nuclei as fiducial landmarks. Unlike per-slice
2D phase correlation, this moves the entire volume as one unit --
no per-slice independence, no Z-shearing of 3D structures.

Algorithm:
  1. Extract bright nucleus centroids from fixed and moving volumes
  2. Match centroids via mutual nearest-neighbor (KDTree)
  3. RANSAC + SVD (Kabsch) to robustly compute R, t
  4. Apply rigid transform uniformly via scipy.ndimage.affine_transform

When to use:
  - Nuclear stain (DAPI/Hoechst) is bright and sparse
  - Volumes are roughly pre-aligned (small rotation expected)
  - Per-slice methods cause Z-shearing of 3D structures
"""

import numpy as np
import logging
from dataclasses import dataclass
from typing import Optional

from scipy.ndimage import affine_transform
from scipy.spatial import cKDTree

from ibex_aligner.registration.per_slice import (
    PerSliceResult,
    apply_per_slice_to_channel,
    _fast_pearson,
)
from ibex_aligner.utils.preprocessing import (
    percentile_normalize,
    gaussian_smooth as gaussian_filter,  # routes through CuPy when available
    tissue_surface_map as _tissue_surface_map,
)

logger = logging.getLogger(__name__)

# -- GPU availability ---------------------------------------------------------
from ibex_aligner.utils.preprocessing import HAS_CUPY as _HAS_CUPY
if _HAS_CUPY:
    import cupy as cp
    import cupyx.scipy.ndimage as _gpu_ndi


@dataclass
class RigidResult:
    """Result of landmark-based rigid registration."""

    translation: np.ndarray  # (3,) [dz, dy, dx] in voxels
    rotation: np.ndarray  # (3,3) rotation matrix (in physical/um space)
    voxel_size_zyx: tuple  # (vz, vy, vx) in um, at registration level
    pearson_before: float
    pearson_after: float
    n_landmarks_fixed: int
    n_landmarks_moving: int
    n_matched: int
    n_inliers: int


@dataclass
class CombinedResult:
    """Result of rigid + any refinement method."""

    rigid: RigidResult
    refinement: object          # PerSliceResult | OpticalFlowResult | BlockMatchResult | PerSliceAffineResult
    pearson_before: float       # before any registration
    pearson_after_rigid: float  # after rigid only
    pearson_after: float        # after rigid + refinement
    refinement_applied: bool = True  # False when refinement degraded Pearson


# -- Centroid extraction -------------------------------------------------------


def extract_bright_centroids(
    volume: np.ndarray,
    voxel_size_zyx: tuple,
    percentile: float = 95.0,
    min_distance_um: float = 5.0,
    max_points: int = 2000,
    surface_depth_um: float = 0.0,
    surface_bin: int = 8,
    surface_median: int = 9,
    surface_threshold: float = 0.2,
    surface_z: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Extract centroids of the brightest nuclei.

    Parameters
    ----------
    volume : (Z, Y, X) ndarray
        Nuclear channel volume.
    voxel_size_zyx : (vz, vy, vx) in um
    percentile : float
        Only keep peaks above this percentile of the smoothed volume.
    min_distance_um : float
        Minimum spacing between centroids in um.
    max_points : int
        Maximum number of centroids to return.
    surface_depth_um : float
        Maximum depth below the tissue surface for landmark extraction.
        0 = no filtering (use all centroids). E.g. 25.0 = keep only
        landmarks within 25 um of the local tissue surface.
    surface_bin : int
        XY bin factor for tissue surface detection.
    surface_median : int
        Median filter kernel for tissue surface detection.
    surface_threshold : float
        Fraction between background and tissue peak that defines the
        surface contact point (0 = very sensitive, 1 = only dense tissue).
    surface_z : (Y, X) ndarray, optional
        Pre-computed tissue surface map. If provided, skip recomputing.

    Returns
    -------
    centroids : (N, 3) array of [z, y, x] in physical units (um)
    """
    from skimage.feature import peak_local_max

    # Float32 normalization (avoids float64 promotion)
    vol_norm = percentile_normalize(volume)

    vz, vy, vx = voxel_size_zyx
    sigma_phys = 2.0  # um
    sigma_vox = (sigma_phys / vz, sigma_phys / vy, sigma_phys / vx)
    smoothed = gaussian_filter(vol_norm, sigma=sigma_vox)

    # Brightness threshold
    threshold = np.percentile(smoothed, percentile)

    # peak_local_max is optimized for sparse peak finding --
    # avoids full-volume maximum_filter allocation
    min_dist_vox = max(3, int(min_distance_um / min(vz, vy, vx)))
    coords_vox = peak_local_max(
        smoothed, min_distance=min_dist_vox,
        threshold_abs=threshold, num_peaks=max_points * 4,
    ).astype(np.float64)

    if len(coords_vox) == 0:
        logger.warning("No bright centroids found -- check nuclear channel.")
        return coords_vox

    # Filter by tissue surface depth
    n_before = len(coords_vox)
    if surface_depth_um > 0:
        if surface_z is None:
            surface_z = _tissue_surface_map(
                volume, voxel_size_zyx=voxel_size_zyx,
                bin_factor=surface_bin, median_size=surface_median,
                threshold_fraction=surface_threshold,
            )
        max_depth_vox = surface_depth_um / vz

        z_idx = coords_vox[:, 0].astype(np.intp)
        y_idx = coords_vox[:, 1].astype(np.intp)
        x_idx = coords_vox[:, 2].astype(np.intp)
        local_surface = surface_z[y_idx, x_idx]

        # Surface is at high Z; depth goes toward Z=0 (into tissue)
        # Keep centroids from surface_z down to surface_z - max_depth
        depth_vox = local_surface - z_idx
        keep = (depth_vox >= 0) & (depth_vox <= max_depth_vox)
        coords_vox = coords_vox[keep]

        logger.info(
            f"  Surface filter: {len(coords_vox)}/{n_before} centroids "
            f"within {surface_depth_um:.0f} um of tissue surface "
            f"({max_depth_vox:.1f} slices)"
        )

    # Convert to physical units
    coords_um = coords_vox * np.array([vz, vy, vx])

    # Sort by brightness (descending) and keep top max_points
    if len(coords_um) > max_points:
        z_i = coords_vox[:, 0].astype(np.intp)
        y_i = coords_vox[:, 1].astype(np.intp)
        x_i = coords_vox[:, 2].astype(np.intp)
        intensities = smoothed[z_i, y_i, x_i]
        order = np.argsort(intensities)[::-1][:max_points]
        coords_um = coords_um[order]

    logger.info(
        f"  Bright centroids: {len(coords_um)} "
        f"(percentile={percentile}, threshold={threshold:.3f})"
    )
    return coords_um


# -- Centroid matching ---------------------------------------------------------


def match_centroids(
    fixed_pts: np.ndarray,
    moving_pts: np.ndarray,
    max_distance_um: float = 15.0,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Match centroids via mutual nearest neighbor with distance threshold.

    Parameters
    ----------
    fixed_pts : (N, 3) array in um
    moving_pts : (M, 3) array in um
    max_distance_um : float
        Maximum distance for a valid match.

    Returns
    -------
    matched_fixed : (K, 3) array of matched fixed points
    matched_moving : (K, 3) array of matched moving points
    """
    if len(fixed_pts) == 0 or len(moving_pts) == 0:
        return np.empty((0, 3)), np.empty((0, 3))

    tree_f = cKDTree(fixed_pts)
    tree_m = cKDTree(moving_pts)

    # Forward: for each fixed point, find nearest moving
    dist_fm, idx_fm = tree_m.query(fixed_pts, k=1)
    # Reverse: for each moving point, find nearest fixed
    dist_mf, idx_mf = tree_f.query(moving_pts, k=1)

    # Keep mutual matches within distance threshold
    matched_f = []
    matched_m = []
    for i_f in range(len(fixed_pts)):
        i_m = idx_fm[i_f]
        if dist_fm[i_f] > max_distance_um:
            continue
        # Check mutual: moving point i_m maps back to i_f
        if idx_mf[i_m] == i_f and dist_mf[i_m] <= max_distance_um:
            matched_f.append(fixed_pts[i_f])
            matched_m.append(moving_pts[i_m])

    if not matched_f:
        return np.empty((0, 3)), np.empty((0, 3))

    return np.array(matched_f), np.array(matched_m)


# -- SVD rigid fit (Kabsch algorithm) -----------------------------------------


def rigid_from_points(
    fixed_pts: np.ndarray,
    moving_pts: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute rigid transform (R, t) from matched point pairs using SVD.

    Kabsch algorithm: finds R, t that minimize
        sum || fixed_i - (R @ moving_i + t) ||^2

    Parameters
    ----------
    fixed_pts : (K, 3) matched fixed points
    moving_pts : (K, 3) matched moving points

    Returns
    -------
    R : (3, 3) rotation matrix
    t : (3,) translation vector

    All in the same units as input (um).
    """
    centroid_f = fixed_pts.mean(axis=0)
    centroid_m = moving_pts.mean(axis=0)

    centered_f = fixed_pts - centroid_f
    centered_m = moving_pts - centroid_m

    H = centered_m.T @ centered_f
    U, S, Vt = np.linalg.svd(H)

    # Reflection correction
    d = np.linalg.det(Vt.T @ U.T)
    sign_matrix = np.diag([1.0, 1.0, np.sign(d)])

    R = Vt.T @ sign_matrix @ U.T
    t = centroid_f - R @ centroid_m

    return R, t


# -- RANSAC wrapper ------------------------------------------------------------


def ransac_rigid(
    fixed_pts: np.ndarray,
    moving_pts: np.ndarray,
    n_iterations: int = 200,
    inlier_threshold_um: float = 3.0,
    min_inliers: int = 10,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    RANSAC wrapper around rigid_from_points.

    Parameters
    ----------
    fixed_pts : (K, 3) matched fixed points
    moving_pts : (K, 3) matched moving points
    n_iterations : int
        Number of RANSAC iterations.
    inlier_threshold_um : float
        Distance threshold for inlier classification.
    min_inliers : int
        Minimum number of inliers for a valid model.

    Returns
    -------
    R : (3, 3) best rotation matrix
    t : (3,) best translation
    inlier_mask : (K,) boolean mask of inlier correspondences
    """
    n_pts = len(fixed_pts)
    if n_pts < 4:
        logger.warning(
            f"Only {n_pts} matched points, need >= 4 for RANSAC. "
            "Fitting on all points."
        )
        R, t = rigid_from_points(fixed_pts, moving_pts)
        return R, t, np.ones(n_pts, dtype=bool)

    best_n_inliers = 0
    best_R = np.eye(3)
    best_t = np.zeros(3)
    best_mask = np.zeros(n_pts, dtype=bool)

    rng = np.random.default_rng(42)

    for _ in range(n_iterations):
        # Sample 4 random correspondences
        idx = rng.choice(n_pts, size=4, replace=False)
        R_cand, t_cand = rigid_from_points(fixed_pts[idx], moving_pts[idx])

        # Compute residuals for all points
        transformed = (R_cand @ moving_pts.T).T + t_cand
        residuals = np.linalg.norm(transformed - fixed_pts, axis=1)
        inlier_mask = residuals < inlier_threshold_um

        n_inliers = inlier_mask.sum()
        if n_inliers > best_n_inliers:
            best_n_inliers = n_inliers
            best_R = R_cand
            best_t = t_cand
            best_mask = inlier_mask

    # Refit on all inliers
    if best_n_inliers >= min_inliers:
        best_R, best_t = rigid_from_points(
            fixed_pts[best_mask], moving_pts[best_mask]
        )
        # Recompute inlier mask after refit
        transformed = (best_R @ moving_pts.T).T + best_t
        residuals = np.linalg.norm(transformed - fixed_pts, axis=1)
        best_mask = residuals < inlier_threshold_um
        logger.info(
            f"  RANSAC: {best_mask.sum()} inliers / {n_pts} matches "
            f"(threshold={inlier_threshold_um} um)"
        )
    else:
        logger.warning(
            f"  RANSAC: only {best_n_inliers} inliers (need {min_inliers}). "
            "Result may be unreliable."
        )

    return best_R, best_t, best_mask


# -- Volume transform ----------------------------------------------------------


def apply_rigid_to_volume(
    volume: np.ndarray,
    rotation: np.ndarray,
    translation_voxels: np.ndarray,
    voxel_size_zyx: tuple,
) -> np.ndarray:
    """
    Apply rigid transform to entire volume via scipy.ndimage.affine_transform.

    The Kabsch algorithm yields a global forward transform in physical units:
        p_fixed = R @ p_moving + t

    Converting to voxel coordinates with D = diag(vz, vy, vx):
        v_fixed = D^{-1} R D v_moving + D^{-1} t  =  R_vox v_moving + t_vox

    scipy.ndimage.affine_transform maps output -> input (inverse):
        matrix = R_vox^{-1} = D^{-1} R^T D
        offset = -matrix @ t_vox

    Parameters
    ----------
    volume : (Z, Y, X) array to transform
    rotation : (3, 3) rotation matrix (in physical/um space)
    translation_voxels : (3,) [dz, dy, dx] translation in voxels
    voxel_size_zyx : (vz, vy, vx) voxel sizes in um

    Returns
    -------
    transformed : (Z, Y, X) float32 array
    """
    voxel = np.array(voxel_size_zyx, dtype=np.float64)
    D = np.diag(voxel)
    D_inv = np.diag(1.0 / voxel)

    # Inverse voxel-space rotation: D^{-1} R^T D
    A = D_inv @ rotation.T @ D
    # Inverse offset
    b = -A @ np.asarray(translation_voxels, dtype=np.float64)

    if _HAS_CUPY:
        try:
            vol_gpu = cp.asarray(volume, dtype=cp.float32)
            A_gpu = cp.asarray(A, dtype=cp.float64)
            b_gpu = cp.asarray(b, dtype=cp.float64)
            result = _gpu_ndi.affine_transform(
                vol_gpu, matrix=A_gpu, offset=b_gpu,
                order=1, mode='constant', cval=0.0,
                output=cp.float32,
            )
            return cp.asnumpy(result)
        except Exception as e:
            logger.warning(
                f"GPU affine_transform failed ({e}), using CPU."
            )

    return affine_transform(
        volume.astype(np.float32),
        matrix=A,
        offset=b,
        order=1,
        mode="constant",
        cval=0.0,
        output=np.float32,
    )


# -- Main entry point ----------------------------------------------------------


def rigid_landmark_register(
    fixed: np.ndarray,
    moving: np.ndarray,
    voxel_size_zyx: tuple,
    brightness_percentile: float = 95.0,
    match_distance_um: float = 15.0,
    ransac_iterations: int = 200,
    inlier_threshold_um: float = 3.0,
    surface_depth_um: float = 0.0,
    surface_bin: int = 8,
    surface_median: int = 9,
    surface_threshold: float = 0.2,
    on_progress: Optional[callable] = None,
    surface_fixed: Optional[np.ndarray] = None,
    surface_moving: Optional[np.ndarray] = None,
    precomputed_surface_fixed: Optional[np.ndarray] = None,
    precomputed_surface_moving: Optional[np.ndarray] = None,
) -> tuple[RigidResult, np.ndarray]:
    """
    Landmark-based rigid registration using bright nuclei.

    Parameters
    ----------
    fixed, moving : (Z, Y, X) nuclear channel volumes
    voxel_size_zyx : (vz, vy, vx) in um
    brightness_percentile : float
        Percentile threshold for nucleus detection (higher = fewer, brighter).
    match_distance_um : float
        Maximum distance for centroid matching.
    ransac_iterations : int
        Number of RANSAC iterations.
    inlier_threshold_um : float
        RANSAC inlier distance threshold in um.
    surface_depth_um : float
        Maximum depth below tissue surface for landmarks (0 = no filter).
    surface_bin : int
        XY bin factor for surface detection.
    surface_median : int
        Median filter kernel for surface detection.
    surface_threshold : float
        Fraction between background and tissue peak for surface contact.
    on_progress : callable, optional
        Callback f(step, total, message).
    surface_fixed : (Z, Y, X) ndarray, optional
        Volume to use for surface detection on the fixed side. When CLAHE
        is applied before registration, pass the original (pre-CLAHE) volume
        here so the surface map is computed from unmodified intensities.
        Defaults to ``fixed`` if not provided.
    surface_moving : (Z, Y, X) ndarray, optional
        Same as ``surface_fixed`` but for the moving side.
    precomputed_surface_fixed : (Y, X) int32 ndarray, optional
        Pre-computed tissue surface map for the fixed volume. When provided,
        skips recomputing the surface (e.g. from prepare_for_registration).
    precomputed_surface_moving : (Y, X) int32 ndarray, optional
        Pre-computed tissue surface map for the moving volume.

    Returns
    -------
    result : RigidResult
    registered : (Z, Y, X) float32 transformed moving volume
    """
    logger.info("--- Rigid Landmark Registration ---")
    voxel = np.array(voxel_size_zyx)

    # Pearson before (float32 -- no 2x memory from float64 promotion)
    pearson_before = _fast_pearson(fixed, moving)
    logger.info(f"  Baseline Pearson: {pearson_before:.6f}")

    # Step 1: extract centroids (share surface map between fixed/moving)
    # Surface detection uses original intensities (pre-CLAHE) when provided,
    # because CLAHE flattens contrast and corrupts the background/tissue threshold.
    surf_vol_fixed = surface_fixed if surface_fixed is not None else fixed
    surf_vol_moving = surface_moving if surface_moving is not None else moving

    surface_cache = {}
    if surface_depth_um > 0:
        if precomputed_surface_fixed is not None:
            surface_cache["fixed"] = precomputed_surface_fixed
            logger.info("  Using pre-computed surface map for fixed")
        else:
            surface_cache["fixed"] = _tissue_surface_map(
                surf_vol_fixed, voxel_size_zyx=voxel_size_zyx,
                bin_factor=surface_bin, median_size=surface_median,
                threshold_fraction=surface_threshold,
            )
        if precomputed_surface_moving is not None:
            surface_cache["moving"] = precomputed_surface_moving
            logger.info("  Using pre-computed surface map for moving")
        else:
            surface_cache["moving"] = _tissue_surface_map(
                surf_vol_moving, voxel_size_zyx=voxel_size_zyx,
                bin_factor=surface_bin, median_size=surface_median,
                threshold_fraction=surface_threshold,
            )

    if on_progress:
        on_progress(1, 5, "Extracting fixed centroids")
    logger.info("  Extracting fixed centroids...")
    pts_fixed = extract_bright_centroids(
        fixed, voxel_size_zyx, percentile=brightness_percentile,
        surface_depth_um=surface_depth_um,
        surface_bin=surface_bin, surface_median=surface_median,
        surface_threshold=surface_threshold,
        surface_z=surface_cache.get("fixed"),
    )

    if on_progress:
        on_progress(2, 5, "Extracting moving centroids")
    logger.info("  Extracting moving centroids...")
    pts_moving = extract_bright_centroids(
        moving, voxel_size_zyx, percentile=brightness_percentile,
        surface_depth_um=surface_depth_um,
        surface_bin=surface_bin, surface_median=surface_median,
        surface_threshold=surface_threshold,
        surface_z=surface_cache.get("moving"),
    )

    n_fixed = len(pts_fixed)
    n_moving = len(pts_moving)

    if n_fixed < 4 or n_moving < 4:
        logger.warning(
            f"Too few centroids (fixed={n_fixed}, moving={n_moving}). "
            "Returning identity transform."
        )
        return _identity_result(
            fixed, moving, pearson_before, n_fixed, n_moving, voxel_size_zyx
        )

    # Step 2: match centroids
    if on_progress:
        on_progress(3, 5, "Matching centroids")
    logger.info("  Matching centroids...")
    matched_f, matched_m = match_centroids(
        pts_fixed, pts_moving, max_distance_um=match_distance_um,
    )
    n_matched = len(matched_f)
    logger.info(f"  Mutual matches: {n_matched}")

    if n_matched < 4:
        logger.warning(
            f"Too few matches ({n_matched}). Returning identity transform."
        )
        return _identity_result(
            fixed, moving, pearson_before, n_fixed, n_moving, voxel_size_zyx
        )

    # Step 3: RANSAC rigid fit
    if on_progress:
        on_progress(4, 5, "RANSAC rigid fit")
    logger.info("  Running RANSAC...")
    R, t_um, inlier_mask = ransac_rigid(
        matched_f, matched_m,
        n_iterations=ransac_iterations,
        inlier_threshold_um=inlier_threshold_um,
    )
    n_inliers = int(inlier_mask.sum())

    # -- Sanity check: detect unreliable rigid fits ---
    # For IBEX rounds on the same slide, large rotations are physically
    # implausible. Low inlier rates mean the majority of matches are
    # wrong, so the fit is driven by noise.
    inlier_rate = n_inliers / n_matched if n_matched > 0 else 0
    angles = _rotation_to_euler_deg(R)
    max_rotation_deg = float(np.max(np.abs(angles)))
    MIN_INLIER_RATE = 0.35
    MAX_ROTATION_DEG = 2.0

    if inlier_rate < MIN_INLIER_RATE or max_rotation_deg > MAX_ROTATION_DEG:
        reason = []
        if inlier_rate < MIN_INLIER_RATE:
            reason.append(
                f"inlier rate {inlier_rate:.0%} < {MIN_INLIER_RATE:.0%}"
            )
        if max_rotation_deg > MAX_ROTATION_DEG:
            reason.append(
                f"rotation {max_rotation_deg:.1f} deg > {MAX_ROTATION_DEG:.1f} deg"
            )
        logger.warning(
            f"  Rigid fit unreliable ({', '.join(reason)}). "
            "Falling back to translation-only from inlier median."
        )
        # Use median displacement of inliers as a robust translation
        inlier_f = matched_f[inlier_mask]
        inlier_m = matched_m[inlier_mask]
        t_um = np.median(inlier_f - inlier_m, axis=0)
        R = np.eye(3)
        angles = np.zeros(3)

    # Convert translation from um to voxels
    t_voxels = t_um / voxel

    # Log transform details
    logger.info(
        f"  Rotation (deg): "
        f"rx={angles[0]:+.3f}, ry={angles[1]:+.3f}, rz={angles[2]:+.3f}"
    )
    logger.info(
        f"  Translation (um): "
        f"dz={t_um[0]:+.2f}, dy={t_um[1]:+.2f}, dx={t_um[2]:+.2f}"
    )
    logger.info(
        f"  Translation (vox): "
        f"dz={t_voxels[0]:+.2f}, dy={t_voxels[1]:+.2f}, dx={t_voxels[2]:+.2f}"
    )

    # Step 4: apply transform
    if on_progress:
        on_progress(5, 5, "Applying rigid transform")
    registered = apply_rigid_to_volume(
        moving, R, t_voxels, voxel_size_zyx,
    )

    pearson_after = _fast_pearson(fixed, registered)
    delta = pearson_after - pearson_before
    pct = delta / abs(pearson_before) * 100 if pearson_before != 0 else 0
    logger.info(
        f"  Pearson after: {pearson_after:.6f} "
        f"(delta: {delta:+.6f}, {pct:+.1f}%)"
    )

    result = RigidResult(
        translation=t_voxels,
        rotation=R,
        voxel_size_zyx=voxel_size_zyx,
        pearson_before=pearson_before,
        pearson_after=pearson_after,
        n_landmarks_fixed=n_fixed,
        n_landmarks_moving=n_moving,
        n_matched=n_matched,
        n_inliers=n_inliers,
    )
    return result, registered


# -- Apply to arbitrary channel ------------------------------------------------


def apply_rigid_to_channel(
    channel: np.ndarray,
    result: RigidResult,
    xy_scale: float = 1.0,
    z_scale: float = 1.0,
) -> np.ndarray:
    """
    Apply a precomputed rigid transform to any channel.

    Scales translation for different output levels. The rotation matrix R
    (in um space) is unchanged -- only the voxel sizes change at different
    pyramid levels, and the anisotropy correction handles it.

    Parameters
    ----------
    channel : (Z, Y, X) volume to transform
    result : RigidResult from rigid_landmark_register
    xy_scale : float
        Scale factor for XY (e.g. 4.0 to go from level 2 to level 0).
    z_scale : float
        Scale factor for Z dimension.

    Returns
    -------
    transformed : (Z, Y, X) float32 array
    """
    t_scaled = result.translation * np.array([z_scale, xy_scale, xy_scale])

    # At a different output level, voxel sizes shrink by the scale factor
    vz, vy, vx = result.voxel_size_zyx
    voxel_out = (vz / z_scale, vy / xy_scale, vx / xy_scale)

    return apply_rigid_to_volume(
        channel, result.rotation, t_scaled, voxel_out,
    )


def apply_combined_to_channel(
    channel: np.ndarray,
    result: CombinedResult,
    xy_scale: float = 1.0,
    z_scale: float = 1.0,
    refinement_apply_fn: Optional[callable] = None,
) -> np.ndarray:
    """
    Apply rigid + refinement to any channel.

    Chains the two transforms: rigid first, then refinement.
    If refinement degraded Pearson (``result.refinement_applied == False``),
    only the rigid transform is applied.

    Parameters
    ----------
    channel : (Z, Y, X) volume to transform
    result : CombinedResult from combined registration
    xy_scale : float
        Scale factor for XY (e.g. 4.0 to go from level 2 to level 0).
    z_scale : float
        Scale factor for Z dimension.
    refinement_apply_fn : callable, optional
        Function to apply the refinement result to a channel.
        Signature: ``f(channel, refinement_result, xy_scale, z_scale)``.
        Defaults to ``apply_per_slice_to_channel`` for backward compat.

    Returns
    -------
    transformed : (Z, Y, X) float32 array
    """
    if refinement_apply_fn is None:
        refinement_apply_fn = apply_per_slice_to_channel

    rigid_ch = apply_rigid_to_channel(channel, result.rigid, xy_scale, z_scale)

    if not result.refinement_applied:
        return rigid_ch

    return refinement_apply_fn(rigid_ch, result.refinement, xy_scale, z_scale)


# -- Helpers -------------------------------------------------------------------


def _identity_result(
    fixed: np.ndarray,
    moving: np.ndarray,
    pearson_before: float,
    n_fixed: int,
    n_moving: int,
    voxel_size_zyx: tuple,
) -> tuple[RigidResult, np.ndarray]:
    """Return identity transform when registration fails."""
    result = RigidResult(
        translation=np.zeros(3),
        rotation=np.eye(3),
        voxel_size_zyx=voxel_size_zyx,
        pearson_before=pearson_before,
        pearson_after=pearson_before,
        n_landmarks_fixed=n_fixed,
        n_landmarks_moving=n_moving,
        n_matched=0,
        n_inliers=0,
    )
    return result, moving.astype(np.float32)


def _rotation_to_euler_deg(R: np.ndarray) -> np.ndarray:
    """
    Extract Euler angles (rx, ry, rz) in degrees from a rotation matrix.

    Uses the ZYX (Tait-Bryan) convention.
    """
    sy = np.sqrt(R[0, 0] ** 2 + R[1, 0] ** 2)
    singular = sy < 1e-6

    if not singular:
        rx = np.arctan2(R[2, 1], R[2, 2])
        ry = np.arctan2(-R[2, 0], sy)
        rz = np.arctan2(R[1, 0], R[0, 0])
    else:
        rx = np.arctan2(-R[1, 2], R[1, 1])
        ry = np.arctan2(-R[2, 0], sy)
        rz = 0.0

    return np.degrees(np.array([rx, ry, rz]))


def rotation_angles_deg(result: RigidResult) -> np.ndarray:
    """
    Convenience: extract Euler angles from a RigidResult.

    Returns (3,) array [rx, ry, rz] in degrees.
    """
    return _rotation_to_euler_deg(result.rotation)
