"""
Per-slice affine registration for IBEX multi-round alignment.

Between IBEX rounds, tissue can undergo slight rotation and anisotropic
scaling per Z-slice from the stripping/restaining process. This module
replaces the single translation from phase correlation with a full 2×3
affine per slice, fitted via RANSAC on matched feature keypoints.

Supports two feature backends:
    - ORB (OpenCV, fast, default)
    - Bright nuclear centroids (no OpenCV needed, good for DAPI)

The affine parameters are smoothed along Z for temporal coherence,
preventing discontinuous jumps between adjacent slices.

Author: Uderhardt Lab
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
from scipy.ndimage import gaussian_filter1d, affine_transform

logger = logging.getLogger(__name__)


@dataclass
class PerSliceAffineResult:
    """Result container for per-slice affine registration."""

    affine_matrices: np.ndarray  # (Z, 2, 3) affine per slice
    global_dz: float
    pearson_before: float
    pearson_after: float
    n_valid_slices: int
    n_total_matches: int
    n_total_inliers: int
    smoothing_sigma_z: float
    feature_method: str


# ---------------------------------------------------------------------------
# Feature detection: bright nuclear centroids
# ---------------------------------------------------------------------------
def _detect_centroids(
    image: np.ndarray,
    min_distance: int = 5,
    threshold_percentile: float = 90.0,
    max_features: int = 2000,
) -> np.ndarray:
    """
    Detect bright nuclei centroids using local maxima.

    Returns (N, 2) array of (y, x) coordinates.
    """
    from skimage.feature import peak_local_max

    threshold = np.percentile(image[image > 0], threshold_percentile) if image.max() > 0 else 0
    coords = peak_local_max(
        image,
        min_distance=min_distance,
        threshold_abs=threshold,
        num_peaks=max_features,
    )
    return coords  # (N, 2) as (row, col) = (y, x)


# ---------------------------------------------------------------------------
# Feature detection: ORB (OpenCV)
# ---------------------------------------------------------------------------
def _detect_orb(
    image: np.ndarray,
    n_features: int = 2000,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Detect ORB features. Returns (keypoints_yx, descriptors).
    """
    import cv2

    # Convert to uint8
    img = image.astype(np.float64)
    mn, mx = img.min(), img.max()
    if mx > mn:
        img = ((img - mn) / (mx - mn) * 255).astype(np.uint8)
    else:
        img = np.zeros_like(image, dtype=np.uint8)

    orb = cv2.ORB_create(nfeatures=n_features)
    kps, desc = orb.detectAndCompute(img, None)

    if kps is None or len(kps) == 0:
        return np.empty((0, 2)), None

    coords = np.array([[kp.pt[1], kp.pt[0]] for kp in kps])  # (y, x)
    return coords, desc


# ---------------------------------------------------------------------------
# Feature matching
# ---------------------------------------------------------------------------
def _match_centroids(
    coords_fixed: np.ndarray,
    coords_moving: np.ndarray,
    max_distance: float = 20.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Match centroids by nearest neighbor within max_distance.

    Returns matched (fixed_pts, moving_pts) arrays of shape (M, 2).
    """
    from scipy.spatial import cKDTree

    if len(coords_fixed) == 0 or len(coords_moving) == 0:
        return np.empty((0, 2)), np.empty((0, 2))

    tree = cKDTree(coords_moving)
    dists, idxs = tree.query(coords_fixed, k=1, distance_upper_bound=max_distance)

    valid = np.isfinite(dists)
    matched_fixed = coords_fixed[valid]
    matched_moving = coords_moving[idxs[valid]]

    return matched_fixed, matched_moving


def _match_orb_descriptors(
    coords_f: np.ndarray,
    desc_f: np.ndarray,
    coords_m: np.ndarray,
    desc_m: np.ndarray,
    ratio_threshold: float = 0.75,
) -> Tuple[np.ndarray, np.ndarray]:
    """Match ORB descriptors using BFMatcher + ratio test."""
    import cv2

    if desc_f is None or desc_m is None or len(desc_f) < 2 or len(desc_m) < 2:
        return np.empty((0, 2)), np.empty((0, 2))

    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
    matches = bf.knnMatch(desc_f, desc_m, k=2)

    good = []
    for m_pair in matches:
        if len(m_pair) == 2:
            m, n = m_pair
            if m.distance < ratio_threshold * n.distance:
                good.append(m)

    if not good:
        return np.empty((0, 2)), np.empty((0, 2))

    fixed_pts = np.array([coords_f[m.queryIdx] for m in good])
    moving_pts = np.array([coords_m[m.trainIdx] for m in good])
    return fixed_pts, moving_pts


# ---------------------------------------------------------------------------
# RANSAC affine fitting
# ---------------------------------------------------------------------------
def _fit_affine_ransac(
    fixed_pts: np.ndarray,
    moving_pts: np.ndarray,
    n_iter: int = 1000,
    inlier_threshold: float = 3.0,
    min_samples: int = 3,
) -> Tuple[Optional[np.ndarray], int, int]:
    """
    Fit 2D affine transform from moving -> fixed using RANSAC.

    Returns (affine_2x3, n_matched, n_inliers) or (None, n, 0) on failure.
    """
    n = len(fixed_pts)
    if n < min_samples:
        return None, n, 0

    best_inliers = 0
    best_matrix = None

    for _ in range(n_iter):
        # Random sample
        idx = np.random.choice(n, min_samples, replace=False)
        src = moving_pts[idx]
        dst = fixed_pts[idx]

        # Solve affine: dst = A @ [src_y, src_x, 1]^T
        # Build system for 2D affine (6 parameters)
        A_rows = []
        b_rows = []
        for s, d in zip(src, dst):
            A_rows.append([s[0], s[1], 1, 0, 0, 0])
            A_rows.append([0, 0, 0, s[0], s[1], 1])
            b_rows.append(d[0])
            b_rows.append(d[1])

        A_mat = np.array(A_rows)
        b_vec = np.array(b_rows)

        try:
            params, _, _, _ = np.linalg.lstsq(A_mat, b_vec, rcond=None)
        except np.linalg.LinAlgError:
            continue

        # Affine matrix: [[a, b, ty], [c, d, tx]]
        matrix = np.array([
            [params[0], params[1], params[2]],
            [params[3], params[4], params[5]],
        ])

        # Count inliers
        ones = np.ones((n, 1))
        src_h = np.hstack([moving_pts, ones])  # (N, 3)
        pred = (matrix @ src_h.T).T  # (N, 2)
        errors = np.sqrt(np.sum((pred - fixed_pts) ** 2, axis=1))
        inlier_mask = errors < inlier_threshold
        n_inliers = inlier_mask.sum()

        if n_inliers > best_inliers:
            best_inliers = n_inliers
            # Refit on all inliers
            if n_inliers >= min_samples:
                src_in = moving_pts[inlier_mask]
                dst_in = fixed_pts[inlier_mask]
                A_rows = []
                b_rows = []
                for s, d in zip(src_in, dst_in):
                    A_rows.append([s[0], s[1], 1, 0, 0, 0])
                    A_rows.append([0, 0, 0, s[0], s[1], 1])
                    b_rows.append(d[0])
                    b_rows.append(d[1])
                try:
                    params, _, _, _ = np.linalg.lstsq(
                        np.array(A_rows), np.array(b_rows), rcond=None
                    )
                    best_matrix = np.array([
                        [params[0], params[1], params[2]],
                        [params[3], params[4], params[5]],
                    ])
                except np.linalg.LinAlgError:
                    best_matrix = matrix

    return best_matrix, n, best_inliers


# ---------------------------------------------------------------------------
# Apply 2D affine to a slice
# ---------------------------------------------------------------------------
def _apply_affine_2d(
    image: np.ndarray,
    matrix: np.ndarray,
    order: int = 1,
) -> np.ndarray:
    """
    Apply a 2x3 affine matrix to a 2D image.

    The matrix maps moving -> fixed coordinates, so we invert it
    for the backward warp.
    """
    # Convert 2x3 to 3x3
    full = np.eye(3)
    full[:2, :] = matrix

    try:
        inv = np.linalg.inv(full)
    except np.linalg.LinAlgError:
        return image.copy()

    # scipy affine_transform uses the inverse mapping
    return affine_transform(
        image.astype(np.float64),
        inv[:2, :2],
        offset=inv[:2, 2],
        order=order,
        mode="constant",
        cval=0,
    ).astype(image.dtype)


# ---------------------------------------------------------------------------
# Smooth affine parameters along Z
# ---------------------------------------------------------------------------
def _smooth_affines_along_z(
    matrices: np.ndarray,
    valid_mask: np.ndarray,
    sigma: float = 5.0,
) -> np.ndarray:
    """
    Smooth the 6 affine parameters independently along Z.

    Invalid slices are interpolated from neighbors before smoothing.
    """
    nz = len(matrices)
    smoothed = matrices.copy()

    if sigma <= 0 or nz < 3:
        return smoothed

    # For invalid slices, interpolate from valid neighbors
    valid_idx = np.where(valid_mask)[0]
    invalid_idx = np.where(~valid_mask)[0]

    if len(valid_idx) < 2:
        return smoothed

    for i in range(2):
        for j in range(3):
            vals = matrices[:, i, j].copy()
            # Interpolate invalid
            for z in invalid_idx:
                vals[z] = np.interp(z, valid_idx, matrices[valid_idx, i, j])
            # Smooth
            smoothed[:, i, j] = gaussian_filter1d(vals, sigma=sigma)

    return smoothed


# ---------------------------------------------------------------------------
# Shared utilities
# ---------------------------------------------------------------------------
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
def per_slice_affine_register(
    fixed: np.ndarray,
    moving: np.ndarray,
    feature_method: str = "centroids",
    smoothing_sigma_z: float = 5.0,
    optimize_z: bool = True,
    z_search_range: float = 5.0,
    use_clahe: bool = True,
    clahe_clip: float = 0.01,
    # Centroid params
    centroid_min_distance: int = 5,
    centroid_percentile: float = 85.0,
    centroid_max_features: int = 2000,
    centroid_match_distance: float = 20.0,
    # ORB params
    orb_n_features: int = 2000,
    orb_ratio_threshold: float = 0.75,
    # RANSAC
    ransac_iterations: int = 1000,
    ransac_threshold: float = 3.0,
) -> Tuple[PerSliceAffineResult, np.ndarray]:
    """
    Per-slice affine registration using feature matching + RANSAC.

    Fits a full 2D affine (rotation + translation + scaling + shear)
    per Z-slice, then smooths the affine parameters along Z.

    Parameters
    ----------
    fixed, moving : np.ndarray
        3D volumes (Z, Y, X), same shape.
    feature_method : str
        'centroids' (bright peak detection) or 'orb' (requires OpenCV).
    smoothing_sigma_z : float
        Sigma for smoothing affine params along Z. 5.0 works well.
    use_clahe : bool
        Apply CLAHE before feature detection.

    Returns
    -------
    (PerSliceAffineResult, registered_volume)
    """
    assert fixed.shape == moving.shape
    nz, ny, nx = fixed.shape

    logger.info(
        f"Per-slice affine: {nz}x{ny}x{nx}, features={feature_method}, "
        f"sigma_z={smoothing_sigma_z}"
    )

    pearson_before = _pearson_3d(fixed, moving)

    # Global Z
    global_dz = 0.0
    work_moving = moving.copy()
    if optimize_z:
        global_dz = _optimize_global_z(fixed, moving, search_range=z_search_range)
        if abs(global_dz) > 0.01:
            work_moving = _apply_z_shift(moving, global_dz)

    # CLAHE
    if use_clahe:
        from .optical_flow import clahe_normalize
        fixed_proc = clahe_normalize(fixed, clip_limit=clahe_clip)
        moving_proc = clahe_normalize(work_moving, clip_limit=clahe_clip)
    else:
        fixed_proc = fixed.astype(np.float32)
        moving_proc = work_moving.astype(np.float32)

    # Per-slice affine fitting
    identity = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    affines = np.tile(identity, (nz, 1, 1))  # (Z, 2, 3)
    valid_mask = np.zeros(nz, dtype=bool)
    total_matches = 0
    total_inliers = 0

    for z in range(nz):
        f_slice = fixed_proc[z]
        m_slice = moving_proc[z]

        if f_slice.max() < 1e-6 or m_slice.max() < 1e-6:
            continue

        # Detect features
        if feature_method == "orb":
            coords_f, desc_f = _detect_orb(f_slice, orb_n_features)
            coords_m, desc_m = _detect_orb(m_slice, orb_n_features)
            pts_f, pts_m = _match_orb_descriptors(
                coords_f, desc_f, coords_m, desc_m, orb_ratio_threshold
            )
        else:
            coords_f = _detect_centroids(
                f_slice, centroid_min_distance, centroid_percentile, centroid_max_features
            )
            coords_m = _detect_centroids(
                m_slice, centroid_min_distance, centroid_percentile, centroid_max_features
            )
            pts_f, pts_m = _match_centroids(coords_f, coords_m, centroid_match_distance)

        if len(pts_f) < 3:
            continue

        # RANSAC affine
        matrix, n_matched, n_inliers = _fit_affine_ransac(
            pts_f, pts_m,
            n_iter=ransac_iterations,
            inlier_threshold=ransac_threshold,
        )

        if matrix is not None and n_inliers >= 3:
            affines[z] = matrix
            valid_mask[z] = True
            total_matches += n_matched
            total_inliers += n_inliers

        if (z + 1) % 10 == 0 or z == nz - 1:
            status = f"{n_inliers}/{n_matched}" if matrix is not None else "failed"
            logger.info(f"  Slice {z + 1}/{nz} ({status})")

    n_valid = valid_mask.sum()
    logger.info(f"Valid slices: {n_valid}/{nz}")

    # Smooth affines along Z
    affines = _smooth_affines_along_z(affines, valid_mask, sigma=smoothing_sigma_z)

    # Apply to original moving volume
    registered = np.empty_like(moving)
    for z in range(nz):
        src = work_moving[z] if abs(global_dz) > 0.01 else moving[z]
        registered[z] = _apply_affine_2d(src, affines[z])

    pearson_after = _pearson_3d(fixed, registered)
    logger.info(f"Pearson: {pearson_before:.4f} -> {pearson_after:.4f} ({pearson_after - pearson_before:+.4f})")

    result = PerSliceAffineResult(
        affine_matrices=affines,
        global_dz=global_dz,
        pearson_before=pearson_before,
        pearson_after=pearson_after,
        n_valid_slices=n_valid,
        n_total_matches=total_matches,
        n_total_inliers=total_inliers,
        smoothing_sigma_z=smoothing_sigma_z,
        feature_method=feature_method,
    )

    return result, registered


# ---------------------------------------------------------------------------
# Apply precomputed affine result to an arbitrary channel
# ---------------------------------------------------------------------------
def apply_affine_to_channel(
    channel: np.ndarray,
    result: PerSliceAffineResult,
    xy_scale: float = 1.0,
    z_scale: float = 1.0,
) -> np.ndarray:
    """
    Apply precomputed per-slice affine transforms to any channel volume.

    Scales translation components and interpolates affine parameters
    along Z for a different output resolution.

    Parameters
    ----------
    channel : np.ndarray
        (Z, Y, X) volume to transform.
    result : PerSliceAffineResult
        Precomputed result from ``per_slice_affine_register``.
    xy_scale : float
        XY scale factor (e.g. 4.0 to go from level 2 to level 0).
    z_scale : float
        Z scale factor.

    Returns
    -------
    np.ndarray
        Warped volume, same shape as *channel*.
    """
    out_nz, out_ny, out_nx = channel.shape
    reg_nz = result.affine_matrices.shape[0]

    # Copy and scale translation columns by xy_scale
    matrices = result.affine_matrices.astype(np.float64).copy()
    matrices[:, :, 2] *= xy_scale  # translation (ty, tx)

    # Interpolate 6 affine params along Z when z_scale != 1.0
    if abs(z_scale - 1.0) > 1e-6 and reg_nz > 1:
        reg_z = np.arange(reg_nz, dtype=np.float64)
        out_z = np.arange(out_nz, dtype=np.float64) / z_scale
        new_matrices = np.empty((out_nz, 2, 3), dtype=np.float64)
        for i in range(2):
            for j in range(3):
                new_matrices[:, i, j] = np.interp(
                    out_z, reg_z, matrices[:, i, j],
                )
        matrices = new_matrices

    # Scale global dZ
    global_dz = result.global_dz * z_scale

    # Apply per-slice
    out = np.empty_like(channel)
    for z in range(out_nz):
        # Fractional source Z accounting for global dZ
        src_z = z - global_dz
        z_lo = int(np.floor(src_z))
        z_hi = z_lo + 1
        frac = src_z - z_lo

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

        mat = matrices[z] if z < matrices.shape[0] else np.array(
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
        )
        out[z] = _apply_affine_2d(src_slice, mat)

    return out
