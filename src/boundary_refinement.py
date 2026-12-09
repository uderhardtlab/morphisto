"""3D shape-based boundary refinement for segmentation labels.

This module provides tools for:
- Computing 3D shape metrics (solidity, convex hull) with anisotropy correction
- Detecting adjacent label pairs with poor boundaries
- Finding optimal cutting planes to improve shape quality
- Refining boundaries between flagged object pairs

Workflow:
1. detect_refinement_candidates() - find suspicious pairs
2. User reviews and flags pairs in napari
3. refine_boundaries() - apply optimal cuts to flagged pairs
"""

from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Optional, Any
from enum import Enum, auto
import numpy as np
from scipy.spatial import ConvexHull
from scipy import ndimage
from skimage import measure


class FlagCategory(Enum):
    """Categories for flagged segmentation problems."""
    MULTIPLE_NUCLEI = auto()     # Cell contains multiple nuclei
    NO_NUCLEUS = auto()          # Cell has no nucleus
    UNDER_SEGMENTED = auto()     # Merged objects (low solidity)
    OVER_SEGMENTED = auto()      # Fragmented objects (small adjacent)
    WRONG_BOUNDARY = auto()      # Adjacent pair with poor cut


@dataclass
class ShapeMetrics:
    """3D shape metrics for a labeled object."""
    label_id: int
    volume: int                    # Voxel count
    solidity: float               # volume / convex_hull_volume
    convex_hull_volume: float
    centroid: Tuple[float, float, float]


@dataclass
class AdjacencyInfo:
    """Information about adjacency between two labels."""
    label_a: int
    label_b: int
    contact_voxels: int           # Number of boundary voxels shared
    contact_centroid: Tuple[float, float, float]
    solidity_a: float
    solidity_b: float
    combined_solidity: float      # Solidity if merged


@dataclass
class RefinementConfig:
    """Configuration for boundary refinement."""
    anisotropy: Tuple[float, float, float] = (2.6, 1.0, 1.0)
    # Plane search parameters
    n_theta: int = 20             # Angular resolution for theta (0, pi)
    n_phi: int = 20               # Angular resolution for phi (0, 2*pi)
    n_offsets: int = 10           # Number of offset positions to try
    offset_range_fraction: float = 0.3  # Search +/- 30% from contact centroid
    # Early termination
    min_improvement: float = 0.05 # Minimum solidity improvement required
    skip_if_solidity_above: float = 0.9  # Skip if already good


def compute_solidity_3d(
    coords: np.ndarray,
    anisotropy: Tuple[float, float, float] = (2.6, 1.0, 1.0)
) -> Tuple[float, float]:
    """
    Compute solidity for a set of voxel coordinates with anisotropy correction.

    Solidity = actual_volume / convex_hull_volume

    Parameters
    ----------
    coords : np.ndarray
        Voxel coordinates (N, 3) in [Z, Y, X] order.
    anisotropy : tuple
        Voxel size ratios (Z, Y, X).

    Returns
    -------
    solidity : float
        Volume / ConvexHull volume. Returns 1.0 for degenerate cases.
    hull_volume : float
        Volume of convex hull.
    """
    if len(coords) < 4:
        # Need at least 4 points for 3D convex hull
        return 1.0, float(len(coords))

    # Scale coordinates by anisotropy
    aniso_array = np.array(anisotropy)
    scaled_coords = coords * aniso_array

    # Compute actual physical volume
    voxel_volume = np.prod(aniso_array)
    actual_volume = len(coords) * voxel_volume

    try:
        hull = ConvexHull(scaled_coords)
        hull_volume = hull.volume

        if hull_volume < 1e-10:
            return 1.0, actual_volume

        solidity = actual_volume / hull_volume
        # Solidity should be <= 1, but numerical issues can cause slightly > 1
        solidity = min(solidity, 1.0)
        return solidity, hull_volume

    except Exception:
        # Degenerate case (coplanar points, etc.)
        return 1.0, actual_volume


def compute_shape_metrics(
    labels: np.ndarray,
    anisotropy: Tuple[float, float, float] = (2.6, 1.0, 1.0),
    label_subset: Optional[set] = None
) -> Dict[int, ShapeMetrics]:
    """
    Compute 3D shape metrics for labeled objects.

    Parameters
    ----------
    labels : np.ndarray
        3D label image (Z, Y, X).
    anisotropy : tuple
        Voxel size ratios (Z, Y, X).
    label_subset : set, optional
        If provided, only compute metrics for these labels.
        Otherwise computes for all labels.

    Returns
    -------
    metrics : dict
        Mapping from label_id to ShapeMetrics.
    """
    metrics = {}

    # Get unique labels (excluding background)
    if label_subset is not None:
        unique_labels = np.array(list(label_subset))
    else:
        unique_labels = np.unique(labels)
        unique_labels = unique_labels[unique_labels > 0]

    for label_id in unique_labels:
        mask = labels == label_id
        coords = np.argwhere(mask)

        if len(coords) == 0:
            continue

        volume = len(coords)
        centroid = tuple(coords.mean(axis=0))
        solidity, hull_volume = compute_solidity_3d(coords, anisotropy)

        metrics[int(label_id)] = ShapeMetrics(
            label_id=int(label_id),
            volume=volume,
            solidity=solidity,
            convex_hull_volume=hull_volume,
            centroid=centroid
        )

    return metrics


def compute_adjacency_graph(
    labels: np.ndarray,
    anisotropy: Tuple[float, float, float] = (2.6, 1.0, 1.0),
    shape_metrics: Optional[Dict[int, ShapeMetrics]] = None
) -> Dict[Tuple[int, int], AdjacencyInfo]:
    """
    Build adjacency graph between labeled objects.

    Uses efficient vectorized approach: finds all adjacent voxel pairs in one pass.

    Parameters
    ----------
    labels : np.ndarray
        3D label image (Z, Y, X).
    anisotropy : tuple
        Voxel size ratios (Z, Y, X).
    shape_metrics : dict, optional
        Pre-computed shape metrics. If None, will compute.

    Returns
    -------
    adjacency : dict
        Mapping from (label_a, label_b) tuple to AdjacencyInfo.
        Keys are always (smaller_id, larger_id).
    """
    if shape_metrics is None:
        shape_metrics = compute_shape_metrics(labels, anisotropy)

    # Find all adjacent pairs efficiently by checking neighbor differences
    # For each axis, find where adjacent voxels have different non-zero labels
    adjacent_pairs = {}  # (label_a, label_b) -> list of boundary coordinates

    # Check Z-axis adjacency (z, z+1)
    diff_z = labels[:-1, :, :] != labels[1:, :, :]
    both_nonzero_z = (labels[:-1, :, :] > 0) & (labels[1:, :, :] > 0)
    boundary_z = diff_z & both_nonzero_z

    z_coords, y_coords, x_coords = np.where(boundary_z)
    for z, y, x in zip(z_coords, y_coords, x_coords):
        la, lb = int(labels[z, y, x]), int(labels[z + 1, y, x])
        key = (min(la, lb), max(la, lb))
        if key not in adjacent_pairs:
            adjacent_pairs[key] = []
        adjacent_pairs[key].append((z + 0.5, y, x))  # Boundary at z+0.5

    # Check Y-axis adjacency (y, y+1)
    diff_y = labels[:, :-1, :] != labels[:, 1:, :]
    both_nonzero_y = (labels[:, :-1, :] > 0) & (labels[:, 1:, :] > 0)
    boundary_y = diff_y & both_nonzero_y

    z_coords, y_coords, x_coords = np.where(boundary_y)
    for z, y, x in zip(z_coords, y_coords, x_coords):
        la, lb = int(labels[z, y, x]), int(labels[z, y + 1, x])
        key = (min(la, lb), max(la, lb))
        if key not in adjacent_pairs:
            adjacent_pairs[key] = []
        adjacent_pairs[key].append((z, y + 0.5, x))

    # Check X-axis adjacency (x, x+1)
    diff_x = labels[:, :, :-1] != labels[:, :, 1:]
    both_nonzero_x = (labels[:, :, :-1] > 0) & (labels[:, :, 1:] > 0)
    boundary_x = diff_x & both_nonzero_x

    z_coords, y_coords, x_coords = np.where(boundary_x)
    for z, y, x in zip(z_coords, y_coords, x_coords):
        la, lb = int(labels[z, y, x]), int(labels[z, y, x + 1])
        key = (min(la, lb), max(la, lb))
        if key not in adjacent_pairs:
            adjacent_pairs[key] = []
        adjacent_pairs[key].append((z, y, x + 0.5))

    # Build adjacency info for each pair
    adjacency = {}

    for (label_a, label_b), boundary_coords in adjacent_pairs.items():
        contact_voxels = len(boundary_coords)

        if contact_voxels == 0:
            continue

        # Compute contact centroid from boundary coordinates
        boundary_array = np.array(boundary_coords)
        contact_centroid = tuple(boundary_array.mean(axis=0))

        # Get individual solidities from pre-computed metrics
        sol_a = shape_metrics[label_a].solidity if label_a in shape_metrics else 1.0
        sol_b = shape_metrics[label_b].solidity if label_b in shape_metrics else 1.0

        # Skip combined solidity computation for speed (can compute on-demand later)
        combined_solidity = 0.0

        adjacency[(label_a, label_b)] = AdjacencyInfo(
            label_a=label_a,
            label_b=label_b,
            contact_voxels=contact_voxels,
            contact_centroid=contact_centroid,
            solidity_a=sol_a,
            solidity_b=sol_b,
            combined_solidity=combined_solidity
        )

    return adjacency


def detect_refinement_candidates(
    labels: np.ndarray,
    anisotropy: Tuple[float, float, float] = (2.6, 1.0, 1.0),
    min_solidity_threshold: float = 0.8,
    min_contact_voxels: int = 10
) -> List[Dict[str, Any]]:
    """
    Detect adjacent pairs that are candidates for boundary refinement.

    A pair is a candidate if either object has solidity below threshold.

    Parameters
    ----------
    labels : np.ndarray
        3D label image (Z, Y, X).
    anisotropy : tuple
        Voxel size ratios (Z, Y, X).
    min_solidity_threshold : float
        Flag pairs where either object has solidity below this.
    min_contact_voxels : int
        Minimum contact size to consider.

    Returns
    -------
    candidates : list of dict
        Each dict contains:
        - 'pair': (label_a, label_b)
        - 'solidity_a': float
        - 'solidity_b': float
        - 'contact_voxels': int
        - 'contact_centroid': tuple
        - 'min_solidity': float (minimum of the two)
    """
    # Step 1: Find adjacent pairs quickly (no convex hull computation)
    print("Finding adjacent pairs...")
    adjacent_pairs = _find_adjacent_pairs_fast(labels)
    print(f"  Found {len(adjacent_pairs)} adjacent pairs")

    if not adjacent_pairs:
        print("No adjacent pairs found.")
        return []

    # Step 2: Get unique labels that are involved in adjacencies
    adjacent_labels = set()
    for (la, lb), contact_info in adjacent_pairs.items():
        if contact_info['contact_voxels'] >= min_contact_voxels:
            adjacent_labels.add(la)
            adjacent_labels.add(lb)

    print(f"Computing shape metrics for {len(adjacent_labels)} adjacent objects...")

    # Step 3: Compute shape metrics only for adjacent labels
    shape_metrics = compute_shape_metrics(labels, anisotropy, label_subset=adjacent_labels)

    # Step 4: Build candidate list
    candidates = []

    for (label_a, label_b), contact_info in adjacent_pairs.items():
        if contact_info['contact_voxels'] < min_contact_voxels:
            continue

        sol_a = shape_metrics[label_a].solidity if label_a in shape_metrics else 1.0
        sol_b = shape_metrics[label_b].solidity if label_b in shape_metrics else 1.0
        min_sol = min(sol_a, sol_b)

        if min_sol < min_solidity_threshold:
            candidates.append({
                'pair': (label_a, label_b),
                'solidity_a': sol_a,
                'solidity_b': sol_b,
                'contact_voxels': contact_info['contact_voxels'],
                'contact_centroid': contact_info['contact_centroid'],
                'min_solidity': min_sol
            })

    # Sort by min_solidity (worst first)
    candidates.sort(key=lambda x: x['min_solidity'])

    print(f"Found {len(candidates)} candidate pairs for review")
    return candidates


def _find_adjacent_pairs_fast(labels: np.ndarray) -> Dict[Tuple[int, int], Dict]:
    """
    Find all adjacent label pairs efficiently without computing shape metrics.

    Returns dict mapping (label_a, label_b) -> {'contact_voxels': int, 'contact_centroid': tuple}
    """
    adjacent_pairs = {}

    # Check Z-axis adjacency
    diff_z = labels[:-1, :, :] != labels[1:, :, :]
    both_nonzero_z = (labels[:-1, :, :] > 0) & (labels[1:, :, :] > 0)
    boundary_z = diff_z & both_nonzero_z

    z_coords, y_coords, x_coords = np.where(boundary_z)
    for z, y, x in zip(z_coords, y_coords, x_coords):
        la, lb = int(labels[z, y, x]), int(labels[z + 1, y, x])
        key = (min(la, lb), max(la, lb))
        if key not in adjacent_pairs:
            adjacent_pairs[key] = {'coords': [], 'contact_voxels': 0}
        adjacent_pairs[key]['coords'].append((z + 0.5, y, x))
        adjacent_pairs[key]['contact_voxels'] += 1

    # Check Y-axis adjacency
    diff_y = labels[:, :-1, :] != labels[:, 1:, :]
    both_nonzero_y = (labels[:, :-1, :] > 0) & (labels[:, 1:, :] > 0)
    boundary_y = diff_y & both_nonzero_y

    z_coords, y_coords, x_coords = np.where(boundary_y)
    for z, y, x in zip(z_coords, y_coords, x_coords):
        la, lb = int(labels[z, y, x]), int(labels[z, y + 1, x])
        key = (min(la, lb), max(la, lb))
        if key not in adjacent_pairs:
            adjacent_pairs[key] = {'coords': [], 'contact_voxels': 0}
        adjacent_pairs[key]['coords'].append((z, y + 0.5, x))
        adjacent_pairs[key]['contact_voxels'] += 1

    # Check X-axis adjacency
    diff_x = labels[:, :, :-1] != labels[:, :, 1:]
    both_nonzero_x = (labels[:, :, :-1] > 0) & (labels[:, :, 1:] > 0)
    boundary_x = diff_x & both_nonzero_x

    z_coords, y_coords, x_coords = np.where(boundary_x)
    for z, y, x in zip(z_coords, y_coords, x_coords):
        la, lb = int(labels[z, y, x]), int(labels[z, y, x + 1])
        key = (min(la, lb), max(la, lb))
        if key not in adjacent_pairs:
            adjacent_pairs[key] = {'coords': [], 'contact_voxels': 0}
        adjacent_pairs[key]['coords'].append((z, y, x + 0.5))
        adjacent_pairs[key]['contact_voxels'] += 1

    # Compute centroids
    for key, info in adjacent_pairs.items():
        if info['coords']:
            coords_array = np.array(info['coords'])
            info['contact_centroid'] = tuple(coords_array.mean(axis=0))
        else:
            info['contact_centroid'] = (0, 0, 0)
        del info['coords']  # Free memory

    return adjacent_pairs


def highlight_candidate_pairs(
    labels: np.ndarray,
    candidates: List[Dict[str, Any]]
) -> np.ndarray:
    """
    Create a label image highlighting only candidate pairs.

    Parameters
    ----------
    labels : np.ndarray
        Original 3D label image.
    candidates : list
        Output from detect_refinement_candidates().

    Returns
    -------
    highlighted : np.ndarray
        Label image with only candidate objects.
    """
    highlighted = np.zeros_like(labels)

    candidate_labels = set()
    for c in candidates:
        candidate_labels.add(c['pair'][0])
        candidate_labels.add(c['pair'][1])

    for label_id in candidate_labels:
        highlighted[labels == label_id] = label_id

    return highlighted


def _score_cutting_plane(
    scaled_coords: np.ndarray,
    plane_normal: np.ndarray,
    plane_point: np.ndarray,
    anisotropy: Tuple[float, float, float]
) -> Tuple[float, float, float, int, int]:
    """
    Score a cutting plane by computing solidity of both resulting parts.

    Returns
    -------
    score : float
        min(solidity_a, solidity_b)
    solidity_a : float
    solidity_b : float
    n_a : int
        Number of voxels on side A
    n_b : int
        Number of voxels on side B
    """
    # Compute signed distance to plane for each voxel
    signed_dist = np.dot(scaled_coords - plane_point, plane_normal)

    # Split into two parts
    mask_a = signed_dist < 0
    mask_b = ~mask_a

    coords_a = scaled_coords[mask_a]
    coords_b = scaled_coords[mask_b]

    n_a = len(coords_a)
    n_b = len(coords_b)

    # Need reasonable number of voxels on each side
    if n_a < 10 or n_b < 10:
        return 0.0, 0.0, 0.0, n_a, n_b

    # Compute solidity for each part
    # Note: coords are already scaled, so use (1,1,1) anisotropy
    solidity_a, _ = compute_solidity_3d(coords_a, (1.0, 1.0, 1.0))
    solidity_b, _ = compute_solidity_3d(coords_b, (1.0, 1.0, 1.0))

    # Score is minimum of both solidities (bottleneck)
    score = min(solidity_a, solidity_b)

    return score, solidity_a, solidity_b, n_a, n_b


def _search_optimal_plane(
    combined_coords: np.ndarray,
    contact_centroid: np.ndarray,
    anisotropy: Tuple[float, float, float],
    config: RefinementConfig
) -> Tuple[Optional[np.ndarray], float, float, Dict]:
    """
    Search for optimal cutting plane through the contact region.

    Returns
    -------
    best_normal : ndarray or None
        Normal vector of best plane (in scaled coordinates).
    best_offset : float
        Offset from contact centroid.
    best_score : float
        Score of best plane.
    best_info : dict
        Additional info about best plane.
    """
    # Scale coordinates
    aniso_array = np.array(anisotropy)
    scaled_coords = combined_coords * aniso_array
    scaled_centroid = contact_centroid * aniso_array

    # Compute search bounds for offset
    extent = np.ptp(scaled_coords, axis=0)
    max_offset = np.linalg.norm(extent) * config.offset_range_fraction

    best_score = -1
    best_normal = None
    best_offset = 0
    best_info = {}

    # Generate angle samples
    # theta: [0, pi] - angle from Z-axis
    # phi: [0, 2*pi] - angle in XY plane
    thetas = np.linspace(0.1, np.pi - 0.1, config.n_theta)  # Avoid poles
    phis = np.linspace(0, 2 * np.pi, config.n_phi, endpoint=False)
    offsets = np.linspace(-max_offset, max_offset, config.n_offsets)

    n_total = len(thetas) * len(phis) * len(offsets)
    n_checked = 0

    for theta in thetas:
        sin_theta = np.sin(theta)
        cos_theta = np.cos(theta)

        for phi in phis:
            # Compute plane normal in scaled coordinate space
            normal = np.array([
                cos_theta,                    # Z component
                sin_theta * np.sin(phi),      # Y component
                sin_theta * np.cos(phi)       # X component
            ])

            for offset in offsets:
                # Plane point = centroid + offset * normal
                plane_point = scaled_centroid + offset * normal

                # Score this plane
                score, sol_a, sol_b, n_a, n_b = _score_cutting_plane(
                    scaled_coords, normal, plane_point, anisotropy
                )

                n_checked += 1

                if score > best_score:
                    best_score = score
                    best_normal = normal.copy()
                    best_offset = offset
                    best_info = {
                        'solidity_a': sol_a,
                        'solidity_b': sol_b,
                        'n_a': n_a,
                        'n_b': n_b,
                        'theta': theta,
                        'phi': phi
                    }

    return best_normal, best_offset, best_score, best_info


def _apply_cutting_plane(
    labels: np.ndarray,
    label_a: int,
    label_b: int,
    plane_normal: np.ndarray,
    plane_point: np.ndarray,
    anisotropy: Tuple[float, float, float]
) -> np.ndarray:
    """
    Apply cutting plane to reassign voxels between two labels.

    Parameters
    ----------
    labels : np.ndarray
        3D label image.
    label_a, label_b : int
        Labels to refine boundary between.
    plane_normal : np.ndarray
        Normal vector of cutting plane (in scaled coordinates).
    plane_point : np.ndarray
        Point on the cutting plane (in scaled coordinates).
    anisotropy : tuple
        Voxel anisotropy.

    Returns
    -------
    refined : np.ndarray
        Label image with refined boundary.
    """
    refined = labels.copy()
    aniso_array = np.array(anisotropy)

    # Get combined mask
    combined_mask = (labels == label_a) | (labels == label_b)
    coords = np.argwhere(combined_mask)

    # Scale coordinates
    scaled_coords = coords * aniso_array

    # Compute signed distance to plane
    signed_dist = np.dot(scaled_coords - plane_point, plane_normal)

    # Assign based on which side of plane
    # Convention: negative side gets label_a, positive gets label_b
    for i, coord in enumerate(coords):
        if signed_dist[i] < 0:
            refined[tuple(coord)] = label_a
        else:
            refined[tuple(coord)] = label_b

    return refined


def refine_boundaries(
    labels: np.ndarray,
    flagged_pairs: List[Tuple[int, int]],
    anisotropy: Tuple[float, float, float] = (2.6, 1.0, 1.0),
    config: Optional[RefinementConfig] = None
) -> Tuple[np.ndarray, Dict[Tuple[int, int], Dict]]:
    """
    Refine boundaries between flagged label pairs.

    For each pair, searches for an optimal cutting plane that maximizes
    the minimum solidity of both resulting objects.

    Parameters
    ----------
    labels : np.ndarray
        3D label image (Z, Y, X).
    flagged_pairs : list of tuple
        Pairs of (label_a, label_b) with problematic boundaries.
    anisotropy : tuple
        Voxel anisotropy (Z, Y, X).
    config : RefinementConfig, optional
        Refinement parameters.

    Returns
    -------
    refined_labels : np.ndarray
        Label image with refined boundaries.
    refinement_info : dict
        Per-pair refinement results.
    """
    if config is None:
        config = RefinementConfig(anisotropy=anisotropy)

    refined = labels.copy()
    refinement_info = {}

    aniso_array = np.array(anisotropy)

    for pair_idx, (label_a, label_b) in enumerate(flagged_pairs):
        print(f"\n[{pair_idx + 1}/{len(flagged_pairs)}] Processing pair ({label_a}, {label_b})...")

        # Check labels exist
        if not ((refined == label_a).any() and (refined == label_b).any()):
            print(f"  Skipping: one or both labels not found")
            continue

        # Extract combined mask
        mask_a = refined == label_a
        mask_b = refined == label_b
        combined_mask = mask_a | mask_b

        # Get coordinates
        coords_a = np.argwhere(mask_a)
        coords_b = np.argwhere(mask_b)
        combined_coords = np.argwhere(combined_mask)

        # Compute original solidities
        orig_sol_a, _ = compute_solidity_3d(coords_a, anisotropy)
        orig_sol_b, _ = compute_solidity_3d(coords_b, anisotropy)
        orig_min_sol = min(orig_sol_a, orig_sol_b)

        print(f"  Original: solidity_a={orig_sol_a:.3f}, solidity_b={orig_sol_b:.3f}, min={orig_min_sol:.3f}")

        # Skip if already good
        if orig_min_sol >= config.skip_if_solidity_above:
            print(f"  Skipping: already good (>= {config.skip_if_solidity_above})")
            refinement_info[(label_a, label_b)] = {
                'status': 'skipped',
                'reason': 'already_good',
                'original_min_solidity': orig_min_sol
            }
            continue

        # Find contact centroid
        struct = ndimage.generate_binary_structure(3, 1)
        dilated_a = ndimage.binary_dilation(mask_a, structure=struct)
        dilated_b = ndimage.binary_dilation(mask_b, structure=struct)
        contact_region = dilated_a & dilated_b & ~mask_a & ~mask_b

        if contact_region.sum() == 0:
            # Fallback: midpoint of centroids
            centroid_a = coords_a.mean(axis=0)
            centroid_b = coords_b.mean(axis=0)
            contact_centroid = (centroid_a + centroid_b) / 2
        else:
            contact_coords = np.argwhere(contact_region)
            contact_centroid = contact_coords.mean(axis=0)

        print(f"  Contact centroid: {contact_centroid}")
        print(f"  Searching {config.n_theta * config.n_phi * config.n_offsets} plane candidates...")

        # Search for optimal plane
        best_normal, best_offset, best_score, best_info = _search_optimal_plane(
            combined_coords, contact_centroid, anisotropy, config
        )

        print(f"  Best plane: score={best_score:.3f}, " +
              f"solidity_a={best_info.get('solidity_a', 0):.3f}, " +
              f"solidity_b={best_info.get('solidity_b', 0):.3f}")

        # Check if improvement is sufficient
        improvement = best_score - orig_min_sol

        if improvement < config.min_improvement:
            print(f"  Skipping: improvement {improvement:.3f} < threshold {config.min_improvement}")
            refinement_info[(label_a, label_b)] = {
                'status': 'no_improvement',
                'original_min_solidity': orig_min_sol,
                'best_score': best_score,
                'improvement': improvement
            }
            continue

        # Apply the best plane
        scaled_centroid = contact_centroid * aniso_array
        plane_point = scaled_centroid + best_offset * best_normal

        refined = _apply_cutting_plane(
            refined, label_a, label_b,
            best_normal, plane_point, anisotropy
        )

        print(f"  Applied! Improvement: {improvement:.3f}")

        refinement_info[(label_a, label_b)] = {
            'status': 'refined',
            'original_solidity_a': orig_sol_a,
            'original_solidity_b': orig_sol_b,
            'original_min_solidity': orig_min_sol,
            'refined_solidity_a': best_info.get('solidity_a', 0),
            'refined_solidity_b': best_info.get('solidity_b', 0),
            'refined_min_solidity': best_score,
            'improvement': improvement,
            'plane_theta': best_info.get('theta', 0),
            'plane_phi': best_info.get('phi', 0),
            'plane_offset': best_offset
        }

    return refined, refinement_info


def display_candidate_table(candidates: List[Dict[str, Any]]) -> None:
    """
    Print a formatted table of refinement candidates.

    Parameters
    ----------
    candidates : list
        Output from detect_refinement_candidates().
    """
    if not candidates:
        print("No candidates found.")
        return

    print("\n" + "=" * 70)
    print("BOUNDARY REFINEMENT CANDIDATES")
    print("=" * 70)
    print(f"{'Pair':<15} {'Sol_A':>8} {'Sol_B':>8} {'Min':>8} {'Contact':>10}")
    print("-" * 70)

    for c in candidates:
        pair_str = f"({c['pair'][0]}, {c['pair'][1]})"
        print(f"{pair_str:<15} {c['solidity_a']:>8.3f} {c['solidity_b']:>8.3f} "
              f"{c['min_solidity']:>8.3f} {c['contact_voxels']:>10}")

    print("=" * 70)
    print(f"Total: {len(candidates)} candidates with low solidity")
    print("Review in napari and flag pairs for refinement.")


def print_refinement_summary(
    refinement_info: Dict[Tuple[int, int], Dict]
) -> None:
    """
    Print summary of refinement results.

    Parameters
    ----------
    refinement_info : dict
        Output from refine_boundaries().
    """
    refined = [k for k, v in refinement_info.items() if v.get('status') == 'refined']
    skipped = [k for k, v in refinement_info.items() if v.get('status') == 'skipped']
    no_improve = [k for k, v in refinement_info.items() if v.get('status') == 'no_improvement']

    print("\n" + "=" * 60)
    print("BOUNDARY REFINEMENT SUMMARY")
    print("=" * 60)
    print(f"Refined:        {len(refined)}")
    print(f"Skipped (good): {len(skipped)}")
    print(f"No improvement: {len(no_improve)}")
    print("-" * 60)

    if refined:
        print("\nRefined pairs:")
        for pair in refined:
            info = refinement_info[pair]
            print(f"  {pair}: {info['original_min_solidity']:.3f} -> "
                  f"{info['refined_min_solidity']:.3f} "
                  f"(+{info['improvement']:.3f})")

    print("=" * 60)
