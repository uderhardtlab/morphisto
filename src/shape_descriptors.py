"""Shape descriptors of single cells for notebook H v2.

Every descriptor here is invariant to where a cell sits and how it is turned,
and -- but for the thickness spectrum, which measures processes in um on
purpose -- to how large it is; how it is turned (its pose) is read on its own,
so a shape embedding never learns orientation.  Masks are binary (z, y, x)
arrays with a voxel size in um; meshes carry vertices in um in (z, y, x)
order, as ``MorphologyPipeline.extract_meshes`` writes them, and must be
closed.
"""

from __future__ import annotations

import itertools
from typing import List, NamedTuple, Optional, Sequence, Tuple

import numpy as np
from scipy import ndimage, sparse
from scipy.sparse.csgraph import connected_components
from scipy.spatial import ConvexHull, cKDTree
from scipy.special import eval_jacobi
from skimage.morphology import skeletonize

Spacing = Sequence[float]

FORM_FEATURES = ('elongation', 'flatness', 'sphericity', 'solidity')
POSE_FEATURES = ('pose_cos2az', 'pose_sin2az', 'pose_elevation')
CURVATURE_FEATURES = ('curv_H_mean', 'curv_H_std', 'curv_H_p10', 'curv_H_p90',
                      'curv_C_median', 'curv_C_p90', 'curv_frac_flat',
                      'curv_frac_cup', 'curv_frac_rut', 'curv_frac_saddle',
                      'curv_frac_ridge', 'curv_frac_cap')
POLARITY_FEATURES = ('pol_volume_balance', 'pol_base_breadth', 'pol_apex_breadth', 'pol_taper',
                     'pol_short_axis_tilt', 'pol_nucleus_height', 'pol_nucleus_lateral')
# Processes: the share of the volume in parts thinner than 2 r across, for the
# opening radii r, and the cell's skeleton
THICKNESS_RADII_UM = (0.5, 1.0, 1.5, 2.0, 3.0)
THICKNESS_FEATURES = tuple(f'proc_thin_{2 * r:g}um' for r in THICKNESS_RADII_UM)
SKELETON_FEATURES = ('proc_endpoints', 'proc_branches', 'proc_length', 'proc_longest')
PROCESS_FEATURES = THICKNESS_FEATURES + SKELETON_FEATURES

# Koenderink shape index, coarse classes: cup/trough, rut, saddle, ridge, dome/cap
_SHAPE_INDEX_EDGES = (-5 / 8, -3 / 8, 3 / 8, 5 / 8)
# Flatter than this curvedness (times the equal-area radius; a ball has 1) is
# flat: no shape index then -- k1 = k2 = 0 would read as a saddle
_FLAT_CURVEDNESS = 0.3


# ======================================================================
# Principal axes: pose, form and the canonical frame
# ======================================================================

def _voxel_points(mask: np.ndarray, spacing: Spacing) -> np.ndarray:
    """Centres of the cell's voxels in um, (n, 3) in (z, y, x)."""
    points = np.argwhere(np.asarray(mask) > 0.5) * np.asarray(spacing, float)
    if len(points) == 0:
        raise ValueError('empty mask')
    return points


def principal_axes(mask: np.ndarray, spacing: Spacing
                   ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Centroid, principal axes and their spread of a cell's volume.

    Parameters
    ----------
    mask : ndarray
        Binary cell mask, (z, y, x).
    spacing : sequence of float
        Voxel size (z, y, x) in um.

    Returns
    -------
    centroid : ndarray
        (3,) in um.
    axes : ndarray
        (3, 3) proper rotation; column k is the k-th principal axis, longest
        first.  The first two point towards the cell's heavier side (positive
        skewness), the third completes a right-handed frame.
    spread : ndarray
        (3,) standard deviation of the volume along each axis, in um.
    """
    points = _voxel_points(mask, spacing)
    centroid = points.mean(axis=0)
    offsets = points - centroid
    # A voxel is a box, not a point: its own spread adds s^2/12 per axis
    cov = offsets.T @ offsets / len(offsets) + np.diag(np.square(spacing) / 12.0)
    values, axes = np.linalg.eigh(cov)
    order = np.argsort(values)[::-1]
    values, axes = values[order], axes[:, order]
    for k in (0, 1):
        if np.mean((offsets @ axes[:, k]) ** 3) < 0:
            axes[:, k] = -axes[:, k]
    axes[:, 2] = np.cross(axes[:, 0], axes[:, 1])
    return centroid, axes, np.sqrt(np.maximum(values, 0.0))


def pose_features(mask: np.ndarray, spacing: Spacing) -> np.ndarray:
    """How the cell's long axis lies in the image.

    Returns
    -------
    ndarray
        ``POSE_FEATURES``: cos and sin of twice the azimuth of the long axis
        in the XY plane (an axis has no sign: 0 and 180 degrees are the same
        pose) and its elevation from the XY plane in radians (0 to pi/2).
    """
    _c, axes, _s = principal_axes(mask, spacing)
    z, y, x = axes[:, 0]
    azimuth = np.arctan2(y, x)
    elevation = np.arctan2(abs(z), np.hypot(x, y))
    return np.array([np.cos(2 * azimuth), np.sin(2 * azimuth), elevation])


def canonical_frame(mask: np.ndarray, spacing: Spacing, size: int
                    ) -> Tuple[np.ndarray, np.ndarray, float]:
    """Where :func:`canonical_grid` puts the cell: centroid (um), principal
    axes (columns, as :func:`principal_axes`) and the grid voxel in um."""
    centroid, axes, _s = principal_axes(mask, spacing)
    half = np.abs((_voxel_points(mask, spacing) - centroid) @ axes).max()
    half += 0.5 * float(np.linalg.norm(spacing))
    return centroid, axes, 2.0 * half / (size - 2)


def signed_distance(mask: np.ndarray, spacing: Spacing) -> np.ndarray:
    """Distance (um) of every voxel centre to the cell surface, negative inside.

    The surface lies halfway between neighbouring inside and outside voxel
    centres -- on the voxel faces -- in every axis, whatever its spacing.
    """
    inside = np.asarray(mask) > 0.5
    return (ndimage.distance_transform_edt(~inside, sampling=spacing)
            - ndimage.distance_transform_edt(inside, sampling=spacing))


def canonical_grid(mask: np.ndarray, spacing: Spacing, size: int,
                   edge_voxels: float = 2.0) -> np.ndarray:
    """The cell turned into its principal axes and scaled into a ``size``^3 grid.

    Grid axes 0, 1, 2 run along the longest, middle and shortest principal
    axis; the centroid sits in the middle and the cell's largest half-extent
    spans the grid less one voxel on either side, so the aspect is kept and
    the size is not.  Two copies of a cell turned differently give the same
    grid up to a half turn (see :func:`axis_flips`) and resampling.

    The signed distance of the mask (:func:`signed_distance`), not the mask,
    is interpolated (cubic) into the grid: between two planes the outlines
    blend into each other (shape-based interpolation) instead of stacking up
    as slabs, so a Z step coarser than the pixel shows neither as blocks nor
    as stair steps -- the grid does not record where the image Z axis was.
    The occupancy falls from 1 to 0 over *edge_voxels* grid voxels across the
    surface, the same in every direction.

    Returns
    -------
    ndarray
        float32 grid with values in [0, 1].
    """
    centroid, axes, step = canonical_frame(mask, spacing, size)
    ticks = (np.arange(size) - (size - 1) / 2.0) * step
    grid = np.stack(np.meshgrid(ticks, ticks, ticks, indexing='ij'), axis=-1)
    image_um = centroid + grid.reshape(-1, 3) @ axes.T
    pad = 2      # outside voxels around the cell, so the distance has an outside
    distance = signed_distance(np.pad(np.asarray(mask) > 0.5, pad), spacing)
    index = (image_um / np.asarray(spacing, float)).T + pad
    values = ndimage.map_coordinates(distance, index, order=3, mode='nearest')
    occupancy = 0.5 - values / (edge_voxels * step)
    return np.clip(occupancy.reshape(size, size, size), 0, 1).astype(np.float32)


def axis_flips(grid: np.ndarray) -> List[np.ndarray]:
    """The four poses a canonical grid may take: itself and its three half turns.

    The sign of a principal axis is a guess (skewness near zero), so a
    canonical grid is known only up to these; averaging over them makes a
    learned embedding independent of the guess.
    """
    return [np.ascontiguousarray(grid)] + [np.ascontiguousarray(np.flip(grid, axes))
                                           for axes in ((0, 1), (0, 2), (1, 2))]


def _mesh_geometry(vertices: np.ndarray, faces: np.ndarray):
    """Faces wound outwards, their doubled-area normals and the enclosed volume."""
    v = np.asarray(vertices, float)
    f = np.asarray(faces, np.int64)
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    signed = np.einsum('ij,ij->i', a, np.cross(b, c))
    if signed.sum() < 0:
        f = f[:, ::-1]
        a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
        signed = -signed
    cross = np.cross(b - a, c - a)
    volume = signed.sum() / 6.0
    centroid = (signed[:, None] * (a + b + c)).sum(axis=0) / (24.0 * volume)
    return v, f, cross, volume, centroid


def form_features(mask: np.ndarray, spacing: Spacing,
                  vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Overall form, free of size and pose.

    Returns
    -------
    ndarray
        ``FORM_FEATURES``: elongation 1 - a2/a1 and flatness 1 - a3/a2 of the
        volume's principal spreads a1 >= a2 >= a3; sphericity
        pi^(1/3) (6V)^(2/3) / A of the surface (1 for a ball); solidity V over
        the volume of the convex hull (1 for a convex cell).
    """
    _c, _axes, spread = principal_axes(mask, spacing)
    v, _f, cross, volume, _centroid = _mesh_geometry(vertices, faces)
    area = 0.5 * np.linalg.norm(cross, axis=1).sum()
    sphericity = np.pi ** (1 / 3) * (6 * volume) ** (2 / 3) / area
    solidity = volume / ConvexHull(v).volume
    return np.array([1 - spread[1] / spread[0], 1 - spread[2] / spread[1],
                     sphericity, solidity])


# ======================================================================
# Apico-basal polarity along the tissue normal
# ======================================================================

def tissue_up(positions_um: np.ndarray, radius_um: float = 100.0,
              toward: Sequence[float] = (1.0, 0.0, 0.0), min_cells: int = 8) -> np.ndarray:
    """The local normal of the cell layer at every cell, signed towards *toward*.

    The plane through the cells within *radius_um* (at least *min_cells*
    nearest): its normal is the direction in which they spread least.  Signed
    towards *toward* -- the side of the tissue surface, e.g. (1, 0, 0) for
    higher z -- it is the cell's "up".

    Parameters
    ----------
    positions_um : ndarray
        (n, 3) cell centroids (z, y, x) in um.
    radius_um : float
        Neighbourhood of the plane fit: larger than the layer's thickness,
        smaller than the distance over which the tissue surface bends.
    toward : sequence of float
        (z, y, x) direction of the tissue surface, roughly.

    Returns
    -------
    ndarray
        (n, 3) unit vectors (z, y, x).
    """
    positions = np.asarray(positions_um, float)
    toward = np.asarray(toward, float) / np.linalg.norm(toward)
    tree = cKDTree(positions)
    k = min(min_cells, len(positions))
    up = np.empty_like(positions)
    for i, p in enumerate(positions):
        near = tree.query_ball_point(p, radius_um)
        if len(near) < k:
            near = tree.query(p, k=k)[1]
        offsets = positions[np.atleast_1d(near)] - positions[np.atleast_1d(near)].mean(axis=0)
        if len(offsets) < 3:
            normal = toward
        else:
            normal = np.linalg.eigh(offsets.T @ offsets)[1][:, 0]
        up[i] = normal if normal @ toward >= 0 else -normal
    return up / np.linalg.norm(up, axis=1, keepdims=True)


def height_extent(mask: np.ndarray, spacing: Spacing, up: Sequence[float]
                  ) -> Tuple[float, float]:
    """Heights (um) of the cell's bottom and top along *up*, from its centroid.

    Measured to the voxel faces -- half a voxel beyond the outermost voxel
    centres, where :func:`signed_distance` puts the surface.

    Returns
    -------
    low, high
        Bottom (negative) and top (positive) height.
    """
    up = np.asarray(up, float) / np.linalg.norm(up)
    points = _voxel_points(mask, spacing)
    height = (points - points.mean(axis=0)) @ up
    half_voxel = 0.5 * float(np.sum(np.abs(up) * np.asarray(spacing, float)))
    return float(height.min() - half_voxel), float(height.max() + half_voxel)


def cell_polarity(mask: np.ndarray, spacing: Spacing, up: Sequence[float],
                  nucleus: Optional[np.ndarray] = None) -> np.ndarray:
    """How a cell is built along the tissue's "up" (:func:`tissue_up`).

    Heights are measured along *up* from the cell's centroid; the base is the
    lowest quarter of the cell's height, the apex the highest.

    Parameters
    ----------
    mask : ndarray
        Binary cell mask (z, y, x).
    spacing : sequence of float
        Its voxel size (z, y, x) in um.
    up : sequence of float
        (z, y, x) direction towards the tissue surface.
    nucleus : ndarray, optional
        The cell's nucleus, a binary mask on the same grid.

    Returns
    -------
    ndarray
        ``POLARITY_FEATURES``: the volume above mid-height over the volume
        below (< 1: bottom-heavy); the lateral spread (RMS distance from the
        slab's own axis) of the base and of the apex over that of the whole
        cell, and apex over base (taper: < 1 narrows upwards); the angle of
        the cell's shortest axis from *up* (0: lying flat on the layer); the
        nucleus's height in the cell (0 base, 1 apex) and its sideways offset
        from the cell's axis over the cell's lateral spread (NaN without a
        nucleus).
    """
    up = np.asarray(up, float) / np.linalg.norm(up)
    points = _voxel_points(mask, spacing)
    centroid = points.mean(axis=0)
    offsets = points - centroid
    height = offsets @ up
    lateral = offsets - np.outer(height, up)
    low, high = height.min(), height.max()
    mid = (low + high) / 2

    def weight(selected):
        return selected.sum() + 0.5 * np.isclose(height, mid).sum()

    balance = weight(height > mid + 1e-9) / max(weight(height < mid - 1e-9), 1)

    def spread(selected):
        part = lateral[selected]
        return np.sqrt(np.mean(np.sum((part - part.mean(axis=0)) ** 2, axis=1)))

    whole = spread(np.ones(len(height), bool))
    quarter = (high - low) / 4
    base = spread(height <= low + quarter) / whole
    apex = spread(height >= high - quarter) / whole
    _c, axes, _s = principal_axes(mask, spacing)
    tilt = float(np.arccos(np.clip(abs(axes[:, 2] @ up), 0, 1)))

    nucleus_height = nucleus_lateral = np.nan
    if nucleus is not None and np.count_nonzero(nucleus):
        n_offset = _voxel_points(nucleus, spacing).mean(axis=0) - centroid
        n_height = n_offset @ up
        nucleus_height = (n_height - low) / (high - low) if high > low else np.nan
        nucleus_lateral = np.linalg.norm(n_offset - n_height * up) / whole
    return np.array([balance, base, apex, apex / base, tilt, nucleus_height, nucleus_lateral])


# ======================================================================
# Spherical harmonics
# ======================================================================

def _complex_sh(l: int, m: int, polar: np.ndarray, azimuth: np.ndarray) -> np.ndarray:
    """Y_l^m (m >= 0), orthonormal on the sphere, for either scipy API."""
    try:
        from scipy.special import sph_harm_y
        return sph_harm_y(l, m, polar, azimuth)
    except ImportError:
        from scipy.special import sph_harm
        return sph_harm(m, l, azimuth, polar)


def real_sh_basis(degree: int, polar: np.ndarray, azimuth: np.ndarray) -> np.ndarray:
    """Real orthonormal spherical harmonics up to *degree*.

    Returns
    -------
    ndarray
        (n, (degree + 1)^2); columns by degree l, then m = -l .. l.  Any
        rotation mixes the columns of one degree orthogonally, so the norm of
        a degree's coefficients is rotation invariant.
    """
    columns = []
    for l in range(degree + 1):
        ylm = [_complex_sh(l, m, polar, azimuth) for m in range(l + 1)]
        columns += [np.sqrt(2) * ylm[-m].imag for m in range(-l, 0)]
        columns.append(ylm[0].real)
        columns += [np.sqrt(2) * ylm[m].real for m in range(1, l + 1)]
    return np.stack(columns, axis=1)


def _directions(offsets: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    r = np.linalg.norm(offsets, axis=1)
    safe = np.where(r > 1e-12, r, 1e-12)
    z, y, x = offsets.T
    return r, np.arccos(np.clip(z / safe, -1, 1)), np.arctan2(y, x)


def _winding_number(v: np.ndarray, f: np.ndarray, point: np.ndarray) -> float:
    """How often the outward-wound surface wraps *point*: 1 inside, 0 outside.

    The exact solid angle of every triangle (Van Oosterom & Strackee 1983),
    summed and over 4 pi -- reliable also for a point close to the surface.
    """
    a, b, c = (v[f[:, k]] - point for k in range(3))
    la, lb, lc = (np.linalg.norm(x, axis=1) for x in (a, b, c))
    numerator = np.einsum('ij,ij->i', a, np.cross(b, c))
    denominator = (la * lb * lc + np.einsum('ij,ij->i', a, b) * lc
                   + np.einsum('ij,ij->i', a, c) * lb + np.einsum('ij,ij->i', b, c) * la)
    return float(np.sum(2 * np.arctan2(numerator, denominator)) / (4 * np.pi))


# Penalty on the surface gradient of the fitted radius, per unit of the Gram
# matrix's mean diagonal: where the vertices leave directions unsampled it keeps
# the radial function smooth instead of swinging between them; on well-sampled
# NA13 cells it moves the amplitudes by 0.03% (degree 1) to 1% (degree 10)
SPHARM_SMOOTHING = 1e-4


def spharm_invariants(vertices: np.ndarray, faces: np.ndarray, degree: int = 10
                      ) -> Tuple[np.ndarray, float]:
    """Per-degree SPHARM amplitudes of the surface's radial function.

    The radius from the volume centroid is fitted as r(theta, phi) by
    weighted least squares, each vertex weighted by the solid angle its patch
    of surface subtends, so the fit does not follow how densely the mesher
    placed vertices.  Where the vertices leave directions unsampled -- the
    centroid close to a wall, whose few vertices span a wide angle -- the fit
    is held smooth (``SPHARM_SMOOTHING``) instead of swinging far outside the
    cell between the vertices it follows.

    Returns
    -------
    amplitudes : ndarray
        (degree,): for l = 1 .. degree the norm of the degree-l coefficients
        over the degree-0 one -- invariant to position, rotation and size
        (0 for a ball; degree 2 carries the ellipsoidal part).  NaN when the
        centroid lies outside the cell (a crescent, a ring, a cell in
        pieces): a cone of directions then meets no surface, and there is no
        radial function to describe.
    residual : float
        Weighted RMS misfit of the radial function at the vertices relative
        to the mean radius.  A radial function describes only star-shaped
        cells; a cell whose surface a ray from the centroid crosses more than
        once (folds, processes bent back, rings) fits badly, and its
        amplitudes say little.
    """
    v, f, cross, _volume, centroid = _mesh_geometry(vertices, faces)
    n = len(v)
    vertex_area = np.bincount(f.ravel(), np.repeat(np.linalg.norm(cross, axis=1) / 6.0, 3),
                              minlength=n)
    normals = np.zeros_like(v)
    for k in range(3):
        np.add.at(normals, f[:, k], cross)
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)

    offsets = v - centroid
    r, polar, azimuth = _directions(offsets)
    unit = offsets / np.maximum(r, 1e-12)[:, None]
    weights = vertex_area * np.abs(np.einsum('ij,ij->i', normals, unit)) / np.maximum(r, 1e-12) ** 2

    basis = real_sh_basis(degree, polar, azimuth)
    gram = basis.T @ (weights[:, None] * basis)
    degrees = np.repeat(np.arange(degree + 1), 2 * np.arange(degree + 1) + 1)
    penalty = (np.trace(gram) / gram.shape[0]
               * (1e-8 + SPHARM_SMOOTHING * degrees * (degrees + 1)))
    coeffs = np.linalg.solve(gram + np.diag(penalty), basis.T @ (weights * r))

    norms = np.array([np.linalg.norm(coeffs[l * l:(l + 1) ** 2]) for l in range(degree + 1)])
    amplitudes = norms[1:] / norms[0]
    if _winding_number(v, f, centroid) < 0.5:
        amplitudes = np.full(degree, np.nan)
    misfit = r - basis @ coeffs
    residual = np.sqrt(np.sum(weights * misfit ** 2) / weights.sum())
    residual /= np.sum(weights * r) / weights.sum()
    return amplitudes, float(residual)


# ======================================================================
# 3D Zernike invariants (Novotni & Klein 2003)
# ======================================================================

def zernike_pairs(order: int) -> List[Tuple[int, int]]:
    """The (n, l) of the 3D Zernike invariants up to *order*: n - l even.

    (1, 1) is left out: it is the first moment, zero for every cell once the
    cell is centred on its centroid.
    """
    return [(n, l) for n in range(order + 1) for l in range(n % 2, n + 1, 2)
            if (n, l) != (1, 1)]


def zernike_invariants(mask: np.ndarray, spacing: Spacing, order: int = 10) -> np.ndarray:
    """Rotation-invariant 3D Zernike descriptors of the cell volume.

    The voxel centres, in um, are centred on the centroid and scaled into the
    unit ball by the mean distance of the farthest 0.5% of them -- not by the
    single farthest voxel, which jumps with the voxelization (turning a cell
    moved it by 1.4% and the descriptors by 4%); the few voxels beyond lie
    within a percent or two of the sphere.  The descriptors are thus free of
    position and size, and the norm over m of the moments of each (n, l) is
    free of rotation.

    Returns
    -------
    ndarray
        One value per (n, l) of :func:`zernike_pairs`.
    """
    points = _voxel_points(mask, spacing)
    offsets = points - points.mean(axis=0)
    r, polar, azimuth = _directions(offsets)
    radius = np.sort(r)[-max(3, len(r) // 200):].mean()
    rho = r / radius
    weight = float(np.prod(spacing)) / radius ** 3      # voxel volume, unit ball
    basis = real_sh_basis(order, polar, azimuth)

    values = []
    for n, l in zernike_pairs(order):
        k = (n - l) // 2
        # Radial polynomial, orthonormal on [0, 1] with weight rho^2
        radial = np.sqrt(2 * n + 3) * rho ** l * eval_jacobi(k, 0.0, l + 0.5, 2 * rho ** 2 - 1)
        moments = basis[:, l * l:(l + 1) ** 2].T @ (radial * weight)
        values.append(np.linalg.norm(moments))
    return np.array(values)


# ======================================================================
# Surface curvature
# ======================================================================

def _adjacency(faces: np.ndarray, n: int) -> sparse.csr_matrix:
    i = np.concatenate([faces[:, 0], faces[:, 1], faces[:, 2]])
    j = np.concatenate([faces[:, 1], faces[:, 2], faces[:, 0]])
    a = sparse.coo_matrix((np.ones(len(i)), (i, j)), shape=(n, n)).tocsr()
    a = ((a + a.T) > 0).astype(float)
    return a.tocsr()


def _taubin(v: np.ndarray, adjacency: sparse.csr_matrix, iterations: int,
            lam: float = 0.5, mu: float = -0.53) -> np.ndarray:
    """Taubin smoothing: removes the voxel staircase, keeps the volume."""
    degree = np.asarray(adjacency.sum(axis=1)).ravel()
    average = sparse.diags(1.0 / np.maximum(degree, 1)) @ adjacency
    for _ in range(iterations):
        v = v + lam * (average @ v - v)
        v = v + mu * (average @ v - v)
    return v


def _weighted_quantile(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    order = np.argsort(values)
    cumulative = np.cumsum(weights[order])
    return float(np.interp(q * cumulative[-1], cumulative, values[order]))


def _vertex_areas_and_normals(v: np.ndarray, f: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    cross = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    area = np.bincount(f.ravel(), np.repeat(np.linalg.norm(cross, axis=1) / 6.0, 3),
                       minlength=len(v))
    normals = np.zeros_like(v)
    for k in range(3):
        np.add.at(normals, f[:, k], cross)
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    return np.maximum(area, 1e-12), normals


def local_curvatures(vertices: np.ndarray, faces: np.ndarray, scale_um: float = 1.0,
                     smoothing_iterations: int = 10
                     ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mean and Gaussian curvature at every vertex, read at about *scale_um*.

    The mesh is Taubin-smoothed first: the voxel staircase of a binary mask
    is not the cell's surface.  At each vertex a quadric height function is
    fitted, by weighted least squares, to the neighbours within a few
    *scale_um* (Gaussian weights of width *scale_um*, times their area) in
    the frame of the smoothed normal, and refitted twice with neighbours far
    off the patch down-weighted (Tukey): at an edge, each face keeps its own
    curvature.  Per-vertex discrete estimates (angle
    defects, cotangent Laplacian) are right on average but far too noisy on
    such meshes to tell a cap from a ridge.

    Returns
    -------
    mean : ndarray
        Mean curvature in 1/um, positive where the surface bulges outwards.
    gauss : ndarray
        Gaussian curvature in 1/um^2.
    area : ndarray
        Area of each vertex's patch in um^2 (a third of its faces).
    """
    v, f, _cross, _vol, _c = _mesh_geometry(vertices, faces)
    n = len(v)
    v = _taubin(v, _adjacency(f, n), smoothing_iterations)
    area, normals = _vertex_areas_and_normals(v, f)

    k = int(np.clip(np.ceil(np.pi * (2.5 * scale_um) ** 2 / area.mean()), 12, 96))
    dist, nbr = cKDTree(v).query(v, min(k, n))
    weights = np.exp(-0.5 * (dist / scale_um) ** 2) * area[nbr]
    normal = np.einsum('nk,nkj->nj', weights, normals[nbr])
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-12)
    helper = np.where(np.abs(normal[:, :1]) < 0.9, [[1.0, 0, 0]], [[0, 1.0, 0]])
    t1 = np.cross(normal, helper)
    t1 /= np.linalg.norm(t1, axis=1, keepdims=True)
    t2 = np.cross(normal, t1)

    d = v[nbr] - v[:, None, :]
    x = np.einsum('nkj,nj->nk', d, t1)
    y = np.einsum('nkj,nj->nk', d, t2)
    h = np.einsum('nkj,nj->nk', d, normal)
    design = np.stack([x * x, x * y, y * y, x, y, np.ones_like(x)], axis=-1)
    fit_weights = weights
    for _ in range(3):
        weighted = design * fit_weights[..., None]
        gram = np.einsum('nki,nkj->nij', weighted, design) + 1e-10 * np.eye(6)
        coef = np.linalg.solve(gram, np.einsum('nki,nk->ni', weighted, h)[..., None])[..., 0]
        # Robust refit (Tukey): neighbours far off the fitted patch -- the other
        # face across an edge -- lose their weight, so a flat face stays flat up
        # to its edge instead of taking on the edge's curvature
        residual = h - np.einsum('nki,ni->nk', design, coef)
        scale = 1.4826 * np.median(np.abs(residual), axis=1, keepdims=True)
        u = residual / (4.685 * np.maximum(scale, 0.02 * scale_um))
        fit_weights = weights * np.where(np.abs(u) < 1, (1 - u ** 2) ** 2, 0.0)
    a, b, c, hx, hy = coef[:, :5].T

    # Monge patch h(x, y) at the origin; h runs along the outward normal, so a
    # bulge has negative second derivatives -- flip the sign of H
    g = 1 + hx ** 2 + hy ** 2
    mean = -((1 + hy ** 2) * a - hx * hy * b + (1 + hx ** 2) * c) / g ** 1.5
    gauss = (4 * a * c - b * b) / g ** 2
    return mean, gauss, area


def surface_curvature(vertices: np.ndarray, faces: np.ndarray, scale_um: float = 1.0,
                      smoothing_iterations: int = 10) -> np.ndarray:
    """Mean curvature and shape index of the surface, by area and free of size.

    From the principal curvatures k1 >= k2 of :func:`local_curvatures`:
    Koenderink's shape index S = 2/pi atan((k1 + k2) / (k1 - k2)) (cup -1,
    saddle 0, cylinder 1/2, ball 1) and curvedness C = sqrt((k1^2 + k2^2) / 2).
    Curvatures are multiplied by the radius of the ball of equal area,
    sqrt(A / 4 pi): a ball has H = 1 whatever its size.

    Returns
    -------
    ndarray
        ``CURVATURE_FEATURES``: area-weighted mean, std, 10th and 90th
        percentile of H; median and 90th percentile of C; the area fractions
        of flat patches (C below 0.3 of a ball's: flatter than a ball three
        times the cell's size), and of the curved rest by shape index: cups
        (S < -5/8), ruts, saddles (|S| < 3/8), ridges and caps (S > 5/8).
    """
    mean, gauss, area = local_curvatures(vertices, faces, scale_um, smoothing_iterations)
    root = np.sqrt(np.maximum(mean ** 2 - gauss, 0.0))
    k1, k2 = mean + root, mean - root
    shape_index = (2 / np.pi) * np.arctan2(k1 + k2, k1 - k2)
    radius = np.sqrt(area.sum() / (4 * np.pi))
    h = mean * radius
    curvedness = np.sqrt((k1 ** 2 + k2 ** 2) / 2) * radius

    w = area / area.sum()
    h_mean = float(np.sum(w * h))
    classes = np.digitize(shape_index, _SHAPE_INDEX_EDGES) + 1
    classes[curvedness < _FLAT_CURVEDNESS] = 0
    fractions = np.bincount(classes, weights=w, minlength=6)
    return np.array([
        h_mean, float(np.sqrt(np.sum(w * (h - h_mean) ** 2))),
        _weighted_quantile(h, w, 0.10), _weighted_quantile(h, w, 0.90),
        _weighted_quantile(curvedness, w, 0.50), _weighted_quantile(curvedness, w, 0.90),
        *fractions])


def isotropic_shape(mask: np.ndarray, spacing: Spacing, target: float,
                    smooth_sigma: float = 0.0) -> np.ndarray:
    """A cell mask on cubic voxels of *target* um, by shape-based interpolation.

    The signed distance (:func:`signed_distance`) is interpolated (cubic) to
    the cubic grid and the cell kept where it is negative: between two planes
    of a coarse Z step the outlines blend into each other.  A binary mask
    resampled as it is stands in 2 um terraces instead, which the surface
    features read as edges and extra area.  *smooth_sigma* (cubic voxels)
    smooths the distance, rounding the voxel corners.

    Returns
    -------
    ndarray
        uint8 mask over the input's extent, ``round(n * spacing / target)``
        voxels per axis.
    """
    inside = np.asarray(mask) > 0.5
    distance = signed_distance(np.pad(inside, 1), spacing)     # an outside all round
    shape = [max(1, int(round(n * s / target))) for n, s in zip(inside.shape, spacing)]
    # Centres of the cubic voxels in input voxels (the extents coincide), +1 for the pad
    axes = [(np.arange(m) + 0.5) * (n / m) - 0.5 + 1 for m, n in zip(shape, inside.shape)]
    values = ndimage.map_coordinates(distance, np.meshgrid(*axes, indexing='ij'),
                                     order=3, mode='nearest')
    if smooth_sigma > 0:
        values = ndimage.gaussian_filter(values, smooth_sigma)
    return (values < 0).astype(np.uint8)


# ======================================================================
# Processes: thickness spectrum and skeleton on a fine cubic grid
# ======================================================================

# Each pair of 26-neighbours once: the 13 offsets that follow (0, 0, 0)
_HALF_NEIGHBOURHOOD = np.array(
    [o for o in itertools.product((-1, 0, 1), repeat=3) if o > (0, 0, 0)]
)
# Taubin iterations along a skeleton before its lengths are read
_SKELETON_SMOOTHING = 10


def fine_step(spacing: Spacing) -> float:
    """The cubic voxel (um) the process features resample a cell to: half
    its finest axis, so that the native pixel is resolved."""
    return 0.5 * float(min(spacing))


def _fine_shape(
    mask: np.ndarray, spacing: Spacing, step_um: Optional[float]
) -> Tuple[np.ndarray, float]:
    """The cell cut to its box, resampled by its shape (:func:`isotropic_shape`)
    to cubic voxels of *step_um* (default :func:`fine_step`), with two voxels
    of background all round; and the step."""
    inside = np.asarray(mask) > 0.5
    found = np.argwhere(inside)
    if len(found) == 0:
        raise ValueError('empty mask')
    lo = np.maximum(found.min(axis=0) - 1, 0)
    hi = found.max(axis=0) + 2
    box = inside[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
    step = fine_step(spacing) if step_um is None else float(step_um)
    fine = np.pad(isotropic_shape(box, spacing, step) > 0, 2)
    if not fine.any():
        raise ValueError('empty mask on the fine grid')
    return fine, step


def _thickness(
    inside: np.ndarray, depth: np.ndarray, step: float, radii_um: Sequence[float]
) -> np.ndarray:
    """Share of *inside* that the opening with a ball of each radius removes.

    *depth* is the distance (voxels) of every voxel to the nearest voxel
    outside: the balls of radius r that fit are centred where it exceeds r,
    and their union -- the opening -- is what lies within r of a centre.
    """
    volume = np.count_nonzero(inside)
    shares = []
    for radius in np.asarray(radii_um, float) / step:
        centres = depth > radius
        if not centres.any():
            shares.append(1.0)
            continue
        # One voxel of slack: without it the discrete opening leaves a speckled
        # shell on smooth surfaces that is not thin at all
        reach = ndimage.distance_transform_edt(~centres)
        shares.append(np.count_nonzero(inside & (reach > radius + 1)) / volume)
    return np.array(shares)


def thickness_spectrum(
    mask: np.ndarray,
    spacing: Spacing,
    radii_um: Sequence[float] = THICKNESS_RADII_UM,
    step_um: Optional[float] = None,
) -> np.ndarray:
    """How much of a cell is thinner than 2 r across, for every radius r.

    A granulometry: the share of the cell's volume that the opening with a
    ball of radius r removes -- processes, flaps and tips less than 2 r
    across.  A ball is the same in every direction, so the spectrum does not
    depend on how the cell is turned; it is in um on purpose (a process is
    thin in um, whatever the cell's size).  It is read on the cell resampled
    by its shape (:func:`isotropic_shape`) to cubic voxels of half the finest
    image axis (:func:`fine_step`): the native pixel is resolved, and a
    coarse Z step blends between the planes instead of standing in slabs.

    Parameters
    ----------
    mask : ndarray
        Binary cell mask (z, y, x).
    spacing : sequence of float
        Its voxel size (z, y, x) in um.
    radii_um : sequence of float
        Radii of the opening balls in um.
    step_um : float, optional
        Edge of the cubic voxels in um (default :func:`fine_step`).

    Returns
    -------
    ndarray
        One share per radius, in [0, 1]: ``THICKNESS_FEATURES`` for the
        default radii.

    Raises
    ------
    ValueError
        An empty mask.
    """
    inside, step = _fine_shape(mask, spacing, step_um)
    return _thickness(inside, ndimage.distance_transform_edt(inside), step, radii_um)


class _Branches(NamedTuple):
    """A skeleton cut at its nodes: per voxel and per branch."""

    coords: np.ndarray       # (n, 3) skeleton voxels
    degree: np.ndarray       # 26-neighbours of each voxel in the skeleton
    root: np.ndarray         # the deepest voxel of each connected piece
    node: np.ndarray         # roots and junctions (three or more neighbours)
    label: np.ndarray        # branch of each voxel that is not a node
    ids: np.ndarray          # the branches
    length: np.ndarray       # their length in voxels, up to the nodes
    tips: np.ndarray         # their voxels with one neighbour
    n_nodes: np.ndarray      # node clusters they touch
    leaves: np.ndarray       # the node cluster a branch with one leaves
    node_depth: np.ndarray   # depth of the leaves cluster (its inscribed ball)


def _skeleton_graph(skeleton: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Voxels of a skeleton (away from the array's border) and its edges
    between 26-neighbours: coords, i, j."""
    coords = np.argwhere(skeleton)
    flat = np.ravel_multi_index(coords.T, skeleton.shape)       # sorted (C order)
    i, j = [], []
    for offset in _HALF_NEIGHBOURHOOD:
        target = np.ravel_multi_index((coords + offset).T, skeleton.shape)
        k = np.minimum(np.searchsorted(flat, target), len(flat) - 1)
        hit = flat[k] == target
        i.append(np.flatnonzero(hit))
        j.append(k[hit])
    return coords, np.concatenate(i), np.concatenate(j)


def _edge_lengths(coords: np.ndarray, i: np.ndarray, j: np.ndarray) -> np.ndarray:
    """Length (voxels) of every skeleton edge along the skeleton smoothed in
    place (Taubin): the voxel staircase of a thinned curve, not the curve,
    adds a tenth or more to the length of a path, the more the longer it
    runs through a thick body."""
    n = len(coords)
    adjacency = sparse.coo_matrix((np.ones(len(i)), (i, j)), shape=(n, n))
    adjacency = ((adjacency + adjacency.T) > 0).astype(float).tocsr()
    smooth = _taubin(coords.astype(float), adjacency, _SKELETON_SMOOTHING)
    return np.linalg.norm(smooth[i] - smooth[j], axis=1)


def _components(n: int, i: np.ndarray, j: np.ndarray, keep: np.ndarray) -> np.ndarray:
    """Connected component of every vertex of the graph on the edges *keep*."""
    graph = sparse.coo_matrix(
        (np.ones(np.count_nonzero(keep)), (i[keep], j[keep])), shape=(n, n)
    )
    return connected_components(graph, directed=False)[1]


def _branches(skeleton: np.ndarray, depth: np.ndarray) -> Optional[_Branches]:
    """The branches of a skeleton between its nodes (None when it is empty).

    Nodes are the junctions and the root of every connected piece -- its
    deepest voxel, the centre of the largest ball inside the cell -- so a
    process leaving the body is a branch of its own even where no other
    process meets it.
    """
    coords, i, j = _skeleton_graph(skeleton)
    n = len(coords)
    if n == 0:
        return None
    w = _edge_lengths(coords, i, j)
    degree = np.bincount(np.r_[i, j], minlength=n)
    d = depth[tuple(coords.T)]
    piece = _components(n, i, j, np.ones(len(i), bool))
    order = np.lexsort((-d, piece))               # by piece, deepest first
    first = np.r_[True, piece[order][1:] != piece[order][:-1]]
    root = np.zeros(n, bool)
    root[order[first]] = True
    node = root | (degree >= 3)

    inner = ~node[i] & ~node[j]
    label = _components(n, i, j, inner)
    cluster = _components(n, i, j, node[i] & node[j])
    touch = node[i] != node[j]
    path_end = np.where(node[i], j, i)[touch]
    node_end = np.where(node[i], i, j)[touch]
    length = np.bincount(label[i[inner]], w[inner], minlength=n) + np.bincount(
        label[path_end], w[touch], minlength=n
    )
    tips = np.bincount(label[~node & (degree == 1)], minlength=n)
    pairs = np.c_[label[path_end], cluster[node_end]].astype(np.int64)
    pairs = np.unique(pairs, axis=0)          # every branch with each node it touches
    n_nodes = np.bincount(pairs[:, 0], minlength=n)
    leaves = np.zeros(n, np.int64)
    leaves[pairs[:, 0]] = pairs[:, 1]
    cluster_depth = np.zeros(n)
    np.maximum.at(cluster_depth, cluster[node], d[node])
    ids = np.unique(label[~node])
    return _Branches(coords, degree, root, node, label, ids, length[ids], tips[ids],
                     n_nodes[ids], leaves[ids], cluster_depth[leaves[ids]])


def _thinned(skeleton: np.ndarray) -> np.ndarray:
    """*skeleton* thinned again (Lee), within its own box."""
    found = np.argwhere(skeleton)
    if len(found) == 0:
        return skeleton
    lo = np.maximum(found.min(axis=0) - 1, 0)
    box = tuple(slice(a, b) for a, b in zip(lo, found.max(axis=0) + 2))
    out = np.zeros_like(skeleton)
    out[box] = skeletonize(skeleton[box]) > 0
    return out


def _skeleton_row(
    inside: np.ndarray, depth: np.ndarray, step: float, min_reach_um: float
) -> np.ndarray:
    """``SKELETON_FEATURES`` of a cell on the fine grid (see
    :func:`skeleton_features`)."""
    skeleton = skeletonize(inside) > 0
    min_reach = min_reach_um / step
    parts = _branches(skeleton, depth)
    # Spurs -- branches from a tip that end within min_reach of the ball
    # inscribed at the node they leave: bumps of the surface, not processes --
    # are cut, and the rest thinned again, until none is left
    while parts is not None:
        spur = ((parts.tips == 1) & (parts.n_nodes == 1)
                & (parts.length - parts.node_depth < min_reach))
        if not spur.any():
            break
        cut = ~parts.node & np.isin(parts.label, parts.ids[spur])
        skeleton[tuple(parts.coords[cut].T)] = False
        skeleton = _thinned(skeleton)
        parts = _branches(skeleton, depth)
    if parts is None or len(parts.ids) == 0:
        return np.zeros(len(SKELETON_FEATURES))
    r_eq = np.cbrt(3 * np.count_nonzero(inside) / (4 * np.pi))    # voxels
    endpoints = np.count_nonzero((parts.degree == 1) & ~parts.root)
    return np.array([endpoints, len(parts.ids), parts.length.sum() / r_eq,
                     parts.length.max() / r_eq], float)


def skeleton_features(
    mask: np.ndarray,
    spacing: Spacing,
    step_um: Optional[float] = None,
    min_reach_um: float = 1.0,
) -> np.ndarray:
    """The branches of a cell's skeleton: how many processes it has and how far
    they reach.

    The skeleton is the cell thinned to curves (Lee) on the fine grid of
    :func:`thickness_spectrum`, rooted at the deepest voxel of each piece --
    the centre of the cell body -- and cut into branches at the root and the
    junctions.  A branch from a tip that ends less than *min_reach_um* beyond
    the ball inscribed at the node it leaves is a bump of the surface, not a
    process: it is pruned, and pruning repeats until none is left.  A compact
    cell (ball, ellipsoid) thus has no branches at all.

    Parameters
    ----------
    mask : ndarray
        Binary cell mask (z, y, x).
    spacing : sequence of float
        Its voxel size (z, y, x) in um.
    step_um : float, optional
        Edge of the cubic voxels in um (default :func:`fine_step`).
    min_reach_um : float
        How far a branch must reach beyond the inscribed ball where it starts.

    Returns
    -------
    ndarray
        ``SKELETON_FEATURES``: the endpoints (tips; the root is none), the
        branches -- with the loops of a cell that has holes through it --,
        their total length and the longest one, lengths along the skeleton
        smoothed of its voxel staircase and over the radius of the ball of
        equal volume, free of size.
    """
    inside, step = _fine_shape(mask, spacing, step_um)
    return _skeleton_row(inside, ndimage.distance_transform_edt(inside), step,
                         min_reach_um)


def process_features(
    mask: np.ndarray,
    spacing: Spacing,
    step_um: Optional[float] = None,
    min_reach_um: float = 1.0,
) -> np.ndarray:
    """``PROCESS_FEATURES`` of a cell: :func:`thickness_spectrum` (default
    radii) and :func:`skeleton_features`, from one resampling.

    Returns
    -------
    ndarray
        The shares thinner than 1, 2, 3, 4 and 6 um across, then endpoints,
        branches, total and longest branch length over the equivalent radius.
    """
    inside, step = _fine_shape(mask, spacing, step_um)
    depth = ndimage.distance_transform_edt(inside)
    return np.concatenate([_thickness(inside, depth, step, THICKNESS_RADII_UM),
                           _skeleton_row(inside, depth, step, min_reach_um)])
