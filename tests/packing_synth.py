"""
tests/packing_synth.py
Synthetic lining tissues for the packing tests (src/tissue_packing.py).

Cells sit on a lattice in a layer of slab-shaped cells.  Each cell either
*fills* its territory -- the part of the layer nearer its seed than any other,
shrunk by a gap -- or is an ellipse of its own at the same seed, with the area,
elongation and orientation of another cell's filled shape: the spread of the
shapes is kept, their link to the own territory is lost.  The layer is flat,
tilted about the y axis, or bent into a roof (two planes meeting along a ridge
parallel to y).  Frames: um, (z, y, x); voxel centre index i sits at
i * spacing.  In the layer, s runs along x (before any tilt) and t along y.
"""

from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple

import numpy as np
from scipy.spatial import cKDTree

SPACING = (2.0, 0.5, 0.5)
RASTER_UM = 0.25            # the layer's raster for drawing cells, finer than the image
HEIGHT_STEP_UM = 0.5
_TIE_BREAK = np.array([0.0123, 0.0371])     # seeds off the raster's symmetry lines


def lattice(width_um: float, depth_um: float, step_um: float, kind: str = "hex",
            aspect: float = 1.0, rotation_deg: float = 0.0, jitter: float = 0.0,
            seed: int = 0) -> np.ndarray:
    """Seeds (n, 2) as (s, t) in um inside [0, width] x [0, depth].

    ``hex``: rows of points *step_um* apart, every other row shifted by half a
    step; ``rect``: *step_um* along s and *step_um* / *aspect* along t.  The
    lattice is turned by *rotation_deg* about the centre of the domain and
    every point moved by a normal jitter of *jitter* steps.
    """
    reach = 1.5 * max(width_um, depth_um)
    if kind == "hex":
        rows = np.arange(-reach, reach, step_um * np.sqrt(3) / 2)
        columns = np.arange(-reach, reach, step_um)
        s = columns[None, :] + (np.arange(len(rows)) % 2)[:, None] * step_um / 2
        t = np.broadcast_to(rows[:, None], s.shape)
    elif kind == "rect":
        s, t = np.meshgrid(np.arange(-reach, reach, step_um) + step_um / 2,
                           np.arange(-reach, reach, step_um / aspect) + step_um / aspect / 2)
    else:
        raise ValueError(kind)
    angle = np.radians(rotation_deg)
    turn = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    points = np.column_stack([s.ravel(), t.ravel()]) @ turn.T
    points = points + [width_um / 2, depth_um / 2] + _TIE_BREAK
    points = points + np.random.default_rng(seed).normal(0.0, jitter * step_um, points.shape)
    inside = ((points[:, 0] > 0) & (points[:, 0] < width_um)
              & (points[:, 1] > 0) & (points[:, 1] < depth_um))
    return points[inside]


def layer_raster(width_um: float, depth_um: float) -> np.ndarray:
    """(m, 2) centres (s, t) of the raster points of the domain, row by row."""
    s = (np.arange(int(round(width_um / RASTER_UM))) + 0.5) * RASTER_UM
    t = (np.arange(int(round(depth_um / RASTER_UM))) + 0.5) * RASTER_UM
    grid_s, grid_t = np.meshgrid(s, t)
    return np.column_stack([grid_s.ravel(), grid_t.ravel()])


def voronoi(points: np.ndarray, seeds: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Owner seed of every point and its distance to the owner's territory
    boundary (the nearest bisector with another seed)."""
    k = min(7, len(seeds))
    _d, near = cKDTree(seeds).query(points, k=k)
    near = np.asarray(near).reshape(len(points), k)
    own = near[:, 0]
    if k == 1:
        return own, np.full(len(points), np.inf)
    p1, pj = seeds[own], seeds[near[:, 1:]]
    excess = (np.sum((points[:, None] - pj) ** 2, axis=-1)
              - np.sum((points - p1) ** 2, axis=-1)[:, None])
    return own, (excess / (2 * np.linalg.norm(pj - p1[:, None], axis=-1))).min(axis=1)


def moments(points: np.ndarray) -> Tuple[float, float]:
    """Anisotropy 1 - sqrt(l2/l1) of the second moments of a point set in the
    layer and the orientation of its long axis (radians in [0, pi), from s
    towards t)."""
    values, vectors = np.linalg.eigh(np.cov(np.asarray(points, float).T))
    major = vectors[:, 1]
    return (1.0 - np.sqrt(max(values[0], 0.0) / values[1]),
            float(np.arctan2(major[1], major[0]) % np.pi))


def _frames(layer: str, tilt_deg: float) -> Tuple[np.ndarray, ...]:
    """In-layer direction of s and normal (z, y, x), left and right of the ridge."""
    alpha = 0.0 if layer == "flat" else np.radians(tilt_deg)
    if layer not in ("flat", "tilted", "roof"):
        raise ValueError(layer)
    d_left = np.array([np.sin(alpha), 0.0, np.cos(alpha)])
    n_left = np.array([np.cos(alpha), 0.0, -np.sin(alpha)])
    if layer != "roof":
        return d_left, n_left, d_left, n_left
    return d_left, n_left, np.array([-np.sin(alpha), 0.0, np.cos(alpha)]), \
        np.array([np.cos(alpha), 0.0, np.sin(alpha)])


def _embed(st: np.ndarray, h: np.ndarray, layer: str, tilt_deg: float, ridge_s: float
           ) -> Tuple[np.ndarray, np.ndarray]:
    """3D points (z, y, x) of layer points (s, t) at heights h along the
    normal, and the normal at each point."""
    d_left, n_left, d_right, n_right = _frames(layer, tilt_deg)
    s, t = st[:, 0], st[:, 1]
    ridge = ridge_s if np.isfinite(ridge_s) else 0.0
    right = (s > ridge_s)[:, None]
    along = np.where(right, ridge * d_left + (s - ridge)[:, None] * d_right, s[:, None] * d_left)
    normal = np.where(right, n_right, n_left)
    return along + t[:, None] * np.array([0.0, 1.0, 0.0]) + h[:, None] * normal, normal


def _unembed(points: np.ndarray, layer: str, tilt_deg: float, ridge_s: float
             ) -> Tuple[np.ndarray, np.ndarray]:
    """Layer coordinates (s, t) and height h of 3D points (z, y, x)."""
    d_left, n_left, d_right, n_right = _frames(layer, tilt_deg)
    s_left = points @ d_left
    rest = points - ridge_s * d_left if np.isfinite(ridge_s) else points
    right = s_left > ridge_s
    s = np.where(right, ridge_s + rest @ d_right, s_left)
    h = np.where(right, rest @ n_right, points @ n_left)
    return np.column_stack([s, points[:, 1]]), h


def draw_cells(regions: Sequence[np.ndarray], seeds_st: np.ndarray, thickness_um: float = 6.0,
               layer: str = "flat", tilt_deg: float = 0.0, ridge_s: float = np.inf,
               spacing: Sequence[float] = SPACING) -> Dict:
    """Slab cells of the given layer regions, each *thickness_um* thick about
    the layer: the voxels whose centres fall in a region (arrays of (s, t)
    raster points of :func:`layer_raster`) within half the thickness.

    Returns
    -------
    dict
        ``cell_voxels`` (list of (k, 3) int voxel indices), ``seeds_um``
        (n, 3), ``normals`` (n, 3) at the seeds, ``volume_shape`` and
        ``spacing``.
    """
    spacing = np.asarray(spacing, float)
    half = thickness_um / 2
    voxels = []
    for region in regions:
        region = np.asarray(region, float)
        cells = np.unique(np.floor(region / RASTER_UM).astype(np.int64), axis=0)
        corners = np.array([[s, t] for s in (region[:, 0].min(), region[:, 0].max())
                            for t in (region[:, 1].min(), region[:, 1].max())])
        box, _n = _embed(np.repeat(corners, 2, axis=0), np.tile([-half, half], 4), layer,
                         tilt_deg, ridge_s)
        first = np.floor(box.min(axis=0) / spacing).astype(int) - 1
        last = np.ceil(box.max(axis=0) / spacing).astype(int) + 1
        grid = np.stack(np.meshgrid(*[np.arange(a, b + 1) for a, b in zip(first, last)],
                                    indexing="ij"), axis=-1).reshape(-1, 3)
        st, h = _unembed(grid * spacing, layer, tilt_deg, ridge_s)
        key = np.floor(st / RASTER_UM).astype(np.int64)
        width = int(max(cells[:, 0].max(), key[:, 0].max()) + 2)
        inside = np.isin(key[:, 1] * width + key[:, 0], cells[:, 1] * width + cells[:, 0])
        voxels.append(grid[inside & (np.abs(h) <= half)].astype(np.int64))
    seeds_st = np.asarray(seeds_st, float)
    seed_points, normals = _embed(seeds_st, np.zeros(len(seeds_st)), layer, tilt_deg, ridge_s)
    low = np.min([v.min(axis=0) for v in voxels if len(v)], axis=0) - 2
    voxels = [v - low for v in voxels]
    shape = tuple(int(m) for m in np.max([v.max(axis=0) for v in voxels if len(v)], axis=0) + 3)
    return {"cell_voxels": voxels, "seeds_um": seed_points - low * spacing,
            "normals": np.array(normals, float), "volume_shape": shape,
            "spacing": tuple(spacing)}


def synthetic_lining(kind: str = "filled", width_um: float = 300.0, depth_um: float = 300.0,
                     step_um: float = 15.0, lattice_kind: str = "hex", aspect: float = 1.0,
                     rotation_deg: float = 0.0, jitter: float = 0.25, gap_um: float = 1.0,
                     thickness_um: float = 6.0, share_filled: float = 0.5,
                     layer: str = "flat", tilt_deg: float = 0.0, seed: int = 0,
                     seeds_st: Optional[np.ndarray] = None) -> Dict:
    """A lining of slab cells and their seeds.

    Parameters
    ----------
    kind : str
        ``filled`` (every cell fills its territory less half the gap on each
        side), ``random`` (every cell an ellipse at its seed with another
        cell's filled area, anisotropy and orientation) or ``mix`` (each cell
        filled with probability *share_filled*).
    layer : str
        ``flat``, ``tilted`` (by *tilt_deg* about y) or ``roof`` (two planes
        tilted by +-*tilt_deg*, meeting at the middle of s).
    seeds_st : ndarray, optional
        (n, 2) seeds in the layer instead of a lattice.

    Returns
    -------
    dict
        The keys of :func:`draw_cells` and ``filled`` (n,) bool,
        ``territory_area_um2`` (n,) of the true territories in the layer,
        ``interior`` (n,) bool -- the true territory stays off the edge of
        the domain --, ``seeds_st`` (n, 2) and ``shape_st`` (n, 3): area,
        anisotropy and orientation of every cell as drawn in the layer.
    """
    rng = np.random.default_rng(seed)
    if seeds_st is None:
        seeds_st = lattice(width_um, depth_um, step_um, lattice_kind, aspect, rotation_deg,
                           jitter, seed)
    seeds_st = np.asarray(seeds_st, float)
    n = len(seeds_st)
    raster = layer_raster(width_um, depth_um)
    owner, boundary = voronoi(raster, seeds_st)
    on_rim = ((raster[:, 0] < RASTER_UM) | (raster[:, 0] > width_um - RASTER_UM)
              | (raster[:, 1] < RASTER_UM) | (raster[:, 1] > depth_um - RASTER_UM))
    interior = np.ones(n, bool)
    interior[np.unique(owner[on_rim])] = False

    regions = [raster[(owner == i) & (boundary > gap_um / 2)] for i in range(n)]
    drawn = [(len(r) * RASTER_UM ** 2, *moments(r)) for r in regions]
    filled = {"filled": np.ones(n, bool), "random": np.zeros(n, bool),
              "mix": rng.random(n) < share_filled}[kind]
    donor = rng.permutation(n)
    for i in np.flatnonzero(~filled):
        area, anisotropy, angle = drawn[donor[i]]
        a = np.sqrt(area / (np.pi * (1.0 - anisotropy)))
        b = a * (1.0 - anisotropy)
        near = raster[np.abs(raster - seeds_st[i]).max(axis=1) <= a + RASTER_UM]
        offset = near - seeds_st[i]
        along = offset @ [np.cos(angle), np.sin(angle)]
        across = offset @ [-np.sin(angle), np.cos(angle)]
        regions[i] = near[(along / a) ** 2 + (across / b) ** 2 <= 1.0]
    shapes = np.array([(len(r) * RASTER_UM ** 2, *moments(r)) for r in regions])

    cells = draw_cells(regions, seeds_st, thickness_um, layer, tilt_deg, ridge_s=width_um / 2)
    cells.update(filled=filled, territory_area_um2=np.bincount(owner, minlength=n) * RASTER_UM ** 2,
                 interior=interior, seeds_st=seeds_st, shape_st=shapes)
    return cells


def elongation(cells: Dict) -> np.ndarray:
    """3D elongation 1 - s2/s1 of every cell's voxels, as the pipeline's form
    features read it (:func:`shape_descriptors.principal_axes`)."""
    import shape_descriptors as sd

    out = []
    for voxels in cells["cell_voxels"]:
        first = voxels.min(axis=0)
        mask = np.zeros(voxels.max(axis=0) - first + 1, np.uint8)
        mask[tuple((voxels - first).T)] = 1
        _centroid, _axes, spread = sd.principal_axes(mask, cells["spacing"])
        out.append(1.0 - spread[1] / spread[0])
    return np.array(out)


def positions_xyz(cells: Dict) -> np.ndarray:
    """Seeds as (x, y, z) in um, the order of :mod:`shape_function`."""
    return np.asarray(cells["seeds_um"])[:, ::-1]


def shadow_area_um2(cells: Dict, index: int) -> float:
    """Area of the image-xy columns a cell's voxels occupy (its z shadow)."""
    voxels = cells["cell_voxels"][index]
    spacing = cells["spacing"]
    return len(np.unique(voxels[:, 1:], axis=0)) * spacing[1] * spacing[2]


def ellipse_region(semi_axes_um: Sequence[float], angle_deg: float,
                   centre_st: Sequence[float] = (30.0, 30.0)) -> np.ndarray:
    """(m, 2) layer points of an ellipse of *semi_axes_um* turned by *angle_deg*."""
    a, b = semi_axes_um
    angle = np.radians(angle_deg)
    raster = layer_raster(2 * centre_st[0], 2 * centre_st[1])
    offset = raster - np.asarray(centre_st, float)
    along = offset @ [np.cos(angle), np.sin(angle)]
    across = offset @ [-np.sin(angle), np.cos(angle)]
    return raster[(along / a) ** 2 + (across / b) ** 2 <= 1.0]
