"""Rows of nuclei from the tissue surface: the lining is row 1, the nuclei
right beneath it row 2, and so on -- in 3D, into folds and under overhangs.

Tissue is where the smoothed signal exceeds a threshold (a marker of the
very surface such as CD44, or the nuclei), plus the nuclei; gaps up to
*gap_um* wide are closed (a ball of half that radius).  The joint space is
the dark space connected to the top face of the stack -- into folds and the
pockets under overhangs, which have tissue above and below them, but not
into the dark below the tissue, which has tissue above and none below (deep
tissue is dim; it is no joint space).  Every nucleus and the joint space
take the space nearest to them, up to *contact_um*; touching territories
are neighbours, and a nucleus's row is its number of steps from the joint
space.  Nuclei on small pieces of tissue of their own (cells in the joint
space) and nuclei not reached have row 0.  Where the joint space reaches the
bottom face of the stack -- a column without any tissue: a gap in it, or
its edge -- the nuclei are counted from there too.  A nucleus that touches
such a gap column, or whose row comes through one, is flagged (*at_gap*),
for analyses to leave out.

All of it on a grid of about :data:`GRID_UM` -- the XY of the stack
coarsened: ample for contacts of micrometres, and fast.
"""

from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import numpy as np
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import shortest_path

from tissue_mask import THREADS, _sign, _smoothed_slices, label_centroids

try:
    import cc3d
    HAS_CC3D = True
except ImportError:
    HAS_CC3D = False
try:
    import edt
    HAS_EDT = True
except ImportError:
    HAS_EDT = False

GRID_UM = 1.0              # XY of the grid
CONTACT_UM = 5.0           # territories of nuclei and joint space reach this far
TERRITORY_UM = 25.0        # the tissue kept around a kept nucleus reaches this far
FREE_PIECE_UM3 = 10000.0   # a piece of tissue smaller than this lies free
SLAB_MARGIN_UM = 50.0      # some Y rows: computed with this much around them


@dataclass
class SurfaceRows:
    """Rows of the nuclei and the volumes they came from, on the grid.

    Attributes
    ----------
    ids, rows : np.ndarray
        The nuclei and their rows (0: free or not reached).
    at_gap : np.ndarray
        Whether each nucleus touches a gap column (the joint space down to
        the bottom face) or its row comes through one.
    joint, tissue : np.ndarray
        Joint space and closed tissue, bool, on the grid.
    factor : int
        Y and X of the stack per grid voxel.
    start : int
        Stack row of the grid's first Y row.
    nearest : np.ndarray or None
        Nearest nucleus of each grid voxel within :data:`TERRITORY_UM`.
    """

    ids: np.ndarray
    rows: np.ndarray
    at_gap: np.ndarray
    joint: np.ndarray
    tissue: np.ndarray
    factor: int
    start: int = 0
    nearest: Optional[np.ndarray] = None


def grid_factor(spacing_xy: float) -> int:
    """Stack voxels per grid voxel in Y and X: a grid of about :data:`GRID_UM`."""
    return max(1, int(round(GRID_UM / spacing_xy)))


def _coarse_signal(signal: np.ndarray, factor: int) -> np.ndarray:
    """Mean of every *factor* x *factor* block in XY (float32)."""
    nz, ny, nx = signal.shape
    gy, gx = -(-ny // factor), -(-nx // factor)
    out = np.empty((nz, gy, gx), np.float32)

    def fill(z: int) -> None:
        plane = np.pad(signal[z], ((0, gy * factor - ny), (0, gx * factor - nx)),
                       'edge').reshape(gy, factor, gx, factor)
        out[z] = plane.mean(axis=(1, 3), dtype=np.float32)

    with ThreadPoolExecutor(THREADS) as pool:
        list(pool.map(fill, range(nz)))
    return out


def _coarse_labels(labels: np.ndarray, factor: int) -> np.ndarray:
    """Every *factor*-th label in Y and X; a nucleus that falls between
    them at its centroid."""
    coarse = np.ascontiguousarray(labels[:, ::factor, ::factor])
    ids, centroids = label_centroids(labels)
    missing = np.setdiff1d(ids, np.unique(coarse))
    if missing.size:
        at = np.rint(centroids[np.searchsorted(ids, missing)]).astype(int)
        z, y, x = at[:, 0], at[:, 1] // factor, at[:, 2] // factor
        free = coarse[z, y, x] == 0
        coarse[z[free], y[free], x[free]] = missing[free]
    return coarse


def _distance(mask: np.ndarray, spacing: Sequence[float]) -> np.ndarray:
    """Distance (um) of every voxel of *mask* to the nearest voxel outside it."""
    if HAS_EDT:
        return edt.edt(mask, anisotropy=tuple(spacing), parallel=THREADS)
    return ndimage.distance_transform_edt(mask, sampling=spacing)


def _components(mask: np.ndarray, connectivity: int) -> np.ndarray:
    if HAS_CC3D:
        return cc3d.connected_components(mask, connectivity=connectivity)
    structure = ndimage.generate_binary_structure(3, 1 if connectivity == 6 else 3)
    return ndimage.label(mask, structure)[0]


def closed_tissue(signal: np.ndarray, nuclei: np.ndarray, spacing: Sequence[float],
                  threshold: float, smooth_um: float, gap_um: float,
                  top: str = 'first') -> np.ndarray:
    """Tissue: the XY-smoothed *signal* above *threshold* and the *nuclei*,
    gaps up to *gap_um* wide closed -- the joint space going on beyond the
    top face of the stack (*top*)."""
    smoothed = _smoothed_slices(signal, spacing, 'first', smooth_um)
    tissue = np.stack(list(smoothed)) > threshold
    tissue |= nuclei > 0
    radius = gap_um / 2
    if radius > 0:
        beyond = int(math.ceil(radius / spacing[0])) + 1
        pad = ((beyond, 0) if top == 'first' else (0, beyond), (0, 0), (0, 0))
        padded = np.pad(tissue, pad)
        grown = _distance(~padded, spacing) <= radius
        closed = _distance(grown, spacing) > radius
        tissue |= closed[beyond:] if top == 'first' else closed[:-beyond]
    return tissue


def joint_space(tissue: np.ndarray, top: str) -> np.ndarray:
    """The dark connected to the top face, but not the dark below the
    tissue (tissue above, none below)."""
    from_top = tissue[::_sign(top)]
    above = np.logical_or.accumulate(from_top, axis=0)
    below = np.logical_or.accumulate(from_top[::-1], axis=0)[::-1]
    under = (above & ~below)[::_sign(top)]
    pieces = _components(~tissue & ~under, 6)
    face = pieces[0] if top == 'first' else pieces[-1]
    return np.isin(pieces, np.unique(face[face > 0]))


def joint_distance(signal: np.ndarray, labels: np.ndarray, spacing: Sequence[float],
                   threshold: float, top: str = 'first', smooth_um: float = 3.0,
                   gap_um: float = 20.0) -> Tuple[np.ndarray, int]:
    """Distance (um) of every grid voxel to the joint space -- 0 inside it --
    and the grid's XY factor: the tissue and joint space of
    :func:`surface_rows`, without the rows."""
    factor = grid_factor(spacing[1])
    grid = (spacing[0], spacing[1] * factor, spacing[2] * factor)
    tissue = closed_tissue(_coarse_signal(signal, factor), _coarse_labels(labels, factor),
                           grid, threshold, smooth_um, gap_um, top)
    return _distance(~joint_space(tissue, top), grid), factor


def _nearest_seed(seeds: np.ndarray, spacing: Sequence[float],
                  reach_um: float) -> np.ndarray:
    """The nearest seed (nonzero) of every voxel within *reach_um*, else 0;
    in Y chunks (padded by the reach) in threads."""
    ny = seeds.shape[1]
    pad = int(math.ceil(reach_um / spacing[1])) + 1
    bounds = np.linspace(0, ny, min(THREADS, ny) + 1).astype(int)
    out = np.zeros(seeds.shape, seeds.dtype)

    def chunk(i: int) -> None:
        start, stop = bounds[i], bounds[i + 1]
        low, high = max(0, start - pad), min(ny, stop + pad)
        part = seeds[:, low:high]
        if not part.any():
            return
        distance, index = ndimage.distance_transform_edt(part == 0, sampling=spacing,
                                                         return_indices=True)
        near = part[tuple(index)]
        near[distance > reach_um] = 0
        out[:, start:stop] = near[:, start - low:stop - low]

    with ThreadPoolExecutor(THREADS) as pool:
        list(pool.map(chunk, range(len(bounds) - 1)))
    return out


def _neighbours(territory: np.ndarray) -> np.ndarray:
    """Pairs ``(2, n)`` of ids whose territories touch (face neighbours)."""
    size = np.int64(territory.max()) + 1
    keys = []
    for axis in range(3):
        a = np.moveaxis(territory, axis, 0)
        lo, hi = a[:-1], a[1:]
        touch = (lo != hi) & (lo > 0) & (hi > 0)
        first, second = lo[touch].astype(np.int64), hi[touch].astype(np.int64)
        low, high = np.minimum(first, second), np.maximum(first, second)
        keys.append(np.unique(low * size + high))
    keys = np.unique(np.concatenate(keys))
    return np.stack([keys // size, keys % size])


def _steps(pairs: np.ndarray, size: int, sources: Sequence[int],
           ids: np.ndarray) -> np.ndarray:
    """Rows of *ids*: steps from the nearest of *sources* over the
    touching *pairs* (0: not reached)."""
    graph = coo_matrix((np.ones(pairs.shape[1]), (pairs[0], pairs[1])),
                       shape=(size, size))
    steps = shortest_path(graph, directed=False, unweighted=True,
                          indices=list(sources)).min(axis=0)[ids]
    return np.where(np.isfinite(steps), steps, 0).astype(int)


def nucleus_rows(nuclei: np.ndarray, joint: np.ndarray, tissue: np.ndarray,
                 spacing: Sequence[float], contact_um: float = CONTACT_UM,
                 top: str = 'first') -> tuple:
    """Ids of the nuclei, their rows from the *joint* space and whether
    each lies at a gap column (the joint space down to the bottom): touches
    one or has its row through one."""
    voxels = np.flatnonzero(nuclei)
    owner = nuclei.ravel()[voxels]
    ids = np.unique(owner)
    if ids.size == 0:
        return ids, np.zeros(0, int), np.zeros(0, bool)
    surface_id, gap_id = int(ids[-1]) + 1, int(ids[-1]) + 2
    gap_columns = joint[-1] if top == 'first' else joint[0]
    seeds = nuclei.astype(np.int32)
    seeds[joint] = surface_id
    seeds[joint & gap_columns] = gap_id
    pairs = _neighbours(_nearest_seed(seeds, spacing, contact_um))
    rows = _steps(pairs, gap_id + 1, (surface_id, gap_id), ids)
    without_gaps = pairs[:, (pairs != gap_id).all(axis=0)]
    at_gap = rows != _steps(without_gaps, gap_id + 1, (surface_id,), ids)
    at_gap |= np.isin(ids, pairs[0, pairs[1] == gap_id])     # pairs: (lower, higher id)
    # nuclei on small pieces of tissue of their own: free in the joint space
    pieces = _components(tissue, 26)
    voxel_um3 = float(np.prod(spacing))
    small = np.bincount(pieces.ravel()) * voxel_um3 < FREE_PIECE_UM3
    small[0] = False
    on_small = np.bincount(owner, small[pieces.ravel()[voxels]], surface_id)[ids]
    free = on_small == np.bincount(owner, minlength=surface_id)[ids]
    rows[free] = 0
    return ids, rows, at_gap & ~free


def surface_rows(signal: np.ndarray, labels: np.ndarray, spacing: Sequence[float],
                 threshold: float, top: str = 'first', smooth_um: float = 3.0,
                 gap_um: float = 20.0, contact_um: float = CONTACT_UM,
                 rows: Optional[slice] = None,
                 territories: bool = False) -> SurfaceRows:
    """Rows of the nuclei of *labels* from the tissue surface.

    Parameters
    ----------
    signal : np.ndarray
        ``(Z, Y, X)`` signal of the tissue (e.g. CD44 at the very surface).
    labels : np.ndarray
        The nuclei, same shape.
    spacing : sequence of float
        Voxel size (z, y, x) in um.
    threshold : float
        Smoothed signal above which a voxel is tissue.
    top : {'first', 'last'}
        The Z slice the tissue surface faces.
    smooth_um : float
        XY Gaussian sigma of the signal.
    gap_um : float
        Gaps in the tissue up to this wide are closed.
    contact_um : float
        Territories of the nuclei and the joint space reach this far.
    rows : slice, optional
        Only the nuclei in these Y rows, computed from them and
        :data:`SLAB_MARGIN_UM` around them.
    territories : bool
        Also the nearest nucleus of every voxel, for :func:`kept_territory`.

    Returns
    -------
    SurfaceRows
    """
    start = 0
    if rows is not None:
        first, last, _ = rows.indices(labels.shape[1])
        margin = int(math.ceil(SLAB_MARGIN_UM / spacing[1]))
        start, stop = max(0, first - margin), min(labels.shape[1], last + margin)
        within = np.unique(labels[:, first:last])
        signal, labels = signal[:, start:stop], labels[:, start:stop]
    factor = grid_factor(spacing[1])
    grid = (spacing[0], spacing[1] * factor, spacing[2] * factor)
    nuclei = _coarse_labels(labels, factor)
    tissue = closed_tissue(_coarse_signal(signal, factor), nuclei, grid, threshold,
                           smooth_um, gap_um, top)
    joint = joint_space(tissue, top)
    ids, found, at_gap = nucleus_rows(nuclei, joint, tissue, grid, contact_um, top)
    if rows is not None:
        keep = np.isin(ids, within)
        ids, found, at_gap = ids[keep], found[keep], at_gap[keep]
    nearest = None
    if territories:
        nearest = np.where(tissue, _nearest_seed(nuclei.astype(np.int32), grid,
                                                 TERRITORY_UM), 0)
    return SurfaceRows(ids, found, at_gap, joint, tissue, factor, start, nearest)


def kept_territory(result: SurfaceRows, max_row: int,
                   shape: Sequence[int]) -> np.ndarray:
    """The tissue nearest to the nuclei of rows 1 to *max_row*, in the
    stack's voxels (*shape*): where their cells may reach."""
    if result.nearest is None:
        raise ValueError('Compute the rows with territories=True')
    kept = result.ids[(result.rows >= 1) & (result.rows <= max_row)]
    lut = np.zeros(int(max(result.nearest.max(), result.ids.max(initial=0))) + 1, bool)
    lut[kept] = True
    grid = lut[result.nearest]
    factor = result.factor
    full = np.repeat(np.repeat(grid, factor, axis=1), factor, axis=2)
    return np.ascontiguousarray(full[:, :shape[1], :shape[2]])
