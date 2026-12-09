"""Surface domains of touching cells: who touches whom, and which way each
cell's free surface faces (notebook H v2).

A label image is read in Z chunks and every voxel face between two different
labels is counted once, weighted by its physical area -- a Z face is Y*X, a
Y face Z*X, an X face Z*Y -- and kept by its outward direction.  A face
between two cells is contact, a face towards background (label 0) free
surface, a face on the boundary of the volume edge (its other side was not
imaged).  Along each cell's tissue normal its surface falls into an apical
(towards the tissue surface), a lateral and a basal domain, each partly in
contact and partly free.  Seen along the lining's mean normal (projected
obliquely onto the image plane), the cells cover a footprint; the background
holes inside it are its gaps.

Areas are voxel-face areas: exact for faces in the image axes, larger than
the smooth surface where it runs obliquely (a sphere shows 1.5 times its
area).  Shares (contact fraction, exposures) are less affected than areas,
as contact and free surface are inflated alike.  A contact is only as real as
the boundary between two labels: with cells grown from nuclear seeds every
watershed line counts as contact, and with 2 um planes a Z face is coarse.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

Spacing = Sequence[float]

# Outward directions of voxel faces, (z, y, x); DIRECTIONS[2 * axis] points
# towards higher index along the axis, DIRECTIONS[2 * axis + 1] towards lower
DIRECTION_NAMES = ('+z', '-z', '+y', '-y', '+x', '-x')
DIRECTIONS = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0],
                       [0, -1, 0], [0, 0, 1], [0, 0, -1]], float)
_OPPOSITE = np.array([1, 0, 3, 2, 5, 4])
_DENSE_IDS = 1 << 24          # ids below this are summed with bincount


# ======================================================================
# Voxel faces by label and outward direction
# ======================================================================

@dataclass
class CellFaces:
    """Every cell's voxel faces, by outward direction (``DIRECTIONS``).

    Attributes
    ----------
    labels : ndarray
        (n,) label ids, ascending.
    voxels : ndarray
        (n,) voxels per cell.
    centroids_um : ndarray
        (n, 3) mean voxel centre (z, y, x) in um.
    free_um2 : ndarray
        (n, 6) faces towards background.
    edge_um2 : ndarray
        (n, 6) faces on the boundary of the volume.
    pairs : ndarray
        (m, 2) touching labels, ``pairs[:, 0] < pairs[:, 1]``, ascending.
    contact_um2 : ndarray
        (m, 6) their shared faces by outward direction of ``pairs[:, 0]``.
    spacing : tuple of float
        Voxel size (z, y, x) in um.
    shape : tuple of int
        Volume shape (z, y, x).
    """

    labels: np.ndarray
    voxels: np.ndarray
    centroids_um: np.ndarray
    free_um2: np.ndarray
    edge_um2: np.ndarray
    pairs: np.ndarray
    contact_um2: np.ndarray
    spacing: Tuple[float, float, float]
    shape: Tuple[int, int, int]


def _tally(ids: np.ndarray, weights: Optional[np.ndarray] = None
           ) -> Tuple[np.ndarray, np.ndarray]:
    """Distinct *ids* (ascending) and their count, or the sum of *weights*."""
    ids = np.asarray(ids).ravel()
    if ids.size == 0:
        return np.empty(0, np.uint64), np.empty(0)
    if int(ids.max()) < _DENSE_IDS:
        dense = ids.astype(np.intp, copy=False)
        counts = np.bincount(dense)
        present = np.flatnonzero(counts)
        sums = counts if weights is None else np.bincount(dense, weights=weights)
        return present.astype(np.uint64), sums[present].astype(float)
    distinct, inverse = np.unique(ids, return_inverse=True)
    sums = np.bincount(inverse.ravel(), weights=weights, minlength=len(distinct))
    return distinct.astype(np.uint64), sums.astype(float)


class _Sums:
    """Running sums by integer key over the chunks of a volume."""

    def __init__(self) -> None:
        self._keys: List[np.ndarray] = []
        self._values: List[np.ndarray] = []

    def add(self, keys: np.ndarray, weights: Optional[np.ndarray] = None) -> None:
        if np.size(keys):
            distinct, sums = _tally(keys, weights)
            self._keys.append(distinct)
            self._values.append(sums)

    def total(self) -> Tuple[np.ndarray, np.ndarray]:
        if not self._keys:
            return np.empty(0, np.uint64), np.empty(0)
        return _tally(np.concatenate(self._keys), np.concatenate(self._values))


def _pair_codes(lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    return (lo.astype(np.uint64) << np.uint64(32)) | hi.astype(np.uint64)


def _count_between(low: np.ndarray, high: np.ndarray, axis: int,
                   free: List[_Sums], contact: List[_Sums]) -> None:
    """Faces between voxels *low* and *high*, neighbours along *axis* (low
    at the lower index): free faces by label, contacts by label pair."""
    differ = low != high
    a, b = low[differ], high[differ]
    up, down = 2 * axis, 2 * axis + 1
    free[up].add(a[(b == 0) & (a > 0)])
    free[down].add(b[(a == 0) & (b > 0)])
    both = (a > 0) & (b > 0)
    a, b = a[both], b[both]
    a_first = a < b
    contact[up].add(_pair_codes(a[a_first], b[a_first]))
    contact[down].add(_pair_codes(b[~a_first], a[~a_first]))


def _rows(keys: np.ndarray, sums: np.ndarray, index: np.ndarray, n: int) -> np.ndarray:
    out = np.zeros(n)
    out[np.searchsorted(index, keys)] = sums
    return out


def cell_faces(labels, spacing: Spacing, chunk_z: int = 16) -> CellFaces:
    """Count the voxel faces of every cell, Z chunk by Z chunk.

    Parameters
    ----------
    labels : array-like
        (z, y, x) label image with non-negative integer labels below 2**32,
        0 background.  Anything that yields Z slabs ``labels[z0:z1]`` -- a
        NumPy array, a memory map, an HDF5 dataset -- is read slab by slab.
    spacing : sequence of float
        Voxel size (z, y, x) in um.
    chunk_z : int
        Planes per slab.

    Returns
    -------
    CellFaces
    """
    nz, ny, nx = (int(s) for s in labels.shape)
    dz, dy, dx = (float(s) for s in spacing)
    face_area = np.array([dy * dx, dz * dx, dz * dy])
    free = [_Sums() for _ in range(6)]
    edge = [_Sums() for _ in range(6)]
    contact = [_Sums() for _ in range(6)]
    voxels, sum_z, sum_y, sum_x = _Sums(), _Sums(), _Sums(), _Sums()
    previous = None
    for z0 in range(0, nz, max(int(chunk_z), 1)):
        block = np.asarray(labels[z0:min(z0 + int(chunk_z), nz)])
        if block.dtype.kind not in 'iu':
            raise TypeError(f'labels must be integers, not {block.dtype}')
        if block.size and (block.min() < 0 or int(block.max()) >= 1 << 32):
            raise ValueError('labels must lie in [0, 2**32)')
        for k, plane in enumerate(block):
            flat = np.flatnonzero(plane)
            ids = plane.ravel()[flat]
            voxels.add(ids)
            sum_z.add(ids, np.full(len(ids), float(z0 + k)))
            sum_y.add(ids, (flat // nx).astype(float))
            sum_x.add(ids, (flat % nx).astype(float))
        if previous is not None:
            _count_between(previous[None], block[:1], 0, free, contact)
        _count_between(block[:-1], block[1:], 0, free, contact)
        _count_between(block[:, :-1], block[:, 1:], 1, free, contact)
        _count_between(block[:, :, :-1], block[:, :, 1:], 2, free, contact)
        if z0 == 0:
            edge[1].add(block[0][block[0] > 0])
        if z0 + len(block) == nz:
            edge[0].add(block[-1][block[-1] > 0])
        for d, side in ((3, block[:, 0, :]), (2, block[:, -1, :]),
                        (5, block[:, :, 0]), (4, block[:, :, -1])):
            edge[d].add(side[side > 0])
        previous = block[-1]

    ids, counts = voxels.total()
    n = len(ids)
    centroids = np.column_stack([_rows(*s.total(), ids, n) for s in (sum_z, sum_y, sum_x)])
    centroids = centroids / np.maximum(counts, 1)[:, None] * np.array([dz, dy, dx])
    free_um2 = np.column_stack([_rows(*free[d].total(), ids, n) * face_area[d // 2]
                                for d in range(6)])
    edge_um2 = np.column_stack([_rows(*edge[d].total(), ids, n) * face_area[d // 2]
                                for d in range(6)])
    totals = [contact[d].total() for d in range(6)]
    codes = np.unique(np.concatenate([keys for keys, _sums in totals]))
    contact_um2 = np.column_stack([_rows(keys, sums, codes, len(codes)) * face_area[d // 2]
                                   for d, (keys, sums) in enumerate(totals)]
                                  ) if len(codes) else np.zeros((0, 6))
    pairs = np.column_stack([codes >> np.uint64(32), codes & np.uint64(0xFFFFFFFF)]
                            ).astype(np.int64) if len(codes) else np.zeros((0, 2), np.int64)
    return CellFaces(labels=ids.astype(np.int64), voxels=counts.astype(np.int64),
                     centroids_um=centroids, free_um2=free_um2, edge_um2=edge_um2,
                     pairs=pairs, contact_um2=contact_um2, spacing=(dz, dy, dx),
                     shape=(nz, ny, nx))


# ======================================================================
# Surface domains along the tissue normal
# ======================================================================

DOMAINS = ('apical', 'lateral', 'basal')
SURFACE_COLUMNS = ('faces_um2', 'contact_um2', 'free_um2', 'edge_um2', 'contact_fraction',
                   'n_partners', 'apical_um2', 'lateral_um2', 'basal_um2',
                   'apical_free_um2', 'lateral_free_um2', 'basal_free_um2',
                   'apical_exposure', 'lateral_exposure', 'basal_exposure',
                   'free_facing_up')


def _unit_rows(vectors, n: int) -> np.ndarray:
    """(n, 3) unit vectors from one vector or one per row; NaN where zero."""
    v = np.asarray(vectors, float)
    v = np.broadcast_to(v, (n, 3)) if v.ndim == 1 else v
    if v.shape != (n, 3):
        raise ValueError(f'{v.shape[0]} normals for {n} cells')
    length = np.linalg.norm(v, axis=1, keepdims=True)
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where(length > 0, v / length, np.nan)


def _cell_normals(faces: CellFaces, normals) -> np.ndarray:
    """(n, 3) unit normals in the order of ``faces.labels``: one for all, one
    row per cell, or a DataFrame indexed by label id (cells it lacks: NaN)."""
    if isinstance(normals, pd.DataFrame):
        normals = normals.reindex(faces.labels).to_numpy(float)
    return _unit_rows(normals, len(faces.labels))


def _domain_masks(normals: np.ndarray, apical_angle_deg: float) -> np.ndarray:
    """(n, 6, 3) boolean: which outward directions are apical, lateral and
    basal for each cell -- within *apical_angle_deg* of its normal, of the
    opposite, or neither."""
    cos = normals @ DIRECTIONS.T
    limit = np.cos(np.radians(apical_angle_deg)) - 1e-12
    apical, basal = cos >= limit, cos <= -limit
    return np.stack([apical, ~(apical | basal), basal], axis=-1)


def _cell_contacts(faces: CellFaces) -> np.ndarray:
    """(n, 6) contact area of every cell by its own outward direction."""
    out = np.zeros((len(faces.labels), 6))
    if len(faces.pairs):
        first = np.searchsorted(faces.labels, faces.pairs[:, 0])
        second = np.searchsorted(faces.labels, faces.pairs[:, 1])
        np.add.at(out, first, faces.contact_um2)
        np.add.at(out, second, faces.contact_um2[:, _OPPOSITE])
    return out


def surface_domains(faces: CellFaces, normals, apical_angle_deg: float = 45.0,
                    min_contact_um2: float = 1.0) -> pd.DataFrame:
    """Every cell's contact, free and edge surface, and its apical, lateral and
    basal domains along its tissue normal.

    A face is apical when its outward direction lies within
    *apical_angle_deg* of the cell's normal (towards the tissue surface),
    basal within that angle of the opposite, lateral otherwise.  Voxel faces
    point along the image axes only, so for a normal near Z the Z faces are
    apical and basal and the X and Y faces lateral.

    Parameters
    ----------
    faces : CellFaces
        :func:`cell_faces`.
    normals : array-like or DataFrame
        (z, y, x) directions towards the tissue surface
        (:func:`shape_descriptors.tissue_up`): (3,) one for all cells, (n, 3)
        one per cell in the order of ``faces.labels``, or a DataFrame of three
        columns indexed by label id.  A cell without a normal (NaN, or missing
        from the DataFrame) gets NaN domains.
    apical_angle_deg : float
        Half-angle of the apical and the basal cone.
    min_contact_um2 : float
        Shared area from which a touching cell counts as a partner.

    Returns
    -------
    DataFrame
        ``label_id`` and ``SURFACE_COLUMNS``: all faces, contact, free and
        edge area (um2); the contact fraction of the imaged surface (contact
        over contact plus free, edge faces left out); partners; the area of
        each domain (contact plus free), its free part and its exposure (free
        over domain area, NaN for an empty domain); ``free_facing_up``, the
        area-weighted mean cosine of the free faces' outward direction with
        the normal (+1: all free surface faces the tissue surface, -1: all
        of it faces away, 0: balanced, as for a lone cell).
    """
    n = len(faces.labels)
    unit = _cell_normals(faces, normals)
    known = np.isfinite(unit).all(axis=1)
    unit = np.where(known[:, None], unit, 0.0)
    masks = _domain_masks(unit, apical_angle_deg)
    contact_dir = _cell_contacts(faces)
    free_dir = faces.free_um2
    contact, free = contact_dir.sum(axis=1), free_dir.sum(axis=1)
    edge = faces.edge_um2.sum(axis=1)

    partners = np.zeros(n, np.int64)
    if len(faces.pairs):
        strong = faces.contact_um2.sum(axis=1) >= min_contact_um2
        for side in (0, 1):
            np.add.at(partners, np.searchsorted(faces.labels, faces.pairs[strong, side]), 1)

    table = {'label_id': faces.labels, 'faces_um2': contact + free + edge,
             'contact_um2': contact, 'free_um2': free, 'edge_um2': edge}
    domain_free = np.einsum('nd,ndk->nk', free_dir, masks)
    domain_all = domain_free + np.einsum('nd,ndk->nk', contact_dir, masks)
    facing = np.einsum('nd,nd->n', free_dir, unit @ DIRECTIONS.T)
    with np.errstate(invalid='ignore', divide='ignore'):
        table['contact_fraction'] = np.where(contact + free > 0,
                                             contact / (contact + free), np.nan)
        table['n_partners'] = partners
        for k, name in enumerate(DOMAINS):
            table[f'{name}_um2'] = np.where(known, domain_all[:, k], np.nan)
        for k, name in enumerate(DOMAINS):
            table[f'{name}_free_um2'] = np.where(known, domain_free[:, k], np.nan)
        for k, name in enumerate(DOMAINS):
            share = np.where(domain_all[:, k] > 0, domain_free[:, k] / domain_all[:, k], np.nan)
            table[f'{name}_exposure'] = np.where(known, share, np.nan)
        table['free_facing_up'] = np.where(known & (free > 0), facing / free, np.nan)
    return pd.DataFrame(table)


def contact_table(faces: CellFaces, normals=None, apical_angle_deg: float = 45.0
                  ) -> pd.DataFrame:
    """The contact graph: every touching pair once, with its shared area.

    Parameters
    ----------
    faces : CellFaces
        :func:`cell_faces`.
    normals : array-like, optional
        As for :func:`surface_domains`.  Adds ``stacked_share``: the part of
        the shared area whose faces point along the pair's mean normal (one
        cell above the other) rather than across it (side by side in the
        layer).
    apical_angle_deg : float
        Half-angle of the cone along the normal.

    Returns
    -------
    DataFrame
        ``label_a`` < ``label_b``, ``area_um2`` [, ``stacked_share``].
    """
    area = faces.contact_um2.sum(axis=1)
    table = pd.DataFrame({'label_a': faces.pairs[:, 0], 'label_b': faces.pairs[:, 1],
                          'area_um2': area})
    if normals is not None:
        unit = _cell_normals(faces, normals)
        mean = (unit[np.searchsorted(faces.labels, faces.pairs[:, 0])]
                + unit[np.searchsorted(faces.labels, faces.pairs[:, 1])])
        mean = _unit_rows(mean, len(mean))
        known = np.isfinite(mean).all(axis=1)
        masks = _domain_masks(np.where(known[:, None], mean, 0.0), apical_angle_deg)
        stacked = np.einsum('md,md->m', faces.contact_um2, masks[..., 0] | masks[..., 2])
        with np.errstate(invalid='ignore', divide='ignore'):
            table['stacked_share'] = np.where(known & (area > 0), stacked / area, np.nan)
    return table


def mean_direction(vectors: np.ndarray) -> np.ndarray:
    """Unit mean of the unit vectors in the rows of *vectors*, NaN rows left out."""
    v = np.asarray(vectors, float)
    v = v[np.isfinite(v).all(axis=1)]
    v = v / np.linalg.norm(v, axis=1, keepdims=True)
    mean = v.mean(axis=0)
    return mean / np.linalg.norm(mean)


# ======================================================================
# The lining seen along its normal: coverage, gaps, distance to a gap
# ======================================================================

@dataclass
class CellProjection:
    """Cells seen along a direction near Z, on the image's own XY lattice.

    Every plane is shifted by the whole voxels that carry it along the normal
    down to z = 0 (an oblique projection), so each voxel column of the image
    lands on one pixel: nothing is resampled and nothing aliases.  Seen along
    the normal, a pixel covers ``pixel_area_um2`` = Y * X * |n_z| of the plane
    perpendicular to it; distances are measured in the image plane, which
    lengthens them along the tilt by at most 1 / |n_z|.

    Attributes
    ----------
    normal : ndarray
        (3,) unit projection direction (z, y, x).
    spacing : tuple of float
        (y, x) pixel size in the image plane, um.
    origin_um : ndarray
        (2,) image-plane position (y, x) of the centre of pixel (0, 0), where
        the normal through it meets z = 0.
    covered : ndarray
        (rows, cols) bool: a cell voxel lies on the pixel's line.
    thickness_um : ndarray
        (rows, cols) length of cell along that line (cell voxels times the
        plane spacing over |n_z|).
    imaged : ndarray
        (rows, cols) bool: the line runs through the imaged volume.
    cell_labels, cell_pixels : ndarray
        (k,) every cell's footprint as (label, flat pixel index) pairs,
        sorted by label, then pixel.
    """

    normal: np.ndarray
    spacing: Tuple[float, float]
    origin_um: np.ndarray
    covered: np.ndarray
    thickness_um: np.ndarray
    imaged: np.ndarray
    cell_labels: np.ndarray
    cell_pixels: np.ndarray

    @property
    def pixel_area_um2(self) -> float:
        """Area of a pixel on the plane perpendicular to the normal."""
        return float(self.spacing[0] * self.spacing[1] * abs(self.normal[0]))

    @property
    def pixel_um(self) -> float:
        """Edge of a pixel in the image plane (the mean of Y and X, geometric)."""
        return float(np.sqrt(self.spacing[0] * self.spacing[1]))


def project_cells(labels, spacing: Spacing, normal: Sequence[float], chunk_z: int = 16,
                  cells: Optional[Iterable[int]] = None,
                  max_tilt_deg: float = 60.0) -> CellProjection:
    """Project the cells along *normal* onto the image plane, Z chunk by Z chunk.

    Parameters
    ----------
    labels : array-like
        (z, y, x) label image, read in Z slabs as by :func:`cell_faces`.
    spacing : sequence of float
        Voxel size (z, y, x) in um.
    normal : sequence of float
        Projection direction (z, y, x), e.g. the lining's mean normal
        (:func:`mean_direction` of the cells' tissue normals); its sign does
        not matter.
    chunk_z : int
        Planes per slab.
    cells : iterable of int, optional
        Labels to project (e.g. the lining's cells); default all.
    max_tilt_deg : float
        Largest angle of the normal from Z: the projection runs through the
        planes, so a layer seen edge-on cannot be projected.

    Returns
    -------
    CellProjection
    """
    nz, ny, nx = (int(s) for s in labels.shape)
    dz, dy, dx = (float(s) for s in spacing)
    normal = np.asarray(normal, float) / np.linalg.norm(normal)
    normal = -normal if normal[0] < 0 else normal
    tilt = np.degrees(np.arccos(np.clip(normal[0], 0.0, 1.0)))
    if tilt > max_tilt_deg:
        raise ValueError(f'normal {tilt:.0f} deg from Z (at most {max_tilt_deg:g})')
    # Plane z moves along the normal to z = 0: by -z dz (n_y, n_x) / n_z
    depth = np.arange(nz) * dz / normal[0]
    shift_y = np.rint(-depth * normal[1] / dy).astype(int)
    shift_x = np.rint(-depth * normal[2] / dx).astype(int)
    row0, col0 = shift_y - shift_y.min(), shift_x - shift_x.min()
    rows, cols = ny + int(np.ptp(shift_y)), nx + int(np.ptp(shift_x))
    n_pixels = rows * cols
    keep = None if cells is None else np.unique(np.asarray(list(cells), np.int64))

    count = np.zeros(n_pixels, np.int64)
    imaged = np.zeros((rows, cols), bool)
    footprints: List[np.ndarray] = []
    for z0 in range(0, nz, max(int(chunk_z), 1)):
        block = np.asarray(labels[z0:min(z0 + int(chunk_z), nz)])
        for k, plane in enumerate(block):
            r0, c0 = int(row0[z0 + k]), int(col0[z0 + k])
            imaged[r0:r0 + ny, c0:c0 + nx] = True
            flat = np.flatnonzero(plane)
            ids = plane.ravel()[flat].astype(np.int64)
            if keep is not None:
                chosen = np.isin(ids, keep)
                flat, ids = flat[chosen], ids[chosen]
            if not len(flat):
                continue
            pixel = (flat // nx + r0) * cols + (flat % nx + c0)
            count[pixel] += 1                      # one voxel per pixel and plane
            footprints.append(np.unique(ids * n_pixels + pixel))
    codes = np.unique(np.concatenate(footprints)) if footprints else np.empty(0, np.int64)
    count = count.reshape(rows, cols)
    origin = np.array([shift_y.min() * dy, shift_x.min() * dx])
    return CellProjection(normal=normal, spacing=(dy, dx), origin_um=origin, covered=count > 0,
                          thickness_um=count * dz / normal[0], imaged=imaged,
                          cell_labels=codes // n_pixels, cell_pixels=codes % n_pixels)


@dataclass
class LiningGaps:
    """Background holes inside the lining's footprint.

    Attributes
    ----------
    footprint : ndarray
        (rows, cols) bool: covered pixels and the holes they enclose.
    gaps : ndarray
        (rows, cols) int: gap id (from 1), 0 elsewhere.
    table : DataFrame
        ``gap_id``, ``area_um2`` (on the plane perpendicular to the normal),
        centroid ``row``, ``col`` (pixels) and ``y_um``, ``x_um`` (in the
        image plane, where the normal through it meets z = 0).
    footprint_um2, gap_um2 : float
        Footprint and total gap area.
    coverage : float
        Covered share of the footprint.
    min_gap_um2 : float
        Holes smaller than this count as covered.
    """

    footprint: np.ndarray
    gaps: np.ndarray
    table: pd.DataFrame
    footprint_um2: float
    gap_um2: float
    coverage: float
    min_gap_um2: float


def lining_gaps(projection: CellProjection, min_gap_um2: float = 0.0) -> LiningGaps:
    """The gaps of the lining: background holes enclosed by its footprint.

    A hole open to the outside of the footprint (a bay, or where the lining
    ends or leaves the image) is not a gap.  Holes are 4-connected.

    Parameters
    ----------
    projection : CellProjection
        :func:`project_cells`.
    min_gap_um2 : float
        Smaller holes (segmentation pinholes) count as covered.

    Returns
    -------
    LiningGaps
    """
    from scipy import ndimage

    covered = projection.covered
    pixel_area = projection.pixel_area_um2
    footprint = ndimage.binary_fill_holes(covered)
    holes, n = ndimage.label(footprint & ~covered)
    areas = np.bincount(holes.ravel(), minlength=n + 1)[1:] * pixel_area
    kept = np.flatnonzero(areas >= min_gap_um2) + 1
    lookup = np.zeros(n + 1, np.int64)
    lookup[kept] = np.arange(1, len(kept) + 1)
    gaps = lookup[holes]
    if len(kept):
        centres = np.array(ndimage.center_of_mass(gaps > 0, gaps, np.arange(1, len(kept) + 1)),
                           float).reshape(-1, 2)
    else:
        centres = np.zeros((0, 2))
    plane = projection.origin_um + centres * np.asarray(projection.spacing)
    table = pd.DataFrame({'gap_id': np.arange(1, len(kept) + 1), 'area_um2': areas[kept - 1],
                          'row': centres[:, 0], 'col': centres[:, 1],
                          'y_um': plane[:, 0], 'x_um': plane[:, 1]})
    footprint_um2 = float(footprint.sum() * pixel_area)
    gap_um2 = float(table['area_um2'].sum())
    coverage = 1.0 - gap_um2 / footprint_um2 if footprint_um2 > 0 else np.nan
    return LiningGaps(footprint=footprint, gaps=gaps, table=table, footprint_um2=footprint_um2,
                      gap_um2=gap_um2, coverage=coverage, min_gap_um2=float(min_gap_um2))


def _group_minimum(groups: np.ndarray, values: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Distinct *groups* and, for each, the index of its smallest value."""
    order = np.lexsort((values, groups))
    first = np.r_[0, np.flatnonzero(np.diff(groups[order])) + 1]
    return groups[order][first], order[first]


def gap_distances(projection: CellProjection, gaps: LiningGaps) -> pd.DataFrame:
    """Every projected cell's distance to the nearest gap, in the image plane.

    Measured from the cell's footprint to the gap: the distance between the
    nearest pixel centres less one pixel, so 0 for a cell bordering the gap.

    Returns
    -------
    DataFrame
        ``label_id``, ``gap_distance_um`` (NaN without any gap),
        ``nearest_gap_um2`` (the area of that gap) and
        ``gap_distance_censored``: the cell lies nearer the edge of the imaged
        area than the gap, so a nearer gap may lie outside the image.
    """
    from scipy import ndimage

    labels, pixels = projection.cell_labels, projection.cell_pixels
    sampling, pixel_um = projection.spacing, projection.pixel_um
    # beyond the array nothing was imaged either: pad it with outside pixels
    to_edge = ndimage.distance_transform_edt(np.pad(projection.imaged, 1), sampling=sampling)
    to_edge = to_edge[1:-1, 1:-1].ravel()[pixels]
    cells, nearest_edge = _group_minimum(labels, to_edge)
    edge_um = np.maximum(to_edge[nearest_edge] - pixel_um, 0.0)
    in_gap = gaps.gaps > 0
    if not in_gap.any():
        return pd.DataFrame({'label_id': cells, 'gap_distance_um': np.nan,
                             'nearest_gap_um2': np.nan, 'gap_distance_censored': True})
    distance, (near_row, near_col) = ndimage.distance_transform_edt(
        ~in_gap, sampling=sampling, return_indices=True)
    to_gap = distance.ravel()[pixels]
    _cells, nearest = _group_minimum(labels, to_gap)
    gap_um = np.maximum(to_gap[nearest] - pixel_um, 0.0)
    best = pixels[nearest]
    gap_id = gaps.gaps[near_row.ravel()[best], near_col.ravel()[best]]
    area = gaps.table.set_index('gap_id')['area_um2'].reindex(gap_id).to_numpy()
    return pd.DataFrame({'label_id': cells, 'gap_distance_um': gap_um,
                         'nearest_gap_um2': area, 'gap_distance_censored': edge_um < gap_um})


# ======================================================================
# Report lines and figures
# ======================================================================

def _plural(n: int, word: str) -> str:
    return f"{n} {word}{'' if n == 1 else 's'}"


def surface_summary(table: pd.DataFrame, contacts: Optional[pd.DataFrame] = None,
                    gaps: Optional[LiningGaps] = None) -> dict:
    """One line each on the contacts, the domains and (with *gaps*) the
    coverage, for the notebook's report lines.  Cells cut by the image
    boundary are left out of the domain medians.

    Parameters
    ----------
    table : DataFrame
        :func:`surface_domains`.
    contacts : DataFrame, optional
        :func:`contact_table`.
    gaps : LiningGaps, optional
        :func:`lining_gaps`.

    Returns
    -------
    dict
        ``Contacts``, ``Domains`` [, ``Coverage``] -> text.
    """
    cut = table['edge_um2'] > 0
    whole = table[~cut]
    partners = table['n_partners']
    text = (f"{partners.mean():.1f} partners per cell, {np.mean(partners == 0):.0%} "
            f"without one")
    if contacts is not None:
        text = (f"{_plural(len(contacts), 'touching pair')}, median "
                f"{contacts['area_um2'].median():.1f} um2 shared; " + text)
        if 'stacked_share' in contacts and contacts['area_um2'].sum() > 0:
            stacked = np.nansum(contacts['area_um2'] * contacts['stacked_share'])
            text += (f"; {stacked / contacts['area_um2'].sum():.0%} of the contact area "
                     f"stacked along the normal")
    lines = {'Contacts': text}

    fraction = whole['contact_fraction'].dropna()
    exposure = [whole[f'{d}_exposure'].median() for d in DOMAINS]
    text = (f"contact fraction {fraction.median():.2f} (10-90%: "
            f"{fraction.quantile(0.1):.2f}-{fraction.quantile(0.9):.2f}); free share of the "
            f"apical, lateral, basal surface {exposure[0]:.2f}, {exposure[1]:.2f}, "
            f"{exposure[2]:.2f}; free surface facing up {whole['free_facing_up'].median():+.2f} "
            f"(medians)")
    if cut.any():
        text += f"; {_plural(int(cut.sum()), 'cell')} cut by the image boundary left out"
    lines['Domains'] = text

    if gaps is not None:
        areas = gaps.table['area_um2']
        text = (f"{gaps.coverage:.1%} of a {gaps.footprint_um2:.0f} um2 footprint covered; "
                f"{_plural(len(areas), 'gap')} of >= {gaps.min_gap_um2:g} um2, "
                f"{gaps.gap_um2:.0f} um2")
        if len(areas):
            text += f" (median {areas.median():.1f}, largest {areas.max():.0f} um2)"
        lines['Coverage'] = text
    return lines


# ======================================================================
# Figures
# ======================================================================

_DISTRIBUTIONS = (('contact_fraction', 'Contact fraction', 'share of the imaged surface on '
                   'another cell', (0.0, 1.0)),
                  ('n_partners', 'Partners', 'touching cells', None),
                  ('apical_exposure', 'Apical exposure', 'free share of the apical surface',
                   (0.0, 1.0)),
                  ('lateral_exposure', 'Lateral exposure', 'free share of the lateral surface',
                   (0.0, 1.0)),
                  ('basal_exposure', 'Basal exposure', 'free share of the basal surface',
                   (0.0, 1.0)),
                  ('free_facing_up', 'Free surface facing up', 'mean cosine with the normal '
                   '(+1 up, -1 down)', 'symmetric'))


def plot_surface_distributions(table: pd.DataFrame, bins: int = 30):
    """Distributions of the surface measures of :func:`surface_domains`, one
    panel each, the median marked."""
    import matplotlib.pyplot as plt
    from plot_style import CATEGORICAL_COLORS

    color = CATEGORICAL_COLORS[0]
    fig, axes = plt.subplots(2, 3, figsize=(13, 6.5))
    for ax, (column, title, label, span) in zip(axes.flat, _DISTRIBUTIONS):
        values = table[column].to_numpy(float)
        values = values[np.isfinite(values)]
        if span is None:
            counts = np.bincount(values.astype(int)) if len(values) else np.zeros(1, int)
            ax.bar(np.arange(len(counts)), counts, width=0.8, color=color)
        else:
            if span == 'symmetric':        # around 0, as wide as the data
                reach = max(float(np.percentile(np.abs(values), 99.5)), 0.05) if len(values) else 1
                span = (-reach, reach)
            ax.hist(values, bins=bins, range=span, color=color)
        if len(values):
            middle = float(np.median(values))
            ax.axvline(middle, color='#888888', ls='--', lw=1)
            low, high = ax.get_xlim()
            right = middle < (low + high) / 2          # the label away from the line
            ax.text(0.98 if right else 0.02, 0.95, f'median {middle:.2f}',
                    transform=ax.transAxes, ha='right' if right else 'left', va='top',
                    fontsize=8)
        ax.set_title(title)
        ax.set_xlabel(label, fontsize=9)
        ax.set_ylabel('cells')
    fig.tight_layout()
    return fig


def plot_gap_map(projection: CellProjection, gaps: LiningGaps,
                 distances: Optional[pd.DataFrame] = None, title: Optional[str] = None):
    """The lining seen along its normal: the cells' thickness (grey), its gaps
    and the edge of the imaged area; with *distances* (:func:`gap_distances`)
    a second panel colours every cell's footprint by its distance to the
    nearest gap (where cells overlap, the nearer one), clipped at the 95th
    percentile."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, ListedColormap
    from plot_style import CATEGORICAL_COLORS

    gap_color, edge_color = CATEGORICAL_COLORS[2], '#888888'
    rows, cols = projection.covered.shape
    dy, dx = projection.spacing
    y0, x0 = projection.origin_um
    extent = (x0 - dx / 2, x0 + (cols - 0.5) * dx, y0 + (rows - 0.5) * dy, y0 - dy / 2)
    n_panels = 1 if distances is None else 2
    width = 11.0
    aspect = (rows * dy) / (cols * dx)
    fig, axes = plt.subplots(n_panels, 1, squeeze=False,
                             figsize=(width, n_panels * (0.85 * width * aspect + 1.2)))
    gap_layer = np.ma.masked_where(gaps.gaps == 0, np.ones(gaps.gaps.shape))
    gap_map = ListedColormap([gap_color])

    def finish(ax, title_text):
        ax.contour(projection.imaged, levels=[0.5], colors=edge_color, linewidths=0.8,
                   extent=extent, origin='upper')
        ax.set_xlabel('x (um), image plane along the normal')
        ax.set_ylabel('y (um)')
        ax.set_title(title_text)
        ax.grid(False)

    ax = axes[0, 0]
    thickness = np.where(projection.covered, projection.thickness_um, np.nan)
    top = np.nanpercentile(thickness, 99) if projection.covered.any() else 1.0
    image = ax.imshow(thickness, cmap='Greys', vmin=0, vmax=top, extent=extent,
                      interpolation='nearest')
    ax.imshow(gap_layer, cmap=gap_map, vmin=0, vmax=1, extent=extent, interpolation='nearest')
    finish(ax, 'Coverage and gaps')
    ax.set_title(f'red: {len(gaps.table)} gaps >= {gaps.min_gap_um2:g} um2; grey: image edge',
                 loc='right', fontsize=8)
    fig.colorbar(image, ax=ax, shrink=0.8, label='cell along the normal (um)')

    if distances is not None:
        ax = axes[1, 0]
        per_cell = distances.set_index('label_id')['gap_distance_um']
        value = per_cell.reindex(projection.cell_labels).to_numpy(float)
        nearest = np.full(rows * cols, np.inf)
        known = np.isfinite(value)
        np.minimum.at(nearest, projection.cell_pixels[known], value[known])
        nearest = np.where(np.isfinite(nearest), nearest, np.nan).reshape(rows, cols)
        finite = per_cell.to_numpy(float)
        finite = finite[np.isfinite(finite)]
        top = max(float(np.percentile(finite, 95)), 1.0) if len(finite) else 1.0
        # one hue, its palest steps left out so that 0 still shows on white
        blues = LinearSegmentedColormap.from_list(
            'blues', plt.get_cmap('Blues')(np.linspace(0.3, 1.0, 256)))
        image = ax.imshow(nearest, cmap=blues, vmin=0, vmax=top, extent=extent,
                          interpolation='nearest')
        ax.imshow(gap_layer, cmap=gap_map, vmin=0, vmax=1, extent=extent,
                  interpolation='nearest')
        finish(ax, 'Distance to the nearest gap (um)')
        fig.colorbar(image, ax=ax, shrink=0.8, extend='max',
                     label='um from the cell to the nearest gap')
    if title:
        fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    return fig
