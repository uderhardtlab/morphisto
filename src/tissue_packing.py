"""Packing in the lining (notebook H v2): which part of a cell's shape its
neighbours impose.

The synovial lining macrophages form an epithelium-like layer, so part of each
cell's outline may simply be the room its neighbours leave it.  Every cell of
the layer gets a *territory*: the part of the layer's plane nearer its nucleus
than any other nucleus -- a Voronoi region, seeded with nuclei because they are
less shaped by the cell's own outline than its centroid is -- clipped to the
tissue *footprint*: the shadows of the cells on the plane, with the gaps
between them closed.  Cells at the rim of the tissue thus stay bounded; a
territory that reaches the rim of the footprint is an *edge* territory, set by
the clip rather than by neighbours.  The plane is the one perpendicular to the
mean tissue normal or, where the layer bends, every cell's own tangent plane.

The cell's own footprint -- its shadow along the normal on the same plane --
is set against its territory: area against area, orientation against
orientation (axial statistics), elongation against anisotropy.  What the
territory predicts of a shape, cross-fitted so that no cell is predicted by a
model that saw it, is the shape's *packed* part; the rest is *intrinsic*.

Territories come from the labelled cells alone: fibroblasts and other
unlabelled cells also take room in the layer.  The nuclei sit where the cells'
shapes put them, so territories and shapes are not independent of each other.

Frames: um, (z, y, x), as in :mod:`shape_descriptors`; voxel centre index i
sits at i * spacing.  In the plane, u is the image x axis turned into it and v
the image y axis; orientations are axial angles in radians in [0, pi), from u
towards v -- for a layer facing the optical axis, the image azimuth of
:func:`shape_descriptors.pose_features`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import ndimage
from scipy.spatial import cKDTree
from sklearn.ensemble import RandomForestRegressor

import shape_function as sf

Spacing = Sequence[float]

TERRITORY_FEATURES = ('territory_area_um2', 'territory_anisotropy', 'territory_orientation',
                      'territory_neighbours')
FOOTPRINT_FEATURES = ('footprint_area_um2', 'footprint_anisotropy', 'footprint_orientation')
_COLUMNS = TERRITORY_FEATURES + ('territory_edge',) + FOOTPRINT_FEATURES + (
    'territory_coverage', 'footprint_spill')
_ROW_SPAN = 2 ** 32             # pixel keys: column * span + row (rows within +-2^31)


def report(name: str, text: str) -> None:
    """One result line, aligned with the pipeline's lines."""
    print(f'{name:<11}: {text}')


# ======================================================================
# The plane of the layer
# ======================================================================

def plane_frame(normal: Sequence[float]) -> np.ndarray:
    """The plane perpendicular to *normal*: rows u, v and the unit normal n.

    u is the image x axis turned into the plane and v the image y axis made
    perpendicular to n and u, so that a layer facing the optical axis has u, v
    = x, y.  A normal within 26 degrees of x takes y and z instead (of y: x
    and z).

    Parameters
    ----------
    normal : sequence of float
        (z, y, x) normal of the layer; its sign is free.

    Returns
    -------
    ndarray
        (3, 3) orthonormal rows u, v, n in (z, y, x).
    """
    n = np.asarray(normal, float)
    n = n / np.linalg.norm(n)
    # x, y, z in turn; at most one of them lies within 26 degrees of n
    first, second = [axis for axis in np.eye(3)[::-1] if abs(axis @ n) < 0.9][:2]
    u = first - (first @ n) * n
    u /= np.linalg.norm(u)
    v = second - (second @ n) * n - (second @ u) * u
    v /= np.linalg.norm(v)
    return np.stack([u, v, n])


# ======================================================================
# Seeds and voxels from the label images
# ======================================================================

def _box(boxes: list, label: int) -> Optional[tuple]:
    return boxes[label - 1] if 0 < label <= len(boxes) else None


def cell_voxels(labels: np.ndarray, ids: Sequence[int]) -> List[np.ndarray]:
    """The voxels of every cell, as (z, y, x) indices into *labels*.

    Parameters
    ----------
    labels : ndarray
        (Z, Y, X) cell labels, 0 = background.
    ids : sequence of int
        The cells, in the order wanted.

    Returns
    -------
    list of ndarray
        (k, 3) int64 indices per id; empty for an id not in *labels*.
    """
    boxes = ndimage.find_objects(labels)
    out = []
    for label in ids:
        box = _box(boxes, int(label))
        if box is None:
            out.append(np.empty((0, 3), np.int64))
            continue
        local = np.argwhere(labels[box] == label)
        out.append(local + np.array([s.start for s in box], np.int64))
    return out


def mask_voxels(masks: Sequence[tuple]) -> List[np.ndarray]:
    """The voxels of every cell from the pipeline's boxed masks.

    Parameters
    ----------
    masks : sequence of tuple
        ``(label_id, mask, bbox, ...)`` entries as
        ``MorphologyPipeline.extract_individual_masks`` writes them: a binary
        mask in its (padded) box, bbox ``(z0, z1, y0, y1, x0, x1)`` in the
        image -- the masks as extracted, before any resampling.

    Returns
    -------
    list of ndarray
        (k, 3) int64 (z, y, x) indices into the image.
    """
    return [np.argwhere(np.asarray(item[1]) > 0) + np.array(item[2][0::2], np.int64)
            for item in masks]


def nucleus_seeds(nuclei_labels: np.ndarray, cell_labels: np.ndarray, ids: Sequence[int],
                  spacing: Spacing, min_inside: float = 0.5) -> pd.DataFrame:
    """The seed of every cell's territory: the centroid of its nucleus.

    The nuclei carry their cell's label (notebook G).  A cell without a
    nucleus, or whose nucleus lies mostly outside it (less than *min_inside*
    of its voxels in the cell: an id shared by two unrelated objects), is
    seeded at its own centroid, and flagged.

    Parameters
    ----------
    nuclei_labels, cell_labels : ndarray
        (Z, Y, X) labels on the same grid.
    ids : sequence of int
        The cells, in the order of the table.
    spacing : sequence of float
        Voxel size (z, y, x) in um.
    min_inside : float
        Least share of a nucleus inside its cell.

    Returns
    -------
    DataFrame
        ``seed_z_um``, ``seed_y_um``, ``seed_x_um`` (NaN for an id in neither
        image); ``nucleus_inside``, the share of the nucleus's voxels inside
        its cell (NaN without a nucleus); ``seed_from_cell``.
    """
    spacing = np.asarray(spacing, float)
    nucleus_boxes = ndimage.find_objects(nuclei_labels)
    cell_boxes = ndimage.find_objects(cell_labels)

    def centroid(labels, box, label):
        corner = np.array([s.start for s in box], float)
        return (np.argwhere(labels[box] == label).mean(axis=0) + corner) * spacing

    rows = []
    for label in ids:
        label = int(label)
        inside = np.nan
        box = _box(nucleus_boxes, label)
        if box is not None:
            nucleus = nuclei_labels[box] == label
            inside = float(np.mean(cell_labels[box][nucleus] == label))
            if inside >= min_inside:
                rows.append((*centroid(nuclei_labels, box, label), inside, False))
                continue
        box = _box(cell_boxes, label)
        if box is None:
            rows.append((np.nan, np.nan, np.nan, inside, False))
            continue
        rows.append((*centroid(cell_labels, box, label), inside, True))
    return pd.DataFrame(rows, columns=['seed_z_um', 'seed_y_um', 'seed_x_um',
                                       'nucleus_inside', 'seed_from_cell'])


# ======================================================================
# Territories and footprints in one plane
# ======================================================================

@dataclass
class LayerMap:
    """One plane of the layer, rasterised: for display.

    Pixel (row, column) has its centre at ``origin_um + column * pixel_um * u
    + row * pixel_um * v`` (rows of ``frame``).
    """

    frame: np.ndarray          # (3, 3) rows u, v, n
    origin_um: np.ndarray      # (3,) centre of pixel (0, 0) in the plane through the origin
    pixel_um: float
    footprint: np.ndarray      # (rows, columns) bool: the tissue footprint
    owner: np.ndarray          # (rows, columns) int: the cell owning the pixel, -1 none
    shadows: np.ndarray        # (rows, columns) int: number of cells casting a shadow there

    def pixels(self, points_um: np.ndarray) -> np.ndarray:
        """(column, row) on the map of 3D points (z, y, x) in um, seen along n."""
        points = np.asarray(points_um, float).reshape(-1, 3) - self.origin_um
        return _to_plane(points, self.frame, self.pixel_um)


def _to_plane(points_um: np.ndarray, frame: np.ndarray, pixel_um: float) -> np.ndarray:
    """(column, row) pixel coordinates of 3D points (z, y, x) in the plane.

    Written out rather than as a matrix product: numpy's threaded OpenBLAS
    has crashed on large products called from many Python threads.
    """
    z, y, x = points_um[:, 0], points_um[:, 1], points_um[:, 2]
    u, v = frame[0] / pixel_um, frame[1] / pixel_um
    return np.column_stack([z * u[0] + y * u[1] + x * u[2], z * v[0] + y * v[1] + x * v[2]])


def _subvoxel_offsets(spacing: np.ndarray, frame: np.ndarray, pixel_um: float) -> np.ndarray:
    """Points per voxel (offsets in um from its centre) so that its shadow on
    the plane leaves no pixel out.

    An axis whose shadow runs along u or v (as x always does, and y and z for
    a layer tilted about one image axis) needs a point per pixel; one whose
    shadow runs obliquely, a point per 0.7 pixel.
    """
    ticks = []
    for axis in range(3):
        along = frame[:2, axis] * spacing[axis] / pixel_um     # the edge's shadow in pixels
        length = float(np.hypot(*along))
        aligned = length == 0 or np.abs(along).max() >= 0.9998 * length
        count = max(1, int(np.ceil(length / (1.0 if aligned else 0.7) - 1e-9)))
        ticks.append(((np.arange(count) + 0.5) / count - 0.5) * spacing[axis])
    grid = np.meshgrid(*ticks, indexing='ij')
    return np.column_stack([g.ravel() for g in grid])


def _moments(rows: np.ndarray, cols: np.ndarray, index: np.ndarray, n: int, pixel_um: float
             ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Area (um2), anisotropy and orientation of the pixel sets ``index == k``.

    The second moments of each set (a pixel is a square, not a point: it adds
    pixel^2 / 12 per axis) give the spreads s1 >= s2 along the long and short
    axis; anisotropy is 1 - s2 / s1, the orientation that of the long axis.
    """
    count = np.bincount(index, minlength=n).astype(float)
    rows, cols = rows.astype(float), cols.astype(float)
    with np.errstate(invalid='ignore', divide='ignore'):
        def mean(values):
            return np.bincount(index, values, minlength=n) / count
        mc, mr = mean(cols), mean(rows)
        cc = mean(cols * cols) - mc ** 2 + 1 / 12
        rr = mean(rows * rows) - mr ** 2 + 1 / 12
        cr = mean(cols * rows) - mc * mr
        half_gap = np.sqrt(((cc - rr) / 2) ** 2 + cr ** 2)
        major, minor = (cc + rr) / 2 + half_gap, (cc + rr) / 2 - half_gap
        anisotropy = 1 - np.sqrt(np.maximum(minor, 0) / major)
        orientation = (0.5 * np.arctan2(2 * cr, cc - rr)) % np.pi
    empty = count == 0
    anisotropy[empty] = np.nan
    orientation[empty] = np.nan
    return count * pixel_um ** 2, anisotropy, orientation


def _tessellate(voxels: Sequence[np.ndarray], spacing: Spacing, seeds_um: np.ndarray,
                frame: np.ndarray, layer: np.ndarray, pixel_um: float, closing_um: float,
                min_contact_um: float) -> Tuple[Dict[str, np.ndarray], LayerMap]:
    """Territories and footprints of the cells in the plane of *frame*.

    The layer's cells cast their shadows (every voxel, along n) on a raster
    of *pixel_um*; the footprint is their union closed by a disk of
    *closing_um* (dilation then erosion, by distance transforms).  Each
    footprint pixel belongs to the nearest seed of a layer cell.  Territories
    meeting along at least *min_contact_um* of boundary are neighbours: a
    lattice vertex where four territories meet leaves no neighbours across it.
    """
    n = len(voxels)
    spacing = np.asarray(spacing, float)
    offsets = _subvoxel_offsets(spacing, frame, pixel_um)
    shadows = []
    for vox in voxels:
        if len(vox) == 0:
            shadows.append(np.empty((0, 2), np.int64))
            continue
        points = (vox[:, None, :] * spacing + offsets[None]).reshape(-1, 3)
        pixel = np.round(_to_plane(points, frame, pixel_um)).astype(np.int64)
        # one integer per pixel (row offset into the low 32 bits): a 1D unique
        key = np.unique(pixel[:, 0] * _ROW_SPAN + (pixel[:, 1] + _ROW_SPAN // 2))
        shadows.append(np.column_stack([key // _ROW_SPAN, key % _ROW_SPAN - _ROW_SPAN // 2]))
    seeds_cr = _to_plane(np.asarray(seeds_um, float), frame, pixel_um)
    margin = int(np.ceil(closing_um / pixel_um)) + 2
    occupied = [s for s in shadows if len(s)]
    if not occupied:
        raise ValueError('no cell has voxels')
    low = np.min([s.min(axis=0) for s in occupied], axis=0) - margin
    high = np.max([s.max(axis=0) for s in occupied], axis=0) + margin
    width, height = (high - low + 1).astype(int)

    # Footprint: the layer's shadows, the gaps between them closed
    pixel_index = [(s[:, 1] - low[1]) * width + (s[:, 0] - low[0]) for s in shadows]
    counts = np.bincount(np.concatenate(pixel_index), minlength=width * height)
    in_layer = [pixel_index[k] for k in range(n) if layer[k]]
    cast = np.zeros(width * height, bool)
    if in_layer:
        cast[np.concatenate(in_layer)] = True
    cast = cast.reshape(height, width)
    if closing_um > 0:
        grown = ndimage.distance_transform_edt(~cast, sampling=pixel_um) <= closing_um
        footprint = ndimage.distance_transform_edt(grown, sampling=pixel_um) > closing_um
    else:
        footprint = cast

    # Territories: every footprint pixel to the nearest seed of the layer
    owner = np.full((height, width), -1, np.int64)
    seeded = layer & np.isfinite(seeds_cr).all(axis=1)
    rows, cols = np.nonzero(footprint)
    if seeded.any():
        _d, nearest = cKDTree(seeds_cr[seeded] - low).query(np.column_stack([cols, rows]))
        owner[rows, cols] = np.flatnonzero(seeded)[nearest]
    owned = owner[rows, cols]
    keep = owned >= 0
    area, anisotropy, orientation = _moments(rows[keep], cols[keep], owned[keep], n, pixel_um)

    # Neighbours: territories sharing enough boundary (pixel edges between them)
    pairs = []
    for a, b in ((owner[:, :-1], owner[:, 1:]), (owner[:-1, :], owner[1:, :])):
        meet = (a >= 0) & (b >= 0) & (a != b)
        pairs.append(np.minimum(a[meet], b[meet]) * n + np.maximum(a[meet], b[meet]))
    pair, length = np.unique(np.concatenate(pairs), return_counts=True)
    touching = pair[length * pixel_um >= min_contact_um]
    neighbours = np.bincount(np.concatenate([touching // n, touching % n]),
                             minlength=n).astype(float)
    # Edge: territories reaching the rim of the footprint
    rim = footprint & ~ndimage.binary_erosion(footprint, border_value=0)
    edge = np.zeros(n, bool)
    edge[np.unique(owner[rim & (owner >= 0)])] = True

    # The cells' own footprints, and how they sit in their territories
    index = np.concatenate([np.full(len(p), k, np.int64) for k, p in enumerate(pixel_index)])
    pixels = np.concatenate(pixel_index)
    area_f, anisotropy_f, orientation_f = _moments(pixels // width, pixels % width, index, n,
                                                   pixel_um)
    inside = np.bincount(index[owner.ravel()[pixels] == index], minlength=n) * pixel_um ** 2
    with np.errstate(invalid='ignore', divide='ignore'):
        coverage = np.where(seeded & (area > 0), inside / area, np.nan)
        spill = np.where(seeded & (area_f > 0), 1 - inside / area_f, np.nan)
    values = {'territory_area_um2': np.where(seeded, area, np.nan),
              'territory_anisotropy': np.where(seeded, anisotropy, np.nan),
              'territory_orientation': np.where(seeded, orientation, np.nan),
              'territory_neighbours': np.where(seeded, neighbours, np.nan),
              'territory_edge': edge & seeded,
              'footprint_area_um2': np.where(area_f > 0, area_f, np.nan),
              'footprint_anisotropy': anisotropy_f, 'footprint_orientation': orientation_f,
              'territory_coverage': coverage, 'footprint_spill': spill}
    origin = (low[0] * frame[0] + low[1] * frame[1]) * pixel_um
    layer_map = LayerMap(frame=frame, origin_um=origin, pixel_um=pixel_um, footprint=footprint,
                         owner=owner, shadows=counts.reshape(height, width))
    return values, layer_map


# ======================================================================
# Territories and footprints of the layer
# ======================================================================

@dataclass
class _Cells:
    """The arguments of :func:`packing_table`, checked and in shape."""

    voxels: List[np.ndarray]
    spacing: np.ndarray
    seeds: np.ndarray
    normals: np.ndarray        # (n, 3) unit rows
    layer: np.ndarray
    pixel_um: float

    @property
    def mean_normal(self) -> np.ndarray:
        """The normal of the layer as a whole: the mean of its cells' normals."""
        normals = self.normals[self.layer] if self.layer.any() else self.normals
        total = normals[np.isfinite(normals).all(axis=1)].sum(axis=0)
        return total / np.linalg.norm(total)


def _cells(cell_voxels: Sequence[np.ndarray], spacing: Spacing, seeds_um: np.ndarray,
           normals: np.ndarray, layer: Optional[np.ndarray], pixel_um: Optional[float]
           ) -> _Cells:
    n = len(cell_voxels)
    spacing = np.asarray(spacing, float)
    normals = np.asarray(normals, float)
    normals = np.broadcast_to(normals if normals.ndim == 2 else normals[None], (n, 3))
    return _Cells(voxels=[np.asarray(v, np.int64).reshape(-1, 3) for v in cell_voxels],
                  spacing=spacing, seeds=np.asarray(seeds_um, float).reshape(n, 3),
                  normals=normals / np.linalg.norm(normals, axis=1, keepdims=True),
                  layer=np.ones(n, bool) if layer is None else np.asarray(layer, bool),
                  pixel_um=float(spacing[2] if pixel_um is None else pixel_um))


def packing_table(cell_voxels: Sequence[np.ndarray], spacing: Spacing, seeds_um: np.ndarray,
                  normals: np.ndarray, layer: Optional[np.ndarray] = None,
                  pixel_um: Optional[float] = None, closing_um: float = 10.0,
                  min_contact_um: float = 1.0, tangent_planes: bool = False,
                  margin_um: float = 60.0) -> pd.DataFrame:
    """Every cell's territory in the layer and its own footprint in the same plane.

    Parameters
    ----------
    cell_voxels : sequence of ndarray
        (k, 3) voxel indices (z, y, x) of every cell (:func:`cell_voxels`).
    spacing : sequence of float
        Voxel size (z, y, x) in um.
    seeds_um : ndarray
        (n, 3) seeds (z, y, x) in um, the nucleus centroids
        (:func:`nucleus_seeds`); a NaN row seeds nothing.
    normals : ndarray
        (n, 3) the local tissue normal at every cell
        (:func:`shape_descriptors.tissue_up`), or one (3,) normal.
    layer : ndarray, optional
        (n,) bool: the cells of the layer.  Only they cast the footprint and
        seed territories; the others get a footprint and no territory.
    pixel_um : float, optional
        Raster of the plane; default the image's x voxel.
    closing_um : float
        Gaps between the shadows narrower than twice this are closed into the
        footprint; wider ones (vessels, cell-free patches) stay out of it.
    min_contact_um : float
        Boundary two territories must share to count as neighbours.
    tangent_planes : bool
        False: one plane for all, perpendicular to the mean normal.  True:
        every cell in its own tangent plane, perpendicular to its normal,
        among the cells within *margin_um* of its seed -- for a layer that
        bends.
    margin_um : float
        With *tangent_planes*: reach of a cell's own tessellation, beyond
        its territory and the closing.

    Returns
    -------
    DataFrame
        One row per cell: ``TERRITORY_FEATURES`` (area, anisotropy 1 - s2/s1
        of the second moments, orientation of the long axis, neighbours),
        ``territory_edge``, ``FOOTPRINT_FEATURES`` of the cell's shadow,
        ``territory_coverage`` (share of the territory the cell's shadow
        covers), ``footprint_spill`` (share of the shadow outside the own
        territory) and ``plane_tilt_deg`` (angle of the plane's normal from the
        cell's own).  Territory columns are NaN for cells without a territory.
    """
    cells = _cells(cell_voxels, spacing, seeds_um, normals, layer, pixel_um)
    n = len(cells.voxels)
    columns = {key: np.full(n, np.nan) for key in _COLUMNS}
    columns['territory_edge'] = np.zeros(n, bool)
    plane_normals = np.broadcast_to(cells.mean_normal, (n, 3)).copy()

    def tessellate(members, normal):
        return _tessellate([cells.voxels[k] for k in members], cells.spacing,
                           cells.seeds[members], plane_frame(normal), cells.layer[members],
                           cells.pixel_um, closing_um, min_contact_um)[0]

    if not tangent_planes:
        columns.update(tessellate(np.arange(n), cells.mean_normal))
    else:
        centroids = np.array([v.mean(axis=0) * cells.spacing if len(v) else np.full(3, np.nan)
                              for v in cells.voxels])
        seeded = np.isfinite(cells.seeds).all(axis=1, keepdims=True)
        anchors = np.where(seeded, cells.seeds, centroids)
        known = np.flatnonzero(np.isfinite(anchors).all(axis=1)
                               & np.isfinite(cells.normals).all(axis=1))
        tree = cKDTree(anchors[known])
        for i in known:
            near = known[np.sort(tree.query_ball_point(anchors[i], margin_um))]
            values = tessellate(near, cells.normals[i])
            me = int(np.flatnonzero(near == i)[0])
            for key, value in values.items():
                columns[key][i] = value[me]
            plane_normals[i] = cells.normals[i]
    table = pd.DataFrame({key: columns[key] for key in _COLUMNS})
    table['plane_tilt_deg'] = np.degrees(np.arccos(np.clip(
        np.abs(np.sum(plane_normals * cells.normals, axis=1)), 0.0, 1.0)))
    inner = interior_cells(table)
    text = (f'{int(np.isfinite(table["territory_area_um2"]).sum())} cells in the layer: '
            f'{int(inner.sum())} bounded by neighbours, {int(table["territory_edge"].sum())} '
            f'at the rim of the footprint')
    if inner.any():
        median = table[inner].median()
        text += (f'; median territory {median["territory_area_um2"]:.0f} um2 with '
                 f'{median["territory_neighbours"]:.0f} neighbours, the shadow covering '
                 f'{median["territory_coverage"]:.0%} of it')
    report('Territories', text + ('' if not tangent_planes else '; each in its tangent plane'))
    return table


def interior_cells(table: pd.DataFrame) -> np.ndarray:
    """Cells whose territory its neighbours bound on every side: a territory of
    some area that stays off the rim of the footprint, seeded by the cell's own
    nucleus where the table carries ``seed_from_cell`` (:func:`nucleus_seeds`) --
    a territory seeded at the cell's centroid follows its outline."""
    area = table['territory_area_um2'].to_numpy(float)
    inner = np.isfinite(area) & (area > 0) & ~table['territory_edge'].to_numpy(bool)
    if 'seed_from_cell' in table.columns:
        inner &= ~table['seed_from_cell'].to_numpy(bool)
    return inner


def layer_map(cell_voxels: Sequence[np.ndarray], spacing: Spacing, seeds_um: np.ndarray,
              normals: np.ndarray, layer: Optional[np.ndarray] = None,
              pixel_um: Optional[float] = None, closing_um: float = 10.0,
              min_contact_um: float = 1.0) -> LayerMap:
    """The layer in the plane perpendicular to the mean normal, rasterised: the
    footprint, the territories (pixel owners) and the cells' shadows of
    :func:`packing_table` (arguments as there), for display."""
    cells = _cells(cell_voxels, spacing, seeds_um, normals, layer, pixel_um)
    return _tessellate(cells.voxels, cells.spacing, cells.seeds, plane_frame(cells.mean_normal),
                       cells.layer, cells.pixel_um, closing_um, min_contact_um)[1]


# ======================================================================
# Packing tests
# ======================================================================

TERRITORY_PREDICTORS = ('log territory area', 'territory anisotropy', 'territory cos 2theta',
                        'territory sin 2theta', 'territory neighbours')


def territory_predictors(table: pd.DataFrame) -> np.ndarray:
    """What packing can impose, per cell: ``TERRITORY_PREDICTORS`` (the
    orientation as cos and sin of twice the angle: an axis has no sign).

    Returns
    -------
    ndarray
        (n, 5); NaN rows for cells whose territory its neighbours do not bound
        (:func:`interior_cells`) -- an edge territory is partly the cell's own
        outline, through the footprint.
    """
    angle = table['territory_orientation'].to_numpy(float)
    predictors = np.column_stack([np.log(table['territory_area_um2'].to_numpy(float)),
                                  table['territory_anisotropy'].to_numpy(float),
                                  np.cos(2 * angle), np.sin(2 * angle),
                                  table['territory_neighbours'].to_numpy(float)])
    predictors[~interior_cells(table)] = np.nan
    return predictors


def packing_tests(table: pd.DataFrame, elongation: np.ndarray, min_anisotropy: float = 0.1
                  ) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """The packing tests as ``name -> (shape, territory)`` for :func:`packing_scores`.

    On cells bounded by neighbours (:func:`interior_cells`):

    - ``footprint area``: log footprint area from log territory area;
    - ``footprint orientation``: the footprint's axis (cos and sin of twice
      its angle) from the territory's, on cells where both are at least
      *min_anisotropy* anisotropic (the axis of a round shape is noise);
    - ``elongation``: the cell's 3D elongation (form features) from the
      territory's anisotropy;
    - ``footprint anisotropy``: its 2D counterpart, the footprint's anisotropy.

    Parameters
    ----------
    table : DataFrame
        :func:`packing_table`.
    elongation : ndarray
        (n,) the cells' 3D elongation 1 - s2/s1.
    min_anisotropy : float
        Least anisotropy of footprint and territory for the orientation test.

    Returns
    -------
    dict
        Name -> (target (n,) or (n, 2), features (n, p)); NaN where a cell
        takes no part.
    """
    inner = interior_cells(table)

    def only(values):
        values = np.array(values, float)
        values[~inner] = np.nan
        return values

    def axis(angle):
        angle = table[angle].to_numpy(float)
        return np.column_stack([np.cos(2 * angle), np.sin(2 * angle)])

    footprint_axis = axis('footprint_orientation')
    round_ = ~((table['footprint_anisotropy'] >= min_anisotropy)
               & (table['territory_anisotropy'] >= min_anisotropy)).to_numpy()
    footprint_axis[round_] = np.nan
    territory_anisotropy = only(table['territory_anisotropy'])[:, None]
    return {'footprint area': (only(np.log(table['footprint_area_um2'])),
                               only(np.log(table['territory_area_um2']))[:, None]),
            'footprint orientation': (only(footprint_axis), only(axis('territory_orientation'))),
            'elongation': (only(elongation), territory_anisotropy),
            'footprint anisotropy': (only(table['footprint_anisotropy']), territory_anisotropy)}


def axial_difference(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Angle from axis *b* to axis *a* (radians), in [-pi/2, pi/2): axes have no sign."""
    return (np.asarray(a, float) - np.asarray(b, float) + np.pi / 2) % np.pi - np.pi / 2


def _shuffled_within(groups: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """A random permutation that moves every element only within its group."""
    grouped = np.argsort(groups, kind='stable')
    order = np.empty(len(groups), np.int64)
    order[grouped] = np.lexsort((rng.random(len(groups)), groups))
    return order


def orientation_alignment(cell_angle: np.ndarray, territory_angle: np.ndarray,
                          cell_anisotropy: Optional[np.ndarray] = None,
                          territory_anisotropy: Optional[np.ndarray] = None,
                          n_null: int = 999, seed: int = 0,
                          blocks: Optional[np.ndarray] = None) -> Dict:
    """How closely the cells' axes follow their territories' (axial statistics).

    The alignment is the mean of cos 2(cell - territory), weighted by the
    product of the anisotropies -- the axis of a round shape is noise: 1 when
    every cell lies along its territory, 0 without relation, -1 across.  Two
    nulls:

    - *rotation*: every cell turned by a random angle -- is there any
      alignment at all;
    - *shuffle*: the cells' axes (with their anisotropies) dealt to other
      territories, within the same *block* if given -- is there alignment
      beyond the directions the cells share: a preferred direction of the
      tissue, or, shuffled within tiles, of a region.

    Parameters
    ----------
    cell_angle, territory_angle : ndarray
        (n,) axes in radians.
    cell_anisotropy, territory_anisotropy : ndarray, optional
        (n,) weights; 1 when not given.
    n_null : int
        Draws of each null.
    blocks : ndarray, optional
        (n,) group of every cell (e.g. its tile) for the shuffle.

    Returns
    -------
    dict
        ``alignment``, ``difference`` (n,) cell - territory in [-pi/2, pi/2)
        (NaN where either is missing), ``rotation_null``, ``shuffle_null``
        (the statistic under each), ``rotation_p``, ``shuffle_p`` (share of
        draws reaching the alignment, counting it), ``n_cells``.
    """
    cell = np.asarray(cell_angle, float).ravel()
    territory = np.asarray(territory_angle, float).ravel()
    ones = np.ones(len(cell))
    wc = ones if cell_anisotropy is None else np.asarray(cell_anisotropy, float).ravel()
    wt = ones if territory_anisotropy is None else np.asarray(territory_anisotropy,
                                                              float).ravel()
    valid = np.isfinite(cell) & np.isfinite(territory) & np.isfinite(wc) & np.isfinite(wt)
    c, t, a, b = cell[valid], territory[valid], wc[valid], wt[valid]
    groups = (np.zeros(len(c), np.int64) if blocks is None
              else np.unique(np.asarray(blocks)[valid], return_inverse=True)[1].ravel())

    def statistic(delta, weight):
        return float(np.sum(weight * np.cos(2 * delta)) / np.sum(weight))

    observed = statistic(c - t, a * b)
    rng = np.random.default_rng(seed)
    rotation = np.array([statistic(c - t + rng.uniform(0, np.pi, len(c)), a * b)
                         for _ in range(n_null)])
    shuffle = []
    for _ in range(n_null):
        order = _shuffled_within(groups, rng)
        shuffle.append(statistic(c[order] - t, a[order] * b))
    shuffle = np.array(shuffle)
    difference = np.full(len(cell), np.nan)
    difference[valid] = axial_difference(c, t)
    return {'alignment': observed, 'difference': difference,
            'rotation_null': rotation, 'shuffle_null': shuffle,
            'rotation_p': float((1 + np.sum(rotation >= observed)) / (1 + n_null)),
            'shuffle_p': float((1 + np.sum(shuffle >= observed)) / (1 + n_null)),
            'n_cells': int(valid.sum())}


def _pooled_score(target: np.ndarray, features: np.ndarray, positions_um: np.ndarray,
                  block_um: float, n_estimators: int, seed: int) -> Tuple[float, int]:
    """Spatial-block CV R2 of every target column (:func:`shape_function.prediction_table`),
    pooled over the columns by their variance, and the number of tiles."""
    table = sf.prediction_table({str(k): target[:, k] for k in range(target.shape[1])},
                                {'territory': features}, positions_um, block_um=block_um,
                                n_estimators=n_estimators, seed=seed)
    total = np.sum((target - target.mean(axis=0)) ** 2, axis=0)
    return (float(np.sum(table['score'].to_numpy() * total) / total.sum()),
            int(table['n_tiles'].iloc[0]))


def packing_scores(tests: Dict[str, Tuple[np.ndarray, np.ndarray]], positions_um: np.ndarray,
                   block_um: float = 100.0, n_permutations: int = 50, n_estimators: int = 200,
                   seed: int = 0) -> pd.DataFrame:
    """How much of each shape its territory predicts, against shuffled shapes.

    Every test (:func:`packing_tests`) is scored by a random forest from the
    territory to the shape in folds of whole tiles of *block_um*
    (:func:`shape_function.prediction_table`), as R^2 of the out-of-fold
    predictions -- pooled over the columns of a two-column target such as an
    axis.  The null keeps every cell where it is, with its territory, and
    deals the shapes out at random among the cells.  A forest fitted to
    shuffled shapes scores below 0 out of fold (about -0.1 at a thousand
    cells), so a weak link can stay below 0 as well: read the score against
    the shuffled ones, and an orientation also by :func:`orientation_alignment`.

    Parameters
    ----------
    tests : dict
        Name -> (target (n,) or (n, k), features (n, p)); cells with a
        missing value in either stay out.
    positions_um : ndarray
        (n, 3) positions (x, y, z) in um, for the tiles.
    n_permutations : int
        Shuffles of the null; 0 for none.

    Returns
    -------
    DataFrame
        ``test``, ``metric``, ``score``, ``null_mean``, ``null_95`` (95th
        percentile of the shuffled scores), ``p`` (share of shuffles reaching
        the score, counting it; NaN without shuffles), ``n_cells``,
        ``n_tiles``.
    """
    positions = np.asarray(positions_um, float)
    rng = np.random.default_rng(seed)
    rows = []
    for name, (target, features) in tests.items():
        y = np.asarray(target, float).reshape(len(positions), -1)
        x = np.asarray(features, float).reshape(len(positions), -1)
        valid = np.isfinite(y).all(axis=1) & np.isfinite(x).all(axis=1)
        y, x, where = y[valid], x[valid], positions[valid]
        score, tiles = _pooled_score(y, x, where, block_um, n_estimators, seed)
        null = np.array([_pooled_score(y[rng.permutation(len(y))], x, where, block_um,
                                       n_estimators, seed)[0] for _ in range(n_permutations)])
        rows.append({'test': name, 'metric': 'R2', 'score': score,
                     'null_mean': float(null.mean()) if len(null) else np.nan,
                     'null_95': float(np.percentile(null, 95)) if len(null) else np.nan,
                     'p': float((1 + np.sum(null >= score)) / (1 + len(null))) if len(null)
                     else np.nan,
                     'n_cells': int(valid.sum()), 'n_tiles': tiles})
    return pd.DataFrame(rows)


# ======================================================================
# Packed and intrinsic shape
# ======================================================================

def cross_fitted(values: np.ndarray, predictors: np.ndarray, positions_um: np.ndarray,
                 block_um: float = 100.0, n_splits: int = 5, n_estimators: int = 200,
                 seed: int = 0) -> Dict[str, np.ndarray]:
    """What packing predicts of every shape value, and what is left.

    Each column of *values* is predicted from the territory by a random
    forest (as in :mod:`shape_function`) trained on the other folds of whole
    tiles: no cell is predicted by a model that saw it, or saw its
    neighbours in the same tile.  The prediction is the cell's *packed*
    part, the residual its *intrinsic* part.

    Parameters
    ----------
    values : ndarray
        (n,) or (n, k) shape values: the shape embedding, named descriptors,
        archetype weights.
    predictors : ndarray
        (n, p) the territory (:func:`territory_predictors`); rows with a
        missing value get neither part.
    positions_um : ndarray
        (n, 3) positions (x, y, z) in um, for the tiles.

    Returns
    -------
    dict
        ``packed`` and ``intrinsic`` (n, k), ``explained`` (k,): the R^2 of
        the out-of-fold predictions, the share of each column packing
        explains.
    """
    y = np.asarray(values, float)
    y = y.reshape(len(y), -1)
    x = np.asarray(predictors, float).reshape(len(y), -1)
    rows = np.flatnonzero(np.isfinite(x).all(axis=1))
    packed = np.full(y.shape, np.nan)
    folds = sf.blocked_folds(sf.spatial_blocks(np.asarray(positions_um, float)[rows], block_um),
                             n_splits, seed)
    for k in range(y.shape[1]):
        known = np.isfinite(y[rows, k])
        for train, test in folds:
            train = train[known[train]]
            model = RandomForestRegressor(n_estimators=n_estimators, max_depth=12,
                                          min_samples_leaf=5, n_jobs=-1, random_state=seed)
            model.fit(x[rows[train]], y[rows[train], k])
            packed[rows[test], k] = model.predict(x[rows[test]])
    intrinsic = y - packed
    explained = np.full(y.shape[1], np.nan)
    for k in range(y.shape[1]):
        scored = np.isfinite(intrinsic[:, k])
        if scored.sum() > 1:
            total = np.sum((y[scored, k] - y[scored, k].mean()) ** 2)
            explained[k] = 1 - np.sum(intrinsic[scored, k] ** 2) / total
    return {'packed': packed, 'intrinsic': intrinsic, 'explained': explained}


# ======================================================================
# Plots
# ======================================================================

def plot_territories(layer_map: LayerMap, table: pd.DataFrame,
                     window_um: Optional[Sequence[float]] = None, title: Optional[str] = None):
    """The territories over the cells' shadows.

    Shadows grey (darker where cells overlap in the projection), territory
    boundaries and the rim of the footprint dark, edge territories tinted.

    Parameters
    ----------
    layer_map : LayerMap
        :func:`layer_map`.
    table : DataFrame
        :func:`packing_table` of the same cells (for the edge flags).
    window_um : sequence of float, optional
        ``(u0, v0, width, height)`` in um from the map's first pixel; the
        whole map when None.
    """
    from plot_style import ACCENT_ORANGE, finalize_plot, get_subplots
    from matplotlib.colors import to_rgb

    owner, pixel = layer_map.owner, layer_map.pixel_um
    rgb = np.ones(owner.shape + (3,))
    rgb[layer_map.footprint] = 0.93
    rgb[layer_map.shadows > 0] = 0.66
    rgb[layer_map.shadows > 1] = 0.45
    edge = np.append(table['territory_edge'].to_numpy(bool), False)    # owner -1: no cell
    tinted = edge[owner]
    rgb[tinted] = 0.6 * rgb[tinted] + 0.4 * np.array(to_rgb(ACCENT_ORANGE))
    boundary = np.zeros(owner.shape, bool)
    boundary[:, :-1] |= owner[:, :-1] != owner[:, 1:]
    boundary[:-1, :] |= owner[:-1, :] != owner[1:, :]
    rgb[boundary] = 0.1
    u0, v0 = 0.0, 0.0
    if window_um is not None:
        u0, v0, width, height = window_um
        c0, r0 = int(round(u0 / pixel)), int(round(v0 / pixel))
        rgb = rgb[r0:r0 + int(round(height / pixel)), c0:c0 + int(round(width / pixel))]
    rows, cols = rgb.shape[:2]
    scale = 14.0 / max(cols, rows)
    fig, ax = get_subplots(1, 1, figsize=(max(4.0, cols * scale), max(3.0, rows * scale) + 0.6))
    ax.imshow(rgb, interpolation='nearest',
              extent=(u0, u0 + cols * pixel, v0 + rows * pixel, v0))
    ax.set_xlabel('u (um, the image x turned into the plane)')
    ax.set_ylabel('v (um)')
    ax.set_title(title or 'Territories (lines) over the cells\' shadows; edge territories tinted')
    finalize_plot(fig)
    return fig


def _score_text(scores: pd.DataFrame, test: str) -> str:
    if test not in scores.index:
        return ''
    row = scores.loc[test]
    text = f"CV R2 {row['score']:.2f}"
    if np.isfinite(row.get('null_95', np.nan)):
        text += f" (shuffled 95%: {row['null_95']:.2f}, p {row['p']:.3g})"
    return text


def plot_packing(table: pd.DataFrame, scores: pd.DataFrame, alignment: Dict,
                 elongation: np.ndarray, title: Optional[str] = None):
    """The packing tests on the cells bounded by neighbours: footprint against
    territory area, the axial difference between footprint and territory
    orientation (against a uniform spread), elongation against the
    territory's anisotropy.

    Parameters
    ----------
    table : DataFrame
        :func:`packing_table`.
    scores : DataFrame
        :func:`packing_scores` of :func:`packing_tests`.
    alignment : dict
        :func:`orientation_alignment` of the same cells.
    elongation : ndarray
        (n,) the cells' 3D elongation.
    """
    from plot_style import CATEGORICAL_COLORS, finalize_plot, get_subplots

    inner = interior_cells(table)
    scores = scores.set_index('test') if 'test' in scores.columns else scores
    fig, axes = get_subplots(1, 3, figsize=(17, 5.2))
    ax = axes[0]
    territory, footprint = (table.loc[inner, c].to_numpy(float)
                            for c in ('territory_area_um2', 'footprint_area_um2'))
    ax.scatter(territory, footprint, s=6, alpha=0.5, color=CATEGORICAL_COLORS[0])
    ax.set_xscale('log')
    ax.set_yscale('log')
    reach = [min(territory.min(), footprint.min()), max(territory.max(), footprint.max())]
    ax.plot(reach, reach, ls='--', lw=1, color='#888888')
    ax.set_xlabel('territory area (um2)')
    ax.set_ylabel('footprint area (um2)')
    ax.set_title('Area: ' + _score_text(scores, 'footprint area'), fontsize=10)

    ax = axes[1]
    difference = np.degrees(np.abs(np.asarray(alignment['difference'], float)))
    difference = difference[np.isfinite(difference)]
    ax.hist(difference, bins=np.arange(0, 91, 10), color=CATEGORICAL_COLORS[1])
    ax.axhline(len(difference) / 9, ls='--', lw=1, color='#888888')
    ax.set_xlabel('|footprint - territory orientation| (deg)')
    ax.set_ylabel('cells (dashed: no relation)')
    shuffled = np.percentile(alignment['shuffle_null'], 95) if len(alignment['shuffle_null']) \
        else np.nan
    ax.set_title(f"Orientation: alignment {alignment['alignment']:.2f} (shuffled 95%: "
                 f"{shuffled:.2f}); " + _score_text(scores, 'footprint orientation'), fontsize=10)

    ax = axes[2]
    ax.scatter(table.loc[inner, 'territory_anisotropy'], np.asarray(elongation, float)[inner],
               s=6, alpha=0.5, color=CATEGORICAL_COLORS[2])
    ax.set_xlabel('territory anisotropy')
    ax.set_ylabel('cell elongation (3D)')
    ax.set_title('Elongation: ' + _score_text(scores, 'elongation'), fontsize=10)
    if title:
        fig.suptitle(title)
    finalize_plot(fig)
    return fig


def plot_explained(explained: pd.Series, title: Optional[str] = None):
    """The share of every shape value its territory explains (out-of-fold R2
    of :func:`cross_fitted`), one bar each; the rest is intrinsic."""
    from plot_style import CATEGORICAL_COLORS, finalize_plot, get_subplots

    values = pd.Series(explained, dtype=float)
    fig, ax = get_subplots(1, 1, figsize=(7.5, 1.0 + 0.28 * len(values)))
    ax.barh(np.arange(len(values)), values.to_numpy(), color=CATEGORICAL_COLORS[0])
    ax.axvline(0.0, color='#888888', lw=1)
    ax.set_yticks(np.arange(len(values)))
    ax.set_yticklabels(values.index)
    ax.invert_yaxis()
    ax.set_xlabel('share packing explains (out-of-fold R2 from the territory)')
    ax.set_title(title or 'Packed share of each shape value')
    finalize_plot(fig)
    return fig
