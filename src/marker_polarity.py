"""Where each marker sits inside each cell (notebook H v2, MARKER INTENSITY).

Per cell and marker channel:

- ``offset_up``: the intensity-weighted centre less the cell's geometric
  centre, along the cell's "up" -- the local tissue normal
  (:func:`shape_descriptors.tissue_up`) -- over the cell's height
  (:func:`shape_descriptors.height_extent`).  0 for a marker spread like the
  cell's volume, positive towards the tissue surface; a marker filling the
  upper half of a cuboid cell reads 0.25.
- ``offset_lateral``: the sideways part of that offset over the cell's
  lateral RMS spread, as ``pol_nucleus_lateral``.
- ``shell_core``: the mean intensity within ``shell_um`` of the surface over
  the mean deeper inside.  Blur dims the shell of an evenly filled cell and
  the nucleus empties the core of a cytoplasmic marker, so it is read
  against a cytoplasmic reference in the same cell rather than against 1.

The channels are read as the INTENSITY step reads them (morphology_inputs),
on the masks as extracted (:func:`cells_in_image`).  Controls: the loss of
intensity per um of depth below the tissue surface
(:func:`depth_attenuation`), undone voxel by voxel; the chromatic Z offsets
between the channels (:mod:`channel_zshift`), every channel moved into one
frame before it is read; and the nuclear stain's centre against the nucleus
labels (:func:`polarity_summary`).

Masks are binary (z, y, x) arrays with the image's anisotropic voxel size;
the surface lies on the voxel faces, as in :mod:`shape_descriptors`.
"""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Callable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import ndimage, special, stats
from threadpoolctl import threadpool_limits

import shape_descriptors as sd
from channel_zshift import plant_z_shift

MEASURES = ('offset_up', 'offset_lateral', 'shell_core')
Z_PAD = 2    # planes read beyond a cell's box to move a channel along Z


# ======================================================================
# One cell
# ======================================================================

@dataclass(frozen=True)
class CellGeometry:
    """A cell's voxels in its tissue frame -- what all its markers share.

    Attributes
    ----------
    index : tuple of ndarray
        The cell's voxels in its mask array (``np.nonzero`` order).
    height : ndarray
        (n,) um along up from the geometric centre.
    lateral : ndarray
        (n, 3) um sideways from the axis through the centre.
    shell : ndarray
        (n,) bool: within the shell depth of the surface.
    extent : float
        Height of the cell from face to face along up, um.
    spread : float
        RMS distance of the voxels from the axis, um.
    """

    index: Tuple[np.ndarray, ...]
    height: np.ndarray
    lateral: np.ndarray
    shell: np.ndarray
    extent: float
    spread: float


def _shell_structure(spacing: Sequence[float], shell_um: float) -> np.ndarray:
    """Voxel offsets whose box comes within *shell_um* of a voxel's centre,
    and the six face neighbours.

    The box of the voxel k steps away along an axis of spacing s starts
    (|k| - 1/2) s from the centre: the faces, not the centres, of the
    outside voxels are the surface.  With anisotropic voxels the nearest
    outside centre is often not the nearest face (a 2 um plane's top face
    lies 1 um above its centres, the side pixel 1.6 um away is closer by
    centre), so no distance transform to the centres reads this depth.
    """
    reach = [max(1, int(np.floor(shell_um / s + 0.5 + 1e-9))) for s in spacing]
    steps = np.meshgrid(*[np.arange(-n, n + 1) for n in reach], indexing='ij')
    gap = sum((np.maximum(np.abs(k) - 0.5, 0.0) * s) ** 2 for k, s in zip(steps, spacing))
    structure = gap <= shell_um ** 2 + 1e-9
    # The six face neighbours: the outermost voxel layer is always shell
    structure |= np.pad(ndimage.generate_binary_structure(3, 1),
                        [(n - 1, n - 1) for n in reach])
    return structure


def _surface_shell(inside: np.ndarray, spacing: Sequence[float],
                   shell_um: float) -> np.ndarray:
    """Voxels whose centre lies within *shell_um* of the surface, and the
    outermost voxel layer whatever its depth (it holds the membrane even
    where the Z step is coarser than twice the shell).  The edge of the
    array is surface: a cell cut by the image has its surface at the cut."""
    core = ndimage.binary_erosion(inside, _shell_structure(spacing, shell_um),
                                  border_value=0)
    return inside & ~core


def cell_geometry(mask: np.ndarray, spacing: Sequence[float], up: Sequence[float],
                  shell_um: float = 1.0) -> CellGeometry:
    """Where every voxel of a cell lies along its up and below its surface.

    Parameters
    ----------
    mask : ndarray
        Binary cell mask (z, y, x).
    spacing : sequence of float
        Its voxel size (z, y, x) in um.
    up : sequence of float
        (z, y, x) direction towards the tissue surface.
    shell_um : float
        Depth below the surface that counts as shell.

    Returns
    -------
    CellGeometry
    """
    up = np.asarray(up, float) / np.linalg.norm(up)
    inside = np.asarray(mask) > 0.5
    index = np.nonzero(inside)
    points = np.stack(index, axis=1) * np.asarray(spacing, float)
    offsets = points - points.mean(axis=0)
    # Multiply-adds, not a BLAS product: cells are measured on threads
    height = (offsets * up).sum(axis=1)
    lateral = offsets - height[:, None] * up
    low, high = sd.height_extent(inside, spacing, up)
    spread = float(np.sqrt(np.mean(np.sum(lateral ** 2, axis=1))))
    shell = _surface_shell(inside, spacing, shell_um)[index]
    return CellGeometry(index, height, lateral, shell, high - low, spread)


def _ratio(shell: np.ndarray, core: np.ndarray) -> float:
    if shell.size == 0 or core.size == 0:
        return np.nan
    outer, inner = shell.mean(), core.mean()
    if inner > 0:
        return float(outer / inner)
    return np.inf if outer > 0 else np.nan


def marker_polarity(geometry: CellGeometry, intensity: np.ndarray,
                    attenuation: float = 0.0) -> np.ndarray:
    """Where a marker sits in one cell.

    Parameters
    ----------
    geometry : CellGeometry
        From :func:`cell_geometry`.
    intensity : ndarray
        The marker on the cell's mask array (same shape).
    attenuation : float
        Loss per um of depth below the tissue surface, along up: the
        intensity seen is ``exp(-attenuation * depth)`` of the true one, so
        each voxel is weighted by ``exp(-attenuation * height)``.

    Returns
    -------
    ndarray
        ``MEASURES``: offset_up and offset_lateral (NaN without signal),
        shell_core (NaN without a core or without signal; inf for a dark
        core under a bright shell).
    """
    values = np.asarray(intensity)[geometry.index].astype(float)
    if attenuation:
        values = values * np.exp(-attenuation * geometry.height)
    total = values.sum()
    offset_up = offset_lateral = np.nan
    if total > 0:
        offset_up = float((values * geometry.height).sum() / total / geometry.extent)
        sideways = (values[:, None] * geometry.lateral).sum(axis=0) / total
        if geometry.spread > 0:
            offset_lateral = float(np.sqrt(np.sum(sideways ** 2)) / geometry.spread)
    shell_core = _ratio(values[geometry.shell], values[~geometry.shell])
    return np.array([offset_up, offset_lateral, shell_core])


# ======================================================================
# A dataset
# ======================================================================

def _map(fn: Callable, items: Sequence, n_jobs: int) -> list:
    """``fn(item)`` for every item, in order: on threads, or one by one for
    ``n_jobs == 1``.  On threads BLAS runs single-threaded, as in pipeline
    v2's ``map_cells``: OpenBLAS entered from several threads with threads of
    its own kills the interpreter."""
    if n_jobs == 1:
        return [fn(item) for item in items]
    with threadpool_limits(limits=1, user_api='blas'):
        with ThreadPoolExecutor(min(16, os.cpu_count() or 1)) as pool:
            return list(pool.map(fn, items))


def linear_z_shift(volume: np.ndarray, shift_um: float, voxel_z_um: float) -> np.ndarray:
    """The volume with its content moved by *shift_um* towards higher z, by
    linear interpolation along Z.

    For fields with steps -- a label, a stain cut to a label.  Its weights
    are never negative, so nothing rings and nothing is clipped: mass and
    the first moment move exactly, where the cubic B-spline of
    :func:`channel_zshift.plant_z_shift` rings at a step and its clip at
    zero holds the moment back.  The faces repeat the edge plane.

    Parameters
    ----------
    volume : ndarray
        (Z, Y, X) field.
    shift_um : float
        Distance in um; positive moves the content to higher z.
    voxel_z_um : float
        Plane spacing in um.

    Returns
    -------
    ndarray
        float32, same shape.
    """
    return ndimage.shift(np.asarray(volume, np.float32), (shift_um / voxel_z_um, 0.0, 0.0),
                         order=1, mode='nearest')


def _in_frame(read: Callable[[tuple], np.ndarray], box: tuple, planes: int,
              shift_um: float, voxel_z_um: float,
              move: Callable = plant_z_shift) -> np.ndarray:
    """A field in a cell's box, moved *shift_um* towards higher z.

    Parameters
    ----------
    read : callable
        The field in a box (a tuple of slices).
    box : tuple of slice
        The cell's box (z, y, x).
    planes : int
        Planes of the image.  The box is read ``Z_PAD`` planes deeper above
        and below, within them, so that what moves into it comes from the
        image, not from its faces repeated.
    shift_um : float
        Distance in um; 0 reads the field as it is.
    voxel_z_um : float
        Plane spacing in um.
    move : callable
        ``move(volume, shift_um, voxel_z_um)``:
        :func:`channel_zshift.plant_z_shift` (cubic B-spline along Z) for an
        image, :func:`linear_z_shift` for a field with steps.

    Returns
    -------
    ndarray
        The field in *box*, float32 when moved.
    """
    if not shift_um:
        return read(box)
    start = max(box[0].start - Z_PAD, 0)
    stop = min(box[0].stop + Z_PAD, planes)
    moved = move(read((slice(start, stop),) + tuple(box[1:])), shift_um, voxel_z_um)
    return moved[box[0].start - start:box[0].stop - start]


def cells_in_image(pipeline) -> Tuple[list, Tuple[float, float, float], np.ndarray]:
    """The cells of a ``MorphologyPipeline`` on the image's grid.

    Returns
    -------
    cells : list
        ``(label_id, mask, bbox)`` as extracted from the labels -- not the
        masks mask preprocessing resampled onto cubic voxels.
    spacing : tuple of float
        The image's voxel size (z, y, x) in um.
    normals : ndarray
        (n, 3) every cell's up, from ``compute_cell_polarity``.

    Raises
    ------
    ValueError
        No tissue normals yet.
    """
    if getattr(pipeline, 'tissue_normals', None) is None:
        raise ValueError('No tissue normals -- run Feature Extraction with form, pose and '
                         'polarity (compute_cell_polarity) first')
    cells = getattr(pipeline, 'original_masks_for_autoencoder', None) or pipeline.individual_masks
    spacing = tuple(float(v) for v in pipeline.original_voxel_spacing)
    return list(cells), spacing, np.asarray(pipeline.tissue_normals, float)


def _note(name: str, rows: np.ndarray) -> str:
    with np.errstate(invalid='ignore'):
        found = np.isfinite(rows[:, 0])
        median = np.nanmedian(rows[:, 0]) if found.any() else np.nan
        ratio = np.nanmedian(rows[:, 2]) if np.isfinite(rows[:, 2]).any() else np.nan
    return (f'{name}: {int(found.sum())} cells, centre {median:+.3f} of the height up, '
            f'shell/core {ratio:.2f} (medians)')


def measure_marker_polarity(path, text: str, cells: Sequence, spacing: Sequence[float],
                            normals: np.ndarray, shape: Sequence[int],
                            nuclei: Optional[np.ndarray] = None,
                            nuclear_marker: Optional[str] = None, shell_um: float = 1.0,
                            attenuation: Optional[Mapping[str, float]] = None,
                            z_offsets_um: Optional[Mapping[str, float]] = None,
                            n_jobs: int = -1) -> Tuple[pd.DataFrame, List[str]]:
    """Where every marker of a channel field sits in every cell.

    The image is read as the INTENSITY step reads it
    (:func:`morphology_inputs.measure_channels`): one entry of the channel
    field at a time, named after the file's channels, each channel read in
    chunks; every cell is read in its box.

    Parameters
    ----------
    path : str or Path
        Image with the markers (``.ims``, or a ``.tif``).
    text : str
        Channel field: ``0, 3, c0+c2``.
    cells : sequence
        ``(label_id, mask, bbox)`` on the image's grid (:func:`cells_in_image`).
    spacing : sequence of float
        The image's voxel size (z, y, x) in um.
    normals : ndarray
        (n, 3) every cell's up (z, y, x).
    shape : sequence of int
        The labels' shape; a marker of another shape is skipped.
    nuclei : ndarray, optional
        Nucleus labels carrying their cell's label (notebook G): adds
        ``nucleus_*``, the nucleus within its cell as an even marker.
    nuclear_marker : str, optional
        The nuclear stain among the markers (``Hoechst``): with *nuclei*,
        adds ``<marker>_in_nucleus_*``, the stain weighted within the nucleus
        label only.  Against ``nucleus_*`` it reads the channel's registration
        with the labels (a chromatic Z shift), apart from the stain of other
        cells' nuclei inside the mask that the whole-cell read includes.
    shell_um : float
        Depth below the surface that counts as shell.
    attenuation : mapping, optional
        Marker name -> loss per um of depth below the tissue surface
        (:func:`depth_attenuation`); those markers are read corrected.
    z_offsets_um : mapping, optional
        Marker name -> where its image lies along Z against a common frame,
        in um, + towards higher z (:mod:`channel_zshift`).  Each marker is
        moved by minus its offset before it is read
        (:func:`channel_zshift.plant_z_shift`), so that all read in the frame
        of offset 0; ``'nucleus'`` moves the nucleus labels, by the offset of
        the stain they were segmented from, and the nuclear marker within its
        nucleus with them (:func:`linear_z_shift`).  Offsets against the
        cell's centre take the masks to lie in that frame; offsets between
        markers in the same cell depend on it far less (only through what the
        mask cuts off).
    n_jobs : int
        1: one cell after the other; otherwise threads.

    Returns
    -------
    tuple
        (table with ``label_id`` and ``<marker>_<measure>`` for ``MEASURES``,
        one line per marker for the notebook to print).
    """
    import morphology_inputs as mi
    from channel_expression import evaluate_spec

    spacing = tuple(float(v) for v in spacing)
    attenuation = dict(attenuation or {})
    z_offsets = dict(z_offsets_um or {})
    planes = int(shape[0])
    boxes = [tuple(slice(item[2][2 * a], item[2][2 * a + 1]) for a in range(3))
             for item in cells]
    geometries = _map(lambda k: cell_geometry(cells[k][1], spacing, normals[k], shell_um),
                      range(len(cells)), n_jobs)
    table = pd.DataFrame({'label_id': [item[0] for item in cells]})
    notes = []

    def add(name, rows):
        for k, measure in enumerate(MEASURES):
            table[f'{name}_{measure}'] = rows[:, k]

    def stack(rows):
        return np.reshape(rows, (-1, len(MEASURES)))

    def moved(name):
        shift = -float(z_offsets.get(name, 0.0))
        return shift, f', moved {shift:+g} um along Z' if shift else ''

    nucleus_shift, nucleus_moved = moved('nucleus')

    def own_nucleus(box, label_id, stain=None):
        # The label, or the stain within it: the stain moved against the
        # label as recorded, the product moved with the label as one field,
        # linearly (it has steps), so that both first moments move alike
        def read(b):
            label = nuclei[b] == label_id
            return label if stain is None else stain(b) * label
        return _in_frame(read, box, planes, nucleus_shift, spacing[0], linear_z_shift)

    load = mi._channel_loader(path)
    for name, spec in mi.intensity_entries(text, mi.image_channel_names(path)):
        image = evaluate_spec(spec, load)
        if tuple(image.shape) != tuple(shape):
            notes.append(f'{name}: skipped -- image shape {image.shape} differs from the '
                         f'labels {tuple(shape)}')
            continue
        loss = float(attenuation.get(name, 0.0))
        shift, note = moved(name)
        within = nuclei is not None and name == nuclear_marker

        def against_labels(b):
            return _in_frame(lambda c: image[c], b, planes, shift - nucleus_shift, spacing[0])

        rows, own = [], []
        for g, box, item in zip(geometries, boxes, cells):
            rows.append(marker_polarity(
                g, _in_frame(lambda b: image[b], box, planes, shift, spacing[0]), loss))
            if within:
                own.append(marker_polarity(g, own_nucleus(box, item[0], against_labels), loss))
        rows = stack(rows)
        add(name, rows)
        notes.append(_note(name, rows)
                     + (f', corrected for {loss:g} per um of depth' if loss else '') + note)
        if within:
            add(f'{name}_in_nucleus', stack(own))
        del image
    if nuclei is not None:
        rows = stack([marker_polarity(g, own_nucleus(box, item[0]))
                      for g, box, item in zip(geometries, boxes, cells)])
        add('nucleus', rows)
        notes.append(_note('nucleus', rows) + ' -- its label within the cell' + nucleus_moved)
    return table, notes


# ======================================================================
# Controls and summaries over the cells
# ======================================================================

def depth_attenuation(table: pd.DataFrame, markers: Sequence[str],
                      depth: str = 'layer_depth_um', confidence: float = 0.95
                      ) -> pd.DataFrame:
    """Loss of every marker's intensity per um of depth below the tissue surface.

    The Theil-Sen slope of the log of the cells' mean intensities against
    their depth, cells without signal left out.  Across cells, so a marker
    whose expression changes with depth reads that change too.

    Parameters
    ----------
    table : DataFrame
        One row per cell: ``<marker>_mean`` (the INTENSITY step) and *depth*.
    markers : sequence of str
        The markers.
    depth : str
        Column of the depth in um (``layer_depth_um`` of the tissue step).
    confidence : float
        Of the interval.

    Returns
    -------
    DataFrame
        Indexed by marker: ``per_um`` (positive: dimmer deeper -- the
        ``attenuation`` of :func:`marker_polarity`), its interval ``low`` and
        ``high``, and the ``n`` cells used.
    """
    rows = {}
    for marker in markers:
        values = table[f'{marker}_mean'].to_numpy(float)
        where = table[depth].to_numpy(float)
        keep = np.isfinite(values) & np.isfinite(where) & (values > 0)
        row = dict(per_um=np.nan, low=np.nan, high=np.nan, n=int(keep.sum()))
        if keep.sum() >= 3:
            slope, _intercept, low, high = stats.theilslopes(np.log(values[keep]), where[keep],
                                                             confidence)
            row.update(per_um=-slope, low=-high, high=-low)
        rows[marker] = row
    return pd.DataFrame.from_dict(rows, orient='index')


def _median_interval(values: np.ndarray, confidence: float = 0.95
                     ) -> Tuple[float, float, float]:
    """Median and its order-statistic interval (the sign test inverted)."""
    x = np.sort(values[~np.isnan(values)])
    n = len(x)
    if n == 0:
        return np.nan, np.nan, np.nan
    j = max(1, int(stats.binom.ppf((1 - confidence) / 2, n, 0.5)))
    return float(np.median(x)), float(x[j - 1]), float(x[n - j])


def _sign_test(values: np.ndarray, centre: float = 0.0) -> Tuple[float, float]:
    """Share of the values above *centre* (ties left out), two-sided sign-test p."""
    x = values[~np.isnan(values)] - centre
    above, below = int((x > 0).sum()), int((x < 0).sum())
    if above + below == 0:
        return np.nan, np.nan
    return above / (above + below), float(stats.binomtest(above, above + below).pvalue)


def _q_values(p: np.ndarray) -> np.ndarray:
    from morphology_continuum import benjamini_hochberg

    q = np.full(len(p), np.nan)
    finite = np.isfinite(p)
    if finite.any():
        q[finite] = benjamini_hochberg(p[finite])
    return q


def polarity_summary(table: pd.DataFrame, markers: Sequence[str],
                     reference: Optional[str] = None,
                     control: Tuple[str, str] = ('Hoechst', 'nucleus'),
                     minimum_mean: Optional[float] = None,
                     alpha: float = 0.05, confidence: float = 0.95) -> pd.DataFrame:
    """Where every marker sits over the cells, and whether its offset along up
    exceeds what the controls allow.

    The control is the measure's own error on a structure of known place:
    the per-cell offset of the nuclear stain's centre less that of the cell's
    nucleus label (``<control[0]>_offset_up - <control[1]>_offset_up``) --
    ``('Hoechst', 'nucleus')`` over the whole cell, which includes the stain
    of other cells' nuclei inside the mask, or ``('Hoechst_in_nucleus',
    'nucleus')`` within the nucleus, the channel's registration with the
    labels (``nuclear_marker`` of :func:`measure_marker_polarity`).  A
    marker is *beyond* the controls when its median offset differs from 0
    (sign test, Benjamini-Hochberg q below *alpha*) and its interval lies
    wholly outside +-bound, the far end of the control's interval: an offset
    smaller than the amount by which the stain misses the nucleus is not read
    as polarity.

    Parameters
    ----------
    table : DataFrame
        One row per cell, ``<marker>_<measure>`` (:func:`measure_marker_polarity`).
    markers : sequence of str
        The markers to summarise.
    reference : str, optional
        A marker to compare with in the same cell (``vs_<reference>``: the
        median of the offset less the reference's) -- cancels what both
        markers share, e.g. depth attenuation of similar size.
    control : tuple of str
        The Hoechst marker and the nucleus.
    minimum_mean : float, optional
        Leave out of a marker's row the cells whose ``<marker>_mean`` (the
        INTENSITY step) lies below it: where an unstained cell's centre
        sits is noise.
    alpha, confidence : float
        False discovery rate; level of the intervals.

    Returns
    -------
    DataFrame
        One row per marker and one for the control: ``n``, ``offset_up``
        (median) with ``offset_low`` / ``offset_high``, ``apical`` (share of
        cells above 0), ``p``, ``q``, ``lateral`` (median), ``shell_core``
        (median) with ``shell_low`` / ``shell_high`` and ``shell_share``
        (share above 1), ``vs_<reference>``, ``bound`` and ``beyond``.
    """
    def describe(offset):
        median, low, high = _median_interval(offset, confidence)
        share, p = _sign_test(offset)
        return dict(n=int((~np.isnan(offset)).sum()), offset_up=median, offset_low=low,
                    offset_high=high, apical=share, p=p)

    def column(name, kept=None):
        if name not in table.columns:
            return None
        values = table[name].to_numpy(float)
        return values if kept is None else np.where(kept, values, np.nan)

    rows = {}
    for marker in markers:
        mean = column(f'{marker}_mean')
        kept = mean >= minimum_mean if minimum_mean is not None and mean is not None else None
        offset = column(f'{marker}_offset_up', kept)
        row = describe(offset)
        lateral = column(f'{marker}_offset_lateral', kept)
        if lateral is not None:
            row['lateral'] = float(np.nanmedian(lateral)) if np.isfinite(lateral).any() else np.nan
        ratio = column(f'{marker}_shell_core', kept)
        if ratio is not None:
            median, low, high = _median_interval(ratio, confidence)
            row.update(shell_core=median, shell_low=low, shell_high=high,
                       shell_share=_sign_test(ratio, 1.0)[0])
        if reference is not None:
            row[f'vs_{reference}'] = _median_interval(
                offset - column(f'{reference}_offset_up'), confidence)[0]
        rows[marker] = row
    summary = pd.DataFrame.from_dict(rows, orient='index')
    summary['q'] = _q_values(summary['p'].to_numpy(float))

    bound = 0.0
    hoechst, nucleus = (column(f'{name}_offset_up') for name in control)
    if hoechst is not None and nucleus is not None:
        missed = describe(hoechst - nucleus)
        bound = float(np.nanmax(np.abs([missed['offset_low'], missed['offset_high']])))
        summary = pd.concat([summary, pd.DataFrame(missed, index=[' - '.join(control)])])
    summary['bound'] = bound
    beyond = ((summary['q'] < alpha)
              & ((summary['offset_low'] > bound) | (summary['offset_high'] < -bound)))
    summary['beyond'] = beyond.astype(object).where(summary.index.isin(list(markers)), None)
    return summary


def polarity_relations(table: pd.DataFrame, markers: Sequence[str], columns: Sequence[str],
                       measures: Sequence[str] = ('offset_up', 'shell_core'),
                       given: Optional[Sequence[str]] = None,
                       minimum_mean: Optional[float] = None) -> pd.DataFrame:
    """Rank correlation of where the markers sit with per-cell features.

    Spearman's rho of every ``<marker>_<measure>`` with every column (cell
    polarity, archetype weights); with *given*, the partial rank correlation
    with those columns held fixed (ranks regressed on theirs); with
    *minimum_mean*, a marker's unstained cells (``<marker>_mean`` below it)
    left out, as in :func:`polarity_summary`.

    Returns
    -------
    DataFrame
        ``marker``, ``measure``, ``column``, ``rho``, ``p`` (t approximation),
        ``q`` (Benjamini-Hochberg over all rows) and ``n``.
    """
    given = [c for c in (given or []) if c in table.columns]
    rows = []
    for marker in markers:
        for measure in measures:
            name = f'{marker}_{measure}'
            if name not in table.columns:
                continue
            values = table[name]
            if minimum_mean is not None and f'{marker}_mean' in table.columns:
                values = values.where(table[f'{marker}_mean'] >= minimum_mean)
            for other in columns:
                if other not in table.columns:
                    continue
                ranks = table[[other] + given].assign(**{name: values}).dropna().rank()
                n, rho, p = len(ranks), np.nan, np.nan
                dof = n - 2 - len(given)
                if dof > 1:
                    x, y = ranks[name].to_numpy(float), ranks[other].to_numpy(float)
                    if given:
                        design = np.column_stack([np.ones(n), ranks[given].to_numpy(float)])
                        x = x - design @ np.linalg.lstsq(design, x, rcond=None)[0]
                        y = y - design @ np.linalg.lstsq(design, y, rcond=None)[0]
                    if x.std() > 0 and y.std() > 0:
                        rho = float(np.corrcoef(x, y)[0, 1])
                        t = rho * np.sqrt(dof / max(1 - rho ** 2, 1e-15))
                        p = float(2 * special.stdtr(dof, -abs(t)))
                rows.append(dict(marker=marker, measure=measure, column=other, rho=rho,
                                 p=p, n=n))
    out = pd.DataFrame(rows, columns=['marker', 'measure', 'column', 'rho', 'p', 'n'])
    out['q'] = _q_values(out['p'].to_numpy(float))
    return out
