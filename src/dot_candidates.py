"""Protrusion dots, step 1: candidates and their features.

A protrusion dot is a bright 3-4 um peak of one channel (LYVE1 in the joint
lining) -- the tip of a protrusion too small to segment.  Candidates are the
local maxima of a difference of Gaussians tuned to that size; they are many
(cell-body texture, membranes, speckles pass too), and the dot classifier
(:mod:`dot_classifier`) learns from the user's decisions which are dots.
Every candidate gets its G cell (its own voxel's, else the nearest within
:data:`REACH_UM`) and the features the classifier learns from: brightness
at three scales, rings around it in its plane, its shape (round blob or
ridge), its profile in Z, its contrast to its cell, a second channel.
"""

from __future__ import annotations

import logging
from typing import Dict, Optional, Sequence

import numpy as np
import pandas as pd
from scipy import ndimage

log = logging.getLogger(__name__)

DOT_SIGMA_UM = 1.0           # the dot scale (XY Gaussian sigma)
SURROUND_SIGMA_UM = 3.0      # what a dot stands out of
DOT_Z_SIGMA = 0.5            # planes
SURROUND_Z_SIGMA = 1.5       # planes
SEPARATION_UM = 2.0          # two candidates at least this far apart (XY)
REACH_UM = 3.0               # a candidate this far outside a cell is the cell's
RINGS_UM = ((1.5, 2.5), (2.5, 4.5), (4.5, 6.5))
_SCALES_UM = (0.5, 1.0, 1.5)
_HESSIAN_HALF = 8            # pixels around a candidate for its Hessian

FEATURE_NAMES = (
    'peak', 'peak3d', 'scale_0.5', 'scale_1.5',
    'r1_median', 'r1_p90', 'r1_dark', 'r2_median', 'r2_p90', 'r2_dark',
    'r3_median', 'r3_p90', 'r3_dark',
    'hess_l1', 'hess_l2', 'roundness',
    'z-2', 'z-1', 'z+1', 'z+2',
    'to_median', 'second_peak', 'second_ratio')


def smoothed(signal: np.ndarray, spacing: Sequence[float]) -> np.ndarray:
    """*signal* at the dot scale (3D Gaussian), float32."""
    return ndimage.gaussian_filter(np.asarray(signal, np.float32),
                                   (DOT_Z_SIGMA, DOT_SIGMA_UM / spacing[1],
                                    DOT_SIGMA_UM / spacing[2]))


def find_candidates(signal: np.ndarray, spacing: Sequence[float],
                    floor: Optional[float] = None) -> pd.DataFrame:
    """Candidate dots: local maxima of the dot-scale signal minus its
    surround, at least :data:`SEPARATION_UM` apart in XY and a plane in Z,
    standing out (DoG > 0) and bright (the smoothed signal >= *floor*).

    Parameters
    ----------
    signal : np.ndarray
        ``(Z, Y, X)`` channel.
    spacing : sequence of float
        Voxel size (z, y, x) in um.
    floor : float, optional
        The least smoothed signal of a candidate; Otsu of *signal* if None.

    Returns
    -------
    pd.DataFrame
        ``z, y, x`` (voxels), ``peak`` (smoothed signal), ``dog``.
    """
    if floor is None:
        from segmentation_inputs import threshold_volume

        floor = float(threshold_volume(signal, 'otsu')[1])
    raw = np.asarray(signal, np.float32)
    dot = smoothed(raw, spacing)
    dog = dot - ndimage.gaussian_filter(raw, (SURROUND_Z_SIGMA,
                                              SURROUND_SIGMA_UM / spacing[1],
                                              SURROUND_SIGMA_UM / spacing[2]))
    del raw
    reach = int(round(SEPARATION_UM / spacing[1]))
    top = ndimage.maximum_filter(dog, size=(3, 2 * reach + 1, 2 * reach + 1))
    peaks = np.argwhere((dog == top) & (dog > 0) & (dot >= floor))
    del top
    z, y, x = peaks.T
    table = pd.DataFrame({'z': z, 'y': y, 'x': x, 'peak': dot[z, y, x],
                          'dog': dog[z, y, x]})
    log.info('%d dot candidates (floor %.1f)', len(table), floor)
    return table


def assign_cells(candidates: pd.DataFrame, cells: np.ndarray, spacing: Sequence[float],
                 reach_um: float = REACH_UM) -> np.ndarray:
    """The cell of each candidate: its own voxel's, else the nearest cell
    voxel within *reach_um*, else 0."""
    rz = int(np.ceil(reach_um / spacing[0]))
    ryx = int(np.ceil(reach_um / spacing[1]))
    out = np.zeros(len(candidates), np.int64)
    for i, (z, y, x) in enumerate(candidates[['z', 'y', 'x']].to_numpy(int)):
        own = int(cells[z, y, x])
        if own:
            out[i] = own
            continue
        z0, y0, x0 = max(0, z - rz), max(0, y - ryx), max(0, x - ryx)
        window = cells[z0:z + rz + 1, y0:y + ryx + 1, x0:x + ryx + 1]
        where = np.nonzero(window)
        if not len(where[0]):
            continue
        d = np.sqrt(((where[0] + z0 - z) * spacing[0]) ** 2
                    + ((where[1] + y0 - y) * spacing[1]) ** 2
                    + ((where[2] + x0 - x) * spacing[2]) ** 2)
        k = int(np.argmin(d))
        if d[k] <= reach_um:
            out[i] = int(window[where[0][k], where[1][k], where[2][k]])
    return out


def cell_reference(dot_signal: np.ndarray, cells: np.ndarray,
                   ids: Sequence[int]) -> Dict[int, float]:
    """The median of the dot-scale signal over each cell of *ids*."""
    boxes = ndimage.find_objects(cells)
    reference = {}
    for cell_id in sorted({int(i) for i in ids if i > 0}):
        if cell_id > len(boxes) or boxes[cell_id - 1] is None:
            continue
        box = boxes[cell_id - 1]
        reference[cell_id] = float(np.median(dot_signal[box][cells[box] == cell_id]))
    return reference


def _annulus(inner_um: float, outer_um: float, pixel_um: float):
    r = int(np.ceil(outer_um / pixel_um))
    gy, gx = np.mgrid[-r:r + 1, -r:r + 1]
    d = np.hypot(gy, gx) * pixel_um
    return r, (d >= inner_um) & (d <= outer_um)


def candidate_features(candidates: pd.DataFrame, signal: np.ndarray,
                       spacing: Sequence[float], cell_ids: Optional[np.ndarray] = None,
                       reference: Optional[Dict[int, float]] = None,
                       second: Optional[np.ndarray] = None,
                       cells: Optional[np.ndarray] = None) -> pd.DataFrame:
    """The features of each candidate (:data:`FEATURE_NAMES`), most of them
    relative to its own peak.  Windows that leave the volume give NaN.

    Parameters
    ----------
    candidates : pd.DataFrame
        :func:`find_candidates` rows (``z, y, x``).
    signal : np.ndarray
        The channel the candidates were found in.
    spacing : sequence of float
        Voxel size (z, y, x) in um.
    cell_ids : np.ndarray, optional
        :func:`assign_cells` of the candidates, for ``to_median``.
    reference : dict, optional
        :func:`cell_reference`; computed from *signal* and *cells* when None.
    second : np.ndarray, optional
        A second channel (``second_peak``, ``second_ratio``).
    cells : np.ndarray, optional
        The cell labels, for the reference.

    Returns
    -------
    pd.DataFrame
        One row per candidate, its index.
    """
    from skimage.feature import hessian_matrix, hessian_matrix_eigvals

    pixel = float(spacing[1])
    dot3 = smoothed(signal, spacing)
    dot2 = smoothed(second, spacing) if second is not None else None
    if cell_ids is not None and reference is None:
        if cells is None:
            raise ValueError('cell_ids need a reference or the cells')
        reference = cell_reference(dot3, cells, np.unique(cell_ids))
    rings = [_annulus(a, b, pixel) for a, b in RINGS_UM]
    raw = np.asarray(signal, np.float32)
    planes = {}
    for z in np.unique(candidates['z'].to_numpy(int)):
        planes[z] = {s: ndimage.gaussian_filter(raw[z], s / pixel) for s in _SCALES_UM}
    ny, nx = raw.shape[1:]
    rows = []
    zyx = candidates[['z', 'y', 'x']].to_numpy(int)
    for i, (z, y, x) in enumerate(zyx):
        plane = planes[z][1.0]
        peak = float(plane[y, x])
        scale = max(peak, 1.0)
        f = {name: np.nan for name in FEATURE_NAMES}
        f['peak'], f['peak3d'] = peak, float(dot3[z, y, x])
        f['scale_0.5'] = planes[z][0.5][y, x] / scale
        f['scale_1.5'] = planes[z][1.5][y, x] / scale
        for k, (r, ring) in enumerate(rings, start=1):
            if r <= y < ny - r and r <= x < nx - r:
                values = plane[y - r:y + r + 1, x - r:x + r + 1][ring]
                f[f'r{k}_median'] = peak / max(float(np.median(values)), 1.0)
                f[f'r{k}_p90'] = peak / max(float(np.percentile(values, 90)), 1.0)
                f[f'r{k}_dark'] = float(np.mean(values < 0.5 * peak))
        h = _HESSIAN_HALF
        if h <= y < ny - h and h <= x < nx - h:
            patch = raw[z, y - h:y + h + 1, x - h:x + h + 1]
            l1, l2 = hessian_matrix_eigvals(hessian_matrix(
                patch, sigma=DOT_SIGMA_UM / pixel, order='rc',
                use_gaussian_derivatives=False))[:, h, h]
            f['hess_l1'], f['hess_l2'] = l1 / scale, l2 / scale
            f['roundness'] = float(l1 / l2) if l1 < 0 and l2 < 0 else 0.0
        centre = max(float(dot3[z, y, x]), 1.0)
        for dz in (-2, -1, 1, 2):
            if 0 <= z + dz < dot3.shape[0]:
                f[f'z{dz:+d}'] = float(dot3[z + dz, y, x]) / centre
        if cell_ids is not None and cell_ids[i] in reference:
            f['to_median'] = float(dot3[z, y, x]) / max(reference[cell_ids[i]], 1.0)
        if dot2 is not None:
            f['second_peak'] = float(dot2[z, y, x])
            f['second_ratio'] = f['second_peak'] / centre
        rows.append(f)
    return pd.DataFrame(rows, columns=list(FEATURE_NAMES), index=candidates.index)
