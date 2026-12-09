"""
src/label_checks.py
Rule-based checks of a nuclei segmentation, for the review of notebook
E+_repair_labels when no ranker is needed (or none is trained yet):

- small labels -- below a volume cut-off: fragments, debris -> likely deleted
  or merged into a neighbour (listed as kind ``deleted``);
- large labels -- above a volume cut-off: two or more nuclei as one -> likely
  split (kind ``split``);
- duplicates -- touching labels whose centroids lie closer than a distance:
  one nucleus divided between ids (``duplicate_labels.find_duplicates``) ->
  likely merged (kind ``merge``).

:func:`check_labels` returns the list in the format of the ranker's suspects
(``label_id``, ``centroid_z / y / x`` in voxels, ``p_<kind>``, ``score``),
so the same navigator (:mod:`suspect_navigator`) walks it; ``note`` says why
a label is listed.  Every label is in the table -- the unflagged with score
0 -- so the navigator's random places still sample the whole segmentation.
"""

from __future__ import annotations

from typing import Dict, Optional, Sequence

import numpy as np
import pandas as pd

import label_suspects as ls

SMALL_FACTOR = 0.25          # default small cut-off: this share of the median volume
LARGE_FACTOR = 2.5           # default large cut-off: this multiple of the median
DUPLICATE_UM = 2.0           # duplicate_labels.MAX_DISTANCE_UM
SLAB_VOXELS = 64 * 1024 * 1024


def label_table(labels: np.ndarray, spacing: Sequence[float]) -> pd.DataFrame:
    """Volume and centroid of every label, in one pass over Z slabs.

    Returns
    -------
    pd.DataFrame
        ``label_id``, ``voxels``, ``volume_um3``, ``centroid_z / y / x``
        (voxels), ids ascending.
    """
    labels = np.asarray(labels)
    top = int(labels.max()) if labels.size else 0
    n = top + 1
    count = np.zeros(n, np.int64)
    sums = np.zeros((3, n), np.float64)
    plane = int(np.prod(labels.shape[1:], dtype=np.int64)) or 1
    step = max(1, SLAB_VOXELS // plane)
    yy, xx = np.indices(labels.shape[1:])
    for z0 in range(0, labels.shape[0], step):
        slab = labels[z0:z0 + step]
        flat = slab.reshape(len(slab), -1)
        for k, row in enumerate(flat):
            c = np.bincount(row, minlength=n)
            count += c
            sums[0] += c * (z0 + k)
            sums[1] += np.bincount(row, weights=yy.ravel(), minlength=n)
            sums[2] += np.bincount(row, weights=xx.ravel(), minlength=n)
    ids = np.nonzero(count[1:])[0] + 1
    voxels = count[ids]
    table = pd.DataFrame({'label_id': ids.astype(np.int64), 'voxels': voxels,
                          'volume_um3': voxels * float(np.prod(spacing))})
    for axis, column in enumerate(ls.CENTROIDS):
        table[column] = sums[axis, ids] / np.maximum(voxels, 1)
    return table


def default_cutoffs(volumes: np.ndarray) -> tuple:
    """``(small, large)`` volume cut-offs (um3): :data:`SMALL_FACTOR` and
    :data:`LARGE_FACTOR` times the median volume."""
    median = float(np.median(volumes)) if len(volumes) else 0.0
    return SMALL_FACTOR * median, LARGE_FACTOR * median


def check_labels(labels: np.ndarray, spacing: Sequence[float],
                 table: Optional[pd.DataFrame], small_um3: float, large_um3: float,
                 duplicate_um: float = DUPLICATE_UM) -> pd.DataFrame:
    """Every label with the checks it fails, in the suspects format.

    Parameters
    ----------
    labels : np.ndarray
        ``(Z, Y, X)`` labels.
    spacing : sequence of float
        Voxel size ``(z, y, x)`` in um.
    table : pd.DataFrame, optional
        :func:`label_table` of *labels* (computed when None).
    small_um3, large_um3 : float
        Volume cut-offs; 0 or less turns a check off.
    duplicate_um : float
        Largest centroid distance of a duplicate pair; 0 turns it off.

    Returns
    -------
    pd.DataFrame
        The table plus ``p_<kind>`` for every kind of
        :data:`label_suspects.KINDS` (0 when the check passes; in (0.5, 1]
        when it fails, higher the further past its cut-off), ``score`` (their
        maximum) and ``note``.
    """
    if table is None:
        table = label_table(labels, spacing)
    out = table.copy()
    for kind in ls.KINDS:
        out[f'p_{kind}'] = 0.0
    out['note'] = ''
    if out.empty:
        out['score'] = 0.0
        return out
    volume = out['volume_um3'].to_numpy(np.float64)
    notes = [[] for _ in range(len(out))]
    if small_um3 > 0:
        small = volume < small_um3
        out.loc[small, 'p_deleted'] = 0.5 + 0.5 * (1 - volume[small] / small_um3)
        for i in np.nonzero(small)[0]:
            notes[i].append(f'small {volume[i]:.3g} um3')
    if large_um3 > 0:
        large = volume > large_um3
        out.loc[large, 'p_split'] = np.minimum(1.0, 0.5 + 0.25 * volume[large] / large_um3)
        for i in np.nonzero(large)[0]:
            notes[i].append(f'large {volume[i]:.3g} um3')
    if duplicate_um > 0:
        from duplicate_labels import find_duplicates

        row = {int(i): k for k, i in enumerate(out['label_id'])}
        for group in find_duplicates(np.asarray(labels), spacing, duplicate_um):
            for label_id in group:
                k = row[int(label_id)]
                out.iloc[k, out.columns.get_loc('p_merge')] = 1.0
                partners = ', '.join(str(j) for j in group if j != label_id)
                notes[k].append(f'duplicate of {partners}')
    out['score'] = out[[f'p_{kind}' for kind in ls.KINDS]].max(axis=1)
    out['note'] = ['; '.join(n) for n in notes]
    return out


def counts(checks: pd.DataFrame) -> Dict[str, int]:
    """How many labels each check lists."""
    return {'small': int((checks['p_deleted'] > 0).sum()),
            'large': int((checks['p_split'] > 0).sum()),
            'duplicate': int((checks['p_merge'] > 0).sum())}
