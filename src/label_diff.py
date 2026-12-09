"""Compare two label volumes of one sample and list every change.

``diff`` links the labels of the *before* and *after* volume that share enough
voxels, groups the links into connected components and names each group:

=============  =========  ==============================================
kind           group      meaning
=============  =========  ==============================================
split          1 -> n     one label became several
merge          n -> 1     several labels became one
deleted        1 -> 0     a label vanished
added          0 -> 1     a new label appeared
reshaped       1 -> 1     same nucleus, IoU below ``SAME_IOU``
tangled        n -> m     a region was redrawn
reclassified   1 -> 1     same geometry, a different (known) class
=============  =========  ==============================================

A 1 -> 1 pair with IoU of at least ``SAME_IOU`` is unchanged and appears only
in ``id_map`` (before id -> after id; the ids may differ).

Volumes are handled in Z slabs, on the foreground only, so no full-volume
64-bit temporary is ever built; the result equals an unchunked run.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Mapping, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.csgraph import connected_components

logger = logging.getLogger(__name__)

CONTAIN = 0.5
SAME_IOU = 0.9

COLUMNS = [
    "kind",
    "before_ids",
    "after_ids",
    "centre_z",
    "centre_y",
    "centre_x",
    "bbox",
    "before_voxels",
    "after_voxels",
    "iou",
    "class_before",
    "class_after",
]

# Columns of a per-label statistics array.
_ID, _N, _SZ, _SY, _SX, _Z0, _Z1, _Y0, _Y1, _X0, _X1 = range(11)
_SHIFT = 32


def _starts(sorted_ids: np.ndarray) -> np.ndarray:
    """Index of the first element of every run of equal values."""
    if sorted_ids.size == 0:
        return np.zeros(0, np.int64)
    flag = np.empty(sorted_ids.size, bool)
    flag[0] = True
    np.not_equal(sorted_ids[1:], sorted_ids[:-1], out=flag[1:])
    return np.flatnonzero(flag)


def _label_stats(slab: np.ndarray, z_offset: int) -> np.ndarray:
    """Per-label voxel count, coordinate sums and min/max inside one slab.

    Returns an int64 array, one row per label, columns ``_ID`` .. ``_X1``;
    the ``*1`` columns are inclusive maxima.
    """
    z, y, x = np.nonzero(slab)
    if z.size == 0:
        return np.zeros((0, 11), np.int64)
    ids = slab[z, y, x].astype(np.int64)
    order = np.argsort(ids, kind="stable")
    ids = ids[order]
    coords = (z[order].astype(np.int64) + z_offset, y[order], x[order])
    starts = _starts(ids)
    out = np.empty((starts.size, 11), np.int64)
    out[:, _ID] = ids[starts]
    out[:, _N] = np.diff(np.append(starts, ids.size))
    for col_sum, col_lo, col_hi, c in zip(
        (_SZ, _SY, _SX), (_Z0, _Y0, _X0), (_Z1, _Y1, _X1), coords
    ):
        out[:, col_sum] = np.add.reduceat(c, starts)
        out[:, col_lo] = np.minimum.reduceat(c, starts)
        out[:, col_hi] = np.maximum.reduceat(c, starts)
    return out


def _combine_stats(parts: List[np.ndarray]) -> np.ndarray:
    """Merge per-slab statistics into one row per label."""
    parts = [p for p in parts if len(p)]
    if not parts:
        return np.zeros((0, 11), np.int64)
    rows = np.concatenate(parts)
    rows = rows[np.argsort(rows[:, _ID], kind="stable")]
    starts = _starts(rows[:, _ID])
    out = np.empty((starts.size, 11), np.int64)
    out[:, _ID] = rows[starts, _ID]
    for col in (_N, _SZ, _SY, _SX):
        out[:, col] = np.add.reduceat(rows[:, col], starts)
    for col in (_Z0, _Y0, _X0):
        out[:, col] = np.minimum.reduceat(rows[:, col], starts)
    for col in (_Z1, _Y1, _X1):
        out[:, col] = np.maximum.reduceat(rows[:, col], starts)
    return out


def _scan(
    before: np.ndarray, after: np.ndarray, slab: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """One pass over Z slabs: pair counts and per-label statistics.

    Returns ``(pair_keys, pair_counts, stats_before, stats_after)``.
    """
    if before.shape != after.shape:
        raise ValueError(
            f"label volumes differ in shape: before {before.shape}, "
            f"after {after.shape}"
        )
    if before.ndim != 3:
        raise ValueError(f"label volumes must be 3D, got shape {before.shape}")
    slab = max(int(slab), 1)
    keys, counts, stats_b, stats_a = [], [], [], []
    for z0 in range(0, before.shape[0], slab):
        b = before[z0 : z0 + slab]
        a = after[z0 : z0 + slab]
        stats_b.append(_label_stats(b, z0))
        stats_a.append(_label_stats(a, z0))
        both = (b > 0) & (a > 0)
        if both.any():
            key = (b[both].astype(np.int64) << _SHIFT) | a[both].astype(np.int64)
            k, c = np.unique(key, return_counts=True)
            keys.append(k)
            counts.append(c)
    if keys:
        all_keys = np.concatenate(keys)
        all_counts = np.concatenate(counts)
        order = np.argsort(all_keys, kind="stable")
        all_keys, all_counts = all_keys[order], all_counts[order]
        starts = _starts(all_keys)
        pair_keys = all_keys[starts]
        pair_counts = np.add.reduceat(all_counts, starts)
    else:
        pair_keys = np.zeros(0, np.int64)
        pair_counts = np.zeros(0, np.int64)
    return pair_keys, pair_counts, _combine_stats(stats_b), _combine_stats(stats_a)


def _pairs_frame(keys: np.ndarray, counts: np.ndarray) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "before": keys >> _SHIFT,
            "after": keys & ((1 << _SHIFT) - 1),
            "voxels": counts,
        }
    )


def overlaps(
    before: np.ndarray, after: np.ndarray, slab: int = 16
) -> Tuple[pd.DataFrame, Dict[int, int], Dict[int, int]]:
    """Voxel counts per (before id, after id) pair and per-label volumes.

    Parameters
    ----------
    before, after : np.ndarray
        Integer label volumes of equal shape (Z, Y, X); 0 is background.
    slab : int
        Number of Z planes handled at once.

    Returns
    -------
    pairs : pd.DataFrame
        Columns ``before, after, voxels``; only pairs with both ids > 0.
    volume_before, volume_after : dict of int to int
        Voxel count of every label in each volume.
    """
    keys, counts, stats_b, stats_a = _scan(before, after, slab)
    vol_b = dict(zip(stats_b[:, _ID].tolist(), stats_b[:, _N].tolist()))
    vol_a = dict(zip(stats_a[:, _ID].tolist(), stats_a[:, _N].tolist()))
    return _pairs_frame(keys, counts), vol_b, vol_a


def _known(classes: Optional[Mapping[int, str]], label: int):
    if classes is None:
        return None
    value = classes.get(label)
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    return value


def diff(
    before: np.ndarray,
    after: np.ndarray,
    classes_before: Optional[Mapping[int, str]] = None,
    classes_after: Optional[Mapping[int, str]] = None,
    slab: int = 16,
) -> Tuple[pd.DataFrame, Dict[int, int]]:
    """List the changes between two label volumes of one sample.

    A before and an after label are linked when their overlap is at least
    ``CONTAIN`` of the smaller one's volume.  Each connected group of links
    (isolated labels count as groups of their own) becomes one row, named by
    its size: see the module docstring.  Unchanged 1 -> 1 pairs (IoU >=
    ``SAME_IOU``) produce no row and go to ``id_map``; with both classes known
    and different they additionally produce a ``reclassified`` row.

    Parameters
    ----------
    before, after : np.ndarray
        Integer label volumes (Z, Y, X) of equal shape; dtypes may differ.
    classes_before, classes_after : mapping of int to str, optional
        Class per label id.  Missing ids are unknown.
    slab : int
        Number of Z planes handled at once (memory only; no effect on the
        result).

    Returns
    -------
    changes : pd.DataFrame
        Columns ``kind, before_ids, after_ids, centre_z, centre_y, centre_x,
        bbox, before_voxels, after_voxels, iou, class_before, class_after``.

        * ``before_ids`` / ``after_ids``: sorted lists of int.
        * ``centre_*``: centre of mass, in voxels, of the union of the
          group's voxels in both volumes, i.e. (sum of the coordinates of its
          before voxels + sum of its after voxels) / (count before + count
          after).
        * ``bbox``: tuple ``(z0, z1, y0, y1, x0, x1)`` over both volumes,
          upper bounds exclusive (Python slice convention).
        * ``iou``: overlap / (volume_before + volume_after - overlap) for
          1 -> 1 groups, NaN otherwise.
        * ``class_before`` / ``class_after``: for 1 -> 1 groups, the class
          or None when unknown; None for other groups.

        Empty (with all columns) when nothing changed.
    id_map : dict of int to int
        Before id -> after id of every unchanged 1 -> 1 pair.

    Raises
    ------
    ValueError
        If the volumes differ in shape.
    """
    keys, counts, stats_b, stats_a = _scan(before, after, slab)
    n_b, n_a = len(stats_b), len(stats_a)
    ids_b, ids_a = stats_b[:, _ID], stats_a[:, _ID]
    vol_b, vol_a = stats_b[:, _N], stats_a[:, _N]

    pair_b = np.searchsorted(ids_b, keys >> _SHIFT)
    pair_a = np.searchsorted(ids_a, keys & ((1 << _SHIFT) - 1))
    linked = counts >= CONTAIN * np.minimum(vol_b[pair_b], vol_a[pair_a])
    graph = sparse.coo_matrix(
        (np.ones(int(linked.sum()), np.int8), (pair_b[linked], n_b + pair_a[linked])),
        shape=(n_b + n_a, n_b + n_a),
    )
    n_groups, group_of = connected_components(graph, directed=False)

    # Overlap of each linked pair, for IoU of 1 -> 1 groups.
    overlap_of = {
        (int(b), int(a)): int(c)
        for b, a, c in zip(pair_b[linked], pair_a[linked], counts[linked])
    }

    nodes = np.concatenate([stats_b, stats_a])
    side = np.concatenate([np.zeros(n_b, np.int8), np.ones(n_a, np.int8)])
    members_b: List[List[int]] = [[] for _ in range(n_groups)]
    members_a: List[List[int]] = [[] for _ in range(n_groups)]
    for node, group in enumerate(group_of.tolist()):
        if node < n_b:
            members_b[group].append(node)
        else:
            members_a[group].append(node - n_b)

    frame = pd.DataFrame(nodes[:, [_N, _SZ, _SY, _SX]], columns=["n", "sz", "sy", "sx"])
    frame["group"] = group_of
    for name, col in (
        ("z0", _Z0),
        ("z1", _Z1),
        ("y0", _Y0),
        ("y1", _Y1),
        ("x0", _X0),
        ("x1", _X1),
    ):
        frame[name] = nodes[:, col]
    frame["is_before"] = side == 0
    frame["n_before"] = np.where(side == 0, frame["n"], 0)
    grouped = frame.groupby("group")
    total = grouped[["n", "sz", "sy", "sx", "n_before"]].sum()
    low = grouped[["z0", "y0", "x0"]].min()
    high = grouped[["z1", "y1", "x1"]].max()

    rows = []
    id_map: Dict[int, int] = {}
    for g in range(n_groups):
        mb, ma = members_b[g], members_a[g]
        label_b = [int(ids_b[i]) for i in mb]
        label_a = [int(ids_a[i]) for i in ma]
        iou = np.nan
        cls_b = cls_a = None
        if not mb:
            kind = "added"
        elif not ma:
            kind = "deleted"
        elif len(mb) == 1 and len(ma) == 1:
            overlap = overlap_of[(mb[0], ma[0])]
            iou = overlap / (int(vol_b[mb[0]]) + int(vol_a[ma[0]]) - overlap)
            cls_b = _known(classes_before, label_b[0])
            cls_a = _known(classes_after, label_a[0])
            if iou >= SAME_IOU:
                id_map[label_b[0]] = label_a[0]
                if cls_b is None or cls_a is None or cls_b == cls_a:
                    continue
                kind = "reclassified"
            else:
                kind = "reshaped"
        elif len(mb) == 1:
            kind = "split"
        elif len(ma) == 1:
            kind = "merge"
        else:
            kind = "tangled"
        n = int(total.at[g, "n"])
        n_before = int(total.at[g, "n_before"])
        rows.append(
            {
                "kind": kind,
                "before_ids": sorted(label_b),
                "after_ids": sorted(label_a),
                "centre_z": total.at[g, "sz"] / n,
                "centre_y": total.at[g, "sy"] / n,
                "centre_x": total.at[g, "sx"] / n,
                "bbox": (
                    int(low.at[g, "z0"]),
                    int(high.at[g, "z1"]) + 1,
                    int(low.at[g, "y0"]),
                    int(high.at[g, "y1"]) + 1,
                    int(low.at[g, "x0"]),
                    int(high.at[g, "x1"]) + 1,
                ),
                "before_voxels": n_before,
                "after_voxels": n - n_before,
                "iou": iou,
                "class_before": cls_b,
                "class_after": cls_a,
            }
        )

    changes = pd.DataFrame(rows, columns=COLUMNS)
    if len(changes):
        first = changes["before_ids"].map(lambda v: v[0] if v else 1 << 62)
        second = changes["after_ids"].map(lambda v: v[0] if v else 1 << 62)
        order = np.lexsort((second.to_numpy(), first.to_numpy()))
        changes = changes.iloc[order].reset_index(drop=True)
    logger.info("label diff: %d changes, %d unchanged pairs", len(changes), len(id_map))
    return changes, id_map
